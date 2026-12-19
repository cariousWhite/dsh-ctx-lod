import { describe, expect, it, vi } from 'vitest'
import type { GenerateOptions, TokenUsage } from '@deepseek-ai/dsh-llm'
import { markAgentLoopRequest } from '@deepseek-ai/dsh-llm'
import type { Session } from '@deepseek-ai/dsh-session'
import { Orchestrator, weighGenerateOptions } from '../src/host/orchestrator.js'
import { Lod2Baker } from '../src/host/baker.js'
import { SessionGuard, findStateRecord } from '../src/host/guard.js'
import { commitLod1Fold } from '../src/host/commit.js'
import { createRecallTool } from '../src/host/recall.js'
import { normalizeSourceSpans, type Span } from '../src/core/spans.js'
import type { PrebakeRequest, SolverRules } from '../src/core/solver.js'
import type { LodArtifact } from '../src/types.js'
import { estimateTokens } from '../src/core/tokens.js'
import { buildDescendantRanges } from '../src/core/lod2.js'
import * as turnIndex from '../src/core/turn-index.js'
import * as solver from '../src/core/solver.js'
import {
  appendAssistantMessage,
  appendToolCall,
  appendToolResult,
  appendUserMessage,
  createRealSession,
  reasoningBlock,
  restoreRealSession,
  textBlock,
} from './fixtures.js'
import {
  createFakeLlm,
  makePrebakeRequest,
  managedLod1Session,
  markdownAnswer,
  successPlan,
  waitFor,
} from './baker-helpers.js'

function createHarness(contextWindow = 1000) {
  const listeners = new Map<string, Function[]>()
  const resolveModelInfo = vi.fn(async () => ({ context: { contextWindow } }))
  const warnings: string[] = []
  const ctx: any = {
    logger: { warn(message: string) { warnings.push(message) } },
    llm: { resolveModelInfo },
    on(event: string, listener: Function) {
      const list = listeners.get(event) ?? []
      list.push(listener)
      listeners.set(event, list)
      return () => {
        const current = listeners.get(event) ?? []
        const index = current.indexOf(listener)
        if (index >= 0) current.splice(index, 1)
      }
    },
  }
  const emit = async (event: string, ...args: any[]): Promise<void> => {
    for (const listener of [...(listeners.get(event) ?? [])]) await listener(...args)
  }
  const preStep = async (
    session: Session,
    selection = { provider: 'test-provider', model: 'test-model' },
  ) => {
    const signal = new AbortController().signal
    for (const listener of [...(listeners.get('agent/pre-step') ?? [])]) {
      let nextCalled = false
      await listener(
        { agent: { session }, messages: [], turn: 1, step: 1, signal, modelSelection: selection },
        async () => { nextCalled = true; return { kind: 'enter', messages: [] } },
      )
      expect(nextCalled).toBe(true)
    }
  }
  const observeMainRequest = (options: GenerateOptions): void => {
    for (const listener of [...(listeners.get('llm/stream') ?? [])]) {
      const iterable = listener(options, () => (async function* () {})())
      expect(iterable[Symbol.asyncIterator]).toBeTypeOf('function')
    }
  }
  return { ctx, resolveModelInfo, warnings, preStep, emit, observeMainRequest }
}

async function managedSession(id: string, guardHash = 'cfg') {
  const { session, data } = createRealSession(id)
  const guard = new SessionGuard({ configHash: guardHash, logger: { warn() {} } })
  guard.noteSessionCreated(session)
  expect(await guard.classify(session)).toBe('managed')
  return { session, data, guard }
}

function appendRichBody(
  session: Session,
  turn: number,
  omittedChars: number,
): { callId: string; userSeq: number } {
  session.append('turn/start', { turn })
  const user = appendUserMessage(session, 'task ' + String(turn))
  const callId = 'call-' + String(turn)
  appendAssistantMessage(session, [
    reasoningBlock('R'.repeat(omittedChars)),
    textBlock('I will inspect.'),
    {
      type: 'tool-call',
      id: callId,
      name: 'pwsh',
      arguments: JSON.stringify({ description: 'verify turn', command: 'echo ok' }),
    } as any,
  ])
  appendToolCall(session, 'pwsh', { description: 'verify turn', command: 'echo ok' }, callId)
  appendToolResult(session, callId, 'OUTPUT ' + 'X'.repeat(omittedChars))
  appendAssistantMessage(session, 'Done.')
  return { callId, userSeq: Number(user.seq) }
}

function appendRichTurn(session: Session, turn: number, omittedChars: number): { callId: string; userSeq: number } {
  const result = appendRichBody(session, turn, omittedChars)
  session.append('turn/end', { turn, reason: { kind: 'completed' } })
  return result
}

function appendAssistantWithUsage(session: Session, usage: TokenUsage, text = 'Final response.'): any {
  return session.append('assistant/message', {
    turn: 1,
    step: 1,
    message: {
      id: 'assistant-usage-' + String(session.seq),
      role: 'assistant',
      content: [{ type: 'text', text }],
      source: { kind: 'model', provider: 'test-provider', model: 'test-model' },
    },
    stream: [],
    usage,
  } as any, { surfaceOp: 'append' })
}

const RULES: Partial<SolverRules> = {
  // Small fixture-scale v3 thresholds with independent per-layer quotas.
  lod0PrebakeTokens: 20,
  lod0ReplaceTokens: 50,
  lod1PrebakeTokens: 1,
  lod1ReplaceTokens: 1,
  lod2PlusPrebakeTokens: 1,
  lod2PlusReplaceTokens: 1,
  emergencyCeilingRatio: 0.85,
}

function makeOrchestrator(
  ctx: any,
  guard: SessionGuard,
  options: Partial<ConstructorParameters<typeof Orchestrator>[1]> = {},
): Orchestrator {
  return new Orchestrator(ctx, {
    configHash: 'cfg',
    guard,
    logger: ctx.logger,
    solverRules: RULES,
    ...options,
  })
}

describe('Orchestrator', () => {
  it('skips legacy sessions without projection, reads, appends, or context lookup', async () => {
    const { session } = createRealSession('orchestrator-legacy')
    appendRichTurn(session, 1, 1000)
    session.append('turn/start', { turn: 2 })
    const { ctx, resolveModelInfo, preStep } = createHarness()
    const guard = new SessionGuard({ configHash: 'cfg', logger: { warn() {} } })
    const orchestrator = makeOrchestrator(ctx, guard)
    orchestrator.attach(ctx)
    const beforeEvents = (await session.readEvents()).length
    const beforeNodes = [...session.surface.nodes]
    await preStep(session)
    expect(resolveModelInfo).not.toHaveBeenCalled()
    expect(await session.readEvents()).toHaveLength(beforeEvents)
    expect(session.surface.nodes).toEqual(beforeNodes)
    expect(orchestrator.telemetry(session)).toBeUndefined()
    orchestrator.dispose()
  })

  it('folds only the oldest unprotected raw turn at the LOD0 replace line and leaves an older LOD1 byte-frozen', async () => {
    const { session, guard } = await managedSession('orchestrator-fold')
    appendRichTurn(session, 1, 4000)
    const oldFold = await commitLod1Fold({ session, startIndex: 0, endIndex: 3, configHash: 'cfg' })
    const oldFoldEvent: any = (await session.readEvents())[Number(oldFold.seq)]
    appendRichTurn(session, 2, 4000)
    appendRichTurn(session, 3, 30)
    session.append('turn/start', { turn: 4 })

    const { ctx, preStep } = createHarness()
    const orchestrator = makeOrchestrator(ctx, guard)
    orchestrator.attach(ctx)
    await preStep(session)

    const events: any[] = await session.readEvents()
    const folds = events.filter(event => event.data?.source?.kind === 'ctxlod-lod1')
    expect(folds).toHaveLength(2)
    const newFold = folds.find(event => event.seq !== Number(oldFold.seq))
    expect(newFold).toBeDefined()
    expect(Number(newFold.seq)).toBeGreaterThan(Number(oldFold.seq))
    expect((await session.readEvents())[Number(oldFold.seq)]).toEqual(oldFoldEvent)
    expect(session.surface.nodes.map(Number)[0]).toBe(Number(oldFold.seq))
    expect(session.surface.nodes.map(Number)[1]).toBe(Number(newFold.seq))

    const afterFirst = await session.readEvents()
    const nodesAfterFirst = [...session.surface.nodes]
    await preStep(session)
    expect(await session.readEvents()).toHaveLength(afterFirst.length)
    expect(session.surface.nodes).toEqual(nodesAfterFirst)
    orchestrator.dispose()
  })

  it('protects open/[From-Agent] turns and only delegated-subagent Fork first turns; human Fork first turn folds', async () => {
    const open = await managedSession('orchestrator-open')
    appendRichTurn(open.session, 1, 4000)
    const openTurnStart = Number(open.session.append('turn/start', { turn: 2 }).seq)
    const openHarness = createHarness()
    const openOrchestrator = makeOrchestrator(openHarness.ctx, open.guard)
    openOrchestrator.attach(openHarness.ctx)
    await openHarness.preStep(open.session)
    const openFolds = (await open.session.readEvents()).filter((event: any) => event.data?.source?.kind === 'ctxlod-lod1')
    // The closed turn 1 can fold; the open turn 2 must stay raw/uncovered.
    expect(openFolds).toHaveLength(1)
    expect((openFolds[0] as any).data.source.coveredMaxSeq).toBeLessThan(openTurnStart)
    openOrchestrator.dispose()

    const closed = await managedSession('orchestrator-tail-removed')
    appendRichTurn(closed.session, 1, 4000)
    closed.session.append('turn/start', { turn: 2 })
    const closedHarness = createHarness()
    // tailTurns/tailMaxTokens were deprecated: the closed turn is now folded
    // while only the open turn 2 remains protected.
    const closedOrchestrator = makeOrchestrator(closedHarness.ctx, closed.guard)
    closedOrchestrator.attach(closedHarness.ctx)
    await closedHarness.preStep(closed.session)
    expect((await closed.session.readEvents()).some((event: any) => event.data?.source?.kind === 'ctxlod-lod1')).toBe(true)
    closedOrchestrator.dispose()

    const fromAgent = await managedSession('orchestrator-agent-brief')
    fromAgent.session.append('turn/start', { turn: 1 })
    appendUserMessage(fromAgent.session, 'Agent parent sent a message:\n' + 'brief '.repeat(500), {
      kind: 'agent-message',
    })
    appendAssistantMessage(fromAgent.session, 'Acknowledged the brief.')
    fromAgent.session.append('turn/end', { turn: 1, reason: { kind: 'completed' } })
    fromAgent.session.append('turn/start', { turn: 2 })
    const agentHarness = createHarness()
    const agentOrchestrator = makeOrchestrator(agentHarness.ctx, fromAgent.guard)
    agentOrchestrator.attach(agentHarness.ctx)
    await agentHarness.preStep(fromAgent.session)
    expect((await fromAgent.session.readEvents()).some((event: any) => event.data?.source?.kind?.startsWith?.('ctxlod-lod'))).toBe(false)
    agentOrchestrator.dispose()

    const fork = await managedSession('orchestrator-fork')
    appendRichTurn(fork.session, 1, 4000)
    const inheritedEventCount = Number(fork.session.seq)
    appendRichTurn(fork.session, 2, 4000)
    fork.session.append('turn/start', { turn: 3 })
    const forkView = new Proxy(fork.session, {
      get(target, property, receiver) {
        if (property === 'header') return { ...target.header, isSeeded: true, origin: 'subagent', delegationDepth: 1 }
        if (property === 'inheritedEventCount') return inheritedEventCount
        const value = Reflect.get(target, property, receiver)
        return typeof value === 'function' ? value.bind(target) : value
      },
    }) as Session
    const forkHarness = createHarness()
    const forkOrchestrator = makeOrchestrator(forkHarness.ctx, fork.guard)
    forkOrchestrator.attach(forkHarness.ctx)
    await forkHarness.preStep(forkView)
    const forkFolds = (await fork.session.readEvents()).filter((event: any) => event.data?.source?.kind === 'ctxlod-lod1')
    expect(forkFolds).toHaveLength(1)
    expect((forkFolds[0] as any).data.source.coveredMaxSeq).toBeLessThan(inheritedEventCount)
    expect((forkFolds[0] as any).data.source.coveredMinSeq).toBeLessThan(inheritedEventCount)
    forkOrchestrator.dispose()

    const humanFork = await managedSession('orchestrator-human-fork')
    appendRichTurn(humanFork.session, 1, 4000)
    const humanInherited = Number(humanFork.session.seq)
    appendRichTurn(humanFork.session, 2, 4000)
    humanFork.session.append('turn/start', { turn: 3 })
    const humanView = new Proxy(humanFork.session, {
      get(target, property, receiver) {
        if (property === 'header') return { ...target.header, isSeeded: true, origin: 'user', delegationDepth: 0 }
        if (property === 'inheritedEventCount') return humanInherited
        const value = Reflect.get(target, property, receiver)
        return typeof value === 'function' ? value.bind(target) : value
      },
    }) as Session
    const humanHarness = createHarness()
    const humanOrchestrator = makeOrchestrator(humanHarness.ctx, humanFork.guard)
    humanOrchestrator.attach(humanHarness.ctx)
    await humanHarness.preStep(humanView)
    await humanHarness.preStep(humanView)
    const humanFoldSources = (await humanFork.session.readEvents())
      .map((event: any) => event.data?.source)
      .filter((source: any) => source?.kind === 'ctxlod-lod1')
    expect(humanFoldSources).toHaveLength(2)
    expect(humanFoldSources.some((source: any) => source.coveredMaxSeq >= humanInherited)).toBe(true)
    humanOrchestrator.dispose()
  })

  it('assigns same-batch L1 ids in ascending surface order and keeps LOD2 descendant ranges truthful', async () => {
    const { session, guard } = await managedSession('orchestrator-surface-order')
    for (let turn = 1; turn <= 3; turn += 1) appendRichTurn(session, turn, 4000)
    session.append('turn/start', { turn: 4 })
    const harness = createHarness()
    const orchestrator = makeOrchestrator(harness.ctx, guard, {
      solverRules: {
        ...RULES,
        lod0PrebakeTokens: 1_000_000,
        lod0ReplaceTokens: 1_000_001,
        lod1PrebakeTokens: 1_000_000,
        lod1ReplaceTokens: 1_000_001,
        lod2PlusPrebakeTokens: 1_000_000,
        lod2PlusReplaceTokens: 1_000_001,
        emergencyCeilingRatio: 1e-9,
      },
    })
    orchestrator.attach(harness.ctx)
    try {
      await harness.preStep(session)
      const events: any[] = await session.readEvents()
      const surfaceCards = session.surface.nodes
        .map(seq => events[Number(seq)])
        .filter(event => event?.data?.source?.kind === 'ctxlod-lod1')
      expect(surfaceCards.map(event => event.data.source.cardId)).toEqual(['L1-1', 'L1-2', 'L1-3'])
      expect(surfaceCards.map(event => event.data.source.coveredMinSeq))
        .toEqual([...surfaceCards.map(event => event.data.source.coveredMinSeq)].sort((a, b) => a - b))
      for (const event of surfaceCards) {
        const source = event.data.source
        const text = event.data.content[0].text
        expect(text.startsWith('LOD1级归档，id：' + source.cardId + '\n')).toBe(true)
        expect(source.cardTokens).toBe(estimateTokens(text))
      }
      // Higher-LOD range labels use the same ascending first/last surface ids.
      const parents = surfaceCards.map(event => ({
        seq: Number(event.seq), level: 1, cardId: event.data.source.cardId, text: event.data.content[0].text,
        sourceSpans: event.data.source.sourceSpans, rawTokens: event.data.source.rawTokens,
        mediaRefs: event.data.source.mediaRefs, skills: event.data.source.skills, files: event.data.source.files,
      }))
      expect(buildDescendantRanges(2, parents as any)).toEqual([
        { level: 1, firstId: 'L1-1', lastId: 'L1-3' },
      ])
    } finally {
      orchestrator.dispose()
    }
  })


  it('pins a block after two real ctx_recall hits and folds it when only hit once', async () => {
    const pinned = await managedSession('orchestrator-heat-pin')
    pinned.session.append('turn/start', { turn: 1 })
    const user = appendUserMessage(pinned.session, 'task recall target')
    appendAssistantMessage(pinned.session, [
      reasoningBlock('R'.repeat(4000)),
      textBlock('working'),
    ])
    appendAssistantMessage(pinned.session, 'done')
    const harness = createHarness()
    const orchestrator = makeOrchestrator(harness.ctx, pinned.guard)
    orchestrator.attach(harness.ctx)
    await harness.preStep(pinned.session)
    const recallTool = createRecallTool({
      onRecalled: ({ session, returnedSeqs }) => orchestrator.recordRecall(session, returnedSeqs),
    })
    const exec = { agent: { session: pinned.session }, signal: new AbortController().signal } as any
    await recallTool.execute({ seq: String(user.seq) }, exec)
    await recallTool.execute({ seq: String(user.seq) }, exec)
    pinned.session.append('turn/end', { turn: 1, reason: { kind: 'completed' } })
    pinned.session.append('turn/start', { turn: 2 })
    await harness.preStep(pinned.session)
    expect((await pinned.session.readEvents()).some((event: any) => event.data?.source?.kind === 'ctxlod-lod1')).toBe(false)
    expect(orchestrator.telemetry(pinned.session)?.calibrator.recallCalls).toBe(2)
    orchestrator.dispose()

    const once = await managedSession('orchestrator-heat-once')
    once.session.append('turn/start', { turn: 1 })
    const oneUser = appendUserMessage(once.session, 'task recall once')
    appendAssistantMessage(once.session, [reasoningBlock('R'.repeat(4000)), textBlock('working')])
    appendAssistantMessage(once.session, 'done')
    const oneHarness = createHarness()
    const oneOrchestrator = makeOrchestrator(oneHarness.ctx, once.guard)
    oneOrchestrator.attach(oneHarness.ctx)
    await oneHarness.preStep(once.session)
    const oneRecallTool = createRecallTool({
      onRecalled: ({ session, returnedSeqs }) => oneOrchestrator.recordRecall(session, returnedSeqs),
    })
    await oneRecallTool.execute(
      { seq: String(oneUser.seq) },
      { agent: { session: once.session }, signal: new AbortController().signal } as any,
    )
    once.session.append('turn/end', { turn: 1, reason: { kind: 'completed' } })
    once.session.append('turn/start', { turn: 2 })
    await oneHarness.preStep(once.session)
    expect((await once.session.readEvents()).some((event: any) => event.data?.source?.kind === 'ctxlod-lod1')).toBe(true)
    oneOrchestrator.dispose()
  })

  it('maps historical card recall heat through its frozen sourceSpans', async () => {
    const { session, guard } = await managedSession('orchestrator-card-heat')
    session.append('turn/start', { turn: 1 })
    appendUserMessage(session, 'task recalled through a historical card')
    appendAssistantMessage(session, [
      reasoningBlock('R'.repeat(4000)),
      textBlock('working'),
    ])
    appendAssistantMessage(session, 'done')
    const harness = createHarness()
    const orchestrator = makeOrchestrator(harness.ctx, guard)
    orchestrator.attach(harness.ctx)
    await harness.preStep(session)
    const state = (orchestrator as any).states.get(String(session.id))
    const rawBlock = state.blocks.find((block: any) => block.kind === 'raw-turn')
    expect(rawBlock).toBeDefined()

    // The card seq itself is not in the block's raw spans. Only the frozen
    // sourceSpans passed by ctx_recall make this a hit on the owning block.
    orchestrator.recordRecall(session, [9999], [rawBlock.sourceSpans])
    orchestrator.recordRecall(session, [9999], [rawBlock.sourceSpans])
    expect(state.heatHits[0].spans).toEqual([rawBlock.sourceSpans])
    session.append('turn/end', { turn: 1, reason: { kind: 'completed' } })
    session.append('turn/start', { turn: 2 })
    await harness.preStep(session)
    expect((await session.readEvents()).some((event: any) => event.data?.source?.kind === 'ctxlod-lod1')).toBe(false)
    expect((orchestrator as any).states.get(String(session.id)).blocks
      .find((block: any) => block.kind === 'raw-turn')?.zoomHeat).toBeGreaterThanOrEqual(2)
    orchestrator.dispose()
  })

  it('does not let a malformed unclosed turn/start protect all later turns', async () => {
    const { session, guard } = await managedSession('orchestrator-orphan-turn')
    session.append('turn/start', { turn: 1 })
    appendUserMessage(session, 'Agent parent sent a message:\n' + 'brief '.repeat(400), {
      kind: 'agent-message',
    })
    appendAssistantMessage(session, 'Acknowledged.')
    // No turn/end for turn 1: simulate a crash-orphaned start followed by a
    // later normal turn.
    const laterTurnStart = Number(session.seq)
    appendRichTurn(session, 2, 3000)
    session.append('turn/start', { turn: 3 })
    const harness = createHarness()
    const orchestrator = makeOrchestrator(harness.ctx, guard)
    orchestrator.attach(harness.ctx)
    await harness.preStep(session)
    const allEvents: any[] = await session.readEvents()
    const folds = allEvents.filter((event: any) => event.data?.source?.kind === 'ctxlod-lod1')
    expect(folds).toHaveLength(1)
    expect((folds[0] as any).data.source.coveredMinSeq).toBeGreaterThan(laterTurnStart)
    orchestrator.dispose()
  })

  it('commits the ready LOD2 batch covering the leftmost LOD1 prefix in one pre-step while keeping frozen order', async () => {
    const { session, guard } = await managedSession('orchestrator-ready-bricks')
    appendRichTurn(session, 1, 3000)
    appendRichTurn(session, 2, 3000)
    const first = await commitLod1Fold({ session, startIndex: 0, endIndex: 3, configHash: 'cfg' })
    const second = await commitLod1Fold({ session, startIndex: 1, endIndex: 4, configHash: 'cfg' })
    expect(session.surface.nodes.map(Number)).toEqual([Number(first.seq), Number(second.seq)])
    session.append('turn/start', { turn: 3 })

    const spans = normalizeSourceSpans([...first.source.sourceSpans, ...second.source.sourceSpans])
    const bricks: LodArtifact[] = [
      {
        id: 'batch-1',
        level: 2,
        text: '<lod2>FIRST FROZEN BATCH</lod2>',
        cardTokens: 5,
        sourceSpans: spans,
        parentFoldSeqs: [Number(first.seq), Number(second.seq)],
      },
    ]
    expect(spans.length).toBeGreaterThan(0)
    const { ctx, preStep } = createHarness()
    const orchestrator = makeOrchestrator(ctx, guard, {
      artifactSource: { list: id => id === String(session.id) ? bricks : [] },
      solverRules: { ...RULES },
    })
    orchestrator.attach(ctx)
    await preStep(session)

    const events: any[] = await session.readEvents()
    const lod2 = events.filter(event => event.data?.source?.kind === 'ctxlod-lod2')
    expect(lod2).toHaveLength(1)
    expect(lod2[0].data.source.parentFoldSeqs).toEqual([Number(first.seq), Number(second.seq)])
    expect(session.surface.nodes.map(Number)).toEqual([Number(lod2[0].seq)])
    const messages = session.deriveMessages()
    expect((messages[0] as any).content).toEqual([{ type: 'text', text: '<lod2>FIRST FROZEN BATCH</lod2>' }])
    // Append-only history: both original LOD1 cards remain in the log.
    expect(events.some(event => event.seq === Number(first.seq) || event.seq === Number(second.seq))).toBe(true)
    orchestrator.dispose()
  })

  it('emits each stable pre-bake signal once without calling a background model', async () => {
    const { session, guard } = await managedSession('orchestrator-prebake')
    appendRichTurn(session, 1, 1000)
    session.append('turn/start', { turn: 2 })
    const emitted: PrebakeRequest[] = []
    const { ctx, preStep } = createHarness()
    const orchestrator = makeOrchestrator(ctx, guard, {
      solverRules: { ...RULES },
      artifactSource: {
        list: () => [],
        listBakeTasks: () => emitted.map(request => ({
          kind: 'lod2' as const, key: request.key, targetLevel: request.targetLevel,
          parentFoldSeqs: [...request.parentFoldSeqs], parentCardIds: [...(request.parentCardIds ?? [])],
          status: 'waiting-cache' as const, elapsedMs: 0, attempts: 1,
        })),
      },
      onPrebakeRequest: request => {
        emitted.push(request)
        return { accepted: true, status: 'queued', key: request.key }
      },
    })
    orchestrator.attach(ctx)
    await preStep(session)
    expect((await session.readEvents()).some((event: any) => event.data?.source?.kind === 'ctxlod-lod1')).toBe(true)
    // Recursive settlement checks the newly created LOD1 layer in the same
    // pre-step and emits its L2 pre-bake request immediately.
    expect(emitted).toHaveLength(1)
    expect(emitted[0]).toMatchObject({ targetLevel: 2, sessionId: String(session.id) })
    await preStep(session)
    expect(emitted).toHaveLength(1)
    await preStep(session)
    expect(emitted).toHaveLength(1)
    orchestrator.dispose()
  })

  it('re-solves under a new config hash without re-rendering old frozen cards', async () => {
    const { session, data, guard } = await managedSession('orchestrator-config', 'old-config')
    appendRichTurn(session, 1, 3000)
    const fold = await commitLod1Fold({ session, startIndex: 0, endIndex: 3, configHash: 'old-config' })
    const foldEventBefore: any = (await session.readEvents())[Number(fold.seq)]
    session.append('turn/start', { turn: 2 })
    const { ctx, preStep } = createHarness(1_000_000_000)
    const orchestrator = makeOrchestrator(ctx, guard, { configHash: 'new-config' })
    orchestrator.attach(ctx)
    await preStep(session)
    await preStep(session)

    const events: any[] = await session.readEvents()
    const foldEventAfter = events[Number(fold.seq)]
    expect(foldEventAfter).toEqual(foldEventBefore)
    expect(foldEventAfter.data.source.configHash).toBe('old-config')
    const stateRecords = events.filter(event => event.type === 'plugin:ctxlod/state')
    expect(stateRecords[stateRecords.length - 1]?.data.activeConfigHash).toBe('new-config')
    expect(findStateRecord(events)?.activeConfigHash).toBe('new-config')
    expect(orchestrator.telemetry(session)?.configHash).toBe('new-config')

    const restored = restoreRealSession('orchestrator-config', data.events)
    const restoredGuard = new SessionGuard({ configHash: 'new-config', logger: { warn() {} } })
    expect(await restoredGuard.classify(restored.session)).toBe('managed')
    expect(restoredGuard.stateRecordOf(restored.session)?.activeConfigHash).toBe('new-config')
    orchestrator.dispose()
  })

  it('refreshes calibration/cache telemetry from committed assistant usage and invalidates hot boundary on replace', async () => {
    const { session, guard } = await managedSession('orchestrator-usage')
    const rich = appendRichBody(session, 1, 3000)
    const harness = createHarness()
    const boundaryCalls: Array<[string, number | null]> = []
    const orchestrator = makeOrchestrator(harness.ctx, guard, {
      artifactSource: {
        list: () => [],
        noteCachedBoundary: (sessionId, lastCachedNodeSeq) => { boundaryCalls.push([sessionId, lastCachedNodeSeq]) },
      },
    })
    orchestrator.attach(harness.ctx)
    await harness.preStep(session)
    orchestrator.recordRecall(session, [rich.userSeq])

    const messages = session.deriveMessages()
    const request = markAgentLoopRequest({
      provider: 'test-provider',
      model: 'test-model',
      sessionId: session.id,
      messages,
    } as GenerateOptions)
    harness.observeMainRequest(request)
    const lastSentSeq = Number(session.surface.nodes[session.surface.nodes.length - 1])
    const assistant = appendAssistantWithUsage(session, {
      inputTokens: 100,
      cacheReadTokens: 300,
      cacheWriteTokens: 100,
      outputTokens: 50,
    })
    await harness.emit('session/event', session, assistant)

    let telemetry = orchestrator.telemetry(session)
    expect(telemetry?.calibrator).toMatchObject({
      observedRequests: 1,
      recallCalls: 1,
      recalledRequests: 1,
      recallRate: 1,
    })
    expect(telemetry?.calibrator.cacheHitRate).toBeCloseTo(0.75, 10)
    expect(telemetry?.calibrator.billedCacheRatio).toBeCloseTo(0.6, 10)
    expect(telemetry?.lastCachedNodeSeq).toBe(lastSentSeq)
    expect(telemetry?.lastCachedIdx).toBe(session.surface.nodes.map(Number).indexOf(lastSentSeq))
    expect(boundaryCalls).toContainEqual([String(session.id), lastSentSeq])

    // The cached boundary lies inside turn 1. Once turn 1 becomes eligible
    // and is folded, the cached prefix is conservatively cut before the card.
    session.append('turn/end', { turn: 1, reason: { kind: 'completed' } })
    session.append('turn/start', { turn: 2 })
    await harness.preStep(session)
    expect((await session.readEvents()).some((event: any) => event.data?.source?.kind === 'ctxlod-lod1')).toBe(true)
    telemetry = orchestrator.telemetry(session)
    expect(telemetry?.lastCachedNodeSeq).toBeNull()
    expect(telemetry?.lastCachedIdx).toBeNull()
    expect(boundaryCalls.at(-1)?.[1]).toBeNull()
    orchestrator.dispose()
  })

  it('keeps the unchanged prefix boundary when a replace starting after index zero removes the cached tail', async () => {
    const { session, guard } = await managedSession('orchestrator-cache-prefix')
    appendRichTurn(session, 1, 3000)
    const oldFold = await commitLod1Fold({ session, startIndex: 0, endIndex: 3, configHash: 'cfg' })
    appendRichBody(session, 2, 3000)
    const harness = createHarness()
    const orchestrator = makeOrchestrator(harness.ctx, guard)
    orchestrator.attach(harness.ctx)
    await harness.preStep(session)

    harness.observeMainRequest(markAgentLoopRequest({
      provider: 'test-provider',
      model: 'test-model',
      sessionId: session.id,
      messages: session.deriveMessages(),
    } as GenerateOptions))
    const boundarySeq = Number(session.surface.nodes[session.surface.nodes.length - 1])
    // No cache counters reported: a successful request still anchors the prefix.
    const assistant = appendAssistantWithUsage(session, { inputTokens: 200, outputTokens: 10 })
    await harness.emit('session/event', session, assistant)
    expect(orchestrator.telemetry(session)?.lastCachedNodeSeq).toBe(boundarySeq)

    session.append('turn/end', { turn: 2, reason: { kind: 'completed' } })
    session.append('turn/start', { turn: 3 })
    await harness.preStep(session)
    const events: any[] = await session.readEvents()
    const newFold = events.find((event: any) =>
      event.data?.source?.kind === 'ctxlod-lod1' && Number(event.seq) !== Number(oldFold.seq))
    expect(newFold).toBeDefined()
    expect((newFold.data.source).coveredMinSeq).toBeGreaterThan(Number(oldFold.source.coveredMaxSeq))
    expect(orchestrator.telemetry(session)?.lastCachedNodeSeq).toBe(Number(oldFold.seq))
    expect(orchestrator.telemetry(session)?.lastCachedIdx).toBe(0)
    orchestrator.dispose()
  })

  it('wakes a cache-gated bake through the real commit path when the cached boundary starts null', async () => {
    const { session, guard, folds } = await managedLod1Session('orchestrator-wake-stale-baker-lane', 4)
    session.append('request/header', {
      header: {
        config: { provider: 'main-provider', model: 'main-model' },
        tools: [{ name: 'probe', description: 'probe', parameters: { type: 'object', properties: {} } }],
      },
      reason: 'initial',
    } as any)
    const fake = createFakeLlm({
      efforts: [],
      plan: successPlan(markdownAnswer('The stale waiter released the lane and the next bake completed.')),
    })
    const baker = new Lod2Baker({ llm: fake }, {
      logger: { warn() {} },
      maxRetries: 0,
      retryBaseDelayMs: 1,
      retryMaxDelayMs: 2,
    })
    let staleSettled = false
    try {
      const stale = baker.enqueue(
        makePrebakeRequest(session, [folds[0]!, folds[1]!]),
        { session, modelSelection: { provider: 'main-provider', model: 'main-model' } },
      )
      stale.then(() => { staleSettled = true }, () => { staleSettled = true })
      await waitFor(() => baker.listTasks(String(session.id)).some(task => task.status === 'waiting-cache'))
      const replacement: LodArtifact = {
        id: 'orchestrator-stale-parents-l2',
        level: 2,
        text: 'LOD2级归档，id：L2-1\nSTALE_PARENTS_REPLACED_BY_PRE_STEP',
        cardTokens: 30,
        sourceSpans: normalizeSourceSpans([
          ...folds[0]!.source.sourceSpans,
          ...folds[1]!.source.sourceSpans,
        ]),
        parentFoldSeqs: [Number(folds[0]!.seq), Number(folds[1]!.seq)],
      }
      const harness = createHarness()
      const orchestrator = makeOrchestrator(harness.ctx, guard, {
        artifactSource: {
          list: () => [replacement],
          noteCachedBoundary: (sessionId, lastCachedNodeSeq) => {
            baker.noteCachedBoundary(sessionId, lastCachedNodeSeq)
          },
        },
        solverRules: { ...RULES },
      })
      orchestrator.attach(harness.ctx)
      try {
        await harness.preStep(session)
        await waitFor(() => staleSettled)
        await expect(stale).resolves.toBeUndefined()
        const next = await baker.enqueue(
          makePrebakeRequest(session, [folds[2]!, folds[3]!]),
          {
            session,
            lastCachedNodeSeq: Number(folds[3]!.seq),
            modelSelection: { provider: 'main-provider', model: 'main-model' },
          },
        )
        expect(next?.level).toBe(2)
        expect(fake.calls).toHaveLength(1)
      } finally {
        orchestrator.dispose()
      }
    } finally {
      baker.dispose()
    }
  })

  it('prices artifact cardTokens through route k for selection but persists the baseline count', async () => {
    const { session, guard } = await managedSession('orchestrator-calibrated-artifact')
    const harness = createHarness()
    let bricks: LodArtifact[] = []
    const orchestrator = makeOrchestrator(harness.ctx, guard, {
      artifactSource: { list: () => bricks },
      solverRules: { ...RULES },
    })
    orchestrator.attach(harness.ctx)
    orchestrator.recordRecall(session, [])
    const calibrator = orchestrator.calibratorOf(session)
    expect(calibrator).toBeDefined()
    calibrator!.observe({
      weightedUnits: 100,
      imageCount: 0,
      usage: { inputTokens: 200, outputTokens: 0 },
    })
    expect(calibrator!.k).toBe(2)

    appendRichTurn(session, 1, 3000)
    const fold = await commitLod1Fold({ session, startIndex: 0, endIndex: 3, configHash: 'cfg' })
    session.append('turn/start', { turn: 2 })
    const base = fold.source.cardTokens

    // 1.25x baseline looks cheaper than the 2x-calibrated current card when
    // unpriced, but costs 2.5x after applying k and must be rejected.
    bricks = [{
      id: 'looks-profitable-uncalibrated',
      level: 2,
      text: '<lod2>too expensive after calibration</lod2>',
      cardTokens: Math.ceil(base * 1.25),
      sourceSpans: fold.source.sourceSpans,
      parentFoldSeqs: [Number(fold.seq)],
    }]
    await harness.preStep(session)
    expect((await session.readEvents()).some((event: any) => event.data?.source?.kind === 'ctxlod-lod2')).toBe(false)

    const goodBaseline = Math.max(1, Math.floor(base * 0.25))
    bricks = [{
      id: 'calibrated-profitable',
      level: 2,
      text: '<lod2>calibrated brick</lod2>',
      cardTokens: goodBaseline,
      sourceSpans: fold.source.sourceSpans,
      parentFoldSeqs: [Number(fold.seq)],
    }]
    await harness.preStep(session)
    const events: any[] = await session.readEvents()
    const lod2 = events.find((event: any) => event.data?.source?.kind === 'ctxlod-lod2')
    expect(lod2).toBeDefined()
    // Persisted source keeps the baseline count, not the k=2 priced view.
    expect(lod2.data.source.cardTokens).toBe(goodBaseline)
    expect(lod2.data.source.cardTokens).not.toBe(calibrator!.priceMeasured(goodBaseline))
    orchestrator.dispose()
  })

  it('excludes offloaded image placeholders from visual token calibration', () => {
    const attachment = {
      attachmentId: 'sha256:offloaded',
      mediaType: 'image/png',
      bytes: 128,
      width: 64,
      height: 48,
    }
    const weighed = weighGenerateOptions({
      provider: 'test-provider',
      model: 'test-model',
      messages: [{
        role: 'user',
        content: [
          { type: 'image', attachment, offloaded: true },
          { type: 'image', attachment: { ...attachment, attachmentId: 'sha256:live' } },
        ],
      }],
    } as GenerateOptions)
    expect(weighed.imageCount).toBe(1)
  })

  it('reports only returned page seqs to the recall callback', async () => {
    const { session } = await managedSession('orchestrator-recall-page')
    appendUserMessage(session, 'first')
    appendUserMessage(session, 'second')
    appendUserMessage(session, 'third')
    const calls: { requested: readonly number[]; returned: readonly number[] }[] = []
    const tool = createRecallTool({
      onRecalled: ({ requestedSeqs, returnedSeqs }) => {
        calls.push({ requested: requestedSeqs, returned: returnedSeqs })
      },
    })
    const result: any = await tool.execute(
      { seq: '0..3', limit: 2 },
      { agent: { session }, signal: new AbortController().signal } as any,
    )
    expect(calls).toHaveLength(1)
    expect(calls[0]?.requested).toEqual([0, 1, 2, 3])
    expect(calls[0]?.returned).toEqual(result.events.map((event: any) => event.seq))
    expect(calls[0]?.returned.length).toBeLessThanOrEqual(2)
  })

  it('emits the request-prefix fingerprint only through the debug logger', async () => {
    const { session, guard } = await managedSession('orchestrator-debug-prefix')
    const debug: string[] = []
    const info: string[] = []
    const harness = createHarness()
    const orchestrator = makeOrchestrator(harness.ctx, guard, {
      logger: {
        warn() {},
        info(message: string) { info.push(message) },
        debug(message: string) { debug.push(message) },
      },
    })
    try {
      ;(orchestrator as any).ensureState(session)
      ;(orchestrator as any).noteMainRequest({
        sessionId: session.id,
        system: 'SYSTEM_PREFIX',
        messages: [{ role: 'user', content: [{ type: 'text', text: 'hello' }] }],
      } as GenerateOptions)
      expect(debug.some(message => message.startsWith('ctxlod:request-prefix '))).toBe(true)
      expect(info.some(message => message.includes('ctxlod:request-prefix '))).toBe(false)
    } finally {
      orchestrator.dispose()
    }
  })

  it('keeps calibrated false when a committed response sample is too short to adopt', async () => {
    const { session, guard } = await managedSession('orchestrator-short-calibration')
    appendUserMessage(session, 'short')
    const harness = createHarness()
    const orchestrator = makeOrchestrator(harness.ctx, guard)
    orchestrator.attach(harness.ctx)
    try {
      await harness.preStep(session)
      harness.observeMainRequest(markAgentLoopRequest({
        provider: 'test-provider',
        model: 'test-model',
        sessionId: session.id,
        messages: session.deriveMessages(),
      } as GenerateOptions))
      const assistant = appendAssistantWithUsage(session, { inputTokens: 10, outputTokens: 5 })
      await harness.emit('session/event', session, assistant)
      const state = (orchestrator as any).states.get(String(session.id))
      expect(state.calibrator.telemetry().validSamples).toBe(0)
      expect(state.calibrated).toBe(false)
    } finally {
      orchestrator.dispose()
    }
  })

  it('only advances lastPersistedK after the calibration state record persists', async () => {
    const { session, guard } = await managedSession('orchestrator-calibration-persist-retry')
    const harness = createHarness()
    const orchestrator = makeOrchestrator(harness.ctx, guard)
    try {
      const state = (orchestrator as any).ensureState(session)
      ;(orchestrator as any).scheduleCalibrationPersist({} as any, state)
      await state.calibrationPersist
      expect(state.lastPersistedK).toBeUndefined()
      ;(orchestrator as any).scheduleCalibrationPersist(session, state)
      await state.calibrationPersist
      expect(state.lastPersistedK).toBeCloseTo(state.calibrator.k, 10)
    } finally {
      orchestrator.dispose()
    }
  })

  it('builds one LOD1 id/index context per snapshot and reuses it for every brick view', async () => {
    const { session, guard } = await managedSession('orchestrator-lod1-id-context')
    appendUserMessage(session, 'id context fixture')
    const views = [1, 2].map(turn => ({
      record: {
        turnStartSeq: turn, turnEndSeq: turn + 1,
        sourceSpans: [[turn, turn + 1]], cardId: 'L1-' + String(turn),
      },
      effectiveCardTokens: 10,
      effectiveText: 'fake effective ' + String(turn),
      hasTurnSummary: false,
      status: 'ready',
    }))
    const harness = createHarness()
    const contextBuild = vi.spyOn(turnIndex, 'buildLod1CardIdContext')
    const idLookup = vi.spyOn(turnIndex, 'lod1CardIdForTurn')
    const orchestrator = makeOrchestrator(harness.ctx, guard, {
      brickSource: { list: () => views } as any,
    })
    orchestrator.attach(harness.ctx)
    try {
      await harness.preStep(session)
      expect(contextBuild).toHaveBeenCalledTimes(1)
      expect(idLookup).toHaveBeenCalledTimes(2)
      for (const call of idLookup.mock.calls) expect(call[2]).toBe(contextBuild.mock.results[0]?.value)
    } finally {
      contextBuild.mockRestore()
      idLookup.mockRestore()
      orchestrator.dispose()
    }
  })

  it('passes the event snapshot to logical-turn coalescing during stall diagnostics', async () => {
    const { session, guard } = await managedSession('orchestrator-stall-events-passed')
    appendUserMessage(session, 'snapshot for coalesce diagnostics')
    const harness = createHarness()
    const orchestrator = makeOrchestrator(harness.ctx, guard)
    orchestrator.attach(harness.ctx)
    const coalesce = vi.spyOn(solver, 'coalesceLogicalTurnBlocks')
    try {
      await harness.preStep(session)
      expect(coalesce).toHaveBeenCalled()
      const latest = await session.readEvents()
      const lastCall = coalesce.mock.calls.at(-1)
      expect(lastCall?.[1]).toEqual(latest)
    } finally {
      coalesce.mockRestore()
      orchestrator.dispose()
    }
  })
})
