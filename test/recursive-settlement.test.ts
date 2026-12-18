import { createHash } from 'node:crypto'
import { describe, expect, it } from 'vitest'
import type { GenerateOptions, ToolSchema } from '@deepseek-ai/dsh-llm'
import { markAgentLoopRequest } from '@deepseek-ai/dsh-llm'
import type { Session } from '@deepseek-ai/dsh-session'
import { Orchestrator, type OrchestratorOptions } from '../src/host/orchestrator.js'
import { SessionGuard } from '../src/host/guard.js'
import { commitHigherLodFold, commitLod1Fold } from '../src/host/commit.js'
import { Lod2Baker } from '../src/host/baker.js'
import { normalizeSourceSpans, planFoldSpan } from '../src/core/spans.js'
import { estimateTokens } from '../src/core/tokens.js'
import type { PrebakeRequest, SolverRules } from '../src/core/solver.js'
import type { LodArtifact, Lod1BrickView } from '../src/types.js'
import type { Lod1BrickSource, Lod1SegmentReplacement } from '../src/host/turn-summarizer.js'
import {
  appendAssistantMessage,
  appendUserMessage,
  createRealSession,
  reasoningBlock,
  restoreRealSession,
} from './fixtures.js'
import {
  createFakeLlm,
  emitPreStep,
  markdownAnswer,
  orchestrationContext,
  successPlan,
  waitFor,
} from './baker-helpers.js'

const TOOL: ToolSchema = {
  name: 'probe',
  description: 'probe tool',
  parameters: { type: 'object', properties: {} },
}

function sha256Json(value: unknown): string {
  return createHash('sha256').update(JSON.stringify(value), 'utf8').digest('hex')
}

async function managedSession(id: string) {
  const created = createRealSession(id)
  const guard = new SessionGuard({ configHash: 'cfg', logger: { warn() {} } })
  guard.noteSessionCreated(created.session)
  const label = await guard.classify(created.session)
  if (label !== 'managed') throw new Error('test session was not admitted: ' + label)
  return { ...created, guard }
}

function addClosedTurn(session: Session, turn: number, body = 'seed'): void {
  session.append('turn/start', { turn } as any)
  appendUserMessage(session, 'user turn ' + String(turn) + ' ' + body)
  appendAssistantMessage(session, 'assistant turn ' + String(turn) + ' ' + body)
  session.append('turn/end', { turn, reason: { kind: 'completed' } } as any)
}

function addClosedTurns(session: Session, fromTurn: number, count: number, body = 'seed'): void {
  for (let offset = 0; offset < count; offset += 1) {
    addClosedTurn(session, fromTurn + offset, body + ' ' + String(offset))
  }
}

function addRichClosedTurn(session: Session, turn: number, chars = 4000): any {
  session.append('turn/start', { turn } as any)
  appendUserMessage(session, 'rich raw task turn ' + String(turn))
  const assistant = appendAssistantMessage(session, [
    reasoningBlock('R'.repeat(chars)),
    { type: 'text', text: 'I will inspect then answer.' },
  ])
  session.append('turn/end', { turn, reason: { kind: 'completed' } } as any)
  return assistant
}

function prebuiltL1(fill: string): string {
  return 'LOD1级归档，id：未分配\n原始步骤seq范围：0-0\n' + fill
}

async function commitOldL1Folds(session: Session, fills: readonly string[]) {
  const folds = []
  for (let index = 0; index < fills.length; index += 1) {
    const events = await session.readEvents()
    const surfaceNodes = [...session.surface.nodes].map(Number)
    const plan = planFoldSpan({ events, surfaceNodes }, index, index + 1)
    folds.push(await commitLod1Fold({
      session,
      startIndex: index,
      endIndex: index + 1,
      configHash: 'cfg',
      prebuilt: { text: prebuiltL1(fills[index] as string), rawTokens: 1, sourceSpans: plan.sourceSpans },
    }))
  }
  return folds
}

function artifactFor(
  id: string,
  level: number,
  cardId: string,
  parents: readonly { readonly seq: any; readonly source: { readonly sourceSpans: readonly (readonly [number, number])[] } }[],
  cardTokens: number,
): LodArtifact {
  return {
    id,
    level,
    cardId,
    text: 'LOD' + String(level) + '级归档，id：' + cardId + '\n原始步骤seq范围：0-0\n' + 'summary ' + id,
    cardTokens,
    sourceSpans: normalizeSourceSpans(parents.flatMap(parent =>
      parent.source.sourceSpans.map(([start, end]) => [start, end] as [number, number]))),
    parentFoldSeqs: parents.map(parent => Number(parent.seq)),
  }
}

function tinyRules(overrides: Partial<SolverRules>): Partial<SolverRules> {
  return {
    lod0PrebakeTokens: 1,
    lod0ReplaceTokens: 1,
    lod1PrebakeTokens: 1_000_000,
    lod1ReplaceTokens: 1_000_000,
    lod2PlusPrebakeTokens: 1_000_000,
    lod2PlusReplaceTokens: 1_000_000,
    emergencyCeilingRatio: 0.85,
    turnSummaryThresholdTokens: 1_000_000,
    ...overrides,
  }
}

async function fireMainRequest(
  bus: any,
  session: Session,
  provider = 'main-provider',
  model = 'main-model',
): Promise<void> {
  const options = markAgentLoopRequest({
    provider,
    model,
    sessionId: session.id,
    messages: session.deriveMessages(),
  } as GenerateOptions)
  for (const listener of bus.listeners('llm/stream')) {
    await listener(options, () => (async function* () {})())
  }
}

function appendUsageAssistant(session: Session): any {
  return session.append('assistant/message', {
    turn: 1,
    step: 1,
    message: {
      id: 'usage-assistant-' + String(session.seq),
      role: 'assistant',
      content: [{ type: 'text', text: 'usage marker' }],
      source: { kind: 'model', provider: 'main-provider', model: 'main-model' },
    },
    stream: [],
    usage: { inputTokens: 100, outputTokens: 10 },
  } as any, { surfaceOp: 'append' }) as any
}

async function notifySessionEvent(bus: any, session: Session, event: any): Promise<void> {
  for (const listener of bus.listeners('session/event')) {
    await listener(session, event)
  }
}

async function recordCachedMainRequest(bus: any, session: Session): Promise<number> {
  const boundary = Number(session.surface.nodes[session.surface.nodes.length - 1])
  await fireMainRequest(bus, session)
  const usage = appendUsageAssistant(session)
  await notifySessionEvent(bus, session, usage)
  return boundary
}

function kindsOnSurface(session: Session, events: readonly any[]): string[] {
  return session.surface.nodes.map(seq => String(events[Number(seq)]?.data?.source?.kind ?? ''))
}

function surfaceEvent(session: Session, events: readonly any[], seq: any): any {
  return events[Number(seq)]
}

function attachOrchestrator(
  ctx: any,
  guard: SessionGuard,
  rules: Partial<SolverRules>,
  extra: Partial<OrchestratorOptions> = {},
): Orchestrator {
  const orchestrator = new Orchestrator(ctx, {
    configHash: 'cfg',
    guard,
    logger: ctx.logger,
    solverRules: rules,
    ...extra,
  })
  orchestrator.attach(ctx)
  return orchestrator
}

interface FormalCascadeSetup {
  session: Session
  data: any
  guard: SessionGuard
  folds: Awaited<ReturnType<typeof commitLod1Fold>>[]
  rules: Partial<SolverRules>
  readyL2: LodArtifact
  bus: any
  ctx: any
  warnings: string[]
  oldTail: { userSeq: number; assistantSeq: number }
}

async function buildFormalCascade(id: string): Promise<FormalCascadeSetup> {
  const { session, data, guard } = await managedSession(id)
  addClosedTurns(session, 1, 3, 'formal seed')
  const folds = await commitOldL1Folds(session, [
    'A'.repeat(240),
    'A'.repeat(180),
    'A'.repeat(100),
  ])
  addRichClosedTurn(session, 4)
  addClosedTurn(session, 5, 'new raw turn that stays on the surface')
  const events = await session.readEvents()
  const tailUser = events.find((event: any) => event.type === 'user/message'
    && JSON.stringify(event.data?.content).includes('user turn 5')) as any
  const tailAssistant = events.find((event: any) => event.type === 'assistant/message'
    && JSON.stringify(event.data?.message?.content).includes('assistant turn 5')) as any
  const t0 = folds[0]!.source.cardTokens
  const t1 = folds[1]!.source.cardTokens
  const t2 = folds[2]!.source.cardTokens
  const prefix = t0 + t1
  const oldTotal = prefix + t2
  const readyL2 = artifactFor('ready-l2-old-prefix', 2, 'L2-1', [folds[0]!, folds[1]!], Math.max(1, Math.floor(prefix / 4)))
  const rules = tinyRules({
    lod0PrebakeTokens: 1,
    lod0ReplaceTokens: 1,
    lod1PrebakeTokens: prefix,
    lod1ReplaceTokens: oldTotal + 1,
  })
  const { ctx, bus, warnings } = orchestrationContext({}, 1_000_000)
  return {
    session,
    data,
    guard,
    folds,
    rules,
    readyL2,
    bus,
    ctx,
    warnings,
    oldTail: { userSeq: Number(tailUser.seq), assistantSeq: Number(tailAssistant.seq) },
  }
}

interface SegmentCaseSetup {
  session: Session
  data: any
  guard: SessionGuard
  folds: Awaited<ReturnType<typeof commitLod1Fold>>[]
  segmentEventSeq: number
  readyL2: LodArtifact | undefined
  rules: Partial<SolverRules>
  bus: any
  ctx: any
  warnings: string[]
  emitted: PrebakeRequest[]
  sourceA1: number
  sourceA2: number
}

async function buildSegmentCase(id: string, mode: 'replace' | 'below-prebake'): Promise<SegmentCaseSetup> {
  const { session, data, guard } = await managedSession(id)
  addClosedTurns(session, 1, 3, 'segment seed')
  const folds = await commitOldL1Folds(session, [
    'A'.repeat(240),
    'A'.repeat(180),
    'A'.repeat(100),
  ])
  const formal = folds.reduce((sum, fold) => sum + fold.source.cardTokens, 0)
  const turnStart = session.append('turn/start', { turn: 6 } as any)
  appendUserMessage(session, 'ACTIVE_SUPER_TURN_USER_MUST_STAY')
  const a1 = appendAssistantMessage(session, 'open super-turn raw step one ' + 'S'.repeat(30))
  const a2 = appendAssistantMessage(session, 'open super-turn raw step two ' + 'T'.repeat(30))
  const eventsBefore = await session.readEvents()
  const surfaceBefore = session.surface.nodes.map(Number)
  const startIndex = surfaceBefore.indexOf(Number(a1.seq))
  const endIndex = surfaceBefore.indexOf(Number(a2.seq))
  const plan = planFoldSpan({ events: eventsBefore, surfaceNodes: surfaceBefore }, startIndex, endIndex)
  if (plan.startIndex !== startIndex || plan.endIndex !== endIndex) {
    throw new Error('segment fixture range did not stay dense')
  }
  const segmentText = 'LOD1级阶段归档，id：S6-1（不含开头用户提问）\n'
    + 'SEGMENT_SUMMARY_BODY ' + 'B'.repeat(140)
  const segmentTokens = estimateTokens(segmentText)
  const prefix = folds[0]!.source.cardTokens + folds[1]!.source.cardTokens
  const rules = mode === 'replace'
    ? tinyRules({
        lod0PrebakeTokens: 1,
        lod0ReplaceTokens: 1,
        lod1PrebakeTokens: prefix,
        lod1ReplaceTokens: formal + 1,
      })
    : tinyRules({
        lod0PrebakeTokens: 1,
        lod0ReplaceTokens: 1,
        lod1PrebakeTokens: formal + Math.max(1, Math.floor(segmentTokens / 2)),
        lod1ReplaceTokens: formal + segmentTokens + 1,
      })
  const readyL2 = mode === 'replace'
    ? artifactFor('ready-l2-before-segment', 2, 'L2-1', [folds[0]!, folds[1]!], Math.max(1, Math.floor(prefix / 4)))
    : undefined
  const segment: Lod1SegmentReplacement = {
    key: 'segment-s6-1',
    turnStartSeq: Number(turnStart.seq),
    segmentId: 'S6-1',
    startSeq: Number(a1.seq),
    endSeq: Number(a2.seq),
    sourceSpans: normalizeSourceSpans(plan.sourceSpans),
    text: segmentText,
    rawTokens: 1,
    hasTurnSummary: true,
  }
  const brickSource: Lod1BrickSource = {
    list: () => [] as Lod1BrickView[],
    listReadySegments: () => [segment],
  }
  const emitted: PrebakeRequest[] = []
  const { ctx, bus, warnings } = orchestrationContext({}, 1_000_000)
  const orchestrator = attachOrchestrator(ctx, guard, rules, {
    brickSource,
    ...(readyL2 === undefined ? {} : {
      artifactSource: { list: (sessionId: string) => sessionId === String(session.id) ? [readyL2] : [] },
    }),
    onPrebakeRequest: request => { emitted.push(request) },
  })
  try {
    await emitPreStep(bus, session)
  } finally {
    orchestrator.dispose()
  }
  const events = await session.readEvents()
  const segmentEvent = events.find((event: any) => event.data?.source?.kind === 'ctxlod-segment') as any
  if (segmentEvent === undefined) throw new Error('segment fixture did not commit S6-1')
  return {
    session,
    data,
    guard,
    folds,
    segmentEventSeq: Number(segmentEvent.seq),
    readyL2,
    rules,
    bus,
    ctx,
    warnings,
    emitted,
    sourceA1: Number(a1.seq),
    sourceA2: Number(a2.seq),
  }
}

describe('bottom-up recursive level settlement', () => {
  it('settles L0 -> L1 -> L2 in one pre-step and rolls the cached prefix back', async () => {
    const setup = await buildFormalCascade('recursive-l0-l1-l2')
    const emitted: PrebakeRequest[] = []
    const orchestrator = attachOrchestrator(setup.ctx, setup.guard, setup.rules, {
      artifactSource: {
        list: (sessionId: string) => sessionId === String(setup.session.id) ? [setup.readyL2] : [],
      },
      onPrebakeRequest: request => { emitted.push(request) },
    })
    try {
      setup.session.append('turn/start', { turn: 6 } as any)
      appendAssistantMessage(setup.session, 'open turn protected material ' + 'P'.repeat(40))
      // Initialize the orchestrator state without feeding usage that would move
      // the calibrator away from the deterministic k=1 fixture thresholds.
      ;(orchestrator as any).ensureState(setup.session)
      ;(orchestrator as any).states.get(String(setup.session.id)).lastCachedNodeSeq = setup.oldTail.assistantSeq
      expect(orchestrator.telemetry(setup.session)?.lastCachedNodeSeq).toBe(setup.oldTail.assistantSeq)

      await emitPreStep(setup.bus, setup.session)
      const events: any[] = await setup.session.readEvents()
      const surface = setup.session.surface.nodes.map(Number)
      const first = surfaceEvent(setup.session, events, surface[0])
      expect(first?.data?.source?.kind).toBe('ctxlod-lod2')
      expect(first.data.source.parentFoldSeqs).toEqual([
        Number(setup.folds[0]!.seq),
        Number(setup.folds[1]!.seq),
      ])
      // [L2 | remaining old L1 | new L1 | remaining raw turns]
      expect(surface).toContain(Number(setup.folds[2]!.seq))
      const newL1 = events.find((event: any) =>
        event.data?.source?.kind === 'ctxlod-lod1'
        && ![Number(setup.folds[0]!.seq), Number(setup.folds[1]!.seq), Number(setup.folds[2]!.seq)].includes(Number(event.seq))) as any
      expect(newL1).toBeDefined()
      expect(surface.indexOf(Number(first.seq))).toBeLessThan(surface.indexOf(Number(setup.folds[2]!.seq)))
      expect(surface.indexOf(Number(setup.folds[2]!.seq))).toBeLessThan(surface.indexOf(Number(newL1.seq)))
      expect(surface).toContain(setup.oldTail.userSeq)
      expect(surface).toContain(setup.oldTail.assistantSeq)
      expect(first.data.source.parentFoldSeqs).not.toContain(Number(newL1.seq))
      expect(orchestrator.telemetry(setup.session)?.lastCachedNodeSeq).toBeNull()
      expect(emitted).toEqual([])
    } finally {
      orchestrator.dispose()
    }
  })

  it('counts ctxlod-segment toward LOD1 replace pressure without using it as an L2 parent', async () => {
    const setup = await buildSegmentCase('recursive-segment-pressure', 'replace')
    const events: any[] = await setup.session.readEvents()
    const surface = setup.session.surface.nodes.map(Number)
    const first = surfaceEvent(setup.session, events, surface[0])
    expect(first?.data?.source?.kind).toBe('ctxlod-lod2')
    expect(first.data.source.parentFoldSeqs).toEqual([
      Number(setup.folds[0]!.seq),
      Number(setup.folds[1]!.seq),
    ])
    expect(first.data.source.parentFoldSeqs).not.toContain(setup.segmentEventSeq)
    expect(surface).toContain(Number(setup.folds[2]!.seq))
    expect(surface).toContain(setup.segmentEventSeq)
    expect(surface.indexOf(Number(first.seq))).toBeLessThan(surface.indexOf(setup.segmentEventSeq))
    expect(events[setup.segmentEventSeq].data.source.kind).toBe('ctxlod-segment')
    expect(events[setup.segmentEventSeq].data.content[0].text).toContain('SEGMENT_SUMMARY_BODY')
    expect(setup.emitted).toEqual([])
  })

  it('does not include a surface ctxlod-segment in LOD2 pre-bake parents below the formal P1 line', async () => {
    const setup = await buildSegmentCase('recursive-segment-not-parent', 'below-prebake')
    const events: any[] = await setup.session.readEvents()
    expect(events.some((event: any) => event.data?.source?.kind === 'ctxlod-lod2')).toBe(false)
    expect(setup.emitted).toEqual([])
    expect(setup.session.surface.nodes.map(Number)).toContain(setup.segmentEventSeq)
    expect(events[setup.segmentEventSeq].data.source.kind).toBe('ctxlod-segment')
  })

  it('emits the L2 pre-bake in the same pre-step and waits for the new L1 cache boundary before a hot bake', async () => {
    const { session, data, guard } = await managedSession('recursive-formal-prebake')
    session.append('turn/start', { turn: 1 } as any)
    appendUserMessage(session, 'old formal LOD1 turn ' + 'u'.repeat(120))
    session.append('request/header', {
      header: { config: { provider: 'main-provider', model: 'main-model' }, tools: [TOOL] },
      reason: 'initial',
    } as any)
    appendAssistantMessage(session, 'old formal answer ' + 'a'.repeat(120))
    session.append('turn/end', { turn: 1, reason: { kind: 'completed' } } as any)
    const oldSurface = [...session.surface.nodes].map(Number)
    const oldPlan = planFoldSpan({ events: await session.readEvents(), surfaceNodes: oldSurface }, 0, 1)
    const oldFold = await commitLod1Fold({
      session,
      startIndex: 0,
      endIndex: 1,
      configHash: 'cfg',
      prebuilt: { text: prebuiltL1('old L1 ' + 'O'.repeat(140)), rawTokens: 1, sourceSpans: oldPlan.sourceSpans },
    })
    session.append('turn/start', { turn: 2 } as any)
    appendUserMessage(session, 'fresh formal raw turn')
    const turnAssistant = appendAssistantMessage(session, [
      reasoningBlock('R'.repeat(4000)),
      { type: 'text', text: 'fresh formal answer' },
    ])
    const rules = tinyRules({
      lod0PrebakeTokens: 1,
      lod0ReplaceTokens: 1,
      lod1PrebakeTokens: oldFold.source.cardTokens + 1,
      lod1ReplaceTokens: 1_000_000,
    })
    const fake = createFakeLlm({
      efforts: [],
      plan: successPlan(markdownAnswer('Hot recursive L2 summary completed.')),
    })
    const { ctx, bus, warnings } = orchestrationContext(fake, 1_000_000)
    const requests: PrebakeRequest[] = []
    const triggers: any[] = []
    const baker = new Lod2Baker(ctx, {
      guard,
      logger: ctx.logger,
      maxRetries: 0,
      retryBaseDelayMs: 1,
      retryMaxDelayMs: 2,
    })
    baker.attach(ctx)
    const orchestrator = attachOrchestrator(ctx, guard, rules, {
      artifactSource: baker,
      onPrebakeRequest: (request, trigger) => {
        requests.push(request)
        triggers.push(trigger)
        void baker.enqueue(request, trigger)
      },
    })
    try {
      ;(orchestrator as any).ensureState(session)
      ;(orchestrator as any).states.get(String(session.id)).lastCachedNodeSeq = Number(turnAssistant.seq)
      expect(orchestrator.telemetry(session)?.lastCachedNodeSeq).toBe(Number(turnAssistant.seq))
      session.append('turn/end', { turn: 2, reason: { kind: 'completed' } } as any)

      await emitPreStep(bus, session, { provider: 'main-provider', model: 'main-model' })
      expect(requests).toHaveLength(1)
      expect(requests[0]).toMatchObject({ targetLevel: 2, reason: 'brick-target' })
      const events: any[] = await session.readEvents()
      const newFold = events.find((event: any) =>
        event.data?.source?.kind === 'ctxlod-lod1' && Number(event.seq) !== Number(oldFold.seq)) as any
      expect(newFold).toBeDefined()
      expect(requests[0]!.parentFoldSeqs).toContain(Number(newFold.seq))
      expect(Number(newFold.seq)).toBeGreaterThan(Number(triggers[0].lastCachedNodeSeq))
      expect(orchestrator.telemetry(session)?.lastCachedNodeSeq).toBe(Number(oldFold.seq))

      // No cold read: the baker must hold until the main request that includes
      // the freshly committed L1 has been acknowledged as cached.
      await new Promise<void>(resolve => setTimeout(resolve, 30))
      expect(fake.calls).toHaveLength(0)
      const boundaryAfter = await recordCachedMainRequest(bus, session)
      expect(boundaryAfter).toBeGreaterThanOrEqual(Number(newFold.seq))
      await waitFor(() => fake.calls.length === 1)
      expect(fake.calls[0]?.options?.purpose).toBe('ctxlod-lod2')
      expect(warnings.filter(line => line.includes('ctxlod:') && line.includes('failed'))).toEqual([])
      expect(data.events.length).toBeGreaterThan(events.length)
    } finally {
      orchestrator.dispose()
      baker.dispose()
    }
  })

  it('recurses L0 -> L1 -> L2 -> L3 without a round cap and terminates above max level', async () => {
    const { session, guard } = await managedSession('recursive-three-levels')
    addClosedTurns(session, 1, 6, 'chain seed')
    const folds = await commitOldL1Folds(session, [
      'A'.repeat(220), 'A'.repeat(190), 'A'.repeat(160),
      'A'.repeat(230), 'A'.repeat(180), 'A'.repeat(110),
    ])
    const oldL2Tokens = [10, 8, 4]
    const oldL2 = []
    for (let index = 0; index < 3; index += 1) {
      const artifact = artifactFor(
        'old-l2-' + String(index),
        2,
        'L2-' + String(index + 1),
        [folds[index]!],
        oldL2Tokens[index] as number,
      )
      oldL2.push(await commitHigherLodFold({
        session,
        startIndex: index,
        endIndex: index,
        configHash: 'cfg',
        artifact,
      }))
    }
    const p1 = folds[3]!.source.cardTokens + folds[4]!.source.cardTokens
    const oldL1Total = p1 + folds[5]!.source.cardTokens
    const readyL2 = artifactFor('chain-ready-l2', 2, 'L2-4', [folds[3]!, folds[4]!], 2)
    const readyL3 = artifactFor('chain-ready-l3', 3, 'L3-1', [oldL2[0] as any, oldL2[1] as any], 1)
    const rules = tinyRules({
      lod0PrebakeTokens: 1,
      lod0ReplaceTokens: 1,
      lod1PrebakeTokens: p1,
      lod1ReplaceTokens: oldL1Total + 1,
      lod2PlusPrebakeTokens: 18,
      lod2PlusReplaceTokens: 23,
    })
    addRichClosedTurn(session, 7)
    const { ctx, bus, warnings } = orchestrationContext({}, 1_000_000)
    const emitted: PrebakeRequest[] = []
    const orchestrator = attachOrchestrator(ctx, guard, rules, {
      artifactSource: {
        list: (sessionId: string) => sessionId === String(session.id) ? [readyL2, readyL3] : [],
      },
      onPrebakeRequest: request => { emitted.push(request) },
    })
    try {
      await emitPreStep(bus, session)
      const events: any[] = await session.readEvents()
      const surface = session.surface.nodes.map(Number)
      const first = surfaceEvent(session, events, surface[0])
      expect(first?.data?.source?.kind).toBe('ctxlod-lod3')
      expect(first.data.source.parentFoldSeqs).toEqual([
        Number(oldL2[0]!.seq), Number(oldL2[1]!.seq),
      ])
      expect(surface).toContain(Number(oldL2[2]!.seq))
      const newL2 = events.find((event: any) =>
        event.data?.source?.kind === 'ctxlod-lod2'
        && !oldL2.some(fold => Number(fold.seq) === Number(event.seq))) as any
      expect(newL2).toBeDefined()
      expect(newL2.data.source.parentFoldSeqs).toEqual([
        Number(folds[3]!.seq), Number(folds[4]!.seq),
      ])
      expect(surface).toContain(Number(newL2.seq))
      expect(surface.indexOf(Number(first.seq))).toBeLessThan(surface.indexOf(Number(newL2.seq)))
      const newL1 = events.find((event: any) =>
        event.data?.source?.kind === 'ctxlod-lod1'
        && !folds.some(fold => Number(fold.seq) === Number(event.seq))) as any
      expect(newL1).toBeDefined()
      expect(surface).toContain(Number(newL1.seq))
      expect(emitted).toEqual([])
      expect(warnings.filter(line => line.includes('ctxlod:stall-detected'))).toEqual([])
    } finally {
      orchestrator.dispose()
    }
  })

  it('still advances L1 -> L2 when LOD0 is below its replace line', async () => {
    const { session, guard } = await managedSession('recursive-l0-idle')
    addClosedTurns(session, 1, 3, 'idle seed')
    const folds = await commitOldL1Folds(session, [
      'A'.repeat(240), 'A'.repeat(180), 'A'.repeat(100),
    ])
    const prefix = folds[0]!.source.cardTokens + folds[1]!.source.cardTokens
    const total = prefix + folds[2]!.source.cardTokens
    const readyL2 = artifactFor('idle-ready-l2', 2, 'L2-1', [folds[0]!, folds[1]!], Math.max(1, Math.floor(prefix / 4)))
    const rules = tinyRules({
      lod0PrebakeTokens: 1_000_000,
      lod0ReplaceTokens: 1_000_000,
      lod1PrebakeTokens: prefix,
      lod1ReplaceTokens: total,
    })
    const { ctx, bus } = orchestrationContext({}, 1_000_000)
    const orchestrator = attachOrchestrator(ctx, guard, rules, {
      artifactSource: {
        list: (sessionId: string) => sessionId === String(session.id) ? [readyL2] : [],
      },
    })
    try {
      await emitPreStep(bus, session)
      const events: any[] = await session.readEvents()
      const surface = session.surface.nodes.map(Number)
      expect(surfaceEvent(session, events, surface[0])?.data?.source?.kind).toBe('ctxlod-lod2')
      expect(surface).toContain(Number(folds[2]!.seq))
    } finally {
      orchestrator.dispose()
    }
  })

  it('keeps deriveMessages byte-identical across a simulated restart after recursive L1 + L2 settlement', async () => {
    const setup = await buildFormalCascade('recursive-restart-formal')
    const orchestrator = attachOrchestrator(setup.ctx, setup.guard, setup.rules, {
      artifactSource: {
        list: (sessionId: string) => sessionId === String(setup.session.id) ? [setup.readyL2] : [],
      },
    })
    try {
      await emitPreStep(setup.bus, setup.session)
      const events: any[] = await setup.session.readEvents()
      expect(events.filter((event: any) => event.data?.source?.kind === 'ctxlod-lod2')).toHaveLength(1)
      expect(events.filter((event: any) => event.data?.source?.kind === 'ctxlod-lod1')).toHaveLength(4)
      const hash = sha256Json(setup.session.deriveMessages())
      const restored = restoreRealSession('recursive-restart-formal', events)
      expect(sha256Json(restored.session.deriveMessages())).toBe(hash)
      expect(restored.session.surface.nodes.map(Number)).toEqual(setup.session.surface.nodes.map(Number))
    } finally {
      orchestrator.dispose()
    }
  })

  it('keeps deriveMessages byte-identical across a simulated restart after segment + L2 settlement', async () => {
    const setup = await buildSegmentCase('recursive-restart-segment', 'replace')
    const events: any[] = await setup.session.readEvents()
    expect(events.filter((event: any) => event.data?.source?.kind === 'ctxlod-lod2')).toHaveLength(1)
    const hash = sha256Json(setup.session.deriveMessages())
    const restored = restoreRealSession('recursive-restart-segment', events)
    expect(sha256Json(restored.session.deriveMessages())).toBe(hash)
    expect(restored.session.surface.nodes.map(Number)).toEqual(setup.session.surface.nodes.map(Number))
  })
})
