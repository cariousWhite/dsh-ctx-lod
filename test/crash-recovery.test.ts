import { describe, expect, it, vi } from 'vitest'
import type { Session } from '@deepseek-ai/dsh-session'
import { appendAssistantMessage, appendUserMessage, createRealSession, reasoningBlock } from './fixtures.js'
import { SessionGuard } from '../src/host/guard.js'
import { TurnSummarizer } from '../src/host/turn-summarizer.js'
import { restoredLod1Bricks, restoredTurnSegments, restoredTurnSummaries } from '../src/core/turn-summary.js'
import { indexTurns } from '../src/core/turn-index.js'
import { createFakeLlm, deferred, emitPreStep, orchestrationContext, successChunks } from './baker-helpers.js'
import { solve, type SolverBlock, type SolverRules } from '../src/core/solver.js'
import { commitLod1Fold } from '../src/host/commit.js'
import { Orchestrator } from '../src/host/orchestrator.js'
import { planFoldSpan, surfaceNodeBelongsToTurn } from '../src/core/spans.js'
import type { LodArtifact } from '../src/types.js'

async function managed(id: string) {
  const { session } = createRealSession(id)
  const guard = new SessionGuard({ configHash: 'cfg', logger: { warn() {} } })
  guard.noteSessionCreated(session)
  expect(await guard.classify(session)).toBe('managed')
  return { session, guard }
}
function addTurnStart(session: Session, n: number): number {
  return Number(session.append('turn/start', { turn: n } as any).seq)
}
async function waitUntil(check: () => Promise<boolean>): Promise<void> {
  for (let index = 0; index < 200; index += 1) {
    if (await check()) return
    await new Promise(resolve => setTimeout(resolve, 5))
  }
  throw new Error('timed out waiting for summary retry')
}

describe('crash recovery and natural numbering', () => {
  it('implicitly closes a missing turn/end, backfills L1-1 mechanically, and gives the next turn L1-2', async () => {
    const { session, guard } = await managed('crash-implicit-closure')
    const first = addTurnStart(session, 1)
    appendUserMessage(session, 'FIRST_EXPOSED_TURN')
    appendAssistantMessage(session, 'FIRST_WORK_BEFORE_POWER_LOSS')
    addTurnStart(session, 2)
    appendUserMessage(session, 'SECOND_EXPOSED_TURN')
    const turns = indexTurns(await session.readEvents())
    expect(turns[0]).toMatchObject({ ordinal: 1, startSeq: first, closed: true, closeReason: 'implicit' })
    const fake = createFakeLlm({ plan: async function* () { throw new Error('mechanical backfill must not call a model') } })
    const summarizer = new TurnSummarizer({ llm: fake as any }, { guard, configHash: 'cfg', logger: { warn() {} }, maxRetries: 0 })
    expect(await summarizer.replenishClosedTurns(session, await session.readEvents())).toBe(true)
    expect(fake.calls).toHaveLength(0)
    const bricks = restoredLod1Bricks(await session.readEvents())
    expect(bricks).toHaveLength(1)
    expect(bricks[0]).toMatchObject({ cardId: 'L1-1', turnStartSeq: first, turnSummaryStatus: 'not-needed' })
    expect(bricks[0]!.text.startsWith('LOD1级归档，id：L1-1\n')).toBe(true)
    expect(bricks[0]!.text).toContain('FIRST_WORK_BEFORE_POWER_LOSS')
    expect(bricks[0]!.text).not.toContain('SECOND_EXPOSED_TURN')
    appendAssistantMessage(session, 'SECOND_REPLY')
    const end = session.append('turn/end', { turn: 2, reason: { kind: 'completed' } } as any)
    await summarizer.handleTurnEnd(session, end as any)
    expect(restoredLod1Bricks(await session.readEvents()).map(item => item.cardId)).toEqual(['L1-1', 'L1-2'])
    summarizer.dispose()
  })

  it('does not revive a persisted pending segment from a dead process', async () => {
    const { session, guard } = await managed('crash-orphan-segment')
    addTurnStart(session, 1)
    appendUserMessage(session, 'OPEN_TURN_BEFORE_KILL')
    appendAssistantMessage(session, [reasoningBlock('R'.repeat(2_000)), { type: 'text', text: 'OPEN_TURN_WORK' }])
    const stepEnd = session.append('step/end', { turn: 1, step: 1 } as any)
    const blocked = deferred()
    const firstFake = createFakeLlm({ plan: async function* () { await blocked.promise; yield* successChunks('unused') } })
    const first = new TurnSummarizer({ llm: firstFake as any }, {
      guard, configHash: 'cfg', logger: { warn() {} }, maxRetries: 0,
      lod0PrebakeTokens: 1, minSegmentRawTokens: 1, thresholdTokens: 1_000_000,
    })
    await first.handleStepEnd(session, stepEnd as any)
    expect(restoredTurnSegments(await session.readEvents())).toHaveLength(1)
    first.dispose()
    blocked.resolve()
    const secondFake = createFakeLlm({ plan: async function* () { throw new Error('stale lock must not call a model') } })
    const second = new TurnSummarizer({ llm: secondFake as any }, { guard, configHash: 'cfg', logger: { warn() {} }, maxRetries: 0 })
    const events = await session.readEvents()
    expect(second.listReadySegments(session, events)).toEqual([])
    const state = (second as any).stateOf(String(session.id))
    expect([...state.segments.values()][0].record.status).toBe('failed')
    expect(await second.replenishClosedTurns(session, events)).toBe(false)
    expect(restoredLod1Bricks(await session.readEvents())).toHaveLength(0)
    expect(secondFake.calls).toHaveLength(0)
    second.dispose()
  })
  it('consumes a ready one-card left prefix after a new same-level sibling arrives', () => {
    const rules: SolverRules = {
      lod0PrebakeTokens: 10_000, lod0ReplaceTokens: 20_000,
      lod1PrebakeTokens: 700, lod1ReplaceTokens: 1_000,
      lod2PlusPrebakeTokens: 300, lod2PlusReplaceTokens: 500,
      emergencyCeilingRatio: 0.85, turnSummaryThresholdTokens: 80_000,
    }
    const blocks: SolverBlock[] = [
      { id: 'old', startIndex: 0, endIndex: 0, kind: 'artifact', level: 1, foldSeq: 10, currentTokens: 800, rawTokens: 800, sourceSpans: [[0, 0]], protected: false, zoomHeat: 0, turnStartSeq: 1, turnEndSeq: 2 },
      { id: 'new', startIndex: 1, endIndex: 1, kind: 'artifact', level: 1, foldSeq: 20, currentTokens: 300, rawTokens: 300, sourceSpans: [[2, 2]], protected: false, zoomHeat: 0, turnStartSeq: 3, turnEndSeq: 4 },
    ]
    const ready: LodArtifact = { id: 'ready-single', level: 2, cardId: 'L2-1', text: 'LOD2级归档，id：L2-1\nOLD', cardTokens: 20, sourceSpans: [[0, 0]], parentFoldSeqs: [10] }
    const decision = solve({ sessionId: 'prefix', blocks, nodeTokens: [800, 300], baseTokens: 0, contextWindow: 1_000_000, lastCachedIdx: null, availableArtifacts: [ready], measureLod1: () => ({ cardTokens: 10, rawTokens: 10 }), rules })
    expect(decision.actions).toHaveLength(1)
    expect(decision.actions[0]).toMatchObject({ kind: 'promote-artifact', targetLevel: 2, parentFoldSeqs: [10], artifact: { id: 'ready-single' } })
    expect(decision.prebakeRequests).toEqual([])
  })

  it('captures exactly one full snapshot for a no-op pre-step below every threshold', async () => {
    const { session, guard } = await managed('crash-single-snapshot')
    const start = addTurnStart(session, 1)
    const user = appendUserMessage(session, 'snapshot seed')
    appendAssistantMessage(session, 'snapshot reply')
    const endEvent = session.append('turn/end', { turn: 1, reason: { kind: 'completed' } } as any)
    const events = await session.readEvents()
    const surface = session.surface.nodes.map(Number)
    const indexes = surface.map((seq, index) => surfaceNodeBelongsToTurn(events, seq, start, Number(endEvent.seq)) ? index : -1).filter(index => index >= 0)
    const plan = planFoldSpan({ events, surfaceNodes: surface }, indexes[0]!, indexes[indexes.length - 1]!)
    expect(Number(user.seq)).toBeGreaterThan(start)
    await commitLod1Fold({ session, startIndex: plan.startIndex, endIndex: plan.endIndex, configHash: 'cfg' })
    addTurnStart(session, 2)
    appendUserMessage(session, 'ordinary small pre-step')
    const { ctx, bus } = orchestrationContext({}, 1_000_000)
    const orchestrator = new Orchestrator(ctx, {
      configHash: 'cfg', guard, logger: ctx.logger,
      solverRules: { lod0PrebakeTokens: 1_000_000, lod0ReplaceTokens: 2_000_000, lod1PrebakeTokens: 1_000_000, lod1ReplaceTokens: 2_000_000, lod2PlusPrebakeTokens: 1_000_000, lod2PlusReplaceTokens: 2_000_000 },
    })
    orchestrator.attach(ctx)
    const snapshotSpy = vi.spyOn(orchestrator as any, 'captureSettlementSnapshot')
    const readSpy = vi.spyOn(session, 'readEvents')
    await emitPreStep(bus, session)
    expect(snapshotSpy).toHaveBeenCalledTimes(1)
    expect(readSpy).toHaveBeenCalledTimes(1)
    orchestrator.dispose()
  })
  it('persists terminal failure, releases the mechanical L1, and gives a restarted process one fresh retry', async () => {
    const { session, guard } = await managed('crash-summary-retry')
    addTurnStart(session, 1)
    appendUserMessage(session, 'RETRYABLE_SUMMARY_TURN')
    session.append('request/header', {
      header: { config: { provider: 'test-provider', model: 'test-model' }, tools: [{ name: 'probe', description: 'probe', parameters: { type: 'object', properties: {} } }] },
      reason: 'initial',
    } as any)
    appendAssistantMessage(session, [reasoningBlock('R'.repeat(2_000)), { type: 'text', text: 'WORK_WORTH_SUMMARIZING' }])
    appendAssistantMessage(session, 'FINAL')
    const end = session.append('turn/end', { turn: 1, reason: { kind: 'completed' } } as any)
    const broken = createFakeLlm({ plan: async function* () { throw new Error('offline') } })
    const failedRun = new TurnSummarizer({ llm: broken as any }, {
      guard, configHash: 'cfg', logger: { warn() {} }, thresholdTokens: 10, maxRetries: 0,
    })
    await failedRun.handleTurnEnd(session, end as any)
    await new Promise(resolve => setTimeout(resolve, 20))
    const failedBricks = restoredLod1Bricks(await session.readEvents())
    expect(failedBricks).toHaveLength(1)
    expect(failedBricks[0]!.cardId).toBe('L1-1')
    expect(failedBricks[0]!.turnSummaryStatus).toBe('failed')
    failedRun.dispose()

    const healthy = createFakeLlm({ plan: async function* () { yield* successChunks('## 工作总览\nRESTARTED_SUMMARY') } })
    const restarted = new TurnSummarizer({ llm: healthy as any }, {
      guard, configHash: 'cfg', logger: { warn() {} }, thresholdTokens: 10, maxRetries: 0,
    })
    restarted.list(session, await session.readEvents())
    await waitUntil(async () => restoredTurnSummaries(await session.readEvents()).size === 1)
    expect(healthy.calls).toHaveLength(1)
    expect(restoredTurnSummaries(await session.readEvents()).values().next().value?.summaryMarkdown).toContain('RESTARTED_SUMMARY')
    restarted.dispose()
  })
  it('does not charge protected opaque context against the LOD0 raw replacement threshold', () => {
    const rules: SolverRules = {
      lod0PrebakeTokens: 100, lod0ReplaceTokens: 200,
      lod1PrebakeTokens: 1_000, lod1ReplaceTokens: 2_000,
      lod2PlusPrebakeTokens: 1_000, lod2PlusReplaceTokens: 2_000,
      emergencyCeilingRatio: 0.85, turnSummaryThresholdTokens: 80_000,
    }
    const raw: SolverBlock = { id: 'raw', startIndex: 0, endIndex: 0, kind: 'raw-turn', level: 0, currentTokens: 150, rawTokens: 150, sourceSpans: [[1, 2]], protected: false, zoomHeat: 0, turnStartSeq: 1, turnEndSeq: 2 }
    const opaque: SolverBlock = { id: 'opaque', startIndex: 1, endIndex: 1, kind: 'opaque', level: 0, currentTokens: 500, rawTokens: 500, sourceSpans: [[0, 0]], protected: true, zoomHeat: 0 }
    const decision = solve({ sessionId: 'lod0-opaque', blocks: [raw, opaque], nodeTokens: [150, 500], baseTokens: 0, contextWindow: 1_000_000, lastCachedIdx: null, availableArtifacts: [], measureLod1: () => ({ cardTokens: 10, rawTokens: 150 }), rules })
    expect(decision.actions).toEqual([])
    expect(decision.telemetry.layers.find(layer => layer.level === 0)?.tokens).toBe(150)
    expect(decision.telemetry.totalTokens).toBeGreaterThanOrEqual(650)
  })
  it('keeps L1-12 to the left of an already committed L1-13 when a descending batch is retried', async () => {
    const { session, guard } = await managed('natural-order-partial-retry')
    const ranges: Array<{ start: number; end: number }> = []
    for (let turn = 1; turn <= 13; turn += 1) {
      const start = addTurnStart(session, turn)
      appendUserMessage(session, 'question ' + String(turn))
      appendAssistantMessage(session, 'answer ' + String(turn))
      ranges.push({ start, end: Number(session.append('turn/end', { turn, reason: { kind: 'completed' } } as any).seq) })
    }
    async function commitTurn(turn: number): Promise<void> {
      const events = await session.readEvents()
      const surface = session.surface.nodes.map(Number)
      const range = ranges[turn - 1]!
      const indexes = surface.map((seq, index) => surfaceNodeBelongsToTurn(events, seq, range.start, range.end) ? index : -1).filter(index => index >= 0)
      const plan = planFoldSpan({ events, surfaceNodes: surface }, indexes[0]!, indexes[indexes.length - 1]!)
      await commitLod1Fold({ session, startIndex: plan.startIndex, endIndex: plan.endIndex, configHash: 'cfg' })
    }
    // The right action commits first, as in the descending batch. The left
    // action's retry must still be L1-12, not max(committed)+1.
    await commitTurn(13)
    await commitTurn(12)
    const events = await session.readEvents()
    const ids = session.surface.nodes.map(Number).map(seq => (events[seq]?.data as any)?.source)
      .filter(source => source?.kind === 'ctxlod-lod1').map(source => source.cardId)
    expect(ids).toEqual(['L1-12', 'L1-13'])
    expect(guard.isManaged(session)).toBe(true)
  })
})
