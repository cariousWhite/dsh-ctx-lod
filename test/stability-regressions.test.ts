import { describe, expect, it } from 'vitest'
import { validateJsonSchemaValue } from '@deepseek-ai/dsh-tools'
import type { GenerateOptions, ToolSchema } from '@deepseek-ai/dsh-llm'
import { markAgentLoopRequest } from '@deepseek-ai/dsh-llm'
import type { Session, SessionEvent } from '@deepseek-ai/dsh-session'
import { SessionGuard, findCalibrationFactor, safeAppendLodRecord } from '../src/host/guard.js'
import { Orchestrator } from '../src/host/orchestrator.js'
import { Lod2Baker, restoredLodArtifacts } from '../src/host/baker.js'
import { TurnSummarizer } from '../src/host/turn-summarizer.js'
import { commitLod1Fold } from '../src/host/commit.js'
import { solve, type SolverBlock, type SolverInput, type SolverRules } from '../src/core/solver.js'
import { parseLod2Output } from '../src/core/lod2.js'
import { RECALL_OUTPUT_SCHEMA, executeRecall } from '../src/host/recall.js'
import { restoredLod1Bricks, restoredTurnSummaries } from '../src/core/turn-summary.js'
import { estimateTokens } from '../src/core/tokens.js'
import { normalizeSourceSpans, type Span } from '../src/core/spans.js'
import type { PrebakeRequest } from '../src/core/solver.js'
import {
  appendAssistantMessage,
  appendUserMessage,
  createRealSession,
  reasoningBlock,
  restoreRealSession,
  textBlock,
} from './fixtures.js'
import {
  artifactEvents,
  createFakeLlm,
  emitPreStep,
  makePrebakeRequest,
  markdownAnswer,
  orchestrationContext,
  quietLogger,
  successChunks,
  waitFor,
} from './baker-helpers.js'

const TOOL: ToolSchema = {
  name: 'probe',
  description: 'probe tool',
  parameters: { type: 'object', properties: {} },
}

const RULES: SolverRules = {
  lod0PrebakeTokens: 150_000,
  lod0ReplaceTokens: 200_000,
  lod1PrebakeTokens: 75_000,
  lod1ReplaceTokens: 100_000,
  lod2PlusPrebakeTokens: 35_000,
  lod2PlusReplaceTokens: 50_000,
  emergencyCeilingRatio: 0.85,
  turnSummaryThresholdTokens: 80_000,
}

function levelBlocks(level: number, tokens: readonly number[]): SolverBlock[] {
  return tokens.map((currentTokens, index) => ({
    id: 'l' + String(level) + '-block-' + String(index),
    startIndex: index,
    endIndex: index,
    kind: 'artifact',
    level,
    foldSeq: 100 + index,
    cardId: 'L' + String(level) + '-' + String(index + 1),
    currentTokens,
    rawTokens: currentTokens,
    sourceSpans: [[index, index]],
    protected: false,
    zoomHeat: 0,
  }))
}

function nodeTokens(blocks: readonly SolverBlock[]): number[] {
  const tokens = new Array<number>(blocks.length).fill(0)
  for (const block of blocks) tokens[block.startIndex] = block.currentTokens
  return tokens
}

function spanUnion(blocks: readonly SolverBlock[], count: number): Span[] {
  return normalizeSourceSpans(blocks.slice(0, count).flatMap(block => block.sourceSpans))
}

function solverRun(blocks: readonly SolverBlock[], options: Partial<SolverInput> = {}): ReturnType<typeof solve> {
  return solve({
    sessionId: 'drift-test',
    mode: 'default',
    blocks,
    nodeTokens: nodeTokens(blocks),
    baseTokens: 0,
    contextWindow: 1_000_000,
    lastCachedIdx: null,
    availableArtifacts: [],
    measureLod1: () => ({ cardTokens: 10, rawTokens: 10 }),
    rules: RULES,
    ...options,
  })
}

describe('calibrated prefix tolerance locks L2+ pre-bake targets', () => {
  it('does not re-issue a wider L1->L2 request after k drifts from 1.0 to 0.89', () => {
    const scale = 0.89
    const scaled = [11, 1, 3, 3].map((count, group) => Array.from({ length: count }, () => {
      const base = group === 0 ? 6_600 : group === 1 ? 9_400 : group === 2 ? 1_000 : 12_000
      return Math.round(base * scale)
    }))
    const driftTokens = scaled.flat()
    expect(driftTokens.slice(0, 12).reduce((a, b) => a + b, 0)).toBe(72_980)
    expect(driftTokens.reduce((a, b) => a + b, 0)).toBe(107_690)
    const atOne = levelBlocks(1, [6_600, 6_600, 6_600, 6_600, 6_600, 6_600, 6_600, 6_600, 6_600, 6_600, 6_600, 9_400, 1_000, 1_000, 1_000, 12_000, 12_000, 12_000])
    const baseline = solverRun(atOne)
    expect(baseline.prebakeRequests).toHaveLength(1)
    expect(baseline.prebakeRequests[0]?.targetLevel).toBe(2)
    expect(baseline.prebakeRequests[0]?.parentFoldSeqs).toHaveLength(12)

    const driftBlocks = levelBlocks(1, driftTokens)
    const wider = solverRun(driftBlocks)
    expect(wider.prebakeRequests).toHaveLength(1)
    expect(wider.prebakeRequests[0]?.parentFoldSeqs).toHaveLength(15)
    const active = [{ targetLevel: 2, parentFoldSeqs: atOne.slice(0, 12).map(block => block.foldSeq as number) }]
    const locked = solverRun(driftBlocks, { activePrebakes: active })
    expect(locked.prebakeRequests).toEqual([])

    const ready = {
      id: 'ready-l2',
      level: 2,
      cardId: 'L2-1',
      text: 'LOD2级归档，id：L2-1',
      cardTokens: 4_096,
      sourceSpans: spanUnion(driftBlocks, 12),
      parentFoldSeqs: driftBlocks.slice(0, 12).map(block => block.foldSeq as number),
    }
    const consumed = solverRun(driftBlocks, { availableArtifacts: [ready] })
    expect(consumed.prebakeRequests).toEqual([])
    expect(consumed.actions).toHaveLength(1)
    expect(consumed.actions[0]).toMatchObject({
      kind: 'promote-artifact',
      targetLevel: 2,
      parentFoldSeqs: ready.parentFoldSeqs,
    })
  })

  it('applies the same tolerance lock to a higher LOD3 target', () => {
    const atOneTokens = [
      ...Array.from({ length: 11 }, () => 3_000),
      3_000, // first 12 = 36,000 at k=1; at 0.89 = 32,040 < P3=35,000
      1_500, 1_500, 1_500, // first 15 = 40,500 at k=1; at 0.89 = 36,045 >= 35,000
      7_000, 7_000, 7_000, // total = 62,000 at k=1; at 0.89 = 55,180 >= M3=50,000
    ]
    const driftTokens = atOneTokens.map(value => Math.round(value * 0.89))
    const atOne = levelBlocks(2, atOneTokens)
    const baseline = solverRun(atOne)
    expect(baseline.prebakeRequests[0]).toMatchObject({ targetLevel: 3 })
    expect(baseline.prebakeRequests[0]?.parentFoldSeqs).toHaveLength(12)
    const driftBlocks = levelBlocks(2, driftTokens)
    const wider = solverRun(driftBlocks)
    expect(wider.prebakeRequests[0]?.parentFoldSeqs).toHaveLength(15)
    const active = [{ targetLevel: 3, parentFoldSeqs: atOne.slice(0, 12).map(block => block.foldSeq as number) }]
    expect(solverRun(driftBlocks, { activePrebakes: active }).prebakeRequests).toEqual([])
    const ready = {
      id: 'ready-l3',
      level: 3,
      cardId: 'L3-1',
      text: 'LOD3级归档，id：L3-1',
      cardTokens: 3_000,
      sourceSpans: spanUnion(driftBlocks, 12),
      parentFoldSeqs: driftBlocks.slice(0, 12).map(block => block.foldSeq as number),
    }
    const consumed = solverRun(driftBlocks, { availableArtifacts: [ready] })
    expect(consumed.prebakeRequests).toEqual([])
    expect(consumed.actions[0]).toMatchObject({ kind: 'promote-artifact', targetLevel: 3 })
  })
})

describe('level-triggered pre-bake reconciliation and diagnostics', () => {
  it('records a rejected admission, retries from live state, dedupes active work, and exposes diagnostics', async () => {
    const id = 'reconcile-rejected-admission'
    const fixture = await hotRestartFixture(id)
    const rules: SolverRules = { ...RULES, lod1PrebakeTokens: 100, lod1ReplaceTokens: 1_000_000 }
    let release!: () => void
    const gate = new Promise<void>(resolve => { release = resolve })
    const fake = createFakeLlm({
      efforts: [],
      plan: async function* () {
        await gate
        yield* successChunks(markdownAnswer('Reconciliation bake completed.'))
      },
    })
    let managed = false
    const baker = new Lod2Baker({ llm: fake }, {
      guard: { isManaged: () => managed }, logger: quietLogger(),
      maxRetries: 0, retryBaseDelayMs: 1, retryMaxDelayMs: 2,
    })
    const h = orchestrationContext(fake, 1_000_000)
    const requests: PrebakeRequest[] = []
    const orchestrator = new Orchestrator(h.ctx, {
      configHash: 'cfg', guard: fixture.guard, logger: h.ctx.logger, solverRules: rules,
      artifactSource: baker,
      onPrebakeRequest: (request, trigger) => {
        requests.push(request)
        return baker.submit(request, trigger).admission
      },
    })
    orchestrator.attach(h.ctx)
    const options = {
      backgroundTasks: (session: Session) => baker.listTasks(String(session.id)),
      diagnostics: (session: Session) => orchestrator.diagnostics(String(session.id)),
    }
    try {
      await emitPreStep(h.bus, fixture.session, { provider: 'main-provider', model: 'main-model' })
      await notifyMainRequest(h.bus, fixture.session, 'main-provider', 'main-model')
      await notifyUsage(h.bus, fixture.session, 5)
      await emitPreStep(h.bus, fixture.session, { provider: 'main-provider', model: 'main-model' })
      expect(requests).toHaveLength(1)
      expect(baker.listTasks(id)).toEqual([expect.objectContaining({
        status: 'rejected', attempts: 0, lastError: expect.stringContaining('not managed'),
      })])
      expect(orchestrator.diagnostics(id)).toMatchObject({
        calibrated: true,
        restartGateActive: false,
        lastPrebakeDispatch: {
          status: 'rejected', admission: 'rejected', reason: expect.stringContaining('not managed'),
        },
      })
      const refused = await executeRecall(fixture.session, { list: true } as any, options)
      expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, refused)).toEqual([])
      expect(refused.diagnostics).toMatchObject({
        calibrated: true, lastCachedNodeSeq: expect.any(Number), restartGateActive: false,
        lastPrebakeDispatch: { status: 'rejected' },
      })
      expect(refused.text).toContain('[ctxlod orchestration diagnostics]')
      expect(refused.text).toContain('lastPrebakeDispatch: status=rejected')
      expect(refused.text).toContain('status=rejected')
      expect(refused.bakeTasks?.[0]).toMatchObject({ status: 'rejected', lastError: expect.stringContaining('not managed') })

      managed = true
      await emitPreStep(h.bus, fixture.session, { provider: 'main-provider', model: 'main-model' })
      expect(requests).toHaveLength(2)
      await waitFor(() => baker.listTasks(id).some(task => task.status === 'baking' || task.status === 'waiting-cache'))
      expect(orchestrator.diagnostics(id)).toMatchObject({
        lastPrebakeDispatch: { status: 'accepted', admission: expect.stringMatching(/queued|baking|waiting-cache/) },
      })
      // The solver's active-prefix lock plus the live task snapshot prevent a third request.
      await emitPreStep(h.bus, fixture.session, { provider: 'main-provider', model: 'main-model' })
      expect(requests).toHaveLength(2)
      const accepted = await executeRecall(fixture.session, { list: true } as any, options)
      expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, accepted)).toEqual([])
      expect(accepted.diagnostics?.lastPrebakeDispatch?.status).toBe('accepted')
      expect(accepted.text).toContain('layerTokens:')
      expect(accepted.text).toContain('calibrated=true')
    } finally {
      release()
      orchestrator.dispose()
      baker.dispose()
    }
  })
})

interface RestartFixture {
  readonly session: Session
  readonly guard: SessionGuard
  readonly folds: Awaited<ReturnType<typeof commitLod1Fold>>[]
}

async function hotRestartFixture(id: string): Promise<RestartFixture> {
  const { session } = createRealSession(id)
  const guard = new SessionGuard({ configHash: 'cfg', logger: { warn() {} } })
  guard.noteSessionCreated(session)
  guard.classify(session)
  const turns: Array<{ startSeq: number; endSeq: number }> = []
  for (let turn = 1; turn <= 2; turn += 1) {
    const start = session.append('turn/start', { turn })
    appendUserMessage(session, 'Requirement ' + String(turn) + ': keep the main-model cache prefix. ' + 'u'.repeat(500))
    if (turn === 1) {
      session.append('request/header', {
        header: {
          config: { provider: 'main-provider', model: 'main-model' },
          tools: [TOOL],
        },
        reason: 'initial',
      } as any)
    }
    appendAssistantMessage(session, [textBlock('Conclusion ' + String(turn) + ' with file src/x.ts. ' + 'a'.repeat(400))])
    const end = session.append('turn/end', { turn, reason: { kind: 'completed' } } as any)
    turns.push({ startSeq: Number(start.seq), endSeq: Number(end.seq) })
  }
  const folds: Awaited<ReturnType<typeof commitLod1Fold>>[] = []
  for (let index = 0; index < 2; index += 1) {
    const nodes = session.surface.nodes.map(Number).filter(seq => seq >= turns[index]!.startSeq && seq <= turns[index]!.endSeq)
    const first = session.surface.nodes.map(Number).indexOf(nodes[0] as number)
    folds.push(await commitLod1Fold({
      session,
      startIndex: first,
      endIndex: first + nodes.length - 1,
      configHash: 'cfg',
    }))
  }
  session.append('turn/start', { turn: 3 })
  appendUserMessage(session, 'FUTURE_AFTER_TARGET_SECRET')
  appendAssistantMessage(session, 'FUTURE_REPLY_SECRET')
  session.append('turn/end', { turn: 3, reason: { kind: 'completed' } } as any)
  return { session, guard, folds }
}

async function notifyMainRequest(bus: any, session: Session, provider: string, model: string): Promise<void> {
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

async function notifyUsage(bus: any, session: Session, inputTokens: number): Promise<any> {
  const event = session.append('assistant/message', {
    turn: 4,
    step: 1,
    message: {
      id: 'usage-' + String(session.seq),
      role: 'assistant',
      content: [{ type: 'text', text: 'usage marker' }],
      source: { kind: 'model', provider: 'main-provider', model: 'main-model' },
    },
    stream: [],
    usage: { inputTokens, outputTokens: 1 },
  } as any, { surfaceOp: 'append' }) as any
  for (const listener of bus.listeners('session/event')) await listener(session, event)
  return event
}

describe('restart calibration gate and measured hot-prefix wake', () => {
  it('restores persisted k, waits for the first post-restart usage, then bakes the hot-prefix L2-1', async () => {
    const id = 'restart-calibration-gate'
    const fixture = await hotRestartFixture(id)
    const rules: SolverRules = {
      ...RULES,
      lod1PrebakeTokens: 100,
      lod1ReplaceTokens: 1_000_000,
    }
    const fakeA = createFakeLlm({ efforts: [], plan: async function* () { yield* successChunks('unused') } })
    const first = orchestrationContext(fakeA, 1_000_000)
    const guardA = fixture.guard
    const orchA = new Orchestrator(first.ctx, {
      configHash: 'cfg', guard: guardA, logger: first.ctx.logger, solverRules: rules,
    })
    orchA.attach(first.ctx)
    await emitPreStep(first.bus, fixture.session, { provider: 'main-provider', model: 'main-model' })
    await notifyMainRequest(first.bus, fixture.session, 'main-provider', 'main-model')
    await notifyUsage(first.bus, fixture.session, 5)
    const stateA = (orchA as any).states.get(id)
    expect(stateA.calibrated).toBe(true)
    const learnedK = stateA.calibrator.k as number
    expect(learnedK).toBe(0.5)
    expect(learnedK).not.toBe(1)
    // Flush the serialized calibration write before the restart snapshot.
    await emitPreStep(first.bus, fixture.session, { provider: 'main-provider', model: 'main-model' })
    const snapshot = await fixture.session.readEvents()
    expect(findCalibrationFactor(snapshot)).toBe(learnedK)
    orchA.dispose()

    const restored = restoreRealSession(id, snapshot as any[])
    const guardB = new SessionGuard({ configHash: 'cfg', logger: { warn() {} } })
    expect(await guardB.classify(restored.session)).toBe('managed')
    const fakeB = createFakeLlm({
      efforts: [],
      plan: async function* () { yield* successChunks(markdownAnswer('Restarted hot-prefix L2 completed.')) } } as any)
    const second = orchestrationContext(fakeB, 1_000_000)
    const baker = new Lod2Baker({ llm: fakeB }, {
      logger: quietLogger(), maxRetries: 0, retryBaseDelayMs: 1, retryMaxDelayMs: 2,
    })
    const requests: Array<{ request: PrebakeRequest; trigger: any }> = []
    const orchB = new Orchestrator(second.ctx, {
      configHash: 'cfg', guard: guardB, logger: second.ctx.logger,
      artifactSource: baker,
      solverRules: rules,
      onPrebakeRequest: (request, trigger) => {
        requests.push({ request, trigger })
        void baker.enqueue(request, trigger)
      },
    })
    orchB.attach(second.ctx)
    try {
      await emitPreStep(second.bus, restored.session, { provider: 'main-provider', model: 'main-model' })
      // No fresh L2 target may be scheduled from a default/unconfirmed boundary.
      expect(requests).toHaveLength(0)
      expect(fakeB.calls).toHaveLength(0)
      const stateB = (orchB as any).states.get(id)
      expect(stateB.calibrator.k).toBe(learnedK)
      expect(stateB.calibrated).toBe(false)
      expect(stateB.lastCachedNodeSeq).toBeNull()

      await notifyMainRequest(second.bus, restored.session, 'main-provider', 'main-model')
      await notifyUsage(second.bus, restored.session, 5)
      expect(stateB.calibrated).toBe(true)
      expect(stateB.lastCachedNodeSeq).not.toBeNull()
      const boundary = stateB.lastCachedNodeSeq as number

      await emitPreStep(second.bus, restored.session, { provider: 'main-provider', model: 'main-model' })
      expect(requests.length).toBeGreaterThan(0)
      expect(requests[0]?.request.targetLevel).toBe(2)
      expect(requests[0]?.trigger.lastCachedNodeSeq).toBe(boundary)

      await waitFor(async () => restoredLodArtifacts(await restored.session.readEvents() as any).some(item => item.cardId === 'L2-1'))
      const artifacts = restoredLodArtifacts(await restored.session.readEvents() as any)
      expect(artifacts).toHaveLength(1)
      expect(artifacts[0]?.cardId).toBe('L2-1')
      expect(fakeB.calls).toHaveLength(1)
      expect((fakeB.calls[0]?.options as any).purpose).toBe('ctxlod-lod2')
      const messages = (fakeB.calls[0]?.options as any).messages as Array<{ content: Array<{ text?: string }> }>
      expect(JSON.stringify(messages)).not.toContain('FUTURE_AFTER_TARGET_SECRET')
      expect(JSON.stringify(messages)).not.toContain('FUTURE_REPLY_SECRET')
    } finally {
      orchB.dispose()
      baker.dispose()
    }
  })
})

describe('LOD2 heading tolerance and recall background status', () => {
  it('accepts decorated H3 headings and an omitted open-items section while preserving core sections', () => {
    const markdown = [
      '### **一、刚性约定与约束**：',
      '- [seq=12] Keep the main route and do not widen the pre-bake prefix.',
      '### 阶段总览与用户诉求',
      '用户要求跨重启稳定预烤。',
      '### 二、分阶段推进脉络：',
      '1. 校准并保持已就绪的 L2 前缀。',
      '2. 验证热前缀边界。',
      '### 归档索引',
      '- forbidden',
    ].join('\n')
    expect(() => parseLod2Output(markdown)).toThrow(/archive index/i)
    const valid = [
      '### **一、刚性约定与约束**：',
      '- [seq=12] Keep the main route and do not widen the pre-bake prefix.',
      '### 阶段总览与用户诉求',
      '用户要求跨重启稳定预烤。',
      '### 二、分阶段推进脉络：',
      '1. 校准并保持已就绪的 L2 前缀。',
      '2. 验证热前缀边界。',
    ].join('\n')
    const parsed = parseLod2Output(valid)
    expect(parsed.directives).toEqual([{ seq: 12, rule: 'Keep the main route and do not widen the pre-bake prefix.' }])
    expect(parsed.summary).toContain('阶段总览与用户诉求')
    expect(parsed.summary).toContain('分阶段推进脉络')
    expect(parsed.summary).not.toContain('未决事项与遗留问题')
    expect(parsed.summary).not.toContain('归档索引')
  })

  it('reports cache-waiting, baking, then clears on success', async () => {
    const fixture = await hotRestartFixture('recall-bake-phases')
    let release!: () => void
    const gate = new Promise<void>(resolve => { release = resolve })
    const fake = createFakeLlm({
      efforts: [],
      plan: async function* () {
        await gate
        yield* successChunks(markdownAnswer('Status snapshot bake completed.'))
      },
    })
    const baker = new Lod2Baker({ llm: fake }, { logger: quietLogger(), maxRetries: 0, retryBaseDelayMs: 1, retryMaxDelayMs: 2 })
    try {
      const id = String(fixture.session.id)
      const pending = baker.enqueue(makePrebakeRequest(fixture.session, fixture.folds), {
        session: fixture.session,
        modelSelection: { provider: 'main-provider', model: 'main-model' },
        lastCachedNodeSeq: null,
      })
      await waitFor(() => baker.listTasks(id).some(task => task.status === 'waiting-cache'))
      const waiting = await executeRecall(fixture.session, { list: true } as any)
      expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, waiting)).toEqual([])
      expect(waiting.text).toContain('status=waiting-cache')
      expect(waiting.text).toContain('kind=lod2')
      expect(waiting.text).toContain('parentCardIds=L1-1,L1-2')
      expect(waiting.text).toContain('attempts=1')
      expect(waiting.bakeTasks?.[0]).toMatchObject({ kind: 'lod2', status: 'waiting-cache', targetLevel: 2 })

      baker.noteCachedBoundary(id, Number(fixture.folds[1]!.seq))
      await waitFor(() => fake.calls.length === 1 && baker.listTasks(id).some(task => task.status === 'baking'))
      const baking = await executeRecall(fixture.session, { list: true } as any)
      expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, baking)).toEqual([])
      expect(baking.text).toContain('status=baking')
      expect(baking.bakeTasks?.[0]).toMatchObject({ kind: 'lod2', status: 'baking' })
      release()
      await expect(pending).resolves.toMatchObject({ level: 2, cardId: 'L2-1' })
      await waitFor(() => baker.listTasks(id).length === 0)
      expect(artifactEvents(await fixture.session.readEvents())).toHaveLength(1)
    } finally {
      release()
      baker.dispose()
    }
  })

  it('surfaces final L2 failure with parent ids, attempts, elapsed time, and lastError', async () => {
    const fixture = await hotRestartFixture('recall-bake-failure')
    const fake = createFakeLlm({
      efforts: [],
      plan: async function* () { throw new Error('synthetic bake failure') },
    })
    const baker = new Lod2Baker({ llm: fake }, { logger: quietLogger(), maxRetries: 0, retryBaseDelayMs: 1, retryMaxDelayMs: 2 })
    try {
      const id = String(fixture.session.id)
      void baker.enqueue(makePrebakeRequest(fixture.session, fixture.folds), {
        session: fixture.session,
        modelSelection: { provider: 'main-provider', model: 'main-model' },
        lastCachedNodeSeq: Number(fixture.folds[1]!.seq),
      })
      await waitFor(() => baker.listTasks(id).some(task => task.status === 'failed'))
      const listed = await executeRecall(fixture.session, { list: true } as any)
      expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, listed)).toEqual([])
      expect(listed.text).toContain('status=failed')
      expect(listed.text).toContain('kind=lod2')
      expect(listed.text).toContain('parentCardIds=L1-1,L1-2')
      expect(listed.text).toContain('attempts=1')
      expect(listed.text).toContain('elapsedMs=')
      expect(listed.text).toContain('lastError=')
      expect(listed.text).toContain('synthetic bake failure')
      expect(listed.bakeTasks?.[0]).toMatchObject({
        kind: 'lod2', status: 'failed', attempts: 1,
      })
      expect(listed.bakeTasks?.[0]?.lastError).toContain('synthetic bake failure')
    } finally {
      baker.dispose()
    }
  })

  it('also exposes failed heavy turn-summary jobs through the merged recall snapshot', async () => {
    const { session } = createRealSession('recall-turn-summary-failure')
    const guard = new SessionGuard({ configHash: 'cfg', logger: { warn() {} } })
    guard.noteSessionCreated(session)
    expect(await guard.classify(session)).toBe('managed')
    session.append('turn/start', { turn: 1 } as any)
    appendUserMessage(session, 'HEAVY_SUMMARY_TURN')
    session.append('request/header', {
      header: { config: { provider: 'test-provider', model: 'test-model' }, tools: [TOOL] },
      reason: 'initial',
    } as any)
    appendAssistantMessage(session, [reasoningBlock('R'.repeat(2_000)), { type: 'text', text: 'WORK_WORTH_SUMMARIZING' }])
    const end = session.append('turn/end', { turn: 1, reason: { kind: 'completed' } } as any)
    const fake = createFakeLlm({ efforts: [], plan: async function* () { throw new Error('synthetic summary failure') } })
    const summarizer = new TurnSummarizer({ llm: fake }, {
      guard, configHash: 'cfg', logger: { warn() {} }, thresholdTokens: 10, maxRetries: 0,
    })
    try {
      await summarizer.handleTurnEnd(session, end as any)
      await waitFor(() => summarizer.listTasks(String(session.id)).some(task => task.status === 'failed'))
      const listed = await executeRecall(session, { list: true } as any)
      expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, listed)).toEqual([])
      expect(listed.text).toContain('kind=turn-summary')
      expect(listed.text).toContain('status=failed')
      expect(listed.text).toContain('lastError=')
      expect(listed.text).toContain('synthetic summary failure')
      expect(listed.bakeTasks?.some(task => task.kind === 'turn-summary' && task.status === 'failed')).toBe(true)
    } finally {
      summarizer.dispose()
    }
  })
})

async function appendFormalFoldCard(
  session: Session,
  options: {
    readonly cardId: string
    readonly marker: string
    readonly surfaceStart: number
    readonly surfaceEnd: number
    readonly coveredMinSeq: number
    readonly coveredMaxSeq: number
    readonly label: string
  },
): Promise<{ seq: number; source: any }> {
  const nodes = session.surface.nodes.map(Number)
  const startIndex = nodes.indexOf(options.surfaceStart)
  const endIndex = nodes.indexOf(options.surfaceEnd)
  const hidden = startIndex < 0 || endIndex < startIndex ? [] : nodes.slice(startIndex, endIndex + 1)
  expect(hidden.length).toBeGreaterThan(0)
  const text = 'LOD1级归档，id：' + options.cardId
    + '\n原始步骤seq范围：' + String(options.coveredMinSeq) + '-' + String(options.coveredMaxSeq)
    + '\n' + options.marker + '\n---'
  const source = {
    kind: 'ctxlod-lod1',
    form: 'notice',
    summary: 'ctxlod LOD1 archive ' + options.cardId + ' ' + options.label,
    schemaVersion: 1,
    configHash: 'cfg',
    cardId: options.cardId,
    level: 1,
    coveredMinSeq: options.coveredMinSeq,
    coveredMaxSeq: options.coveredMaxSeq,
    sourceSpans: [[options.coveredMinSeq, options.coveredMaxSeq]],
    childCardIds: [],
    descendantRanges: [],
    mediaRefs: [],
    skills: [],
    files: [],
    rawTokens: 100,
    cardTokens: estimateTokens(text),
    nodeCount: hidden.length,
  }
  const appended = session.append('user/message', {
    id: 'fold-' + options.label,
    role: 'user',
    content: [{ type: 'text', text }],
    source,
  } as any, {
    surfaceOp: { op: 'replace', startSeq: options.surfaceStart, endSeq: options.surfaceEnd },
    sourceEventSeqs: hidden,
  } as any)
  return { seq: Number(appended.seq), source }
}

describe('migrated L1 card id collisions and duplicate archive lookup', () => {
  it('backfills a migrated collision as L1-15 instead of writing a second L1-14', async () => {
    const { session } = createRealSession('migrated-l1-collision')
    const guard = new SessionGuard({ configHash: 'cfg', logger: { warn() {} } })
    guard.noteSessionCreated(session)
    expect(await guard.classify(session)).toBe('managed')
    const turns: Array<{ start: number; end: number; user: number; assistant: number }> = []
    for (let turn = 1; turn <= 14; turn += 1) {
      const start = Number(session.append('turn/start', { turn }).seq)
      const user = Number(appendUserMessage(session, 'migrated turn ' + String(turn) + ' request').seq)
      const assistant = Number(appendAssistantMessage(session, 'migrated turn ' + String(turn) + ' reply').seq)
      const end = Number(session.append('turn/end', { turn, reason: { kind: 'completed' } } as any).seq)
      turns.push({ start, end, user, assistant })
    }
    const oldTurn = turns[12]! // 13th turn owns the old cross-turn L1-14.
    await appendFormalFoldCard(session, {
      cardId: 'L1-14',
      marker: 'LEGACY_CROSS_TURN_CARD',
      surfaceStart: oldTurn.user,
      surfaceEnd: oldTurn.assistant,
      coveredMinSeq: oldTurn.user,
      coveredMaxSeq: oldTurn.assistant,
      label: 'legacy-14',
    })
    const targetTurn = turns[13]!
    const fake = createFakeLlm({ efforts: [], plan: async function* () { throw new Error('backfill must not call LLM') } })
    const summarizer = new TurnSummarizer({ llm: fake }, {
      guard, configHash: 'cfg', logger: { warn() {} }, thresholdTokens: 1_000_000,
    })
    try {
      await summarizer.replenishClosedTurns(session, await session.readEvents() as any)
      const events = await session.readEvents() as any[]
      const bricks = restoredLod1Bricks(events).filter(record => record.turnStartSeq === targetTurn.start)
      expect(bricks).toHaveLength(1)
      expect(bricks[0]?.cardId).toBe('L1-15')
      const committed = events.filter(event => (event.data as any)?.source?.kind === 'ctxlod-lod1')
      expect(committed.map(event => (event.data as any).source.cardId)).toEqual(['L1-14'])
      expect(restoredLod1Bricks(events).filter(record => record.cardId === 'L1-14')).toHaveLength(0)
      expect(fake.calls).toHaveLength(0)
    } finally {
      summarizer.dispose()
    }
  })

  it('prefers the on-screen L1-14 when duplicates exist and keeps list=true non-crashing', async () => {
    const { session } = createRealSession('duplicate-l1-14-recall')
    const guard = new SessionGuard({ configHash: 'cfg', logger: { warn() {} } })
    guard.noteSessionCreated(session)
    expect(await guard.classify(session)).toBe('managed')
    session.append('turn/start', { turn: 1 } as any)
    const dupUser = Number(appendUserMessage(session, 'DUPLICATE_TURN_BODY request').seq)
    const dupAssistant = Number(appendAssistantMessage(session, 'DUPLICATE_TURN_BODY reply').seq)
    session.append('turn/end', { turn: 1, reason: { kind: 'completed' } } as any)
    session.append('turn/start', { turn: 2 } as any)
    const officialUser = Number(appendUserMessage(session, 'OFFICIAL_TURN_BODY request').seq)
    const officialAssistant = Number(appendAssistantMessage(session, 'OFFICIAL_TURN_BODY reply').seq)
    const officialEnd = Number(session.append('turn/end', { turn: 2, reason: { kind: 'completed' } } as any).seq)

    const duplicate = await appendFormalFoldCard(session, {
      cardId: 'L1-14',
      marker: 'DUPLICATE_NOT_ON_SCREEN',
      surfaceStart: dupUser,
      surfaceEnd: dupAssistant,
      coveredMinSeq: dupUser,
      coveredMaxSeq: dupAssistant,
      label: 'duplicate',
    })
    const surfaceBeforeOfficial = session.surface.nodes.map(Number)
    const startSeq = surfaceBeforeOfficial[0]!
    const endSeq = surfaceBeforeOfficial[surfaceBeforeOfficial.length - 1]!
    const official = await appendFormalFoldCard(session, {
      cardId: 'L1-14',
      marker: 'OFFICIAL_ON_SCREEN',
      surfaceStart: startSeq,
      surfaceEnd: endSeq,
      coveredMinSeq: officialUser,
      coveredMaxSeq: officialEnd,
      label: 'official',
    })
    expect(session.surface.nodes.map(Number)).toEqual([official.seq])
    expect(duplicate.seq).toBeLessThan(official.seq)

    const recalled = await executeRecall(session, { id: 'L1-14' } as any)
    expect(recalled.text).toContain('OFFICIAL_TURN_BODY')
    expect(recalled.text).not.toContain('DUPLICATE_TURN_BODY')

    const listed = await executeRecall(session, { list: true } as any)
    expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, listed)).toEqual([])
    const duplicates = (listed.archives ?? []).filter(item => item.id === 'L1-14')
    expect(duplicates).toHaveLength(2)
    expect((listed.text.match(/id=L1-14/g) ?? []).length).toBeGreaterThanOrEqual(2)
  })
})