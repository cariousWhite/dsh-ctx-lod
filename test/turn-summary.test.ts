import { describe, expect, it, vi } from 'vitest'
import type { GenerateOptions, StreamChunk, ToolSchema } from '@deepseek-ai/dsh-llm'
import type { Session } from '@deepseek-ai/dsh-session'
import { appendPluginRecord, pluginRecordOf } from '@deepseek-ai/dsh-session-store'
import { estimateTokens } from '../src/core/tokens.js'
import { rawEventText, renderLod1Card } from '../src/core/lod1.js'
import { planFoldSpan } from '../src/core/spans.js'
import {
  TURN_SUMMARY_PROMPT,
  buildLod1BrickView,
  attachTurnSummaryToLod1Text,
  escapeTurnSummaryText,
  measureTurnNonBodyTokens,
  parseLod1BrickRecord,
  parseTurnSummaryRecord,
  restoredLod1Bricks,
  restoredTurnSegments,
  restoredTurnSummaries,
  sha256Text,
} from '../src/core/turn-summary.js'
import { SessionGuard } from '../src/host/guard.js'
import { Orchestrator } from '../src/host/orchestrator.js'
import { executeRecall } from '../src/host/recall.js'
import { TurnSummarizer } from '../src/host/turn-summarizer.js'
import {
  LOD1_BRICK_RECORD_TYPE,
  TURN_SUMMARY_RECORD_TYPE,
  type Lod1BrickRecord,
} from '../src/types.js'
import {
  appendAssistantMessage,
  appendUserMessage,
  createRealSession,
  reasoningBlock,
  textBlock,
} from './fixtures.js'
import { createFakeLlm, deferred, successChunks, successPlan, waitFor } from './baker-helpers.js'

const TOOL: ToolSchema = {
  name: 'probe',
  description: 'probe tool',
  parameters: { type: 'object', properties: {} },
}

function appendHeader(session: Session): void {
  session.append('request/header', {
    header: {
      config: { provider: 'test-provider', model: 'test-model' },
      tools: [TOOL],
    },
    reason: 'initial',
  } as any)
}

interface TurnParts {
  readonly startSeq: number
  readonly endSeq: number
  readonly userSeq: number
  readonly lastAssistantSeq: number
  readonly endEvent: any
}

function appendTurn(
  session: Session,
  turn: number,
  options: {
    readonly user?: string
    readonly assistant?: readonly any[]
    readonly final?: string | undefined
  } = {},
): TurnParts {
  const start = session.append('turn/start', { turn } as any)
  const user = appendUserMessage(session, options.user ?? 'task ' + String(turn))
  appendHeader(session)
  appendAssistantMessage(session, options.assistant ?? [reasoningBlock('thinking'), textBlock('working')])
  const final = options.final === undefined ? 'done' : options.final
  const lastAssistant = final === undefined
    ? user
    : appendAssistantMessage(session, final)
  const end = session.append('turn/end', { turn, reason: { kind: 'completed' } } as any)
  return {
    startSeq: Number(start.seq),
    endSeq: Number(end.seq),
    userSeq: Number(user.seq),
    lastAssistantSeq: Number(lastAssistant.seq),
    endEvent: end,
  }
}

async function managed(id: string): Promise<{ session: Session; guard: SessionGuard; warnings: string[] }> {
  const { session } = createRealSession(id)
  const warnings: string[] = []
  const guard = new SessionGuard({ configHash: 'cfg', logger: { warn: (message: string) => warnings.push(message) } })
  guard.noteSessionCreated(session)
  expect(await guard.classify(session)).toBe('managed')
  return { session, guard, warnings }
}

function toolCallPlan(): (options: GenerateOptions) => AsyncIterable<StreamChunk> {
  return async function* (): AsyncIterable<StreamChunk> {
    yield { type: 'block-start', index: 0, blockType: 'text' }
    yield { type: 'text-delta', index: 0, text: 'should be rejected' }
    yield { type: 'block-end', index: 0, block: { type: 'text', text: 'should be rejected' } }
    yield { type: 'block-start', index: 1, blockType: 'tool-call' }
    yield { type: 'tool-call-delta', index: 1, id: 'bad-call' as any, name: 'probe', argumentsDelta: '{}' }
    yield {
      type: 'block-end', index: 1,
      block: { type: 'tool-call', id: 'bad-call' as any, name: 'probe', arguments: '{}' },
    }
    yield { type: 'finish', reason: { kind: 'stop' } }
  }
}

interface Harness {
  readonly ctx: any
  readonly warnings: string[]
  readonly emit: (event: string, ...args: any[]) => Promise<void>
  readonly preStep: (session: Session) => Promise<void>
}

function createHarness(llm: any, contextWindow = 10_000): Harness {
  const listeners = new Map<string, Function[]>()
  const warnings: string[] = []
  const completeLlm = {
    ...llm,
    resolveModelInfo: vi.fn(async () => ({ context: { contextWindow } })),
  }
  const ctx: any = {
    logger: { warn(message: string) { warnings.push(message) } },
    llm: completeLlm,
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
  const preStep = async (session: Session): Promise<void> => {
    const signal = new AbortController().signal
    for (const listener of [...(listeners.get('agent/pre-step') ?? [])]) {
      let nextCalled = false
      await listener(
        { agent: { session }, messages: [], turn: 1, step: 1, signal, modelSelection: { provider: 'test-provider', model: 'test-model' } },
        async () => { nextCalled = true; return { kind: 'enter', messages: [] } },
      )
      expect(nextCalled).toBe(true)
    }
  }
  return { ctx, warnings, emit, preStep }
}

describe('per-turn brick factory and hot-prefix turn summaries', () => {
  it('persists one deterministic mechanical LOD1 brick for every managed turn/end without calling the LLM', async () => {
    const { session, guard } = await managed('turn-brick-light')
    const span = appendTurn(session, 1, {
      user: 'USER_LIGHT_BODY_EXACT',
      assistant: [reasoningBlock('R'.repeat(100)), textBlock('ASSISTANT_WORK')],
      final: 'FINAL_REPLY',
    })
    const fake = createFakeLlm({ efforts: [], plan: () => { throw new Error('should not call LLM') } })
    const factory = new TurnSummarizer({ llm: fake as any }, {
      guard,
      configHash: 'cfg',
      logger: { warn() {} },
      thresholdTokens: 50_000,
    })
    const surfaceBefore = [...session.surface.nodes]
    await factory.handleTurnEnd(session, span.endEvent)
    const events = await session.readEvents()
    const records = events
      .map(event => pluginRecordOf(event))
      .filter(record => record?.type === LOD1_BRICK_RECORD_TYPE)
    expect(records).toHaveLength(1)
    expect(events.find(event => event.type === LOD1_BRICK_RECORD_TYPE)?.ignorable).toBe(true)
    const record = parseLod1BrickRecord(records[0]?.data)
    expect(record).toBeDefined()
    expect(record).toMatchObject({
      schemaVersion: 1,
      turnStartSeq: span.startSeq,
      turnEndSeq: span.endSeq,
      lastAssistantSeq: span.lastAssistantSeq,
      needsTurnSummary: false,
      turnSummaryStatus: 'not-needed',
      configHash: 'cfg',
    })
    expect(record!.nonBodyTokens).toBeGreaterThan(0)
    expect(record!.cardTokens).toBe(estimateTokens(record!.text))
    expect(record!.contentHash).toBe(sha256Text(record!.text))
    expect(record!.text).toContain('**用户**：\nUSER_LIGHT_BODY_EXACT')
    expect(record!.text).toContain('ASSISTANT_WORK')
    expect(record!.text).toContain('FINAL_REPLY')
    expect(record!.text.startsWith('LOD1级归档，id：L1-1\n原始步骤seq范围：')) .toBe(true)
    expect(record!.text.endsWith('\n---')).toBe(true)
    expect(record!.text).not.toContain('<lod1>')
    expect(record!.cardId).toBe('L1-1')
    expect(fake.prepareCall).not.toHaveBeenCalled()
    expect(session.surface.nodes).toEqual(surfaceBefore)
    expect(session.surface.nodes.some(seq => eventType(events[Number(seq)]) === 'ctxlod-lod1')).toBe(false)
    factory.dispose()
  })

  it('keeps an interrupted not-needed brick restartable without turning it into failed', async () => {
    const { session, guard } = await managed('turn-brick-not-needed-restart')
    const span = appendTurn(session, 1)
    const fake = createFakeLlm({ efforts: [], plan: () => { throw new Error('should not call LLM') } })
    const first = new TurnSummarizer({ llm: fake as any }, {
      guard, configHash: 'cfg', logger: { warn() {} }, thresholdTokens: 50_000,
    })
    await first.handleTurnEnd(session, span.endEvent)
    first.dispose()

    const events = await session.readEvents()
    const record = restoredLod1Bricks(events)[0]!
    expect(record.turnSummaryStatus).toBe('not-needed')
    const interrupted = events.map(event => Number(event.seq) === record.turnEndSeq
      ? { ...event, data: { ...(event.data as any), reason: { kind: 'aborted' } } }
      : event)
    const restarted = new TurnSummarizer({ llm: fake as any }, {
      guard, configHash: 'cfg', logger: { warn() {} }, thresholdTokens: 50_000,
    })
    const state = (restarted as any).stateOf(String(session.id))
    ;(restarted as any).mergePersisted(state, interrupted, false, session.header?.cwd)
    expect([...state.bricks.values()][0]?.status).toBe('not-needed')
    restarted.dispose()
  })

  it('normalizes restored brick file references with the supplied session scope', async () => {
    const { session, guard } = await managed('turn-brick-scoped-files')
    const span = appendTurn(session, 1)
    const fake = createFakeLlm({ efforts: [], plan: () => { throw new Error('should not call LLM') } })
    const factory = new TurnSummarizer({ llm: fake as any }, {
      guard, configHash: 'cfg', logger: { warn() {} }, thresholdTokens: 50_000,
    })
    await factory.handleTurnEnd(session, span.endEvent)
    const record = restoredLod1Bricks(await session.readEvents())[0]!
    const scoped = parseLod1BrickRecord({
      ...record,
      files: [{ seq: span.userSeq, path: 'D:\\repo\\src\\core\\turn-summary.ts' }],
    }, 'D:\\repo')
    expect(scoped?.files).toEqual([{ seq: span.userSeq, path: 'src/core/turn-summary.ts' }])
    factory.dispose()
  })

  it('marks a brick failed in memory even when persisting its failed sidecar throws', async () => {
    const { session, guard } = await managed('turn-brick-failed-sidecar')
    let failedWrites = 0
    const fake = createFakeLlm({
      efforts: ['minimal'],
      plan: async function* (): AsyncIterable<StreamChunk> {
        yield {
          type: 'finish',
          reason: { kind: 'error', failure: { message: 'bad credential', code: 'AUTH' } },
        } as StreamChunk
      },
    })
    const summarizer = new TurnSummarizer({ llm: fake as any }, {
      guard,
      configHash: 'cfg',
      logger: { warn() {} },
      thresholdTokens: 100,
      maxRetries: 0,
      appendRecord: (target: any, type: any, data: any) => {
        if (type === LOD1_BRICK_RECORD_TYPE && data?.turnSummaryStatus === 'failed') {
          failedWrites += 1
          throw new Error('disk full')
        }
        return appendPluginRecord(target, type, data)
      },
    })
    try {
      const span = appendTurn(session, 1, {
        assistant: [reasoningBlock('R'.repeat(1000)), textBlock('WORK')],
      })
      await summarizer.handleTurnEnd(session, span.endEvent)
      await waitFor(() => failedWrites === 1)
      const brick = [...(summarizer as any).stateOf(String(session.id)).bricks.values()][0]!
      expect(brick.status).toBe('failed')
    } finally {
      summarizer.dispose()
    }
  })

  it('adopts the persisted failed summary record in memory', async () => {
    const { session, guard } = await managed('turn-brick-failed-adopt')
    const fake = createFakeLlm({
      efforts: ['minimal'],
      plan: async function* (): AsyncIterable<StreamChunk> {
        yield {
          type: 'finish',
          reason: { kind: 'error', failure: { message: 'bad credential', code: 'AUTH' } },
        } as StreamChunk
      },
    })
    const summarizer = new TurnSummarizer({ llm: fake as any }, {
      guard, configHash: 'cfg', logger: { warn() {} }, thresholdTokens: 100, maxRetries: 0,
    })
    try {
      const span = appendTurn(session, 1, {
        assistant: [reasoningBlock('R'.repeat(1000)), textBlock('WORK')],
      })
      await summarizer.handleTurnEnd(session, span.endEvent)
      await waitFor(async () => restoredLod1Bricks(await session.readEvents())[0]?.turnSummaryStatus === 'failed')
      const brick = [...(summarizer as any).stateOf(String(session.id)).bricks.values()][0]!
      expect(brick.status).toBe('failed')
      expect(brick.record.turnSummaryStatus).toBe('failed')
    } finally {
      summarizer.dispose()
    }
  })

  it('runs one silent hot-prefix self-summary for a heavy turn, persists the sidecar, and attaches it only in views', async () => {
    const { session, guard } = await managed('turn-brick-heavy')
    const gate = deferred<void>()
    const markdown = '## 一、本轮工作总览与阶段划分\nHEAVY_SUMMARY_BODY\n## 三、其他必须保留的极重要信息\nKEEP_THIS'
    const fake = createFakeLlm({
      efforts: ['minimal', 'high'],
      plan: async function* () {
        await gate.promise
        for (const chunk of successChunks(markdown)) yield chunk
      },
    })
    const factory = new TurnSummarizer({ llm: fake as any }, {
      guard,
      configHash: 'cfg',
      logger: { warn() {} },
      thresholdTokens: 100,
      maxRetries: 0,
      now: () => 50,
    })
    const span = appendTurn(session, 1, {
      user: 'heavy task',
      assistant: [reasoningBlock('R'.repeat(4000)), textBlock('intermediate')],
      final: 'final',
    })
    const surfaceBefore = [...session.surface.nodes]
    await factory.handleTurnEnd(session, span.endEvent)
    const brickRecords = restoredLod1Bricks(await session.readEvents())
    expect(brickRecords).toHaveLength(1)
    const brick = brickRecords[0]!
    expect(brick.needsTurnSummary).toBe(true)
    expect(brick.turnSummaryStatus).toBe('pending')
    expect(brick.nonBodyTokens).toBeGreaterThan(100)
    expect(brick.text).not.toContain('<turn-summary')
    await waitFor(() => fake.calls.length === 1)
    const options = fake.calls[0]!.options
    expect(options.purpose).toBe('ctxlod-turn-summary')
    expect(Object.prototype.hasOwnProperty.call(options, 'sessionId')).toBe(false)
    expect(options.tools).toEqual([TOOL])
    expect(options.messages[options.messages.length - 1]).toEqual({
      role: 'user', content: [{ type: 'text', text: TURN_SUMMARY_PROMPT }],
    })
    const pendingView = factory.list(session, await session.readEvents()).find(view =>
      view.record.turnStartSeq === span.startSeq)
    expect(pendingView?.status).toBe('pending')
    expect(pendingView?.hasTurnSummary).toBe(false)
    expect(pendingView?.effectiveText).toBe(brick.text)
    expect(fake.calls).toHaveLength(1)
    expect(restoredTurnSummaries(await session.readEvents()).size).toBe(0)

    gate.resolve()
    await waitFor(async () => restoredTurnSummaries(await session.readEvents()).size === 1)
    const events = await session.readEvents()
    const summary = restoredTurnSummaries(events).values().next().value!
    expect(summary.summaryMarkdown).toBe(markdown)
    expect(summary.contentHash).toBe(sha256Text(markdown))
    expect(summary.selfSummaryTokens).toBe(estimateTokens(markdown))
    expect(summary.nonBodyTokens).toBe(brick.nonBodyTokens)
    expect(summary.usage).toMatchObject({ inputTokens: 100, outputTokens: 20 })
    const rawRecord = events.find(event => event.type === TURN_SUMMARY_RECORD_TYPE)
    expect(rawRecord?.ignorable).toBe(true)
    expect(parseTurnSummaryRecord(pluginRecordOf(rawRecord!)?.data)).toEqual(summary)

    const readyView = factory.list(session, await session.readEvents()).find(view =>
      view.record.turnStartSeq === span.startSeq)!
    expect(readyView.status).toBe('ready')
    expect(readyView.hasTurnSummary).toBe(true)
    expect(readyView.summaryMarkdown).toBe(markdown)
    expect(readyView.effectiveText).toContain('**本轮工作复盘**：\n\n## 一、本轮工作总览与阶段划分\nHEAVY_SUMMARY_BODY')
    expect(readyView.effectiveText.indexOf('**本轮工作复盘**：')).toBeLessThan(readyView.effectiveText.indexOf('**助手回复**：'))
    expect(readyView.effectiveText).toContain('HEAVY_SUMMARY_BODY')
    expect(readyView.effectiveCardTokens).toBe(estimateTokens(readyView.effectiveText))
    expect(readyView.effectiveCardTokens).toBeGreaterThan(brick.cardTokens)
    // Sidecar completion never rewrites the frozen/mechanical brick record or the surface.
    expect(restoredLod1Bricks(events)[0]!.turnSummaryStatus).toBe('pending')
    expect(session.surface.nodes).toEqual(surfaceBefore)
    expect(fake.calls).toHaveLength(1)
    factory.dispose()
  })

  it('rejects model-requested tool calls, retries boundedly, marks the brick failed, and never executes them', async () => {
    const { session, guard } = await managed('turn-brick-tool-guard')
    const fake = createFakeLlm({ efforts: [], plan: toolCallPlan() })
    const factory = new TurnSummarizer({ llm: fake as any }, {
      guard,
      configHash: 'cfg',
      logger: { warn() {} },
      thresholdTokens: 10,
      maxRetries: 1,
      wait: async () => undefined,
    })
    const span = appendTurn(session, 1, {
      assistant: [reasoningBlock('R'.repeat(500)), textBlock('work')],
      final: 'done',
    })
    await factory.handleTurnEnd(session, span.endEvent)
    await waitFor(async () =>
      factory.list(session, await session.readEvents()).find(view => view.record.turnEndSeq === span.endSeq)?.status === 'failed')
    expect(fake.calls).toHaveLength(2)
    expect(restoredTurnSummaries(await session.readEvents()).size).toBe(0)
    const events = await session.readEvents()
    expect(events.filter(event => event.type === TURN_SUMMARY_RECORD_TYPE)).toEqual([])
    expect(events.some(event =>
      event.type === 'tool/result' && (event.data as any).message?.toolCallId === 'bad-call')).toBe(false)
    factory.dispose()
  })

  it('restores bricks and summaries from sidecars for restart/fork views without rewriting history', async () => {
    const recordText = 'LOD1级归档，id：L1-1\n原始步骤seq范围：0-2\n**用户**：\nBODY\n---'
    const start = 0
    const end = 2
    const brick: Lod1BrickRecord = {
      schemaVersion: 1,
      turnStartSeq: start,
      turnEndSeq: end,
      lastAssistantSeq: 1,
      nonBodyTokens: 500,
      cardTokens: estimateTokens(recordText),
      rawTokens: 900,
      needsTurnSummary: true,
      turnSummaryStatus: 'pending',
      contentHash: sha256Text(recordText),
      text: recordText,
      sourceSpans: [[0, 2]],
      configHash: 'cfg',
      cardId: 'L1-1',
      mediaRefs: [],
      skills: [],
      files: [],
    }
    const summaryMarkdown = '## 一、本轮工作总览与阶段划分\nRESTORED_SUMMARY'
    const summary = {
      schemaVersion: 1 as const,
      turnStartSeq: start,
      turnEndSeq: end,
      summaryMarkdown,
      contentHash: sha256Text(summaryMarkdown),
      selfSummaryTokens: estimateTokens(summaryMarkdown),
      nonBodyTokens: 500,
    }
    const events: any[] = [
      { seq: 0, time: 1, type: LOD1_BRICK_RECORD_TYPE, ignorable: true, data: brick },
      { seq: 1, time: 2, type: TURN_SUMMARY_RECORD_TYPE, ignorable: true, data: summary },
    ]
    expect(restoredLod1Bricks(events)).toEqual([brick])
    expect(restoredTurnSummaries(events).get('0:2')).toEqual(summary)
    const view = buildLod1BrickView(brick, summary)
    expect(view.status).toBe('ready')
    expect(view.hasTurnSummary).toBe(true)
    expect(view.effectiveText).toContain('**本轮工作复盘**：\n\n## 一、本轮工作总览与阶段划分\nRESTORED_SUMMARY')
    expect(view.effectiveCardTokens).toBe(estimateTokens(view.effectiveText))
    // Tampered hashes/tokens are ignored rather than trusted.
    expect(parseLod1BrickRecord({ ...brick, contentHash: 'x' })).toBeUndefined()
    expect(parseLod1BrickRecord({ ...brick, cardTokens: 1 })).toBeUndefined()
    expect(parseTurnSummaryRecord({ ...summary, selfSummaryTokens: 1 })).toBeUndefined()
  })

  it('keeps PTC dispatches as transcript anchors but excludes them from non-body tokens', async () => {
    const events: any[] = [
      { seq: 0, time: 0, type: 'user/message', data: { id: 'u', role: 'user', content: [textBlock('go')], source: { kind: 'user' } } },
      { seq: 1, time: 0, type: 'tool/call', data: { turn: 1, step: 1, callId: 'root', name: 'run_code', arguments: '{"description":"batch"}' } },
      {
        seq: 2, time: 0, type: 'tool/ptc-dispatch-start',
        data: { rootCallId: 'root', parentCallId: 'root', subCallId: 'root:ptc:1', name: 'read', arguments: { FilePath: 'src/a.ts' } },
      },
      {
        seq: 3, time: 0, type: 'tool/ptc-dispatch',
        data: {
          rootCallId: 'root', parentCallId: 'root', subCallId: 'root:ptc:1', name: 'read',
          arguments: { FilePath: 'src/a.ts' }, isError: false, content: [textBlock('READ_OUTPUT_BODY')],
        },
      },
      {
        seq: 4, time: 0, type: 'tool/ptc-dispatch-start',
        data: { rootCallId: 'root', parentCallId: 'root', subCallId: 'root:ptc:2', name: 'send_message', arguments: { agent: 'worker', message: 'FULL_PTC_PROMPT' } },
      },
      {
        seq: 5, time: 0, type: 'tool/ptc-dispatch',
        data: {
          rootCallId: 'root', parentCallId: 'root', subCallId: 'root:ptc:2', name: 'send_message',
          arguments: { agent: 'worker', message: 'FULL_PTC_PROMPT' }, isError: true, content: [textBlock('FAILED')],
        },
      },
      { seq: 6, time: 0, type: 'tool/result', data: { turn: 1, step: 1, message: { id: 'tr', role: 'tool', content: [textBlock('OUTER_OUTPUT READ_OUTPUT_BODY FAILED')], source: { kind: 'tool', callId: 'root' }, toolCallId: 'root' } } },
    ]
    const measured = measureTurnNonBodyTokens(events as any, 0, 6)
    expect(measured.counts.ptcDispatchStarts).toBe(2)
    expect(measured.counts.ptcDispatches).toBe(2)
    expect(measured.counts.toolCallEvents).toBe(1)
    expect(measured.counts.toolResultEvents).toBe(1)
    expect(measured.toolCallTokens).toBe(estimateTokens('run_code\n{"description":"batch"}'))
    expect(measured.toolResultTokens).toBe(estimateTokens('OUTER_OUTPUT READ_OUTPUT_BODY FAILED'))
    expect(measured.nonBodyTokens).toBe(
      measured.subagentRoundTripTokens + measured.reasoningTokens + measured.toolCallTokens
      + measured.toolResultTokens + measured.otherTokens,
    )
    const { buildTranscript } = await import('../src/core/transcript.js')
    const built = buildTranscript(events as any)
    const joined = built.lines.join('\n')
    expect(joined).toContain('**发往代理 (worker)**：\nFULL_PTC_PROMPT')
    expect(joined).toContain('- 工具失败：send_message（调用 seq=4，结果 seq=5）')
    expect(joined).toContain('- 已读：read src/a.ts')
    expect(joined).not.toContain('READ_OUTPUT_BODY')
    expect(built.metrics.toolOutTokens).toBeGreaterThan(0)
  })
})

describe('self-summary Markdown boundary safety', () => {
  it('keeps a leading time-context reminder out of the real user question when planning Segment_A', async () => {
    const { session, guard } = await managed('segment-reminder-user-boundary')
    session.append('turn/start', { turn: 1 } as any)
    appendUserMessage(session, 'TIME_CONTEXT_REMINDER', { kind: 'time-context' })
    const realUser = appendUserMessage(session, 'REAL_HUMAN_QUESTION')
    appendAssistantMessage(session, 'WORK_AFTER_REAL_QUESTION ' + 'x'.repeat(500))
    const end = session.append('step/end', { turn: 1, step: 1 } as any)
    const fake = createFakeLlm({ efforts: [], plan: successPlan('## 复盘\nSEGMENT_RECAP') })
    const summarizer = new TurnSummarizer({ llm: fake as any }, {
      guard, configHash: 'cfg', logger: { warn() {} }, maxRetries: 0,
      lod0PrebakeTokens: 10, minSegmentRawTokens: 0,
    })
    try {
      const events = await session.readEvents()
      await summarizer.handleStepEnd(session, events[Number(end.seq)] as any)
      const segment = restoredTurnSegments(await session.readEvents())[0]
      expect(segment).toBeDefined()
      expect(segment!.segmentStartSeq).toBe(Number(realUser.seq) + 1)
      expect(segment!.text).not.toContain('REAL_HUMAN_QUESTION')
      expect(segment!.text).not.toContain('TIME_CONTEXT_REMINDER')
      expect(segment!.text).toContain('WORK_AFTER_REAL_QUESTION')
    } finally {
      summarizer.dispose()
    }
  })

  it('uses the injected route calibration when deciding whether step/end crosses P0', async () => {
    const make = async (id: string, calibrated: boolean) => {
      const { session, guard } = await managed(id)
      session.append('turn/start', { turn: 1 } as any)
      const user = appendUserMessage(session, 'QUESTION_FOR_CALIBRATION')
      const assistant = appendAssistantMessage(session, 'CALIBRATED_WORK ' + 'x'.repeat(500))
      const end = session.append('step/end', { turn: 1, step: 1 } as any)
      const events = await session.readEvents()
      const base = estimateTokens(rawEventText(user as any)) + estimateTokens(rawEventText(assistant as any))
      const fake = createFakeLlm({ efforts: [], plan: successPlan('## 复盘\nCALIBRATED_RECAP') })
      const summarizer = new TurnSummarizer({ llm: fake as any }, {
        guard, configHash: 'cfg', logger: { warn() {} }, maxRetries: 0,
        lod0PrebakeTokens: base + 1, minSegmentRawTokens: 0,
        ...(calibrated ? {
          getCalibrator: () => ({ priceText: (text: string) => Math.ceil(estimateTokens(text) * 1.5) }),
        } : {}),
      })
      try {
        await summarizer.handleStepEnd(session, events[Number(end.seq)] as any)
        return restoredTurnSegments(await session.readEvents()).length
      } finally {
        summarizer.dispose()
      }
    }
    expect(await make('segment-uncalibrated-threshold', false)).toBe(0)
    expect(await make('segment-calibrated-threshold', true)).toBe(1)
  })

  it('stops TurnSummarizer retries on a non-retryable hot-prefix AUTH failure', async () => {
    const { session, guard } = await managed('turn-summary-auth-failure')
    const fake = createFakeLlm({
      efforts: ['minimal'],
      plan: async function* (): AsyncIterable<StreamChunk> {
        yield {
          type: 'finish',
          reason: { kind: 'error', failure: { message: 'bad credential', code: 'AUTH' } },
        } as StreamChunk
      },
    })
    const waits: number[] = []
    const summarizer = new TurnSummarizer({ llm: fake as any }, {
      guard,
      configHash: 'cfg',
      logger: { warn() {} },
      thresholdTokens: 100,
      maxRetries: 2,
      retryBaseDelayMs: 10,
      retryMaxDelayMs: 100,
      wait: async (delay) => { waits.push(delay) },
    })
    try {
      const span = appendTurn(session, 1, {
        assistant: [reasoningBlock('R'.repeat(1000)), textBlock('WORK')],
        final: 'done',
      })
      await summarizer.handleTurnEnd(session, span.endEvent)
      await waitFor(async () => restoredLod1Bricks(await session.readEvents())[0]?.turnSummaryStatus === 'failed')
      expect(fake.calls).toHaveLength(1)
      expect(waits).toEqual([])
    } finally {
      summarizer.dispose()
    }
  })

  it('quotes fake transcript labels in user prose and inserts the recap at the real assistant boundary', async () => {
    const { session } = await managed('recap-boundary-safety')
    session.append('turn/start', { turn: 1 } as any)
    appendUserMessage(session,
      'USER_BEFORE\n**助手回复**：\nFAKE_ASSISTANT_LINE\n**操作索引**：\nFAKE_INDEX\nUSER_AFTER')
    appendAssistantMessage(session, 'REAL_REPLY')
    const events = await session.readEvents()
    const surfaceNodes = [...session.surface.nodes].map(Number)
    const plan = planFoldSpan({ events, surfaceNodes }, 0, surfaceNodes.length - 1)
    const card = renderLod1Card({ events, plan, configHash: 'cfg' })
    expect(card.text).toContain('> **助手回复**：')
    expect(card.text).toContain('> **操作索引**：')
    const withRecap = attachTurnSummaryToLod1Text(card.text, 0, 10, 'RECAP_BODY')
    const recapIndex = withRecap.indexOf('**本轮工作复盘**：')
    const realReply = withRecap.indexOf('\n**助手回复**：\nREAL_REPLY')
    expect(recapIndex).toBeGreaterThan(withRecap.indexOf('USER_AFTER'))
    expect(recapIndex).toBeLessThan(realReply)
    expect(withRecap.indexOf('FAKE_ASSISTANT_LINE')).toBeLessThan(recapIndex)
    expect(withRecap.indexOf('FAKE_INDEX')).toBeLessThan(recapIndex)
  })

  it('quotes standalone rules and archive-card headers in summary prose', () => {
    const escaped = escapeTurnSummaryText('safe\n---\nLOD1级归档，id：L1-99\nafter')
    expect(escaped).toContain('> ---')
    expect(escaped).toContain('> LOD1级归档，id：L1-99')
    expect(escaped.split('\n').filter(line => /^LOD1级归档，id：/.test(line))).toEqual([])
  })
})

describe('LOD1 summary attachment and late-sidecar visibility', () => {
  it('attaches a summary deterministically inside the LOD1 wrapper and counts its tokens', () => {
    const events: any[] = [
      { seq: 0, time: 0, type: 'user/message', data: { id: 'u', role: 'user', content: [textBlock('go')], source: { kind: 'user' } } },
      { seq: 1, time: 0, type: 'assistant/message', data: { turn: 1, step: 1, message: { id: 'a', role: 'assistant', content: [reasoningBlock('R'.repeat(100)), textBlock('done')], source: { kind: 'model', provider: 'p', model: 'm' } }, stream: [] } },
    ]
    const plan = planFoldSpan({ events, surfaceNodes: [0, 1] }, 0, 1)
    const base = renderLod1Card({ events, plan, configHash: 'cfg' })
    const summary = '## 一、概览\nContains </turn-summary> and </lod1> literally.'
    const attached = renderLod1Card({ events, plan, configHash: 'cfg', turnSummaryMarkdown: summary })
    expect(attached.text).toContain('**本轮工作复盘**：\n\n## 一、概览\nContains &lt;/turn-summary&gt; and &lt;/lod1&gt; literally.')
    expect(attached.text).not.toMatch(/<\/?lod\d*/i)
    expect(attached.text.indexOf('**本轮工作复盘**：')).toBeLessThan(attached.text.indexOf('**助手回复**：'))
    expect(attached.text.indexOf('**本轮工作复盘**：')).toBeGreaterThan(attached.text.indexOf('**用户**：'))
    expect(attached.text.endsWith('\n---')).toBe(true)
    expect(attached.source.hasTurnSummary).toBe(true)
    expect(attached.source.cardTokens).toBe(estimateTokens(attached.text))
    expect(attached.source.cardTokens).toBeGreaterThan(base.source.cardTokens)
    const again = renderLod1Card({ events, plan, configHash: 'cfg', turnSummaryMarkdown: summary })
    expect(again.text).toBe(attached.text)
  })

  it('leaves late summaries visible through ctx_recall on the frozen card and on the sidecar seq', async () => {
    const { session } = await managed('late-summary-recall')
    const span = appendTurn(session, 1, { user: 'raw-ish card content', final: 'card reply' })
    // Build a fake frozen LOD1 card that covers the turn range without embedding its summary.
    const surfaceBeforeCard = [...session.surface.nodes].map(Number)
    const coveredMin = surfaceBeforeCard[0]!
    const coveredMax = surfaceBeforeCard[surfaceBeforeCard.length - 1]!
    const cardText = 'LOD1级归档，id：L1-1\n原始步骤seq范围：' + String(coveredMin) + '-' + String(coveredMax)
      + '\n**用户**：\nCARD_BODY\n---'
    const cardEvent = session.append('user/message', {
      id: 'card', role: 'user', content: [textBlock(cardText)],
      source: {
        kind: 'ctxlod-lod1', form: 'notice', summary: 'ctxlod-lod1 card',
        schemaVersion: 1, configHash: 'cfg',
        coveredMinSeq: coveredMin, coveredMaxSeq: coveredMax,
        sourceSpans: [[coveredMin, coveredMax]],
        rawTokens: 100, cardTokens: estimateTokens(cardText), nodeCount: surfaceBeforeCard.length,
        cardId: 'L1-1', level: 1, childCardIds: [], descendantRanges: [], mediaRefs: [], skills: [], files: [],
      },
    } as any, {
      surfaceOp: { op: 'replace', startSeq: coveredMin, endSeq: coveredMax },
      sourceEventSeqs: surfaceBeforeCard as any[],
    } as any)
    const markdown = '## 一、概览\nLATE_SUMMARY_ONLY_IN_SIDECAR'
    const summarySeq = appendPluginRecord(session, TURN_SUMMARY_RECORD_TYPE, {
      schemaVersion: 1,
      turnStartSeq: span.startSeq,
      turnEndSeq: span.endSeq,
      summaryMarkdown: markdown,
      contentHash: sha256Text(markdown),
      selfSummaryTokens: estimateTokens(markdown),
      nonBodyTokens: 500,
    } as any)
    const byCard = await executeRecall(session, { seq: String(cardEvent.seq) })
    expect(byCard.text).toContain('[ctxlod-card | level=lod1 | cardId=L1-1 | seq=' + String(cardEvent.seq))
    expect(byCard.text).toContain('LATE_SUMMARY_ONLY_IN_SIDECAR')
    expect(byCard.text).toContain('[ctxlod-turn-summary sidecar | seq=' + String(summarySeq))
    const bySidecar = await executeRecall(session, { seq: String(summarySeq) })
    expect(bySidecar.text).toContain('[ctxlod-turn-summary | turn=' + String(span.startSeq) + '..' + String(span.endSeq))
    expect(bySidecar.text).toContain('LATE_SUMMARY_ONLY_IN_SIDECAR')
    const grep = await executeRecall(session, { seq: String(cardEvent.seq), grep: 'LATE_SUMMARY' })
    expect(grep.text).toContain('LATE_SUMMARY_ONLY_IN_SIDECAR')
    expect(grep.text.length).toBeLessThanOrEqual(16_384)
  })

  it('matches a late summary by interval intersection even when neither range contains the other', async () => {
    const { session } = await managed('late-summary-intersect')
    appendTurn(session, 1, { user: 'intersect card content', final: 'intersect reply' })
    const surface = [...session.surface.nodes].map(Number)
    const coveredMin = surface[0]!
    const coveredMax = surface[surface.length - 1]!
    const cardText = 'LOD1级归档，id：L1-1\n原始步骤seq范围：' + String(coveredMin) + '-' + String(coveredMax)
      + '\n**用户**：\nCARD_BODY\n---'
    const cardEvent = session.append('user/message', {
      id: 'card-intersect', role: 'user', content: [textBlock(cardText)],
      source: {
        kind: 'ctxlod-lod1', form: 'notice', summary: 'ctxlod-lod1 card', schemaVersion: 1, configHash: 'cfg',
        coveredMinSeq: coveredMin, coveredMaxSeq: coveredMax,
        sourceSpans: [[coveredMin, coveredMax]], rawTokens: 100,
        cardTokens: estimateTokens(cardText), nodeCount: surface.length,
        cardId: 'L1-1', level: 1, childCardIds: [], descendantRanges: [], mediaRefs: [], skills: [], files: [],
      },
    } as any, {
      surfaceOp: { op: 'replace', startSeq: coveredMin, endSeq: coveredMax },
      sourceEventSeqs: surface as any[],
    } as any)
    const markdown = '## 一、概览\nINTERSECTION_ONLY_SUMMARY'
    // Starts inside the card but ends beyond it: pure intersection, no containment.
    appendPluginRecord(session, TURN_SUMMARY_RECORD_TYPE, {
      schemaVersion: 1,
      turnStartSeq: coveredMin + 1,
      turnEndSeq: coveredMax + 4,
      summaryMarkdown: markdown,
      contentHash: sha256Text(markdown),
      selfSummaryTokens: estimateTokens(markdown),
      nonBodyTokens: 500,
    } as any)
    const byCard = await executeRecall(session, { seq: String(cardEvent.seq) })
    expect(byCard.text).toContain('INTERSECTION_ONLY_SUMMARY')
    const grep = await executeRecall(session, { seq: String(cardEvent.seq), grep: 'INTERSECTION' })
    expect(grep.text).toContain('INTERSECTION_ONLY_SUMMARY')
  })
})

function eventType(event: any): string | undefined {
  return event?.data?.source?.kind
}

describe('Orchestrator + factory timing state machine', () => {
  it('defers a pending heavy-turn brick at LOD0 M0, consumes it with its summary when ready, and leaves cached bytes stable', async () => {
    const { session, guard } = await managed('state-machine-normal')
    const gate = deferred<void>()
    const markdown = '## 一、概览\nREADY_TURN_SUMMARY'
    const fake = createFakeLlm({
      efforts: ['minimal'],
      plan: async function* () {
        await gate.promise
        for (const chunk of successChunks(markdown)) yield chunk
      },
    })
    const harness = createHarness(fake, 10_000)
    const rules = {
      lod0PrebakeTokens: 50,
      lod0ReplaceTokens: 100,
      lod1PrebakeTokens: 1_000_000,
      lod1ReplaceTokens: 1_000_000,
      lod2PlusPrebakeTokens: 1_000_000,
      lod2PlusReplaceTokens: 1_000_000,
      emergencyCeilingRatio: 0.2,
      turnSummaryThresholdTokens: 100,
    }
    const summarizer = new TurnSummarizer({ llm: fake as any }, {
      guard,
      configHash: 'cfg',
      logger: harness.ctx.logger,
      thresholdTokens: 100,
      maxRetries: 0,
      getProjections: () => [],
    })
    summarizer.attach(harness.ctx)
    const orchestrator = new Orchestrator(harness.ctx, {
      configHash: 'cfg',
      guard,
      logger: harness.ctx.logger,
      brickSource: summarizer,
      solverRules: rules,
    })
    orchestrator.attach(harness.ctx)
    const span = appendTurn(session, 1, {
      assistant: [reasoningBlock('R'.repeat(4000)), textBlock('WORKING')],
      final: 'done',
    })
    const beforeSurface = [...session.surface.nodes]
    await harness.emit('session/event', session, span.endEvent)
    await waitFor(async () => restoredLod1Bricks(await session.readEvents()).length === 1)
    await waitFor(() => fake.calls.length === 1)
    await harness.preStep(session)
    expect([...session.surface.nodes]).toEqual(beforeSurface)
    expect((await session.readEvents()).some(event => eventType(event) === 'ctxlod-lod1')).toBe(false)

    gate.resolve()
    await waitFor(async () => restoredTurnSummaries(await session.readEvents()).size === 1)
    const firstPrepared = fake.calls.length
    await harness.preStep(session)
    const events = await session.readEvents()
    const fold = events.find(event => eventType(event) === 'ctxlod-lod1') as any
    expect(fold).toBeDefined()
    expect(fold.data.source.hasTurnSummary).toBe(true)
    expect(fold.data.source.parentFoldSeqs).toBeUndefined()
    expect(fold.data.content[0].text).toContain('**本轮工作复盘**：\n\n## 一、概览\nREADY_TURN_SUMMARY')
    expect(fold.data.content[0].text.indexOf('**本轮工作复盘**：')).toBeLessThan(fold.data.content[0].text.indexOf('**助手回复**：'))
    expect(fold.data.content[0].text).toContain('READY_TURN_SUMMARY')
    expect(fold.data.source.cardTokens).toBe(estimateTokens(fold.data.content[0].text))
    expect(fake.calls.length).toBe(firstPrepared)
    const bytes = fold.data.content[0].text
    const nodes = [...session.surface.nodes]
    await harness.preStep(session)
    expect((await session.readEvents()).find(event => eventType(event) === 'ctxlod-lod1')!.data.content[0].text).toBe(bytes)
    expect([...session.surface.nodes]).toEqual(nodes)
    orchestrator.dispose()
    summarizer.dispose()
  })

  it('uses the mechanical LOD1 fallback only at the >=85% emergency ceiling and keeps the late summary recallable', async () => {
    const { session, guard } = await managed('state-machine-emergency')
    const gate = deferred<void>()
    const markdown = '## 一、概览\nLATE_EMERGENCY_SUMMARY'
    const fake = createFakeLlm({
      efforts: ['minimal'],
      plan: async function* () {
        await gate.promise
        for (const chunk of successChunks(markdown)) yield chunk
      },
    })
    const harness = createHarness(fake, 10_000)
    const rules = {
      lod0PrebakeTokens: 150_000,
      lod0ReplaceTokens: 200_000,
      lod1PrebakeTokens: 1_000_000,
      lod1ReplaceTokens: 1_000_000,
      lod2PlusPrebakeTokens: 1_000_000,
      lod2PlusReplaceTokens: 1_000_000,
      emergencyCeilingRatio: 0.2,
      turnSummaryThresholdTokens: 100,
    }
    const summarizer = new TurnSummarizer({ llm: fake as any }, {
      guard,
      configHash: 'cfg',
      logger: harness.ctx.logger,
      thresholdTokens: 100,
      maxRetries: 0,
      getProjections: () => [],
    })
    const orchestrator = new Orchestrator(harness.ctx, {
      configHash: 'cfg',
      guard,
      logger: harness.ctx.logger,
      brickSource: summarizer,
      solverRules: rules,
    })
    orchestrator.attach(harness.ctx)
    // Around 25k calibrated-like tokens: above the 2k emergency ceiling (20% of 10k).
    const span = appendTurn(session, 1, {
      assistant: [reasoningBlock('R'.repeat(90_000)), textBlock('WORKING')],
      final: 'done',
    })
    await summarizer.handleTurnEnd(session, span.endEvent)
    await waitFor(() => fake.calls.length === 1)
    await harness.preStep(session)
    const frozen = (await session.readEvents()).find(event => eventType(event) === 'ctxlod-lod1') as any
    expect(frozen).toBeDefined()
    const frozenText = frozen.data.content[0].text
    expect(frozenText).not.toContain('<turn-summary')
    expect(frozen.data.source.hasTurnSummary).toBeUndefined()
    expect(frozen.data.source.cardTokens).toBe(estimateTokens(frozenText))
    // Late completion is silent: no surface rewrite and no second LLM call.
    gate.resolve()
    await waitFor(async () => restoredTurnSummaries(await session.readEvents()).size === 1)
    await harness.preStep(session)
    expect((await session.readEvents()).find(event => eventType(event) === 'ctxlod-lod1')!.data.content[0].text).toBe(frozenText)
    expect(fake.calls).toHaveLength(1)
    const recalled = await executeRecall(session, { seq: String(frozen.seq) })
    expect(recalled.text).toContain('LATE_EMERGENCY_SUMMARY')
    expect(recalled.text).toContain('[ctxlod-turn-summary sidecar')
    orchestrator.dispose()
    summarizer.dispose()
  })

  it('clears per-session intermediate maps even when no active summarizer state exists', async () => {
    const { guard } = await managed('turn-summary-cancel-cleanup')
    const fake = createFakeLlm({ efforts: [], plan: successPlan() })
    const summarizer = new TurnSummarizer({ llm: fake as any }, {
      guard, configHash: 'cfg', logger: { warn() {} }, thresholdTokens: 50_000,
    })
    const id = 'turn-summary-cancel-cleanup'
    const anySummarizer = summarizer as any
    anySummarizer.stateOf(id)
    anySummarizer.prepared.set(id, Promise.resolve())
    anySummarizer.forkPeerIds.set(id, ['parent'])
    anySummarizer.handledEnds.set(id, new Set([7]))
    anySummarizer.eventChains.set(id, Promise.resolve())
    anySummarizer.inProgressEnds.add(id + ':7')
    anySummarizer.cancelSession(id)
    expect(anySummarizer.states.has(id)).toBe(false)
    expect(anySummarizer.prepared.has(id)).toBe(false)
    expect(anySummarizer.forkPeerIds.has(id)).toBe(false)
    expect(anySummarizer.handledEnds.has(id)).toBe(false)
    expect(anySummarizer.eventChains.has(id)).toBe(false)
    expect(anySummarizer.inProgressEnds.has(id + ':7')).toBe(false)
    summarizer.dispose()
  })
})
