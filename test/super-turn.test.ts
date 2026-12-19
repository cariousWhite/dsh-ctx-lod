import { describe, expect, it, vi } from 'vitest'
import type { GenerateOptions, StreamChunk, ToolSchema } from '@deepseek-ai/dsh-llm'
import type { Session } from '@deepseek-ai/dsh-session'
import { SessionGuard } from '../src/host/guard.js'
import { Orchestrator } from '../src/host/orchestrator.js'
import { TurnSummarizer } from '../src/host/turn-summarizer.js'
import {
  SEGMENT_SUMMARY_PROMPT,
  TURN_SUMMARY_PROMPT,
  buildLod1BrickView,
  restoredLod1Bricks,
  restoredTurnSegments,
  restoredTurnSummaries,
} from '../src/core/turn-summary.js'
import { estimateTokens } from '../src/core/tokens.js'
import { rawEventText } from '../src/core/lod1.js'
import {
  appendAssistantMessage,
  appendUserMessage,
  createRealSession,
  reasoningBlock,
  restoreRealSession,
  textBlock,
} from './fixtures.js'
import { createFakeLlm, deferred, successChunks, waitFor } from './baker-helpers.js'
import { sha256Json } from './baker-helpers.js'

const TOOL: ToolSchema = {
  name: 'probe',
  description: 'probe tool',
  parameters: { type: 'object', properties: {} },
}

const SEGMENT_MD = '## 一、本轮工作总览与阶段划分\nSEGMENT_A_MARKDOWN\n## 三、其他必须保留的极重要信息\nSEG_KEEP'
const TAIL_MD = '## 二、分步骤详细经过\nTAIL_INCREMENTAL_MARKDOWN'

function appendHeader(session: Session): void {
  session.append('request/header', {
    header: { config: { provider: 'test-provider', model: 'test-model' }, tools: [TOOL] },
    reason: 'initial',
  } as any)
}

function appendStep(session: Session, turn: number, step: number, reasoning: string, text: string): {
  startSeq: number
  endSeq: number
  assistantSeq: number
} {
  const start = session.append('step/start', { turn, step } as any)
  const assistant = appendAssistantMessage(session, [reasoningBlock(reasoning), textBlock(text)])
  const end = session.append('step/end', { turn, step } as any)
  return { startSeq: Number(start.seq), endSeq: Number(end.seq), assistantSeq: Number(assistant.seq) }
}

async function managed(id: string): Promise<{ session: Session; guard: SessionGuard; warnings: string[] }> {
  const { session } = createRealSession(id)
  const warnings: string[] = []
  const guard = new SessionGuard({ configHash: 'cfg', logger: { warn: (message: string) => warnings.push(message) } })
  guard.noteSessionCreated(session)
  expect(await guard.classify(session)).toBe('managed')
  return { session, guard, warnings }
}

function createHarness(llm: any, contextWindow = 10_000): { ctx: any; warnings: string[]; preStep: (session: Session) => Promise<void> } {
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
  return { ctx, warnings, preStep }
}

const RULES_BRANCH_A = {
  lod0PrebakeTokens: 400,
  lod0ReplaceTokens: 700,
  lod1PrebakeTokens: 1_000_000,
  lod1ReplaceTokens: 1_000_000,
  lod2PlusPrebakeTokens: 1_000_000,
  lod2PlusReplaceTokens: 1_000_000,
  emergencyCeilingRatio: 0.85,
  turnSummaryThresholdTokens: 100,
}

const RULES_BRANCH_B = { ...RULES_BRANCH_A, lod0ReplaceTokens: 7_000 }

async function prepareSegment(
  session: Session,
  guard: SessionGuard,
  llm: any,
): Promise<{ summarizer: TurnSummarizer; segmentEndSeq: number; turnEndSeq: number }> {
  const summarizer = new TurnSummarizer({ llm }, {
    guard,
    configHash: 'cfg',
    logger: { warn() {} },
    thresholdTokens: 100,
    lod0PrebakeTokens: 400,
    minSegmentRawTokens: 1,
    maxRetries: 0,
  })
  const turnStart = session.append('turn/start', { turn: 1 } as any)
  expect(turnStart.seq).toBeGreaterThanOrEqual(0)
  appendUserMessage(session, 'SUPER_USER_INPUT_MARKER')
  appendHeader(session)
  const step1 = appendStep(session, 1, 1, 'R'.repeat(1000), 'STEP_ONE_WORK')
  const step2 = appendStep(session, 1, 2, 'R'.repeat(1000), 'STEP_TWO_WORK')
  const beforeEvent = await session.readEvents()
  const lod0Before = beforeEvent.reduce((sum, event) => {
    if (event === undefined) return sum
    if (event.type === 'user/message' || event.type === 'assistant/message') {
      const seq = Number(event.seq)
      if (seq <= step2.endSeq && seq > Number(turnStart.seq)) return sum
    }
    return sum
  }, 0)
  expect(lod0Before).toBeGreaterThanOrEqual(0)
  await summarizer.handleStepEnd(session, beforeEvent[step2.endSeq] as any)
  await waitFor(async () => restoredTurnSegments(await session.readEvents()).some(seg => seg.status === 'ready'))
  let segmentEndSeq = 0
  for (const seg of restoredTurnSegments(await session.readEvents())) {
    if (seg.status === 'ready') segmentEndSeq = seg.segmentEndSeq
  }
  // finalize the turn with an explicit end event only when requested by caller.
  return { summarizer, segmentEndSeq, turnEndSeq: step2.endSeq }
}

describe('SPEC v3 intra-turn 150k/200k super-turn pipeline', () => {
  it('defers a pending Segment_A at M0, then replaces steps strictly after [User] atomically at pre-step', async () => {
    const { session, guard } = await managed('super-branch-a')
    const gate = deferred<void>()
    const fake = createFakeLlm({
      efforts: [],
      plan: async function* () {
        await gate.promise
        for (const chunk of successChunks(SEGMENT_MD)) yield chunk
      },
    })
    const harness = createHarness(fake, 10_000)
    const summarizer = new TurnSummarizer({ llm: fake }, {
      guard,
      configHash: 'cfg',
      logger: harness.ctx.logger,
      thresholdTokens: 100,
      lod0PrebakeTokens: 400,
      minSegmentRawTokens: 1,
      maxRetries: 0,
    })
    const orchestrator = new Orchestrator(harness.ctx, {
      configHash: 'cfg',
      guard,
      logger: harness.ctx.logger,
      brickSource: summarizer,
      solverRules: RULES_BRANCH_A,
    })
    orchestrator.attach(harness.ctx)
    try {
      const turnStart = session.append('turn/start', { turn: 1 } as any)
      const user = appendUserMessage(session, 'SUPER_USER_INPUT_MARKER')
      appendHeader(session)
      appendStep(session, 1, 1, 'R'.repeat(1000), 'STEP_ONE_WORK')
      const step2 = appendStep(session, 1, 2, 'R'.repeat(1000), 'STEP_TWO_WORK')
      const eventsAfter2 = await session.readEvents()
      await summarizer.handleStepEnd(session, eventsAfter2[step2.endSeq] as any)
      await waitFor(() => fake.calls.length === 1)
      expect((fake.calls[0]?.options?.messages as any[]).some(message =>
        JSON.stringify(message).includes('SUPER_USER_INPUT_MARKER'))).toBe(true)
      expect(fake.calls[0]?.options?.purpose).toBe('ctxlod-turn-summary')
      const segmentPrompt = (fake.calls[0]?.options?.messages as any[]).at(-1)?.content[0].text as string
      expect(segmentPrompt).toBe(SEGMENT_SUMMARY_PROMPT)
      expect(segmentPrompt).toContain('**当前断点状态**')
      expect(segmentPrompt).toContain('当前这一轮工作尚未结束')
      expect(segmentPrompt).not.toBe(TURN_SUMMARY_PROMPT)

      // Push the still-open turn past M0 while Segment_A is still baking.
      const step3 = appendStep(session, 1, 3, 'R'.repeat(1000), 'STEP_THREE_WORK')
      const beforePending = [...session.surface.nodes].map(Number)
      await harness.preStep(session)
      expect(session.surface.nodes.map(Number)).toEqual(beforePending)
      expect((await session.readEvents()).some(event => (event.data as any)?.source?.kind === 'ctxlod-lod1')).toBe(false)

      gate.resolve()
      await waitFor(async () => restoredTurnSegments(await session.readEvents()).some(seg => seg.status === 'ready'))
      // The deferred Segment_A is now ready and the next pre-step consumes it.
      await harness.preStep(session)
      const events: any[] = await session.readEvents()
      const card = events.find(event => event.data?.source?.kind === 'ctxlod-segment')
      expect(card).toBeDefined()
      expect(card.data.content[0].text).toContain('SEGMENT_A_MARKDOWN')
      expect(card.data.content[0].text.startsWith('LOD1级阶段归档，id：S1-1（不含开头用户提问）\n')).toBe(true)
      expect(card.data.source.cardId).toBeUndefined()
      expect(card.data.source.segmentId).toBe('S1-1')
      expect(card.data.source.summary).toMatch(/^S1-1 · 覆盖 seq \d+-\d+ · .*压缩 .*% · 含趁热自总结 · 重力合并：无$/)
      expect(card.data.content[0].text).not.toContain('STEP_ONE_WORK')
      expect(card.data.content[0].text).not.toContain('STEP_TWO_WORK')
      expect(card.data.source.stage).toBe('in-turn-segment')
      expect(card.data.content[0].text).not.toContain('SUPER_USER_INPUT_MARKER')
      expect(card.data.source.coveredMinSeq).toBeGreaterThan(Number(user.seq))
      const nodes = session.surface.nodes.map(Number)
      expect(nodes).toEqual([Number(user.seq), Number(card.seq), step3.assistantSeq])
      expect(events[Number(user.seq)]).toEqual(events[Number(user.seq)])
      expect(JSON.stringify(events[Number(user.seq)]?.data)).toContain('SUPER_USER_INPUT_MARKER')
      // Frozen replacement bytes survive restart/fork deriveMessages byte-for-byte.
      const hash = sha256Json(session.deriveMessages())
      const restored = restoreRealSession('super-branch-a', events)
      expect(sha256Json(restored.session.deriveMessages())).toBe(hash)
      expect(fake.calls).toHaveLength(1)
      expect(card.data.source.hasTurnSummary).toBe(true)
    } finally {
      orchestrator.dispose()
      summarizer.dispose()
    }
  })

  it('chains Segment_A -> Segment_B with dense endSeq+1 ranges and closes Tail with all summaries in order', async () => {
    const { session, guard } = await managed('super-multi-segment')
    const segA = '## 一、本轮工作总览与阶段划分\nSEGMENT_A_MARKDOWN\n## 三、其他必须保留的极重要信息与断点状态\n- **当前断点状态**：A_DONE_NEXT_B'
    const segB = '## 一、前半段工作总览与阶段划分\nSEGMENT_B_MARKDOWN\n## 三、其他必须保留的极重要信息与断点状态\n- **当前断点状态**：B_DONE_NEXT_TAIL'
    const tail = '## 二、分步骤详细经过\nTAIL_MARKDOWN_MULTI'
    const fake = createFakeLlm({
      efforts: [],
      plan: async function* (index: number) {
        const markdown = [segA, segB, tail][index] ?? tail
        for (const chunk of successChunks(markdown)) yield chunk
      },
    })
    const harness = createHarness(fake, 10_000)
    const summarizer = new TurnSummarizer({ llm: fake }, {
      guard,
      configHash: 'cfg',
      logger: harness.ctx.logger,
      thresholdTokens: 100,
      lod0PrebakeTokens: 400,
      minSegmentRawTokens: 1,
      maxRetries: 0,
    })
    const orchestrator = new Orchestrator(harness.ctx, {
      configHash: 'cfg',
      guard,
      logger: harness.ctx.logger,
      brickSource: summarizer,
      solverRules: RULES_BRANCH_A,
    })
    orchestrator.attach(harness.ctx)
    try {
      session.append('turn/start', { turn: 1 } as any)
      const user = appendUserMessage(session, 'SUPER_USER_INPUT_MARKER')
      appendHeader(session)
      const step1 = appendStep(session, 1, 1, 'R'.repeat(1000), 'STEP_ONE_WORK')
      const step2 = appendStep(session, 1, 2, 'R'.repeat(1000), 'STEP_TWO_WORK')
      const ev2 = await session.readEvents()
      await summarizer.handleStepEnd(session, ev2[step2.endSeq] as any)
      await waitFor(async () => restoredTurnSegments(await session.readEvents()).some(seg => seg.status === 'ready'))
      expect(fake.calls).toHaveLength(1)

      // Apply Segment_A at M0.
      const step3 = appendStep(session, 1, 3, 'R'.repeat(1000), 'STEP_THREE_WORK')
      await harness.preStep(session)
      let events = await session.readEvents()
      expect(events.filter(event => event.data?.source?.kind === 'ctxlod-segment')).toHaveLength(1)
      let segments = restoredTurnSegments(events)
      const a = segments[0]!
      expect(a.segmentStartSeq).toBe(Number(user.seq) + 1)
      expect(a.segmentEndSeq).toBe(step2.endSeq)
      expect(a.boundarySeq).toBe(step2.endSeq)
      expect(a.previousSegmentEndSeq).toBeUndefined()
      expect(a.surfaceStartSeq).toBe(step1.assistantSeq)
      expect(a.surfaceEndSeq).toBe(step2.assistantSeq)

      // Append step 4: the tail after Segment_A crosses P0 again -> Segment_B.
      const step4 = appendStep(session, 1, 4, 'R'.repeat(1000), 'STEP_FOUR_WORK')
      const ev4 = await session.readEvents()
      await summarizer.handleStepEnd(session, ev4[step4.endSeq] as any)
      await waitFor(() => fake.calls.length === 2)
      await waitFor(async () => restoredTurnSegments(await session.readEvents()).some(seg =>
        seg.segmentEndSeq === step4.endSeq && seg.status === 'ready'))
      events = await session.readEvents()
      segments = restoredTurnSegments(events)
      const b = segments.find(seg => seg.segmentEndSeq === step4.endSeq)!
      expect(b.segmentStartSeq).toBe(a.segmentEndSeq + 1)
      expect(b.segmentEndSeq).toBe(step4.endSeq)
      expect(b.previousSegmentEndSeq).toBe(a.segmentEndSeq)
      expect(b.boundarySeq).toBe(step4.endSeq)
      expect(b.surfaceStartSeq).toBe(step3.assistantSeq)
      expect(b.surfaceEndSeq).toBe(step4.assistantSeq)
      const bPrompt = (fake.calls[1]?.options?.messages as any[]).at(-1)?.content[0].text as string
      expect(bPrompt).toContain('前段复盘截止锚点')
      expect(bPrompt).toContain('当前这一轮工作尚未结束，且前段步骤已经过复盘并冻结')
      expect(bPrompt).toContain('## 新增步骤详细经过')
      expect(bPrompt).toContain('A_DONE_NEXT_B')
      expect(bPrompt).toContain('前段最后执行的动作：assistant 输出：STEP_TWO_WORK')
      expect(bPrompt).not.toContain('## 工作总览与阶段划分')

      // Apply Segment_B at M0, then close the turn with a heavy tail.
      const step5 = appendStep(session, 1, 5, 'R'.repeat(1000), 'STEP_FIVE_WORK')
      await harness.preStep(session)
      const cards = (await session.readEvents()).filter(event => event.data?.source?.kind === 'ctxlod-segment')
      expect(cards).toHaveLength(2)
      const finalAssistant = appendAssistantMessage(session, 'FINAL_REPLY_MULTI')
      const turnEnd = session.append('turn/end', { turn: 1, reason: { kind: 'completed' } } as any)
      await summarizer.handleTurnEnd(session, turnEnd)
      await waitFor(() => fake.calls.length === 3)
      await waitFor(async () => restoredTurnSummaries(await session.readEvents()).size === 1)
      expect(fake.calls).toHaveLength(3)
      const tailPrompt = (fake.calls[2]?.options?.messages as any[]).at(-1)?.content[0].text as string
      expect(tailPrompt).toContain('前段复盘截止锚点')
      expect(tailPrompt).toContain('本轮工作现已结束，前段步骤已经过复盘并冻结')
      expect(tailPrompt).toContain('B_DONE_NEXT_TAIL')
      expect(tailPrompt).toContain('前段最后执行的动作：assistant 输出：STEP_FOUR_WORK')
      expect(tailPrompt).toContain('不要复述最终回复正文里的内容')

      events = await session.readEvents()
      segments = restoredTurnSegments(events)
      expect(segments.map(seg => seg.segmentStartSeq)).toEqual([Number(user.seq) + 1, a.segmentEndSeq + 1])
      for (let index = 1; index < segments.length; index += 1) {
        expect(segments[index]!.segmentStartSeq).toBe(segments[index - 1]!.segmentEndSeq + 1)
        expect(segments[index]!.previousSegmentEndSeq).toBe(segments[index - 1]!.segmentEndSeq)
      }
      const summary = [...restoredTurnSummaries(events).values()][0]!
      expect(summary.summaryMarkdown).toBe([
        '**本轮工作复盘 · 阶段 1**：\n\n' + segA,
        '**本轮工作复盘 · 阶段 2**：\n\n' + segB,
        '**尾段收口**：\n\n' + tail,
      ].join('\n\n'))
      expect(summary.turnStartSeq).toBe(1)
      expect(summary.turnEndSeq).toBe(Number(turnEnd.seq))
      expect(summary.summaryMarkdown.indexOf('SEGMENT_A_MARKDOWN')).toBeLessThan(
        summary.summaryMarkdown.indexOf('SEGMENT_B_MARKDOWN'))
      expect(summary.summaryMarkdown.indexOf('SEGMENT_B_MARKDOWN')).toBeLessThan(
        summary.summaryMarkdown.indexOf('TAIL_MARKDOWN_MULTI'))
      expect(Number(finalAssistant.seq)).toBeGreaterThan(step5.assistantSeq)
      expect(turnEnd.seq).toBeGreaterThan(0)
      // Frozen bytes still replay identically after restart/fork.
      const hash = sha256Json(session.deriveMessages())
      expect(sha256Json(restoreRealSession('super-multi-segment', events).session.deriveMessages())).toBe(hash)
    } finally {
      orchestrator.dispose()
      summarizer.dispose()
    }
  })

  it('closes a light tail (<=50k) with zero extra model calls and stores one complete turn brick without front replacement', async () => {
    const { session, guard } = await managed('super-branch-b-light')
    const fake = createFakeLlm({
      efforts: [],
      plan: async function* () {
        for (const chunk of successChunks(SEGMENT_MD)) yield chunk
      },
    })
    const { summarizer, segmentEndSeq } = await prepareSegment(session, guard, fake)
    expect(fake.calls).toHaveLength(1)
    const turnStartSeq = 1
    const finalAssistant = appendAssistantMessage(session, 'FINAL_REPLY_LIGHT')
    const turnEnd = session.append('turn/end', { turn: 1, reason: { kind: 'completed' } } as any)
    await summarizer.handleTurnEnd(session, turnEnd)
    await waitFor(async () => restoredTurnSummaries(await session.readEvents()).size === 1)
    expect(fake.calls).toHaveLength(1)
    const events = await session.readEvents()
    const bricks = restoredLod1Bricks(events)
    expect(bricks).toHaveLength(1)
    expect(bricks[0]).toMatchObject({
      turnStartSeq,
      turnEndSeq: Number(turnEnd.seq),
      lastAssistantSeq: Number(finalAssistant.seq),
      needsTurnSummary: true,
      turnSummaryStatus: 'ready',
      summaryEmbedded: true,
    })
    expect(bricks[0]!.text).toContain('SUPER_USER_INPUT_MARKER')
    expect(bricks[0]!.text).toContain('FINAL_REPLY_LIGHT')
    const summaries = restoredTurnSummaries(events)
    expect(summaries.size).toBe(1)
    const summary = [...summaries.values()][0]!
    expect(summary.turnStartSeq).toBe(turnStartSeq)
    expect(summary.turnEndSeq).toBe(Number(turnEnd.seq))
    expect(summary.summaryMarkdown).toBe('**本轮工作复盘 · 阶段 1**：\n\n' + SEGMENT_MD)
    expect(segmentEndSeq).toBeGreaterThan(0)
    const view = buildLod1BrickView(bricks[0]!, summary)
    expect(view.status).toBe('ready')
    expect(view.effectiveText).toContain('**本轮工作复盘 · 阶段 1**：\n\n' + SEGMENT_MD)
    expect(view.effectiveText).toContain('SEGMENT_A_MARKDOWN')
    // Front never replaced the just-ended turn before LOD0 reaches its M0.
    expect(events.some(event => (event.data as any)?.source?.kind === 'ctxlod-lod1')).toBe(false)

    // Once LOD0 crosses M0, the complete sealed turn brick replaces the whole
    // closed turn, including its [User] input and combined Segment_A summary.
    const harness = createHarness(fake, 10_000)
    const orchestrator = new Orchestrator(harness.ctx, {
      configHash: 'cfg',
      guard,
      logger: harness.ctx.logger,
      brickSource: summarizer,
      solverRules: { ...RULES_BRANCH_B, lod0ReplaceTokens: 500 },
    })
    orchestrator.attach(harness.ctx)
    try {
      await harness.preStep(session)
      const after: any[] = await session.readEvents()
      const card = after.find(event => event.data?.source?.kind === 'ctxlod-lod1')
      expect(card).toBeDefined()
      expect(card.data.content[0].text).toContain('SUPER_USER_INPUT_MARKER')
      expect(card.data.content[0].text).toContain('FINAL_REPLY_LIGHT')
      expect(card.data.content[0].text).toContain('SEGMENT_A_MARKDOWN')
      expect(card.data.content[0].text).toContain('**本轮工作复盘 · 阶段 1**：\n\n' + SEGMENT_MD)
      expect(card.data.content[0].text.indexOf('**本轮工作复盘**：')).toBeLessThan(card.data.content[0].text.indexOf('**助手回复**：'))
      expect(session.surface.nodes.length).toBe(1)
      expect(Number(session.surface.nodes[0])).toBe(Number(card.seq))
      expect(fake.calls).toHaveLength(1)
      const hash = sha256Json(session.deriveMessages())
      const restoredAfter = restoreRealSession('super-branch-b-light', after)
      expect(sha256Json(restoredAfter.session.deriveMessages())).toBe(hash)
    } finally {
      orchestrator.dispose()
      summarizer.dispose()
    }
  })

  it('treats an empty tail before the final assistant as zero non-body tokens', async () => {
    const { session, guard } = await managed('super-tail-empty-before-final')
    const fake = createFakeLlm({
      efforts: [],
      plan: async function* () {
        for (const chunk of successChunks(SEGMENT_MD)) yield chunk
      },
    })
    const { summarizer } = await prepareSegment(session, guard, fake)
    expect(fake.calls).toHaveLength(1)
    // The last segment ends immediately before this reasoning-heavy final
    // assistant message: tailStart > tailEnd and the tail has no non-body work.
    const finalAssistant = appendAssistantMessage(session, [
      reasoningBlock('R'.repeat(2000)), textBlock('FINAL_WITH_REASONING'),
    ])
    const turnEnd = session.append('turn/end', { turn: 1, reason: { kind: 'completed' } } as any)
    await summarizer.handleTurnEnd(session, turnEnd)
    await waitFor(async () => restoredTurnSummaries(await session.readEvents()).size === 1)
    expect(fake.calls).toHaveLength(1)
    const bricks = restoredLod1Bricks(await session.readEvents())
    expect(bricks).toHaveLength(1)
    expect(bricks[0]!.lastAssistantSeq).toBe(Number(finalAssistant.seq))
    expect(bricks[0]!.summaryEmbedded).toBe(true)
    summarizer.dispose()
  })

  it('closes a heavy tail (>50k) with one unified hasPrev+isTurnEnd call and combines all summaries in order', async () => {
    const { session, guard } = await managed('super-branch-b-heavy')
    const fake = createFakeLlm({
      efforts: [],
      plan: async function* (index: number) {
        const markdown = index === 0 ? SEGMENT_MD : TAIL_MD
        for (const chunk of successChunks(markdown)) yield chunk
      },
    })
    const { summarizer, segmentEndSeq } = await prepareSegment(session, guard, fake)
    expect(fake.calls).toHaveLength(1)
    const tail = appendStep(session, 1, 3, 'T'.repeat(1000), 'TAIL_WORK_AFTER_SEGMENT')
    const finalAssistant = appendAssistantMessage(session, 'FINAL_REPLY_HEAVY')
    const turnEnd = session.append('turn/end', { turn: 1, reason: { kind: 'completed' } } as any)
    await summarizer.handleTurnEnd(session, turnEnd)
    await waitFor(() => fake.calls.length === 2)
    await waitFor(async () => restoredTurnSummaries(await session.readEvents()).size === 1)
    expect(fake.calls).toHaveLength(2)
    const incrementalOptions = fake.calls[1]?.options
    const prompt = (incrementalOptions?.messages as any[])[(incrementalOptions?.messages as any[]).length - 1]
      .content[0].text as string
    expect(prompt).toContain('前段复盘截止锚点')
    expect(prompt).toContain('前段最后执行的动作：')
    expect(prompt).toContain('前段已覆盖的章节与断点状态：')
    expect(prompt).toContain('本轮工作现已结束，前段步骤已经过复盘并冻结')
    expect(prompt).toContain('不要复述最终回复正文里的内容')
    expect(prompt).not.toContain('{{')
    expect(prompt).not.toBe('')
    expect(incrementalOptions?.purpose).toBe('ctxlod-turn-summary')
    expect((incrementalOptions?.messages as any[]).some(message =>
      JSON.stringify(message).includes('FINAL_REPLY_HEAVY') || JSON.stringify(message).includes('TAIL_WORK_AFTER_SEGMENT')))
      .toBe(true)
    expect(Number(tail.assistantSeq)).toBeGreaterThan(segmentEndSeq)
    const events = await session.readEvents()
    const bricks = restoredLod1Bricks(events)
    expect(bricks).toHaveLength(1)
    expect(bricks[0]!.lastAssistantSeq).toBe(Number(finalAssistant.seq))
    const summary = [...restoredTurnSummaries(events).values()][0]!
    expect(summary.summaryMarkdown).toBe([
      '**本轮工作复盘 · 阶段 1**：\n\n' + SEGMENT_MD,
      '**尾段收口**：\n\n' + TAIL_MD,
    ].join('\n\n'))
    expect(summary.selfSummaryTokens).toBe(estimateTokens(summary.summaryMarkdown))
    const view = buildLod1BrickView(bricks[0]!, summary)
    expect(view.effectiveText).toContain('SEGMENT_A_MARKDOWN')
    expect(view.effectiveText).toContain('TAIL_INCREMENTAL_MARKDOWN')
    expect(view.effectiveText.indexOf('SEGMENT_A_MARKDOWN')).toBeLessThan(
      view.effectiveText.indexOf('TAIL_INCREMENTAL_MARKDOWN'))
    expect(events.some(event => (event.data as any)?.source?.kind === 'ctxlod-lod1')).toBe(false)
    const ledger = summarizer.usageLedgerSnapshot(String(session.id))
    expect(ledger.segmentSummary).toMatchObject({ calls: 1, succeeded: 1, failed: 0, hotPrefixHits: 1, coldFallbacks: 0 })
    expect(ledger.turnSummary).toMatchObject({ calls: 1, succeeded: 1, failed: 0, hotPrefixHits: 1, coldFallbacks: 0 })
    expect(ledger.total.calls).toBe(2)
    summarizer.dispose()
  })

  it('does not retry an AUTH failure from the super-turn tail LLM call', async () => {
    const { session, guard } = await managed('super-tail-auth-no-retry')
    const fake = createFakeLlm({
      efforts: [],
      plan: async function* (index: number) {
        if (index === 0) {
          for (const chunk of successChunks(SEGMENT_MD)) yield chunk
          return
        }
        yield {
          type: 'finish',
          reason: {
            kind: 'error',
            failure: { message: 'bad credentials', code: 'AUTH', status: 401 },
          },
        } as StreamChunk
      },
    })
    const waits: number[] = []
    const summarizer = new TurnSummarizer({ llm: fake as any }, {
      guard,
      configHash: 'cfg',
      logger: { warn() {} },
      thresholdTokens: 100,
      lod0PrebakeTokens: 400,
      minSegmentRawTokens: 1,
      maxRetries: 2,
      retryBaseDelayMs: 10,
      retryMaxDelayMs: 20,
      wait: async (delay: number) => { waits.push(delay) },
    })
    try {
      session.append('turn/start', { turn: 1 } as any)
      appendUserMessage(session, 'SUPER_TAIL_AUTH_USER')
      appendHeader(session)
      appendStep(session, 1, 1, 'R'.repeat(1000), 'STEP_ONE_WORK')
      const step2 = appendStep(session, 1, 2, 'R'.repeat(1000), 'STEP_TWO_WORK')
      const before = await session.readEvents()
      await summarizer.handleStepEnd(session, before[step2.endSeq] as any)
      await waitFor(async () => restoredTurnSegments(await session.readEvents())
        .some(segment => segment.status === 'ready'))
      expect(fake.calls).toHaveLength(1)

      appendStep(session, 1, 3, 'T'.repeat(1000), 'TAIL_WORK_AUTH')
      appendAssistantMessage(session, 'FINAL_REPLY_AUTH')
      const turnEnd = session.append('turn/end', { turn: 1, reason: { kind: 'completed' } } as any)
      await summarizer.handleTurnEnd(session, turnEnd)
      await waitFor(() => fake.calls.length === 2)
      await waitFor(async () => restoredLod1Bricks(await session.readEvents())
        .some(brick => brick.turnSummaryStatus === 'failed'))
      await new Promise<void>(resolve => setTimeout(resolve, 20))
      expect(fake.calls).toHaveLength(2)
      expect(waits).toEqual([])
    } finally {
      summarizer.dispose()
    }
  })

  it('restores a ready Segment sidecar on restart/fork and commits identical frozen bytes with no extra model call', async () => {
    const { session, guard } = await managed('super-restore')
    const fake = createFakeLlm({
      efforts: [],
      plan: async function* () {
        for (const chunk of successChunks(SEGMENT_MD)) yield chunk
      },
    })
    const { summarizer } = await prepareSegment(session, guard, fake)
    expect(fake.calls).toHaveLength(1)
    summarizer.dispose()
    const events = await session.readEvents()
    const ready = restoredTurnSegments(events).find(segment => segment.status === 'ready')
    expect(ready).toBeDefined()

    for (const seeded of [false, true]) {
      const forbidden = createFakeLlm({
        efforts: [],
        plan: async function* () { throw new Error('restored segment must not call the model') },
      })
      const restored = restoreRealSession('super-restore', events, seeded)
      const restoredGuard = new SessionGuard({ configHash: 'cfg', logger: { warn() {} } })
      expect(await restoredGuard.classify(restored.session)).toBe('managed')
      const harness = createHarness(forbidden, 10_000)
      const restoredSummarizer = new TurnSummarizer({ llm: forbidden }, {
        guard: restoredGuard,
        configHash: 'cfg',
        logger: harness.ctx.logger,
        thresholdTokens: 100,
        lod0PrebakeTokens: 400,
        minSegmentRawTokens: 1,
        maxRetries: 0,
      })
      const restoredOrchestrator = new Orchestrator(harness.ctx, {
        configHash: 'cfg',
        guard: restoredGuard,
        logger: harness.ctx.logger,
        brickSource: restoredSummarizer,
        solverRules: { ...RULES_BRANCH_A, lod0ReplaceTokens: 500 },
      })
      restoredOrchestrator.attach(harness.ctx)
      try {
        await harness.preStep(restored.session)
        const after: any[] = await restored.session.readEvents()
        const card = after.find(event => event.data?.source?.kind === 'ctxlod-segment')
        expect(card).toBeDefined()
        expect(card.data.content[0].text).toBe(ready!.text)
        expect(card.data.source.hasTurnSummary).toBe(true)
        expect(card.data.source.segmentId).toBe(ready!.segmentId)
        expect(forbidden.prepareCall).not.toHaveBeenCalled()
        const hash = sha256Json(restored.session.deriveMessages())
        const again = restoreRealSession('super-restore', after, seeded)
        expect(sha256Json(again.session.deriveMessages())).toBe(hash)
      } finally {
        restoredOrchestrator.dispose()
        restoredSummarizer.dispose()
      }
    }
  })

  it('runs super-turn tail closure as a visible cancellable background job without blocking pre-step', async () => {
    const { session, guard } = await managed('super-closure-nonblocking')
    const gate = deferred<void>()
    let tailBegun = false
    const fake = createFakeLlm({
      efforts: [],
      plan: async function* (index) {
        if (index === 0) {
          yield* successChunks(SEGMENT_MD)
          return
        }
        tailBegun = true
        await gate.promise
        yield* successChunks(TAIL_MD)
      },
    })
    const { summarizer } = await prepareSegment(session, guard, fake)
    const harness = createHarness(fake, 10_000)
    summarizer.attach(harness.ctx)
    try {
      appendAssistantMessage(session, [reasoningBlock('T'.repeat(1600)), textBlock('TAIL_WORK_AFTER_SEGMENT')])
      appendAssistantMessage(session, 'FINAL_TAIL_AFTER_SEGMENT')
      const endEvent = session.append('turn/end', { turn: 1, reason: { kind: 'completed' } } as any)
      // Model the host bus event that serializes turn/end handlers through eventChains.
      ;(summarizer as any).scheduleEvent(session, endEvent)
      await waitFor(() => tailBegun && fake.calls.length === 2)
      const sessionId = String(session.id)
      expect(summarizer.listTasks(sessionId)).toEqual(expect.arrayContaining([
        expect.objectContaining({
          kind: 'turn-summary',
          key: expect.stringContaining('brick:' + sessionId + ':1:'),
          status: 'baking',
        }),
      ]))

      // A pre-step waiting for the event chain must complete while the tail
      // generator is deliberately parked on a promise that ignores abort.
      const preStepCompleted = await Promise.race([
        summarizer.replenishClosedTurns(session, await session.readEvents()).then(() => true),
        new Promise<boolean>(resolve => setTimeout(() => resolve(false), 300)),
      ])
      expect(preStepCompleted).toBe(true)
      const state = (summarizer as any).states.get(sessionId)
      const jobController = state.active.controller as AbortController
      const tailSignal = (fake.calls[1]?.options as any).signal as AbortSignal
      expect(jobController.signal.aborted).toBe(false)
      expect(tailSignal.aborted).toBe(false)
      ;(summarizer as any).cancelSession(sessionId)
      expect(jobController.signal.aborted).toBe(true)
      expect(tailSignal.aborted).toBe(true)
      expect(summarizer.listTasks(sessionId)).toEqual([])
    } finally {
      gate.resolve()
      summarizer.dispose()
    }
  })
})
