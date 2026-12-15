import { describe, expect, it, vi } from 'vitest'
import type { GenerateOptions, StreamChunk, TokenUsage, ToolSchema } from '@deepseek-ai/dsh-llm'
import { deriveEventMessage } from '@deepseek-ai/dsh-session'
import { foldSurface } from '@deepseek-ai/dsh-session-store'
import { ToolArgsError, ToolContextUnavailableError } from '@deepseek-ai/dsh-tools'
import {
  createExpTurnSummaryTool,
  executeExpTurnSummary,
  EXP_FIELD_EXAMPLE_LIMIT,
  EXP_INTENT_FIELDS,
  EXP_NON_BODY_THRESHOLD,
  EXP_TARGET_FIELDS,
  EXP_TURN_SUMMARY_PROMPT,
  EXP_TURN_SUMMARY_TOOL_NAME,
  listEndedTurns,
  reconstructToolHistoryAt,
  renderExpTurnSummaryResult,
  type ExpTurnSummaryResult,
} from '../src/host/exp-turn-summary.js'
import { SessionGuard } from '../src/host/guard.js'
import { estimateTokens } from '../src/core/tokens.js'
import {
  appendAssistantMessage,
  appendToolCall,
  appendToolResult,
  appendUserMessage,
  createRealSession,
  event,
  reasoningBlock,
  textBlock,
} from './fixtures.js'

const TARGET_CONFIG = {
  provider: 'exp-provider',
  model: 'exp-model',
  reasoningEffort: 'high' as any,
}
const TARGET_TOOLS: ToolSchema[] = [
  { name: 'write_file', description: 'Write a file', parameters: { type: 'object', properties: {} } },
  { name: 'subagent', description: 'Launch a subagent', parameters: { type: 'object', properties: {} } },
  { name: 'unknown_tool', description: 'A tool whose name is not special', parameters: { type: 'object', properties: {} } },
]
const CURRENT_TOOLS: ToolSchema[] = [
  ...TARGET_TOOLS,
  { name: EXP_TURN_SUMMARY_TOOL_NAME, description: 'experiment', parameters: { type: 'object', properties: {} } },
]
const SYSTEM_TEXT = 'SYSTEM_TARGET_PREFIX_TEXT must stay at the exact hot-prefix head.'
const USER_TEXT = 'USER_BODY_ALPHA: keep this original request.'
const ASSISTANT_STEP_TEXT = 'ASSISTANT_INTERMEDIATE_TEXT: inspected files and planned the change.'
const ASSISTANT_FINAL_TEXT = 'ASSISTANT_FINAL_TEXT: all requested work is complete.'
const REASONING_ONE = 'REASONING_ONE: inspect the code and decide which tools are needed. '.repeat(4)
const REASONING_TWO = 'REASONING_TWO: verify the final result and close the turn. '.repeat(3)
const SUBAGENT_PROMPT = 'SUBAGENT_PROMPT_TEXT: review the implementation in detail.'
const SUBAGENT_INBOUND = 'SUBAGENT_INBOUND_TEXT: review comments are all addressed.'
const SUBAGENT_MESSAGE = 'Background subagent reviewer finished.\nIts closing message:\n' + SUBAGENT_INBOUND
const CURRENT_USER_TEXT = 'CURRENT_TURN_USER_TEXT: this must never enter the replayed prefix.'
const FULL_SUMMARY = [
  '## 一、本轮工作总览与阶段划分',
  '- 完成只读统计、热前缀重建与自总结。',
  '',
  '## 二、分步骤详细经过（按执行顺序逐一写清）',
  '- **步骤目标与动作**：保留所有精确标识符，例如 deepseek-v4.1-flash、ctx_exp_turn_summary、ctxlod-exp-turn-summary。',
  '- **经验教训**：绝不能用当前 deriveMessages 替代回合边界前缀。',
  '',
  '## 三、其他必须保留的极重要信息',
  '- 未决事项：FULL_SUMMARY_END_SENTINEL',
].join('\n')
const FULL_USAGE: TokenUsage = {
  inputTokens: 1000,
  cacheReadTokens: 3000,
  cacheWriteTokens: 1000,
  outputTokens: 500,
  reasoningTokens: 60,
  totalTokens: 5500,
}

function appendSystem(session: any, text: string): any {
  return session.append('system/message', {
    turn: 0,
    step: 0,
    message: {
      id: 'system-' + String(session.seq),
      role: 'system',
      content: [{ type: 'text', text }],
      source: { kind: 'system-prompt' },
    },
  }, { surfaceOp: 'append' })
}

function appendHeader(session: any, config: unknown, tools: ToolSchema[], reason: string): any {
  return session.append('request/header', {
    header: { config, ...(tools.length > 0 ? { tools } : {}) },
    reason,
  } as any)
}

function toolCallBlock(id: string, name: string, args: unknown): any {
  return {
    type: 'tool-call',
    id,
    name,
    arguments: typeof args === 'string' ? args : JSON.stringify(args),
  }
}

function textOfMessage(message: any): string {
  return (message.content ?? []).filter((block: any) => block.type === 'text').map((block: any) => block.text).join('')
}

async function targetSession(id = 'exp-rich'): Promise<{
  session: any
  data: any
  targetEndSeq: number
  targetStartSeq: number
  targetHeaderSeq: number
}> {
  const { session, data } = createRealSession(id)
  appendSystem(session, SYSTEM_TEXT)
  const targetStartSeq = Number(session.seq)
  session.append('turn/start', { turn: 1 })
  session.append('step/start', { turn: 1, step: 1 })
  appendUserMessage(session, USER_TEXT)
  const targetHeaderSeq = Number(appendHeader(session, TARGET_CONFIG, TARGET_TOOLS, 'initial').seq)

  const writeArgs = { description: 'Write module', path: 'src/exp.ts', content: 'export const x = 1' }
  const subagentArgs = { purpose: 'Ask reviewer', name: 'reviewer', prompt: SUBAGENT_PROMPT }
  const unknownArgs = { intent: 'Explore docs', query: 'find test names' }
  const bareArgs = { foo: 'bar' }
  const brokenArgs = '{not-json'
  const calls = [
    ['write_file', writeArgs, 'call-write'],
    ['subagent', subagentArgs, 'call-subagent'],
    ['unknown_tool', unknownArgs, 'call-unknown'],
    ['bare_tool', bareArgs, 'call-bare'],
    ['broken_tool', brokenArgs, 'call-broken'],
  ] as const
  appendAssistantMessage(session, [
    reasoningBlock(REASONING_ONE),
    textBlock(ASSISTANT_STEP_TEXT),
    ...calls.map(([name, args, callId]) => toolCallBlock(callId, name, args)),
  ] as any)
  appendToolCall(session, 'write_file', writeArgs, 'call-write')
  appendToolResult(session, 'call-write', 'WROTE_FILE_RESULT')
  appendToolCall(session, 'subagent', subagentArgs, 'call-subagent')
  appendToolResult(session, 'call-subagent', 'SUBAGENT_LAUNCHED')
  appendToolCall(session, 'unknown_tool', unknownArgs, 'call-unknown')
  appendToolResult(session, 'call-unknown', 'UNKNOWN_RESULT')
  appendToolCall(session, 'bare_tool', bareArgs, 'call-bare')
  appendToolResult(session, 'call-bare', 'BARE_RESULT')
  appendToolCall(session, 'broken_tool', brokenArgs, 'call-broken')
  appendToolResult(session, 'call-broken', 'BROKEN_RESULT')
  appendUserMessage(session, SUBAGENT_MESSAGE, { kind: 'subagent-settled' })
  appendAssistantMessage(session, [reasoningBlock(REASONING_TWO), textBlock(ASSISTANT_FINAL_TEXT)])
  session.append('step/end', { turn: 1, step: 1 })
  const targetEndSeq = Number(session.seq)
  session.append('turn/end', { turn: 1, reason: { kind: 'completed' } })

  // A later, still-open turn is the turn in which the experiment tool is called.
  session.append('turn/start', { turn: 2 })
  appendUserMessage(session, CURRENT_USER_TEXT)
  appendHeader(session, TARGET_CONFIG, CURRENT_TOOLS, 'change')
  appendAssistantMessage(session, [
    textBlock('CURRENT_ASSISTANT_TEXT: call the experiment tool.'),
    toolCallBlock('call-exp', EXP_TURN_SUMMARY_TOOL_NAME, {}),
  ] as any)
  appendToolCall(session, EXP_TURN_SUMMARY_TOOL_NAME, {}, 'call-exp')
  return { session, data, targetEndSeq, targetStartSeq, targetHeaderSeq }
}

function createMockLlm(
  plan: (options: GenerateOptions, signal?: AbortSignal) => AsyncIterable<StreamChunk>,
): {
  llm: { prepareCall: ReturnType<typeof vi.fn> }
  prepared: Array<{ config: any; signal?: AbortSignal }>
  streams: GenerateOptions[]
} {
  const prepared: Array<{ config: any; signal?: AbortSignal }> = []
  const streams: GenerateOptions[] = []
  const prepareCall = vi.fn(async (config: any, signal?: AbortSignal) => {
    prepared.push({ config, signal })
    let dispatched = false
    return {
      config: { ...config },
      stream(options: GenerateOptions) {
        if (dispatched) throw new Error('prepared call dispatched twice')
        dispatched = true
        streams.push(options)
        return plan(options, signal)
      },
    }
  })
  return { llm: { prepareCall }, prepared, streams }
}

function successPlan(parts: string[], usage: TokenUsage | undefined = FULL_USAGE): (options: GenerateOptions) => AsyncIterable<StreamChunk> {
  return async function* (): AsyncIterable<StreamChunk> {
    yield { type: 'block-start', index: 0, blockType: 'text' }
    for (const part of parts) yield { type: 'text-delta', index: 0, text: part }
    yield { type: 'block-end', index: 0, block: { type: 'text', text: parts.join('') } }
    if (usage !== undefined) yield { type: 'usage', usage }
    yield { type: 'finish', reason: { kind: 'stop' } }
  }
}

function toolCallAttemptPlan(): (options: GenerateOptions) => AsyncIterable<StreamChunk> {
  return async function* (): AsyncIterable<StreamChunk> {
    yield { type: 'block-start', index: 0, blockType: 'text' }
    yield { type: 'text-delta', index: 0, text: 'PARTIAL_TEXT' }
    yield { type: 'block-end', index: 0, block: { type: 'text', text: 'PARTIAL_TEXT' } }
    yield { type: 'block-start', index: 1, blockType: 'tool-call' }
    yield { type: 'tool-call-delta', index: 1, id: 'call-from-summary' as any, name: 'write_file', argumentsDelta: '{}' }
    yield {
      type: 'block-end', index: 1,
      block: { type: 'tool-call', id: 'call-from-summary' as any, name: 'write_file', arguments: '{}' },
    }
    yield { type: 'finish', reason: { kind: 'stop' } }
  }
}

describe('ctx_exp_turn_summary — read-only Experiment A', () => {
  it('selects the latest ended turn and reports exact token buckets, field coverage, 10 samples, and LOD1 size', async () => {
    const { session, targetEndSeq, targetStartSeq } = await targetSession()
    const before = await session.readEvents()
    const beforeSeq = Number(session.seq)
    const beforeNodes = [...session.surface.nodes]
    const mock = createMockLlm(successPlan([FULL_SUMMARY]))
    const result = await executeExpTurnSummary(before, { runLlm: false }, {
      llm: mock.llm as any,
      projections: [],
    })
    expect(result.readOnly).toBe(true)
    expect(result.sessionWritten).toBe(false)
    expect(result.target.selection).toBe('latest-ended')
    expect(result.target.startSeq).toBe(targetStartSeq)
    expect(result.target.endSeq).toBe(targetEndSeq)
    expect(result.target.loggedTurn).toBe(1)
    expect(result.target.completed).toBe(true)
    expect(result.target.endedTurnBoundaryMatched).toBe(true)
    expect(result.experimentB).toMatchObject({ executed: false, skipped: true, ok: false, reason: 'runLlm=false' })
    expect(mock.prepared).toEqual([])
    expect(mock.streams).toEqual([])
    expect(Number(session.seq)).toBe(beforeSeq)
    expect(session.surface.nodes).toEqual(beforeNodes)
    expect(await session.readEvents()).toHaveLength(before.length)

    const t = result.experimentA.tokens
    expect(t.userTextTokens).toBe(estimateTokens(USER_TEXT))
    expect(t.assistantTextTokens).toBe(estimateTokens(ASSISTANT_STEP_TEXT) + estimateTokens(ASSISTANT_FINAL_TEXT))
    expect(t.reasoningTokens).toBe(estimateTokens(REASONING_ONE) + estimateTokens(REASONING_TWO))
    expect(t.subagentRoundTripTokens).toBe(estimateTokens(SUBAGENT_PROMPT) + estimateTokens(SUBAGENT_INBOUND))
    expect(t.toolCallTokens).toBeGreaterThan(0)
    expect(t.toolResultTokens).toBeGreaterThan(0)
    expect(t.totalTokens).toBe(t.userTextTokens + t.assistantTextTokens + t.subagentRoundTripTokens
      + t.reasoningTokens + t.toolCallTokens + t.toolResultTokens + t.otherTokens)
    expect(t.nonBodyTokens).toBe(t.totalTokens - t.userTextTokens - t.assistantTextTokens)
    expect(t.nonBodyThreshold).toBe(EXP_NON_BODY_THRESHOLD)
    expect(t.exceedsNonBodyThreshold).toBe(false)
    expect(result.experimentA.counts).toMatchObject({
      userMessages: 1,
      assistantMessages: 2,
      subagentInboundMessages: 1,
      subagentOutboundCalls: 1,
      toolCallEvents: 5,
      toolResultEvents: 5,
    })

    const fields = result.experimentA.fields
    expect(fields.totalToolCalls).toBe(5)
    expect(fields.callsWithIntentField).toBe(3)
    expect(fields.callsWithTargetField).toBe(2)
    expect(fields.callsWithAnyField).toBe(3)
    expect(fields.callsWithBothGroups).toBe(2)
    expect(fields.unparsableArgumentCalls).toBe(1)
    expect(fields.intentCoverage).toBeCloseTo(0.6)
    expect(fields.targetCoverage).toBeCloseTo(0.4)
    expect(fields.anyCoverage).toBeCloseTo(0.6)
    expect(fields.bothCoverage).toBeCloseTo(0.4)
    expect(fields.examples).toHaveLength(3)
    expect(fields.examples[0]).toMatchObject({
      seq: expect.any(Number),
      toolName: 'write_file',
      intentField: 'description',
      intentValue: 'Write module',
      targetField: 'path',
      targetValue: 'src/exp.ts',
    })
    expect(fields.perFieldCounts).toMatchObject({
      description: 1,
      purpose: 1,
      intent: 1,
      path: 1,
      query: 1,
    })
    expect(fields.exampleLimit).toBe(EXP_FIELD_EXAMPLE_LIMIT)
    expect(EXP_INTENT_FIELDS).toContain('description')
    expect(EXP_TARGET_FIELDS).toContain('filePath')
    expect(result.experimentA.lod1.cardTokens).toBeGreaterThan(0)
    expect(result.experimentA.lod1.rawTokens).toBeGreaterThan(0)
    expect(result.experimentA.lod1.nodeCount).toBeGreaterThan(0)
    expect(result.experimentA.lod1.coveredMinSeq).toBe(targetStartSeq)
    expect(result.experimentA.lod1.coveredMaxSeq).toBe(targetEndSeq)
  })

  it('caps field examples at 10 real tool-call samples and computes the non-body threshold strictly', async () => {
    const { session } = createRealSession('exp-many-fields')
    session.append('turn/start', { turn: 1 })
    appendUserMessage(session, 'short user body')
    appendAssistantMessage(session, [
      reasoningBlock('R'.repeat(180_000)),
      textBlock('short assistant body'),
      ...Array.from({ length: 12 }, (_, index) => toolCallBlock('c-' + String(index), 'op_' + String(index), {
        description: 'operation ' + String(index),
        command: 'echo ' + String(index),
      })),
    ] as any)
    for (let index = 0; index < 12; index += 1) {
      appendToolCall(session, 'op_' + String(index), { description: 'operation ' + String(index), command: 'echo ' + String(index) }, 'c-' + String(index))
    }
    session.append('turn/end', { turn: 1, reason: { kind: 'completed' } })
    const events = await session.readEvents()
    const result = await executeExpTurnSummary(events, { runLlm: false }, { llm: createMockLlm(successPlan([])).llm as any })
    expect(result.experimentA.fields.totalToolCalls).toBe(12)
    expect(result.experimentA.fields.examples).toHaveLength(10)
    expect(result.experimentA.fields.examples.map(example => example.seq)).toEqual(
      result.experimentA.fields.examples.map(example => example.seq).slice().sort((a, b) => a - b),
    )
    expect(result.experimentA.tokens.exceedsNonBodyThreshold).toBe(true)
    expect(result.experimentA.tokens.nonBodyTokens).toBeGreaterThan(EXP_NON_BODY_THRESHOLD)
  })

  it('supports turnIndex and exact seq ranges without relying on mutable turn labels for range selection', async () => {
    const { session } = createRealSession('exp-selector')
    session.append('turn/start', { turn: 1 })
    appendUserMessage(session, 'first')
    appendAssistantMessage(session, 'first answer')
    const firstEnd = Number(session.seq)
    session.append('turn/end', { turn: 1, reason: { kind: 'completed' } })
    session.append('turn/start', { turn: 2 })
    appendUserMessage(session, 'second')
    appendAssistantMessage(session, 'second answer')
    const secondEnd = Number(session.seq)
    session.append('turn/end', { turn: 2, reason: { kind: 'completed' } })
    session.append('turn/start', { turn: 3 })
    appendUserMessage(session, 'still open')
    const events = await session.readEvents()
    const turns = listEndedTurns(events)
    expect(turns.map(turn => turn.ordinal)).toEqual([1, 2])
    expect(turns.map(turn => turn.loggedTurn)).toEqual([1, 2])

    const llm = createMockLlm(successPlan([FULL_SUMMARY])).llm as any
    const first = await executeExpTurnSummary(events, { turnIndex: 1, runLlm: false }, { llm })
    expect(first.target.selection).toBe('turnIndex')
    expect(first.target.loggedTurn).toBe(1)
    expect(first.target.startSeq).toBe(turns[0]!.startSeq)
    expect(first.target.endSeq).toBe(turns[0]!.endSeq)
    const defaulted = await executeExpTurnSummary(events, { runLlm: false }, { llm })
    expect(defaulted.target.selection).toBe('latest-ended')
    expect(defaulted.target.loggedTurn).toBe(2)
    const range = await executeExpTurnSummary(events, {
      startSeq: turns[0]!.startSeq,
      endSeq: turns[0]!.endSeq,
      runLlm: false,
    }, { llm })
    expect(range.target.selection).toBe('seq-range')
    expect(range.target.endedTurnBoundaryMatched).toBe(true)
    expect(range.target.turnIndex).toBe(1)
    expect(firstEnd).toBeLessThan(secondEnd)

    await expect(executeExpTurnSummary(events, { turnIndex: 99, runLlm: false }, { llm }))
      .rejects.toBeInstanceOf(ToolArgsError)
    await expect(executeExpTurnSummary(events, { startSeq: 1, runLlm: false }, { llm }))
      .rejects.toBeInstanceOf(ToolArgsError)
    await expect(executeExpTurnSummary(events, { startSeq: 2, endSeq: 1, runLlm: false }, { llm }))
      .rejects.toBeInstanceOf(ToolArgsError)
    await expect(executeExpTurnSummary(events, { turnIndex: 1, startSeq: 0, endSeq: 1, runLlm: false }, { llm }))
      .rejects.toBeInstanceOf(ToolArgsError)
    await expect(executeExpTurnSummary([], {}, { llm })).rejects.toBeInstanceOf(ToolArgsError)
  })
})

describe('ctx_exp_turn_summary — hot-prefix Experiment B', () => {
  it('replays the target boundary prefix, preserves tools/config, calls the LLM once silently, and returns the complete Markdown', async () => {
    const { session, targetEndSeq, targetHeaderSeq } = await targetSession('exp-hot-prefix')
    const before = await session.readEvents()
    const beforeSeq = Number(session.seq)
    const beforeNodes = [...session.surface.nodes]
    const mock = createMockLlm(successPlan([FULL_SUMMARY.slice(0, 29), FULL_SUMMARY.slice(29)]))
    const result = await executeExpTurnSummary(before, {}, {
      llm: mock.llm as any,
      projections: [],
      now: (() => {
        let call = 0
        return () => ++call === 1 ? 100 : 2350
      })(),
    })
    const b = result.experimentB
    expect(b.executed).toBe(true)
    expect(b.ok).toBe(true)
    expect(b.complete).toBe(true)
    expect(b.summaryMarkdown).toBe(FULL_SUMMARY)
    expect(b.summaryCharacters).toBe(FULL_SUMMARY.length)
    expect(b.selfSummaryTokens).toBe(estimateTokens(FULL_SUMMARY))
    expect(b.finishKind).toBe('stop')
    expect(b.durationMs).toBe(2250)
    expect(b.durationSeconds).toBe(2.25)
    expect(b.usage).toEqual({
      present: true,
      inputTokens: 1000,
      cacheReadTokens: 3000,
      cacheWriteTokens: 1000,
      outputTokens: 500,
      reasoningTokens: 60,
      totalTokens: 5500,
      billedInputTokens: 5000,
      cacheHitRate: 0.75,
      billedCacheRatio: 0.6,
    })
    expect(b.route).toEqual({ provider: 'exp-provider', model: 'exp-model', reasoningEffort: 'high' })
    expect(mock.prepared).toHaveLength(1)
    expect(mock.streams).toHaveLength(1)

    const options = mock.streams[0]!
    expect(options.provider).toBe('exp-provider')
    expect(options.model).toBe('exp-model')
    expect(options.reasoningEffort).toBe('high')
    expect(options.purpose).toBe('ctxlod-exp-turn-summary')
    expect(Object.prototype.hasOwnProperty.call(options, 'sessionId')).toBe(false)
    expect(Object.prototype.hasOwnProperty.call(options, 'maxTokens')).toBe(false)
    expect(Object.prototype.hasOwnProperty.call(options, 'toolChoice')).toBe(false)
    expect(options.tools).toEqual(TARGET_TOOLS)
    expect(options.toolHistory).toEqual({ tools: TARGET_TOOLS, updates: [] })
    expect(b.prefix).toMatchObject({
      boundarySeq: targetEndSeq,
      requestHeaderSeq: targetHeaderSeq,
      firstPrefixMessageRole: 'system',
      lastPrefixMessageRole: 'assistant',
      configMatchesLoggedHeader: true,
      toolHistoryAvailable: true,
      toolsCount: TARGET_TOOLS.length,
    })
    expect(b.prefix?.prefixMessageCount).toBe(options.messages.length - 1)
    expect(b.prefix?.requestMessageCount).toBe(options.messages.length)
    expect(options.messages[b.prefix!.prefixMessageCount - 1]?.role).toBe('assistant')
    expect(textOfMessage(options.messages[b.prefix!.prefixMessageCount - 1])).toBe(ASSISTANT_FINAL_TEXT)
    expect(options.messages[0]?.role).toBe('system')
    expect(textOfMessage(options.messages[0])).toBe(SYSTEM_TEXT)
    expect(options.messages[options.messages.length - 1]?.role).toBe('user')
    expect((options.messages[options.messages.length - 1]?.content[0] as any).text).toBe(EXP_TURN_SUMMARY_PROMPT)
    expect(options.messages.some(message => textOfMessage(message).includes(CURRENT_USER_TEXT))).toBe(false)
    expect(b.prefix?.systemMessageCount).toBe(1)
    expect(b.prefix?.promptCharacters).toBe(EXP_TURN_SUMMARY_PROMPT.length)
    expect(b.prefix?.promptSha256).toMatch(/^[a-f0-9]{64}$/)
    expect(b.prefix?.prefixFingerprint).toMatch(/^[a-f0-9]{64}$/)

    const boundarySurface = foldSurface(before.slice(0, targetEndSeq + 1), [])
    const boundaryMessages = boundarySurface.nodes
      .map(seq => deriveEventMessage(before[Number(seq)]!, boundarySurface.projectedMessages))
      .filter(message => message !== null)
    expect(b.prefix?.prefixMessageCount).toBe(boundaryMessages.length)
    expect(b.prefix?.lastAssistantSeq).toBeGreaterThanOrEqual(0)

    expect(b.compression).toEqual({
      rawTurnTokens: result.experimentA.tokens.totalTokens,
      lod1CardTokens: result.experimentA.lod1.cardTokens,
      selfSummaryTokens: estimateTokens(FULL_SUMMARY),
      combinedLod1AndSummaryTokens: result.experimentA.lod1.cardTokens + estimateTokens(FULL_SUMMARY),
      combinedToRawRatio: (result.experimentA.lod1.cardTokens + estimateTokens(FULL_SUMMARY)) / result.experimentA.tokens.totalTokens,
      rawReductionRatio: 1 - (result.experimentA.lod1.cardTokens + estimateTokens(FULL_SUMMARY)) / result.experimentA.tokens.totalTokens,
      lod1RawTokens: result.experimentA.lod1.rawTokens,
      combinedToLod1RawRatio: (result.experimentA.lod1.cardTokens + estimateTokens(FULL_SUMMARY)) / result.experimentA.lod1.rawTokens,
    })
    expect(b.combinedLod1AndSummaryTokens).toBe(result.experimentA.lod1.cardTokens + estimateTokens(FULL_SUMMARY))
    expect(b.compressionRatio).toBe((result.experimentA.lod1.cardTokens + estimateTokens(FULL_SUMMARY)) / result.experimentA.tokens.totalTokens)
    expect(b.compressionSavedRatio).toBe(1 - b.compressionRatio!)

    const rendered = renderExpTurnSummaryResult(result)
    expect(rendered).toContain('ctx_exp_turn_summary — READ-ONLY EXPERIMENT')
    expect(rendered).toContain('### SELF-SUMMARY BEGIN — verbatim, untruncated')
    expect(rendered).toContain(FULL_SUMMARY)
    expect(rendered).toContain('### SELF-SUMMARY END')
    expect(rendered).toContain('"nonBodyTokens"')
    expect(rendered).toContain('"examples"')
    expect(rendered).not.toContain('"summaryMarkdown"')

    expect(Number(session.seq)).toBe(beforeSeq)
    expect(session.surface.nodes).toEqual(beforeNodes)
    expect(await session.readEvents()).toHaveLength(before.length)
  })

  it('does not execute model-requested tools and rejects tool-call output as an invalid self-summary', async () => {
    const { session } = await targetSession('exp-tool-guard')
    const before = await session.readEvents()
    const beforeSeq = Number(session.seq)
    const beforeNodes = [...session.surface.nodes]
    const mock = createMockLlm(toolCallAttemptPlan())
    const result = await executeExpTurnSummary(before, {}, { llm: mock.llm as any, projections: [] })
    expect(result.experimentB.executed).toBe(true)
    expect(result.experimentB.ok).toBe(false)
    expect(result.experimentB.complete).toBe(false)
    expect(result.experimentB.error).toContain('model attempted tool call(s): write_file')
    expect(result.experimentB.toolCallsAttempted).toEqual([{ id: 'call-from-summary', name: 'write_file' }])
    expect(result.experimentB.finishKind).toBe('stop')
    expect(result.experimentB.summaryMarkdown).toBe('PARTIAL_TEXT')
    expect(Number(session.seq)).toBe(beforeSeq)
    expect(session.surface.nodes).toEqual(beforeNodes)
    expect(await session.readEvents()).toHaveLength(before.length)
    expect(mock.streams).toHaveLength(1)
  })

  it('returns a structured failure without throwing when the LLM fails, while preserving Experiment A and reading no session state as a write', async () => {
    const { session } = await targetSession('exp-llm-error')
    const before = await session.readEvents()
    const beforeSeq = Number(session.seq)
    const mock = {
      prepareCall: vi.fn(async (config: any) => ({
        config: { ...config },
        stream(): AsyncIterable<StreamChunk> {
          return (async function* (): AsyncIterable<StreamChunk> {
            yield { type: 'finish', reason: { kind: 'error', failure: { message: 'provider unavailable', code: 'SERVER' } } }
          })()
        },
      })),
    }
    const result = await executeExpTurnSummary(before, {}, {
      llm: mock as any,
      projections: [],
      now: (() => { let i = 0; return () => ++i === 1 ? 10 : 30 })(),
    })
    expect(result.experimentB).toMatchObject({ executed: true, skipped: false, ok: false, complete: false, finishKind: 'error' })
    expect(result.experimentB.error).toContain('provider unavailable')
    expect(result.experimentB.durationSeconds).toBe(0.02)
    expect(result.experimentA.tokens.totalTokens).toBeGreaterThan(0)
    expect(result.experimentB.summaryMarkdown).toBeUndefined()
    expect(Number(session.seq)).toBe(beforeSeq)
  })
})

describe('ctx_exp_turn_summary tool integration and legacy safety', () => {
  it('is a defineTool wrapper with schema, no writes, clear context errors, and legacy is not made managed', async () => {
    const { session } = await targetSession('exp-tool-wrapper')
    const before = await session.readEvents()
    const beforeSeq = Number(session.seq)
    const beforeNodes = [...session.surface.nodes]
    const guard = new SessionGuard({ configHash: 'cfg', logger: { warn() {} } })
    expect(await guard.classify(session)).toBe('legacy')
    const mock = createMockLlm(successPlan([FULL_SUMMARY]))
    const tool = createExpTurnSummaryTool({
      llm: mock.llm as any,
      getMessageProjections: () => [],
    })
    expect(tool.name).toBe(EXP_TURN_SUMMARY_TOOL_NAME)
    expect(tool.parameters).toMatchObject({ type: 'object' })
    const signal = new AbortController().signal
    const result = await tool.execute({}, { agent: { session }, signal } as any) as unknown as ExpTurnSummaryResult
    expect(result.target.selection).toBe('latest-ended')
    expect(result.experimentB.ok).toBe(true)
    expect(mock.streams).toHaveLength(1)
    expect(mock.streams[0]?.signal).toBe(signal)
    const blocks = tool.output.render({}, result as any)
    expect(blocks).toHaveLength(1)
    expect(blocks[0]?.type).toBe('text')
    expect((blocks[0] as any).text).toContain(FULL_SUMMARY)
    expect(guard.isManaged(session)).toBe(false)
    expect(await guard.classify(session)).toBe('legacy')
    expect(Number(session.seq)).toBe(beforeSeq)
    expect(session.surface.nodes).toEqual(beforeNodes)
    expect(await session.readEvents()).toHaveLength(before.length)

    await expect(tool.execute({}, { signal } as any)).rejects.toBeInstanceOf(ToolContextUnavailableError)
  })

  it('reconstructs ToolHistory at the boundary, not from the later invoking turn', async () => {
    const { session, targetEndSeq, targetHeaderSeq } = await targetSession('exp-tool-history')
    const events = await session.readEvents()
    const history = reconstructToolHistoryAt(events, targetEndSeq)
    expect(history).toEqual({ tools: TARGET_TOOLS, updates: [] })
    const headerAtBoundary = events[targetHeaderSeq] as any
    expect(headerAtBoundary.data.header.tools).toEqual(TARGET_TOOLS)
    // The current invoking turn's header added ctx_exp_turn_summary; it must not leak backwards.
    const currentHeader = [...events].reverse().find(event => event.type === 'request/header') as any
    expect(currentHeader.data.header.tools.map((tool: any) => tool.name)).toContain(EXP_TURN_SUMMARY_TOOL_NAME)
  })

  it('tracks baseline declarations and addition/removal updates in the reconstructed ToolHistory', () => {
    const toolA = TARGET_TOOLS[0]!
    const toolB = TARGET_TOOLS[1]!
    const config = { provider: 'p', model: 'm' }
    const events = [
      event(0, 'request/header', { header: { config, tools: [toolA] }, reason: 'initial' }),
      event(1, 'request/header', { header: { config, tools: [toolA, toolB] }, reason: 'change' }),
      event(2, 'developer/message', {
        turn: 1,
        step: 2,
        headerSeq: 1,
        message: {
          id: 'dev-add-b',
          role: 'developer',
          content: [{ type: 'tool-addition', toolName: toolB.name }],
          source: { kind: 'tool-registry' },
        },
      }),
      event(3, 'request/header', { header: { config, tools: [toolB] }, reason: 'change' }),
      event(4, 'developer/message', {
        turn: 1,
        step: 3,
        headerSeq: 3,
        message: {
          id: 'dev-remove-a',
          role: 'developer',
          content: [{ type: 'tool-removal', toolName: toolA.name }],
          source: { kind: 'tool-registry' },
        },
      }),
    ] as any[]
    expect(reconstructToolHistoryAt(events, 4)).toEqual({
      tools: [toolA],
      updates: [
        { messageId: 'dev-add-b', additions: [toolB] },
        { messageId: 'dev-remove-a', additions: [] },
      ],
    })
  })
})
