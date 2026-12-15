/**
 * ctx_exp_turn_summary — a strictly read-only experimental tool for measuring
 * one completed turn and running one silent hot-prefix self-summary call.
 *
 * The tool never appends to a Session, never replaces a surface node, never
 * executes a returned tool call, and never writes a plugin record. It reads
 * the append-only log, replays the surface at the selected turn boundary, and
 * makes at most one auxiliary ctx.llm call when `runLlm` is true.
 */

import { createHash } from 'node:crypto'
import { BlockAssembler, callConfigEquals } from '@deepseek-ai/dsh-llm'
import type {
  GenerateOptions,
  LlmCallConfig,
  LlmRuntime,
  Message,
  PreparedLlmCall,
  RequestMessage,
  StreamChunk,
  TokenUsage,
  ToolHistory,
  ToolSchema,
} from '@deepseek-ai/dsh-llm'
import { deriveEventMessage } from '@deepseek-ai/dsh-session'
import type { Session, SessionEvent, SessionMessageProjection } from '@deepseek-ai/dsh-session'
import { foldSurface } from '@deepseek-ai/dsh-session-store'
import { defineTool, ToolArgsError, ToolContextUnavailableError } from '@deepseek-ai/dsh-tools'
import { renderLod1Card } from '../core/lod1.js'
import type { FoldSpanPlan } from '../core/spans.js'
import { estimateTokens } from '../core/tokens.js'
import { stripSubagentSettlement } from '../core/transcript.js'
import { parseToolArgs } from '../core/tools-anchor.js'

export const EXP_TURN_SUMMARY_TOOL_NAME = 'ctx_exp_turn_summary'
export const EXP_TURN_SUMMARY_PURPOSE = 'ctxlod-exp-turn-summary'
export const EXP_NON_BODY_THRESHOLD = 50_000
export const EXP_FIELD_EXAMPLE_LIMIT = 10

export const EXP_INTENT_FIELDS = [
  'description',
  'desc',
  'purpose',
  'intent',
  'summary',
  'reason',
  'title',
  'label',
] as const

export const EXP_TARGET_FIELDS = [
  'path',
  'file_path',
  'filePath',
  'file',
  'target',
  'url',
  'query',
  'pattern',
  'command',
  'cmd',
] as const

/** The exact Markdown prompt appended after the selected hot prefix. */
export const EXP_TURN_SUMMARY_PROMPT = [
  '[系统内部归档任务——非用户新需求]',
  '请立即对你刚刚完成的这一轮工作，写一份详尽的中文 Markdown 复盘记录，以便后续上下文压缩后你依然完全掌握本轮全部前因后果。',
  '',
  '严格纪律：',
  '1. 严禁调用任何工具，严禁继续修改代码或执行命令，只输出这份 Markdown 复盘文档。',
  '2. 不要复述或概括用户的原始需求（用户原话已被完整保留），请专注记录你自己在本轮做了什么。',
  '3. 不要为了省字数而省略关键技术细节，严禁缩写、泛化或改写任何精确标识符（如文件名、函数/类型名、服务/模型/路由名、配置项、报错码、commit hash 等）。',
  '',
  '请严格按以下结构详尽展开：',
  '',
  '## 一、本轮工作总览与阶段划分',
  '- 说明你为了完成本轮任务，整体规划并执行了哪几个主要阶段/步骤。',
  '',
  '## 二、分步骤详细经过（按执行顺序逐一写清）',
  '对每一个主要步骤，分别写清楚以下全部内容：',
  '- **步骤目标与动作**：这一步要做什么，实际做了什么。',
  '- **使用的工具与涉及对象**：调用了哪些关键工具，读写或修改了哪些具体文件/接口。',
  '- **遇到的问题**：排查或验证中遇到了什么具体报错、冲突、评审问题或边界坑。',
  '- **尝试与测试的方案**：先后测试或对比了哪些方案，结果如何。',
  '- **最终解决方案**：最后采纳了什么方案，为什么这样改，验证结果是什么。',
  '- **经验教训**：这一步留给自己的核心经验、避坑点或底层事实。',
  '',
  '## 三、其他必须保留的极重要信息',
  '- 除上述内容外，你认为对后续开发或对话至关重要的任何信息（例如确立的硬性规则、未决事项、遗留问题、关键路径/标识符约定、不能破坏的不变量等），务必一并完整记录。',
  '',
  '---',
].join('\n')

export interface ExpTurnSummaryArgs {
  readonly turnIndex?: number
  readonly startSeq?: number
  readonly endSeq?: number
  readonly runLlm?: boolean
}

export interface ExpTurnSpan {
  readonly startSeq: number
  readonly endSeq: number
  /** 1-based ordinal among paired ended turns in this log. */
  readonly ordinal: number
  readonly loggedTurn: number
  readonly endReason: string
  readonly completed: boolean
}

export interface ExpTargetInfo {
  readonly selection: 'latest-ended' | 'turnIndex' | 'seq-range'
  readonly startSeq: number
  readonly endSeq: number
  readonly turnIndex: number | null
  readonly loggedTurn: number | null
  readonly endReason: string | null
  readonly completed: boolean
  readonly endedTurnBoundaryMatched: boolean
  readonly eventCount: number
  readonly lastAssistantSeq: number | null
}

export interface ExpTokenBreakdown {
  readonly userTextTokens: number
  readonly assistantTextTokens: number
  readonly subagentRoundTripTokens: number
  readonly reasoningTokens: number
  readonly toolCallTokens: number
  readonly toolResultTokens: number
  readonly otherTokens: number
  readonly totalTokens: number
  /** totalTokens - userTextTokens - assistantTextTokens. */
  readonly nonBodyTokens: number
  readonly nonBodyThreshold: number
  readonly exceedsNonBodyThreshold: boolean
}

export interface ExpTurnCounts {
  readonly userMessages: number
  readonly assistantMessages: number
  readonly subagentInboundMessages: number
  readonly subagentOutboundCalls: number
  readonly toolCallEvents: number
  readonly toolResultEvents: number
  readonly reasoningBlocks: number
  readonly imageBlocks: number
  readonly otherUserMessages: number
}

export interface ExpFieldValueSample {
  readonly seq: number
  readonly toolName: string
  readonly intentField: string | null
  readonly intentValue: string | null
  readonly intentExcerpted: boolean
  readonly targetField: string | null
  readonly targetValue: string | null
  readonly targetExcerpted: boolean
  readonly matchedFields: readonly string[]
}

export interface ExpFieldCoverage {
  readonly totalToolCalls: number
  readonly callsWithIntentField: number
  readonly callsWithTargetField: number
  readonly callsWithAnyField: number
  readonly callsWithBothGroups: number
  readonly intentCoverage: number
  readonly targetCoverage: number
  readonly anyCoverage: number
  readonly bothCoverage: number
  readonly unparsableArgumentCalls: number
  readonly perFieldCounts: Readonly<Record<string, number>>
  readonly examples: readonly ExpFieldValueSample[]
  readonly exampleLimit: number
}

export interface ExpLod1Stats {
  readonly cardTokens: number
  readonly rawTokens: number
  readonly nodeCount: number
  readonly coveredMinSeq: number
  readonly coveredMaxSeq: number
}

export interface ExpExperimentA {
  readonly tokenEstimator: string
  readonly nonBodyDefinition: string
  readonly tokens: ExpTokenBreakdown
  readonly counts: ExpTurnCounts
  readonly fieldWhitelist: {
    readonly intent: readonly string[]
    readonly target: readonly string[]
    readonly scope: 'top-level tool/call arguments; no tool-name filter'
  }
  readonly fields: ExpFieldCoverage
  readonly lod1: ExpLod1Stats
}

export interface ExpUsageStats {
  readonly present: boolean
  readonly inputTokens: number | null
  readonly cacheReadTokens: number | null
  readonly cacheWriteTokens: number | null
  readonly outputTokens: number | null
  readonly reasoningTokens: number | null
  readonly totalTokens: number | null
  readonly billedInputTokens: number | null
  /** cacheReadTokens / (inputTokens + cacheReadTokens), the project's standard hit-rate formula. */
  readonly cacheHitRate: number | null
  readonly billedCacheRatio: number | null
}

export interface ExpCompressionStats {
  readonly rawTurnTokens: number
  readonly lod1CardTokens: number
  readonly selfSummaryTokens: number
  readonly combinedLod1AndSummaryTokens: number
  /** combinedLod1AndSummaryTokens / rawTurnTokens; smaller is better. */
  readonly combinedToRawRatio: number
  readonly rawReductionRatio: number
  /** The same combined size over the LOD1 renderer's raw token accounting. */
  readonly lod1RawTokens: number
  readonly combinedToLod1RawRatio: number | null
}

export interface ExpPrefixInfo {
  readonly boundarySeq: number
  readonly requestHeaderSeq: number
  readonly prefixMessageCount: number
  readonly requestMessageCount: number
  readonly systemMessageCount: number
  readonly firstPrefixMessageRole: string | null
  readonly lastPrefixMessageRole: string | null
  readonly lastAssistantSeq: number | null
  readonly toolsCount: number
  readonly configMatchesLoggedHeader: boolean
  readonly toolHistoryAvailable: boolean
  readonly promptCharacters: number
  readonly promptSha256: string
  /** SHA-256 over JSON of {config, tools, messages} at the selected boundary, before appending the prompt. */
  readonly prefixFingerprint: string
}

export interface ExpToolCallAttempt {
  readonly id: string | null
  readonly name: string
}

export interface ExpExperimentB {
  readonly executed: boolean
  readonly skipped: boolean
  readonly ok: boolean
  readonly complete: boolean
  readonly reason?: string
  readonly error?: string
  readonly durationMs?: number
  readonly durationSeconds?: number
  readonly usage?: ExpUsageStats
  readonly route?: {
    readonly provider: string
    readonly model: string
    readonly reasoningEffort?: string
    readonly maxTokens?: number
  }
  readonly prefix?: ExpPrefixInfo
  readonly finishKind?: string
  readonly summaryMarkdown?: string
  readonly summaryCharacters?: number
  readonly selfSummaryTokens?: number
  readonly combinedLod1AndSummaryTokens?: number
  /** combinedLod1AndSummaryTokens / experimentA.tokens.totalTokens. */
  readonly compressionRatio?: number
  readonly compressionSavedRatio?: number
  readonly compression?: ExpCompressionStats
  readonly toolCallsAttempted?: readonly ExpToolCallAttempt[]
}

export interface ExpTurnSummaryResult {
  readonly tool: typeof EXP_TURN_SUMMARY_TOOL_NAME
  readonly readOnly: true
  readonly sessionWritten: false
  readonly args: {
    readonly turnIndex: number | null
    readonly startSeq: number | null
    readonly endSeq: number | null
    readonly runLlm: boolean
  }
  readonly target: ExpTargetInfo
  readonly experimentA: ExpExperimentA
  readonly experimentB: ExpExperimentB
}

export interface ExpSummaryToolDeps {
  readonly llm: Pick<LlmRuntime, 'prepareCall'>
  readonly getMessageProjections?: () => readonly SessionMessageProjection[]
}

export interface ExpSummaryExecutionDeps {
  readonly llm: Pick<LlmRuntime, 'prepareCall'>
  readonly projections?: readonly SessionMessageProjection[]
  readonly signal?: AbortSignal
  readonly now?: () => number
}

const TOKEN_ESTIMATOR = 'dsh-ctx-lod estimateTokens: ASCII letters 0.28, CJK 0.65, other characters 0.45; rounded up'
const SAMPLE_VALUE_CHARS = 400
const SURFACE_MESSAGE_TYPES: ReadonlySet<string> = new Set([
  'system/message',
  'developer/message',
  'user/message',
  'assistant/message',
  'tool/result',
])

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

function finiteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0
}

function sha256(text: string): string {
  return createHash('sha256').update(text, 'utf8').digest('hex')
}

function integerArg(name: string, value: unknown, minimum: number): number | undefined {
  if (value === undefined) return undefined
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < minimum) {
    throw new ToolArgsError([name + ' must be an integer >= ' + String(minimum)])
  }
  return value
}

interface ResolvedExpArgs {
  readonly turnIndex?: number
  readonly startSeq?: number
  readonly endSeq?: number
  readonly runLlm: boolean
}

function resolveArgs(args: ExpTurnSummaryArgs): ResolvedExpArgs {
  if (!isRecord(args)) throw new ToolArgsError(['arguments must be an object'])
  const turnIndex = integerArg('turnIndex', args.turnIndex, 1)
  const startSeq = integerArg('startSeq', args.startSeq, 0)
  const endSeq = integerArg('endSeq', args.endSeq, 0)
  if ((startSeq === undefined) !== (endSeq === undefined)) {
    throw new ToolArgsError(['startSeq and endSeq must be supplied together'])
  }
  if (startSeq !== undefined && endSeq !== undefined && startSeq > endSeq) {
    throw new ToolArgsError(['startSeq must be <= endSeq'])
  }
  if (turnIndex !== undefined && startSeq !== undefined) {
    throw new ToolArgsError(['turnIndex and startSeq/endSeq are mutually exclusive'])
  }
  if (args.runLlm !== undefined && typeof args.runLlm !== 'boolean') {
    throw new ToolArgsError(['runLlm must be a boolean'])
  }
  return {
    ...(turnIndex === undefined ? {} : { turnIndex }),
    ...(startSeq === undefined ? {} : { startSeq }),
    ...(endSeq === undefined ? {} : { endSeq }),
    runLlm: args.runLlm ?? true,
  }
}

/**
 * Pair turn/start and turn/end events. A later start with the same logged turn
 * number cannot steal an earlier unclosed start; the most recent open start is
 * paired. The ordinal is stable even when resumed logs reuse the numeric turn.
 */
export function listEndedTurns(events: readonly SessionEvent[]): ExpTurnSpan[] {
  const open = new Map<number, number[]>()
  const spans: Omit<ExpTurnSpan, 'ordinal'>[] = []
  for (let seq = 0; seq < events.length; seq += 1) {
    const event = events[seq]
    if (event === undefined) continue
    if (event.type === 'turn/start') {
      const data = event.data as unknown
      if (!isRecord(data) || typeof data.turn !== 'number' || !Number.isSafeInteger(data.turn)) continue
      const list = open.get(data.turn) ?? []
      list.push(seq)
      open.set(data.turn, list)
      continue
    }
    if (event.type !== 'turn/end') continue
    const data = event.data as unknown
    if (!isRecord(data) || typeof data.turn !== 'number' || !Number.isSafeInteger(data.turn)) continue
    const list = open.get(data.turn)
    const startSeq = list?.pop()
    if (startSeq === undefined) continue
    const reason = isRecord(data.reason) && typeof data.reason.kind === 'string' ? data.reason.kind : 'unknown'
    spans.push({
      startSeq,
      endSeq: seq,
      loggedTurn: data.turn,
      endReason: reason,
      completed: reason === 'completed',
    })
  }
  spans.sort((a, b) => a.startSeq - b.startSeq)
  return spans.map((span, index) => ({ ...span, ordinal: index + 1 }))
}

interface SelectedTarget {
  readonly startSeq: number
  readonly endSeq: number
  readonly selection: ExpTargetInfo['selection']
  readonly matched: ExpTurnSpan | undefined
}

function selectTarget(
  events: readonly SessionEvent[],
  args: ResolvedExpArgs,
  endedTurns: readonly ExpTurnSpan[],
): SelectedTarget {
  if (args.startSeq !== undefined && args.endSeq !== undefined) {
    if (args.endSeq >= events.length) {
      throw new ToolArgsError(['endSeq ' + String(args.endSeq) + ' is outside the log (0..' + String(events.length - 1) + ')'])
    }
    return {
      startSeq: args.startSeq,
      endSeq: args.endSeq,
      selection: 'seq-range',
      matched: endedTurns.find(turn => turn.startSeq === args.startSeq && turn.endSeq === args.endSeq),
    }
  }
  if (args.turnIndex !== undefined) {
    const matched = endedTurns[args.turnIndex - 1]
    if (matched === undefined) {
      throw new ToolArgsError(['turnIndex ' + String(args.turnIndex) + ' does not select an ended turn; the session has '
        + String(endedTurns.length) + ' ended turn(s)'])
    }
    return {
      startSeq: matched.startSeq,
      endSeq: matched.endSeq,
      selection: 'turnIndex',
      matched,
    }
  }
  const latest = endedTurns[endedTurns.length - 1]
  if (latest === undefined) {
    throw new ToolArgsError(['the session has no ended turn; pass startSeq and endSeq to select an explicit range'])
  }
  return {
    startSeq: latest.startSeq,
    endSeq: latest.endSeq,
    selection: 'latest-ended',
    matched: latest,
  }
}

interface BlockMetrics {
  readonly text: string
  readonly textTokens: number
  readonly reasoningTokens: number
  readonly reasoningBlocks: number
  readonly imageBlocks: number
}

function blockMetrics(content: readonly unknown[]): BlockMetrics {
  const texts: string[] = []
  const reasoning: string[] = []
  let reasoningBlocks = 0
  let imageBlocks = 0
  for (const raw of content) {
    if (!isRecord(raw)) continue
    if (raw.type === 'text' && typeof raw.text === 'string') texts.push(raw.text)
    else if (raw.type === 'reasoning' && typeof raw.text === 'string') {
      reasoning.push(raw.text)
      reasoningBlocks += 1
    } else if (raw.type === 'image') imageBlocks += 1
  }
  const text = texts.join('\n')
  const reasoningText = reasoning.join('\n')
  return {
    text,
    textTokens: estimateTokens(text),
    reasoningTokens: estimateTokens(reasoningText),
    reasoningBlocks,
    imageBlocks,
  }
}

function sourceKindOf(source: unknown): string | undefined {
  return isRecord(source) && typeof source.kind === 'string' ? source.kind : undefined
}

function userBlocks(event: SessionEvent): readonly unknown[] {
  const data = event.data as unknown
  return isRecord(data) && Array.isArray(data.content) ? data.content : []
}

function nestedMessageBlocks(event: SessionEvent): readonly unknown[] {
  const data = event.data as unknown
  return isRecord(data) && isRecord(data.message) && Array.isArray(data.message.content) ? data.message.content : []
}

interface TokenAccumulator {
  userTextTokens: number
  assistantTextTokens: number
  subagentRoundTripTokens: number
  reasoningTokens: number
  toolCallTokens: number
  toolResultTokens: number
  otherTokens: number
  userMessages: number
  assistantMessages: number
  subagentInboundMessages: number
  subagentOutboundCalls: number
  toolCallEvents: number
  toolResultEvents: number
  reasoningBlocks: number
  imageBlocks: number
  otherUserMessages: number
}

function emptyAccumulator(): TokenAccumulator {
  return {
    userTextTokens: 0,
    assistantTextTokens: 0,
    subagentRoundTripTokens: 0,
    reasoningTokens: 0,
    toolCallTokens: 0,
    toolResultTokens: 0,
    otherTokens: 0,
    userMessages: 0,
    assistantMessages: 0,
    subagentInboundMessages: 0,
    subagentOutboundCalls: 0,
    toolCallEvents: 0,
    toolResultEvents: 0,
    reasoningBlocks: 0,
    imageBlocks: 0,
    otherUserMessages: 0,
  }
}

function measureTurnTokens(events: readonly SessionEvent[], startSeq: number, endSeq: number): {
  tokens: ExpTokenBreakdown
  counts: ExpTurnCounts
} {
  const acc = emptyAccumulator()
  for (let seq = startSeq; seq <= endSeq; seq += 1) {
    const event = events[seq]
    if (event === undefined) continue
    if (event.type === 'user/message') {
      const data = event.data as unknown
      const source = isRecord(data) ? data.source : undefined
      const kind = sourceKindOf(source)
      const metrics = blockMetrics(userBlocks(event))
      acc.reasoningTokens += metrics.reasoningTokens
      acc.reasoningBlocks += metrics.reasoningBlocks
      acc.imageBlocks += metrics.imageBlocks
      if (kind === 'subagent-settled') {
        const fallback = isRecord(source) && typeof source.senderSessionId === 'string'
          ? source.senderSessionId : 'subagent'
        const stripped = stripSubagentSettlement(userBlocks(event), fallback)
        acc.subagentRoundTripTokens += estimateTokens(stripped.text)
        acc.subagentInboundMessages += 1
      } else {
        if (kind === undefined || kind === 'user') {
          acc.userTextTokens += metrics.textTokens
          acc.userMessages += 1
        } else {
          acc.otherTokens += metrics.textTokens
          acc.otherUserMessages += 1
        }
      }
      continue
    }
    if (event.type === 'assistant/message') {
      const metrics = blockMetrics(nestedMessageBlocks(event))
      acc.assistantTextTokens += metrics.textTokens
      acc.reasoningTokens += metrics.reasoningTokens
      acc.reasoningBlocks += metrics.reasoningBlocks
      acc.imageBlocks += metrics.imageBlocks
      acc.assistantMessages += 1
      continue
    }
    if (event.type === 'tool/result') {
      const metrics = blockMetrics(nestedMessageBlocks(event))
      acc.toolResultTokens += metrics.textTokens
      acc.reasoningTokens += metrics.reasoningTokens
      acc.reasoningBlocks += metrics.reasoningBlocks
      acc.imageBlocks += metrics.imageBlocks
      acc.toolResultEvents += 1
      continue
    }
    if (event.type === 'system/message' || event.type === 'developer/message') {
      const metrics = blockMetrics(nestedMessageBlocks(event))
      acc.otherTokens += metrics.textTokens
      acc.reasoningTokens += metrics.reasoningTokens
      acc.reasoningBlocks += metrics.reasoningBlocks
      acc.imageBlocks += metrics.imageBlocks
      continue
    }
    if (event.type === 'tool/call') {
      const data = event.data as unknown
      if (!isRecord(data)) continue
      acc.toolCallEvents += 1
      const name = typeof data.name === 'string' && data.name.length > 0 ? data.name : 'tool'
      const rawArgs = typeof data.arguments === 'string'
        ? data.arguments
        : JSON.stringify(data.arguments ?? '')
      if (name === 'subagent' || name === 'subagent_fork') {
        const parsed = parseToolArgs(data.arguments)
        const prompt = typeof parsed.prompt === 'string' ? parsed.prompt : rawArgs
        acc.subagentRoundTripTokens += estimateTokens(prompt)
        acc.subagentOutboundCalls += 1
      } else {
        acc.toolCallTokens += estimateTokens(name + '\n' + rawArgs)
      }
    }
  }
  const totalTokens = acc.userTextTokens + acc.assistantTextTokens + acc.subagentRoundTripTokens
    + acc.reasoningTokens + acc.toolCallTokens + acc.toolResultTokens + acc.otherTokens
  const nonBodyTokens = acc.subagentRoundTripTokens + acc.reasoningTokens + acc.toolCallTokens
    + acc.toolResultTokens + acc.otherTokens
  return {
    tokens: {
      userTextTokens: acc.userTextTokens,
      assistantTextTokens: acc.assistantTextTokens,
      subagentRoundTripTokens: acc.subagentRoundTripTokens,
      reasoningTokens: acc.reasoningTokens,
      toolCallTokens: acc.toolCallTokens,
      toolResultTokens: acc.toolResultTokens,
      otherTokens: acc.otherTokens,
      totalTokens,
      nonBodyTokens,
      nonBodyThreshold: EXP_NON_BODY_THRESHOLD,
      exceedsNonBodyThreshold: nonBodyTokens > EXP_NON_BODY_THRESHOLD,
    },
    counts: {
      userMessages: acc.userMessages,
      assistantMessages: acc.assistantMessages,
      subagentInboundMessages: acc.subagentInboundMessages,
      subagentOutboundCalls: acc.subagentOutboundCalls,
      toolCallEvents: acc.toolCallEvents,
      toolResultEvents: acc.toolResultEvents,
      reasoningBlocks: acc.reasoningBlocks,
      imageBlocks: acc.imageBlocks,
      otherUserMessages: acc.otherUserMessages,
    },
  }
}

function usableFieldValue(value: unknown): string | undefined {
  if (typeof value === 'string') return value.trim().length > 0 ? value : undefined
  if (typeof value === 'number' && Number.isFinite(value)) return String(value)
  if (typeof value === 'boolean') return String(value)
  return undefined
}

function excerpt(value: string): { text: string; excerpted: boolean } {
  if (value.length <= SAMPLE_VALUE_CHARS) return { text: value, excerpted: false }
  return { text: value.slice(0, SAMPLE_VALUE_CHARS), excerpted: true }
}

function measureFields(events: readonly SessionEvent[], startSeq: number, endSeq: number): ExpFieldCoverage {
  const perFieldCounts: Record<string, number> = {}
  for (const field of [...EXP_INTENT_FIELDS, ...EXP_TARGET_FIELDS]) perFieldCounts[field] = 0
  let totalToolCalls = 0
  let unparsableArgumentCalls = 0
  let callsWithIntentField = 0
  let callsWithTargetField = 0
  let callsWithAnyField = 0
  let callsWithBothGroups = 0
  const examples: ExpFieldValueSample[] = []

  for (let seq = startSeq; seq <= endSeq; seq += 1) {
    const event = events[seq]
    if (event === undefined || event.type !== 'tool/call') continue
    const data = event.data as unknown
    if (!isRecord(data)) continue
    totalToolCalls += 1
    const rawArgs = data.arguments
    let parsed: Record<string, unknown>
    if (isRecord(rawArgs)) {
      parsed = rawArgs
    } else if (typeof rawArgs === 'string') {
      try {
        const value: unknown = JSON.parse(rawArgs)
        if (!isRecord(value)) {
          unparsableArgumentCalls += 1
          continue
        }
        parsed = value
      } catch {
        unparsableArgumentCalls += 1
        continue
      }
    } else {
      unparsableArgumentCalls += 1
      continue
    }

    const intents: Array<{ field: string; value: string }> = []
    for (const field of EXP_INTENT_FIELDS) {
      if (!Object.hasOwn(parsed, field)) continue
      const value = usableFieldValue(parsed[field])
      if (value === undefined) continue
      perFieldCounts[field] = (perFieldCounts[field] ?? 0) + 1
      intents.push({ field, value })
    }
    const targets: Array<{ field: string; value: string }> = []
    for (const field of EXP_TARGET_FIELDS) {
      if (!Object.hasOwn(parsed, field)) continue
      const value = usableFieldValue(parsed[field])
      if (value === undefined) continue
      perFieldCounts[field] = (perFieldCounts[field] ?? 0) + 1
      targets.push({ field, value })
    }
    if (intents.length > 0) callsWithIntentField += 1
    if (targets.length > 0) callsWithTargetField += 1
    if (intents.length > 0 || targets.length > 0) callsWithAnyField += 1
    if (intents.length > 0 && targets.length > 0) callsWithBothGroups += 1
    if (examples.length < EXP_FIELD_EXAMPLE_LIMIT && (intents.length > 0 || targets.length > 0)) {
      const intentSample = intents[0] === undefined ? undefined : excerpt(intents[0].value)
      const targetSample = targets[0] === undefined ? undefined : excerpt(targets[0].value)
      examples.push({
        seq,
        toolName: typeof data.name === 'string' ? data.name : 'tool',
        intentField: intents[0]?.field ?? null,
        intentValue: intentSample?.text ?? null,
        intentExcerpted: intentSample?.excerpted ?? false,
        targetField: targets[0]?.field ?? null,
        targetValue: targetSample?.text ?? null,
        targetExcerpted: targetSample?.excerpted ?? false,
        matchedFields: [...intents, ...targets].map(item => item.field),
      })
    }
  }
  const ratio = (count: number): number => totalToolCalls > 0 ? count / totalToolCalls : 0
  return {
    totalToolCalls,
    callsWithIntentField,
    callsWithTargetField,
    callsWithAnyField,
    callsWithBothGroups,
    intentCoverage: ratio(callsWithIntentField),
    targetCoverage: ratio(callsWithTargetField),
    anyCoverage: ratio(callsWithAnyField),
    bothCoverage: ratio(callsWithBothGroups),
    unparsableArgumentCalls,
    perFieldCounts,
    examples,
    exampleLimit: EXP_FIELD_EXAMPLE_LIMIT,
  }
}

function measureTurnLod1(
  events: readonly SessionEvent[],
  startSeq: number,
  endSeq: number,
  boundaryNodes: readonly number[] | undefined,
): ExpLod1Stats {
  let nodeSeqs: number[]
  if (boundaryNodes !== undefined) {
    nodeSeqs = boundaryNodes.filter(seq => seq >= startSeq && seq <= endSeq)
  } else {
    nodeSeqs = []
    for (let seq = startSeq; seq <= endSeq; seq += 1) {
      const event = events[seq]
      if (event !== undefined && SURFACE_MESSAGE_TYPES.has(event.type) && (event as any).surfaceOp !== undefined) {
        nodeSeqs.push(seq)
      }
    }
  }
  const plan: FoldSpanPlan = {
    startIndex: 0,
    endIndex: 0,
    sourceEventSeqs: nodeSeqs,
    sourceSpans: [[startSeq, endSeq]],
    renderSpans: [[startSeq, endSeq]],
    coveredMinSeq: startSeq,
    coveredMaxSeq: endSeq,
    nodeCount: nodeSeqs.length,
  }
  const card = renderLod1Card({ events, plan, configHash: 'ctxlod-exp-turn-summary' })
  return {
    cardTokens: card.source.cardTokens,
    rawTokens: card.source.rawTokens,
    nodeCount: plan.nodeCount,
    coveredMinSeq: startSeq,
    coveredMaxSeq: endSeq,
  }
}

/**
 * Reconstruct the capability-independent ToolHistory snapshot at a log boundary.
 * This mirrors the public session behavior without needing a live session state.
 */
export function reconstructToolHistoryAt(
  events: readonly SessionEvent[],
  endSeq: number,
): ToolHistory | undefined {
  const limit = Math.min(endSeq, events.length - 1)
  const pool: ToolSchema[] = []
  const poolText = new Map<string, number>()
  const headerTools = new Map<number, number[]>()
  let declared: Record<string, number> = Object.create(null) as Record<string, number>
  let active: number[] = []
  let available: string[] = []
  let baselineSeq: number | undefined
  let series: {
    tools: number[]
    updates: Array<{ messageId: any; additions: number[] }>
  } | undefined

  const intern = (tools: readonly ToolSchema[]): { ids: number[]; texts: string[] } => {
    const ids: number[] = []
    const texts: string[] = []
    for (const tool of tools) {
      const text = JSON.stringify(tool)
      texts.push(text)
      let id = poolText.get(text)
      if (id === undefined) {
        id = pool.length
        pool.push(tool)
        poolText.set(text, id)
      }
      ids.push(id)
    }
    return { ids, texts }
  }

  for (let seq = 0; seq <= limit; seq += 1) {
    const event = events[seq]
    if (event === undefined) continue
    if (event.type === 'request/header') {
      const data = event.data as any
      const tools: ToolSchema[] = Array.isArray(data?.header?.tools) ? data.header.tools : []
      const { ids, texts } = intern(tools)
      headerTools.set(Number(event.seq), ids)
      let redeclared = false
      tools.forEach((tool, position) => {
        const before = declared[tool.name]
        if (before === undefined) return
        if (JSON.stringify(pool[before]) !== texts[position]) redeclared = true
      })
      if (baselineSeq === undefined || data.reason === 'series' || data.startsSeries === true || redeclared) {
        baselineSeq = Number(event.seq)
        declared = Object.create(null) as Record<string, number>
        tools.forEach((tool, position) => { declared[tool.name] = ids[position] as number })
        series = { tools: [...ids], updates: [] }
        available = [...new Set(tools.map(tool => tool.name))]
      }
      active = ids
      continue
    }
    if (event.type !== 'developer/message') continue
    const data = event.data as any
    const message = data?.message
    if (!isRecord(message) || !Array.isArray(message.content)) continue
    const declaredBy = data.headerSeq === undefined ? undefined : headerTools.get(Number(data.headerSeq))
    const additions: number[] = []
    for (const block of message.content) {
      if (!isRecord(block)) continue
      if (block.type === 'tool-addition' && typeof block.toolName === 'string') {
        const id = declaredBy?.find(index => pool[index]?.name === block.toolName)
        if (id === undefined) return undefined
        additions.push(id)
        declared[block.toolName] = id
        if (!available.includes(block.toolName)) available = [...available, block.toolName]
      } else if (block.type === 'tool-removal' && typeof block.toolName === 'string') {
        available = available.filter(name => name !== block.toolName)
      }
    }
    if (series !== undefined) {
      series = {
        ...series,
        updates: [...series.updates, { messageId: message.id, additions }],
      }
    }
  }

  if (baselineSeq === undefined || series === undefined) return undefined
  if (active.some(id => pool[id] === undefined)) return undefined
  const activeNames = active.map(id => pool[id]!.name)
  if (activeNames.length !== available.length || activeNames.some(name => !available.includes(name))) {
    return { tools: active.map(id => pool[id]!), updates: [] }
  }
  return {
    tools: series.tools.map(id => pool[id]!),
    updates: series.updates.map(update => ({
      messageId: update.messageId,
      additions: update.additions.map(id => pool[id]!),
    })),
  }
}

interface BoundaryReplay {
  readonly nodes: readonly number[]
  readonly messages: readonly Message[]
  readonly header: {
    readonly seq: number
    readonly config: LlmCallConfig
    readonly tools?: readonly ToolSchema[]
  } | undefined
  readonly toolHistory: ToolHistory | undefined
}

function replayBoundary(
  events: readonly SessionEvent[],
  endSeq: number,
  projections: readonly SessionMessageProjection[],
): BoundaryReplay {
  const prefix = events.slice(0, endSeq + 1)
  const surface = foldSurface(prefix, projections)
  const nodes = surface.nodes.map(Number)
  const messages: Message[] = []
  for (const seq of nodes) {
    const event = events[seq]
    if (event === undefined) continue
    const message = deriveEventMessage(event, surface.projectedMessages)
    if (message !== null) messages.push(message)
  }
  let headerEvent: any
  for (let seq = endSeq; seq >= 0; seq -= 1) {
    const event = events[seq]
    if (event?.type === 'request/header') {
      headerEvent = event
      break
    }
  }
  const rawHeader = headerEvent?.data?.header
  const header = isRecord(rawHeader) && isRecord(rawHeader.config)
    ? {
        seq: Number(headerEvent.seq),
        config: rawHeader.config as unknown as LlmCallConfig,
        ...(Array.isArray(rawHeader.tools) ? { tools: rawHeader.tools as ToolSchema[] } : {}),
      }
    : undefined
  return {
    nodes,
    messages,
    header,
    toolHistory: reconstructToolHistoryAt(events, endSeq),
  }
}

function prefixFingerprint(
  config: LlmCallConfig,
  tools: readonly ToolSchema[] | undefined,
  messages: readonly Message[],
): string {
  return sha256(JSON.stringify({ config, tools: tools ?? null, messages }))
}

function usageStats(usage: TokenUsage | undefined): ExpUsageStats {
  if (usage === undefined) {
    return {
      present: false,
      inputTokens: null,
      cacheReadTokens: null,
      cacheWriteTokens: null,
      outputTokens: null,
      reasoningTokens: null,
      totalTokens: null,
      billedInputTokens: null,
      cacheHitRate: null,
      billedCacheRatio: null,
    }
  }
  const input = finiteNumber(usage.inputTokens) ? usage.inputTokens : 0
  const cacheRead = finiteNumber(usage.cacheReadTokens) ? usage.cacheReadTokens : 0
  const cacheWrite = finiteNumber(usage.cacheWriteTokens) ? usage.cacheWriteTokens : 0
  const output = finiteNumber(usage.outputTokens) ? usage.outputTokens : 0
  const billed = input + cacheRead + cacheWrite
  return {
    present: true,
    inputTokens: input,
    cacheReadTokens: cacheRead,
    cacheWriteTokens: cacheWrite,
    outputTokens: output,
    reasoningTokens: finiteNumber(usage.reasoningTokens) ? usage.reasoningTokens : null,
    totalTokens: finiteNumber(usage.totalTokens) ? usage.totalTokens : null,
    billedInputTokens: billed,
    cacheHitRate: input + cacheRead > 0 ? cacheRead / (input + cacheRead) : null,
    billedCacheRatio: billed > 0 ? cacheRead / billed : null,
  }
}

function routeOf(config: LlmCallConfig): NonNullable<ExpExperimentB['route']> {
  return {
    provider: config.provider,
    model: config.model,
    ...(config.reasoningEffort === undefined ? {} : { reasoningEffort: String(config.reasoningEffort) }),
    ...(config.maxTokens === undefined ? {} : { maxTokens: config.maxTokens }),
  }
}

function compressionStats(
  lod1: ExpLod1Stats,
  rawTurnTokens: number,
  summaryMarkdown: string,
): { summaryTokens: number; combinedTokens: number; compression: ExpCompressionStats } {
  const summaryTokens = estimateTokens(summaryMarkdown)
  const combinedTokens = lod1.cardTokens + summaryTokens
  const ratio = rawTurnTokens > 0 ? combinedTokens / rawTurnTokens : 0
  return {
    summaryTokens,
    combinedTokens,
    compression: {
      rawTurnTokens,
      lod1CardTokens: lod1.cardTokens,
      selfSummaryTokens: summaryTokens,
      combinedLod1AndSummaryTokens: combinedTokens,
      combinedToRawRatio: ratio,
      rawReductionRatio: rawTurnTokens > 0 ? 1 - ratio : 0,
      lod1RawTokens: lod1.rawTokens,
      combinedToLod1RawRatio: lod1.rawTokens > 0 ? combinedTokens / lod1.rawTokens : null,
    },
  }
}

function lastAssistantSeq(events: readonly SessionEvent[], startSeq: number, endSeq: number): number | null {
  for (let seq = endSeq; seq >= startSeq; seq -= 1) {
    if (events[seq]?.type === 'assistant/message') return seq
  }
  return null
}

/**
 * Execute both experiments for an already-read event snapshot. Kept separate
 * from defineTool so tests and host adapters can exercise the pure logic.
 */
export async function executeExpTurnSummary(
  events: readonly SessionEvent[],
  args: ExpTurnSummaryArgs,
  deps: ExpSummaryExecutionDeps,
): Promise<ExpTurnSummaryResult> {
  const resolved = resolveArgs(args)
  const endedTurns = listEndedTurns(events)
  const selected = selectTarget(events, resolved, endedTurns)
  const { startSeq, endSeq } = selected
  const signal = deps.signal ?? new AbortController().signal
  const now = deps.now ?? (() => performance.now())
  const projections = deps.projections ?? []
  const targetInfo: ExpTargetInfo = {
    selection: selected.selection,
    startSeq,
    endSeq,
    turnIndex: selected.matched?.ordinal ?? null,
    loggedTurn: selected.matched?.loggedTurn ?? null,
    endReason: selected.matched?.endReason ?? null,
    completed: selected.matched?.completed === true,
    endedTurnBoundaryMatched: selected.matched !== undefined,
    eventCount: endSeq - startSeq + 1,
    lastAssistantSeq: lastAssistantSeq(events, startSeq, endSeq),
  }

  let boundary: BoundaryReplay | undefined
  let boundaryError: string | undefined
  try {
    boundary = replayBoundary(events, endSeq, projections)
  } catch (error: unknown) {
    boundaryError = errorMessage(error)
  }
  const { tokens, counts } = measureTurnTokens(events, startSeq, endSeq)
  const fields = measureFields(events, startSeq, endSeq)
  const lod1 = measureTurnLod1(events, startSeq, endSeq, boundary?.nodes)
  const experimentA: ExpExperimentA = {
    tokenEstimator: TOKEN_ESTIMATOR,
    nonBodyDefinition: 'totalTokens - userTextTokens - assistantTextTokens; includes subagent, reasoning, toolCall, toolResult, and other',
    tokens,
    counts,
    fieldWhitelist: {
      intent: EXP_INTENT_FIELDS,
      target: EXP_TARGET_FIELDS,
      scope: 'top-level tool/call arguments; no tool-name filter',
    },
    fields,
    lod1,
  }
  const baseArgs = {
    turnIndex: resolved.turnIndex ?? null,
    startSeq: resolved.startSeq ?? null,
    endSeq: resolved.endSeq ?? null,
    runLlm: resolved.runLlm,
  }

  if (!resolved.runLlm) {
    return {
      tool: EXP_TURN_SUMMARY_TOOL_NAME,
      readOnly: true,
      sessionWritten: false,
      args: baseArgs,
      target: targetInfo,
      experimentA,
      experimentB: { executed: false, skipped: true, ok: false, complete: false, reason: 'runLlm=false' },
    }
  }
  if (boundaryError !== undefined || boundary === undefined) {
    return {
      tool: EXP_TURN_SUMMARY_TOOL_NAME,
      readOnly: true,
      sessionWritten: false,
      args: baseArgs,
      target: targetInfo,
      experimentA,
      experimentB: {
        executed: false, skipped: false, ok: false, complete: false,
        error: 'cannot reconstruct boundary prefix: ' + (boundaryError ?? 'unknown replay failure'),
      },
    }
  }
  const header = boundary.header
  if (header === undefined) {
    return {
      tool: EXP_TURN_SUMMARY_TOOL_NAME,
      readOnly: true,
      sessionWritten: false,
      args: baseArgs,
      target: targetInfo,
      experimentA,
      experimentB: {
        executed: false, skipped: false, ok: false, complete: false,
        error: 'no request/header exists at or before the selected boundary ' + String(endSeq),
      },
    }
  }

  const startedAt = now()
  let prepared: Pick<PreparedLlmCall, 'config' | 'stream'> | undefined
  let prefixInfo: ExpPrefixInfo | undefined
  const requestMessages: RequestMessage[] = [
    ...boundary.messages,
    { role: 'user', content: [{ type: 'text', text: EXP_TURN_SUMMARY_PROMPT }] },
  ]
  try {
    signal.throwIfAborted()
    prepared = await deps.llm.prepareCall(header.config, signal)
    const prefixHash = prefixFingerprint(header.config, header.tools, boundary.messages)
    prefixInfo = {
      boundarySeq: endSeq,
      requestHeaderSeq: header.seq,
      prefixMessageCount: boundary.messages.length,
      requestMessageCount: requestMessages.length,
      systemMessageCount: boundary.messages.filter(message => message.role === 'system').length,
      firstPrefixMessageRole: boundary.messages[0]?.role ?? null,
      lastPrefixMessageRole: boundary.messages[boundary.messages.length - 1]?.role ?? null,
      lastAssistantSeq: targetInfo.lastAssistantSeq,
      toolsCount: header.tools?.length ?? 0,
      configMatchesLoggedHeader: callConfigEquals(prepared.config, header.config),
      toolHistoryAvailable: boundary.toolHistory !== undefined,
      promptCharacters: EXP_TURN_SUMMARY_PROMPT.length,
      promptSha256: sha256(EXP_TURN_SUMMARY_PROMPT),
      prefixFingerprint: prefixHash,
    }
    const options: GenerateOptions = {
      ...prepared.config,
      messages: requestMessages,
      ...(header.tools === undefined ? {} : { tools: [...header.tools] }),
      ...(boundary.toolHistory === undefined ? {} : { toolHistory: boundary.toolHistory }),
      purpose: 'ctxlod-exp-turn-summary',
      signal,
    }
    // 0.3.0-rc.2 has no toolChoice control. Keeping the original tools preserves
    // the hot prefix; any returned tool-call block is rejected below and is
    // never dispatched by the agent loop or this tool.
    const assembler = new BlockAssembler()
    try {
      for await (const chunk of prepared.stream(options)) {
        signal.throwIfAborted()
        assembler.push(chunk)
      }
    } catch (error: unknown) {
      if (signal.aborted) throw error
      const durationMs = Math.max(0, now() - startedAt)
      return {
        tool: EXP_TURN_SUMMARY_TOOL_NAME,
        readOnly: true,
        sessionWritten: false,
        args: baseArgs,
        target: targetInfo,
        experimentA,
        experimentB: {
          executed: true, skipped: false, ok: false, complete: false,
          error: 'LLM stream failed: ' + errorMessage(error),
          durationMs, durationSeconds: durationMs / 1000,
          usage: usageStats(assembler.usage),
          route: routeOf(prepared.config),
          prefix: prefixInfo,
          finishKind: 'thrown',
        },
      }
    }
    const finish = assembler.finish
    const blocks = finish.kind === 'error' || finish.kind === 'aborted' ? [] : assembler.blocks()
    const attemptedToolCalls: ExpToolCallAttempt[] = blocks
      .filter(block => block.type === 'tool-call')
      .map(block => {
        const call = block as Extract<typeof block, { type: 'tool-call' }>
        return { id: call.id === undefined ? null : String(call.id), name: call.name }
      })
    const summaryMarkdown = blocks
      .filter(block => block.type === 'text')
      .map(block => (block as Extract<typeof block, { type: 'text' }>).text)
      .join('')
    let error: string | undefined
    if (finish.kind === 'error') {
      error = 'LLM finish error (' + finish.failure.code + '): ' + finish.failure.message
    } else if (finish.kind === 'aborted') {
      error = 'LLM stream aborted (' + finish.failure.code + '): ' + finish.failure.message
    } else if (finish.kind === 'max-tokens') {
      error = 'LLM output reached max-tokens before completing the self-summary'
    } else if (attemptedToolCalls.length > 0) {
      error = 'model attempted tool call(s): ' + attemptedToolCalls.map(call => call.name).join(', ')
    } else if (finish.kind !== 'stop') {
      error = 'LLM finished with unsupported finish kind ' + String(finish.kind)
    } else if (summaryMarkdown.trim().length === 0) {
      error = 'model returned no visible Markdown summary'
    }
    const complete = error === undefined && finish.kind === 'stop'
    const durationMs = Math.max(0, now() - startedAt)
    const summaryInfo = summaryMarkdown.length > 0
      ? compressionStats(lod1, tokens.totalTokens, summaryMarkdown)
      : undefined
    return {
      tool: EXP_TURN_SUMMARY_TOOL_NAME,
      readOnly: true,
      sessionWritten: false,
      args: baseArgs,
      target: targetInfo,
      experimentA,
      experimentB: {
        executed: true,
        skipped: false,
        ok: complete,
        complete,
        ...(error === undefined ? {} : { error }),
        durationMs,
        durationSeconds: durationMs / 1000,
        usage: usageStats(assembler.usage),
        route: routeOf(prepared.config),
        prefix: prefixInfo,
        finishKind: finish.kind,
        ...(summaryMarkdown.length === 0 ? {} : {
          summaryMarkdown,
          summaryCharacters: summaryMarkdown.length,
          selfSummaryTokens: summaryInfo?.summaryTokens,
          combinedLod1AndSummaryTokens: summaryInfo?.combinedTokens,
          compressionRatio: summaryInfo?.compression.combinedToRawRatio,
          compressionSavedRatio: summaryInfo?.compression.rawReductionRatio,
          compression: summaryInfo?.compression,
        }),
        ...(attemptedToolCalls.length === 0 ? {} : { toolCallsAttempted: attemptedToolCalls }),
      },
    }
  } catch (error: unknown) {
    if (signal.aborted) throw error
    const durationMs = Math.max(0, now() - startedAt)
    return {
      tool: EXP_TURN_SUMMARY_TOOL_NAME,
      readOnly: true,
      sessionWritten: false,
      args: baseArgs,
      target: targetInfo,
      experimentA,
      experimentB: {
        executed: true,
        skipped: false,
        ok: false,
        complete: false,
        error: 'hot-prefix LLM call failed: ' + errorMessage(error),
        durationMs,
        durationSeconds: durationMs / 1000,
        route: routeOf(prepared?.config ?? header.config),
        ...(prefixInfo === undefined ? {} : { prefix: prefixInfo }),
      },
    }
  }
}

/** Human-readable tool result. JSON metadata is complete; the summary Markdown is appended verbatim. */
export function renderExpTurnSummaryResult(result: ExpTurnSummaryResult): string {
  const lines: string[] = []
  lines.push('ctx_exp_turn_summary — READ-ONLY EXPERIMENT (no session writes)')
  lines.push('')
  lines.push('target: ' + JSON.stringify(result.target))
  lines.push('Experiment A nonBodyTokens=' + String(result.experimentA.tokens.nonBodyTokens)
    + ' (threshold ' + String(result.experimentA.tokens.nonBodyThreshold) + '; exceeded='
    + String(result.experimentA.tokens.exceedsNonBodyThreshold) + ')')
  const b = result.experimentB
  lines.push('Experiment B: executed=' + String(b.executed) + ' ok=' + String(b.ok)
    + (b.skipped ? ' skipped=true reason=' + String(b.reason) : '')
    + (b.durationSeconds === undefined ? '' : ' durationSeconds=' + String(b.durationSeconds))
    + (b.usage?.cacheHitRate === undefined || b.usage?.cacheHitRate === null ? '' : ' cacheHitRate=' + String(b.usage.cacheHitRate))
    + (b.compressionRatio === undefined ? '' : ' compressionRatio=' + String(b.compressionRatio)))
  lines.push('')
  lines.push('## Experiment A — local statistics (0 model calls)')
  lines.push('```json')
  lines.push(JSON.stringify(result.experimentA, null, 2))
  lines.push('```')
  lines.push('')
  lines.push('## Experiment B — hot-prefix self-summary metadata')
  lines.push('```json')
  if (b.summaryMarkdown === undefined) {
    lines.push(JSON.stringify(b, null, 2))
  } else {
    const { summaryMarkdown: _summary, ...metadata } = b
    lines.push(JSON.stringify(metadata, null, 2))
  }
  lines.push('```')
  lines.push('')
  if (b.summaryMarkdown === undefined) {
    lines.push('(no self-summary Markdown was produced)')
  } else {
    lines.push('### SELF-SUMMARY BEGIN — verbatim, untruncated')
    lines.push(b.summaryMarkdown)
    lines.push('### SELF-SUMMARY END')
  }
  return lines.join('\n')
}

/**
 * Build the defineTool definition. Dependencies are explicit so tests can
 * supply an in-memory LLM and message projections without touching a profile.
 */
export function createExpTurnSummaryTool(deps: ExpSummaryToolDeps) {
  return defineTool({
    name: EXP_TURN_SUMMARY_TOOL_NAME,
    description: [
      'Read-only experiment for one completed turn: returns its local token/field/LOD1 statistics and, by default,',
      'runs one silent hot-prefix self-summary through ctx.llm. Never writes the Session, never executes tools,',
      'and returns the complete Markdown self-summary untruncated. By default selects the latest ended turn.',
      'Use turnIndex for the 1-based ordinal among ended turns, or startSeq+endSeq for an exact log range.',
      'Set runLlm=false to run only Experiment A locally.',
    ].join(' '),
    host: 'independent',
    isConcurrencySafe: () => false,
    parameters: {
      turnIndex: {
        type: 'integer',
        description: '1-based ordinal among paired ended turns in this session log; omit for the latest ended turn. Mutually exclusive with startSeq/endSeq.',
      },
      startSeq: {
        type: 'integer',
        description: 'Inclusive start event seq of an explicit range; pair with endSeq. Mutually exclusive with turnIndex.',
      },
      endSeq: {
        type: 'integer',
        description: 'Inclusive end event seq of an explicit range; pair with startSeq.',
      },
      runLlm: {
        type: 'boolean',
        description: 'Default true: run Experiment A and B. False: run Experiment A only (0 model calls).',
      },
    },
    output: {
      schema: { type: 'json' },
      render: (_args, value) => [{
        type: 'text',
        text: renderExpTurnSummaryResult(value as unknown as ExpTurnSummaryResult),
      }],
    },
    async execute(args, exec) {
      if (exec.agent === undefined) {
        throw new ToolContextUnavailableError('ctx_exp_turn_summary requires a calling agent and its live Session')
      }
      const session: Session = exec.agent.session
      let projections: readonly SessionMessageProjection[] = []
      try {
        projections = deps.getMessageProjections?.() ?? []
      } catch {
        projections = []
      }
      const events = await session.readEvents()
      return executeExpTurnSummary(events, args as ExpTurnSummaryArgs, {
        llm: deps.llm,
        projections,
        signal: exec.signal,
      }) as any
    },
  })
}
