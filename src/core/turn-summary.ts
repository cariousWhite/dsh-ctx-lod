/**
 * Per-turn brick payload validation, deterministic non-body measurement,
 * fixed hot-prefix self-summary prompt, and deterministic LOD1 attachment.
 */

import { createHash } from 'node:crypto'
import type { SessionEvent } from '@deepseek-ai/dsh-session'
import { pluginRecordOf } from '@deepseek-ai/dsh-session-store'
import {
  LOD1_BRICK_RECORD_TYPE,
  TURN_SEGMENT_RECORD_TYPE,
  TURN_SUMMARY_RECORD_TYPE,
  type Lod1BrickRecord,
  type Lod1BrickView,
  type TurnSegmentRecord,
  type TurnSummaryRecord,
  type TurnSummaryStatus,
  type TurnSummaryUsageRecord,
} from '../types.js'
import { normalizeSourceSpans } from './spans.js'
import { estimateTokens } from './tokens.js'
import { escapeNestedArchiveBoundaries } from './archive-boundaries.js'
import { stripSubagentSettlement } from './transcript.js'
import { parseToolArgs, signatureOf } from './tools-anchor.js'
import { readTemplate, renderTemplate } from './text-templates.js'
import {
  normalizeCardId,
  normalizeFileRefs,
  normalizeMediaRefs,
  normalizeSkillRefs,
  type ArchiveFileScope,
} from './card-meta.js'

export const DEFAULT_NON_BODY_SUMMARY_THRESHOLD = 80_000

const SELF_SUMMARY_TEMPLATE = readTemplate('prompts/self-summary.md')
const SELF_SUMMARY_ANCHOR_TEMPLATE = readTemplate('prompts/self-summary-anchor.md')
const SELF_SUMMARY_SLOT_DIR = 'prompts/self-summary-slots/'
const selfSummarySlotCache = new Map<string, string>()

function selfSummarySlot(name: string): string {
  let value = selfSummarySlotCache.get(name)
  if (value === undefined) {
    value = readTemplate(SELF_SUMMARY_SLOT_DIR + name)
    selfSummarySlotCache.set(name, value)
  }
  return value
}

export interface PreviousSegmentAnchor {
  readonly lastSegmentOps: string
  readonly lastSegmentSummaryAnchor: string
}

export interface SelfSummaryPromptInput {
  /** True for Segment_B/C... and for the branch-B tail after a previous segment. */
  readonly hasPrev: boolean
  /** True for regular turn-end summaries and branch-B incremental tail summaries. */
  readonly isTurnEnd: boolean
  /** Required when hasPrev is true; ignored otherwise. */
  readonly previousAnchor?: PreviousSegmentAnchor
}

/**
 * One unified self-summary template for all 4 cases:
 * (no prev | has prev) x (turn still open | turn ended).
 */
export function buildSelfSummaryPrompt(input: SelfSummaryPromptInput): string {
  const caseKey = input.hasPrev
    ? (input.isTurnEnd ? 'prev-ended' : 'prev-open')
    : (input.isTurnEnd ? 'none-ended' : 'none-open')
  let previousAnchorBlock = ''
  if (input.hasPrev) {
    if (input.previousAnchor === undefined) {
      throw new Error('dsh-ctx-lod: buildSelfSummaryPrompt requires previousAnchor when hasPrev is true')
    }
    previousAnchorBlock = renderTemplate(
      SELF_SUMMARY_ANCHOR_TEMPLATE,
      {
        lastSegmentOps: input.previousAnchor.lastSegmentOps,
        lastSegmentSummaryAnchor: input.previousAnchor.lastSegmentSummaryAnchor,
      },
      'prompts/self-summary-anchor.md',
    ) + '\n'
  }
  const overviewSection = input.hasPrev ? '' : selfSummarySlot('overview-none.md') + '\n'
  const closingHeading = selfSummarySlot(
    input.isTurnEnd ? 'closing-heading-ended.txt' : 'closing-heading-open.txt',
  )
  const closingInstructions = selfSummarySlot(
    input.isTurnEnd
      ? (input.hasPrev ? 'closing-ended-tail.md' : 'closing-ended-single.md')
      : 'closing-open.md',
  )
  return renderTemplate(SELF_SUMMARY_TEMPLATE, {
    scopeOpening: selfSummarySlot('scope-' + caseKey + '.md'),
    previousAnchorBlock,
    noRepeatRule: selfSummarySlot('no-repeat-' + caseKey + '.md'),
    overviewSection,
    stepsHeading: selfSummarySlot(input.hasPrev ? 'steps-prev.txt' : 'steps-none.txt'),
    closingHeading,
    closingInstructions,
  }, 'prompts/self-summary.md')
}

/** Compatibility aliases generated from the single unified template (no duplicated body). */
export const TURN_SUMMARY_PROMPT = buildSelfSummaryPrompt({ hasPrev: false, isTurnEnd: true })
export const SEGMENT_SUMMARY_PROMPT = buildSelfSummaryPrompt({ hasPrev: false, isTurnEnd: false })

/** Extract a compact deterministic anchor from a previous segment's Markdown. */
export function extractPreviousSummaryAnchor(summaryMarkdown: string | undefined): string {
  if (summaryMarkdown === undefined || summaryMarkdown.trim().length === 0) {
    return '（前段摘要文本不可用；请依据已冻结的前段卡片与最后执行动作继续，不要重复前段）'
  }
  const normalized = summaryMarkdown.replace(/\r\n/g, '\n').trim()
  const lines = normalized.split('\n')
  const headings = lines
    .filter(line => /^##\s+/.test(line))
    .map(line => line.replace(/^##\s+/, '').trim())
    .filter(title => title.length > 0)
  let anchor = ''
  const breakpointIndex = lines.findIndex(line => line.includes('当前断点状态'))
  if (breakpointIndex >= 0) {
    let endIndex = breakpointIndex + 1
    while (endIndex < lines.length) {
      const line = lines[endIndex] as string
      if (line.trim().length === 0 || /^##\s+/.test(line) || /^-\s+/.test(line)) break
      endIndex += 1
    }
    anchor = lines.slice(breakpointIndex, endIndex).join('\n').trim()
  }
  if (anchor.length === 0) {
    let lastHeading = -1
    for (let index = lines.length - 1; index >= 0; index -= 1) {
      if (/^##\s+/.test(lines[index] as string)) { lastHeading = index; break }
    }
    anchor = (lastHeading >= 0 ? lines.slice(lastHeading).join('\n') : normalized).trim()
  }
  const MAX_ANCHOR_CHARS = 3000
  if (anchor.length > MAX_ANCHOR_CHARS) anchor = anchor.slice(0, MAX_ANCHOR_CHARS) + '…'
  return '已覆盖章节：' + (headings.length > 0 ? headings.join(' / ') : '（无章节标题）') + '\n' + anchor
}

/** Deterministic "last action" anchor from a previous segment's covered events. */
export function describeLastSegmentAction(
  events: readonly SessionEvent[],
  record: Pick<TurnSegmentRecord, 'coveredMinSeq' | 'coveredMaxSeq'>,
): string {
  const first = Math.max(0, Math.trunc(record.coveredMinSeq))
  const last = Math.min(events.length - 1, Math.trunc(record.coveredMaxSeq))
  for (let seq = last; seq >= first; seq -= 1) {
    const event = events[seq]
    if (event === undefined) continue
    if (event.type === 'tool/call' || (event.type as string) === 'tool/ptc-dispatch-start') {
      const data = event.data as unknown
      if (!isRecord(data)) continue
      const name = typeof data.name === 'string' && data.name.length > 0 ? data.name : 'tool'
      const signature = signatureOf(name, data.arguments)
      if (signature.trim().length > 0) return signature
    }
    if (event.type === 'assistant/message') {
      const data = event.data as unknown
      if (!isRecord(data) || !isRecord(data.message) || !Array.isArray(data.message.content)) continue
      const text = data.message.content
        .filter((block): block is Record<string, unknown> => isRecord(block) && block.type === 'text' && typeof block.text === 'string')
        .map(block => String(block.text))
        .join('\n')
        .replace(/\s+/g, ' ')
        .trim()
      if (text.length > 0) {
        const clipped = text.length > 180 ? text.slice(0, 180) + '…' : text
        return 'assistant 输出：' + clipped
      }
    }
  }
  return '（无可用动作记录）'
}

export function buildPreviousSegmentAnchor(
  events: readonly SessionEvent[],
  previous: Pick<TurnSegmentRecord, 'coveredMinSeq' | 'coveredMaxSeq' | 'summaryMarkdown'>,
): PreviousSegmentAnchor {
  return {
    lastSegmentOps: describeLastSegmentAction(events, previous),
    lastSegmentSummaryAnchor: extractPreviousSummaryAnchor(previous.summaryMarkdown),
  }
}

export interface TurnTokenCounts {
  readonly userMessages: number
  readonly assistantMessages: number
  readonly subagentInboundMessages: number
  readonly subagentOutboundCalls: number
  readonly toolCallEvents: number
  readonly toolResultEvents: number
  readonly ptcDispatchStarts: number
  readonly ptcDispatches: number
  readonly reasoningBlocks: number
  readonly imageBlocks: number
  readonly otherUserMessages: number
}

export interface TurnNonBodyMeasurement {
  readonly userTextTokens: number
  readonly assistantTextTokens: number
  readonly subagentRoundTripTokens: number
  readonly reasoningTokens: number
  readonly toolCallTokens: number
  readonly toolResultTokens: number
  readonly otherTokens: number
  readonly totalTokens: number
  readonly nonBodyTokens: number
  readonly counts: TurnTokenCounts
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function finiteNonNegative(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0
}

function nonNegativeInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0
}

export function sha256Text(text: string): string {
  return createHash('sha256').update(text, 'utf8').digest('hex')
}

function blockMetrics(content: readonly unknown[]): {
  textTokens: number
  reasoningTokens: number
  reasoningBlocks: number
  imageBlocks: number
} {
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
  return {
    textTokens: estimateTokens(texts.join('\n')),
    reasoningTokens: estimateTokens(reasoning.join('\n')),
    reasoningBlocks,
    imageBlocks,
  }
}

function userBlocks(event: SessionEvent): readonly unknown[] {
  const data = event.data as unknown
  return isRecord(data) && Array.isArray(data.content) ? data.content : []
}

function nestedMessageBlocks(event: SessionEvent): readonly unknown[] {
  const data = event.data as unknown
  return isRecord(data) && isRecord(data.message) && Array.isArray(data.message.content)
    ? data.message.content
    : []
}

/**
 * Deterministic work-process non-body token measurement for one turn. Only
 * model-visible non-body material counts: reasoning, outer `tool/call`
 * arguments and outer `tool/result` payloads. `tool/ptc-dispatch-start` and
 * `tool/ptc-dispatch` are log-only (they do not project through
 * `deriveMessages()`); their arguments/outputs are already represented by the
 * enclosing outer call and result, so counting them would double-charge the
 * threshold. system/message, developer/message and host-injected context
 * notices are never counted either.
 */
export function measureTurnNonBodyTokens(
  events: readonly SessionEvent[],
  startSeq: number,
  endSeq: number,
): TurnNonBodyMeasurement {
  let userTextTokens = 0
  let assistantTextTokens = 0
  let subagentRoundTripTokens = 0
  let reasoningTokens = 0
  let toolCallTokens = 0
  let toolResultTokens = 0
  // Kept in the public measurement shape for compatibility; host-injected
  // contexts are deliberately excluded from this bucket now.
  const otherTokens = 0
  const counts = {
    userMessages: 0,
    assistantMessages: 0,
    subagentInboundMessages: 0,
    subagentOutboundCalls: 0,
    toolCallEvents: 0,
    toolResultEvents: 0,
    ptcDispatchStarts: 0,
    ptcDispatches: 0,
    reasoningBlocks: 0,
    imageBlocks: 0,
    otherUserMessages: 0,
  }
  const addMetrics = (metrics: ReturnType<typeof blockMetrics>): void => {
    reasoningTokens += metrics.reasoningTokens
    counts.reasoningBlocks += metrics.reasoningBlocks
    counts.imageBlocks += metrics.imageBlocks
  }
  for (let seq = startSeq; seq <= endSeq; seq += 1) {
    const event = events[seq]
    if (event === undefined) continue
    if (event.type === 'user/message') {
      const data = event.data as unknown
      const source = isRecord(data) ? data.source : undefined
      const kind = isRecord(source) && typeof source.kind === 'string' ? source.kind : undefined
      const metrics = blockMetrics(userBlocks(event))
      if (kind === 'subagent-settled') {
        const fallback = isRecord(source) && typeof source.senderSessionId === 'string'
          ? source.senderSessionId
          : 'subagent'
        subagentRoundTripTokens += estimateTokens(stripSubagentSettlement(userBlocks(event), fallback).text)
        counts.subagentInboundMessages += 1
      } else if (kind === undefined || kind === 'user') {
        addMetrics(metrics)
        userTextTokens += metrics.textTokens
        counts.userMessages += 1
      } else {
        // Host-injected reminder/context notices are never non-body work.
        counts.otherUserMessages += 1
      }
      continue
    }
    if (event.type === 'assistant/message') {
      const metrics = blockMetrics(nestedMessageBlocks(event))
      assistantTextTokens += metrics.textTokens
      addMetrics(metrics)
      counts.assistantMessages += 1
      continue
    }
    if (event.type === 'tool/result') {
      const metrics = blockMetrics(nestedMessageBlocks(event))
      toolResultTokens += metrics.textTokens
      addMetrics(metrics)
      counts.toolResultEvents += 1
      continue
    }
    if ((event.type as string) === 'tool/ptc-dispatch') {
      // Log-only inner dispatch: never projected into model context and already
      // echoed by the enclosing run_code tool/result. Keep a diagnostic count,
      // but do not charge its payload again.
      counts.ptcDispatches += 1
      continue
    }
    // system/message and developer/message are host instructions/context, not
    // work produced by this turn; they never contribute to nonBodyTokens.
    if (event.type === 'system/message' || event.type === 'developer/message') continue
    const eventType = event.type as string
    if (eventType === 'tool/ptc-dispatch-start') {
      // Same rationale as tool/ptc-dispatch above: count for diagnostics only.
      counts.ptcDispatchStarts += 1
      continue
    }
    if (eventType === 'tool/call') {
      const data = (event as unknown as { data: unknown }).data
      if (!isRecord(data)) continue
      counts.toolCallEvents += 1
      const name = typeof data.name === 'string' && data.name.length > 0 ? data.name : 'tool'
      const rawArgs = typeof data.arguments === 'string'
        ? data.arguments
        : JSON.stringify(data.arguments ?? '')
      if (name === 'subagent' || name === 'subagent_fork') {
        const parsed = parseToolArgs(data.arguments)
        const prompt = typeof parsed.prompt === 'string' ? parsed.prompt : rawArgs
        subagentRoundTripTokens += estimateTokens(prompt)
        counts.subagentOutboundCalls += 1
      } else {
        toolCallTokens += estimateTokens(name + '\n' + rawArgs)
      }
    }
  }
  const totalTokens = userTextTokens + assistantTextTokens + subagentRoundTripTokens
    + reasoningTokens + toolCallTokens + toolResultTokens
  // Strict model-visible definition: reasoning + outer tool/call + outer
  // tool/result (+ subagent round-trips) and nothing from log-only PTC events
  // or host-injected context.
  const nonBodyTokens = subagentRoundTripTokens + reasoningTokens + toolCallTokens + toolResultTokens
  return {
    userTextTokens,
    assistantTextTokens,
    subagentRoundTripTokens,
    reasoningTokens,
    toolCallTokens,
    toolResultTokens,
    otherTokens,
    totalTokens,
    nonBodyTokens,
    counts,
  }
}

/** Markdown produced by the auxiliary model must contain visible content. */
export function validateTurnSummaryMarkdown(raw: unknown): string | undefined {
  if (typeof raw !== 'string') return undefined
  return raw.trim().length > 0 ? raw : undefined
}

export function escapeTurnSummaryText(text: string): string {
  return escapeNestedArchiveBoundaries(text
    .replace(/<(\/?)(lod[1-9]\d*)([^>]*)>/gi, '&lt;$1$2$3&gt;')
    .replace(/<(\/?)(turn-summary)([^>]*)>/gi, '&lt;$1$2$3&gt;'))
}

/**
 * Deterministically attach a ready self-summary to an already rendered LOD1
 * card. Regular turn cards place it between the user prompt and the assistant
 * reply; intra-turn Segment cards replace their mechanical body while keeping
 * the generated operation index. No XML wrapper is emitted.
 */
function insertRecapBlock(cardText: string, inserted: string): string {
  const normalized = cardText.replace(/\r\n/g, '\n').replace(/\n+$/, '')
  if (!normalized.endsWith('\n---')) throw new Error('LOD1 card text has no closing Markdown rule')
  const firstLine = normalized.split('\n')[0] ?? ''
  if (firstLine.startsWith('LOD1级阶段归档')) {
    const firstBreak = normalized.indexOf('\n')
    if (firstBreak < 0) throw new Error('LOD1 segment card has no header line')
    const secondBreak = normalized.indexOf('\n', firstBreak + 1)
    if (secondBreak < 0) throw new Error('LOD1 segment card has no seq range line')
    const header = normalized.slice(0, secondBreak)
    const rest = normalized.slice(secondBreak + 1)
    const marker = '\n**操作索引**：\n'
    const indexStart = rest.indexOf(marker)
    const suffix = indexStart >= 0 ? rest.slice(indexStart + 1) : '---'
    return header + '\n' + inserted + '\n\n' + suffix
  }
  const markers = ['\n**助手回复**：', '\n**操作索引**：', '\n---']
  let insertAt = -1
  for (const marker of markers) {
    const found = normalized.indexOf(marker)
    if (found >= 0 && (insertAt < 0 || found < insertAt)) insertAt = found
  }
  if (insertAt < 0) throw new Error('LOD1 card has no insertion boundary for its self-summary')
  const prefix = normalized.slice(0, insertAt).replace(/\n+$/, '')
  const suffix = normalized.slice(insertAt).replace(/^\n+/, '')
  return prefix + '\n\n' + inserted + '\n\n' + suffix
}

/** One labelled recap block embedded in the single formal LOD1 of a closed turn. */
export interface Lod1RecapSection {
  readonly heading: string
  readonly markdown: string
}

/** Deterministic Markdown for the combined per-stage recap sidecar. */
export function formatLod1RecapSections(sections: readonly Lod1RecapSection[]): string {
  return sections
    .map(section => '**' + section.heading + '**：\n\n' + escapeTurnSummaryText(section.markdown.trim()))
    .join('\n\n')
}

/**
 * Attach the ordered stage recaps of one closed super turn to its mechanical
 * LOD1 body: user question → stage 1 → stage 2 → tail → final reply → ops.
 */
export function attachRecapSectionsToLod1Text(
  cardText: string,
  sections: readonly Lod1RecapSection[],
): string {
  if (sections.length === 0) throw new Error('LOD1 super-turn recap requires at least one section')
  return insertRecapBlock(cardText, formatLod1RecapSections(sections))
}

export function attachTurnSummaryToLod1Text(
  cardText: string,
  startSeq: number,
  endSeq: number,
  markdown: string,
): string {
  void startSeq
  void endSeq
  const summary = escapeTurnSummaryText(markdown.trim())
  return insertRecapBlock(cardText, '**本轮工作复盘**：\n\n' + summary)
}

const TURN_SUMMARY_STATUSES: ReadonlySet<string> = new Set(['not-needed', 'pending', 'ready', 'failed'])

function validUsage(value: unknown): TurnSummaryUsageRecord | undefined {
  if (!isRecord(value)) return undefined
  if (
    !finiteNonNegative(value.inputTokens)
    || !finiteNonNegative(value.cacheReadTokens)
    || !finiteNonNegative(value.cacheWriteTokens)
    || !finiteNonNegative(value.outputTokens)
  ) return undefined
  if (value.reasoningTokens !== undefined && !finiteNonNegative(value.reasoningTokens)) return undefined
  if (value.totalTokens !== undefined && !finiteNonNegative(value.totalTokens)) return undefined
  return {
    inputTokens: value.inputTokens,
    cacheReadTokens: value.cacheReadTokens,
    cacheWriteTokens: value.cacheWriteTokens,
    outputTokens: value.outputTokens,
    ...(value.reasoningTokens === undefined ? {} : { reasoningTokens: value.reasoningTokens }),
    ...(value.totalTokens === undefined ? {} : { totalTokens: value.totalTokens }),
  }
}

/** Validate one untrusted persisted per-turn LOD1 brick record. */
export function parseLod1BrickRecord(value: unknown, scope?: ArchiveFileScope): Lod1BrickRecord | undefined {
  if (!isRecord(value) || value.schemaVersion !== 1) return undefined
  if (!nonNegativeInteger(value.turnStartSeq) || !nonNegativeInteger(value.turnEndSeq)
    || value.turnStartSeq > value.turnEndSeq) return undefined
  if (value.lastAssistantSeq !== null
    && (!nonNegativeInteger(value.lastAssistantSeq)
      || value.lastAssistantSeq < value.turnStartSeq
      || value.lastAssistantSeq > value.turnEndSeq)) return undefined
  if (!finiteNonNegative(value.nonBodyTokens) || !finiteNonNegative(value.rawTokens)) return undefined
  if (typeof value.needsTurnSummary !== 'boolean') return undefined
  if (typeof value.turnSummaryStatus !== 'string' || !TURN_SUMMARY_STATUSES.has(value.turnSummaryStatus)) return undefined
  if (typeof value.text !== 'string' || value.text.trim().length === 0) return undefined
  if (!finiteNonNegative(value.cardTokens) || value.cardTokens !== estimateTokens(value.text)) return undefined
  if (typeof value.contentHash !== 'string' || value.contentHash !== sha256Text(value.text)) return undefined
  if (typeof value.configHash !== 'string' || value.configHash.length === 0) return undefined
  if (!Array.isArray(value.sourceSpans) || value.sourceSpans.length === 0) return undefined
  const spans: [number, number][] = []
  for (const raw of value.sourceSpans) {
    if (!Array.isArray(raw) || raw.length !== 2) return undefined
    const start = raw[0]
    const end = raw[1]
    if (!nonNegativeInteger(start) || !nonNegativeInteger(end) || start > end) return undefined
    spans.push([start, end])
  }
  const normalized = normalizeSourceSpans(spans)
  if (normalized.length === 0) return undefined
  if (value.cardId !== undefined && normalizeCardId(value.cardId) === undefined) return undefined
  if (value.summaryEmbedded !== undefined && typeof value.summaryEmbedded !== 'boolean') return undefined
  const cardId = normalizeCardId(value.cardId)
  return {
    schemaVersion: 1,
    turnStartSeq: value.turnStartSeq,
    turnEndSeq: value.turnEndSeq,
    lastAssistantSeq: value.lastAssistantSeq as number | null,
    nonBodyTokens: value.nonBodyTokens,
    cardTokens: value.cardTokens,
    rawTokens: value.rawTokens,
    needsTurnSummary: value.needsTurnSummary,
    turnSummaryStatus: value.turnSummaryStatus as TurnSummaryStatus,
    contentHash: value.contentHash,
    text: value.text,
    sourceSpans: normalized.map(span => [span[0], span[1]] as [number, number]),
    configHash: value.configHash,
    ...(cardId === undefined ? {} : { cardId }),
    ...(value.summaryEmbedded === true ? { summaryEmbedded: true } : {}),
    mediaRefs: normalizeMediaRefs(value.mediaRefs),
    skills: normalizeSkillRefs(value.skills),
    files: normalizeFileRefs(value.files, scope),
  }
}

/** Validate one untrusted persisted turn-summary sidecar record. */
export function parseTurnSummaryRecord(value: unknown): TurnSummaryRecord | undefined {
  if (!isRecord(value) || value.schemaVersion !== 1) return undefined
  if (!nonNegativeInteger(value.turnStartSeq) || !nonNegativeInteger(value.turnEndSeq)
    || value.turnStartSeq > value.turnEndSeq) return undefined
  if (typeof value.summaryMarkdown !== 'string' || value.summaryMarkdown.trim().length === 0) return undefined
  if (value.contentHash !== sha256Text(value.summaryMarkdown)) return undefined
  if (!finiteNonNegative(value.selfSummaryTokens)
    || value.selfSummaryTokens !== estimateTokens(value.summaryMarkdown)) return undefined
  if (!finiteNonNegative(value.nonBodyTokens)) return undefined
  let usage: TurnSummaryUsageRecord | undefined
  if (value.usage !== undefined) {
    usage = validUsage(value.usage)
    if (usage === undefined) return undefined
  }
  if (value.durationMs !== undefined && !finiteNonNegative(value.durationMs)) return undefined
  let route: TurnSummaryRecord['route']
  if (value.route !== undefined) {
    if (!isRecord(value.route) || typeof value.route.provider !== 'string' || value.route.provider.length === 0
      || typeof value.route.model !== 'string' || value.route.model.length === 0) return undefined
    route = { provider: value.route.provider, model: value.route.model }
  }
  return {
    schemaVersion: 1,
    turnStartSeq: value.turnStartSeq,
    turnEndSeq: value.turnEndSeq,
    summaryMarkdown: value.summaryMarkdown,
    contentHash: value.contentHash,
    selfSummaryTokens: value.selfSummaryTokens,
    nonBodyTokens: value.nonBodyTokens,
    ...(usage === undefined ? {} : { usage }),
    ...(value.durationMs === undefined ? {} : { durationMs: value.durationMs }),
    ...(route === undefined ? {} : { route }),
  }
}

export function turnKey(startSeq: number, endSeq: number): string {
  return String(startSeq) + ':' + String(endSeq)
}

/** Latest valid persisted LOD1 brick per turn range, preserving log order on ties. */
export function restoredLod1Bricks(
  events: readonly SessionEvent[],
  scope?: ArchiveFileScope,
): Lod1BrickRecord[] {
  const byKey = new Map<string, Lod1BrickRecord>()
  for (const event of events) {
    if (event === undefined) continue
    const record = pluginRecordOf(event)
    if (record?.type !== LOD1_BRICK_RECORD_TYPE) continue
    const parsed = parseLod1BrickRecord(record.data, scope)
    if (parsed === undefined) continue
    byKey.set(turnKey(parsed.turnStartSeq, parsed.turnEndSeq), parsed)
  }
  return [...byKey.values()].sort((a, b) => a.turnStartSeq - b.turnStartSeq || a.turnEndSeq - b.turnEndSeq)
}

/** Latest valid persisted turn-summary sidecar per turn range. */
export function restoredTurnSummaries(events: readonly SessionEvent[]): Map<string, TurnSummaryRecord> {
  const byKey = new Map<string, TurnSummaryRecord>()
  for (const event of events) {
    if (event === undefined) continue
    const record = pluginRecordOf(event)
    if (record?.type !== TURN_SUMMARY_RECORD_TYPE) continue
    const parsed = parseTurnSummaryRecord(record.data)
    if (parsed === undefined) continue
    byKey.set(turnKey(parsed.turnStartSeq, parsed.turnEndSeq), parsed)
  }
  return byKey
}

export function segmentKey(turnStartSeq: number, segmentStartSeq: number, segmentEndSeq: number): string {
  return String(turnStartSeq) + ':' + String(segmentStartSeq) + ':' + String(segmentEndSeq)
}

/** Validate one untrusted persisted intra-turn segment brick sidecar. */
export function parseTurnSegmentRecord(value: unknown, scope?: ArchiveFileScope): TurnSegmentRecord | undefined {
  if (!isRecord(value) || value.schemaVersion !== 1) return undefined
  if (!nonNegativeInteger(value.turnStartSeq) || !nonNegativeInteger(value.boundarySeq)
    || !nonNegativeInteger(value.segmentStartSeq) || !nonNegativeInteger(value.segmentEndSeq)
    || !nonNegativeInteger(value.coveredMinSeq) || !nonNegativeInteger(value.coveredMaxSeq)) return undefined
  if (value.turnStartSeq > value.segmentStartSeq || value.segmentStartSeq > value.segmentEndSeq) return undefined
  if (value.coveredMinSeq > value.coveredMaxSeq || value.boundarySeq < value.segmentEndSeq) return undefined
  if (value.coveredMinSeq < value.segmentStartSeq || value.coveredMaxSeq > value.segmentEndSeq) return undefined
  if (value.surfaceStartSeq !== undefined && !nonNegativeInteger(value.surfaceStartSeq)) return undefined
  if (value.surfaceEndSeq !== undefined && !nonNegativeInteger(value.surfaceEndSeq)) return undefined
  if (value.previousSegmentEndSeq !== undefined && !nonNegativeInteger(value.previousSegmentEndSeq)) return undefined
  const surfaceStartSeq = value.surfaceStartSeq === undefined ? value.segmentStartSeq : value.surfaceStartSeq
  const surfaceEndSeq = value.surfaceEndSeq === undefined ? value.segmentEndSeq : value.surfaceEndSeq
  if (surfaceStartSeq > surfaceEndSeq || surfaceStartSeq < value.segmentStartSeq || surfaceEndSeq > value.segmentEndSeq) return undefined
  if (value.previousSegmentEndSeq !== undefined && value.previousSegmentEndSeq >= value.segmentStartSeq) return undefined
  if (value.segmentId !== undefined
    && (typeof value.segmentId !== 'string' || value.segmentId.trim().length === 0)) return undefined
  if (value.status !== 'pending' && value.status !== 'ready' && value.status !== 'failed') return undefined
  if (typeof value.text !== 'string' || value.text.trim().length === 0) return undefined
  if (typeof value.contentHash !== 'string' || value.contentHash !== sha256Text(value.text)) return undefined
  if (!finiteNonNegative(value.mechanicalCardTokens) || !finiteNonNegative(value.cardTokens)
    || !finiteNonNegative(value.rawTokens) || !finiteNonNegative(value.nonBodyTokens)) return undefined
  if (value.cardTokens !== estimateTokens(value.text)) return undefined
  if (typeof value.configHash !== 'string' || value.configHash.length === 0) return undefined
  if (!Array.isArray(value.sourceSpans) || value.sourceSpans.length === 0) return undefined
  const spans: [number, number][] = []
  for (const raw of value.sourceSpans) {
    if (!Array.isArray(raw) || raw.length !== 2) return undefined
    if (!nonNegativeInteger(raw[0]) || !nonNegativeInteger(raw[1]) || raw[0] > raw[1]) return undefined
    spans.push([raw[0], raw[1]])
  }
  let summaryMarkdown: string | undefined
  let summaryHash: string | undefined
  let selfSummaryTokens: number | undefined
  if (value.summaryMarkdown !== undefined || value.summaryHash !== undefined || value.selfSummaryTokens !== undefined) {
    if (typeof value.summaryMarkdown !== 'string' || value.summaryMarkdown.trim().length === 0) return undefined
    if (typeof value.summaryHash !== 'string' || value.summaryHash !== sha256Text(value.summaryMarkdown)) return undefined
    if (!finiteNonNegative(value.selfSummaryTokens)
      || value.selfSummaryTokens !== estimateTokens(value.summaryMarkdown)) return undefined
    summaryMarkdown = value.summaryMarkdown
    summaryHash = value.summaryHash
    selfSummaryTokens = value.selfSummaryTokens
  }
  if (value.status === 'ready' && summaryMarkdown === undefined) return undefined
  let usage: TurnSummaryUsageRecord | undefined
  if (value.usage !== undefined) {
    usage = validUsage(value.usage)
    if (usage === undefined) return undefined
  }
  if (value.durationMs !== undefined && !finiteNonNegative(value.durationMs)) return undefined
  let route: TurnSegmentRecord['route']
  if (value.route !== undefined) {
    if (!isRecord(value.route) || typeof value.route.provider !== 'string' || value.route.provider.length === 0
      || typeof value.route.model !== 'string' || value.route.model.length === 0) return undefined
    route = { provider: value.route.provider, model: value.route.model }
  }
  if (value.cardId !== undefined && normalizeCardId(value.cardId) === undefined) return undefined
  const cardId = normalizeCardId(value.cardId)
  return {
    schemaVersion: 1,
    turnStartSeq: value.turnStartSeq,
    ...(value.segmentId === undefined ? {} : { segmentId: value.segmentId.trim() }),
    boundarySeq: value.boundarySeq,
    segmentStartSeq: value.segmentStartSeq,
    segmentEndSeq: value.segmentEndSeq,
    surfaceStartSeq,
    surfaceEndSeq,
    ...(value.previousSegmentEndSeq === undefined ? {} : { previousSegmentEndSeq: value.previousSegmentEndSeq }),
    coveredMinSeq: value.coveredMinSeq,
    coveredMaxSeq: value.coveredMaxSeq,
    text: value.text,
    contentHash: value.contentHash,
    mechanicalCardTokens: value.mechanicalCardTokens,
    cardTokens: value.cardTokens,
    rawTokens: value.rawTokens,
    nonBodyTokens: value.nonBodyTokens,
    status: value.status as TurnSummaryStatus,
    ...(summaryMarkdown === undefined ? {} : { summaryMarkdown, summaryHash, selfSummaryTokens }),
    sourceSpans: normalizeSourceSpans(spans).map(span => [span[0], span[1]] as [number, number]),
    configHash: value.configHash,
    ...(cardId === undefined ? {} : { cardId }),
    mediaRefs: normalizeMediaRefs(value.mediaRefs),
    skills: normalizeSkillRefs(value.skills),
    files: normalizeFileRefs(value.files, scope),
    ...(usage === undefined ? {} : { usage }),
    ...(value.durationMs === undefined ? {} : { durationMs: value.durationMs }),
    ...(route === undefined ? {} : { route }),
  }
}

/** Latest valid persisted segment record per (turn, segment range), in log order. */
export function restoredTurnSegments(
  events: readonly SessionEvent[],
  scope?: ArchiveFileScope,
): TurnSegmentRecord[] {
  const byKey = new Map<string, TurnSegmentRecord>()
  for (const event of events) {
    if (event === undefined) continue
    const record = pluginRecordOf(event)
    if (record?.type !== TURN_SEGMENT_RECORD_TYPE) continue
    const parsed = parseTurnSegmentRecord(record.data, scope)
    if (parsed === undefined) continue
    byKey.set(segmentKey(parsed.turnStartSeq, parsed.segmentStartSeq, parsed.segmentEndSeq), parsed)
  }
  return [...byKey.values()].sort((a, b) =>
    a.turnStartSeq - b.turnStartSeq
    || a.segmentStartSeq - b.segmentStartSeq
    || a.segmentEndSeq - b.segmentEndSeq)
}

export interface TurnSummaryEntry {
  readonly eventSeq: number
  readonly record: TurnSummaryRecord
}

/** Every valid persisted turn-summary sidecar in log order (latest per exact range wins on ties). */
export function restoredTurnSummaryEntries(events: readonly SessionEvent[]): TurnSummaryEntry[] {
  const entries: TurnSummaryEntry[] = []
  for (const event of events) {
    if (event === undefined) continue
    const record = pluginRecordOf(event)
    if (record?.type !== TURN_SUMMARY_RECORD_TYPE) continue
    const parsed = parseTurnSummaryRecord(record.data)
    if (parsed === undefined) continue
    entries.push({ eventSeq: Number(event.seq), record: parsed })
  }
  return entries
}

function rangeOverlapLength(aStart: number, aEnd: number, bStart: number, bEnd: number): number {
  const start = Math.max(aStart, bStart)
  const end = Math.min(aEnd, bEnd)
  return end >= start ? end - start + 1 : 0
}

/**
 * Select the best turn-summary sidecar for a frozen card range by interval
 * containment OR intersection. Late summaries routinely carry a wider or
 * shifted turn range than the card's coveredMin/coveredMax, so exact turnKey
 * equality is intentionally never required here.
 */
export function selectTurnSummaryForRange(
  entries: readonly TurnSummaryEntry[],
  coveredMinSeq: number,
  coveredMaxSeq: number,
  sourceSpans: readonly (readonly [number, number])[] = [],
): TurnSummaryEntry | undefined {
  const min = Math.min(coveredMinSeq, coveredMaxSeq)
  const max = Math.max(coveredMinSeq, coveredMaxSeq)
  let best: TurnSummaryEntry | undefined
  let bestScore = -1
  let bestOverlap = -1
  let bestSpanLength = Number.POSITIVE_INFINITY
  for (const entry of entries) {
    const start = entry.record.turnStartSeq
    const end = entry.record.turnEndSeq
    let score = 0
    if (start === min && end === max) score = 4
    else if (start <= min && end >= max) score = 3
    else if (start >= min && end <= max) score = 2
    else if (start <= max && end >= min) score = 1
    let overlap = rangeOverlapLength(start, end, min, max)
    for (const span of sourceSpans) {
      if (!Array.isArray(span) || span.length < 2) continue
      const spanStart = Number(span[0])
      const spanEnd = Number(span[1])
      if (!Number.isFinite(spanStart) || !Number.isFinite(spanEnd)) continue
      const spanOverlap = rangeOverlapLength(start, end, Math.min(spanStart, spanEnd), Math.max(spanStart, spanEnd))
      if (spanOverlap > 0) {
        score = Math.max(score, 1)
        overlap = Math.max(overlap, spanOverlap)
      }
    }
    if (score === 0) continue
    const spanLength = end - start
    const tieWins = score === 3
      ? spanLength <= bestSpanLength
      : overlap >= bestOverlap
    if (score > bestScore || (score === bestScore && tieWins)) {
      best = entry
      bestScore = score
      bestOverlap = overlap
      bestSpanLength = spanLength
    }
  }
  return best
}

/** Merge a brick with an optional matching ready summary into an effective card view. */
export function buildLod1BrickView(
  record: Lod1BrickRecord,
  summary?: TurnSummaryRecord,
): Lod1BrickView {
  if (record.summaryEmbedded === true) {
    return {
      record,
      status: record.turnSummaryStatus,
      ...(summary !== undefined
        && summary.turnStartSeq === record.turnStartSeq
        && summary.turnEndSeq === record.turnEndSeq
        ? { summaryMarkdown: summary.summaryMarkdown }
        : {}),
      effectiveText: record.text,
      effectiveCardTokens: estimateTokens(record.text),
      hasTurnSummary: true,
    }
  }
  if (summary !== undefined
    && summary.turnStartSeq === record.turnStartSeq
    && summary.turnEndSeq === record.turnEndSeq) {
    const effectiveText = attachTurnSummaryToLod1Text(
      record.text,
      record.turnStartSeq,
      record.turnEndSeq,
      summary.summaryMarkdown,
    )
    return {
      record,
      status: 'ready',
      summaryMarkdown: summary.summaryMarkdown,
      effectiveText,
      effectiveCardTokens: estimateTokens(effectiveText),
      hasTurnSummary: true,
    }
  }
  return {
    record,
    status: record.turnSummaryStatus,
    effectiveText: record.text,
    effectiveCardTokens: estimateTokens(record.text),
    hasTurnSummary: false,
  }
}
