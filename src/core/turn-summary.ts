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
import { stripSubagentSettlement } from './transcript.js'
import { parseToolArgs } from './tools-anchor.js'
import { readTemplate, renderTemplate } from './text-templates.js'

export const DEFAULT_NON_BODY_SUMMARY_THRESHOLD = 50_000

export const TURN_SUMMARY_PROMPT = readTemplate('prompts/turn-summary.md')

/** Mid-turn Segment_A/B... prompt: continuing work, not a finished turn. */
export const SEGMENT_SUMMARY_PROMPT = readTemplate('prompts/segment-summary.md')

const INCREMENTAL_TAIL_SUFFIX_TEMPLATE = readTemplate('prompts/incremental-tail-suffix.md')
const TURN_SUMMARY_ATTACH_TEMPLATE = readTemplate('formats/turn-summary.txt')

/** Prompt for branch-B incremental tail closure: only steps after segmentEndSeq. */
export function buildIncrementalTurnSummaryPrompt(segmentEndSeq: number, turnEndSeq: number): string {
  return TURN_SUMMARY_PROMPT + '\n\n' + renderTemplate(
    INCREMENTAL_TAIL_SUFFIX_TEMPLATE,
    { segmentEndSeq, turnEndSeq },
    'prompts/incremental-tail-suffix.md',
  )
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
 * Deterministic non-body token measurement for one closed turn. PTC internal
 * dispatches contribute their arguments and returned content just like direct
 * tool calls/results.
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
  let otherTokens = 0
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
      addMetrics(metrics)
      if (kind === 'subagent-settled') {
        const fallback = isRecord(source) && typeof source.senderSessionId === 'string'
          ? source.senderSessionId
          : 'subagent'
        subagentRoundTripTokens += estimateTokens(stripSubagentSettlement(userBlocks(event), fallback).text)
        counts.subagentInboundMessages += 1
      } else if (kind === undefined || kind === 'user') {
        userTextTokens += metrics.textTokens
        counts.userMessages += 1
      } else {
        otherTokens += metrics.textTokens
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
      const data = (event as unknown as { data: unknown }).data
      const blocks = isRecord(data) && Array.isArray(data.content) ? data.content : []
      const metrics = blockMetrics(blocks)
      toolResultTokens += metrics.textTokens
      addMetrics(metrics)
      counts.toolResultEvents += 1
      counts.ptcDispatches += 1
      continue
    }
    if (event.type === 'system/message' || event.type === 'developer/message') {
      const metrics = blockMetrics(nestedMessageBlocks(event))
      otherTokens += metrics.textTokens
      addMetrics(metrics)
      continue
    }
    const eventType = event.type as string
    if (eventType === 'tool/call' || eventType === 'tool/ptc-dispatch-start') {
      const data = (event as unknown as { data: unknown }).data
      if (!isRecord(data)) continue
      counts.toolCallEvents += 1
      if (eventType === 'tool/ptc-dispatch-start') {
        counts.ptcDispatchStarts += 1
      }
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
    + reasoningTokens + toolCallTokens + toolResultTokens + otherTokens
  const nonBodyTokens = subagentRoundTripTokens + reasoningTokens + toolCallTokens + toolResultTokens + otherTokens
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
  return text
    .replace(/<(\/?)(lod[1-9]\d*)([^>]*)>/gi, '&lt;$1$2$3&gt;')
    .replace(/<(\/?)(turn-summary)([^>]*)>/gi, '&lt;$1$2$3&gt;')
}

/**
 * Deterministically attach a summary to an already rendered mechanical LOD1
 * card. The original card bytes before the inserted section stay unchanged.
 */
export function attachTurnSummaryToLod1Text(
  cardText: string,
  startSeq: number,
  endSeq: number,
  markdown: string,
): string {
  const closing = '\n</lod1>'
  if (!cardText.endsWith(closing)) throw new Error('LOD1 card text has no closing </lod1> line')
  const summary = escapeTurnSummaryText(markdown)
  const wrapped = renderTemplate(
    TURN_SUMMARY_ATTACH_TEMPLATE,
    { startSeq, endSeq, markdown: summary },
    'formats/turn-summary.txt',
  )
  return cardText.slice(0, -closing.length)
    + '\n'
    + wrapped
    + '\n</lod1>'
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
export function parseLod1BrickRecord(value: unknown): Lod1BrickRecord | undefined {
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
export function restoredLod1Bricks(events: readonly SessionEvent[]): Lod1BrickRecord[] {
  const byKey = new Map<string, Lod1BrickRecord>()
  for (const event of events) {
    if (event === undefined) continue
    const record = pluginRecordOf(event)
    if (record?.type !== LOD1_BRICK_RECORD_TYPE) continue
    const parsed = parseLod1BrickRecord(record.data)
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
export function parseTurnSegmentRecord(value: unknown): TurnSegmentRecord | undefined {
  if (!isRecord(value) || value.schemaVersion !== 1) return undefined
  if (!nonNegativeInteger(value.turnStartSeq) || !nonNegativeInteger(value.boundarySeq)
    || !nonNegativeInteger(value.segmentStartSeq) || !nonNegativeInteger(value.segmentEndSeq)
    || !nonNegativeInteger(value.coveredMinSeq) || !nonNegativeInteger(value.coveredMaxSeq)) return undefined
  if (value.turnStartSeq > value.segmentStartSeq || value.segmentStartSeq > value.segmentEndSeq) return undefined
  if (value.coveredMinSeq > value.coveredMaxSeq || value.boundarySeq < value.segmentEndSeq) return undefined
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
  return {
    schemaVersion: 1,
    turnStartSeq: value.turnStartSeq,
    boundarySeq: value.boundarySeq,
    segmentStartSeq: value.segmentStartSeq,
    segmentEndSeq: value.segmentEndSeq,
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
    ...(usage === undefined ? {} : { usage }),
    ...(value.durationMs === undefined ? {} : { durationMs: value.durationMs }),
    ...(route === undefined ? {} : { route }),
  }
}

/** Latest valid persisted segment record per (turn, segment range), in log order. */
export function restoredTurnSegments(events: readonly SessionEvent[]): TurnSegmentRecord[] {
  const byKey = new Map<string, TurnSegmentRecord>()
  for (const event of events) {
    if (event === undefined) continue
    const record = pluginRecordOf(event)
    if (record?.type !== TURN_SEGMENT_RECORD_TYPE) continue
    const parsed = parseTurnSegmentRecord(record.data)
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