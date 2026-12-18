/**
 * Deterministic LOD1 renderer. One call produces the frozen card bytes and the
 * source metadata that will live atomically on the replacement user/message.
 */

import type { SessionEvent } from '@deepseek-ai/dsh-session'
import type {
  LodFileRef,
  LodFoldSource,
  LodMediaRef,
  LodOwnSource,
  LodSegmentSource,
  LodSkillRef,
} from '../types.js'
import { eventsForRenderSpans, ownFoldSourceOf, type FoldSpanPlan } from './spans.js'
import { buildTranscript, type TranscriptBuild } from './transcript.js'
import { estimateTokens } from './tokens.js'
import {
  attachTurnSummaryToLod1Text,
  buildLod1BrickView,
  restoredLod1Bricks,
  restoredTurnSummaryEntries,
  restoredTurnSummaries,
  turnKey,
  validateTurnSummaryMarkdown,
} from './turn-summary.js'
import { readTemplate, renderTemplate } from './text-templates.js'
import { buildMediaRegistry, nextCardId, normalizeCardId } from './card-meta.js'
import { collectLod1Anchors } from './lod2.js'

const LOD1_CARD_TEMPLATE = readTemplate('formats/lod1-card.txt')
const LOD1_SEGMENT_TEMPLATE = readTemplate('formats/lod1-segment-card.txt')

export interface Lod1RenderInput {
  readonly events: readonly SessionEvent[]
  readonly plan: FoldSpanPlan
  readonly configHash: string
  /** Optional ready hot-prefix self-summary attached deterministically inside this card. */
  readonly turnSummaryMarkdown?: string
  /**
   * Stable short id. Production bricks receive their natural turn-bound id at
   * birth (see turn-index and turn-summarizer). `null` remains for legacy test
   * fixtures and throwaway token measurements only. Omitted callers still get
   * the legacy next-free id convenience.
   */
  readonly cardId?: string | null
  /** Present only for an intra-turn Segment_A/B... brick. */
  readonly stage?: 'in-turn-segment'
  /** Internal label for an intra-turn segment (required when `stage` is set). */
  readonly segmentId?: string
  /** Turn that produced an intra-turn segment (stored for commit-time validation). */
  readonly turnStartSeq?: number
  readonly turnEndSeq?: number
  /** Session cwd used to canonicalize archive file refs; defaults to process cwd. */
  readonly cwd?: string
  /** Explicit workspace root; takes precedence over `cwd` when present. */
  readonly workspaceRoot?: string
  /** Additional temp roots excluded from archive file metadata. */
  readonly tempRoots?: readonly string[]
}

export interface Lod1RenderResult {
  readonly text: string
  readonly source: LodOwnSource
  readonly transcript: TranscriptBuild
}

/** Header placeholder stored in background bricks until surface commit. */
export const UNASSIGNED_LOD1_CARD_ID = '未分配' as const

/**
 * Stamp the final monotonic L1 id into an unnumbered (or legacy-numbered)
 * mechanical brick at commit time. Only the first Markdown header line changes.
 */
export function withLod1CardId(text: string, rawCardId: string): string {
  const cardId = normalizeCardId(rawCardId)
  if (cardId === undefined) throw new RangeError('withLod1CardId: cardId must match L1-{n}')
  const match = /^LOD1级归档，id：[^\r\n]*/.exec(text)
  if (match === null) throw new RangeError('withLod1CardId: LOD1 card has no archive id header')
  return 'LOD1级归档，id：' + cardId + text.slice(match[0].length)
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function blockRawText(block: unknown): string {
  if (!isRecord(block)) return ''
  const type = block.type
  if ((type === 'text' || type === 'reasoning') && typeof block.text === 'string') return block.text
  if (type === 'image') {
    const attachment = isRecord(block.attachment) ? block.attachment : {}
    return '[image attachmentId=' + String(attachment.attachmentId ?? '?') + ' mime=' + String(attachment.mediaType ?? '?') + ']'
  }
  if (type === 'file') {
    const attachment = isRecord(block.attachment) ? block.attachment : {}
    return '[file attachmentId=' + String(attachment.attachmentId ?? '?') + ']'
  }
  if (type === 'tool-call') return 'tool_call ' + String(block.name ?? '') + ' ' + String(block.arguments ?? '')
  if (type === 'tool-addition' || type === 'tool-removal') return String(type) + ' ' + String(block.toolName ?? '')
  return JSON.stringify(block)
}

function contentRawText(blocks: readonly unknown[]): string {
  return blocks.map(blockRawText).join('\n')
}

/** Full raw text contribution of one event, including reasoning and tool args/output. */
export function rawEventText(event: SessionEvent): string {
  const data = event.data as unknown
  const type = (event as unknown as { type: string }).type
  if (type === 'tool/call') {
    const call = isRecord(data) ? data : {}
    return String(call.name ?? '') + '\n' + String(call.arguments ?? '')
  }
  if (type === 'tool/ptc-dispatch-start') {
    const call = isRecord(data) ? data : {}
    const args = typeof call.arguments === 'string' ? call.arguments : JSON.stringify(call.arguments ?? '')
    return String(call.name ?? 'tool') + '\n' + args
  }
  if (type === 'tool/ptc-dispatch') {
    if (isRecord(data) && Array.isArray(data.content)) return contentRawText(data.content)
    return ''
  }
  if (type === 'user/message') {
    return isRecord(data) && Array.isArray(data.content) ? contentRawText(data.content) : ''
  }
  if (type === 'assistant/message' || type === 'system/message' || type === 'developer/message' || type === 'tool/result') {
    if (isRecord(data) && isRecord(data.message) && Array.isArray(data.message.content)) {
      return contentRawText(data.message.content)
    }
    return ''
  }
  return JSON.stringify(data) ?? ''
}

export function rawTokensForEvents(events: readonly SessionEvent[]): number {
  // Only model-visible surface events contribute to the context this LOD1
  // replaces. request/header (tool schemas), assistant/attempt (raw streams),
  // turn/step/plugin records are log-only and must not inflate savings.
  const assistantCallIds = new Set<string>()
  for (const event of events) {
    if (event.type !== 'assistant/message') continue
    const data = event.data as unknown
    if (!isRecord(data) || !isRecord(data.message) || !Array.isArray(data.message.content)) continue
    for (const block of data.message.content) {
      if (isRecord(block) && block.type === 'tool-call' && typeof block.id === 'string') assistantCallIds.add(block.id)
    }
  }
  let tokens = 0
  for (const event of events) {
    const type = (event as unknown as { type: string }).type
    if (type === 'user/message' || type === 'assistant/message' || type === 'tool/result'
      || type === 'developer/message' || type === 'system/message') {
      tokens += estimateTokens(rawEventText(event))
    } else if (type === 'tool/ptc-dispatch-start' || type === 'tool/ptc-dispatch') {
      // PTC inner dispatches are log-only relative to the surface, but their
      // arguments and produced content are real non-body context cost.
      tokens += estimateTokens(rawEventText(event))
    } else if (type === 'tool/call') {
      // Normally the same arguments already live in the assistant tool-call
      // block. Count the non-surface tool/call only when that block is absent.
      const data = event.data as unknown
      const callId = isRecord(data) && typeof data.callId === 'string' ? data.callId : undefined
      if (callId === undefined || !assistantCallIds.has(callId)) tokens += estimateTokens(rawEventText(event))
    }
  }
  return tokens
}

/** Escape boundary-looking tags inside user content so only the wrapper closes the card. */
export function escapeLodMarkers(text: string): string {
  return text.replace(/<(\/?)(lod[1-9]\d*)([^>]*)>/gi, '&lt;$1$2$3&gt;')
}

/** Minimum exact old-archive bytes that qualify for lossless reference dedupe. */
export const EMBEDDED_ARCHIVE_DEDUPE_MIN_CHARS = 800

interface ArchivedTextCorpusEntry {
  readonly text: string
  readonly placeholder: string
}

function minMaxOfSpans(spans: readonly (readonly [number, number])[], fallbackStart: number, fallbackEnd: number): [number, number] {
  let min = Number.POSITIVE_INFINITY
  let max = Number.NEGATIVE_INFINITY
  for (const span of spans) {
    if (!Array.isArray(span) || span.length < 2) continue
    const start = Number(span[0])
    const end = Number(span[1])
    if (!Number.isFinite(start) || !Number.isFinite(end)) continue
    min = Math.min(min, Math.min(start, end))
    max = Math.max(max, Math.max(start, end))
  }
  return Number.isFinite(min) && Number.isFinite(max) ? [min, max] : [fallbackStart, fallbackEnd]
}

function archivePlaceholder(range: [number, number], locator: string): string {
  return '（此处引用了已归档记录 [seq ' + String(range[0]) + '-' + String(range[1])
    + ']，已去重省略；需查看引用原文可用 ' + locator + '）'
}

/**
 * Build a corpus only from records strictly older than the rendered turn.
 * Ordinary prose and external documents are never compared fuzzily: only an
 * exact, long (>=800 chars) paste of a known own archive/summary is replaced.
 */
function priorArchiveCorpus(events: readonly SessionEvent[], beforeSeq: number): ArchivedTextCorpusEntry[] {
  const prefix = events.filter(event => Number(event.seq) < beforeSeq)
  const summaries = restoredTurnSummaries(prefix)
  const byText = new Map<string, ArchivedTextCorpusEntry>()
  const add = (text: string, range: [number, number], locator: string): void => {
    if (text.length < EMBEDDED_ARCHIVE_DEDUPE_MIN_CHARS) return
    if (byText.has(text)) return
    byText.set(text, { text, placeholder: archivePlaceholder(range, locator) })
  }
  for (const event of prefix) {
    const source = ownFoldSourceOf(event)
    if (source === undefined || source.kind === 'ctxlod-segment') continue
    const range: [number, number] = [source.coveredMinSeq, source.coveredMaxSeq]
    const locator = source.cardId !== undefined
      ? 'ctx_recall(id="' + source.cardId + '")'
      : 'ctx_recall(seq="' + String(event.seq) + '")'
    add(rawEventText(event), range, locator)
  }
  for (const record of restoredLod1Bricks(prefix)) {
    const range = minMaxOfSpans(record.sourceSpans, record.turnStartSeq, record.turnEndSeq)
    const locator = 'ctx_recall(id="brick:' + String(record.turnStartSeq) + '-' + String(record.turnEndSeq) + '")'
    add(record.text, range, locator)
    const view = buildLod1BrickView(record, summaries.get(turnKey(record.turnStartSeq, record.turnEndSeq)))
    add(view.effectiveText, range, locator)
  }
  for (const entry of restoredTurnSummaryEntries(prefix)) {
    add(entry.record.summaryMarkdown, [entry.record.turnStartSeq, entry.record.turnEndSeq], 'ctx_recall(seq="' + String(entry.eventSeq) + '")')
  }
  return [...byText.values()].sort((a, b) => b.text.length - a.text.length)
}

/** Replace exact long pastes of older own archives with a tiny retrieval reference. */
export function dedupeEmbeddedArchiveText(body: string, events: readonly SessionEvent[], beforeSeq: number): string {
  let out = body
  for (const entry of priorArchiveCorpus(events, beforeSeq)) {
    if (out.includes(entry.text)) out = out.split(entry.text).join(entry.placeholder)
  }
  return out
}

/** Quote boundary-looking lines inside message bodies so only the wrapper is a top-level card. */
export function escapeNestedArchiveBoundaries(body: string): string {
  return body.split('\n').map(line => {
    if (/^\s*>/.test(line)) return line
    if (/^\s*LOD\d+级(?:阶段)?归档，id：/.test(line)) return '> ' + line
    if (/^\s*---\s*$/.test(line)) return '> ' + line
    return line
  }).join('\n')
}

export function renderLod1Card(input: Lod1RenderInput): Lod1RenderResult {
  const selected = eventsForRenderSpans(input.events, input.plan.renderSpans)
    // Dense raw spans can numerically step over an own interim-segment event
    // appended later in the same open turn. Own archives are never raw text.
    .filter(event => ownFoldSourceOf(event) === undefined)
  const stage = input.stage === 'in-turn-segment'
  let segmentId: string | undefined
  let cardId: string | undefined
  if (stage) {
    segmentId = typeof input.segmentId === 'string' ? input.segmentId.trim() : ''
    if (segmentId.length === 0) throw new RangeError('renderLod1Card: an intra-turn segment requires a segmentId')
  } else if (input.cardId === undefined) {
    cardId = nextCardId(input.events, 1)
  } else if (input.cardId !== null) {
    cardId = normalizeCardId(input.cardId)
    if (cardId === undefined) throw new RangeError('renderLod1Card: cardId must match L1-{n}')
  }
  const registry = buildMediaRegistry(input.events)
  const transcript = buildTranscript(selected, { mediaRegistry: registry })
  const range = String(input.plan.coveredMinSeq) + '-' + String(input.plan.coveredMaxSeq)
  let body = transcript.lines.length > 0 ? transcript.lines.join('\n') : ''
  if (body.length > 0) {
    const beforeSeq = selected.length > 0 ? Number(selected[0]!.seq) : Number.POSITIVE_INFINITY
    body = dedupeEmbeddedArchiveText(body, input.events, beforeSeq)
    body = escapeNestedArchiveBoundaries(body)
    body = escapeLodMarkers(body)
  }
  const mechanicalText = renderTemplate(
    stage ? LOD1_SEGMENT_TEMPLATE : LOD1_CARD_TEMPLATE,
    {
      cardId: stage ? (segmentId as string) : (cardId ?? UNASSIGNED_LOD1_CARD_ID),
      seqRange: range,
      body,
    },
    stage ? 'formats/lod1-segment-card.txt' : 'formats/lod1-card.txt',
  )
  let text = mechanicalText
  let hasTurnSummary = false
  if (input.turnSummaryMarkdown !== undefined) {
    const markdown = validateTurnSummaryMarkdown(input.turnSummaryMarkdown)
    if (markdown === undefined) throw new RangeError('renderLod1Card: turnSummaryMarkdown must contain visible Markdown')
    text = attachTurnSummaryToLod1Text(
      mechanicalText,
      input.plan.coveredMinSeq,
      input.plan.coveredMaxSeq,
      markdown,
    )
    hasTurnSummary = true
  }
  const rawTokens = rawTokensForEvents(selected)
  const anchors = collectLod1Anchors(input.events, input.plan.sourceSpans, input)
  const mediaRefs: LodMediaRef[] = []
  for (const image of anchors.images) {
    const ref = registry.byAttachment.get(image.attachmentId)
    if (ref !== undefined) mediaRefs.push({ ...ref })
  }
  const skills: LodSkillRef[] = anchors.skills.map(skill => ({ seq: skill.seq, name: skill.name }))
  const files: LodFileRef[] = anchors.files.map(file => ({ seq: file.seq, path: file.path }))
  const summary = stage
    ? 'ctxlod LOD1 interim segment ' + (segmentId as string) + ' seq ' + range
    : 'ctxlod LOD1 archive ' + (cardId ?? UNASSIGNED_LOD1_CARD_ID) + ' seq ' + range
  if (stage) {
    const source: LodSegmentSource = {
      kind: 'ctxlod-segment',
      form: 'notice',
      summary,
      schemaVersion: 1,
      configHash: input.configHash,
      segmentId: segmentId as string,
      level: 1,
      stage: 'in-turn-segment',
      ...(input.turnStartSeq === undefined ? {} : { turnStartSeq: input.turnStartSeq }),
      ...(input.turnEndSeq === undefined ? {} : { turnEndSeq: input.turnEndSeq }),
      coveredMinSeq: input.plan.coveredMinSeq,
      coveredMaxSeq: input.plan.coveredMaxSeq,
      sourceSpans: input.plan.sourceSpans.map(([start, end]) => [start, end] as [number, number]),
      mediaRefs,
      skills,
      files,
      rawTokens,
      cardTokens: estimateTokens(text),
      nodeCount: input.plan.nodeCount,
      ...(hasTurnSummary ? { hasTurnSummary: true } : {}),
    }
    return { text, source, transcript }
  }
  const source: LodFoldSource = {
    kind: 'ctxlod-lod1',
    form: 'notice',
    summary,
    schemaVersion: 1,
    configHash: input.configHash,
    ...(cardId === undefined ? {} : { cardId }),
    level: 1,
    coveredMinSeq: input.plan.coveredMinSeq,
    coveredMaxSeq: input.plan.coveredMaxSeq,
    sourceSpans: input.plan.sourceSpans.map(([start, end]) => [start, end] as [number, number]),
    childCardIds: [],
    descendantRanges: [],
    mediaRefs,
    skills,
    files,
    rawTokens,
    cardTokens: estimateTokens(text),
    nodeCount: input.plan.nodeCount,
    ...(hasTurnSummary ? { hasTurnSummary: true } : {}),
  }
  return { text, source, transcript }
}
