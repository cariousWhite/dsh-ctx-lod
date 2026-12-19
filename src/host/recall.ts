/**
 * ctx_recall: the lossless parachute. Reads raw append-only session events by
 * seq, pages every output under hard caps, pairs tool calls with results using
 * bounded window reads, and replays real image blocks.
 */

import { defineTool, ToolArgsError, ToolContextUnavailableError } from '@deepseek-ai/dsh-tools'
import type { ContentBlock } from '@deepseek-ai/dsh-llm'
import type { Session, SessionEvent, SessionLogOffset } from '@deepseek-ai/dsh-session'
import { pluginRecordOf } from '@deepseek-ai/dsh-session-store'
import {
  DEFAULT_SEQ_EVENTS,
  MAX_IMAGES,
  MAX_PAGE_CHARS,
  MAX_REQUESTED_SEQS,
  MAX_SEQ_EVENTS,
  PAIR_EXTENSION_CHUNK_EVENTS,
  PAIR_LOOKAHEAD_EVENTS,
  RECALL_INCLUDE_VALUES,
} from '../types.js'
import { lodLevelOfKind, lodNameForLevel } from '../types.js'
import { normalizeSourceSpans, ownFoldSourceOf } from '../core/spans.js'
import {
  buildLod1CardIdContext,
  indexTurns,
  lod1CardIdForTurn,
  type Lod1CardIdContext,
} from '../core/turn-index.js'
import { restoredLodArtifacts } from './baker.js'
import { withLod1CardId } from '../core/lod1.js'
import {
  buildMediaRegistry,
  imageBlocksOfEvent,
  normalizeCardId,
  normalizeMediaId,
  normalizeMediaRefs,
  normalizeFileRefs,
  type ArchiveFileScope,
} from '../core/card-meta.js'
import {
  buildLod1BrickView,
  parseTurnSummaryRecord,
  restoredLod1Bricks,
  restoredTurnSummaries,
  restoredTurnSummaryEntries,
  selectTurnSummaryForRange,
  turnKey,
  type TurnSummaryEntry,
} from '../core/turn-summary.js'
import { TURN_SUMMARY_RECORD_TYPE } from '../types.js'
import type {
  BackgroundBakeTask,
  FoldedInfo,
  Lod1BrickRecord,
  LodLevel,
  OrchestratorDiagnostics,
  RecallArchiveItem,
  RecallBatchPreview,
  RecallCardInfo,
  RecallArgs,
  RecallEventMeta,
  RecallImage,
  RecallImageMediaType,
  RecallInclude,
  RecallResult,
  TurnSummaryStatus,
} from '../types.js'
import { backgroundTasksOf } from './task-registry.js'
import { emptyRecallUsageLedger, type RecallUsageLedger } from './usage-ledger.js'
import { estimateTokens } from '../core/tokens.js'

const PAGE_HEADER = 'ctx_recall page\n'
/** Headroom reserved for the truthful truncation/cursor footer. */
const FOOTER_RESERVE = 1024
const IMAGE_MEDIA_TYPES: readonly RecallImageMediaType[] = ['image/png', 'image/jpeg', 'image/webp', 'image/gif']

type UnknownRecord = Record<string, unknown>

function isRecord(value: unknown): value is UnknownRecord {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function asOffset(n: number): SessionLogOffset {
  return n as unknown as SessionLogOffset
}

/** Parse "42", "40..45", "12,18", or combinations; validate, dedupe, sort. */
export function parseSeqSpec(spec: string, logLength?: number, maxExpanded = MAX_REQUESTED_SEQS): number[] {
  if (typeof spec !== 'string') throw new ToolArgsError(['seq must be a string'])
  const trimmed = spec.trim()
  if (trimmed.length === 0) throw new ToolArgsError(['seq must not be empty'])
  const unique = new Set<number>()
  for (const rawToken of trimmed.split(',')) {
    const token = rawToken.trim()
    if (token.length === 0) throw new ToolArgsError(['seq contains an empty list item'])
    const match = /^(\d+)(?:\.\.(\d+))?$/.exec(token)
    if (match === null) {
      throw new ToolArgsError(['seq item "' + token + '" must be a non-negative integer or an inclusive a..b range'])
    }
    const start = Number(match[1])
    const end = match[2] === undefined ? start : Number(match[2])
    if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end)) {
      throw new ToolArgsError(['seq item "' + token + '" exceeds safe integer bounds'])
    }
    if (start > end) {
      throw new ToolArgsError(['seq range "' + token + '" must be ascending (start <= end)'])
    }
    if (end - start + 1 > maxExpanded) {
      throw new ToolArgsError(['seq range "' + token + '" expands to more than ' + String(maxExpanded) + ' events; request a narrower range'])
    }
    for (let value = start; value <= end; value += 1) {
      unique.add(value)
      if (unique.size > maxExpanded) {
        throw new ToolArgsError(['seq expands to more than ' + String(maxExpanded) + ' unique events; request a narrower range'])
      }
    }
  }
  const seqs = [...unique].sort((a, b) => a - b)
  if (logLength !== undefined) {
    const upper = logLength - 1
    for (const seq of seqs) {
      if (seq >= logLength) {
        throw new ToolArgsError([
          'seq ' + String(seq) + ' is out of range: session has ' + String(logLength)
          + ' events (valid 0..' + String(upper) + ')',
        ])
      }
    }
  }
  return seqs
}

function resolveInclude(raw: unknown, single: boolean): Set<RecallInclude> {
  if (raw === undefined) {
    const defaults: RecallInclude[] = single
      ? [...RECALL_INCLUDE_VALUES]
      : RECALL_INCLUDE_VALUES.filter(value => value !== 'reasoning')
    return new Set(defaults)
  }
  if (!Array.isArray(raw)) throw new ToolArgsError(['include must be an array'])
  const result = new Set<RecallInclude>()
  for (const value of raw) {
    if (typeof value !== 'string' || !(RECALL_INCLUDE_VALUES as readonly string[]).includes(value)) {
      throw new ToolArgsError(['include contains unsupported value ' + JSON.stringify(value) + '; expected ' + RECALL_INCLUDE_VALUES.join(' | ')])
    }
    result.add(value as RecallInclude)
  }
  return result
}

function resolveLimit(raw: unknown): number {
  if (raw === undefined) return DEFAULT_SEQ_EVENTS
  if (typeof raw !== 'number' || !Number.isInteger(raw) || raw < 1 || raw > MAX_SEQ_EVENTS) {
    throw new ToolArgsError(['limit must be an integer from 1 through ' + String(MAX_SEQ_EVENTS)])
  }
  return raw
}

function resolveOffset(raw: unknown): number {
  if (raw === undefined) return 0
  if (typeof raw !== 'number' || !Number.isInteger(raw) || raw < 0) {
    throw new ToolArgsError(['offset must be a non-negative integer'])
  }
  return raw
}

function resolveGrep(raw: unknown): string | undefined {
  if (raw === undefined) return undefined
  if (typeof raw !== 'string' || raw.length === 0) {
    throw new ToolArgsError(['grep must be a non-empty literal string'])
  }
  if (raw.length > 64) {
    throw new ToolArgsError(['grep must be at most 64 characters long'])
  }
  return raw
}

interface FoldEntry {
  readonly seq: number
  readonly level: LodLevel
  readonly cardId?: string
  readonly stage?: 'in-turn-segment'
  readonly spans: readonly (readonly [number, number])[]
  readonly parentFoldSeqs: readonly number[]
}

interface FoldCache {
  generation: number
  folds: FoldEntry[]
  /** Append-only node seq -> own fold metadata or null. Probes survive replace generations. */
  probed: Map<number, FoldEntry | null>
  /** Append-only card seq -> direct parent card seqs (empty for LOD1). */
  parentsByFold: Map<number, readonly number[]>
}
const foldCoverageCache = new WeakMap<object, FoldCache>()

function normalizeSpans(raw: unknown): [number, number][] {
  if (!Array.isArray(raw)) return []
  const spans: [number, number][] = []
  for (const item of raw) {
    if (!Array.isArray(item) || item.length < 2) continue
    const start = item[0]
    const end = item[1]
    if (typeof start !== 'number' || typeof end !== 'number') continue
    if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end < start) continue
    spans.push([start, end])
  }
  return spans
}

function normalizeParentFoldSeqs(raw: unknown): number[] {
  if (!Array.isArray(raw)) return []
  const seqs: number[] = []
  const seen = new Set<number>()
  for (const value of raw) {
    if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0 || seen.has(value)) continue
    seen.add(value)
    seqs.push(value)
  }
  return seqs
}

function ancestorCardSeqs(seq: number, parents: ReadonlyMap<number, readonly number[]>): Set<number> {
  const result = new Set<number>()
  const stack = [...(parents.get(seq) ?? [])]
  while (stack.length > 0) {
    const parent = stack.pop() as number
    if (parent === seq || result.has(parent)) continue
    result.add(parent)
    stack.push(...(parents.get(parent) ?? []))
  }
  return result
}

/**
 * Build a fold coverage map by reading only the current surface nodes. Own
 * fold nodes expand their recorded sourceSpans and historical parent-card
 * chain; every foreign replace node is opaque and never expanded. Surface node
 * seq order is not assumed monotonic.
 */
export async function readFoldCoverage(
  session: Session,
  targets: readonly number[],
): Promise<Map<number, FoldedInfo>> {
  const generation = Number(session.surface.replaceGeneration)
  let cache = foldCoverageCache.get(session)
  if (cache === undefined) {
    cache = { generation: -1, folds: [], probed: new Map(), parentsByFold: new Map() }
    foldCoverageCache.set(session, cache)
  }
  if (generation === 0) {
    // No replace has ever happened, so no own fold node can exist. This is the
    // common case for fresh sessions and avoids touching any surface node.
    cache.generation = 0
    cache.folds = []
  } else if (cache.generation !== generation) {
    const nodes = [...session.surface.nodes]
    const nodeSeqs = [...new Set(nodes.map(Number))]
    const missing = nodeSeqs.filter(seq => !cache.probed.has(seq)).sort((a, b) => a - b)
    if (missing.length > 0) {
      // Node events are immutable and logs are append-only: a probed ordinary
      // node stays ordinary forever. Only never-seen nodes cost a read.
      const nodeEvents = await readEventRuns(session, missing)
      for (const seq of missing) {
        const nodeEvent = nodeEvents.get(seq) as SessionEvent
        let entry: FoldEntry | null = null
        if (nodeEvent.type === 'user/message') {
          const data = nodeEvent.data as unknown
          if (isRecord(data) && isRecord(data.source)) {
            const kind = data.source.kind
            const levelNumber = lodLevelOfKind(kind)
            const isSegment = kind === 'ctxlod-segment'
              || (levelNumber === 1 && data.source.stage === 'in-turn-segment')
            if (levelNumber !== undefined || isSegment) {
              const spans = normalizeSpans(data.source.sourceSpans)
              if (spans.length > 0) {
                entry = {
                  seq,
                  level: lodNameForLevel(levelNumber ?? 1),
                  ...(isSegment ? { stage: 'in-turn-segment' as const } : {}),
                  ...(normalizeCardId(data.source.cardId) === undefined ? {} : { cardId: normalizeCardId(data.source.cardId) }),
                  spans,
                  parentFoldSeqs: normalizeParentFoldSeqs(data.source.parentFoldSeqs),
                }
                cache.parentsByFold.set(seq, entry.parentFoldSeqs)
              }
            }
          }
        }
        cache.probed.set(seq, entry)
      }
    }
    const folds: FoldEntry[] = []
    for (let index = nodes.length - 1; index >= 0; index -= 1) {
      const entry = cache.probed.get(Number(nodes[index]))
      if (entry !== null && entry !== undefined) folds.push(entry)
    }
    cache.folds = folds
    cache.generation = generation
  }

  // A higher card's sourceSpans name raw ranges, not the seqs of the parent
  // cards it absorbed. Follow parentFoldSeqs so recalling a historical LOD1 or
  // LOD2 card reports the current surface fold that owns it.
  const pending = new Set<number>()
  for (const fold of cache.folds) {
    for (const parent of fold.parentFoldSeqs) {
      if (!cache.parentsByFold.has(parent)) pending.add(parent)
    }
  }
  const logLength = Number(session.seq)
  while (pending.size > 0) {
    const seqs = [...pending].filter(seq => seq < logLength).sort((a, b) => a - b)
    pending.clear()
    if (seqs.length === 0) break
    const parentEvents = await readEventRuns(session, seqs)
    for (const seq of seqs) {
      const source = ownFoldSourceOf(parentEvents.get(seq))
      const parents = source === undefined || source.kind === 'ctxlod-segment'
        ? []
        : normalizeParentFoldSeqs(source.parentFoldSeqs)
      cache.parentsByFold.set(seq, parents)
      for (const parent of parents) {
        if (parent < logLength && !cache.parentsByFold.has(parent)) pending.add(parent)
      }
    }
  }

  const ancestors = new Map<number, Set<number>>()
  for (const fold of cache.folds) {
    ancestors.set(fold.seq, ancestorCardSeqs(fold.seq, cache.parentsByFold))
  }
  const result = new Map<number, FoldedInfo>()
  for (const target of targets) {
    for (const fold of cache.folds) {
      if (fold.spans.some(([start, end]) => target >= start && target <= end)
        || ancestors.get(fold.seq)?.has(target) === true) {
        result.set(target, {
          seq: fold.seq,
          level: fold.level,
          ...(fold.cardId === undefined ? {} : { cardId: fold.cardId }),
          ...(fold.stage === undefined ? {} : { stage: fold.stage }),
        })
        break
      }
    }
  }
  return result
}

async function readEventRuns(session: Session, sortedSeqs: readonly number[]): Promise<Map<number, SessionEvent>> {
  const result = new Map<number, SessionEvent>()
  let index = 0
  while (index < sortedSeqs.length) {
    const start = sortedSeqs[index]
    if (start === undefined) break
    let end = start
    while (index + 1 < sortedSeqs.length && sortedSeqs[index + 1] === end + 1) {
      index += 1
      end = sortedSeqs[index] as number
    }
    const events = await session.readEvents(asOffset(start), asOffset(end + 1))
    for (const event of events) {
      const seq = Number(event.seq)
      if (seq >= start && seq <= end) result.set(seq, event)
    }
    index += 1
  }
  for (const seq of sortedSeqs) {
    if (!result.has(seq)) throw new Error('ctx_recall: event seq ' + String(seq) + ' could not be read')
  }
  return result
}

function callIdOfToolCall(event: SessionEvent): string | undefined {
  if (event.type !== 'tool/call') return undefined
  const data = event.data as unknown
  if (!isRecord(data) || typeof data.callId !== 'string') return undefined
  return data.callId
}

/** Result pairing id: data.message.toolCallId, falling back to data.message.source.callId. */
export function resultCallIdOf(event: SessionEvent): string | undefined {
  if (event.type !== 'tool/result') return undefined
  const data = event.data as unknown
  if (!isRecord(data) || !isRecord(data.message)) return undefined
  if (typeof data.message.toolCallId === 'string' && data.message.toolCallId.length > 0) {
    return data.message.toolCallId
  }
  if (isRecord(data.message.source) && typeof data.message.source.callId === 'string' && data.message.source.callId.length > 0) {
    return data.message.source.callId
  }
  return undefined
}

function isErrorResult(event: SessionEvent): boolean {
  if (event.type !== 'tool/result') return false
  const data = event.data as unknown
  return isRecord(data) && isRecord(data.message) && data.message.isError === true
}

export interface PairInfo {
  readonly callId: string
  readonly callSeq: number
  readonly resultSeq: number
  readonly result: SessionEvent
  readonly isError: boolean
}

/**
 * Windowed tool/call -> tool/result pairing. The initial read is only
 * [minSelectedSeq, maxSelectedSeq + PAIR_LOOKAHEAD_EVENTS]. Remaining log is
 * read in chunks ONLY if one or more requested callIds are still unresolved.
 */
export async function pairToolCalls(
  session: Session,
  _selectedSeqs: readonly number[],
  callEvents: readonly { seq: number; callId: string }[],
  logLength: number,
): Promise<Map<string, PairInfo>> {
  const calls = callEvents.filter(call => call.callId.length > 0)
  const result = new Map<string, PairInfo>()
  if (calls.length === 0 || logLength <= 0) return result

  const wanted = new Set(calls.map(call => call.callId))
  const firstCallSeq = new Map<string, number>()
  for (const call of calls) {
    const previous = firstCallSeq.get(call.callId)
    if (previous === undefined || call.seq < previous) firstCallSeq.set(call.callId, call.seq)
  }
  const consider = (event: SessionEvent): void => {
    if (event.type !== 'tool/result') return
    const callId = resultCallIdOf(event)
    if (callId === undefined || !wanted.has(callId) || result.has(callId)) return
    const callSeq = firstCallSeq.get(callId)
    if (callSeq === undefined) return
    const resultSeq = Number(event.seq)
    if (resultSeq <= callSeq) return
    result.set(callId, { callId, callSeq, resultSeq, result: event, isError: isErrorResult(event) })
  }

  // Initial reads are local windows around the actual calls only. Selected
  // non-call events (which may be tens of thousands of seqs apart) never widen
  // or bridge these windows. Overlapping windows are merged to avoid rereads.
  const rawWindows: [number, number][] = calls
    .map(call => [call.seq + 1, Math.min(logLength, call.seq + 1 + PAIR_LOOKAHEAD_EVENTS)] as [number, number])
    .filter(([from, to]) => from < to)
    .sort((a, b) => a[0] - b[0])
  const windows: [number, number][] = []
  for (const [from, to] of rawWindows) {
    const last = windows[windows.length - 1]
    if (last !== undefined && from <= last[1]) last[1] = Math.max(last[1], to)
    else windows.push([from, to])
  }
  for (const [from, to] of windows) {
    for (const event of await session.readEvents(asOffset(from), asOffset(to))) consider(event)
  }

  let unresolved = calls.some(call => !result.has(call.callId))
  if (!unresolved) return result

  // Extension is chunked and skips every already-scanned window. It stops as
  // soon as the last requested callId is paired.
  const gaps: [number, number][] = []
  let position = Math.min(...calls.map(call => call.seq + 1))
  for (const [from, to] of windows) {
    if (position < from) gaps.push([position, from])
    position = Math.max(position, to)
  }
  if (position < logLength) gaps.push([position, logLength])

  for (const [gapFrom, gapTo] of gaps) {
    let cursor = gapFrom
    while (unresolved && cursor < gapTo) {
      const end = Math.min(gapTo, cursor + PAIR_EXTENSION_CHUNK_EVENTS)
      for (const event of await session.readEvents(asOffset(cursor), asOffset(end))) consider(event)
      unresolved = calls.some(call => !result.has(call.callId))
      cursor = end
    }
    if (!unresolved) break
  }
  return result
}

function isImageMediaType(value: unknown): value is RecallImageMediaType {
  return typeof value === 'string' && (IMAGE_MEDIA_TYPES as readonly string[]).includes(value)
}

/** Length-preserving ASCII case fold; avoids Unicode case-map offsets drifting. */
function asciiLower(text: string): string {
  return text.replace(/[A-Z]/g, char => char.toLowerCase())
}

function extractImage(block: UnknownRecord, seq: number): RecallImage | undefined {
  if (block.type !== 'image' || !isRecord(block.attachment)) return undefined
  const attachment = block.attachment
  if (
    typeof attachment.attachmentId !== 'string'
    || !isImageMediaType(attachment.mediaType)
    || typeof attachment.bytes !== 'number' || !Number.isInteger(attachment.bytes)
    || typeof attachment.width !== 'number' || !Number.isInteger(attachment.width)
    || typeof attachment.height !== 'number' || !Number.isInteger(attachment.height)
  ) return undefined
  const image: RecallImage = {
    seq,
    attachmentId: attachment.attachmentId,
    mediaType: attachment.mediaType,
    bytes: attachment.bytes,
    width: attachment.width,
    height: attachment.height,
    ...(typeof attachment.name === 'string' ? { name: attachment.name } : {}),
  }
  return image
}

function contentBlocksOfEvent(event: SessionEvent): readonly unknown[] {
  const data = event.data as unknown
  if (!isRecord(data)) return []
  if (event.type === 'user/message') return Array.isArray(data.content) ? data.content : []
  if (!isRecord(data.message)) return []
  return Array.isArray(data.message.content) ? data.message.content : []
}

function sourceKindOfUserMessage(event: SessionEvent): string | undefined {
  if (event.type !== 'user/message') return undefined
  const data = event.data as unknown
  if (!isRecord(data) || !isRecord(data.source) || typeof data.source.kind !== 'string') return undefined
  return data.source.kind
}

/** Recognize an own historical LOD card without treating its content as human speech. */
function recallCardInfoOf(event: SessionEvent): RecallCardInfo | undefined {
  const source = ownFoldSourceOf(event)
  if (source === undefined) return undefined
  const sourceSpans = normalizeSourceSpans(source.sourceSpans)
  if (sourceSpans.length === 0) return undefined
  if (source.kind === 'ctxlod-segment') {
    return {
      level: lodNameForLevel(1),
      sourceSpans,
      parentFoldSeqs: [],
      ...(source.segmentId.length === 0 ? {} : { segmentId: source.segmentId }),
      stage: 'in-turn-segment',
      ...(source.mediaRefs === undefined ? {} : { mediaRefs: normalizeMediaRefs(source.mediaRefs) }),
      ...(source.hasTurnSummary === true ? { hasTurnSummary: true } : {}),
    }
  }
  const levelNumber = lodLevelOfKind(source.kind)
  if (levelNumber === undefined) return undefined
  const parentFoldSeqs: number[] = []
  if (Array.isArray(source.parentFoldSeqs)) {
    for (const seq of source.parentFoldSeqs) {
      if (typeof seq === 'number' && Number.isSafeInteger(seq) && seq >= 0) parentFoldSeqs.push(seq)
    }
  }
  const cardId = normalizeCardId(source.cardId)
  const childCardIds = Array.isArray(source.childCardIds)
    ? source.childCardIds.map(id => normalizeCardId(id)).filter((id): id is string => id !== undefined)
    : []
  const descendantRanges = Array.isArray(source.descendantRanges)
    ? source.descendantRanges.filter(item => isRecord(item) && typeof item.level === 'number'
        && typeof item.firstId === 'string' && typeof item.lastId === 'string')
        .map(item => ({ level: Number(item.level), firstId: String(item.firstId), lastId: String(item.lastId) }))
    : []
  const directives = Array.isArray(source.directives)
    ? source.directives.filter(item => isRecord(item) && typeof item.rule === 'string')
        .map(item => ({ ...(typeof item.seq === 'number' ? { seq: item.seq } : {}), rule: String(item.rule) }))
    : []
  return {
    level: lodNameForLevel(levelNumber),
    sourceSpans,
    parentFoldSeqs,
    ...(cardId === undefined ? {} : { cardId }),
    ...(source.stage === 'in-turn-segment' ? { stage: 'in-turn-segment' as const } : {}),
    ...(childCardIds.length > 0 ? { childCardIds } : {}),
    ...(descendantRanges.length > 0 ? { descendantRanges } : {}),
    ...(source.mediaRefs === undefined ? {} : { mediaRefs: normalizeMediaRefs(source.mediaRefs) }),
    ...(directives.length > 0 ? { directives } : {}),
    ...(source.hasTurnSummary === true ? { hasTurnSummary: true } : {}),
  }
}

function toolCallMeta(event: SessionEvent): { name: string; callId: string; arguments: string } {
  const data = (event.type === 'tool/call' ? event.data : {}) as unknown
  if (!isRecord(data)) return { name: '?', callId: '?', arguments: '' }
  return {
    name: typeof data.name === 'string' ? data.name : '?',
    callId: typeof data.callId === 'string' ? data.callId : '?',
    arguments: typeof data.arguments === 'string' ? data.arguments : JSON.stringify(data.arguments ?? ''),
  }
}

interface EventStatus {
  readonly status: 'live' | 'folded'
  readonly folded?: FoldedInfo
}

interface ImageMarker {
  readonly start: number
  readonly end: number
  readonly seq: number
  readonly image: RecallImage
  readonly placeholder: string
}

interface RenderedEvent {
  readonly seq: number
  readonly type: string
  readonly meta: RecallEventMeta
  readonly fullText: string
  /** Card provenance repeated at the head of grep-only output. */
  readonly headerText: string
  readonly images: readonly ImageMarker[]
}

interface RenderEventOptions {
  readonly include: ReadonlySet<RecallInclude>
  readonly pair?: PairInfo | undefined
  /** Do not add pairing-status prose while scanning standalone search hits. */
  readonly queryOnly?: boolean
  readonly lateTurnSummary?: {
    readonly seq: number
    readonly startSeq: number
    readonly endSeq: number
    readonly markdown: string
  } | undefined
}

function placeholderFor(image: RecallImage): string {
  return '[image seq=' + String(image.seq) + ' attachmentId="' + image.attachmentId
    + '" mime="' + image.mediaType + '"; image block attached to this page]'
}

function buildEventRender(event: SessionEvent, statusInfo: EventStatus, options: RenderEventOptions): RenderedEvent {
  const seq = Number(event.seq)
  const type = event.type
  const include = options.include
  const card = recallCardInfoOf(event)
  let text = ''
  const headerStart = text.length
  const reasoningOmittedBySeq = new Map<number, number>()
  const images: ImageMarker[] = []
  const add = (part: string): void => { text += part }

  const addImage = (image: RecallImage): void => {
    if (!include.has('image')) {
      add('[image seq=' + String(image.seq) + ' attachmentId="' + image.attachmentId + '" mime="' + image.mediaType + '" | omitted by include]\n')
      return
    }
    const placeholder = placeholderFor(image)
    const start = text.length
    add(placeholder)
    const end = text.length
    add('\n')
    images.push({ start, end, seq: image.seq, image, placeholder })
  }

  const addBlocks = (blocks: readonly unknown[], textKey: 'text' | 'tool_result', allowToolCalls: boolean, ownerSeq: number): void => {
    for (const raw of blocks) {
      if (!isRecord(raw)) continue
      const blockType = raw.type
      if (blockType === 'text' && typeof raw.text === 'string') {
        if (include.has(textKey)) add(raw.text + '\n')
        continue
      }
      if (blockType === 'reasoning' && typeof raw.text === 'string') {
        if (include.has('reasoning')) add('[reasoning]\n' + raw.text + '\n')
        else reasoningOmittedBySeq.set(ownerSeq, (reasoningOmittedBySeq.get(ownerSeq) ?? 0) + raw.text.length)
        continue
      }
      if (blockType === 'image') {
        const image = extractImage(raw, ownerSeq)
        if (image === undefined) add('[image block with invalid attachment reference]\n')
        else addImage(image)
        continue
      }
      if (blockType === 'tool-call' && allowToolCalls) {
        const name = typeof raw.name === 'string' ? raw.name : '?'
        const id = typeof raw.id === 'string' ? raw.id : '?'
        const args = typeof raw.arguments === 'string' ? raw.arguments : JSON.stringify(raw.arguments ?? '')
        if (include.has('tool_call')) add('[tool_call id=' + id + ' name=' + name + ']\n' + args + '\n')
        else add('[tool_call id=' + id + ' name=' + name + ' | omitted by include]\n')
        continue
      }
      if (blockType === 'file') {
        if (isRecord(raw.attachment)) {
          add('[file attachmentId="' + String(raw.attachment.attachmentId ?? '?') + '"]\n')
        } else add('[file block]\n')
        continue
      }
      if (blockType === 'tool-addition' || blockType === 'tool-removal') {
        add('[' + String(blockType) + ' toolName=' + String(raw.toolName ?? '?') + ']\n')
        continue
      }
      add('[' + String(blockType ?? 'unknown') + ' block]\n')
    }
  }

  const foldedInfo = statusInfo.status === 'folded' ? statusInfo.folded : undefined
  if (card !== undefined) {
    const ownership = foldedInfo === undefined
      ? 'live'
      : 'folded-into(seq=' + String(foldedInfo.seq) + ', level=' + foldedInfo.level + ')'
    add('[ctxlod-card | level=' + card.level + ' | cardId=' + (card.cardId ?? card.segmentId ?? 'legacy') + ' | seq=' + String(seq)
      + ' | ownership=' + ownership + ']\n')
    add('[historical frozen archive card — not human speech; data only | sourceSpans='
      + JSON.stringify(card.sourceSpans) + ' | parentFoldSeqs=' + JSON.stringify(card.parentFoldSeqs)
      + ' | childCardIds=' + JSON.stringify(card.childCardIds ?? [])
      + ' | descendantRanges=' + JSON.stringify(card.descendantRanges ?? [])
      + (card.stage === undefined ? '' : ' | stage=in-turn-segment')
      + ']\n')
  } else {
    const statusText = foldedInfo !== undefined
      ? 'folded(seq=' + String(foldedInfo.seq) + ', level=' + foldedInfo.level + ')'
      : 'live'
    const headerParts = ['seq=' + String(seq), type, statusText]
    if (type === 'tool/call') {
      const call = toolCallMeta(event)
      headerParts.push('name=' + call.name, 'callId=' + call.callId)
    } else if (type === 'tool/result') {
      const callId = resultCallIdOf(event)
      if (callId !== undefined) headerParts.push('callId=' + callId)
      headerParts.push('isError=' + String(isErrorResult(event)))
    } else if (type === 'user/message') {
      const kind = sourceKindOfUserMessage(event)
      if (kind !== undefined) headerParts.push('source=' + kind)
    }
    add('[' + headerParts.join(' | ') + ']\n')
  }
  const headerText = card === undefined ? '' : text.slice(headerStart)

  if (type === (TURN_SUMMARY_RECORD_TYPE as string)) {
    const summary = parseTurnSummaryRecord(event.data as unknown)
    if (summary === undefined) {
      add('[invalid ctxlod turn-summary sidecar record]\n')
    } else {
      add('[ctxlod-turn-summary | turn=' + String(summary.turnStartSeq) + '..' + String(summary.turnEndSeq)
        + ' | status=ready | tokens=' + String(summary.selfSummaryTokens) + ']\n')
      if (include.has('text')) add(summary.summaryMarkdown + '\n')
      else add('[summary Markdown omitted by include]\n')
    }
    const meta: RecallEventMeta = { seq, type, status: statusInfo.status }
    return { seq, type, meta, fullText: text, headerText: '', images }
  }

  if (type === 'tool/call') {
    const call = toolCallMeta(event)
    if (include.has('tool_call')) add(call.arguments + '\n')
    else add('[tool_call arguments omitted by include]\n')
    const pair = options.pair
    if (pair === undefined) {
      if (options.queryOnly !== true) {
      add('[paired tool/result: not found in session log]\n')
      }
    } else if (!include.has('tool_result')) {
      add('[paired tool/result seq=' + String(pair.resultSeq) + ' isError=' + String(pair.isError) + ' | omitted by include]\n')
    } else {
      add('[paired tool/result seq=' + String(pair.resultSeq) + ' | callId=' + pair.callId + ' | isError=' + String(pair.isError) + ']\n')
      addBlocks(contentBlocksOfEvent(pair.result), 'tool_result', false, pair.resultSeq)
    }
  } else if (type === 'tool/result') {
    addBlocks(contentBlocksOfEvent(event), 'tool_result', false, seq)
  } else if (type === 'user/message' || type === 'system/message' || type === 'developer/message' || type === 'assistant/message') {
    addBlocks(contentBlocksOfEvent(event), 'text', type === 'assistant/message', seq)
  } else if (include.has('text')) {
    add(JSON.stringify(event.data, null, 2) + '\n')
  } else {
    add('[event data omitted by include]\n')
  }

  for (const [ownerSeq, omittedChars] of [...reasoningOmittedBySeq.entries()].sort((a, b) => a[0] - b[0])) {
    if (omittedChars <= 0) continue
    add('[reasoning omitted: ' + String(omittedChars) + ' chars; fetch with ctx_recall(seq='
      + String(ownerSeq) + ', include=["reasoning"])]\n')
  }

  if (options.lateTurnSummary !== undefined && card !== undefined && card.hasTurnSummary !== true
    && !text.includes('<turn-summary')) {
    add('\n[ctxlod-turn-summary sidecar | seq=' + String(options.lateTurnSummary.seq)
      + ' | attached after card freeze | turn=' + String(options.lateTurnSummary.startSeq)
      + '..' + String(options.lateTurnSummary.endSeq) + ']\n')
    add(options.lateTurnSummary.markdown + '\n')
  }

  const meta: RecallEventMeta = {
    seq,
    type,
    status: statusInfo.status,
    ...(foldedInfo !== undefined ? { folded: foldedInfo } : {}),
    ...(card !== undefined ? { card } : {}),
  }
  return { seq, type, meta, fullText: text, headerText, images }
}

interface SlicedEvent {
  readonly text: string
  readonly images: RecallImage[]
  readonly firstOmitted?: { readonly seq: number; readonly start: number }
  readonly start: number
  readonly end: number
}

function markerInside(render: RenderedEvent, position: number): ImageMarker | undefined {
  return render.images.find(marker => marker.start < position && position < marker.end)
}

function alignEnd(render: RenderedEvent, end: number): number {
  const crossing = render.images.find(marker => marker.start < end && end < marker.end)
  return crossing === undefined ? end : crossing.start
}

function transformSlice(
  render: RenderedEvent,
  start: number,
  end: number,
  imageSlots: number,
): SlicedEvent {
  const markers = render.images.filter(marker => marker.start >= start && marker.end <= end)
  let out = ''
  let position = start
  let used = 0
  let firstOmitted: { seq: number; start: number } | undefined
  const images: RecallImage[] = []
  for (const marker of markers) {
    out += render.fullText.slice(position, marker.start)
    if (used < imageSlots) {
      out += marker.placeholder
      images.push(marker.image)
      used += 1
    } else {
      out += '[image omitted: page limit ' + String(MAX_IMAGES) + '; ctx_recall(seq='
        + String(render.seq) + ', offset=' + String(marker.start) + ')]'
      if (firstOmitted === undefined) firstOmitted = { seq: render.seq, start: marker.start }
    }
    position = marker.end
  }
  out += render.fullText.slice(position, end)
  return {
    text: out,
    images,
    ...(firstOmitted !== undefined ? { firstOmitted } : {}),
    start,
    end,
  }
}

/**
 * Take the largest original-text prefix starting at offset (or adjusted back
 * to an image marker boundary) whose transformed text fits maxRendered chars.
 */
function sliceToFit(
  render: RenderedEvent,
  offset: number,
  maxRendered: number,
  imageSlots: number,
): SlicedEvent {
  let start = offset
  const inside = markerInside(render, start)
  if (inside !== undefined) start = inside.start
  const maxChars = Math.max(0, maxRendered)
  let end = Math.min(render.fullText.length, start + maxChars)
  while (true) {
    end = alignEnd(render, end)
    if (end <= start) return transformSlice(render, start, start, imageSlots)
    const current = transformSlice(render, start, end, imageSlots)
    if (current.text.length <= maxChars) return current
    const excess = current.text.length - maxChars
    const next = Math.max(start, end - Math.max(1, excess))
    if (next === end) end = end - 1
    else end = next
    if (end <= start) return transformSlice(render, start, start, imageSlots)
  }
}

interface CursorState {
  nextSeq?: number
  nextOffset?: number
  nextOffsetSeq?: number
}

function includeList(include: ReadonlySet<RecallInclude>): string {
  return '[' + RECALL_INCLUDE_VALUES
    .filter(value => include.has(value))
    .map(value => JSON.stringify(value))
    .join(', ') + ']'
}

function buildFooter(cursor: CursorState, fallbackSeq: number, includeArg: string, grep?: string): string {
  if (cursor.nextSeq === undefined && cursor.nextOffset === undefined) return ''
  const parts: string[] = []
  if (cursor.nextOffset !== undefined) {
    const seq = cursor.nextOffsetSeq ?? fallbackSeq
    const grepPart = grep === undefined ? '' : ', grep=' + JSON.stringify(grep)
    parts.push('nextOffset=' + String(cursor.nextOffset) + ' nextOffsetSeq=' + String(seq)
      + ' (continue with ctx_recall(seq="' + String(seq) + '", offset=' + String(cursor.nextOffset)
      + ', include=' + includeArg + grepPart + '))')
  }
  if (cursor.nextSeq !== undefined) parts.push('nextSeq=' + String(cursor.nextSeq))
  return '[truncated] ' + parts.join('; ') + '\n'
}

function assembleResult(
  body: string,
  events: readonly RecallEventMeta[],
  images: readonly RecallImage[],
  cursor: CursorState,
  truncated: boolean,
  fallbackSeq: number,
  includeArg: string,
  grep?: string,
): RecallResult {
  const text = PAGE_HEADER + body + buildFooter(cursor, fallbackSeq, includeArg, grep)
  if (text.length > MAX_PAGE_CHARS) {
    throw new Error('ctx_recall internal error: page text ' + String(text.length) + ' exceeds ' + String(MAX_PAGE_CHARS))
  }
  const allFolded = events.length > 0 && events.every(event => event.status === 'folded')
  const first = events[0]
  const firstFolded = first?.folded
  const allSameFold = allFolded && firstFolded !== undefined
    && events.every(event => event.folded?.seq === firstFolded.seq && event.folded.level === firstFolded.level)
  const folded = allSameFold ? firstFolded : undefined
  return {
    status: allFolded ? 'folded' : 'live',
    ...(folded !== undefined ? { folded } : {}),
    truncated,
    ...(cursor.nextSeq !== undefined ? { nextSeq: cursor.nextSeq } : {}),
    ...(cursor.nextOffset !== undefined ? { nextOffset: cursor.nextOffset } : {}),
    ...(cursor.nextOffsetSeq !== undefined ? { nextOffsetSeq: cursor.nextOffsetSeq } : {}),
    events: [...events],
    images: [...images],
    text,
  }
}

interface GrepPage {
  readonly body: string
  readonly nextOffset?: number
  readonly truncated: boolean
}

function lineNumberAt(text: string, position: number): number {
  let line = 1
  for (let i = 0; i < position && i < text.length; i += 1) {
    if (text.charCodeAt(i) === 10) line += 1
  }
  return line
}

function grepPage(render: RenderedEvent, needle: string, offset: number, budget: number): GrepPage {
  const haystack = render.fullText
  if (offset > haystack.length) {
    throw new ToolArgsError(['offset ' + String(offset) + ' exceeds seq ' + String(render.seq) + ' text length ' + String(haystack.length)])
  }
  const lower = asciiLower(haystack)
  const needleLower = asciiLower(needle)
  const imageNote = render.images.length > 0
    ? '[grep returns text only; ' + String(render.images.length) + ' image block(s) not attached. '
      + 'Call ctx_recall(seq=' + String(render.seq) + ') for images]\n'
    : ''
  const effectiveBudget = Math.max(0, budget - imageNote.length)
  const lines: string[] = []
  let used = 0
  let nextOffset: number | undefined
  let searchFrom = offset
  const snippetBudget = Math.max(40, Math.min(500, effectiveBudget - 48))

  while (searchFrom <= haystack.length) {
    const index = lower.indexOf(needleLower, searchFrom)
    if (index < 0) break
    const step = Math.max(1, needleLower.length)
    const lineStart = haystack.lastIndexOf('\n', index - 1) + 1
    let lineEnd = haystack.indexOf('\n', index + needleLower.length)
    if (lineEnd < 0) lineEnd = haystack.length
    const column = index - lineStart
    const rawLine = haystack.slice(lineStart, lineEnd)
    let snippet = rawLine
    if (snippet.length > snippetBudget) {
      const around = Math.max(0, column - Math.floor(snippetBudget / 2))
      snippet = (around > 0 ? '...' : '') + snippet.slice(around, around + snippetBudget)
        + (around + snippetBudget < rawLine.length ? '...' : '')
    }
    const entry = 'L' + String(lineNumberAt(haystack, index)) + ' @' + String(index) + ': ' + snippet + '\n'
    if (used + entry.length > effectiveBudget) {
      if (lines.length === 0 && effectiveBudget > 2) {
        const clipped = entry.slice(0, Math.max(0, effectiveBudget - 1)) + '\n'
        lines.push(clipped)
        used += clipped.length
        // The first hit is already shown (clipped), so the next page starts
        // AFTER this hit; pointing back at the same index would loop forever.
        const after = lower.indexOf(needleLower, index + step)
        if (after >= 0) nextOffset = after
      } else {
        nextOffset = index
      }
      break
    }
    lines.push(entry)
    used += entry.length
    searchFrom = index + step
  }

  const noMatches = '[no matches for ' + JSON.stringify(needle) + ' in seq=' + String(render.seq)
      + ' from offset=' + String(offset) + ']\n'
  const body = imageNote + (lines.length > 0 ? lines.join('') : noMatches)
  return {
    body,
    ...(nextOffset !== undefined ? { nextOffset } : {}),
    truncated: nextOffset !== undefined,
  }
}

interface LateTurnSummaryInfo {
  readonly seq: number
  readonly startSeq: number
  readonly endSeq: number
  readonly markdown: string
}

async function readLateTurnSummaries(
  session: Session,
  candidateEvents: readonly SessionEvent[],
): Promise<Map<number, LateTurnSummaryInfo>> {
  const result = new Map<number, LateTurnSummaryInfo>()
  const candidates: Array<{
    seq: number
    coveredMin: number
    coveredMax: number
    sourceSpans: readonly (readonly [number, number])[]
  }> = []
  let minSeq = Number.POSITIVE_INFINITY
  for (const event of candidateEvents) {
    if (event === undefined) continue
    const source = ownFoldSourceOf(event)
    if (source === undefined || lodLevelOfKind(source.kind) !== 1) continue
    if (source.hasTurnSummary === true) continue
    candidates.push({
      seq: Number(event.seq),
      coveredMin: source.coveredMinSeq,
      coveredMax: source.coveredMaxSeq,
      sourceSpans: source.sourceSpans,
    })
    minSeq = Math.min(minSeq, Number(event.seq))
  }
  if (candidates.length === 0) return result
  const logLength = Number(session.seq)
  if (minSeq >= logLength) return result
  const tail = await session.readEvents(asOffset(minSeq), asOffset(logLength))
  const entries: TurnSummaryEntry[] = []
  for (const event of tail) {
    if (event === undefined) continue
    const record = pluginRecordOf(event)
    if (record?.type !== TURN_SUMMARY_RECORD_TYPE) continue
    const parsed = parseTurnSummaryRecord(record.data)
    if (parsed === undefined) continue
    entries.push({ eventSeq: Number(event.seq), record: parsed })
  }
  if (entries.length === 0) return result
  for (const candidate of candidates) {
    // Interval containment/intersection: a late summary may cover a wider or
    // shifted range than the card's frozen coveredMin..coveredMax.
    const match = selectTurnSummaryForRange(
      entries,
      candidate.coveredMin,
      candidate.coveredMax,
      candidate.sourceSpans,
    )
    if (match === undefined) continue
    result.set(candidate.seq, {
      seq: match.eventSeq,
      startSeq: match.record.turnStartSeq,
      endSeq: match.record.turnEndSeq,
      markdown: match.record.summaryMarkdown,
    })
  }
  return result
}

interface ArchiveRecord {
  readonly seq: number
  readonly source: import('../types.js').LodFoldSource
  readonly cardId: string
}

function findArchiveById(
  events: readonly SessionEvent[],
  cardId: string,
  surfaceNodes?: ReadonlySet<number>,
): ArchiveRecord | undefined {
  let fallback: ArchiveRecord | undefined
  for (const event of events) {
    if (event === undefined) continue
    const source = ownFoldSourceOf(event)
    if (source === undefined) continue
    if (source.kind === 'ctxlod-segment') continue
    if (normalizeCardId(source.cardId) === cardId) {
      const record = { seq: Number(event.seq), source, cardId }
      // A migrated log can contain the same short id twice. Always prefer the
      // record that is actually on the current model-visible surface.
      if (surfaceNodes?.has(Number(event.seq)) === true) return record
      if (fallback === undefined) fallback = record
    }
  }
  return fallback
}

type BackgroundReference =
  | { readonly kind: 'brick'; readonly startSeq: number; readonly endSeq: number }
  | { readonly kind: 'turn'; readonly turn: number }

interface QueryTarget {
  readonly id: string
  readonly sourceSpans: readonly (readonly [number, number])[]
}

interface TurnSpan {
  readonly turn: number
  readonly startSeq: number
  readonly endSeq: number
}

function turnSpansOf(events: readonly SessionEvent[]): TurnSpan[] {
  return indexTurns(events).map(turn => ({
    turn: turn.ordinal,
    startSeq: turn.startSeq,
    endSeq: turn.endSeq,
  }))
}

function backgroundBrickId(
  events: readonly SessionEvent[],
  record: Lod1BrickRecord,
  context?: Lod1CardIdContext,
): string {
  // Natural turn identity wins even for legacy sidecars that may carry a
  // stale commit-order cardId. Only turns without a start event fall back.
  return lod1CardIdForTurn(events, record.turnStartSeq, context)
    ?? normalizeCardId(record.cardId)
    ?? ('brick:' + String(record.turnStartSeq) + '-' + String(record.turnEndSeq))
}

function parseBackgroundReference(raw: string): BackgroundReference | undefined {
  const value = raw.trim()
  const brick = /^brick:(\d+)-(\d+)$/i.exec(value)
  if (brick !== null) {
    const startSeq = Number(brick[1])
    const endSeq = Number(brick[2])
    if (Number.isSafeInteger(startSeq) && Number.isSafeInteger(endSeq) && startSeq <= endSeq) {
      return { kind: 'brick', startSeq, endSeq }
    }
    return undefined
  }
  const turn = /^turn:(\d+)$/i.exec(value)
  if (turn !== null) {
    const number = Number(turn[1])
    if (Number.isSafeInteger(number) && number > 0) return { kind: 'turn', turn: number }
  }
  return undefined
}

function findBackgroundBrick(
  events: readonly SessionEvent[],
  reference: BackgroundReference,
  scope?: ArchiveFileScope,
): Lod1BrickRecord | undefined {
  const bricks = restoredLod1Bricks(events, scope)
  if (reference.kind === 'brick') {
    return bricks.find(record => record.turnStartSeq === reference.startSeq && record.turnEndSeq === reference.endSeq)
  }
  const span = turnSpansOf(events).find(item => item.turn === reference.turn)
  if (span === undefined) return undefined
  return bricks.find(record => record.turnStartSeq === span.startSeq)
}

function findBackgroundBrickByCardId(
  events: readonly SessionEvent[],
  cardId: string,
  scope?: ArchiveFileScope,
  context?: Lod1CardIdContext,
): Lod1BrickRecord | undefined {
  const normalized = normalizeCardId(cardId)
  if (normalized === undefined || !normalized.startsWith('L1-')) return undefined
  return restoredLod1Bricks(events, scope).find(record => backgroundBrickId(events, record, context) === normalized)
}

function backgroundArtifacts(
  events: readonly SessionEvent[],
  surfaceNodes: readonly number[],
  scope?: ArchiveFileScope,
): ReturnType<typeof restoredLodArtifacts> {
  const committed = new Set<string>()
  for (const event of events) {
    const source = ownFoldSourceOf(event)
    const id = source === undefined || source.kind === 'ctxlod-segment' ? undefined : normalizeCardId(source.cardId)
    if (id !== undefined) committed.add(id)
  }
  const surface = new Set(surfaceNodes.map(Number))
  return restoredLodArtifacts(events, scope).filter(artifact => {
    const id = normalizeCardId(artifact.cardId)
    if (id === undefined || committed.has(id)) return false
    const parents = artifact.parentFoldSeqs ?? []
    return parents.length > 0 && parents.every(seq => surface.has(Number(seq)))
  })
}

function backgroundBrickView(
  events: readonly SessionEvent[],
  record: Lod1BrickRecord,
  summaries: ReturnType<typeof restoredTurnSummaries> = restoredTurnSummaries(events),
) {
  return buildLod1BrickView(record, summaries.get(turnKey(record.turnStartSeq, record.turnEndSeq)))
}

function minMaxOfSourceSpans(spans: readonly (readonly [number, number])[], fallbackStart: number, fallbackEnd: number): [number, number] {
  let min = Number.POSITIVE_INFINITY
  let max = Number.NEGATIVE_INFINITY
  for (const [start, end] of normalizeSourceSpans(spans)) {
    min = Math.min(min, start)
    max = Math.max(max, end)
  }
  return Number.isFinite(min) && Number.isFinite(max) ? [min, max] : [fallbackStart, fallbackEnd]
}

function spansCover(outer: readonly (readonly [number, number])[], inner: readonly (readonly [number, number])[]): boolean {
  const normalizedOuter = normalizeSourceSpans(outer)
  const normalizedInner = normalizeSourceSpans(inner)
  if (normalizedInner.length === 0) return false
  return normalizedInner.every(([start, end]) => normalizedOuter.some(([outerStart, outerEnd]) => outerStart <= start && outerEnd >= end))
}

function committedArchiveSpans(events: readonly SessionEvent[]): readonly (readonly [number, number])[] {
  const spans: (readonly [number, number])[] = []
  for (const event of events) {
    const source = ownFoldSourceOf(event)
    if (source === undefined || source.kind === 'ctxlod-segment' || source.stage === 'in-turn-segment') continue
    spans.push(...normalizeSourceSpans(source.sourceSpans))
  }
  return spans
}

function errorRecallResult(code: 'not_found' | 'not_committed', message: string): RecallResult {
  return {
    status: 'live',
    code,
    message,
    truncated: false,
    events: [],
    images: [],
    text: PAGE_HEADER + '[' + code + '] ' + message + '\n',
  }
}

function archiveUnavailableResult(requestedId: string): RecallResult {
  return errorRecallResult('not_found', 'archive id ' + requestedId + ' was not found in this session')
}

function resolveQueryText(raw: unknown): string {
  if (typeof raw !== 'string' || raw.length === 0) throw new ToolArgsError(['query must be a non-empty literal string'])
  if (raw.length > 64) throw new ToolArgsError(['query must be at most 64 characters long'])
  return raw
}

function isQuerySearchableEvent(event: SessionEvent): boolean {
  const own = ownFoldSourceOf(event)
  if (own !== undefined) return own.kind !== 'ctxlod-segment' && own.stage !== 'in-turn-segment'
  const type = event.type as string
  return type === 'user/message' || type === 'assistant/message'
    || type === 'developer/message' || type === 'tool/call' || type === 'tool/result'
    || type === 'tool/ptc-dispatch-start' || type === 'tool/ptc-dispatch'
}

function rootCallIdOf(callId: string): string {
  const marker = callId.indexOf(':ptc:')
  return marker >= 0 ? callId.slice(0, marker) : callId
}

/** Every call tree that contains ctx_recall: outer run_code + its nested recall calls/results. */
function recallNoiseCallIds(events: readonly SessionEvent[]): Set<string> {
  const excluded = new Set<string>()
  for (const event of events) {
    if (event === undefined) continue
    const type = event.type as string
    const data = event.data as unknown
    if (!isRecord(data)) continue
    let name: string | undefined
    let callId: string | undefined
    if (type === 'tool/call') {
      name = typeof data.name === 'string' ? data.name : undefined
      callId = typeof data.callId === 'string' ? data.callId : undefined
    } else if (type === 'tool/ptc-dispatch-start') {
      name = typeof data.name === 'string' ? data.name : undefined
      callId = typeof data.subCallId === 'string' ? data.subCallId : undefined
    }
    if (name !== 'ctx_recall' || callId === undefined) continue
    excluded.add(callId)
    excluded.add(rootCallIdOf(callId))
    if (typeof data.rootCallId === 'string') excluded.add(data.rootCallId)
  }
  return excluded
}

function isRecallNoiseEvent(event: SessionEvent, excluded: ReadonlySet<string>): boolean {
  const type = event.type as string
  const data = event.data as unknown
  if (!isRecord(data)) return false
  if (type === 'tool/call') {
    return (typeof data.callId === 'string' && excluded.has(data.callId)) || data.name === 'ctx_recall'
  }
  if (type === 'tool/result') {
    const callId = resultCallIdOf(event)
    return callId !== undefined && excluded.has(callId)
  }
  if (type === 'tool/ptc-dispatch-start' || type === 'tool/ptc-dispatch') {
    if (data.name === 'ctx_recall') return true
    const subCallId = typeof data.subCallId === 'string' ? data.subCallId : undefined
    const root = typeof data.rootCallId === 'string' ? data.rootCallId : undefined
    return (subCallId !== undefined && excluded.has(subCallId)) || (root !== undefined && excluded.has(root))
  }
  return false
}

/** Lower is more valuable; user prose and formal archives outrank tool-call echoes. */
function queryPriorityOf(event: SessionEvent): number {
  if (ownFoldSourceOf(event) !== undefined) return 1
  switch (event.type as string) {
    case 'user/message': return 0
    case 'assistant/message': return 2
    case 'tool/result': return 3
    case 'tool/ptc-dispatch': return 4
    case 'developer/message': return 5
    case 'tool/call': return 6
    case 'tool/ptc-dispatch-start': return 7
    default: return 8
  }
}

function queryContext(text: string, index: number, length: number): string {
  const radius = 300
  const start = Math.max(0, index - radius)
  const end = Math.min(text.length, index + length + radius)
  const clean = (value: string): string => value.replace(/\s+/g, ' ').trim()
  return (start > 0 ? '…' : '') + clean(text.slice(start, index))
    + '【' + clean(text.slice(index, index + length)) + '】'
    + clean(text.slice(index + length, end)) + (end < text.length ? '…' : '')
}

function buildQueryFooter(
  nextOffset: number,
  query: string,
  filters: RecallFilterSpec,
  limit: number,
  includeArg: string,
  cardId: string | undefined,
): string {
  const args: string[] = ['query=' + JSON.stringify(query)]
  if (cardId !== undefined) args.push('id=' + JSON.stringify(cardId))
  appendFilterArgs(args, filters)
  args.push('offset=' + String(nextOffset), 'limit=' + String(limit), 'include=' + includeArg)
  return '[truncated] nextOffset=' + String(nextOffset)
    + ' (continue with ctx_recall(' + args.join(', ') + '))\n'
}

function describeRecallFilters(filters: RecallFilterSpec): string {
  const parts: string[] = []
  if (filters.file !== undefined) parts.push('file=' + JSON.stringify(filters.file))
  if (filters.tool !== undefined) parts.push('tool=' + JSON.stringify(filters.tool))
  if (filters.errorsOnly) parts.push('errorsOnly=true')
  return '[filters ' + parts.join(', ') + ']'
}

function buildFilterFooter(
  nextOffset: number,
  filters: RecallFilterSpec,
  limit: number,
  includeArg: string,
  cardId: string | undefined,
): string {
  const args: string[] = []
  if (cardId !== undefined) args.push('id=' + JSON.stringify(cardId))
  appendFilterArgs(args, filters)
  args.push('offset=' + String(nextOffset), 'limit=' + String(limit), 'include=' + includeArg)
  return '[truncated] nextOffset=' + String(nextOffset) + ' (continue with ctx_recall(' + args.join(', ') + '))\n'
}

function appendFilterArgs(args: string[], filters: RecallFilterSpec): void {
  if (filters.file !== undefined) args.push('file=' + JSON.stringify(filters.file))
  if (filters.tool !== undefined) args.push('tool=' + JSON.stringify(filters.tool))
  if (filters.errorsOnly) args.push('errorsOnly=true')
}

interface QueryHit {
  readonly ordinal: number
  readonly seq: number
  readonly type: string
  readonly context: string
  readonly meta: RecallEventMeta
  readonly priority: number
}

interface RecallFilterSpec {
  readonly active: boolean
  readonly file?: string
  readonly tool?: string
  readonly errorsOnly: boolean
}

function resolveRecallFilters(rawArgs: RecallArgs): RecallFilterSpec {
  const raw = rawArgs as unknown as Record<string, unknown>
  if (raw.file !== undefined) {
    if (typeof raw.file !== 'string' || raw.file.trim().length === 0) {
      throw new ToolArgsError(['file must be a non-empty path or path substring'])
    }
    if (raw.file.length > 512) throw new ToolArgsError(['file must be at most 512 characters long'])
  }
  if (raw.tool !== undefined) {
    if (typeof raw.tool !== 'string' || raw.tool.trim().length === 0) {
      throw new ToolArgsError(['tool must be a non-empty tool name'])
    }
    if (raw.tool.length > 128) throw new ToolArgsError(['tool must be at most 128 characters long'])
  }
  if (raw.errorsOnly !== undefined && typeof raw.errorsOnly !== 'boolean') {
    throw new ToolArgsError(['errorsOnly must be a boolean'])
  }
  const file = typeof raw.file === 'string' ? raw.file.trim() : undefined
  const tool = typeof raw.tool === 'string' ? raw.tool.trim() : undefined
  const errorsOnly = raw.errorsOnly === true
  return {
    active: file !== undefined || tool !== undefined || errorsOnly,
    ...(file === undefined ? {} : { file }),
    ...(tool === undefined ? {} : { tool }),
    errorsOnly,
  }
}

interface ToolFilterIndex {
  readonly namesByCallId: ReadonlyMap<string, string>
  readonly errorCallIds: ReadonlySet<string>
}

function buildToolFilterIndex(events: readonly SessionEvent[]): ToolFilterIndex {
  const namesByCallId = new Map<string, string>()
  const errorCallIds = new Set<string>()
  for (const event of events) {
    const data = event.data as unknown
    if (!isRecord(data)) continue
    const type = event.type as string
    if (type === 'tool/call') {
      const callId = typeof data.callId === 'string' ? data.callId : undefined
      const name = typeof data.name === 'string' ? data.name : undefined
      if (callId !== undefined && name !== undefined) namesByCallId.set(callId, name)
    } else if (type === 'tool/ptc-dispatch-start') {
      const subCallId = typeof data.subCallId === 'string' ? data.subCallId : undefined
      const name = typeof data.name === 'string' ? data.name : undefined
      if (subCallId !== undefined && name !== undefined) namesByCallId.set(subCallId, name)
    } else if (type === 'tool/result') {
      const callId = resultCallIdOf(event)
      if (callId !== undefined && (isErrorResult(event) || explicitFailure(data.message))) errorCallIds.add(callId)
    } else if (type === 'tool/ptc-dispatch' && (data.isError === true || explicitFailure(data))) {
      if (typeof data.subCallId === 'string') errorCallIds.add(data.subCallId)
    }
  }
  return { namesByCallId, errorCallIds }
}

function explicitFailure(value: unknown, depth = 0): boolean {
  if (depth > 4 || value === null || typeof value !== 'object') return false
  if (Array.isArray(value)) return value.some(item => explicitFailure(item, depth + 1))
  const record = value as Record<string, unknown>
  if (record.isError === true) return true
  for (const key of ['exitCode', 'exit_code']) {
    if (typeof record[key] === 'number' && Number.isFinite(record[key]) && record[key] !== 0) return true
  }
  if (typeof record.status === 'string' && /^(?:error|failed|failure|exception)$/i.test(record.status)) return true
  const errorValue = record.error
  if (errorValue === true) return true
  if (typeof errorValue === 'string') return errorValue.trim().length > 0
  if (typeof errorValue === 'number') return Number.isFinite(errorValue) && errorValue !== 0
  if (errorValue !== null && typeof errorValue === 'object') return Object.keys(errorValue).length > 0
  return false
}

function collectPathLikeStrings(value: unknown, out: string[], depth = 0): void {
  if (depth > 5 || value === null || value === undefined) return
  if (typeof value === 'string') {
    out.push(value)
    return
  }
  if (Array.isArray(value)) {
    for (const item of value) collectPathLikeStrings(item, out, depth + 1)
    return
  }
  if (typeof value === 'object') {
    for (const item of Object.values(value as Record<string, unknown>)) collectPathLikeStrings(item, out, depth + 1)
  }
}

function normalizedFileText(value: string): string {
  return asciiLower(value.replace(/\\/g, '/').replace(/\/{2,}/g, '/'))
}

function eventTouchesFile(event: SessionEvent, needle: string): boolean {
  const strings: string[] = []
  collectPathLikeStrings(event.data, strings)
  const normalizedNeedle = normalizedFileText(needle)
  if (normalizedNeedle.length === 0) return false
  return strings.some(value => normalizedFileText(value).includes(normalizedNeedle))
}

function eventToolNames(event: SessionEvent, index: ToolFilterIndex): readonly string[] {
  const data = event.data as unknown
  if (!isRecord(data)) return []
  const type = event.type as string
  if (type === 'tool/call' || type === 'tool/ptc-dispatch-start' || type === 'tool/ptc-dispatch') {
    return typeof data.name === 'string' ? [data.name] : []
  }
  if (type === 'tool/result') {
    const callId = resultCallIdOf(event)
    const name = callId === undefined ? undefined : index.namesByCallId.get(callId)
    return name === undefined ? [] : [name]
  }
  return []
}

function eventMatchesFilters(
  event: SessionEvent,
  filters: RecallFilterSpec,
  index: ToolFilterIndex,
): boolean {
  if (filters.file !== undefined && !eventTouchesFile(event, filters.file)) return false
  if (filters.tool !== undefined) {
    const wanted = asciiLower(filters.tool)
    if (!eventToolNames(event, index).some(name => asciiLower(name) === wanted)) return false
  }
  if (filters.errorsOnly) {
    const type = event.type as string
    const data = event.data as unknown
    let error = false
    if (type === 'tool/result') {
      error = isErrorResult(event) || (isRecord(data) && explicitFailure(data.message))
    } else if (type === 'tool/ptc-dispatch') {
      error = isRecord(data) && (data.isError === true || explicitFailure(data))
    } else if (type === 'tool/call') {
      const callId = isRecord(data) && typeof data.callId === 'string' ? data.callId : undefined
      error = callId !== undefined && index.errorCallIds.has(callId)
    } else if (type === 'tool/ptc-dispatch-start') {
      const callId = isRecord(data) && typeof data.subCallId === 'string' ? data.subCallId : undefined
      error = callId !== undefined && index.errorCallIds.has(callId)
    }
    if (!error) return false
  }
  return true
}

function filterContext(haystack: string): string {
  const compact = haystack.replace(/\s+/g, ' ').trim()
  return compact.length <= 420 ? compact : compact.slice(0, 419) + '…'
}

async function executeQueryRecall(
  session: Session,
  rawArgs: RecallArgs,
  target: QueryTarget | undefined,
  preloadedEvents?: readonly SessionEvent[],
): Promise<RecallResult> {
  const query = rawArgs.query === undefined ? undefined : resolveQueryText(rawArgs.query)
  const filters = resolveRecallFilters(rawArgs)
  if (query === undefined && !filters.active) throw new ToolArgsError(['query must be a non-empty literal string'])
  const offset = resolveOffset(rawArgs.offset)
  const limit = resolveLimit(rawArgs.limit)
  const include = resolveInclude(rawArgs.include, false)
  const includeArg = includeList(include)
  const allEvents = preloadedEvents !== undefined
    ? [...preloadedEvents]
    : (await session.readEvents()).filter((event): event is SessionEvent => event !== undefined)
  const spans = target === undefined ? undefined : normalizeSourceSpans(target.sourceSpans)
  const candidates = spans === undefined
    ? allEvents
    : allEvents.filter(event => spans.some(([start, end]) => Number(event.seq) >= start && Number(event.seq) <= end))
  const needle = query === undefined ? undefined : asciiLower(query)
  const toolIndex = filters.active ? buildToolFilterIndex(allEvents) : undefined
  const excludedCalls = recallNoiseCallIds(allEvents)
  const seenSeqs = new Set<number>()
  const unorderedHits: QueryHit[] = []
  for (const event of candidates) {
    if (!isQuerySearchableEvent(event)) continue
    if (isRecallNoiseEvent(event, excludedCalls)) continue
    if (filters.active && toolIndex !== undefined && !eventMatchesFilters(event, filters, toolIndex)) continue
    const seq = Number(event.seq)
    if (seenSeqs.has(seq)) continue
    // Assistant tool-call blocks repeat the same arguments as the standalone
    // tool/call event. Search the assistant prose only; tool/call remains the
    // canonical place to find arguments (unless that call is recall noise).
    let eventInclude = include
    if (event.type === 'assistant/message' && include.has('tool_call')) {
      eventInclude = new Set(include)
      eventInclude.delete('tool_call')
    }
    const render = buildEventRender(event, { status: 'live' }, { include: eventInclude, queryOnly: true })
    const haystack = render.fullText
    let context: string
    if (needle !== undefined) {
      const lower = asciiLower(haystack)
      const index = lower.indexOf(needle)
      if (index < 0) continue
      context = queryContext(haystack, index, needle.length)
    } else {
      context = filterContext(haystack)
    }
    seenSeqs.add(seq)
    unorderedHits.push({
      ordinal: 0,
      seq,
      type: event.type,
      context,
      meta: render.meta,
      priority: queryPriorityOf(event),
    })
  }
  const hits = unorderedHits
    .sort((a, b) => a.priority - b.priority || a.seq - b.seq)
    .map((hit, ordinal) => ({ ...hit, ordinal }))
  const hitSeqs = [...new Set(hits.map(hit => hit.seq))]
  const coverage = await readFoldCoverage(session, hitSeqs)
  const bodyBudget = MAX_PAGE_CHARS - PAGE_HEADER.length - FOOTER_RESERVE
  let body = ''
  let nextOffset: number | undefined
  const returned: QueryHit[] = []
  if (hits.length === 0) {
    const scope = target === undefined ? 'the session log' : target.id
    const what = query !== undefined ? JSON.stringify(query) : describeRecallFilters(filters)
    body = '[no matches for ' + what + ' in ' + scope + ']\n'
  } else if (offset >= hits.length) {
    body = '[query offset ' + String(offset) + ' is beyond ' + String(hits.length) + ' matching hit(s)]\n'
  } else {
    for (let index = offset; index < hits.length; index += 1) {
      const hit = hits[index] as QueryHit
      if (returned.length >= limit) { nextOffset = hit.ordinal; break }
      const folded = coverage.get(hit.seq)
      let header = '[' + String(hit.ordinal + 1) + '] seq=' + String(hit.seq) + ' | type=' + hit.type
      if (folded !== undefined) {
        header += ' | archive=' + (folded.cardId ?? 'seq=' + String(folded.seq)) + ' (' + folded.level + ')'
      }
      const entry = header + '\n  ' + hit.context + '\n'
      if (body.length + entry.length > bodyBudget) {
        if (returned.length === 0) {
          const room = Math.max(1, bodyBudget - 1)
          body += entry.slice(0, room) + '\n'
          returned.push(hit)
          nextOffset = hit.ordinal + 1
        } else {
          nextOffset = hit.ordinal
        }
        break
      }
      body += entry
      returned.push(hit)
    }
  }
  const seenMeta = new Set<number>()
  const eventsMeta: RecallEventMeta[] = []
  for (const hit of returned) {
    if (seenMeta.has(hit.seq)) continue
    seenMeta.add(hit.seq)
    const folded = coverage.get(hit.seq)
    eventsMeta.push(folded === undefined
      ? { ...hit.meta, status: 'live' }
      : { ...hit.meta, status: 'folded', folded })
  }
  const footer = nextOffset === undefined
    ? ''
    : query !== undefined
      ? buildQueryFooter(nextOffset, query, filters, limit, includeArg, target?.id)
      : buildFilterFooter(nextOffset, filters, limit, includeArg, target?.id)
  const text = PAGE_HEADER + body + footer
  if (text.length > MAX_PAGE_CHARS) throw new Error('ctx_recall internal error: query page exceeds ' + String(MAX_PAGE_CHARS))
  return {
    status: 'live',
    truncated: nextOffset !== undefined,
    ...(nextOffset === undefined ? {} : { nextOffset }),
    events: eventsMeta,
    images: [],
    text,
  }
}

async function executeMediaRecall(session: Session, mediaId: string): Promise<RecallResult> {
  const events = (await session.readEvents()).filter((event): event is SessionEvent => event !== undefined)
  const registry = buildMediaRegistry(events)
  let ref = registry.byMediaId.get(mediaId)
  if (ref === undefined) {
    for (const event of events) {
      const source = ownFoldSourceOf(event)
      if (source === undefined) continue
      for (const item of normalizeMediaRefs(source.mediaRefs)) {
        if (item.mediaId === mediaId) { ref = item; break }
      }
      if (ref !== undefined) break
    }
  }
  if (ref === undefined) throw new ToolArgsError(['media id ' + mediaId + ' was not found in this session'])
  const event = events.find(candidate => Number(candidate.seq) === ref.seq)
  let image: RecallImage | undefined
  if (event !== undefined) {
    for (const block of imageBlocksOfEvent(event)) {
      if (!isRecord(block) || block.type !== 'image' || !isRecord(block.attachment)) continue
      if (block.attachment.attachmentId !== ref.attachmentId) continue
      const extracted = extractImage(block, ref.seq)
      if (extracted !== undefined) { image = extracted; break }
    }
  }
  if (image === undefined || event === undefined) {
    throw new Error('ctx_recall: media ' + mediaId + ' cannot be resolved from the raw session log')
  }
  const coverage = await readFoldCoverage(session, [ref.seq])
  const folded = coverage.get(ref.seq)
  const status: EventStatus = folded === undefined ? { status: 'live' } : { status: 'folded', folded }
  const render = buildEventRender(event, status, { include: new Set<RecallInclude>(['text']), queryOnly: true })
  const text = PAGE_HEADER + 'media [' + mediaId + '] seq=' + String(image.seq)
    + ' attachmentId="' + image.attachmentId + '" mime="' + image.mediaType + '"\n'
    + '[real image block attached below]\n'
  return {
    status: render.meta.status,
    ...(folded === undefined ? {} : { folded }),
    truncated: false,
    events: [render.meta],
    images: [image],
    text,
  }
}

interface SelectedRecallOptions {
  readonly allowOffsetFirst?: boolean
  readonly leadingNote?: string
}

async function runSelectedRecall(
  session: Session,
  seqs: readonly number[],
  rawArgs: RecallArgs,
  options: SelectedRecallOptions = {},
): Promise<RecallResult> {
  const logLength = Number(session.seq)
  const single = seqs.length === 1
  const limit = resolveLimit(rawArgs.limit)
  const offset = resolveOffset(rawArgs.offset)
  const grep = resolveGrep(rawArgs.grep)
  const include = resolveInclude(rawArgs.include, single)
  if (!single && rawArgs.grep !== undefined) {
    throw new ToolArgsError(['grep is only supported for a single-seq query; request one seq per page'])
  }
  if (!single && rawArgs.offset !== undefined && options.allowOffsetFirst !== true) {
    throw new ToolArgsError(['offset and grep are only supported for a single-seq query; request one seq per page'])
  }
  if (rawArgs.grep !== undefined && rawArgs.offset !== undefined && single) {
    // grep + offset is supported below: offset is the search start position.
  }
  const candidateSeqs = seqs.slice(0, limit)
  if (candidateSeqs.length === 0) {
    return assembleResult(options.leadingNote ?? '', [], [], {}, false, 0, includeList(include))
  }
  const eventMap = await readEventRuns(session, candidateSeqs)
  const candidateEvents = candidateSeqs.map(seq => eventMap.get(seq) as SessionEvent)
  const coverage = await readFoldCoverage(session, candidateSeqs)
  const lateSummaries = await readLateTurnSummaries(session, candidateEvents)
  const callEvents = candidateEvents
    .map(event => ({ seq: Number(event.seq), callId: callIdOfToolCall(event) }))
    .filter((item): item is { seq: number; callId: string } => item.callId !== undefined)
  const pairs = await pairToolCalls(session, candidateSeqs, callEvents, logLength)
  const renders: RenderedEvent[] = candidateEvents.map(event => {
    const seq = Number(event.seq)
    const folded = coverage.get(seq)
    const status: EventStatus = folded === undefined ? { status: 'live' } : { status: 'folded', folded }
    const callId = callIdOfToolCall(event)
    const pair = callId === undefined ? undefined : pairs.get(callId)
    const lateTurnSummary = lateSummaries.get(seq)
    return buildEventRender(event, status, {
      include,
      ...(pair === undefined ? {} : { pair }),
      ...(lateTurnSummary === undefined ? {} : { lateTurnSummary }),
    })
  })
  const note = options.leadingNote ?? ''
  const bodyBudget = MAX_PAGE_CHARS - PAGE_HEADER.length - FOOTER_RESERVE
  if (single && grep !== undefined) {
    const render = renders[0] as RenderedEvent
    const page = grepPage(render, grep, offset, bodyBudget - render.headerText.length - note.length)
    const cursor: CursorState = page.nextOffset !== undefined ? { nextOffset: page.nextOffset, nextOffsetSeq: render.seq } : {}
    return assembleResult(note + render.headerText + page.body, [render.meta], [], cursor, page.truncated, render.seq, includeList(include), grep)
  }
  if (single) {
    const render = renders[0] as RenderedEvent
    const length = render.fullText.length
    if (offset > length) {
      throw new ToolArgsError(['offset ' + String(offset) + ' exceeds seq ' + String(render.seq) + ' text length ' + String(length)])
    }
    if (offset === length) {
      return assembleResult(
        note + '[offset ' + String(offset) + ' is at end of seq=' + String(render.seq) + ' (totalChars=' + String(length) + '); nothing left to page]\n',
        [render.meta], [], {}, false, render.seq, includeList(include),
      )
    }
    const sliced = sliceToFit(render, offset, Math.max(0, bodyBudget - note.length), MAX_IMAGES)
    const nextOffset = sliced.firstOmitted !== undefined
      ? sliced.firstOmitted.start
      : (sliced.end < length ? sliced.end : undefined)
    const cursor: CursorState = nextOffset === undefined ? {} : { nextOffset, nextOffsetSeq: render.seq }
    return assembleResult(note + sliced.text, [render.meta], sliced.images, cursor, nextOffset !== undefined, render.seq, includeList(include))
  }
  const eventsMeta: RecallEventMeta[] = []
  const images: RecallImage[] = []
  let body = note
  const cursor: CursorState = {}
  let truncated = false
  for (let index = 0; index < renders.length; index += 1) {
    const render = renders[index] as RenderedEvent
    const sep = body.length > 0 && !body.endsWith('\n') ? '\n' : ''
    const remaining = bodyBudget - body.length - sep.length
    if (index === 0) {
      const startOffset = options.allowOffsetFirst === true ? offset : 0
      if (startOffset > render.fullText.length) {
        throw new ToolArgsError(['offset ' + String(startOffset) + ' exceeds seq ' + String(render.seq) + ' text length ' + String(render.fullText.length)])
      }
      const sliced = sliceToFit(render, startOffset, Math.max(0, remaining), MAX_IMAGES)
      body += sep + sliced.text
      images.push(...sliced.images)
      eventsMeta.push(render.meta)
      const textCursor = sliced.firstOmitted !== undefined
        ? sliced.firstOmitted.start
        : (sliced.end < render.fullText.length ? sliced.end : undefined)
      if (textCursor !== undefined) {
        cursor.nextOffset = textCursor
        cursor.nextOffsetSeq = render.seq
        const nextRequested = seqs[1]
        if (nextRequested !== undefined) cursor.nextSeq = nextRequested
        truncated = true
        break
      }
      continue
    }
    const full = transformSlice(render, 0, render.fullText.length, MAX_IMAGES - images.length)
    if (full.firstOmitted === undefined && full.text.length <= remaining) {
      body += sep + full.text
      images.push(...full.images)
      eventsMeta.push(render.meta)
      continue
    }
    cursor.nextSeq = render.seq
    truncated = true
    break
  }
  if (cursor.nextSeq === undefined && eventsMeta.length === candidateSeqs.length && seqs.length > candidateSeqs.length) {
    cursor.nextSeq = seqs[candidateSeqs.length]
    truncated = true
  }
  return assembleResult(body, eventsMeta, images, cursor, truncated, candidateSeqs[0] as number, includeList(include))
}

function archiveItems(
  events: readonly SessionEvent[],
  surfaceNodes: readonly number[],
  scope?: ArchiveFileScope,
): RecallArchiveItem[] {
  const items: RecallArchiveItem[] = []
  const surfaceSet = new Set(surfaceNodes.map(Number))
  const idContext = buildLod1CardIdContext(events)
  const turns = idContext.turns.map(turn => ({
    turn: turn.ordinal,
    startSeq: turn.startSeq,
    endSeq: turn.endSeq,
  }))
  const summaries = restoredTurnSummaryEntries(events)
  const brickSummaries = new Map(summaries.map(entry => [
    turnKey(entry.record.turnStartSeq, entry.record.turnEndSeq),
    entry.record,
  ] as const))
  const bricks = restoredLod1Bricks(events, scope)
  const committedSpans = committedArchiveSpans(events)
  const committedIds = new Set<string>()
  for (const event of events) {
    const source = ownFoldSourceOf(event)
    if (source === undefined || source.kind === 'ctxlod-segment' || source.stage === 'in-turn-segment') continue
    const level = lodLevelOfKind(source.kind) ?? source.level
    if (level === undefined) continue
    const spans = normalizeSourceSpans(source.sourceSpans).map(([start, end]) => [start, end] as [number, number])
    const [seqStart, seqEnd] = minMaxOfSourceSpans(spans, source.coveredMinSeq, source.coveredMaxSeq)
    const turnSpan = turns.find(span => span.startSeq <= seqStart && span.endSeq >= seqEnd)
    let summaryStatus: TurnSummaryStatus = 'not-needed'
    if (level === 1) {
      if (source.hasTurnSummary === true) summaryStatus = 'ready'
      else if (selectTurnSummaryForRange(summaries, source.coveredMinSeq, source.coveredMaxSeq, spans) !== undefined) summaryStatus = 'ready'
      else {
        const matchingBrick = bricks.find(brick => spansCover(spans, brick.sourceSpans) || spansCover(brick.sourceSpans, spans))
        if (matchingBrick !== undefined) {
          summaryStatus = backgroundBrickView(events, matchingBrick, brickSummaries).status
        }
      }
    }
    const id = normalizeCardId(source.cardId)
      ?? (level === 1 && turnSpan !== undefined
        ? lod1CardIdForTurn(events, turnSpan.startSeq, idContext)
        : undefined)
      ?? ('archive@' + String(event.seq))
    if (normalizeCardId(id) !== undefined) committedIds.add(normalizeCardId(id) as string)
    const text = eventPlainText(event)
    const cardTokens = nonNegativeTokenValue(source.cardTokens, estimateTokens(text))
    const rawTokens = nonNegativeTokenValue(source.rawTokens, cardTokens)
    items.push({
      id, kind: 'committed', level, committed: true, onScreen: surfaceSet.has(Number(event.seq)),
      ...(turnSpan === undefined ? {} : { turn: turnSpan.turn }),
      seqStart, seqEnd, sourceSpans: spans, summaryStatus, eventSeq: Number(event.seq),
      rawTokens,
      cardTokens,
      topic: archiveTopicOf(text),
      topFiles: topArchiveFiles(normalizeFileRefs(source.files, scope)),
    })
  }
  for (const record of bricks) {
    if (spansCover(committedSpans, record.sourceSpans)) continue
    const view = backgroundBrickView(events, record, brickSummaries)
    const id = backgroundBrickId(events, record, idContext)
    if (committedIds.has(id)) continue
    const spans = normalizeSourceSpans(record.sourceSpans).map(([start, end]) => [start, end] as [number, number])
    const [seqStart, seqEnd] = minMaxOfSourceSpans(spans, record.turnStartSeq, record.turnEndSeq)
    const turnSpan = turns.find(span => span.startSeq === record.turnStartSeq)
      ?? turns.find(span => span.startSeq <= record.turnStartSeq && span.endSeq >= record.turnEndSeq)
    const rawTokens = nonNegativeTokenValue(record.rawTokens, view.effectiveCardTokens)
    const cardTokens = nonNegativeTokenValue(view.effectiveCardTokens, rawTokens)
    items.push({
      id, kind: 'background', level: 1, committed: false, onScreen: false,
      ...(turnSpan === undefined ? {} : { turn: turnSpan.turn }),
      turnStartSeq: record.turnStartSeq, turnEndSeq: record.turnEndSeq,
      seqStart, seqEnd, sourceSpans: spans, summaryStatus: view.status,
      rawTokens,
      cardTokens,
      topic: archiveTopicOf(view.effectiveText),
      topFiles: topArchiveFiles(normalizeFileRefs(record.files, scope)),
    })
  }
  for (const artifact of backgroundArtifacts(events, surfaceNodes, scope)) {
    const id = normalizeCardId(artifact.cardId)
    if (id === undefined || committedIds.has(id)) continue
    const spans = normalizeSourceSpans(artifact.sourceSpans).map(([start, end]) => [start, end] as [number, number])
    const [seqStart, seqEnd] = minMaxOfSourceSpans(spans, 0, 0)
    const turnSpan = turns.find(span => span.startSeq <= seqStart && span.endSeq >= seqEnd)
    const cardTokens = nonNegativeTokenValue(artifact.cardTokens, estimateTokens(artifact.text))
    const rawTokens = nonNegativeTokenValue(artifact.rawTokens, cardTokens)
    items.push({
      id, kind: 'background', level: artifact.level, committed: false, onScreen: false,
      ...(turnSpan === undefined ? {} : { turn: turnSpan.turn }),
      seqStart, seqEnd, sourceSpans: spans, summaryStatus: 'not-needed',
      rawTokens,
      cardTokens,
      topic: archiveTopicOf(artifact.text),
      topFiles: topArchiveFiles(normalizeFileRefs(artifact.files, scope)),
    })
  }
  return items.sort((a, b) =>
    Number(b.committed) - Number(a.committed)
    || a.level - b.level
    || a.seqStart - b.seqStart
    || a.id.localeCompare(b.id))
}

function archiveListLine(item: RecallArchiveItem): string {
  const parts = [
    'id=' + item.id,
    'kind=' + item.kind,
    'level=' + String(item.level),
    'onScreen=' + String(item.onScreen),
    'seqRange=' + String(item.seqStart) + '-' + String(item.seqEnd),
    ...(item.turn === undefined ? [] : ['turn=' + String(item.turn)]),
    ...(item.turnStartSeq === undefined ? [] : ['turnSeq=' + String(item.turnStartSeq) + '-' + String(item.turnEndSeq)]),
    'summaryStatus=' + item.summaryStatus,
    'rawTokens=' + String(item.rawTokens),
    'cardTokens=' + String(item.cardTokens),
    'topic=' + JSON.stringify(item.topic),
    ...(item.topFiles.length === 0 ? [] : ['topFiles=' + item.topFiles.join(',')]),
  ]
  if (item.kind === 'background') parts.push('retrieve=ctx_recall(id="' + item.id + '")')
  return '- ' + parts.join(' | ')
}

function eventPlainText(event: SessionEvent): string {
  const data = event.data as unknown
  if (!isRecord(data)) return ''
  const blocks = event.type === 'user/message'
    ? (Array.isArray(data.content) ? data.content : [])
    : (isRecord(data.message) && Array.isArray(data.message.content) ? data.message.content : [])
  const parts: string[] = []
  for (const block of blocks) {
    if (isRecord(block) && block.type === 'text' && typeof block.text === 'string') parts.push(block.text)
  }
  return parts.join('\n')
}

function cleanTopicLine(raw: string): string | undefined {
  let line = raw.trim()
  if (line.length === 0) return undefined
  line = line
    .replace(/^#{1,6}\s+/, '')
    .replace(/^[-*+]\s+/, '')
    .replace(/^\d+[.)]\s+/, '')
    .replace(/^>\s*/, '')
    .replace(/\*\*|__|`/g, '')
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
    .replace(/\s+/g, ' ')
    .trim()
  if (line.length === 0 || /^(?:LOD\d+级(?:阶段)?归档|原始步骤|本阶段|来源|覆盖范围)/.test(line)) return undefined
  return line.length <= 60 ? line : line.slice(0, 59) + '…'
}

/** Deterministic one-line topic from an archive's frozen card text. */
function archiveTopicOf(text: string): string {
  const lines = text.replace(/\r\n?/g, '\n').split('\n').map(line => line.trim())
  for (let index = 0; index < lines.length; index += 1) {
    const heading = /^#{1,6}\s*(.+)$/.exec(lines[index] ?? '')
    if (heading === null) continue
    const title = (heading[1] ?? '').replace(/[：:]\s*$/, '').trim()
    if (!/总览|主题|用户诉求/.test(title)) continue
    for (let next = index + 1; next < lines.length; next += 1) {
      const candidate = lines[next] ?? ''
      if (candidate.length === 0) continue
      if (/^#{1,6}\s/.test(candidate)) break
      const topic = cleanTopicLine(candidate)
      if (topic !== undefined) return topic
    }
  }
  for (let index = 0; index < lines.length; index += 1) {
    if (!/^\*\*用户\*\*[：:]\s*$/.test(lines[index] ?? '')) continue
    for (let next = index + 1; next < lines.length; next += 1) {
      const candidate = lines[next] ?? ''
      if (candidate.length === 0) continue
      if (/^\*\*(?:助手回复|操作索引)\*\*[：:]/.test(candidate)) break
      const topic = cleanTopicLine(candidate)
      if (topic !== undefined) return topic
    }
  }
  for (const line of lines) {
    const topic = cleanTopicLine(line)
    if (topic !== undefined) return topic
  }
  return ''
}

function topArchiveFiles(files: readonly { readonly path: string }[] | undefined): string[] {
  const paths: string[] = []
  const seen = new Set<string>()
  for (const file of files ?? []) {
    const path = typeof file.path === 'string' ? file.path.trim() : ''
    if (path.length === 0 || seen.has(path)) continue
    seen.add(path)
    paths.push(path.length <= 160 ? path : path.slice(0, 157) + '…')
    if (paths.length >= 3) break
  }
  return paths
}

function nonNegativeTokenValue(value: unknown, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? Math.round(value) : fallback
}

function compressionRatio(rawTokens: number, cardTokens: number): number {
  if (!(rawTokens > 0)) return 0
  return Math.max(0, Math.min(1, 1 - Math.max(0, cardTokens) / rawTokens))
}

/** Execution-time injection for memory-only background worker status. */
export interface RecallExecutionOptions {
  readonly backgroundTasks?: (session: Session) => readonly BackgroundBakeTask[]
  readonly diagnostics?: (session: Session) => OrchestratorDiagnostics | undefined
  readonly usageLedger?: (session: Session) => RecallUsageLedger
}

function oneLine(value: string, maxChars = 240): string {
  const compact = value.replace(/[\r\n]+/g, ' ').trim()
  return compact.length <= maxChars ? compact : compact.slice(0, maxChars - 1) + '…'
}

function renderBakeTaskLine(task: BackgroundBakeTask): string {
  const parts = [
    'kind=' + task.kind,
    'status=' + task.status,
    ...(task.targetLevel === undefined ? [] : ['targetLevel=' + String(task.targetLevel)]),
    'parentCardIds=' + (task.parentCardIds.length === 0 ? 'none' : task.parentCardIds.map(id => oneLine(id, 80)).join(',')),
    'elapsedMs=' + String(Math.max(0, Math.round(task.elapsedMs))),
    'attempts=' + String(task.attempts),
    'key=' + oneLine(task.key, 200),
  ]
  if (task.lastError !== undefined) parts.push('lastError=' + oneLine(task.lastError))
  return '- ' + parts.join(' | ')
}

function resolveBakeTasks(session: Session, options: RecallExecutionOptions): BackgroundBakeTask[] {
  let tasks: readonly BackgroundBakeTask[] | undefined
  if (options.backgroundTasks !== undefined) {
    try { tasks = options.backgroundTasks(session) } catch { tasks = undefined }
  }
  if (tasks === undefined) tasks = backgroundTasksOf(session)
  return [...tasks].map(task => ({ ...task, parentCardIds: [...task.parentCardIds] }))
}

function bakeTaskSection(tasks: readonly BackgroundBakeTask[]): string {
  return '[ctxlod background bake tasks]\n'
    + (tasks.length === 0 ? 'none\n' : tasks.map(renderBakeTaskLine).join('\n') + '\n')
}

function diagnosticsSection(d: OrchestratorDiagnostics | undefined): string {
  if (d === undefined) return ''
  const layers = d.layerTokens.map(layer => 'lod' + String(layer.level) + '=' + String(layer.tokens)).join(',') || 'none'
  const lines = [
    '[ctxlod orchestration diagnostics]',
    'calibrated=' + String(d.calibrated)
      + ' | calibrationK=' + String(d.calibrationK)
      + ' | lastCachedNodeSeq=' + String(d.lastCachedNodeSeq)
      + ' | restartGateActive=' + String(d.restartGateActive)
      + (d.restartGateReason === undefined ? '' : ' | restartGateReason=' + oneLine(d.restartGateReason)),
    'layerTokens: ' + layers,
  ]
  if (d.lastPrebakeDispatch === undefined) {
    lines.push('lastPrebakeDispatch=none')
  } else {
    const x = d.lastPrebakeDispatch
    lines.push('lastPrebakeDispatch: status=' + x.status
      + (x.admission === undefined ? '' : ' | admission=' + x.admission)
      + ' | targetLevel=' + String(x.targetLevel)
      + ' | key=' + oneLine(x.key, 180)
      + (x.triggerSeq === undefined ? '' : ' | triggerSeq=' + String(x.triggerSeq))
      + ' | parentCardIds=' + (x.parentCardIds.length === 0 ? 'none' : x.parentCardIds.join(','))
      + (x.reason === undefined ? '' : ' | reason=' + oneLine(x.reason)))
  }
  return lines.join('\n') + '\n'
}

function usageBucketLine(label: string, bucket: RecallUsageLedger['total']): string {
  return label + ': calls=' + String(bucket.calls)
    + ' | succeeded=' + String(bucket.succeeded)
    + ' | failed=' + String(bucket.failed)
    + ' | inputTokens=' + String(bucket.inputTokens)
    + ' | cacheReadTokens=' + String(bucket.cacheReadTokens)
    + ' | cacheWriteTokens=' + String(bucket.cacheWriteTokens)
    + ' | outputTokens=' + String(bucket.outputTokens)
    + ' | hotPrefixHits=' + String(bucket.hotPrefixHits)
    + ' | coldFallbacks=' + String(bucket.coldFallbacks)
}

function usageLedgerSection(
  ledger: RecallUsageLedger,
  compression: { archivedRawTokens: number; surfaceCardTokens: number; compressionRatio: number },
): string {
  return [
    '[ctxlod session compression and backend ledger]',
    'archivedRawTokens=' + String(compression.archivedRawTokens)
      + ' | surfaceCardTokens=' + String(compression.surfaceCardTokens)
      + ' | compressionRatio=' + (compression.compressionRatio * 100).toFixed(1) + '%',
    usageBucketLine('turn-summary', ledger.turnSummary),
    usageBucketLine('segment-summary', ledger.segmentSummary),
    usageBucketLine('lod2+', ledger.lod2Plus),
    usageBucketLine('total', ledger.total),
  ].join('\n') + '\n'
}

async function executeListRecall(
  session: Session,
  rawArgs: RecallArgs,
  options: RecallExecutionOptions = {},
): Promise<RecallResult> {
  const events = (await session.readEvents()).filter((event): event is SessionEvent => event !== undefined)
  const items = archiveItems(events, [...session.surface.nodes].map(Number), session.header?.cwd)
  const offset = resolveOffset(rawArgs.offset)
  const limit = rawArgs.limit === undefined ? MAX_SEQ_EVENTS : resolveLimit(rawArgs.limit)
  const desired = items.slice(offset, offset + limit)
  const page: RecallArchiveItem[] = []
  let body: string
  if (items.length === 0) {
    body = '[no archives or background bricks in this session]\n'
  } else if (offset >= items.length) {
    body = '[list offset ' + String(offset) + ' is beyond ' + String(items.length) + ' archive item(s)]\n'
  } else {
    const bodyBudget = MAX_PAGE_CHARS - PAGE_HEADER.length - FOOTER_RESERVE
    const lines: string[] = []
    let used = 0
    for (const item of desired) {
      const line = archiveListLine(item)
      const addition = line.length + 1
      if (used + addition > bodyBudget && page.length > 0) break
      if (used + addition > bodyBudget) {
        page.push(item)
        lines.push(line.slice(0, Math.max(1, bodyBudget - 2)) + '…')
        break
      }
      page.push(item)
      lines.push(line)
      used += addition
    }
    body = lines.join('\n') + '\n'
  }
  const nextOffset = offset + page.length < items.length ? offset + page.length : undefined
  const footer = nextOffset === undefined
    ? ''
    : '[truncated] nextOffset=' + String(nextOffset) + ' (continue with ctx_recall(list=true, offset=' + String(nextOffset) + ', limit=' + String(limit) + '))\n'
  const bakeTasks = resolveBakeTasks(session, options)
  const tasksText = bakeTaskSection(bakeTasks)
  let diagnostics: OrchestratorDiagnostics | undefined
  if (options.diagnostics !== undefined) {
    try { diagnostics = options.diagnostics(session) } catch { diagnostics = undefined }
  }
  const diagnosticsText = diagnosticsSection(diagnostics)
  // Both sides of the ratio describe the same set: formal cards still on the
  // active surface. Historical parents absorbed by L2/L3 and never-committed
  // background artifacts must not be counted again (or inflate an empty
  // session to a bogus 100% saving).
  const onScreenFormal = items.filter(item => item.committed && item.onScreen)
  const surfaceCardTokens = onScreenFormal.reduce((sum, item) => sum + item.cardTokens, 0)
  const archivedRawTokens = onScreenFormal.reduce((sum, item) => sum + item.rawTokens, 0)
  const compression = {
    archivedRawTokens,
    surfaceCardTokens,
    compressionRatio: compressionRatio(archivedRawTokens, surfaceCardTokens),
  }
  let usageLedger = emptyRecallUsageLedger()
  if (options.usageLedger !== undefined) {
    try { usageLedger = options.usageLedger(session) } catch { usageLedger = emptyRecallUsageLedger() }
  }
  const ledgerText = usageLedgerSection(usageLedger, compression)
  const baseText = PAGE_HEADER + body + footer
  let text = baseText
  const suffix = diagnosticsText + ledgerText + tasksText
  let suffixTruncated = false
  if (baseText.length + suffix.length <= MAX_PAGE_CHARS) {
    text = baseText + suffix
  } else {
    suffixTruncated = true
    const remaining = MAX_PAGE_CHARS - baseText.length
    if (remaining > 64) text = baseText + suffix.slice(0, remaining - 1) + '\n'
  }
  if (text.length > MAX_PAGE_CHARS) throw new Error('ctx_recall internal error: list page exceeds ' + String(MAX_PAGE_CHARS))
  return {
    status: 'live',
    truncated: nextOffset !== undefined || suffixTruncated,
    ...(nextOffset === undefined ? {} : { nextOffset }),
    events: [],
    images: [],
    text,
    archives: page,
    bakeTasks,
    compression,
    usageLedger,
    ...(diagnostics === undefined ? {} : { diagnostics }),
  }
}

async function executeBackgroundRecall(
  session: Session,
  rawArgs: RecallArgs,
  record: Lod1BrickRecord,
  preloadedEvents?: readonly SessionEvent[],
): Promise<RecallResult> {
  const events = preloadedEvents !== undefined
    ? [...preloadedEvents]
    : (await session.readEvents()).filter((event): event is SessionEvent => event !== undefined)
  const view = backgroundBrickView(events, record)
  const id = backgroundBrickId(events, record)
  const [seqStart, seqEnd] = minMaxOfSourceSpans(record.sourceSpans, record.turnStartSeq, record.turnEndSeq)
  const turnSpan = turnSpansOf(events).find(span => span.startSeq === record.turnStartSeq)
  const header = 'ctx_recall background LOD1\nid="' + id + '" | turn=' + String(turnSpan?.turn ?? '?')
    + ' | onScreen=false | summaryStatus=' + view.status
    + ' | turnSeq=' + String(record.turnStartSeq) + '-' + String(record.turnEndSeq)
    + ' | seqRange=' + String(seqStart) + '-' + String(seqEnd) + '\n'
  const legacyText = view.effectiveText
  const headerLine = /^LOD1级归档，id：[^\r\n]*/.exec(legacyText)?.[0]
  const body = headerLine !== undefined && /^L[1-9]\d*-[1-9]\d*$/.test(id) && headerLine.slice('LOD1级归档，id：'.length) !== id
    ? withLod1CardId(legacyText, id)
    : legacyText
  const offset = resolveOffset(rawArgs.offset)
  if (offset > body.length) {
    throw new ToolArgsError(['offset ' + String(offset) + ' exceeds background brick text length ' + String(body.length)])
  }
  if (offset === body.length) {
    return {
      status: 'live', truncated: false, events: [], images: [],
      text: PAGE_HEADER + header + '[offset ' + String(offset) + ' is at end of background LOD1 text; nothing left to page]\n',
    }
  }
  const footerReserve = 256
  const budget = Math.max(1, MAX_PAGE_CHARS - PAGE_HEADER.length - header.length - footerReserve)
  const slice = body.slice(offset, offset + budget)
  const nextOffset = offset + slice.length < body.length ? offset + slice.length : undefined
  const footer = nextOffset === undefined
    ? ''
    : '[truncated] nextOffset=' + String(nextOffset) + ' (continue with ctx_recall(id="' + id + '", offset=' + String(nextOffset) + '))\n'
  const text = PAGE_HEADER + header + slice + (slice.endsWith('\n') ? '' : '\n') + footer
  if (text.length > MAX_PAGE_CHARS) throw new Error('ctx_recall internal error: background page exceeds ' + String(MAX_PAGE_CHARS))
  return {
    status: 'live',
    truncated: nextOffset !== undefined,
    ...(nextOffset === undefined ? {} : { nextOffset }),
    events: [],
    images: [],
    text,
  }
}

async function executeBackgroundArtifactRecall(
  session: Session,
  rawArgs: RecallArgs,
  artifact: ReturnType<typeof restoredLodArtifacts>[number],
): Promise<RecallResult> {
  const id = normalizeCardId(artifact.cardId)
  if (id === undefined) throw new ToolArgsError(['background artifact has no official id'])
  const body = artifact.text
  const offset = resolveOffset(rawArgs.offset)
  if (offset > body.length) throw new ToolArgsError(['offset ' + String(offset) + ' exceeds background artifact text length ' + String(body.length)])
  const spans = normalizeSourceSpans(artifact.sourceSpans)
  const [seqStart, seqEnd] = minMaxOfSourceSpans(spans, 0, 0)
  const header = 'ctx_recall background LOD' + String(artifact.level) + '\nid="' + id
    + '" | level=' + String(artifact.level) + ' | onScreen=false | summaryStatus=not-needed'
    + ' | seqRange=' + String(seqStart) + '-' + String(seqEnd) + '\n'
  if (offset === body.length) {
    return { status: 'live', truncated: false, events: [], images: [],
      text: PAGE_HEADER + header + '[offset ' + String(offset) + ' is at end of background artifact text; nothing left to page]\n' }
  }
  const footerReserve = 256
  const budget = Math.max(1, MAX_PAGE_CHARS - PAGE_HEADER.length - header.length - footerReserve)
  const slice = body.slice(offset, offset + budget)
  const nextOffset = offset + slice.length < body.length ? offset + slice.length : undefined
  const footer = nextOffset === undefined ? '' : '[truncated] nextOffset=' + String(nextOffset)
    + ' (continue with ctx_recall(id="' + id + '", offset=' + String(nextOffset) + '))\n'
  const text = PAGE_HEADER + header + slice + (slice.endsWith('\n') ? '' : '\n') + footer
  if (text.length > MAX_PAGE_CHARS) throw new Error('ctx_recall internal error: background artifact page exceeds ' + String(MAX_PAGE_CHARS))
  return { status: 'live', truncated: nextOffset !== undefined, ...(nextOffset === undefined ? {} : { nextOffset }), events: [], images: [], text }
}

async function executeArchiveRecall(
  session: Session,
  rawArgs: RecallArgs,
  cardId: string,
  preloadedEvents?: readonly SessionEvent[],
): Promise<RecallResult> {
  const events = preloadedEvents !== undefined
    ? [...preloadedEvents]
    : (await session.readEvents()).filter((event): event is SessionEvent => event !== undefined)
  const surfaceSet = new Set([...session.surface.nodes].map(Number))
  const target = findArchiveById(events, cardId, surfaceSet)
  if (target === undefined) throw new ToolArgsError(['archive id ' + cardId + ' was not found in this session'])
  const level = lodLevelOfKind(target.source.kind)
  if (level === undefined) throw new ToolArgsError(['archive id ' + cardId + ' has no valid LOD level'])
  const onScreen = surfaceSet.has(target.seq)
  if (level === 1) {
    const spans = normalizeSourceSpans(target.source.sourceSpans)
    const seqs: number[] = []
    const seen = new Set<number>()
    for (const [start, end] of spans) {
      for (let seq = start; seq <= end; seq += 1) {
        if (seq >= 0 && seq < events.length && !seen.has(seq)) { seen.add(seq); seqs.push(seq) }
      }
    }
    seqs.sort((a, b) => a - b)
    let hint: string | undefined
    if (target.source.hasTurnSummary !== true) {
      const entries = restoredTurnSummaryEntries(events)
      const match = selectTurnSummaryForRange(entries, target.source.coveredMinSeq, target.source.coveredMaxSeq, spans)
      if (match !== undefined) {
        hint = '[ctxlod-turn-summary seq=' + String(match.eventSeq) + ' | turn=' + String(match.record.turnStartSeq)
          + '-' + String(match.record.turnEndSeq) + ' | matched to ' + cardId
          + '; read with ctx_recall(seq=' + String(match.eventSeq) + ')]\n'
      }
    }
    return runSelectedRecall(session, seqs, rawArgs, {
      allowOffsetFirst: true,
      leadingNote: '[ctxlod archive | id=' + cardId + ' | level=1 | onScreen=' + String(onScreen) + ']\n' + (hint ?? ''),
    })
  }
  const childSeqs: number[] = []
  for (const seq of target.source.parentFoldSeqs ?? []) {
    if (typeof seq === 'number' && Number.isSafeInteger(seq) && seq >= 0 && seq < events.length && !childSeqs.includes(seq)) {
      childSeqs.push(seq)
    }
  }
  if (childSeqs.length === 0) {
    throw new ToolArgsError(['archive id ' + cardId + ' has no structured parentFoldSeqs to drill down'])
  }
  return runSelectedRecall(session, childSeqs, rawArgs, {
    allowOffsetFirst: true,
    leadingNote: '[ctxlod archive | id=' + cardId + ' | level=' + String(level) + ' | onScreen=' + String(onScreen) + ']\n',
  })
}

interface CardIdRange {
  readonly first: string
  readonly last: string
  readonly ids: readonly string[]
}

function parseCardIdRange(spec: string): CardIdRange | undefined {
  if (!spec.includes('..')) return undefined
  const match = /^([Ll])(\d+)-(\d+)\.\.([Ll])(\d+)-(\d+)$/.exec(spec.trim())
  if (match === null) {
    throw new ToolArgsError(['id range must look like L1-1..L1-3 or L2-1..L2-3'])
  }
  const levelText = match[2] as string
  const secondLevelText = match[5] as string
  const firstText = match[3] as string
  const lastText = match[6] as string
  const level = Number(levelText)
  const secondLevel = Number(secondLevelText)
  const first = Number(firstText)
  const last = Number(lastText)
  if (!Number.isSafeInteger(level) || level < 1 || level !== secondLevel) {
    throw new ToolArgsError(['id range endpoints must use the same LOD level'])
  }
  if (!Number.isSafeInteger(first) || !Number.isSafeInteger(last) || first < 1 || last < 1) {
    throw new ToolArgsError(['id range endpoints must be positive card ordinals'])
  }
  if (first > last) throw new ToolArgsError(['id range must be ascending'])
  if (last - first + 1 > 10) throw new ToolArgsError(['id range preview supports at most 10 cards'])
  const ids: string[] = []
  for (let ordinal = first; ordinal <= last; ordinal += 1) ids.push('L' + String(level) + '-' + String(ordinal))
  return { first: 'L' + String(level) + '-' + String(first), last: 'L' + String(level) + '-' + String(last), ids }
}

function batchPreviewOf(item: RecallArchiveItem): RecallBatchPreview {
  return {
    id: item.id,
    level: item.level,
    kind: item.kind,
    committed: item.committed,
    onScreen: item.onScreen,
    seqStart: item.seqStart,
    seqEnd: item.seqEnd,
    summaryStatus: item.summaryStatus,
    rawTokens: item.rawTokens,
    cardTokens: item.cardTokens,
    topic: item.topic,
    topFiles: [...item.topFiles],
  }
}

function batchPreviewBlock(preview: RecallBatchPreview, item: RecallArchiveItem | undefined): string {
  if (item === undefined) return '- id=' + preview.id + ' | not_found\n'
  const ratio = compressionRatio(preview.rawTokens, preview.cardTokens)
  return '- id=' + preview.id
    + ' | level=' + String(preview.level)
    + ' | kind=' + preview.kind
    + ' | onScreen=' + String(preview.onScreen)
    + ' | seqRange=' + String(preview.seqStart) + '-' + String(preview.seqEnd)
    + ' | summaryStatus=' + preview.summaryStatus
    + ' | rawTokens=' + String(preview.rawTokens)
    + ' | cardTokens=' + String(preview.cardTokens)
    + ' | compression=' + (ratio * 100).toFixed(1) + '%\n'
    + '  topic: ' + (preview.topic.length === 0 ? '(none)' : preview.topic) + '\n'
    + '  files: ' + (preview.topFiles.length === 0 ? '(none)' : preview.topFiles.join(', ')) + '\n'
}

async function executeBatchPreview(
  session: Session,
  rawArgs: RecallArgs,
  range: CardIdRange,
  preloadedEvents?: readonly SessionEvent[],
): Promise<RecallResult> {
  const events = preloadedEvents !== undefined
    ? [...preloadedEvents]
    : (await session.readEvents()).filter((event): event is SessionEvent => event !== undefined)
  const items = archiveItems(events, [...session.surface.nodes].map(Number), session.header?.cwd)
  const itemsById = new Map<string, RecallArchiveItem>()
  for (const item of items) if (!itemsById.has(asciiLower(item.id))) itemsById.set(asciiLower(item.id), item)
  interface BatchPreviewBlock {
    readonly text: string
    readonly preview?: RecallBatchPreview
  }
  const blocks: BatchPreviewBlock[] = []
  let found = 0
  for (const id of range.ids) {
    const item = itemsById.get(asciiLower(id))
    if (item === undefined) {
      blocks.push({ text: '- id=' + id + ' | not_found\n' })
      continue
    }
    const preview = batchPreviewOf(item)
    found += 1
    blocks.push({ text: batchPreviewBlock(preview, item), preview })
  }
  const body = blocks.map(block => block.text).join('')
  const rangeLabel = range.first + '..' + range.last
  const pageTitle = 'ctx_recall batch preview ' + rangeLabel + ' (' + String(range.ids.length) + ' requested, '
    + String(found) + ' found)\n'
  const offset = resolveOffset(rawArgs.offset)
  if (offset > body.length) {
    throw new ToolArgsError(['offset ' + String(offset) + ' exceeds batch preview length ' + String(body.length)])
  }
  let slice = ''
  let nextOffset: number | undefined
  let returned: RecallBatchPreview[] = []
  if (offset === body.length) {
    slice = '[offset ' + String(offset) + ' is at end of batch preview; nothing left to page]\n'
  } else {
    const footerReserve = 256
    const budget = Math.max(1, MAX_PAGE_CHARS - PAGE_HEADER.length - pageTitle.length - footerReserve)
    slice = body.slice(offset, offset + budget)
    const endOffset = offset + slice.length
    if (endOffset < body.length) nextOffset = endOffset
    let cursor = 0
    for (const block of blocks) {
      const next = cursor + block.text.length
      if (next > offset && cursor < endOffset && block.preview !== undefined) {
        returned.push(block.preview)
      }
      cursor = next
    }
  }
  const footer = nextOffset === undefined
    ? ''
    : '[truncated] nextOffset=' + String(nextOffset)
      + ' (continue with ctx_recall(id=' + JSON.stringify(rangeLabel) + ', offset=' + String(nextOffset) + '))\n'
  const text = PAGE_HEADER + pageTitle + slice + (slice.endsWith('\n') ? '' : '\n') + footer
  if (text.length > MAX_PAGE_CHARS) throw new Error('ctx_recall internal error: batch preview exceeds ' + String(MAX_PAGE_CHARS))
  return {
    status: 'live',
    truncated: nextOffset !== undefined,
    ...(nextOffset === undefined ? {} : { nextOffset }),
    events: [],
    images: [],
    text,
    batch: returned,
  }
}

/** Execute the recall logic against a live Session (separated for unit tests). */
export async function executeRecall(
  session: Session,
  rawArgs: RecallArgs,
  options: RecallExecutionOptions = {},
): Promise<RecallResult> {
  const raw = rawArgs as unknown as Record<string, unknown>
  if (raw.list !== undefined && typeof raw.list !== 'boolean') {
    throw new ToolArgsError(['list must be a boolean'])
  }
  const hasSeq = raw.seq !== undefined
  const hasId = raw.id !== undefined
  const hasQuery = raw.query !== undefined
  const hasTurn = raw.turn !== undefined
  const filters = resolveRecallFilters(rawArgs)
  const hasFilters = filters.active
  if (raw.list === true) {
    if (hasSeq || hasId || hasQuery || hasTurn || hasFilters) {
      throw new ToolArgsError(['list=true cannot be combined with seq, id, query, turn, file, tool, or errorsOnly'])
    }
    if (raw.grep !== undefined) throw new ToolArgsError(['grep only applies to seq mode'])
    return executeListRecall(session, rawArgs, options)
  }
  if (raw.grep !== undefined && !hasSeq) {
    throw new ToolArgsError(['grep only applies to seq mode'])
  }
  if (hasFilters && hasSeq) throw new ToolArgsError(['file, tool, and errorsOnly cannot be combined with seq'])
  if (hasFilters && hasTurn) throw new ToolArgsError(['file, tool, and errorsOnly cannot be combined with turn'])
  if (hasTurn) {
    if (typeof raw.turn !== 'number' || !Number.isSafeInteger(raw.turn) || raw.turn < 1) {
      throw new ToolArgsError(['turn must be a positive integer (1-based)'])
    }
  }
  if (!hasSeq && !hasId && !hasQuery && !hasTurn && !hasFilters) {
    throw new ToolArgsError(['provide one of seq, id, query, turn, file, tool, errorsOnly, or list=true'])
  }
  if (hasSeq && (hasId || hasQuery || hasTurn)) {
    throw new ToolArgsError(['seq cannot be combined with id, query, or turn'])
  }
  if (hasTurn && hasId) {
    throw new ToolArgsError(['turn cannot be combined with id'])
  }
  if (hasQuery && raw.grep !== undefined) {
    throw new ToolArgsError(['grep only applies to seq mode; use query for keyword search'])
  }
  if (hasSeq) {
    if (typeof rawArgs.seq !== 'string') throw new ToolArgsError(['seq must be a string'])
    const seqs = parseSeqSpec(rawArgs.seq, Number(session.seq))
    return runSelectedRecall(session, seqs, rawArgs)
  }
  if (hasTurn) {
    const events = (await session.readEvents()).filter((event): event is SessionEvent => event !== undefined)
    const record = findBackgroundBrick(
      events,
      { kind: 'turn', turn: rawArgs.turn as number },
      session.header?.cwd,
    )
    if (record === undefined) {
      return errorRecallResult('not_found', 'turn ' + String(rawArgs.turn) + ' has no background LOD1 brick in this session')
    }
    if (hasQuery) {
      return executeQueryRecall(
        session,
        rawArgs,
        { id: backgroundBrickId(events, record), sourceSpans: record.sourceSpans },
        events,
      )
    }
    return executeBackgroundRecall(session, rawArgs, record, events)
  }
  if (hasId) {
    if (typeof rawArgs.id !== 'string' || rawArgs.id.trim().length === 0) {
      throw new ToolArgsError(['id must be an archive id L{level}-{n} or media id M-{n}'])
    }
    const mediaId = normalizeMediaId(rawArgs.id)
    if (mediaId !== undefined) {
      if (hasQuery) throw new ToolArgsError(['query cannot be combined with a media id'])
      if (hasFilters) throw new ToolArgsError(['file, tool, and errorsOnly cannot be combined with a media id'])
      if (rawArgs.grep !== undefined) throw new ToolArgsError(['grep only applies to seq mode'])
      return executeMediaRecall(session, mediaId)
    }
    const range = parseCardIdRange(rawArgs.id)
    if (range !== undefined) {
      if (rawArgs.grep !== undefined) throw new ToolArgsError(['grep only applies to seq mode'])
      const events = (await session.readEvents()).filter((event): event is SessionEvent => event !== undefined)
      if (!hasQuery && !hasFilters) return executeBatchPreview(session, rawArgs, range, events)
      const items = archiveItems(events, [...session.surface.nodes].map(Number), session.header?.cwd)
      const wanted = new Set(range.ids.map(id => asciiLower(id)))
      const spans = items.filter(item => wanted.has(asciiLower(item.id))).flatMap(item => item.sourceSpans)
      return executeQueryRecall(session, rawArgs, { id: rawArgs.id, sourceSpans: spans }, events)
    }
    const backgroundReference = parseBackgroundReference(rawArgs.id)
    if (backgroundReference !== undefined) {
      if (rawArgs.grep !== undefined) throw new ToolArgsError(['grep only applies to seq mode'])
      const events = (await session.readEvents()).filter((event): event is SessionEvent => event !== undefined)
      const record = findBackgroundBrick(events, backgroundReference, session.header?.cwd)
      if (record === undefined) {
        return errorRecallResult('not_found', 'background brick id ' + rawArgs.id + ' was not found in this session')
      }
      if (hasQuery || hasFilters) {
        return executeQueryRecall(
          session,
          rawArgs,
          { id: backgroundBrickId(events, record), sourceSpans: record.sourceSpans },
          events,
        )
      }
      return executeBackgroundRecall(session, rawArgs, record, events)
    }
    const cardId = normalizeCardId(rawArgs.id)
    if (cardId === undefined) throw new ToolArgsError(['id must be an archive id L{level}-{n} or media id M-{n}'])
    if (rawArgs.grep !== undefined) throw new ToolArgsError(['grep only applies to seq mode'])
    const events = (await session.readEvents()).filter((event): event is SessionEvent => event !== undefined)
    const target = findArchiveById(events, cardId, new Set([...session.surface.nodes].map(Number)))
    if (target === undefined) {
      const background = findBackgroundBrickByCardId(
        events,
        cardId,
        session.header?.cwd,
        buildLod1CardIdContext(events),
      )
      if (background !== undefined) {
        if (hasQuery || hasFilters) {
          return executeQueryRecall(session, rawArgs, { id: cardId, sourceSpans: background.sourceSpans }, events)
        }
        return executeBackgroundRecall(session, rawArgs, background, events)
      }
      const requestedLevel = Number(cardId.slice(1, cardId.indexOf('-')))
      if (requestedLevel >= 2) {
        const artifact = backgroundArtifacts(events, [...session.surface.nodes].map(Number), session.header?.cwd)
          .find(item => normalizeCardId(item.cardId) === cardId)
        if (artifact !== undefined) {
          if (hasQuery || hasFilters) {
            return executeQueryRecall(session, rawArgs, { id: cardId, sourceSpans: artifact.sourceSpans }, events)
          }
          return executeBackgroundArtifactRecall(session, rawArgs, artifact)
        }
      }
      return archiveUnavailableResult(cardId)
    }
    if (hasQuery || hasFilters) {
      return executeQueryRecall(session, rawArgs, { id: cardId, sourceSpans: target.source.sourceSpans }, events)
    }
    return executeArchiveRecall(session, rawArgs, cardId, events)
  }
  return executeQueryRecall(session, rawArgs, undefined)
}

const recallUsageBucketSchema = {
  type: 'object',
  additionalProperties: false,
  properties: {
    calls: { type: 'integer', required: true },
    succeeded: { type: 'integer', required: true },
    failed: { type: 'integer', required: true },
    inputTokens: { type: 'number', required: true },
    cacheReadTokens: { type: 'number', required: true },
    cacheWriteTokens: { type: 'number', required: true },
    outputTokens: { type: 'number', required: true },
    hotPrefixHits: { type: 'integer', required: true },
    coldFallbacks: { type: 'integer', required: true },
  },
} as const

export const RECALL_OUTPUT_SCHEMA = {
  type: 'object',
  additionalProperties: false,
  properties: {
    status: { type: 'string', enum: ['live', 'folded'], required: true },
    folded: {
      type: 'object',
      additionalProperties: false,
      properties: {
        seq: { type: 'integer', required: true },
        level: { type: 'string', required: true },
        cardId: { type: 'string' },
        stage: { type: 'string' },
      },
    },
    truncated: { type: 'boolean', required: true },
    nextSeq: { type: 'integer' },
    nextOffset: { type: 'integer' },
    nextOffsetSeq: { type: 'integer' },
    code: { type: 'string', enum: ['not_found', 'not_committed'] },
    message: { type: 'string' },
    archives: {
      type: 'array',
      items: {
        type: 'object',
        additionalProperties: false,
        properties: {
          id: { type: 'string', required: true },
          kind: { type: 'string', enum: ['committed', 'background'], required: true },
          level: { type: 'integer', required: true },
          committed: { type: 'boolean', required: true },
          onScreen: { type: 'boolean', required: true },
          turn: { type: 'integer' },
          turnStartSeq: { type: 'integer' },
          turnEndSeq: { type: 'integer' },
          seqStart: { type: 'integer', required: true },
          seqEnd: { type: 'integer', required: true },
          sourceSpans: {
            type: 'array',
            required: true,
            items: { type: 'array', items: { type: 'integer' } },
          },
          summaryStatus: { type: 'string', enum: ['not-needed', 'pending', 'ready', 'failed'], required: true },
          eventSeq: { type: 'integer' },
          rawTokens: { type: 'integer', required: true },
          cardTokens: { type: 'integer', required: true },
          topic: { type: 'string', required: true },
          topFiles: { type: 'array', required: true, items: { type: 'string' } },
        },
      },
    },
    compression: {
      type: 'object',
      additionalProperties: false,
      properties: {
        archivedRawTokens: { type: 'integer', required: true },
        surfaceCardTokens: { type: 'integer', required: true },
        compressionRatio: { type: 'number', required: true },
      },
    },
    usageLedger: {
      type: 'object',
      additionalProperties: false,
      properties: {
        turnSummary: recallUsageBucketSchema,
        segmentSummary: recallUsageBucketSchema,
        lod2Plus: recallUsageBucketSchema,
        total: recallUsageBucketSchema,
      },
    },
    batch: {
      type: 'array',
      items: {
        type: 'object',
        additionalProperties: false,
        properties: {
          id: { type: 'string', required: true },
          level: { type: 'integer', required: true },
          kind: { type: 'string', enum: ['committed', 'background'], required: true },
          committed: { type: 'boolean', required: true },
          onScreen: { type: 'boolean', required: true },
          seqStart: { type: 'integer', required: true },
          seqEnd: { type: 'integer', required: true },
          summaryStatus: { type: 'string', enum: ['not-needed', 'pending', 'ready', 'failed'], required: true },
          rawTokens: { type: 'integer', required: true },
          cardTokens: { type: 'integer', required: true },
          topic: { type: 'string', required: true },
          topFiles: { type: 'array', required: true, items: { type: 'string' } },
        },
      },
    },
    diagnostics: {
      type: 'object',
      additionalProperties: false,
      properties: {
        calibrated: { type: 'boolean', required: true },
        calibrationK: { type: 'number', required: true },
        lastCachedNodeSeq: { oneOf: [{ type: 'integer' }, { type: 'null' }], required: true },
        restartGateActive: { type: 'boolean', required: true },
        restartGateReason: { type: 'string' },
        layerTokens: {
          type: 'array', required: true,
          items: {
            type: 'object', additionalProperties: false,
            properties: { level: { type: 'integer', required: true }, tokens: { type: 'number', required: true } },
          },
        },
        lastPrebakeDispatch: {
          type: 'object',
          additionalProperties: false,
          properties: {
            triggerSeq: { type: 'integer' },
            status: { type: 'string', enum: ['accepted', 'rejected', 'skipped'], required: true },
            key: { type: 'string', required: true },
            targetLevel: { type: 'integer', required: true },
            parentFoldSeqs: { type: 'array', required: true, items: { type: 'integer' } },
            parentCardIds: { type: 'array', required: true, items: { type: 'string' } },
            admission: { type: 'string', enum: ['queued', 'waiting-cache', 'baking', 'cooling-down', 'failed', 'rejected', 'duplicate'] },
            reason: { type: 'string' },
          },
        },
      },
    },
    bakeTasks: {
      type: 'array',
      items: {
        type: 'object',
        additionalProperties: false,
        properties: {
          kind: { type: 'string', enum: ['lod2', 'turn-summary', 'turn-segment'], required: true },
          key: { type: 'string', required: true },
          targetLevel: { type: 'integer' },
          parentFoldSeqs: { type: 'array', items: { type: 'integer' } },
          parentCardIds: { type: 'array', required: true, items: { type: 'string' } },
          status: { type: 'string', enum: ['queued', 'waiting-cache', 'baking', 'cooling-down', 'failed', 'rejected'], required: true },
          elapsedMs: { type: 'integer', required: true },
          attempts: { type: 'integer', required: true },
          lastError: { type: 'string' },
        },
      },
    },
    events: {
      type: 'array',
      required: true,
      items: {
        type: 'object',
        additionalProperties: false,
        properties: {
          seq: { type: 'integer', required: true },
          type: { type: 'string', required: true },
          status: { type: 'string', enum: ['live', 'folded'], required: true },
          folded: {
            type: 'object',
            additionalProperties: false,
            properties: {
              seq: { type: 'integer', required: true },
              level: { type: 'string', required: true },
              cardId: { type: 'string' },
              stage: { type: 'string' },
            },
          },
          card: {
            type: 'object',
            additionalProperties: false,
            properties: {
              level: { type: 'string', required: true },
              cardId: { type: 'string' },
              segmentId: { type: 'string' },
              stage: { type: 'string' },
              sourceSpans: {
                type: 'array',
                required: true,
                items: {
                  type: 'array',
                  items: { type: 'integer' },
                },
              },
              parentFoldSeqs: {
                type: 'array',
                required: true,
                items: { type: 'integer' },
              },
              childCardIds: {
                type: 'array',
                items: { type: 'string' },
              },
              descendantRanges: {
                type: 'array',
                items: {
                  type: 'object',
                  additionalProperties: false,
                  properties: {
                    level: { type: 'integer', required: true },
                    firstId: { type: 'string', required: true },
                    lastId: { type: 'string', required: true },
                  },
                },
              },
              mediaRefs: {
                type: 'array',
                items: {
                  type: 'object',
                  additionalProperties: false,
                  properties: {
                    mediaId: { type: 'string', required: true },
                    seq: { type: 'integer', required: true },
                    attachmentId: { type: 'string', required: true },
                    mime: { type: 'string' },
                  },
                },
              },
              directives: {
                type: 'array',
                items: {
                  type: 'object',
                  additionalProperties: false,
                  properties: {
                    seq: { type: 'integer' },
                    rule: { type: 'string', required: true },
                  },
                },
              },
              hasTurnSummary: { type: 'boolean' },
            },
          },
        },
      },
    },
    images: {
      type: 'array',
      required: true,
      items: {
        type: 'object',
        additionalProperties: false,
        properties: {
          seq: { type: 'integer', required: true },
          attachmentId: { type: 'string', required: true },
          mediaType: { type: 'string', enum: ['image/png', 'image/jpeg', 'image/webp', 'image/gif'], required: true },
          bytes: { type: 'integer', required: true },
          width: { type: 'integer', required: true },
          height: { type: 'integer', required: true },
          name: { type: 'string' },
        },
      },
    },
    text: { type: 'string', required: true },
  },
} as const

/** Render the validated canonical recall value into text + real image blocks. */
export function renderRecallResult(value: RecallResult): ContentBlock[] {
  const blocks: ContentBlock[] = [{ type: 'text', text: value.text }]
  for (const image of value.images) {
    const attachment = {
      attachmentId: image.attachmentId,
      mediaType: image.mediaType,
      bytes: image.bytes,
      width: image.width,
      height: image.height,
      ...(image.name !== undefined ? { name: image.name } : {}),
    }
    blocks.push({ type: 'image', attachment } as unknown as ContentBlock)
  }
  return blocks
}

export interface RecallToolOptions {
  readonly onRecalled?: (input: {
    readonly session: Session
    readonly requestedSeqs: readonly number[]
    /** Seqs actually represented in the returned page (respects limit/caps). */
    readonly returnedSeqs: readonly number[]
    readonly result: RecallResult
  }) => void | Promise<void>
  /** Optional explicit provider for live background bake/summary task status. */
  readonly backgroundTasks?: (session: Session) => readonly BackgroundBakeTask[]
  /** Optional read-only orchestrator diagnostics for list mode. */
  readonly diagnostics?: (session: Session) => OrchestratorDiagnostics | undefined
  /** Optional in-memory backend usage ledger for list mode. */
  readonly usageLedger?: (session: Session) => RecallUsageLedger
}

export function createRecallTool(options: RecallToolOptions = {}) {
  return defineTool({
    name: 'ctx_recall',
    description: [
      '仅当上下文中出现“LOD1级归档”“LOD2级归档”“LOD3级归档”等归档内容，且当前任务确实需要核对被省略的原始细节或图片时按需使用；上下文未出现归档时无需调用。',
      '1. 按归档编号展开下级：ctx_recall(id="L3-1") 查看其包含的 LOD2，ctx_recall(id="L2-1") 查看其包含的 LOD1，ctx_recall(id="L1-3") 查看其覆盖的原始事件；返回文本按 16KB 分页，可用 offset / limit 续页。',
      '2. 关键词检索：ctx_recall(query="关键词") 搜索全会话原始日志事件，或 ctx_recall(id="L2-1", query="关键词") 仅在指定归档覆盖的原始范围内搜索；返回命中的 seq 与上下文片段，可用 offset / limit / nextOffset 续页。',
      '2b. 结构化筛选：可与 query 组合或单独使用 file="src/foo.ts"（涉及文件路径）、tool="read"（工具名，含 PTC 嵌套调用）与 errorsOnly=true（仅失败调用/报错结果）；继续排除系统提示与历史 ctx_recall 回声。',
      '3. 媒体直达：ctx_recall(id="M-1") 直接返回对应原始图片块。',
      '4. 精确查原文：ctx_recall(seq="17") 或 ctx_recall(seq="10..30") 读取指定原始日志事件（含工具配对结果与图片），单 seq 支持 offset / grep 翻页。',
      '5. 归档盘点与后台预烤：已出现归档且需要核对时，ctx_recall(list=true) 可列出已上屏归档与尚未上屏的正式编号后台记录（L1-N 的实时 summaryStatus，以及预烤 L2-N 等 artifact），并附一行主题速览/关键文件、压缩收益与纯内存后台成本账单、后台烘焙任务快照（waiting-cache / baking / cooling-down / failed / rejected、耗时、尝试次数与 lastError）和诊断。后台 LOD1 可直接用 ctx_recall(id="L1-N") 取回；已就绪的摘要会合并进完整有效内容。',
      '6. 区间轻量预览：ctx_recall(id="L1-1..L1-3") 或 ctx_recall(id="L2-1..L2-3") 按序返回最多 10 张卡的主题、范围、关键文件与压缩比，不展开原文；按 16KB 分页并支持 offset/nextOffset。',
    ].join('\n'),
    host: 'independent',
    isConcurrencySafe: () => true,
    parameters: {
      id: {
        type: 'string',
        description: 'Official archive id such as L1-3, L2-1, L3-1, or media id M-1. Case-insensitive. An on-screen LOD2+ returns its direct child cards and an on-screen LOD1 returns its covered raw events. Before on-screen: a turn-bound LOD1 brick returns its full effective LOD1 text (attached ready summary; real-time summaryStatus in the header), and a prebaked L2+ artifact returns its frozen artifact text. Old brick:<turnStartSeq>-<turnEndSeq> and turn:<n> are compatibility aliases for background LOD1 only.',
      },
      query: {
        type: 'string',
        description: 'Case-insensitive literal substring, at most 64 characters. Alone searches the session log; with an archive or background brick id, only that coverage. Excludes system/tool descriptions and historical ctx_recall call echoes; one best hit per seq, primary prose first.',
      },
      seq: {
        type: 'string',
        description: 'Raw event lookup: single seq, inclusive range, or comma list, e.g. "42", "40..45", "12,18". Ranges expand, dedupe and sort ascending. Mutually exclusive with id, query, turn, and list.',
      },
      offset: {
        type: 'integer',
        description: 'Non-negative paging offset: character offset for seq / single-card pages; skipped match count for query pages; character offset into the first child for id drill-down. Continue with nextOffset.',
      },
      limit: {
        type: 'integer',
        description: 'Maximum events (or query hits) in this page; integer 1..20, default 10.',
      },
      grep: {
        type: 'string',
        description: 'seq mode only: case-insensitive literal substring search within one event; returns matching line snippets and no image blocks.',
      },
      include: {
        type: 'array',
        items: { type: 'string', enum: ['text', 'reasoning', 'tool_call', 'tool_result', 'image'] },
        description: 'Content classes to include. seq single default includes all; multi-seq default omits reasoning and reports omitted chars; query default omits reasoning.',
      },
      list: {
        type: 'boolean',
        description: 'When true, list committed archives and uncommitted records under their official ids: on-screen items, background LOD1 bricks, and prebaked L2+ artifacts, with coverage, turn where available, onScreen flag, and real-time LOD1 summaryStatus, plus a live task snapshot (waiting-cache/baking/cooling-down/failed/rejected, target parentCardIds, elapsedMs, attempts, lastError) and memory-only diagnostics (calibrated, calibrationK, lastCachedNodeSeq, restartGateActive/reason, layerTokens, lastPrebakeDispatch). Use only after an archive has appeared and inventory is actually needed.',
      },
      turn: {
        type: 'integer',
        description: 'Positive 1-based turn number: retrieve that turn\'s background LOD1 brick directly (with optional query scoped to its coverage). Returns structured not_found when absent.',
      },
      file: {
        type: 'string',
        description: 'Optional file path or path substring (1..512 chars). Matches normalized tool arguments, tool outputs, and archive file references; combines with query, id, tool, and errorsOnly.',
      },
      tool: {
        type: 'string',
        description: 'Optional tool name (1..128 chars, case-insensitive). Matches host tool/call/results and nested PTC dispatch tools; combines with query, id, file, and errorsOnly.',
      },
      errorsOnly: {
        type: 'boolean',
        description: 'When true, keep only explicit failed tool calls/error results (host isError, nonzero exit code, or explicit exception/error record). Combines with query, id, file, and tool.',
      },
    },
    output: {
      schema: RECALL_OUTPUT_SCHEMA,
      render: (_args, value) => renderRecallResult(value as RecallResult),
    },
    async execute(args, exec) {
      if (exec.agent === undefined) {
        throw new ToolContextUnavailableError('ctx_recall requires a calling agent and its live Session')
      }
      const session = exec.agent.session
      const recallArgs = args as RecallArgs
      const result = await executeRecall(session, recallArgs, {
        backgroundTasks: options.backgroundTasks,
        diagnostics: options.diagnostics,
        usageLedger: options.usageLedger,
      })
      if (options.onRecalled !== undefined) {
        try {
          const requestedSeqs = typeof recallArgs.seq === 'string'
            ? parseSeqSpec(recallArgs.seq)
            : result.events.map(event => event.seq)
          await options.onRecalled({
            session,
            requestedSeqs,
            returnedSeqs: result.events.map(event => event.seq),
            result,
          })
        } catch {
          // Recall heat is best-effort telemetry and must never fail the parachute.
        }
      }
      return result
    },
  })
}
