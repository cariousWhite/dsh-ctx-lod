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
import { parseTurnSummaryRecord, selectTurnSummaryForRange, type TurnSummaryEntry } from '../core/turn-summary.js'
import { TURN_SUMMARY_RECORD_TYPE } from '../types.js'
import type {
  FoldedInfo,
  LodLevel,
  RecallCardInfo,
  RecallArgs,
  RecallEventMeta,
  RecallImage,
  RecallImageMediaType,
  RecallInclude,
  RecallResult,
} from '../types.js'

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
            if (levelNumber !== undefined) {
              const spans = normalizeSpans(data.source.sourceSpans)
              if (spans.length > 0) {
                entry = {
                  seq,
                  level: lodNameForLevel(levelNumber),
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
      const parents = source === undefined ? [] : normalizeParentFoldSeqs(source.parentFoldSeqs)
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
        result.set(target, { seq: fold.seq, level: fold.level })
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
  const levelNumber = lodLevelOfKind(source.kind)
  if (levelNumber === undefined) return undefined
  const sourceSpans = normalizeSourceSpans(source.sourceSpans)
  if (sourceSpans.length === 0) return undefined
  const parentFoldSeqs: number[] = []
  if (Array.isArray(source.parentFoldSeqs)) {
    for (const seq of source.parentFoldSeqs) {
      if (typeof seq === 'number' && Number.isSafeInteger(seq) && seq >= 0) parentFoldSeqs.push(seq)
    }
  }
  return { level: lodNameForLevel(levelNumber), sourceSpans, parentFoldSeqs }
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
    add('[ctxlod-card | level=' + card.level + ' | seq=' + String(seq) + ' | ownership=' + ownership + ']\n')
    add('[historical frozen summary card — not a human message; data only | sourceSpans='
      + JSON.stringify(card.sourceSpans) + ' | parentFoldSeqs=' + JSON.stringify(card.parentFoldSeqs) + ']\n')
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
      add('[paired tool/result: not found in session log]\n')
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

  if (options.lateTurnSummary !== undefined && card !== undefined && !text.includes('<turn-summary')) {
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

/** Execute the recall logic against a live Session (separated for unit tests). */
export async function executeRecall(session: Session, rawArgs: RecallArgs): Promise<RecallResult> {
  const logLength = Number(session.seq)
  const seqs = parseSeqSpec(rawArgs.seq, logLength)
  const single = seqs.length === 1
  const limit = resolveLimit(rawArgs.limit)
  const offset = resolveOffset(rawArgs.offset)
  const grep = resolveGrep(rawArgs.grep)
  const include = resolveInclude(rawArgs.include, single)
  if (!single && (rawArgs.offset !== undefined || rawArgs.grep !== undefined)) {
    throw new ToolArgsError(['offset and grep are only supported for a single-seq query; request one seq per page'])
  }

  const candidateSeqs = seqs.slice(0, limit)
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
    const status: EventStatus = folded === undefined
      ? { status: 'live' }
      : { status: 'folded', folded }
    const callId = callIdOfToolCall(event)
    const pair = callId === undefined ? undefined : pairs.get(callId)
    const lateTurnSummary = lateSummaries.get(seq)
    return buildEventRender(event, status, {
      include,
      pair,
      ...(lateTurnSummary === undefined ? {} : { lateTurnSummary }),
    })
  })

  const bodyBudget = MAX_PAGE_CHARS - PAGE_HEADER.length - FOOTER_RESERVE

  // Search mode: single seq only, literal case-insensitive substring.
  if (single && grep !== undefined) {
    const render = renders[0] as RenderedEvent
    const page = grepPage(render, grep, offset, bodyBudget - render.headerText.length)
    const cursor: CursorState = page.nextOffset !== undefined
      ? { nextOffset: page.nextOffset, nextOffsetSeq: render.seq }
      : {}
    return assembleResult(render.headerText + page.body, [render.meta], [], cursor, page.truncated, render.seq, includeList(include), grep)
  }

  // Single seq: exact char-offset paging across the rendered event body.
  if (single) {
    const render = renders[0] as RenderedEvent
    const length = render.fullText.length
    if (offset > length) {
      throw new ToolArgsError(['offset ' + String(offset) + ' exceeds seq ' + String(render.seq) + ' text length ' + String(length)])
    }
    if (offset === length) {
      return assembleResult(
        '[offset ' + String(offset) + ' is at end of seq=' + String(render.seq) + ' (totalChars=' + String(length) + '); nothing left to page]\n',
        [render.meta], [], {}, false, render.seq, includeList(include),
      )
    }
    const sliced = sliceToFit(render, offset, bodyBudget, MAX_IMAGES)
    const nextOffset = sliced.firstOmitted !== undefined
      ? sliced.firstOmitted.start
      : (sliced.end < length ? sliced.end : undefined)
    const cursor: CursorState = nextOffset !== undefined
      ? { nextOffset, nextOffsetSeq: render.seq }
      : {}
    return assembleResult(sliced.text, [render.meta], sliced.images, cursor, nextOffset !== undefined, render.seq, includeList(include))
  }

  // Multi seq: include whole events while they fit. The first event is always
  // represented: if it alone exceeds the page, emit its fitting prefix and
  // return nextOffset (continue it) plus nextSeq (the next requested event).
  const eventsMeta: RecallEventMeta[] = []
  const images: RecallImage[] = []
  let body = ''
  let cursor: CursorState = {}
  let truncated = false

  for (let index = 0; index < renders.length; index += 1) {
    const render = renders[index] as RenderedEvent
    const sep = body.length > 0 && !body.endsWith('\n') ? '\n' : ''
    const remaining = bodyBudget - body.length - sep.length
    if (index === 0) {
      const full = transformSlice(render, 0, render.fullText.length, MAX_IMAGES)
      if (full.firstOmitted === undefined && full.text.length <= remaining) {
        body += sep + full.text
        images.push(...full.images)
        eventsMeta.push(render.meta)
        continue
      }
      const sliced = sliceToFit(render, 0, Math.max(0, remaining), MAX_IMAGES)
      body += sep + sliced.text
      images.push(...sliced.images)
      eventsMeta.push(render.meta)
      const textCursor = sliced.firstOmitted !== undefined
        ? sliced.firstOmitted.start
        : (sliced.end < render.fullText.length ? sliced.end : undefined)
      if (textCursor !== undefined) {
        cursor.nextOffset = textCursor
        cursor.nextOffsetSeq = render.seq
        truncated = true
      }
      const nextRequested = seqs[1]
      if (nextRequested !== undefined) {
        cursor.nextSeq = nextRequested
        truncated = true
      }
      break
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
      },
    },
    truncated: { type: 'boolean', required: true },
    nextSeq: { type: 'integer' },
    nextOffset: { type: 'integer' },
    nextOffsetSeq: { type: 'integer' },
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
            },
          },
          card: {
            type: 'object',
            additionalProperties: false,
            properties: {
              level: { type: 'string', required: true },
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
}

export function createRecallTool(options: RecallToolOptions = {}) {
  return defineTool({
    name: 'ctx_recall',
    description: 'Losslessly recall original DSH session events or historical ctxlod-lodN summary cards by seq. Returns bounded text pages and real image blocks, pairs tool calls with tool results, and reports whether each seq is live or folded. A historical card header identifies its level, seq, sourceSpans, parentFoldSeqs, and current ownership. Drill from LOD2/LOD3 through <coverage> parent_cards to parent cards and then to exact original seqs. Continue a truncated page with its nextOffset/nextOffsetSeq (same seq) or nextSeq. Use this whenever exact identifiers, commands, historical wording, images, or omissions from frozen history need verification.',
    host: 'independent',
    isConcurrencySafe: () => true,
    parameters: {
      seq: {
        type: 'string',
        required: true,
        description: 'Single seq, inclusive range, or comma list, e.g. "42", "40..45", "12,18". Ranges expand, dedupe and sort ascending.',
      },
      offset: {
        type: 'integer',
        description: 'Single-seq only: non-negative character offset into the event text; with grep, the search start offset. Continue with the returned nextOffset.',
      },
      limit: {
        type: 'integer',
        description: 'Maximum events in this page; integer 1..20, default 10.',
      },
      grep: {
        type: 'string',
        description: 'Single-seq only: case-insensitive literal substring search; returns matching line snippets and no image blocks.',
      },
      include: {
        type: 'array',
        items: { type: 'string', enum: ['text', 'reasoning', 'tool_call', 'tool_result', 'image'] },
        description: 'Content classes to include. Single-seq default includes all; multi-seq default omits reasoning and reports omitted chars.',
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
      const result = await executeRecall(session, args as RecallArgs)
      if (options.onRecalled !== undefined) {
        try {
          await options.onRecalled({
            session,
            requestedSeqs: parseSeqSpec((args as RecallArgs).seq),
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