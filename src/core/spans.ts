/**
 * Surface-safe source spans and causal boundary alignment for Phase 2 LOD1.
 * Own fold nodes expand recorded sourceSpans; foreign replace nodes stay opaque.
 */

import type { SessionEvent } from '@deepseek-ai/dsh-session'
import { isInterimSegmentSource, lodLevelOfKind, LOD_SEGMENT_SOURCE_KIND, type LodOwnSource } from '../types.js'

export type Span = [number, number]

export interface FoldSpanPlan {
  readonly startIndex: number
  readonly endIndex: number
  readonly sourceEventSeqs: number[]
  readonly sourceSpans: Span[]
  /** Raw intervals in surface/render order (NOT sorted by numeric seq). */
  readonly renderSpans: Span[]
  readonly coveredMinSeq: number
  readonly coveredMaxSeq: number
  readonly nodeCount: number
}

export interface FoldSurfaceInput {
  readonly events: readonly SessionEvent[]
  readonly surfaceNodes: readonly number[]
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

export function normalizeSourceSpans(spans: readonly (readonly [number, number])[]): Span[] {
  const valid: Span[] = []
  for (const span of spans) {
    const start = Number(span[0])
    const end = Number(span[1])
    if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end < start) continue
    valid.push([start, end])
  }
  valid.sort((a, b) => a[0] - b[0] || a[1] - b[1])
  const merged: Span[] = []
  for (const span of valid) {
    const last = merged[merged.length - 1]
    if (last !== undefined && span[0] <= last[1] + 1) {
      last[1] = Math.max(last[1], span[1])
    } else {
      merged.push([span[0], span[1]])
    }
  }
  return merged
}

/**
 * Return the frozen source for this plugin's own replacement user/messages,
 * including the interim `ctxlod-segment` source kind.
 */
export function ownFoldSourceOf(event: SessionEvent | undefined): LodOwnSource | undefined {
  if (event === undefined || event.type !== 'user/message') return undefined
  const data = event.data as unknown
  if (!isRecord(data) || !isRecord(data.source)) return undefined
  const kind = data.source.kind
  if (kind !== LOD_SEGMENT_SOURCE_KIND && lodLevelOfKind(kind) === undefined) return undefined
  if (!Array.isArray(data.source.sourceSpans)) return undefined
  return data.source as unknown as LodOwnSource
}

export function isReplaceEvent(event: SessionEvent): boolean {
  const op = (event as unknown as { surfaceOp?: unknown }).surfaceOp
  return op !== null && typeof op === 'object'
}

/** True for a committed formal archive card (ctxlod-lod1, ctxlod-lod2+); interim segments are not formal. */
export function isFormalFoldEvent(event: SessionEvent | undefined): boolean {
  const own = ownFoldSourceOf(event)
  return own !== undefined && !isInterimSegmentSource(own)
}

/** True for a temporary in-turn segment card (ctxlod-segment or legacy staged LOD1). */
export function isInterimSegmentEvent(event: SessionEvent | undefined): boolean {
  const own = ownFoldSourceOf(event)
  return own !== undefined && isInterimSegmentSource(own)
}

/** Flatten numeric seq references (older logs may nest source spans inside sourceEventSeqs). */
function numericSeqsOf(value: unknown, out: number[] = []): number[] {
  if (typeof value === 'number' && Number.isSafeInteger(value) && value >= 0) {
    out.push(value)
  } else if (Array.isArray(value)) {
    for (const item of value) numericSeqsOf(item, out)
  }
  return out
}

/**
 * Whether a surface node belongs to one turn's own LOD1 material:
 * - formal committed fold cards (L1/L2+) never belong to a later closing turn;
 * - host/foreign replacement nodes whose sourceEventSeqs all precede the
 *   turn's start are stale and never swallowed;
 * - system/message nodes are never part of a single-turn LOD1 range/spans;
 * - own interim ctxlod-segment cards belong only to the turn that produced
 *   them (coveredMinSeq >= turnStartSeq, and coveredMaxSeq <= turnEndSeq when
 *   the turn is closed);
 * - all other raw nodes (user/assistant/tool-result/developer) must lie within
 *   [turnStartSeq, turnEndSeq].
 */
export function surfaceNodeBelongsToTurn(
  events: readonly SessionEvent[],
  nodeSeq: number,
  turnStartSeq: number,
  turnEndSeq?: number,
): boolean {
  if (!Number.isSafeInteger(nodeSeq) || nodeSeq < turnStartSeq) return false
  if (turnEndSeq !== undefined && nodeSeq > turnEndSeq) return false
  const event = events[nodeSeq]
  if (event === undefined) return false
  if (event.type === 'system/message') return false
  const own = ownFoldSourceOf(event)
  if (own !== undefined) {
    if (!isInterimSegmentSource(own)) return false
    const min = Number(own.coveredMinSeq)
    const max = Number(own.coveredMaxSeq)
    if (!Number.isFinite(min) || !Number.isFinite(max)) return false
    if (min < turnStartSeq) return false
    if (turnEndSeq !== undefined && max > turnEndSeq) return false
    return true
  }
  if (isReplaceEvent(event)) {
    const sourceSeqs = numericSeqsOf((event as unknown as { sourceEventSeqs?: unknown }).sourceEventSeqs)
    if (sourceSeqs.length > 0) return !sourceSeqs.every(seq => seq < turnStartSeq)
    const op = (event as unknown as { surfaceOp?: unknown }).surfaceOp
    if (isRecord(op) && typeof op.endSeq === 'number' && op.endSeq < turnStartSeq) return false
  }
  return true
}

function addSpan(spans: Span[], start: number, end: number): void {
  if (start <= end) spans.push([start, end])
}

/** Own folds, system prompts and replacement nodes are never raw gap filler. */
function isRawGapBarrier(event: SessionEvent | undefined): boolean {
  if (event === undefined) return false
  if (event.type === 'system/message') return true
  if (ownFoldSourceOf(event) !== undefined) return true
  return isReplaceEvent(event)
}

/**
 * Bridge a raw numeric gap between two selected raw nodes. Long-lived gaps may
 * numerically step over a mid-turn fold commit (seq 794..797 in the L1-5
 * incident), a system prompt or a stale host replacement: split around those
 * barriers so they are never pulled into the new card's sourceSpans.
 */
function addRawGap(spans: Span[], events: readonly SessionEvent[], start: number, end: number): void {
  if (end < start) return
  let cursor = start
  for (let seq = start; seq <= end; seq += 1) {
    if (!isRawGapBarrier(events[seq])) continue
    addSpan(spans, cursor, seq - 1)
    cursor = seq + 1
  }
  addSpan(spans, cursor, end)
}

/** Bridge transparent raw-log records between already covered source spans. */
export function addBridgeRawGap(
  spans: Span[],
  events: readonly SessionEvent[],
  start: number,
  end: number,
): void {
  addRawGap(spans, events, start, end)
}

/**
 * Build raw source intervals for a contiguous surface-node index range.
 * Ordinary nodes include the raw log gap since the previous ordinary/own-fold
 * node, which captures non-surface tool/call records. A foreign replace is
 * included as its own opaque replacement event at its surface position; its
 * surfaceOp bounds let us bridge the raw gap up to the shadowed range without
 * ever resurrecting the shadowed events themselves.
 */
function spansForIndices(input: FoldSurfaceInput, startIndex: number, endIndex: number): Span[] {
  const { events, surfaceNodes } = input
  const spans: Span[] = []
  let previousRawSeq: number | undefined

  for (let index = startIndex; index <= endIndex; index += 1) {
    const nodeSeq = Number(surfaceNodes[index])
    const nodeEvent = events[nodeSeq]
    if (nodeEvent === undefined) throw new Error('planFoldSpan: surface node seq ' + String(nodeSeq) + ' is missing from the event log')
    const ownFold = ownFoldSourceOf(nodeEvent)
    if (ownFold !== undefined) {
      const expanded = normalizeSourceSpans(ownFold.sourceSpans)
      if (expanded.length === 0) throw new Error('planFoldSpan: own fold node ' + String(nodeSeq) + ' has no usable sourceSpans')
      spans.push(...expanded)
      previousRawSeq = expanded[expanded.length - 1]![1]
      continue
    }

    if (isReplaceEvent(nodeEvent)) {
      const op = (nodeEvent as unknown as { surfaceOp?: unknown }).surfaceOp
      if (
        nodeEvent.type === 'tool/result' && isRecord(op)
        && op.startSeq === op.endSeq && typeof op.startSeq === 'number' && Number.isSafeInteger(op.startSeq)
      ) {
        // Host tool/result replacement rewrites one current result node. Raw
        // non-surface events (notably tool/call) before the original result
        // still belong to this position; never include the shadowed result seq.
        // A result may be rewritten repeatedly (3 -> 20 -> 50). Walk the
        // replacement chain back to the original append node and use that seq
        // for the gap boundary; intermediate shadowed results stay buried.
        let originSeq = op.startSeq
        const seen = new Set<number>()
        while (!seen.has(originSeq)) {
          seen.add(originSeq)
          const prior = events[originSeq]
          if (prior === undefined || prior.type !== 'tool/result' || !isReplaceEvent(prior)) break
          const priorOp = (prior as unknown as { surfaceOp?: unknown }).surfaceOp
          if (!isRecord(priorOp) || typeof priorOp.startSeq !== 'number' || priorOp.startSeq !== priorOp.endSeq) break
          originSeq = priorOp.startSeq
        }
        if (previousRawSeq !== undefined && originSeq > previousRawSeq + 1) {
          addRawGap(spans, events, previousRawSeq + 1, originSeq - 1)
        }
        spans.push([nodeSeq, nodeSeq])
        previousRawSeq = originSeq
        continue
      }
      // Other foreign replacements stay fully opaque barriers: include only the
      // node itself and never infer coverage from potentially nested replace seqs.
      spans.push([nodeSeq, nodeSeq])
      previousRawSeq = undefined
      continue
    }

    if (previousRawSeq !== undefined && nodeSeq > previousRawSeq + 1) {
      addRawGap(spans, events, previousRawSeq + 1, nodeSeq - 1)
    }
    spans.push([nodeSeq, nodeSeq])
    previousRawSeq = nodeSeq
  }
  return spans
}

function resultCallId(event: SessionEvent): string | undefined {
  if (event.type !== 'tool/result') return undefined
  const data = event.data as unknown
  if (!isRecord(data) || !isRecord(data.message)) return undefined
  if (typeof data.message.toolCallId === 'string' && data.message.toolCallId.length > 0) return data.message.toolCallId
  if (isRecord(data.message.source) && typeof data.message.source.callId === 'string' && data.message.source.callId.length > 0) {
    return data.message.source.callId
  }
  return undefined
}

function toolCallIdOf(event: SessionEvent): string | undefined {
  if (event.type !== 'tool/call') return undefined
  const data = event.data as unknown
  return isRecord(data) && typeof data.callId === 'string' && data.callId.length > 0 ? data.callId : undefined
}

function assistantCallAnchors(event: SessionEvent): string[] {
  if (event.type !== 'assistant/message') return []
  const data = event.data as unknown
  if (!isRecord(data) || !isRecord(data.message) || !Array.isArray(data.message.content)) return []
  const ids: string[] = []
  for (const block of data.message.content) {
    if (isRecord(block) && block.type === 'tool-call' && typeof block.id === 'string' && block.id.length > 0) ids.push(block.id)
  }
  return ids
}

interface CallUnit {
  readonly first: number
  readonly last: number
}

function buildCallUnits(input: FoldSurfaceInput): CallUnit[] {
  const { events, surfaceNodes } = input
  const anchors = new Map<string, number>()
  const results = new Map<string, number[]>()
  for (let seq = 0; seq < events.length; seq += 1) {
    const event = events[seq]
    if (event === undefined) continue
    for (const id of assistantCallAnchors(event)) anchors.set(id, seq)
    const callId = toolCallIdOf(event)
    if (callId !== undefined && !anchors.has(callId)) anchors.set(callId, seq)
    const resultId = resultCallId(event)
    if (resultId !== undefined) {
      const list = results.get(resultId)
      if (list === undefined) results.set(resultId, [seq])
      else list.push(seq)
    }
  }

  const exact = new Map<number, number>()
  const folds: { readonly index: number; readonly spans: readonly (readonly [number, number])[] }[] = []
  for (let index = 0; index < surfaceNodes.length; index += 1) {
    const seq = Number(surfaceNodes[index])
    exact.set(seq, index)
    const own = ownFoldSourceOf(events[seq])
    if (own !== undefined) folds.push({ index, spans: normalizeSourceSpans(own.sourceSpans) })
  }
  const locate = (seq: number, allowFallback: boolean): number | undefined => {
    const hit = exact.get(seq)
    if (hit !== undefined) return hit
    for (const fold of folds) {
      if (fold.spans.some(([start, end]) => seq >= start && seq <= end)) return fold.index
    }
    if (!allowFallback) return undefined
    let bestIndex: number | undefined
    let bestSeq = -1
    for (let index = 0; index < surfaceNodes.length; index += 1) {
      const nodeSeq = Number(surfaceNodes[index])
      const nodeEvent = events[nodeSeq]
      if (nodeEvent === undefined || isReplaceEvent(nodeEvent)) continue
      if (nodeSeq < seq && nodeSeq > bestSeq) {
        bestSeq = nodeSeq
        bestIndex = index
      }
    }
    return bestIndex
  }

  const units: CallUnit[] = []
  for (const [id, anchorSeq] of anchors) {
    const candidates = results.get(id)
    if (candidates === undefined) continue
    let resultIndex: number | undefined
    for (const candidate of candidates) {
      const exactHit = exact.get(candidate)
      if (exactHit !== undefined) { resultIndex = exactHit; break }
      if (resultIndex === undefined) resultIndex = locate(candidate, false)
    }
    const anchorIndex = locate(anchorSeq, true)
    if (anchorIndex === undefined || resultIndex === undefined) continue
    const first = Math.min(anchorIndex, resultIndex)
    const last = Math.max(anchorIndex, resultIndex)
    if (first !== last) units.push({ first, last })
  }
  return units
}

function eventSeqInSpans(seq: number, spans: readonly Span[]): boolean {
  return spans.some(([start, end]) => seq >= start && seq <= end)
}

/** Counts only tool calls/results that lack a usable callId: known ids are handled by buildCallUnits. */
function countUnidentifiedToolEvents(events: readonly SessionEvent[], spans: readonly Span[]): { calls: number; results: number } {
  let calls = 0
  let results = 0
  for (const [start, end] of spans) {
    for (let seq = start; seq <= end; seq += 1) {
      const event = events[seq]
      if (event?.type === 'tool/call' && toolCallIdOf(event) === undefined) calls += 1
      else if (event?.type === 'tool/result' && resultCallId(event) === undefined) results += 1
    }
  }
  return { calls, results }
}

function finalizePlan(input: FoldSurfaceInput, startIndex: number, endIndex: number, rawSpans: readonly Span[]): FoldSpanPlan {
  const sourceSpans = normalizeSourceSpans(rawSpans)
  if (sourceSpans.length === 0) throw new Error('planFoldSpan: selected range has no source events')
  const sourceEventSeqs = input.surfaceNodes.slice(startIndex, endIndex + 1).map(Number)
  return {
    startIndex,
    endIndex,
    sourceEventSeqs,
    sourceSpans,
    renderSpans: rawSpans.map(([start, end]) => [start, end] as Span),
    coveredMinSeq: sourceSpans[0]![0],
    coveredMaxSeq: sourceSpans[sourceSpans.length - 1]![1],
    nodeCount: sourceEventSeqs.length,
  }
}

/**
 * Plan a source interval for folding surface nodes [startIndex..endIndex].
 * The range is expanded until every known tool call/result pair is fully inside
 * (callId matching first; raw call/result counts only break ambiguous edges).
 */
export function planFoldSpan(input: FoldSurfaceInput, startIndex: number, endIndex: number): FoldSpanPlan {
  const count = input.surfaceNodes.length
  if (!Number.isInteger(startIndex) || !Number.isInteger(endIndex) || startIndex < 0 || endIndex >= count || startIndex > endIndex) {
    throw new RangeError('planFoldSpan: invalid surface index range ' + String(startIndex) + '..' + String(endIndex) + ' (nodeCount=' + String(count) + ')')
  }
  let start = startIndex
  let end = endIndex
  const units = buildCallUnits(input)

  for (let iteration = 0; iteration <= count + 2; iteration += 1) {
    let changed = false
    for (const unit of units) {
      if (unit.first <= end && unit.last >= start) {
        if (unit.first < start) { start = unit.first; changed = true }
        if (unit.last > end) { end = unit.last; changed = true }
      }
    }
    if (changed) continue

    const spans = spansForIndices(input, start, end)
    const counts = countUnidentifiedToolEvents(input.events, spans)
    const blocked = (index: number): boolean => {
      const event = input.events[Number(input.surfaceNodes[index])]
      return event === undefined || event.type === 'system/message' || ownFoldSourceOf(event) !== undefined
    }
    if (counts.calls > counts.results && end < count - 1 && !blocked(end + 1)) { end += 1; continue }
    if (counts.results > counts.calls && start > 0 && !blocked(start - 1)) { start -= 1; continue }
    return finalizePlan(input, start, end, spans)
  }
  throw new Error('planFoldSpan: causal boundary alignment did not converge')
}

/** Return all raw events covered by normalized spans, in ascending seq order. */
export function eventsForSpans(events: readonly SessionEvent[], spans: readonly (readonly [number, number])[]): SessionEvent[] {
  const result: SessionEvent[] = []
  for (const [start, end] of normalizeSourceSpans(spans)) {
    for (let seq = start; seq <= end && seq < events.length; seq += 1) {
      const event = events[seq]
      if (event !== undefined) result.push(event)
    }
  }
  return result
}

/** Return raw events in supplied render order, deduping repeated seqs without numeric re-sorting. */
export function eventsForRenderSpans(events: readonly SessionEvent[], spans: readonly (readonly [number, number])[]): SessionEvent[] {
  const result: SessionEvent[] = []
  const seen = new Set<number>()
  for (const [rawStart, rawEnd] of spans) {
    const start = Number(rawStart)
    const end = Number(rawEnd)
    if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end < start) continue
    for (let seq = start; seq <= end && seq < events.length; seq += 1) {
      if (seen.has(seq)) continue
      const event = events[seq]
      if (event !== undefined) { seen.add(seq); result.push(event) }
    }
  }
  return result
}

export { eventSeqInSpans }
