/**
 * Read-only context ledger for the current Session surface.
 *
 * The projection is a pure fold over committed Session events. It never writes
 * a Session record: `wire.view` exposes layer-grouped accounting totals plus
 * `meterSegments`, the same model-visible context ordered for the user meter.
 *
 * Meter token estimates intentionally follow the installed dsh-context
 * plugin's content-block estimator (text length / 4, fixed per-block and tool
 * overhead, image grid fallback). This keeps the user-visible total aligned
 * with the host-side context inspector instead of our separately calibrated
 * solver estimates.
 */

import { z } from 'zod'
import type { SessionEvent } from '@deepseek-ai/dsh-session'
import { ownFoldSourceOf } from '../core/spans.js'
import {
  isInterimSegmentSource,
  lodLevelOfKind,
  segmentIdOf,
  type LodOwnSource,
} from '../types.js'

/** Client-visible projection key registered through `sessionProjections`. */
export const CONTEXT_LEDGER_PROJECTION_KEY = 'ctxlodLayers' as const
/** Bump whenever the persisted projection state changes shape. */
export const CONTEXT_LEDGER_STATE_VERSION = 2 as const

export type ContextLedgerNodeKind = 'raw' | 'system' | 'developer' | 'card'
export type ContextLedgerMeterKind = 'prompt' | 'raw' | 'lod'

export interface ContextLedgerNode {
  readonly seq: number
  /** Exact integer estimate of the token content this node contributes. */
  readonly tokens: number
  /** Original-text estimate retained for folded cards; zero for raw nodes. */
  readonly rawTokens: number
  readonly layer: number
  readonly kind: ContextLedgerNodeKind
  readonly id?: string
  readonly interim?: true
  readonly sourceMaxSeq?: number
}

export interface ContextLedgerState {
  readonly nodes: readonly ContextLedgerNode[]
  /** Current request header's tool-schema estimate. */
  readonly toolsTokens: number
  readonly contextWindow?: number
}

export interface ContextLedgerCard {
  readonly id: string
  readonly seq: number
  readonly tokens: number
  readonly rawTokens: number
  readonly interim?: true
}

export interface ContextLedgerLayer {
  readonly level: number
  readonly tokens: number
  /** Unfolded raw nodes for LOD0; cards for LOD1+ (including interim S-N cards). */
  readonly count: number
  readonly interimCount: number
  readonly rawTokens: number
  readonly cards: readonly ContextLedgerCard[]
}

/**
 * One contiguous same-kind run in model-visible context order. System prompt
 * and request-header tools share `prompt`; uncompressed messages and developer
 * injections share `raw`; folded cards keep their LOD level. Adjacent same-kind
 * pieces merge, while different kinds remain at their real context positions.
 */
export interface ContextLedgerMeterSegment {
  readonly key: string
  readonly meter: ContextLedgerMeterKind
  readonly layer: number
  readonly tokens: number
  readonly count: number
  /** Interim S-N cards inside a folded-card run. */
  readonly interimCount: number
  readonly firstId?: string
  readonly lastId?: string
}

/** JSON-safe value published to every Client attached to this Session. */
export interface ContextLedgerView {
  readonly version: 1
  readonly estimated: true
  /** Current model-visible surface estimate, including system and tools. */
  readonly totalTokens: number
  readonly contextWindow?: number
  readonly systemTokens: number
  readonly developerTokens: number
  readonly toolsTokens: number
  /** Model-visible slices in context order; colored and summed by the Client. */
  readonly meterSegments: readonly ContextLedgerMeterSegment[]
  /** Existing ctxlod levels in descending order, then LOD0 when it has nodes. */
  readonly layers: readonly ContextLedgerLayer[]
  readonly archivedRawTokens: number
  readonly surfaceCardTokens: number
  readonly savedTokens: number
  /** Saved fraction of the archived raw tokens, in percentage points. */
  readonly savedPercent: number
}

const nonNegativeNumber = z.number().finite().nonnegative()
const nonNegativeInteger = z.number().int().nonnegative()

const contextLedgerNodeSchema = z.object({
  seq: nonNegativeInteger,
  tokens: nonNegativeInteger,
  rawTokens: nonNegativeInteger,
  layer: nonNegativeInteger,
  kind: z.enum(['raw', 'system', 'developer', 'card']),
  id: z.string().optional(),
  interim: z.literal(true).optional(),
  sourceMaxSeq: nonNegativeInteger.optional(),
}).strict()

const contextLedgerStateSchema = z.object({
  nodes: z.array(contextLedgerNodeSchema),
  toolsTokens: nonNegativeInteger,
  contextWindow: z.number().int().positive().optional(),
}).strict()

const contextLedgerCardSchema = z.object({
  id: z.string(),
  seq: nonNegativeInteger,
  tokens: nonNegativeInteger,
  rawTokens: nonNegativeInteger,
  interim: z.literal(true).optional(),
}).strict()

const contextLedgerLayerSchema = z.object({
  level: nonNegativeInteger,
  tokens: nonNegativeInteger,
  count: nonNegativeInteger,
  interimCount: nonNegativeInteger,
  rawTokens: nonNegativeInteger,
  cards: z.array(contextLedgerCardSchema),
}).strict()

const contextLedgerMeterSegmentSchema = z.object({
  key: z.string(),
  meter: z.enum(['prompt', 'raw', 'lod']),
  layer: nonNegativeInteger,
  tokens: nonNegativeInteger,
  count: nonNegativeInteger,
  interimCount: nonNegativeInteger,
  firstId: z.string().optional(),
  lastId: z.string().optional(),
}).strict()

const contextLedgerViewSchema = z.object({
  version: z.literal(1),
  estimated: z.literal(true),
  totalTokens: nonNegativeInteger,
  contextWindow: z.number().int().positive().optional(),
  systemTokens: nonNegativeInteger,
  developerTokens: nonNegativeInteger,
  toolsTokens: nonNegativeInteger,
  meterSegments: z.array(contextLedgerMeterSegmentSchema),
  layers: z.array(contextLedgerLayerSchema),
  archivedRawTokens: nonNegativeInteger,
  surfaceCardTokens: nonNegativeInteger,
  savedTokens: nonNegativeInteger,
  savedPercent: z.number().finite().min(0).max(100),
}).strict()

function finiteNonNegative(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0
}

function validSeq(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0
}

function safeTokens(value: number): number {
  if (!Number.isFinite(value) || value <= 0) return 0
  const rounded = Math.ceil(value)
  return Number.isSafeInteger(rounded) ? rounded : 0
}

function stringLength(value: unknown): number {
  return typeof value === 'string' ? value.length : 0
}

/*
 * Image token estimate copied in behavior from dsh-context@0.97.0's
 * tokenizer-independent grid fallback. It only runs when an image attachment
 * exposes numeric dimensions; every failure falls back to JSON length / 4.
 */
const IMAGE_AREA = 295936

function floorDiv(left: number, right: number): number { return Math.floor(left / right) }
function ceilDiv(left: number, right: number): number { return Math.floor((left + right - 1) / right) }
function gridTokens(height: number, width: number): number { return height * (width + 1) + 2 }
function gridCells(pixels: number): number { return ceilDiv(floorDiv(pixels, 14), 3) }
function gridAtArea(height: number, width: number, limit: number): {
  gridHeight: number
  gridWidth: number
  bestHeight: number
  bestWidth: number
  numTokens: number
} {
  const ratio = height / width
  const scaled = Math.sqrt((limit - 2) / ratio + 0.25) - 0.5
  const scaledHeight = scaled * ratio
  let bestHeight: number
  let bestWidth: number
  if (scaled < 1) {
    const rows = floorDiv(limit - 2, 2)
    bestWidth = 42
    bestHeight = rows * 42
  } else if (scaledHeight < 1) {
    bestWidth = (floorDiv(limit - 2, 1) - 1) * 42
    bestHeight = 42
  } else {
    const columns = Math.trunc(scaled)
    const rows = Math.trunc(scaledHeight)
    const scale = Math.min(columns * 42 / width, rows * 42 / height)
    bestWidth = Math.trunc(width * scale / 14) * 14
    bestHeight = Math.trunc(height * scale / 14) * 14
  }
  const heightCells = gridCells(bestHeight)
  const widthCells = gridCells(bestWidth)
  return {
    gridHeight: heightCells,
    gridWidth: widthCells,
    bestHeight,
    bestWidth,
    numTokens: gridTokens(heightCells, widthCells),
  }
}

function fittedImageGrid(width: number, height: number): {
  gridHeight: number
  gridWidth: number
  bestHeight: number
  bestWidth: number
  numTokens: number
} {
  let scaledWidth = width
  let scaledHeight = height
  const area = scaledWidth * scaledHeight
  if (area < IMAGE_AREA && area > 0) {
    const scale = Math.sqrt(IMAGE_AREA / area)
    scaledWidth = Math.trunc(scaledWidth * scale)
    scaledHeight = Math.trunc(scaledHeight * scale)
  }
  const alignedWidth = ceilDiv(scaledWidth, 14) * 14
  const alignedHeight = ceilDiv(scaledHeight, 14) * 14
  const initial = {
    gridHeight: gridCells(alignedHeight),
    gridWidth: gridCells(alignedWidth),
    bestHeight: alignedHeight,
    bestWidth: alignedWidth,
    numTokens: gridTokens(gridCells(alignedHeight), gridCells(alignedWidth)),
  }
  if (initial.numTokens <= 1024) return initial
  const limited = gridAtArea(scaledHeight, scaledWidth, 1024)
  if (limited.numTokens > 1024) throw new Error('image token grid does not fit')
  return limited
}

function sameImageGrid(
  left: ReturnType<typeof fittedImageGrid>,
  right: ReturnType<typeof fittedImageGrid>,
): boolean {
  return left.gridHeight === right.gridHeight
    && left.gridWidth === right.gridWidth
    && left.bestHeight === right.bestHeight
    && left.bestWidth === right.bestWidth
    && left.numTokens === right.numTokens
}

function imageTokens(width: number, height: number): number | null {
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) return null
  try {
    let current = fittedImageGrid(width, height)
    for (let iteration = 1; iteration < 10; iteration += 1) {
      const next = fittedImageGrid(current.bestWidth, current.bestHeight)
      if (sameImageGrid(current, next)) return current.numTokens
      current = next
    }
    return null
  } catch {
    return null
  }
}

function toolCallTokens(block: Record<string, unknown>): number {
  return Math.ceil(stringLength(block.name) / 4)
    + Math.ceil(stringLength(block.arguments) / 4)
    + 4
}

function contentBlockTokens(block: unknown): number {
  if (block === null || typeof block !== 'object') return 4
  const value = block as Record<string, unknown>
  switch (value.type) {
    case 'text':
    case 'reasoning':
      return stringLength(value.text) === 0 ? 4 : Math.ceil(stringLength(value.text) / 4) + 4
    case 'tool-call':
      return toolCallTokens(value)
    case 'image': {
      const attachment = value.attachment
      const dimensions = attachment !== null && typeof attachment === 'object'
        ? attachment as { width?: unknown; height?: unknown }
        : undefined
      const estimated = dimensions !== undefined
        && typeof dimensions.width === 'number'
        && typeof dimensions.height === 'number'
        ? imageTokens(dimensions.width, dimensions.height)
        : null
      if (estimated !== null) return estimated + 4
      try {
        return Math.ceil(JSON.stringify(value).length / 4) + 4
      } catch {
        return 4
      }
    }
    default: {
      try {
        const serialized = JSON.stringify(value)
        return 4 + Math.ceil((typeof serialized === 'string' ? serialized.length : 0) / 4)
      } catch {
        return 4
      }
    }
  }
}

/** dsh-context `xe`: sum per-block estimates, then one message envelope (+4). */
function messageContentTokens(
  content: unknown,
  zeroWhenEmpty: boolean,
): number {
  if (zeroWhenEmpty && (!Array.isArray(content) || content.length === 0)) return 0
  let total = 0
  if (Array.isArray(content)) {
    for (const block of content) total += contentBlockTokens(block)
  }
  return safeTokens(total + 4)
}

/** dsh-context `I`: system blocks use trimmed text lengths and one shared envelope. */
function systemContentTokens(content: unknown): number {
  if (!Array.isArray(content)) return 0
  let total = 0
  for (const block of content) {
    const value = block !== null && typeof block === 'object'
      ? block as { type?: unknown; text?: unknown }
      : undefined
    if (value?.type === 'text' && typeof value.text === 'string') {
      const length = value.text.trim().length
      if (length === 0) continue
      if (total > 0) total += 2
      total += length
      continue
    }
    try {
      const serialized = JSON.stringify(block)
      if (typeof serialized !== 'string' || serialized.length === 0) continue
      if (total > 0) total += 2
      total += serialized.length
    } catch {
      // Non-serializable blocks contribute nothing, matching dsh-context.
    }
  }
  // dsh-token-meter counts an empty (or whitespace-only) system message as
  // zero. Treating it as one envelope (+4) made an otherwise empty session
  // render a bogus "4 tokens / 100%" meter.
  return total === 0 ? 0 : safeTokens(Math.ceil(total / 4) + 4)
}

function toolsTokensOf(header: unknown): number {
  if (header === null || typeof header !== 'object' || Array.isArray(header)) return 0
  const tools = (header as { tools?: unknown }).tools
  if (!Array.isArray(tools) || tools.length === 0) return 0
  try {
    const text = JSON.stringify(tools)
    return safeTokens(Math.ceil(text.length / 4) + 4)
  } catch {
    return 0
  }
}

const TOKEN_NODE_TYPES = new Set([
  'system/message',
  'developer/message',
  'user/message',
  'assistant/message',
  'tool/result',
])

function eventType(event: SessionEvent): string {
  return String((event as unknown as { type?: unknown }).type ?? '')
}

function eventData(event: SessionEvent): unknown {
  return (event as unknown as { data?: unknown }).data
}

function eventSurfaceOp(event: SessionEvent): unknown {
  return (event as unknown as { surfaceOp?: unknown }).surfaceOp
}

/** Support both `{ message }` envelopes and user/developer top-level content. */
function messageOf(event: SessionEvent, type: string): {
  content?: unknown
  source?: unknown
} | undefined {
  const data = eventData(event)
  if (data === null || typeof data !== 'object' || Array.isArray(data)) return undefined
  const record = data as { message?: unknown; content?: unknown; source?: unknown }
  if (record.message !== null && typeof record.message === 'object' && !Array.isArray(record.message)) {
    return record.message as { content?: unknown; source?: unknown }
  }
  if (type === 'user/message' || type === 'developer/message' || type === 'system/message') {
    return { content: record.content, source: record.source }
  }
  return undefined
}

function maxSourceSeq(source: LodOwnSource, fallback: number): number {
  let max = fallback
  if (validSeq(source.coveredMaxSeq)) max = Math.max(max, source.coveredMaxSeq)
  if (Array.isArray(source.sourceSpans)) {
    for (const span of source.sourceSpans) {
      if (!Array.isArray(span)) continue
      const end = span[1]
      if (validSeq(end)) max = Math.max(max, end)
    }
  }
  return max
}

function cardIdOf(source: LodOwnSource): string | undefined {
  if (isInterimSegmentSource(source)) {
    return segmentIdOf(source)?.trim() || undefined
  }
  if ('cardId' in source && typeof source.cardId === 'string') {
    return source.cardId.trim() || undefined
  }
  return undefined
}

function layerOfSource(source: LodOwnSource): number {
  if (isInterimSegmentSource(source)) return 1
  return lodLevelOfKind(source.kind) ?? (validSeq(source.level) && source.level >= 1 ? source.level : 1)
}

function cardNodeOf(event: SessionEvent, source: LodOwnSource): ContextLedgerNode {
  const seq = validSeq(event.seq) ? event.seq : 0
  const level = layerOfSource(source)
  const id = cardIdOf(source)
  const interim = isInterimSegmentSource(source)
  const message = messageOf(event, eventType(event))
  const tokens = messageContentTokens(message?.content, false)
  return {
    seq,
    tokens,
    rawTokens: safeTokens(typeof source.rawTokens === 'number' ? source.rawTokens : 0),
    layer: level,
    kind: 'card',
    ...(id === undefined ? {} : { id }),
    ...(interim ? { interim: true as const } : {}),
    sourceMaxSeq: maxSourceSeq(source, seq),
  }
}

function regularNodeOf(event: SessionEvent, type: string): ContextLedgerNode {
  const seq = validSeq(event.seq) ? event.seq : 0
  let kind: ContextLedgerNodeKind = 'raw'
  if (type === 'system/message') kind = 'system'
  else if (type === 'developer/message') kind = 'developer'
  const message = messageOf(event, type)
  let tokens = 0
  if (type === 'system/message') tokens = systemContentTokens(message?.content)
  else if (type === 'assistant/message' || type === 'developer/message') {
    tokens = messageContentTokens(message?.content, true)
  } else {
    tokens = messageContentTokens(message?.content, false)
  }
  return {
    seq,
    tokens,
    rawTokens: 0,
    layer: 0,
    kind,
  }
}

/** Pure event node classification used by the fold and by direct unit tests. */
export function contextLedgerNodeOf(event: SessionEvent): ContextLedgerNode | undefined {
  const own = ownFoldSourceOf(event)
  if (own !== undefined) return cardNodeOf(event, own)
  const type = eventType(event)
  if (!TOKEN_NODE_TYPES.has(type)) return undefined
  return regularNodeOf(event, type)
}

/**
 * Pure transition over one committed event. Unrelated events return the exact
 * same state reference, as required by the Session projection drive.
 */
export function applyContextLedgerEvent(
  state: ContextLedgerState,
  event: SessionEvent,
): ContextLedgerState {
  const type = eventType(event)

  if (type === 'request/header') {
    const data = eventData(event)
    const header = data !== null && typeof data === 'object' && !Array.isArray(data)
      ? (data as { header?: unknown }).header
      : undefined
    const nextTools = toolsTokensOf(header)
    return Object.is(nextTools, state.toolsTokens) ? state : { ...state, toolsTokens: nextTools }
  }

  if (type === 'request/context') {
    const data = eventData(event)
    const raw = data !== null && typeof data === 'object' && !Array.isArray(data)
      ? (data as { contextWindow?: unknown }).contextWindow
      : undefined
    if (!validSeq(raw) || raw <= 0) {
      if (state.contextWindow === undefined) return state
      const { contextWindow: _removed, ...rest } = state
      return rest
    }
    return state.contextWindow === raw ? state : { ...state, contextWindow: raw }
  }

  const op = eventSurfaceOp(event)
  if (op === 'append') {
    const node = contextLedgerNodeOf(event)
    return node === undefined ? state : { ...state, nodes: [...state.nodes, node] }
  }
  if (op !== null && typeof op === 'object' && !Array.isArray(op)) {
    const replace = op as { op?: unknown; startSeq?: unknown; endSeq?: unknown }
    if (replace.op !== 'replace' || !validSeq(replace.startSeq) || !validSeq(replace.endSeq)) return state
    // A surface replacement is positional, not a numeric seq interval. A
    // delayed fold can legitimately replace nodes whose seq order is reversed
    // (the earlier turn was committed later); DSH still accepts the operation.
    // Locate the endpoints by their current surface indexes instead.
    const startIndex = state.nodes.findIndex(node => node.seq === replace.startSeq)
    const endIndex = startIndex < 0
      ? -1
      : state.nodes.findIndex((node, index) => index >= startIndex && node.seq === replace.endSeq)
    if (startIndex < 0 || endIndex < startIndex) return state
    const nextNodes = state.nodes.slice()
    const replacement = contextLedgerNodeOf(event)
    nextNodes.splice(
      startIndex,
      endIndex - startIndex + 1,
      ...(replacement === undefined ? [] : [replacement]),
    )
    return { ...state, nodes: nextNodes }
  }

  return state
}

function emptyLayer(level: number): {
  tokens: number
  count: number
  interimCount: number
  rawTokens: number
  cards: ContextLedgerCard[]
} {
  return { tokens: 0, count: 0, interimCount: 0, rawTokens: 0, cards: [] }
}

function meterKindOf(node: ContextLedgerNode): ContextLedgerMeterKind {
  if (node.kind === 'card') return 'lod'
  if (node.kind === 'system' || node.kind === 'developer') return 'prompt'
  return 'raw'
}

/** Materialize the Client-visible estimate from the fold state. */
export function contextLedgerView(state: ContextLedgerState): ContextLedgerView {
  const layers = new Map<number, ReturnType<typeof emptyLayer>>()
  const meterSegments: ContextLedgerMeterSegment[] = []
  const toolsTokens = safeTokens(state.toolsTokens)
  let toolsPlaced = false
  const appendMeterPiece = (
    key: string,
    meter: ContextLedgerMeterKind,
    layer: number,
    tokens: number,
    id?: string,
    interim = false,
  ): void => {
    if (tokens <= 0) return
    const last = meterSegments[meterSegments.length - 1]
    if (last !== undefined && last.meter === meter && last.layer === layer) {
      meterSegments[meterSegments.length - 1] = {
        ...last,
        tokens: last.tokens + tokens,
        count: last.count + 1,
        interimCount: last.interimCount + (interim ? 1 : 0),
        ...(id === undefined ? {} : {
          ...(last.firstId === undefined ? { firstId: id } : {}),
          lastId: id,
        }),
      }
      return
    }
    meterSegments.push({
      key,
      meter,
      layer,
      tokens,
      count: 1,
      interimCount: interim ? 1 : 0,
      ...(id === undefined ? {} : { firstId: id, lastId: id }),
    })
  }
  const placeTools = (): void => {
    if (toolsPlaced || toolsTokens <= 0) return
    appendMeterPiece('tools', 'prompt', 0, toolsTokens)
    toolsPlaced = true
  }
  let systemTokens = 0
  let developerTokens = 0
  let totalTokens = 0
  let archivedRawTokens = 0
  let surfaceCardTokens = 0

  for (const node of state.nodes) {
    // Tool schemas belong to the request header, before the conversation
    // messages. Leading system messages stay ahead of them in model order.
    if (node.kind !== 'system') placeTools()
    const tokens = safeTokens(node.tokens)
    totalTokens += tokens
    const meter = meterKindOf(node)
    const meterLayer = node.kind === 'card' ? node.layer : 0
    appendMeterPiece(
      (node.kind === 'card' ? 'card:' : 'node:') + String(node.seq),
      meter,
      meterLayer,
      tokens,
      node.kind === 'card' ? node.id : undefined,
      node.kind === 'card' && node.interim === true,
    )
    if (node.kind === 'system') {
      systemTokens += tokens
      continue
    }
    if (node.kind === 'developer') {
      developerTokens += tokens
      continue
    }
    const bucket = layers.get(node.layer) ?? emptyLayer(node.layer)
    layers.set(node.layer, bucket)
    bucket.tokens += tokens
    if (node.kind === 'card') {
      const rawTokens = safeTokens(node.rawTokens)
      archivedRawTokens += rawTokens
      surfaceCardTokens += tokens
      bucket.rawTokens += rawTokens
      bucket.count += 1
      if (node.interim === true) bucket.interimCount += 1
      bucket.cards.push({
        id: node.id ?? ('L' + String(node.layer)),
        seq: node.seq,
        tokens,
        rawTokens,
        ...(node.interim === true ? { interim: true as const } : {}),
      })
    } else {
      bucket.count += 1
    }
  }

  placeTools()
  totalTokens += toolsTokens
  const savedTokens = Math.max(0, archivedRawTokens - surfaceCardTokens)
  const savedPercent = archivedRawTokens > 0
    ? Math.round(Math.max(0, Math.min(100, savedTokens / archivedRawTokens * 100)) * 10) / 10
    : 0
  const orderedLayers: ContextLedgerLayer[] = [...layers.entries()]
    .sort(([left], [right]) => right - left)
    .map(([level, bucket]) => ({
      level,
      tokens: bucket.tokens,
      count: bucket.count,
      interimCount: bucket.interimCount,
      rawTokens: bucket.rawTokens,
      cards: bucket.cards,
    }))

  return {
    version: 1,
    estimated: true,
    totalTokens,
    ...(state.contextWindow === undefined ? {} : { contextWindow: state.contextWindow }),
    systemTokens,
    developerTokens,
    toolsTokens,
    meterSegments,
    layers: orderedLayers,
    archivedRawTokens,
    surfaceCardTokens,
    savedTokens,
    savedPercent,
  }
}

/** Host-side projection definition registered with `ctx.sessionProjections`. */
export const contextLedgerProjectionDefinition = {
  key: CONTEXT_LEDGER_PROJECTION_KEY,
  stateVersion: CONTEXT_LEDGER_STATE_VERSION,
  stateSchema: contextLedgerStateSchema,
  init: (): ContextLedgerState => ({ nodes: [], toolsTokens: 0 }),
  apply: applyContextLedgerEvent,
  wire: {
    viewSchema: contextLedgerViewSchema,
    view: contextLedgerView,
    // This is an on-demand inspector projection, not session-list summary
    // material. Keep its full cards/meter payload out of the sidebar index.
    summary: false,
  },
} as const

/** Keep a defensive parser exported for hosts and tests that consume the wire view. */
export function parseContextLedgerView(value: unknown): ContextLedgerView {
  return contextLedgerViewSchema.parse(value)
}
