/**
 * Read-only context ledger for the current Session surface.
 *
 * The projection is a pure fold over committed Session events. It never writes
 * a Session record: `wire.view` exposes layer-grouped accounting totals plus
 * `meterSegments`, the same model-visible context ordered for the user meter.
 */

import { z } from 'zod'
import type { SessionEvent } from '@deepseek-ai/dsh-session'
import {
  DEFAULT_K_MAX,
  DEFAULT_K_MIN,
} from '../core/token-calibrator.js'
import { rawEventText } from '../core/lod1.js'
import { ownFoldSourceOf } from '../core/spans.js'
import { weightedTokens } from '../core/tokens.js'
import {
  isInterimSegmentSource,
  lodLevelOfKind,
  segmentIdOf,
  type LodOwnSource,
} from '../types.js'

/** Client-visible projection key registered through `sessionProjections`. */
export const CONTEXT_LEDGER_PROJECTION_KEY = 'ctxlodLayers' as const
export const CONTEXT_LEDGER_STATE_VERSION = 1 as const

export type ContextLedgerNodeKind = 'raw' | 'system' | 'developer' | 'card'

export interface ContextLedgerNode {
  readonly seq: number
  /** Unrounded character-class units, scaled by the current calibration factor in the view. */
  readonly units: number
  /** Unrounded original-text units for card savings; zero for non-card nodes. */
  readonly rawUnits: number
  readonly layer: number
  readonly kind: ContextLedgerNodeKind
  readonly id?: string
  readonly interim?: true
  readonly sourceMaxSeq?: number
}

export interface ContextLedgerState {
  readonly nodes: readonly ContextLedgerNode[]
  readonly k: number
  readonly toolsUnits: number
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
  /** Unfolded nodes for LOD0; cards for LOD1+ (including interim S-N cards). */
  readonly count: number
  readonly interimCount: number
  readonly rawTokens: number
  readonly cards: readonly ContextLedgerCard[]
}

/**
 * One contiguous layer run in model-visible context order. Adjacent
 * uncompressed system/tools/developer/raw pieces form layer-0 runs at their
 * real positions; adjacent cards of one LOD level form that level's run.
 * Content types never split a run, and the Client draws these runs directly.
 */
export interface ContextLedgerMeterSegment {
  readonly key: string
  readonly layer: number
  readonly tokens: number
  /** Surface nodes (or the one tool-schema piece) contributing to this run. */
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
  /** Current model-visible surface estimate, including tool schemas. */
  readonly totalTokens: number
  readonly contextWindow?: number
  readonly systemTokens: number
  readonly developerTokens: number
  readonly toolsTokens: number
  /** Model-visible slices in context order; uncompressed slices are layer 0. */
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
  units: nonNegativeNumber,
  rawUnits: nonNegativeNumber,
  layer: nonNegativeInteger,
  kind: z.enum(['raw', 'system', 'developer', 'card']),
  id: z.string().optional(),
  interim: z.literal(true).optional(),
  sourceMaxSeq: nonNegativeInteger.optional(),
}).strict()

const contextLedgerStateSchema = z.object({
  nodes: z.array(contextLedgerNodeSchema),
  k: z.number().finite().positive(),
  toolsUnits: nonNegativeNumber,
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

/** Price unrounded units with the same ceil semantics as TokenCalibrator. */
function price(units: number, k: number): number {
  if (!Number.isFinite(units) || units <= 0 || !Number.isFinite(k) || k <= 0) return 0
  const value = Math.ceil(units * k)
  return Number.isSafeInteger(value) ? value : 0
}

function eventType(event: SessionEvent): string {
  return String((event as unknown as { type?: unknown }).type ?? '')
}

function eventSurfaceOp(event: SessionEvent): unknown {
  return (event as unknown as { surfaceOp?: unknown }).surfaceOp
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
  return {
    seq,
    units: finiteNonNegative(source.cardTokens) ? source.cardTokens : 0,
    rawUnits: finiteNonNegative(source.rawTokens) ? source.rawTokens : 0,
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
  const units = weightedTokens(rawEventText(event))
  return {
    seq,
    units: finiteNonNegative(units) ? units : 0,
    rawUnits: 0,
    layer: 0,
    kind,
  }
}

/** Pure event node classification used by the fold and by direct unit tests. */
export function contextLedgerNodeOf(event: SessionEvent): ContextLedgerNode {
  const own = ownFoldSourceOf(event)
  if (own !== undefined) return cardNodeOf(event, own)
  return regularNodeOf(event, eventType(event))
}

function toolsUnitsOf(header: unknown): number {
  if (header === null || typeof header !== 'object' || Array.isArray(header)) return 0
  const tools = (header as { tools?: unknown }).tools
  if (!Array.isArray(tools) || tools.length === 0) return 0
  try {
    const text = JSON.stringify(tools)
    return Math.ceil(text.length / 4) + 4
  } catch {
    return 0
  }
}

function calibrationFactorOf(event: SessionEvent): number | undefined {
  const data = (event as unknown as { data?: unknown }).data
  if (data === null || typeof data !== 'object' || Array.isArray(data)) return undefined
  const record = data as { schemaVersion?: unknown; managed?: unknown; calibrationK?: unknown }
  if (record.schemaVersion !== 1 || record.managed !== true) return undefined
  if (!finiteNonNegative(record.calibrationK) || record.calibrationK <= 0) return undefined
  return Math.min(DEFAULT_K_MAX, Math.max(DEFAULT_K_MIN, record.calibrationK))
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

  if (type === 'plugin:ctxlod/state') {
    const nextK = calibrationFactorOf(event)
    return nextK === undefined || Object.is(nextK, state.k) ? state : { ...state, k: nextK }
  }

  if (type === 'request/header') {
    const data = (event as unknown as { data?: unknown }).data
    const header = data !== null && typeof data === 'object' && !Array.isArray(data)
      ? (data as { header?: unknown }).header
      : undefined
    const nextUnits = toolsUnitsOf(header)
    return Object.is(nextUnits, state.toolsUnits) ? state : { ...state, toolsUnits: nextUnits }
  }

  if (type === 'request/context') {
    const data = (event as unknown as { data?: unknown }).data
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
    return { ...state, nodes: [...state.nodes, contextLedgerNodeOf(event)] }
  }
  if (op !== null && typeof op === 'object' && !Array.isArray(op)) {
    const replace = op as { op?: unknown; startSeq?: unknown; endSeq?: unknown }
    if (replace.op !== 'replace' || !validSeq(replace.startSeq) || !validSeq(replace.endSeq)) return state
    if (replace.endSeq < replace.startSeq) return state
    const startIndex = state.nodes.findIndex(node => node.seq === replace.startSeq)
    const endIndex = startIndex < 0
      ? -1
      : state.nodes.findIndex((node, index) => index >= startIndex && node.seq === replace.endSeq)
    if (startIndex < 0 || endIndex < startIndex) return state
    const nextNodes = state.nodes.slice()
    nextNodes.splice(startIndex, endIndex - startIndex + 1, contextLedgerNodeOf(event))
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

/** Materialize the Client-visible estimate from the fold state. */
export function contextLedgerView(state: ContextLedgerState): ContextLedgerView {
  const k = finiteNonNegative(state.k) && state.k > 0 ? state.k : 1
  const layers = new Map<number, ReturnType<typeof emptyLayer>>()
  const meterSegments: ContextLedgerMeterSegment[] = []
  const toolsTokens = price(state.toolsUnits, k)
  let toolsPlaced = false
  const appendMeterPiece = (
    key: string,
    layer: number,
    tokens: number,
    id?: string,
    interim = false,
  ): void => {
    if (tokens <= 0) return
    const last = meterSegments[meterSegments.length - 1]
    if (last !== undefined && last.layer === layer) {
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
      layer,
      tokens,
      count: 1,
      interimCount: interim ? 1 : 0,
      ...(id === undefined ? {} : { firstId: id, lastId: id }),
    })
  }
  const placeTools = (): void => {
    if (toolsPlaced || toolsTokens <= 0) return
    appendMeterPiece('tools', 0, toolsTokens)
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
    const tokens = price(node.units, k)
    totalTokens += tokens
    appendMeterPiece(
      (node.kind === 'card' ? 'card:' : 'node:') + String(node.seq),
      node.kind === 'card' ? node.layer : 0,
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
      const rawTokens = price(node.rawUnits, k)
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
  init: (): ContextLedgerState => ({ nodes: [], k: 1, toolsUnits: 0 }),
  apply: applyContextLedgerEvent,
  wire: {
    viewSchema: contextLedgerViewSchema,
    view: contextLedgerView,
  },
} as const

/** Keep a defensive parser exported for hosts and tests that consume the wire view. */
export function parseContextLedgerView(value: unknown): ContextLedgerView {
  return contextLedgerViewSchema.parse(value)
}
