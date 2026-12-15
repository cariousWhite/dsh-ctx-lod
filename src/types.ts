/** Shared public types and constants for dsh-ctx-lod. */

/** Maximum number of events returned by one `ctx_recall` call. */
export const MAX_SEQ_EVENTS = 20
/** Default number of events returned by one `ctx_recall` call. */
export const DEFAULT_SEQ_EVENTS = 10
/** Hard cap on text characters in one `ctx_recall` page (JS string length, UTF-16 code units). */
export const MAX_PAGE_CHARS = 16_384
/** Hard cap on real image blocks attached to one `ctx_recall` page. */
export const MAX_IMAGES = 4
/** Cap on how many unique seqs a single seq expression may expand to. */
export const MAX_REQUESTED_SEQS = 1000
/** How far past the selected call window the first pairing read looks. */
export const PAIR_LOOKAHEAD_EVENTS = 200
/** Chunk size used only when an unresolved callId must be searched past the first pairing window. */
export const PAIR_EXTENSION_CHUNK_EVENTS = 256

export type RecallInclude = 'text' | 'reasoning' | 'tool_call' | 'tool_result' | 'image'
export const RECALL_INCLUDE_VALUES: readonly RecallInclude[] = [
  'text',
  'reasoning',
  'tool_call',
  'tool_result',
  'image',
]

/** Recursive LOD level name (`lod1`, `lod2`, `lod3`, ...). */
export type LodLevel = `lod${number}`
/** Recursive frozen fold source kind (`ctxlod-lod1`, `ctxlod-lod2`, ...). */
export type LodSourceKind = `ctxlod-lod${number}`

const LOD_KIND_PATTERN = /^ctxlod-lod([1-9]\d*)$/
const LOD_LEVEL_PATTERN = /^lod([1-9]\d*)$/

export function lodLevelOfKind(kind: unknown): number | undefined {
  if (typeof kind !== 'string') return undefined
  const match = LOD_KIND_PATTERN.exec(kind)
  if (match === null) return undefined
  const level = Number(match[1])
  return Number.isSafeInteger(level) && level >= 1 ? level : undefined
}

export function lodLevelOfName(name: unknown): number | undefined {
  if (typeof name !== 'string') return undefined
  const match = LOD_LEVEL_PATTERN.exec(name)
  if (match === null) return undefined
  const level = Number(match[1])
  return Number.isSafeInteger(level) && level >= 1 ? level : undefined
}

export function lodKindForLevel(level: number): LodSourceKind {
  return ('ctxlod-lod' + String(level)) as LodSourceKind
}

export function lodNameForLevel(level: number): LodLevel {
  return ('lod' + String(level)) as LodLevel
}

/** Metadata frozen into `event.data.source` on a ctxlod replacement user/message. */
export interface LodFoldSource {
  readonly kind: LodSourceKind
  readonly form: 'notice'
  /** Required by the host's `ContextFormed` notice form. */
  readonly summary: string
  readonly schemaVersion: 1
  readonly configHash: string
  readonly coveredMinSeq: number
  readonly coveredMaxSeq: number
  readonly sourceSpans: readonly (readonly [number, number])[]
  readonly parentFoldSeqs?: readonly number[]
  readonly rawTokens: number
  readonly cardTokens: number
  readonly nodeCount: number
}

/**
 * Immutable higher-LOD brick supplied by the pre-baker. Its text is committed
 * verbatim once; the solver only selects exact contiguous coverage and never
 * renders or rewrites artifact text.
 */
export interface LodArtifact {
  readonly id: string
  readonly level: number
  readonly text: string
  /** Baseline three-class token estimate; the host prices it through route k. */
  readonly cardTokens: number
  readonly rawTokens?: number
  readonly sourceSpans: readonly (readonly [number, number])[]
  readonly parentFoldSeqs?: readonly number[]
}

/** Sidecar payload for one validated, immutable higher-LOD artifact. */
export interface LodArtifactRecord {
  readonly schemaVersion: 1
  readonly id: string
  readonly level: number
  readonly text: string
  readonly cardTokens: number
  readonly rawTokens: number
  readonly sourceSpans: readonly (readonly [number, number])[]
  readonly parentFoldSeqs: readonly number[]
  readonly contentHash: string
}

/** Sidecar marker proving a session was admitted while this plugin was active. */
export interface CtxlodStateRecord {
  readonly schemaVersion: 1
  readonly managed: true
  readonly activeConfigHash: string
}

export type FoldedInfo = {
  readonly seq: number
  readonly level: LodLevel
}

export type RecallImageMediaType = 'image/png' | 'image/jpeg' | 'image/webp' | 'image/gif'

/** Plain JSON image metadata declared by the recall output schema and replayed as an image block. */
export interface RecallImage {
  readonly seq: number
  readonly attachmentId: string
  readonly mediaType: RecallImageMediaType
  readonly bytes: number
  readonly width: number
  readonly height: number
  readonly name?: string
}

/** Frozen provenance of a visible historical ctxlod card returned by ctx_recall. */
export interface RecallCardInfo {
  /** `lod1`, `lod2`, ... derived from the card event's ctxlod source kind. */
  readonly level: LodLevel
  /** Original source intervals covered by this card, sorted and merged. */
  readonly sourceSpans: [number, number][]
  /** Direct lower-level card seqs absorbed by this card; empty for LOD1. */
  readonly parentFoldSeqs: number[]
}

export interface RecallEventMeta {
  readonly seq: number
  readonly type: string
  readonly status: 'live' | 'folded'
  readonly folded?: FoldedInfo
  readonly card?: RecallCardInfo
}

export interface RecallResult {
  status: 'live' | 'folded'
  folded?: FoldedInfo
  truncated: boolean
  nextSeq?: number
  nextOffset?: number
  nextOffsetSeq?: number
  events: RecallEventMeta[]
  images: RecallImage[]
  text: string
}

export interface RecallArgs {
  seq: string
  offset?: number
  limit?: number
  grep?: string
  include?: RecallInclude[]
}

declare module '@deepseek-ai/dsh-llm' {
  interface MessageSourceMap {
    [kind: `ctxlod-lod${number}`]: LodFoldSource
  }
}

declare module '@deepseek-ai/dsh-session/types' {
  interface PluginRecordMap {
    'plugin:ctxlod/state': CtxlodStateRecord
    'plugin:ctxlod/artifact': LodArtifactRecord
  }
}

declare module '@deepseek-ai/dsh-llm/types' {
  interface LlmRequestPurposeMap {
    'ctxlod-lod2': true
    'ctxlod-exp-turn-summary': true
  }
}
