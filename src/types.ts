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

/** Stable short id of one archived media occurrence, e.g. `M-1`. */
export interface LodMediaRef {
  readonly mediaId: string
  readonly seq: number
  readonly attachmentId: string
  readonly mime?: string
}

export interface LodSkillRef {
  readonly seq: number
  readonly name: string
}

export interface LodFileRef {
  readonly seq: number
  readonly path: string
}

/** Deterministic contiguous short-id range summary for one lower level. */
export interface LodDescendantRange {
  readonly level: number
  readonly firstId: string
  readonly lastId: string
}

export interface LodDirective {
  readonly seq?: number
  readonly rule: string
}

/** Recursive LOD level name (`lod1`, `lod2`, `lod3`, ...). */
export type LodLevel = `lod${number}`
/** Recursive frozen fold source kind (`ctxlod-lod1`, `ctxlod-lod2`, ...). */
export type LodSourceKind = `ctxlod-lod${number}`
/** Dedicated interim segment source kind: never consumes an L1 ordinal. */
export const LOD_SEGMENT_SOURCE_KIND = 'ctxlod-segment' as const
export type LodSegmentSourceKind = typeof LOD_SEGMENT_SOURCE_KIND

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

/** Provenance shared by every ctxlod replacement user/message. */
export interface LodCardSourceBase {
  readonly form: 'notice'
  /**
   * Required by the host's `ContextFormed` notice form. New records store a
   * concise, one-line fold receipt here (id, coverage, token ratio, summary
   * and gravity status). DSH keeps replacement-surface copies model-only, so
   * the plugin's Client conversation projection reads this field to render the
   * separate user-visible receipt card. Legacy records may still contain their
   * original summary text.
   */
  readonly summary: string
  readonly schemaVersion: 1
  readonly configHash: string
  readonly coveredMinSeq: number
  readonly coveredMaxSeq: number
  readonly sourceSpans: readonly (readonly [number, number])[]
  /** Present only for an intra-turn interim segment (new and legacy records). */
  readonly stage?: 'in-turn-segment'
  readonly mediaRefs?: readonly LodMediaRef[]
  readonly skills?: readonly LodSkillRef[]
  readonly files?: readonly LodFileRef[]
  readonly rawTokens: number
  readonly cardTokens: number
  readonly nodeCount: number
  /** True when this frozen LOD1 card embeds a ready turn self-summary. */
  readonly hasTurnSummary?: boolean
}

/** Metadata frozen into `event.data.source` on a formal ctxlod replacement user/message. */
export interface LodFoldSource extends LodCardSourceBase {
  readonly kind: LodSourceKind
  /** Stable short archive id (`L1-1`, `L2-1`, ...), persisted on the replacement event. */
  readonly cardId?: string
  /** Numeric LOD level, mirrored from `kind` for structured drill-down. */
  readonly level?: number
  readonly parentFoldSeqs?: readonly number[]
  readonly childCardIds?: readonly string[]
  readonly descendantRanges?: readonly LodDescendantRange[]
  /** Structured model-authored rules for LOD2+ only. */
  readonly directives?: readonly LodDirective[]
  /** Raw model-authored narrative summary retained for LOD2+ provenance. */
  readonly modelSummary?: string
}

/**
 * Metadata for an intra-turn interim segment (`ctxlod-segment`). It is only a
 * temporary pressure-relief card: it never owns an `L1-N` ordinal and is not an
 * independent LOD1-layer card for quota accounting.
 */
export interface LodSegmentSource extends LodCardSourceBase {
  readonly kind: LodSegmentSourceKind
  /** Internal label such as `S1-1`; never an L1 ordinal. */
  readonly segmentId: string
  /** Always 1 for shared recall classification; not an L1 card id. */
  readonly level: 1
  readonly stage: 'in-turn-segment'
  /** Turn (turn/start seq) whose open phase produced this interim segment. */
  readonly turnStartSeq?: number
  readonly turnEndSeq?: number
}

export type LodOwnSource = LodFoldSource | LodSegmentSource

/** True for `ctxlod-segment` and legacy `ctxlod-lod1` + `stage` interim cards. */
export function isInterimSegmentSource(source: LodOwnSource): boolean {
  return source.kind === LOD_SEGMENT_SOURCE_KIND || source.stage === 'in-turn-segment'
}

export function segmentIdOf(source: LodOwnSource): string | undefined {
  return source.kind === LOD_SEGMENT_SOURCE_KIND ? source.segmentId : undefined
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
  readonly cardId?: string
  readonly childCardIds?: readonly string[]
  readonly descendantRanges?: readonly LodDescendantRange[]
  readonly mediaRefs?: readonly LodMediaRef[]
  readonly skills?: readonly LodSkillRef[]
  readonly files?: readonly LodFileRef[]
  readonly directives?: readonly LodDirective[]
  readonly summary?: string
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
  readonly cardId?: string
  readonly childCardIds?: readonly string[]
  readonly descendantRanges?: readonly LodDescendantRange[]
  readonly mediaRefs?: readonly LodMediaRef[]
  readonly skills?: readonly LodSkillRef[]
  readonly files?: readonly LodFileRef[]
  readonly directives?: readonly LodDirective[]
  readonly summary?: string
}

/** Sidecar marker proving a session was admitted while this plugin was active. */
export interface CtxlodStateRecord {
  readonly schemaVersion: 1
  readonly managed: true
  readonly activeConfigHash: string
  /** Last stable route calibration factor persisted by this process. */
  readonly calibrationK?: number
}

/** Live state of one background bake job exposed by ctx_recall(list=true). */
export type BackgroundBakeStatus = 'queued' | 'waiting-cache' | 'baking' | 'cooling-down' | 'failed' | 'rejected'

/** Structured synchronous admission outcome for one pre-bake request. */
export interface BakeAdmission {
  readonly accepted: boolean
  readonly status: BackgroundBakeStatus | 'duplicate'
  readonly key: string
  readonly reason?: string
}

/** Last level-triggered reconciliation result for diagnostics. */
export interface PrebakeDispatchDiagnostic {
  readonly triggerSeq?: number
  readonly status: 'accepted' | 'rejected' | 'skipped'
  readonly key: string
  readonly targetLevel: number
  readonly parentFoldSeqs: number[]
  readonly parentCardIds: string[]
  readonly admission?: BackgroundBakeStatus | 'duplicate'
  readonly reason?: string
}

/** Read-only process-memory diagnostics exposed by ctx_recall(list=true). */
export interface OrchestratorDiagnostics {
  readonly calibrated: boolean
  readonly calibrationK: number
  readonly lastCachedNodeSeq: number | null
  readonly restartGateActive: boolean
  readonly restartGateReason?: string
  readonly layerTokens: { level: number; tokens: number }[]
  readonly lastPrebakeDispatch?: PrebakeDispatchDiagnostic
}

/** Read-only memory snapshot of one in-flight/waiting/failed background job. */
export interface BackgroundBakeTask {
  readonly kind: 'lod2' | 'turn-summary' | 'turn-segment'
  readonly key: string
  readonly targetLevel?: number
  /** Canonical parent fold seqs for higher-LOD bake jobs (diagnostic matching). */
  readonly parentFoldSeqs?: number[]
  /** Official card ids of the target parents (fallback labels when not yet resolved). */
  readonly parentCardIds: string[]
  readonly status: BackgroundBakeStatus
  readonly elapsedMs: number
  readonly attempts: number
  readonly lastError?: string
}

export type TurnSummaryStatus = 'not-needed' | 'pending' | 'ready' | 'failed'

/** Sidecar payload for one mechanical per-turn LOD1 brick. */
export interface Lod1BrickRecord {
  readonly schemaVersion: 1
  readonly turnStartSeq: number
  readonly turnEndSeq: number
  readonly lastAssistantSeq: number | null
  readonly nonBodyTokens: number
  readonly cardTokens: number
  readonly rawTokens: number
  readonly needsTurnSummary: boolean
  readonly turnSummaryStatus: TurnSummaryStatus
  readonly contentHash: string
  /** Mechanical LOD1 card bytes, persisted before any optional turn summary is attached. */
  readonly text: string
  readonly sourceSpans: readonly (readonly [number, number])[]
  readonly configHash: string
  readonly cardId?: string
  /** True when the brick text already embeds the full combined turn recap. */
  readonly summaryEmbedded?: boolean
  readonly mediaRefs?: readonly LodMediaRef[]
  readonly skills?: readonly LodSkillRef[]
  readonly files?: readonly LodFileRef[]
}

export interface TurnSummaryUsageRecord {
  readonly inputTokens: number
  readonly cacheReadTokens: number
  readonly cacheWriteTokens: number
  readonly outputTokens: number
  readonly reasoningTokens?: number
  readonly totalTokens?: number
}

/** Sidecar payload for one asynchronously completed hot-prefix turn summary. */
export interface TurnSummaryRecord {
  readonly schemaVersion: 1
  readonly turnStartSeq: number
  readonly turnEndSeq: number
  readonly summaryMarkdown: string
  readonly contentHash: string
  readonly selfSummaryTokens: number
  readonly nonBodyTokens: number
  readonly usage?: TurnSummaryUsageRecord
  readonly durationMs?: number
  readonly route?: {
    readonly provider: string
    readonly model: string
  }
}

/** Effective live view of a per-turn brick after merging ready sidecar summaries. */
export interface Lod1BrickView {
  readonly record: Lod1BrickRecord
  readonly status: TurnSummaryStatus
  readonly summaryMarkdown?: string
  readonly effectiveText: string
  readonly effectiveCardTokens: number
  readonly hasTurnSummary: boolean
}

export const LOD1_BRICK_RECORD_TYPE = 'plugin:ctxlod/lod1-brick' as const
export const TURN_SUMMARY_RECORD_TYPE = 'plugin:ctxlod/turn-summary' as const
export const TURN_SEGMENT_RECORD_TYPE = 'plugin:ctxlod/turn-segment' as const

/** Sidecar payload for one intra-turn hot-prefix segment brick (Segment_A/B...). */
export interface TurnSegmentRecord {
  readonly schemaVersion: 1
  readonly turnStartSeq: number
  /** Internal label such as `S1-1`; never an L1 ordinal. */
  readonly segmentId?: string
  /** Closed step/end log seq whose surface replay produced this segment prefix. */
  readonly boundarySeq: number
  /**
   * Dense log-seq range of this segment. Segment_A starts at userSeq+1; every
   * later Segment_B/C... starts at the previous segment's segmentEndSeq+1.
   */
  readonly segmentStartSeq: number
  readonly segmentEndSeq: number
  /** First/last surface node seq actually folded into the frozen card. */
  readonly surfaceStartSeq?: number
  readonly surfaceEndSeq?: number
  /** Explicit continuity link: equals the previous segment's segmentEndSeq. */
  readonly previousSegmentEndSeq?: number
  readonly coveredMinSeq: number
  readonly coveredMaxSeq: number
  /** Effective frozen card text (mechanical while pending, with summary when ready). */
  readonly text: string
  readonly contentHash: string
  readonly mechanicalCardTokens: number
  readonly cardTokens: number
  readonly rawTokens: number
  readonly nonBodyTokens: number
  readonly status: TurnSummaryStatus
  readonly summaryMarkdown?: string
  readonly summaryHash?: string
  readonly selfSummaryTokens?: number
  readonly sourceSpans: readonly (readonly [number, number])[]
  readonly configHash: string
  readonly cardId?: string
  readonly mediaRefs?: readonly LodMediaRef[]
  readonly skills?: readonly LodSkillRef[]
  readonly files?: readonly LodFileRef[]
  readonly usage?: TurnSummaryUsageRecord
  readonly durationMs?: number
  readonly route?: {
    readonly provider: string
    readonly model: string
  }
}

export type FoldedInfo = {
  readonly seq: number
  readonly level: LodLevel
  readonly cardId?: string
  readonly stage?: 'in-turn-segment'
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
  readonly cardId?: string
  /** Internal segment label for a `ctxlod-segment` card (never an L1 ordinal). */
  readonly segmentId?: string
  readonly stage?: 'in-turn-segment'
  readonly childCardIds?: string[]
  readonly descendantRanges?: LodDescendantRange[]
  readonly mediaRefs?: LodMediaRef[]
  readonly directives?: LodDirective[]
  readonly hasTurnSummary?: boolean
}

export interface RecallEventMeta {
  readonly seq: number
  readonly type: string
  readonly status: 'live' | 'folded'
  readonly folded?: FoldedInfo
  readonly card?: RecallCardInfo
}

/** One discoverable archive: committed on the model-visible surface, or a background brick. */
export interface RecallArchiveItem {
  /**
   * Unified formal `L{level}-{n}` id for both committed and background
   * archives. Legacy bricks without a derivable turn ordinal may still fall
   * back to `brick:<turnStartSeq>-<turnEndSeq>`.
   */
  readonly id: string
  readonly kind: 'committed' | 'background'
  readonly level: number
  readonly committed: boolean
  readonly onScreen: boolean
  /** Turn number when it can be derived from `turn/start`. */
  readonly turn?: number
  /** Inclusive turn boundary seqs for a per-turn brick. */
  readonly turnStartSeq?: number
  readonly turnEndSeq?: number
  /** Inclusive raw source coverage; min/max of sourceSpans. */
  readonly seqStart: number
  readonly seqEnd: number
  readonly sourceSpans: [number, number][]
  readonly summaryStatus: TurnSummaryStatus
  /** Persisted event seq of a committed archive or the latest brick record. */
  readonly eventSeq?: number
  /** Token volume before deterministic compression, for the list ledger. */
  readonly rawTokens: number
  /** Effective archived card token volume. */
  readonly cardTokens: number
  /** Deterministic one-line topic preview (at most 60 visible characters). */
  readonly topic: string
  /** Up to three key file paths recorded by the archive. */
  readonly topFiles: string[]
}

export interface RecallUsageBucket {
  calls: number
  succeeded: number
  failed: number
  inputTokens: number
  cacheReadTokens: number
  cacheWriteTokens: number
  outputTokens: number
  hotPrefixHits: number
  coldFallbacks: number
}

export interface RecallUsageLedger {
  turnSummary: RecallUsageBucket
  segmentSummary: RecallUsageBucket
  lod2Plus: RecallUsageBucket
  total: RecallUsageBucket
}

/** Session-wide archived raw volume vs. the card volume currently on screen. */
export interface RecallCompressionSummary {
  archivedRawTokens: number
  surfaceCardTokens: number
  compressionRatio: number
}

/** Lightweight structured preview used by `ctx_recall({ id: "L1-1..L1-3" })`. */
export interface RecallBatchPreview {
  id: string
  level: number
  kind: RecallArchiveItem['kind']
  committed: boolean
  onScreen: boolean
  seqStart: number
  seqEnd: number
  summaryStatus: TurnSummaryStatus
  rawTokens: number
  cardTokens: number
  topic: string
  topFiles: string[]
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
  /** Structured non-throwing lookup outcome; omitted on successful recalls. */
  code?: 'not_found' | 'not_committed'
  message?: string
  /** Present for list mode: every discoverable committed archive and background brick. */
  archives?: RecallArchiveItem[]
  /** Present for list mode: live background bake jobs (memory-only snapshot). */
  bakeTasks?: BackgroundBakeTask[]
  /** Present for list mode when an orchestrator is attached to this session. */
  diagnostics?: OrchestratorDiagnostics
  /** Present for list mode: session-level compression receipt and backend usage. */
  compression?: RecallCompressionSummary
  usageLedger?: RecallUsageLedger
  /** Present for an id-range preview; ordered lightweight card summaries only. */
  batch?: RecallBatchPreview[]
}

export interface RecallArgs {
  seq?: string
  id?: string
  query?: string
  offset?: number
  limit?: number
  grep?: string
  include?: RecallInclude[]
  /** Explicit inventory of committed archives plus uncommitted background bricks. */
  list?: boolean
  /** Locate a background brick by its human turn number (1-based). */
  turn?: number
  /** Match events touching a normalized file path or path substring. */
  file?: string
  /** Match a host tool name, including nested PTC dispatch tools. */
  tool?: string
  /** Keep only explicit failed tool calls/results. */
  errorsOnly?: boolean
}

declare module '@deepseek-ai/dsh-llm' {
  interface MessageSourceMap {
    [kind: `ctxlod-lod${number}`]: LodFoldSource
    'ctxlod-segment': LodSegmentSource
  }
}

declare module '@deepseek-ai/dsh-session/types' {
  interface PluginRecordMap {
    'plugin:ctxlod/state': CtxlodStateRecord
    'plugin:ctxlod/artifact': LodArtifactRecord
    'plugin:ctxlod/lod1-brick': Lod1BrickRecord
    'plugin:ctxlod/turn-summary': TurnSummaryRecord
    'plugin:ctxlod/turn-segment': TurnSegmentRecord
  }
}

declare module '@deepseek-ai/dsh-llm/types' {
  interface LlmRequestPurposeMap {
    'ctxlod-lod2': true
    'ctxlod-turn-summary': true
    'ctxlod-exp-turn-summary': true
  }
}
