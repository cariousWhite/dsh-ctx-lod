/**
 * Multi-session lazy orchestration for SPEC v3.
 *
 * No global batch, timer, dialog, or rewriting of legacy sessions. A managed
 * session is projected only in `agent/pre-step`, commits only ready per-layer
 * quota bricks (and ready intra-turn segments) at that safe boundary, and
 * refreshes calibration/cache state from successfully committed usage.
 */

import type { Context } from '@deepseek-ai/cordis'
import { createHash } from 'node:crypto'
import type { ModelSelection, PreStepDecision } from '@deepseek-ai/dsh-agent'
import type {} from '@deepseek-ai/dsh-agent'
import type {
  GenerateOptions,
  LlmRuntime,
  TokenUsage,
} from '@deepseek-ai/dsh-llm'
import { isAgentLoopRequest } from '@deepseek-ai/dsh-llm'
import type { Session, SessionEvent } from '@deepseek-ai/dsh-session'
import type {} from '@deepseek-ai/dsh-session'
import type { Span } from '../core/spans.js'
import {
  isReplaceEvent,
  normalizeSourceSpans,
  ownFoldSourceOf,
  planFoldSpan,
  surfaceNodeBelongsToTurn,
} from '../core/spans.js'
import { renderLod1Card, rawEventText } from '../core/lod1.js'
import { buildLod1CardIdContext, lod1CardIdForTurn } from '../core/turn-index.js'
import {
  DEFAULT_SOLVER_RULES,
  coalesceLogicalTurnBlocks,
  solve,
  solveLevel,
  type PrebakeRequest,
  type ActivePrebake,
  type SolverAction,
  type SolverBlock,
  type SolverDecision,
  type SolverInput,
  type SolverLod1Brick,
  type SolverRules,
} from '../core/solver.js'
import { weightedTokens } from '../core/tokens.js'
import {
  TokenCalibrator,
  type CalibratorTelemetry,
  type TokenCalibratorOptions,
} from '../core/token-calibrator.js'
import {
  isInterimSegmentSource,
  lodLevelOfKind,
  type BackgroundBakeTask,
  type BakeAdmission,
  type CtxlodStateRecord,
  type Lod1BrickView,
  type LodArtifact,
  type OrchestratorDiagnostics,
  type PrebakeDispatchDiagnostic,
} from '../types.js'
import {
  FoldConflictError,
  commitHigherLodFold,
  commitLod1Fold,
} from './commit.js'
import {
  findCalibrationFactor,
  safeAppendLodRecord,
  type GuardLogger,
  type SessionGuard,
} from './guard.js'
import { restoredLodArtifacts, type BakerTrigger } from './baker.js'
import type { Lod1BrickSource, Lod1SegmentReplacement } from './turn-summarizer.js'
import { registerBackgroundTaskProvider } from './task-registry.js'

const RAW_SURFACE_TYPES: ReadonlySet<string> = new Set([
  'user/message',
  'assistant/message',
  'tool/result',
  'developer/message',
])

type UnknownRecord = Record<string, unknown>

function isRecord(value: unknown): value is UnknownRecord {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

/** Empty retry controls carry no user prose and are safe to drain inside a higher fold. */
function isEmptyRetryMarker(event: SessionEvent): boolean {
  if (event.type !== 'user/message') return false
  const data = event.data as unknown
  if (!isRecord(data) || !isRecord(data.source) || data.source.kind !== 'retry') return false
  return Array.isArray(data.content) && data.content.length === 0
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

function stateLayerTotals(s: SettleContext, decision: SolverDecision): void {
  const totals: Record<string, number> = {}
  for (const layer of decision.telemetry.layers) totals[String(layer.level)] = layer.tokens
  s.state.lastLayerTokens = totals
}

function finiteNonNegative(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0
}

function positiveFinite(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0
}

interface TurnIndex {
  readonly seqToTurn: ReadonlyMap<number, number>
  readonly protectedRanges: readonly Span[]
  readonly turnRanges: ReadonlyMap<number, { readonly startSeq: number; readonly endSeq: number }>
  /** turn/start seq of the still-open turn, when one exists. */
  readonly openTurnId?: number
}

function intersects(spans: readonly Span[], ranges: readonly Span[]): boolean {
  return spans.some(([start, end]) =>
    ranges.some(([rangeStart, rangeEnd]) => start <= rangeEnd && end >= rangeStart))
}

function readTurnIndex(
  events: readonly SessionEvent[],
  isForkChild: boolean,
  inheritedEventCount = 0,
  delegationDepth = 0,
): TurnIndex {
  // Key turns by their durable start seq, not by the loop's numeric label, so
  // resumed/forked logs with overlapping labels can never merge two turns.
  const turns = new Map<number, { startSeq: number; endSeq?: number }>()
  const seqToTurn = new Map<number, number>()
  let openTurn: number | undefined
  for (let seq = 0; seq < events.length; seq += 1) {
    const event = events[seq]
    if (event === undefined) continue
    if (event.type === 'turn/start') {
      if (openTurn !== undefined) {
        // A malformed/crash-orphaned open turn ends before the next start, so
        // its missing turn/end can never protect the remainder of the session.
        const previous = turns.get(openTurn)
        if (previous !== undefined && previous.endSeq === undefined) {
          previous.endSeq = Math.max(previous.startSeq, seq - 1)
        }
      }
      openTurn = seq
      turns.set(seq, { startSeq: seq })
      continue
    }
    if (event.type === 'turn/end') {
      if (openTurn !== undefined) {
        const turn = turns.get(openTurn)
        if (turn !== undefined) turn.endSeq = seq
        openTurn = undefined
      }
      continue
    }
    if (openTurn !== undefined) seqToTurn.set(seq, openTurn)
  }

  const ordered = [...turns.entries()].sort((a, b) => a[1].startSeq - b[1].startSeq)
  const protectedTurns = new Set<number>()
  if (openTurn !== undefined) protectedTurns.add(openTurn)
  // A fork's first own turn is protected only for a real delegated subagent.
  // An ordinary human desktop fork (delegationDepth 0) must fold normally;
  // turns carrying [From-Agent] agent-message briefs remain protected below.
  if (isForkChild && delegationDepth > 0) {
    const firstOwn = ordered.find(([, turn]) => turn.startSeq >= inheritedEventCount)
    if (firstOwn !== undefined) protectedTurns.add(firstOwn[0])
    else if (inheritedEventCount === 0 && ordered.length > 0) protectedTurns.add(ordered[0]![0])
  }

  for (let seq = 0; seq < events.length; seq += 1) {
    const event = events[seq]
    if (event?.type !== 'user/message') continue
    const data = event.data as unknown
    if (!isRecord(data) || !isRecord(data.source) || data.source.kind !== 'agent-message') continue
    const turn = seqToTurn.get(seq)
    if (turn !== undefined) protectedTurns.add(turn)
  }

  const ranges: Span[] = []
  for (const turnId of protectedTurns) {
    const turn = turns.get(turnId)
    if (turn === undefined) continue
    ranges.push([turn.startSeq, turn.endSeq ?? Math.max(turn.startSeq, events.length - 1)])
  }
  const turnRanges = new Map<number, { readonly startSeq: number; readonly endSeq: number }>()
  for (const [id, turn] of turns) {
    turnRanges.set(id, {
      startSeq: turn.startSeq,
      endSeq: turn.endSeq ?? Math.max(turn.startSeq, events.length - 1),
    })
  }
  return {
    seqToTurn,
    protectedRanges: ranges,
    turnRanges,
    ...(openTurn === undefined ? {} : { openTurnId: openTurn }),
  }
}

function hitSpanContained(hit: readonly Span[], parent: readonly Span[]): boolean {
  return hit.every(([start, end]) =>
    parent.some(([parentStart, parentEnd]) => start >= parentStart && end <= parentEnd))
}

function sameSpanLists(left: readonly Span[], right: readonly Span[]): boolean {
  return left.length === right.length
    && left.every((span, index) => span[0] === right[index]?.[0] && span[1] === right[index]?.[1])
}

function availableArtifact(artifact: unknown, surfaceNodes: ReadonlySet<number>): artifact is LodArtifact {
  if (!isRecord(artifact)) return false
  if (typeof artifact.id !== 'string' || artifact.id.length === 0) return false
  if (typeof artifact.level !== 'number' || !Number.isSafeInteger(artifact.level) || artifact.level < 2) return false
  if (typeof artifact.text !== 'string' || artifact.text.length === 0) return false
  if (typeof artifact.cardTokens !== 'number' || !finiteNonNegative(artifact.cardTokens)) return false
  if (!Array.isArray(artifact.parentFoldSeqs) || artifact.parentFoldSeqs.length === 0) return false
  for (const seq of artifact.parentFoldSeqs) {
    if (typeof seq !== 'number' || !Number.isSafeInteger(seq) || seq < 0) return false
  }
  // Sidecars outlive the folds they summarize. Membership in the current
  // surface is the exact liveness proof: consumed parents never resurrect.
  return artifact.parentFoldSeqs.every(seq => surfaceNodes.has(seq as number))
}

/** Drop stale artifacts and resolve duplicate ids before handing bricks to the solver. */
export function selectAvailableLodArtifacts(
  restored: readonly LodArtifact[],
  supplied: readonly LodArtifact[],
  surfaceNodeSeqs: readonly number[],
): LodArtifact[] {
  const surfaceNodes = new Set(surfaceNodeSeqs.map(Number))
  const byId = new Map<string, LodArtifact>()
  for (const artifact of [...restored, ...supplied]) {
    if (!availableArtifact(artifact, surfaceNodes) || byId.has(artifact.id)) continue
    byId.set(artifact.id, artifact)
  }
  return [...byId.values()]
}

export interface ArtifactSource {
  /** One-time Fork sidecar inheritance before artifact views are read. */
  prepare?(session: Session): Promise<void>
  /** Return immutable ready higher-LOD bricks for one session. */
  list(sessionId: string): readonly LodArtifact[]
  /** Observe the main-model cached prefix boundary for cache-gated pre-bakes. */
  noteCachedBoundary?(sessionId: string, lastCachedNodeSeq: number | null): void
  /** Read-only live background bake status for diagnostics and drift locking. */
  listBakeTasks?(sessionId: string): readonly BackgroundBakeTask[]
}

export interface OrchestratorOptions {
  readonly configHash: string
  readonly guard: SessionGuard
  readonly logger?: GuardLogger
  readonly calibrator?: TokenCalibratorOptions
  readonly artifactSource?: ArtifactSource
  /** Per-turn brick factory view used to consume mechanical/summary LOD1 cards. */
  readonly brickSource?: Lod1BrickSource
  /** Second argument carries the managed session and current step selection for the baker. */
  readonly onPrebakeRequest?: (request: PrebakeRequest, trigger: BakerTrigger) => BakeAdmission | void
  readonly solverRules?: Partial<SolverRules>
}

export interface OrchestratorTelemetry {
  readonly configHash: string
  readonly lastCachedNodeSeq: number | null
  readonly lastCachedIdx: number | null
  readonly blockCount: number
  readonly calibrator: CalibratorTelemetry
}

interface PendingRequest {
  readonly weightedUnits: number
  readonly staticWeightedUnits: number
  readonly imageCount: number
  readonly lastSurfaceNodeSeq: number | null
}

interface RecallHeat {
  /** Span sets of blocks hit at recall time (survive consolidation by containment). */
  readonly spans: readonly (readonly Span[])[]
  /** Requested seqs not covered by the last block snapshot; matched later. */
  readonly seqs: readonly number[]
}

interface SessionState {
  readonly session: Session
  readonly calibrator: TokenCalibrator
  lastConfigHash: string
  lastCachedNodeSeq: number | null
  baseTokens: number
  blocks: readonly SolverBlock[]
  pendingRequest?: PendingRequest
  /** One entry per successful recall call. */
  readonly heatHits: RecallHeat[]
  /** Every observed own-fold seq -> immutable original source spans. */
  readonly foldAliases: Map<number, readonly Span[]>
  /** Latest solver layer totals, refreshed by every level decision. */
  lastLayerTokens: Record<string, number>
  /** Last level-triggered admission decision (pure memory, no log writes). */
  lastPrebakeDispatch?: PrebakeDispatchDiagnostic
  /** Last emitted stall signature, to keep the invariant warning lightweight. */
  lastStallSignature?: string
  /** Calibration restore/restart-gate state for this process. */
  hydrated: boolean
  calibrated: boolean
  historicalUsage: boolean
  lastPersistedK?: number
  calibrationPersist?: Promise<void>
}

interface SettlementSnapshot {
  readonly surfaceNodes: readonly number[]
  readonly events: readonly SessionEvent[]
  readonly nodeTokens: readonly number[]
  readonly blocks: readonly SolverBlock[]
  readonly input: SolverInput
  readonly brickViews: readonly Lod1BrickView[]
  readonly solverBricks: readonly SolverLod1Brick[] | undefined
  readonly originalsById: ReadonlyMap<string, LodArtifact>
  readonly readySegments: readonly Lod1SegmentReplacement[]
  readonly openTurnRange?: { readonly startSeq: number; readonly endSeq: number }
  readonly openTurnUnfoldedRawTokens: number
  readonly surfaceTokens: number
  readonly maxLevel: number
}

interface SettleContext {
  readonly session: Session
  readonly selection: Readonly<ModelSelection>
  readonly signal: AbortSignal
  readonly state: SessionState
  readonly contextWindow: number
  readonly rules: SolverRules
  /** Set once a level fails; no later level or second action batch may run. */
  halted: boolean
}

function accumulateContent(content: unknown, state: { units: number; images: number }): void {
  if (!Array.isArray(content)) return
  for (const raw of content) {
    if (!isRecord(raw)) continue
    if (raw.type === 'image') {
      // Offloaded images are sent as text placeholders, not visual tokens.
      if (raw.offloaded !== true) state.images += 1
      continue
    }
    if ((raw.type === 'text' || raw.type === 'reasoning') && typeof raw.text === 'string') {
      state.units += weightedTokens(raw.text)
      continue
    }
    if (raw.type === 'tool-call') {
      state.units += weightedTokens(String(raw.name ?? '') + '\n' + String(raw.arguments ?? ''))
      continue
    }
    try {
      state.units += weightedTokens(JSON.stringify(raw))
    } catch {
      // Non-serializable request blocks are not expected; ignore this fragment.
    }
  }
}

/** Weighted text and image occurrences actually sent by one model request. */
export function weighGenerateOptions(options: GenerateOptions): { weightedUnits: number; imageCount: number } {
  const state = { units: 0, images: 0 }
  if (typeof options.system === 'string') state.units += weightedTokens(options.system)
  for (const message of options.messages) {
    accumulateContent(message.content, state)
  }
  if (Array.isArray(options.tools) && options.tools.length > 0) {
    try {
      state.units += weightedTokens(JSON.stringify(options.tools))
    } catch {
      // Ignore malformed auxiliary tool metadata.
    }
  }
  return { weightedUnits: state.units, imageCount: state.images }
}

export interface RequestPrefixFingerprint {
  /** Total messages in this request. */
  readonly messageCount: number
  /** Leading messages covered by prefixHash (all but the newest trailing message). */
  readonly prefixMessages: number
  /** Total UTF-16 chars of system + messages covered by prefixHash. */
  readonly prefixChars: number
  readonly systemHash: string
  /** Fingerprint of system + every message except the last one. */
  readonly prefixHash: string
  /** Fingerprint of system + all messages. */
  readonly fullHash: string
}

function shortDigest(hash: ReturnType<typeof createHash>): string {
  return hash.digest('hex').slice(0, 16)
}

function fingerprintMessage(hash: ReturnType<typeof createHash>, message: unknown): number {
  let text: string
  try {
    text = JSON.stringify(message) ?? ''
  } catch {
    text = '[unserializable]'
  }
  hash.update('|M')
  hash.update(text)
  return text.length
}

/**
 * Lightweight in-memory fingerprint of the request bytes sent upstream
 * (system + leading messages). Debug/observation only: never mutates options,
 * session state, or the outgoing request.
 *
 * Cache troubleshooting: compare the previous request's fullHash with the
 * next request's prefixHash. Equal hashes prove the upstream bytes were
 * unchanged (upstream cache miss); unequal hashes pinpoint a local prefix edit.
 */
export function requestPrefixFingerprint(options: Pick<GenerateOptions, 'system' | 'messages'>): RequestPrefixFingerprint {
  const system = typeof options.system === 'string' ? options.system : ''
  const systemHash = shortDigest(createHash('sha256').update(system, 'utf8'))
  const messages = options.messages
  const prefixMessages = Math.max(0, messages.length - 1)
  const hash = createHash('sha256')
  hash.update('S')
  hash.update(String(system.length))
  hash.update(':')
  hash.update(system, 'utf8')
  let prefixChars = system.length
  for (let index = 0; index < prefixMessages; index += 1) {
    prefixChars += fingerprintMessage(hash, messages[index])
  }
  const prefixHash = shortDigest(hash.copy())
  let fullHash = prefixHash
  if (prefixMessages < messages.length) {
    for (let index = prefixMessages; index < messages.length; index += 1) {
      fingerprintMessage(hash, messages[index])
    }
    fullHash = shortDigest(hash)
  }
  return {
    messageCount: messages.length,
    prefixMessages,
    prefixChars,
    systemHash,
    prefixHash,
    fullHash,
  }
}

function weighStaticOptions(options: GenerateOptions): number {
  let units = 0
  if (typeof options.system === 'string') units += weightedTokens(options.system)
  if (Array.isArray(options.tools) && options.tools.length > 0) {
    try {
      units += weightedTokens(JSON.stringify(options.tools))
    } catch {
      // Ignore malformed auxiliary tool metadata.
    }
  }
  return units
}

function usageFromEvent(event: SessionEvent): TokenUsage | undefined {
  if (event.type !== 'assistant/message') return undefined
  const data = event.data as unknown
  if (!isRecord(data) || !isRecord(data.usage)) return undefined
  const usage = data.usage
  if (!finiteNonNegative(usage.inputTokens) || !finiteNonNegative(usage.outputTokens)) return undefined
  if (usage.cacheReadTokens !== undefined && !finiteNonNegative(usage.cacheReadTokens)) return undefined
  if (usage.cacheWriteTokens !== undefined && !finiteNonNegative(usage.cacheWriteTokens)) return undefined
  if (usage.reasoningTokens !== undefined && !finiteNonNegative(usage.reasoningTokens)) return undefined
  if (usage.totalTokens !== undefined && !finiteNonNegative(usage.totalTokens)) return undefined
  return { ...usage } as unknown as TokenUsage
}

interface BuildBlocksInput {
  readonly events: readonly SessionEvent[]
  readonly surfaceNodes: readonly number[]
  readonly nodeTokens: readonly number[]
  readonly calibrator: TokenCalibrator
  readonly turnIndex: TurnIndex
  readonly heatHits: readonly RecallHeat[]
}

function zoomHeatFor(
  block: Pick<SolverBlock, 'sourceSpans' | 'foldSeq'>,
  heatHits: readonly RecallHeat[],
): number {
  return heatHits.reduce((count, hit) => {
    const spanHit = hit.spans.some(group => hitSpanContained(group, block.sourceSpans))
    const seqHit = hit.seqs.some(seq =>
      block.foldSeq === seq || block.sourceSpans.some(([start, end]) => seq >= start && seq <= end))
    return count + (spanHit || seqHit ? 1 : 0)
  }, 0)
}

function buildBlocks(input: BuildBlocksInput): SolverBlock[] {
  const { events, surfaceNodes, nodeTokens, calibrator, turnIndex, heatHits } = input
  const blocks: SolverBlock[] = []
  let index = 0
  while (index < surfaceNodes.length) {
    const seq = surfaceNodes[index] as number
    const event = events[seq]
    if (event === undefined) throw new Error('orchestrator: surface node seq ' + String(seq) + ' is missing from the event snapshot')
    const own = ownFoldSourceOf(event)
    if (own !== undefined) {
      const spans = normalizeSourceSpans(own.sourceSpans)
      if (isInterimSegmentSource(own)) {
        // Interim ctxlod-segment cards are temporary pressure relief: they are
        // not independent LOD1-layer cards. Tag them with their turn so the
        // solver can coalesce the whole logical turn before quota accounting.
        const turn = turnIndex.seqToTurn.get(seq)
        const turnRange = turn === undefined ? undefined : turnIndex.turnRanges.get(turn)
        blocks.push({
          id: 'interim:' + String(seq),
          startIndex: index,
          endIndex: index,
          kind: 'artifact',
          level: 1,
          interim: true,
          currentTokens: nodeTokens[index] ?? 0,
          rawTokens: calibrator.priceMeasured(own.rawTokens),
          sourceSpans: spans,
          protected: intersects(spans, turnIndex.protectedRanges),
          zoomHeat: zoomHeatFor({ sourceSpans: spans, foldSeq: seq }, heatHits),
          foldSeq: seq,
          ...(turn === undefined ? {} : { turn }),
          ...(turnRange === undefined ? {} : {
            turnStartSeq: turnRange.startSeq,
            turnEndSeq: turnRange.endSeq,
          }),
        })
      } else {
        const level = lodLevelOfKind(own.kind)
        if (level === undefined) throw new Error('orchestrator: invalid own fold kind at seq ' + String(seq))
        blocks.push({
          id: 'fold:' + String(seq),
          startIndex: index,
          endIndex: index,
          kind: 'artifact',
          level,
          currentTokens: nodeTokens[index] ?? 0,
          rawTokens: calibrator.priceMeasured(own.rawTokens),
          sourceSpans: spans,
          protected: intersects(spans, turnIndex.protectedRanges),
          zoomHeat: zoomHeatFor({ sourceSpans: spans, foldSeq: seq }, heatHits),
          foldSeq: seq,
          ...('cardId' in own && typeof own.cardId === 'string' ? { cardId: own.cardId } : {}),
        })
      }
      index += 1
      continue
    }

    const retryMarker = isEmptyRetryMarker(event)
    const rawEligible = !retryMarker && RAW_SURFACE_TYPES.has(event.type) && !isReplaceEvent(event)
    const turn = turnIndex.seqToTurn.get(seq)
    if (!rawEligible || turn === undefined) {
      const spans: Span[] = [[seq, seq]]
      blocks.push({
        id: 'opaque:' + String(index) + ':' + String(seq),
        startIndex: index,
        endIndex: index,
        kind: 'opaque',
        level: 0,
        currentTokens: nodeTokens[index] ?? 0,
        rawTokens: nodeTokens[index] ?? 0,
        sourceSpans: spans,
        protected: true,
        zoomHeat: 0,
        ...(event.type === 'system/message' ? { systemMessage: true as const } : {}),
        ...(retryMarker ? { retryMarker: true as const } : {}),
      })
      index += 1
      continue
    }

    const startIndex = index
    let endIndex = index
    while (endIndex + 1 < surfaceNodes.length) {
      const nextSeq = surfaceNodes[endIndex + 1] as number
      const nextEvent = events[nextSeq]
      if (nextEvent === undefined) break
      if (!RAW_SURFACE_TYPES.has(nextEvent.type)
        || isReplaceEvent(nextEvent)
        || ownFoldSourceOf(nextEvent) !== undefined
        || isEmptyRetryMarker(nextEvent)) break
      if (turnIndex.seqToTurn.get(nextSeq) !== turn) break
      endIndex += 1
    }

    let spans: Span[] | undefined
    let rawTokens = 0
    for (let nodeIndex = startIndex; nodeIndex <= endIndex; nodeIndex += 1) rawTokens += nodeTokens[nodeIndex] ?? 0
    try {
      const plan = planFoldSpan({ events, surfaceNodes }, startIndex, endIndex)
      if (plan.startIndex !== startIndex || plan.endIndex !== endIndex) {
        spans = undefined
      } else {
        spans = plan.sourceSpans
      }
    } catch {
      spans = undefined
    }

    if (spans === undefined) {
      const opaqueSpans: Span[] = [[seq, seq]]
      for (let nodeIndex = startIndex + 1; nodeIndex <= endIndex; nodeIndex += 1) {
        const nodeSeq = surfaceNodes[nodeIndex] as number
        opaqueSpans.push([nodeSeq, nodeSeq])
      }
      blocks.push({
        id: 'opaque-turn:' + String(turn) + ':' + String(startIndex),
        startIndex,
        endIndex,
        kind: 'opaque',
        level: 0,
        currentTokens: rawTokens,
        rawTokens,
        sourceSpans: normalizeSourceSpans(opaqueSpans),
        protected: true,
        zoomHeat: 0,
      })
    } else {
      const turnRange = turnIndex.turnRanges.get(turn)
      blocks.push({
        id: 'turn:' + String(turn) + ':' + String(startIndex),
        startIndex,
        endIndex,
        kind: 'raw-turn',
        level: 0,
        currentTokens: rawTokens,
        rawTokens,
        sourceSpans: spans,
        protected: intersects(spans, turnIndex.protectedRanges),
        zoomHeat: zoomHeatFor({ sourceSpans: spans }, heatHits),
        turn,
        ...(turnRange === undefined ? {} : {
          turnStartSeq: turnRange.startSeq,
          turnEndSeq: turnRange.endSeq,
        }),
      })
    }
    index = endIndex + 1
  }
  return blocks
}

export class Orchestrator {
  readonly configHash: string
  private readonly ctx: Context
  private readonly guard: SessionGuard
  private readonly logger: GuardLogger
  private readonly calibratorOptions: TokenCalibratorOptions
  private readonly artifactSource: ArtifactSource
  private readonly brickSource: Lod1BrickSource | undefined
  private readonly onPrebakeRequest: ((request: PrebakeRequest, trigger: BakerTrigger) => BakeAdmission | void) | undefined
  private readonly solverRules: Partial<SolverRules> | undefined
  private readonly states = new Map<string, SessionState>()
  private readonly listeners: (() => void)[] = []
  private readonly contextWindows = new Map<string, number | null>()
  private disposed = false

  constructor(ctx: Context, options: OrchestratorOptions) {
    this.ctx = ctx
    this.guard = options.guard
    this.configHash = options.configHash
    this.logger = options.logger ?? console
    this.calibratorOptions = options.calibrator ?? {}
    this.artifactSource = options.artifactSource ?? { list: () => [] }
    this.brickSource = options.brickSource
    this.onPrebakeRequest = options.onPrebakeRequest
    this.solverRules = options.solverRules
  }

  attach(ctx: Context): void {
    this.listeners.push(ctx.on('agent/pre-step', async (payload, next): Promise<PreStepDecision> => {
      if (this.disposed || !this.guard.isManaged(payload.agent.session) || payload.signal.aborted) {
        return next()
      }
      try {
        await this.project(payload.agent.session, payload.modelSelection, payload.signal)
      } catch (error: unknown) {
        this.logger.warn('dsh-ctx-lod: pre-step projection skipped: ' + errorMessage(error))
      }
      return next()
    }))

    this.listeners.push(ctx.on('llm/stream', (options, next) => {
      if (this.disposed || !isAgentLoopRequest(options)) return next()
      try {
        this.noteMainRequest(options)
      } catch (error: unknown) {
        this.logger.warn('dsh-ctx-lod: request observation failed: ' + errorMessage(error))
      }
      return next()
    }))

    this.listeners.push(ctx.on('session/event', (session, event) => {
      if (this.disposed) return
      try {
        this.noteCommittedEvent(session, event)
      } catch (error: unknown) {
        this.logger.warn('dsh-ctx-lod: usage update failed: ' + errorMessage(error))
      }
    }))

    this.listeners.push(ctx.on('session/disposed', (session) => {
      this.states.delete(String(session.id))
    }))
  }

  dispose(): void {
    if (this.disposed) return
    this.disposed = true
    for (const off of this.listeners.splice(0)) {
      try { off() } catch { /* listeners may already be disposed */ }
    }
    this.states.clear()
    this.contextWindows.clear()
  }

  /** Read-only process-memory diagnostics; never creates session state. */
  diagnostics(sessionId: string): OrchestratorDiagnostics | undefined {
    const state = this.states.get(String(sessionId))
    if (state === undefined) return undefined
    const restartGateActive = state.lastCachedNodeSeq === null && !state.calibrated && state.historicalUsage
    const dispatch = state.lastPrebakeDispatch
    return {
      calibrated: state.calibrated,
      calibrationK: state.calibrator.k,
      lastCachedNodeSeq: state.lastCachedNodeSeq,
      restartGateActive,
      ...(restartGateActive
        ? { restartGateReason: 'historical main-request usage exists, but this process has neither observed usage nor a hot cache boundary' }
        : {}),
      layerTokens: Object.entries(state.lastLayerTokens)
        .map(([level, tokens]) => ({ level: Number(level), tokens }))
        .sort((a, b) => a.level - b.level),
      ...(dispatch === undefined ? {} : {
        lastPrebakeDispatch: {
          ...dispatch,
          parentFoldSeqs: [...dispatch.parentFoldSeqs],
          parentCardIds: [...dispatch.parentCardIds],
        },
      }),
    }
  }

  private ensureState(session: Session): SessionState {
    const id = String(session.id)
    const existing = this.states.get(id)
    if (existing !== undefined) return existing
    const persistedHash = this.guard.stateRecordOf(session)?.activeConfigHash ?? this.configHash
    const state: SessionState = {
      session,
      calibrator: new TokenCalibrator(this.calibratorOptions),
      lastConfigHash: persistedHash,
      lastCachedNodeSeq: null,
      baseTokens: 0,
      blocks: [],
      heatHits: [],
      foldAliases: new Map(),
      lastLayerTokens: {},
      hydrated: false,
      calibrated: false,
      historicalUsage: false,
    }
    this.states.set(id, state)
    // Recall list mode can read live background status even when invoked
    // directly in tests without the host's explicit recall-tool wiring.
    registerBackgroundTaskProvider(session, () => [
      ...(this.artifactSource.listBakeTasks?.(id) ?? []),
      ...(this.brickSource?.listTasks?.(id) ?? []),
    ])
    return state
  }

  private async flushCalibrationPersist(state: SessionState): Promise<void> {
    const pending = state.calibrationPersist
    if (pending === undefined) return
    try {
      await pending
    } catch {
      // Persistence is best-effort and already logged by the scheduling path.
    }
  }

  /**
   * Restore the last persisted stable k and classify whether this process is
   * looking at a previously-used session (restart gate) or a fresh one.
   */
  private hydrateCalibration(state: SessionState, events: readonly SessionEvent[]): void {
    if (state.hydrated) return
    state.hydrated = true
    // A persisted main request/header is the durable signal that this log was
    // already driven by a real model request before this process restarted.
    state.historicalUsage = events.some(event =>
      usageFromEvent(event) !== undefined || (event.type as string) === 'request/header')
    if (!state.calibrated) {
      const persistedK = findCalibrationFactor(events)
      if (persistedK !== undefined && state.calibrator.restoreFactor(persistedK)) {
        state.lastPersistedK = state.calibrator.k
      }
    }
  }

  private scheduleCalibrationPersist(session: Session, state: SessionState): void {
    const previous = state.calibrationPersist ?? Promise.resolve()
    const next = previous.catch(() => undefined).then(async () => {
      const k = state.calibrator.k
      if (state.lastPersistedK !== undefined && Math.abs(k - state.lastPersistedK) < 0.005) return
      const record: CtxlodStateRecord = {
        schemaVersion: 1,
        managed: true,
        activeConfigHash: this.configHash,
        calibrationK: Number(k.toFixed(6)),
      }
      await safeAppendLodRecord(session, record)
      state.lastPersistedK = k
    }).catch((error: unknown) => {
      this.logger.warn('dsh-ctx-lod: could not persist calibration factor: ' + errorMessage(error))
    })
    state.calibrationPersist = next
  }

  private async syncConfigHash(state: SessionState): Promise<void> {
    if (state.lastConfigHash === this.configHash) return
    // Old frozen cards are never re-rendered. Only the session marker and
    // future projections adopt the new hash.
    try {
      const record: CtxlodStateRecord = {
        schemaVersion: 1,
        managed: true,
        activeConfigHash: this.configHash,
        ...(state.lastPersistedK === undefined
          ? (state.calibrated ? { calibrationK: Number(state.calibrator.k.toFixed(6)) } : {})
          : { calibrationK: Number(state.lastPersistedK.toFixed(6)) }),
      }
      await safeAppendLodRecord(state.session, record)
    } catch (error: unknown) {
      this.logger.warn('dsh-ctx-lod: could not update session config marker: ' + errorMessage(error))
    }
    state.lastConfigHash = this.configHash
  }

  private async resolveContextWindow(
    session: Session,
    selection: Readonly<ModelSelection>,
    signal: AbortSignal,
  ): Promise<number | undefined> {
    const latest = session.requestContext()
    if (
      latest !== undefined
      && latest.provider === selection.provider
      && latest.model === selection.model
      && positiveFinite(latest.contextWindow)
    ) {
      return latest.contextWindow
    }
    const key = selection.provider + '/' + selection.model
    if (this.contextWindows.has(key)) return this.contextWindows.get(key) ?? undefined
    const llm = this.ctx.llm as LlmRuntime | undefined
    if (llm === undefined || typeof llm.resolveModelInfo !== 'function') return undefined
    // Do not share an in-flight lookup across sessions: each caller's abort
    // signal must cancel only its own pre-step projection.
    const info = await llm.resolveModelInfo(selection.provider, selection.model, signal)
    const window = info.context?.contextWindow
    if (!positiveFinite(window)) return undefined
    this.contextWindows.set(key, window)
    return window
  }

  private async project(
    session: Session,
    selection: Readonly<ModelSelection>,
    signal: AbortSignal,
  ): Promise<void> {
    const state = this.ensureState(session)
    await this.flushCalibrationPersist(state)
    await this.syncConfigHash(state)
    if (signal.aborted) return
    const contextWindow = await this.resolveContextWindow(session, selection, signal)
    if (contextWindow === undefined || signal.aborted) return

    // Fork sidecars must be prepared before the first recursive snapshot.
    await this.brickSource?.prepare?.(session)
    if (signal.aborted) return
    await this.artifactSource?.prepare?.(session)
    if (signal.aborted) return

    const settle: SettleContext = {
      session,
      selection,
      signal,
      state,
      contextWindow,
      rules: { ...DEFAULT_SOLVER_RULES, ...(this.solverRules ?? {}) },
      halted: false,
    }
    let initial: SettlementSnapshot
    try {
      initial = await this.captureSettlementSnapshot(settle)
    } catch (error: unknown) {
      if (!signal.aborted) {
        this.logger.warn('dsh-ctx-lod: level 0 snapshot read stopped: ' + errorMessage(error))
      }
      return
    }
    if (signal.aborted) return
    // Fast mechanical repair runs before the decision snapshot. It never calls
    // an LLM. Only an actual append forces this one exceptional re-read.
    let repaired = false
    try {
      repaired = await this.brickSource?.replenishClosedTurns?.(session, initial.events, signal) ?? false
    } catch (error: unknown) {
      if (!signal.aborted) {
        this.logger.warn('dsh-ctx-lod: closed-turn mechanical backfill stopped: ' + errorMessage(error))
      }
    }
    if (signal.aborted) return
    if (repaired) {
      try {
        initial = await this.captureSettlementSnapshot(settle)
      } catch (error: unknown) {
        if (!signal.aborted) this.logger.warn('dsh-ctx-lod: post-backfill snapshot stopped: ' + errorMessage(error))
        return
      }
    }
    let finalSnapshot: SettlementSnapshot | undefined
    try {
      finalSnapshot = await this.settleFromLevel(settle, 0, initial)
    } catch (error: unknown) {
      if (!signal.aborted) {
        this.logger.warn('dsh-ctx-lod: pre-step recursive settlement stopped: ' + errorMessage(error))
      }
      return
    }
    if (signal.aborted || settle.halted) return
    // Invariant diagnostics observe only the final settled surface, once.
    if (finalSnapshot !== undefined) await this.checkStallAfterSettlement(settle, finalSnapshot)
  }

  /** Take a fresh immutable solver view after every lower-level commit. */
  private async captureSettlementSnapshot(s: SettleContext): Promise<SettlementSnapshot> {
    const { session, state, contextWindow, signal } = s
    const surfaceNodes = [...session.surface.nodes].map(Number)
    const events = await session.readEvents()
    signal.throwIfAborted()
    this.hydrateCalibration(state, events)
    const currentSurface = [...session.surface.nodes].map(Number)
    if (currentSurface.length !== surfaceNodes.length
      || currentSurface.some((seq, index) => seq !== surfaceNodes[index])) {
      throw new FoldConflictError('surface changed while reading a pre-step settlement snapshot')
    }
    const calibrator = state.calibrator
    const nodeTokens: number[] = []
    for (const seq of surfaceNodes) {
      const event = events[seq]
      if (event === undefined) throw new Error('orchestrator: surface node seq ' + String(seq) + ' is missing')
      const own = ownFoldSourceOf(event)
      nodeTokens.push(own === undefined
        ? calibrator.priceText(rawEventText(event))
        : calibrator.priceMeasured(own.cardTokens))
    }

    const turnIndex = readTurnIndex(
      events,
      session.header?.isSeeded === true,
      Number(session.inheritedEventCount ?? 0),
      Number(session.header?.delegationDepth ?? 0),
    )
    const brickViews = this.brickSource?.list(session, events) ?? []
    const rawBlocks = buildBlocks({
      events,
      surfaceNodes,
      nodeTokens,
      calibrator,
      turnIndex,
      heatHits: state.heatHits,
    })
    // Solver input must keep the pre-coalescing interim blocks: they add LOD1
    // replace pressure but must never be selected as L2 parent cards. The
    // coalesced view below remains the model-visible/projection view.
    const solverBlocks = rawBlocks.map(block => ({
      ...block,
      zoomHeat: zoomHeatFor(block, state.heatHits),
    }))
    const blocks = coalesceLogicalTurnBlocks(solverBlocks, events).map(block => ({
      ...block,
      zoomHeat: zoomHeatFor(block, state.heatHits),
    }))
    state.blocks = blocks
    for (const block of blocks) {
      if (block.kind === 'artifact' && block.foldSeq !== undefined) {
        state.foldAliases.set(block.foldSeq, block.sourceSpans)
      }
    }

    const readySegments = this.brickSource?.listReadySegments?.(session, events) ?? []
    const openTurnRange = turnIndex.openTurnId === undefined
      ? undefined
      : turnIndex.turnRanges.get(turnIndex.openTurnId)
    let openTurnUnfoldedRawTokens = 0
    if (openTurnRange !== undefined && readySegments.length > 0) {
      for (let i = 0; i < surfaceNodes.length; i += 1) {
        const seq = surfaceNodes[i] as number
        if (!surfaceNodeBelongsToTurn(events, seq, openTurnRange.startSeq, openTurnRange.endSeq)) continue
        const nodeEvent = events[seq]
        if (nodeEvent === undefined || ownFoldSourceOf(nodeEvent) !== undefined) continue
        openTurnUnfoldedRawTokens += nodeTokens[i] ?? 0
      }
    }
    const surfaceTokens = nodeTokens.reduce((sum, token) => sum + token, 0)
    let lastCachedIdx = state.lastCachedNodeSeq === null
      ? null
      : surfaceNodes.indexOf(state.lastCachedNodeSeq as number)
    if (lastCachedIdx === -1) lastCachedIdx = null
    if (lastCachedIdx === null) state.lastCachedNodeSeq = null

    const measureLod1 = (startIndex: number, endIndex: number) => {
      const plan = planFoldSpan({ events, surfaceNodes }, startIndex, endIndex)
      if (plan.startIndex !== startIndex || plan.endIndex !== endIndex) {
        throw new Error('orchestrator: LOD1 measurement range expanded beyond the raw run')
      }
      const card = renderLod1Card({
        events,
        plan,
        configHash: this.configHash,
        cardId: null,
        ...(session.header?.cwd === undefined ? {} : { cwd: session.header.cwd }),
      })
      return {
        cardTokens: calibrator.priceMeasured(card.source.cardTokens),
        rawTokens: calibrator.priceMeasured(card.source.rawTokens),
      }
    }
    const originalsById = new Map<string, LodArtifact>()
    const solverArtifacts: LodArtifact[] = []
    const restored = restoredLodArtifacts(events, session.header?.cwd)
    const mergedArtifacts = selectAvailableLodArtifacts(
      restored,
      this.artifactSource.list(String(session.id)),
      surfaceNodes,
    )
    for (const artifact of mergedArtifacts) {
      if (typeof artifact.id !== 'string' || artifact.id.length === 0 || originalsById.has(artifact.id)) continue
      if (!finiteNonNegative(artifact.cardTokens)) continue
      originalsById.set(artifact.id, artifact)
      solverArtifacts.push({ ...artifact, cardTokens: calibrator.priceMeasured(artifact.cardTokens) })
    }
    const lod1IdContext = this.brickSource === undefined ? undefined : buildLod1CardIdContext(events)
    const solverBricks: SolverLod1Brick[] | undefined = this.brickSource === undefined
      ? undefined
      : brickViews.map(view => ({
          turnStartSeq: view.record.turnStartSeq,
          turnEndSeq: view.record.turnEndSeq,
          sourceSpans: normalizeSourceSpans(view.record.sourceSpans),
          cardTokens: calibrator.priceMeasured(view.effectiveCardTokens),
          rawTokens: calibrator.priceMeasured(view.record.rawTokens),
          sourceCardTokens: view.effectiveCardTokens,
          sourceRawTokens: view.record.rawTokens,
          text: view.effectiveText,
          hasTurnSummary: view.hasTurnSummary,
          turnSummaryStatus: view.status,
          // Ids are born with the turn, never allocated from commit order.
          cardId: lod1CardIdForTurn(events, view.record.turnStartSeq, lod1IdContext) ?? view.record.cardId,
          ...(view.record.mediaRefs === undefined ? {} : { mediaRefs: view.record.mediaRefs }),
          ...(view.record.skills === undefined ? {} : { skills: view.record.skills }),
          ...(view.record.files === undefined ? {} : { files: view.record.files }),
        }))
    const input: SolverInput = {
      sessionId: String(session.id),
      mode: 'default',
      blocks: solverBlocks,
      events,
      nodeTokens,
      baseTokens: state.baseTokens,
      contextWindow,
      lastCachedIdx,
      availableArtifacts: solverArtifacts,
      ...(this.activePrebakesFor(String(session.id)).length === 0
        ? {}
        : { activePrebakes: this.activePrebakesFor(String(session.id)) }),
      ...(solverBricks === undefined ? {} : { availableLod1Bricks: solverBricks }),
      measureLod1,
      ...(this.solverRules === undefined ? {} : { rules: this.solverRules }),
    }
    let maxLevel = 0
    for (const block of solverBlocks) {
      if (block.level > maxLevel) maxLevel = block.level
    }
    return {
      surfaceNodes,
      events,
      nodeTokens,
      blocks,
      input,
      brickViews,
      solverBricks,
      originalsById,
      readySegments,
      ...(openTurnRange === undefined ? {} : { openTurnRange }),
      openTurnUnfoldedRawTokens,
      surfaceTokens,
      maxLevel,
    }
  }

  /**
   * Strictly monotonic bottom-up settlement. Every invocation reads the real
   * surface again, so a committed level -> level+1 card is visible to the next
   * recursive invocation. The only base case is level > current max level.
   */
  private async settleFromLevel(
    s: SettleContext,
    level: number,
    current?: SettlementSnapshot,
  ): Promise<SettlementSnapshot | undefined> {
    if (s.halted || s.signal.aborted) return current
    let snapshot = current
    if (snapshot === undefined) {
      try {
        snapshot = await this.captureSettlementSnapshot(s)
      } catch (error: unknown) {
        if (!s.signal.aborted) {
          this.logger.warn('dsh-ctx-lod: level ' + String(level) + ' snapshot read stopped: ' + errorMessage(error))
        }
        s.halted = true
        return undefined
      }
    }
    if (level > snapshot.maxLevel) return snapshot

    // The open super-turn path is the other level-0 decision. A committed
    // segment keeps the old one-segment-per-pre-step boundary; strictly moving
    // on to level 1 still lets already-complete higher cards settle normally.
    if (level === 0) {
      let segmentCommitted = false
      try {
        segmentCommitted = await this.commitReadySegment(snapshot, s)
      } catch (error: unknown) {
        if (!s.signal.aborted) {
          this.logger.warn('dsh-ctx-lod: segment replacement skipped: ' + errorMessage(error))
        }
        s.halted = true
        return snapshot
      }
      if (segmentCommitted) {
        try {
          snapshot = await this.captureSettlementSnapshot(s)
        } catch (error: unknown) {
          if (!s.signal.aborted) this.logger.warn('dsh-ctx-lod: post-segment snapshot read stopped: ' + errorMessage(error))
          s.halted = true
          return snapshot
        }
        return this.settleFromLevel(s, 1, snapshot)
      }
    }

    let decision: SolverDecision
    try {
      decision = solveLevel(snapshot.input, level)
    } catch (error: unknown) {
      if (!s.signal.aborted) {
        this.logger.warn('dsh-ctx-lod: level ' + String(level) + ' solve failed: ' + errorMessage(error))
      }
      s.halted = true
      return snapshot
    }
    stateLayerTotals(s, decision)
    this.emitPrebakeRequests(decision, s, snapshot)
    let committed = false
    if (decision.actions.length > 0) {
      try {
        await this.commitSettlementActions(snapshot, decision.actions, s)
        committed = true
      } catch (error: unknown) {
        if (!s.signal.aborted) {
          this.logger.warn('dsh-ctx-lod: level ' + String(level) + ' settlement commit stopped: ' + errorMessage(error))
        }
        s.halted = true
        return snapshot
      }
    }
    if (committed) {
      try {
        snapshot = await this.captureSettlementSnapshot(s)
      } catch (error: unknown) {
        if (!s.signal.aborted) {
          this.logger.warn('dsh-ctx-lod: level ' + String(level + 1) + ' snapshot read stopped: ' + errorMessage(error))
        }
        s.halted = true
        return snapshot
      }
    }
    if (snapshot.maxLevel <= level) return snapshot
    return this.settleFromLevel(s, level + 1, snapshot)
  }

  private async commitReadySegment(snapshot: SettlementSnapshot, s: SettleContext): Promise<boolean> {
    const { session, state } = s
    const { surfaceNodes, events, readySegments, openTurnRange, openTurnUnfoldedRawTokens, surfaceTokens } = snapshot
    if (readySegments.length === 0 || openTurnRange === undefined) return false
    const emergencyReached = s.contextWindow > 0
      && state.baseTokens + surfaceTokens >= s.contextWindow * s.rules.emergencyCeilingRatio
    if (openTurnUnfoldedRawTokens < s.rules.lod0ReplaceTokens && !emergencyReached) return false
    for (const segment of readySegments) {
      const startIndex = surfaceNodes.indexOf(segment.startSeq)
      const endIndex = surfaceNodes.indexOf(segment.endSeq)
      if (startIndex < 0 || endIndex < startIndex) continue
      const rangeNodes = surfaceNodes.slice(startIndex, endIndex + 1)
      if (rangeNodes.some(seq => ownFoldSourceOf(events[seq]) !== undefined)) continue
      let segmentPlan
      try {
        segmentPlan = planFoldSpan({ events, surfaceNodes }, startIndex, endIndex)
      } catch {
        continue
      }
      if (segmentPlan.startIndex !== startIndex || segmentPlan.endIndex !== endIndex) continue
      const expectedSpans = normalizeSourceSpans(segment.sourceSpans)
      if (!sameSpanLists(segmentPlan.sourceSpans, expectedSpans)) continue
      s.signal.throwIfAborted()
      const committed = await commitLod1Fold({
        session,
        startIndex,
        endIndex,
        configHash: this.configHash,
        prebuilt: {
          text: segment.text,
          rawTokens: segment.rawTokens,
          sourceSpans: expectedSpans,
          hasTurnSummary: segment.hasTurnSummary,
          ...(segment.segmentId === undefined ? {} : { segmentId: segment.segmentId }),
          turnStartSeq: segment.turnStartSeq,
          ...(segment.cardId === undefined ? {} : { cardId: segment.cardId }),
          ...(segment.mediaRefs === undefined ? {} : { mediaRefs: segment.mediaRefs }),
          ...(segment.skills === undefined ? {} : { skills: segment.skills }),
          ...(segment.files === undefined ? {} : { files: segment.files }),
        },
      })
      state.foldAliases.set(Number(committed.seq), normalizeSourceSpans(committed.source.sourceSpans))
      this.adjustCacheAfterCommit(state, startIndex)
      return true
    }
    return false
  }

  private emitPrebakeRequests(decision: SolverDecision, s: SettleContext, snapshot: SettlementSnapshot): void {
    const { state, session, selection } = s
    // Restart calibration gate: do not schedule a brand-new L2+ bake from an
    // uncalibrated default k and a missing in-process hot boundary. The next
    // pre-step after the first main usage will emit with a reliable target.
    if (state.lastCachedNodeSeq === null && !state.calibrated && state.historicalUsage) return
    const triggerSeq = snapshot.events.length === 0 ? undefined : Number(snapshot.events[snapshot.events.length - 1]?.seq)
    const samePrefixFamily = (left: readonly number[], right: readonly number[]): boolean => {
      const shorter = Math.min(left.length, right.length)
      if (shorter === 0 || left[0] !== right[0]) return false
      for (let index = 0; index < shorter; index += 1) if (left[index] !== right[index]) return false
      return true
    }
    const remember = (diagnostic: PrebakeDispatchDiagnostic): void => {
      state.lastPrebakeDispatch = diagnostic
    }
    for (const request of decision.prebakeRequests) {
      const base = {
        ...(triggerSeq === undefined || !Number.isFinite(triggerSeq) ? {} : { triggerSeq }),
        key: request.key,
        targetLevel: request.targetLevel,
        parentFoldSeqs: [...request.parentFoldSeqs],
        parentCardIds: [...(request.parentCardIds ?? [])],
      }
      const ready = [...snapshot.originalsById.values()].find(artifact => {
        const parents = artifact.parentFoldSeqs
        return artifact.level === request.targetLevel && parents !== undefined
          && parents.length >= request.parentFoldSeqs.length
          && request.parentFoldSeqs.every((seq, index) => parents[index] === seq)
      })
      if (ready !== undefined) {
        remember({ ...base, status: 'skipped', reason: 'covered by ready artifact ' + ready.id })
        continue
      }
      const active = this.activePrebakesFor(String(session.id)).find(task =>
        task.targetLevel === request.targetLevel && samePrefixFamily(task.parentFoldSeqs, request.parentFoldSeqs))
      if (active !== undefined) {
        remember({ ...base, status: 'skipped', reason: 'covered by live bake task ' + active.parentFoldSeqs.join(',') })
        continue
      }
      if (this.onPrebakeRequest === undefined) {
        remember({ ...base, status: 'skipped', reason: 'no pre-bake sink is configured' })
        continue
      }
      try {
        const sink = this.onPrebakeRequest
        const rawAdmission = sink(request, {
          session,
          modelSelection: selection,
          lastCachedNodeSeq: state.lastCachedNodeSeq,
        })
        const admission = rawAdmission as BakeAdmission | undefined
        if (admission === undefined) {
          remember({ ...base, status: 'accepted', admission: 'queued', reason: 'sink accepted without a structured result' })
        } else if (admission.accepted) {
          remember({ ...base, status: 'accepted', admission: admission.status, ...(admission.reason === undefined ? {} : { reason: admission.reason }) })
        } else if (admission.status === 'duplicate') {
          remember({ ...base, status: 'skipped', admission: admission.status, ...(admission.reason === undefined ? {} : { reason: admission.reason }) })
        } else {
          remember({ ...base, status: 'rejected', admission: admission.status, reason: admission.reason ?? 'baker rejected the request' })
        }
      } catch (error: unknown) {
        const reason = 'pre-bake sink failed: ' + errorMessage(error)
        remember({ ...base, status: 'rejected', reason })
        this.logger.warn('dsh-ctx-lod: ' + reason)
      }
    }
  }

  private activePrebakesFor(sessionId: string): ActivePrebake[] {
    const tasks = this.artifactSource.listBakeTasks?.(sessionId) ?? []
    const active: ActivePrebake[] = []
    for (const task of tasks) {
      if (task.kind !== 'lod2' || task.targetLevel === undefined) continue
      if (task.status !== 'queued' && task.status !== 'waiting-cache'
        && task.status !== 'baking' && task.status !== 'cooling-down') continue
      if (task.parentFoldSeqs === undefined || task.parentFoldSeqs.length === 0) continue
      active.push({ targetLevel: task.targetLevel, parentFoldSeqs: task.parentFoldSeqs })
    }
    return active
  }

  private async commitSettlementActions(
    snapshot: SettlementSnapshot,
    rawActions: readonly SolverAction[],
    s: SettleContext,
  ): Promise<void> {
    const { state, session, signal } = s
    const actions = [...rawActions].sort((a, b) => b.startIndex - a.startIndex)
    let expectedSurface = [...snapshot.surfaceNodes]
    let expectedEventCount = snapshot.events.length
    const assertCurrent = (): void => {
      const nodes = [...session.surface.nodes].map(Number)
      if (nodes.length !== expectedSurface.length
        || nodes.some((seq, index) => seq !== expectedSurface[index])) {
        throw new FoldConflictError('surface changed while settling a pre-step level')
      }
      if (Number(session.seq) !== expectedEventCount) {
        throw new FoldConflictError('log changed while settling a pre-step level')
      }
    }
    {
      for (const action of actions) {
        signal.throwIfAborted()
        assertCurrent()
        let committedSeq: number
        let committedSpans: readonly (readonly [number, number])[]
        let cacheStartIndex = action.startIndex
        if (action.kind === 'fold-raw-to-lod1') {
          const brick = action.lod1Brick
          const committed = await commitLod1Fold({
            session,
            startIndex: action.startIndex,
            endIndex: action.endIndex,
            configHash: this.configHash,
            ...(brick === undefined ? {} : {
              prebuilt: {
                text: brick.text,
                rawTokens: brick.sourceRawTokens,
                sourceSpans: brick.sourceSpans,
                hasTurnSummary: brick.hasTurnSummary,
                ...(brick.cardId === undefined ? {} : { cardId: brick.cardId }),
                ...(brick.mediaRefs === undefined ? {} : { mediaRefs: brick.mediaRefs }),
                ...(brick.skills === undefined ? {} : { skills: brick.skills }),
                ...(brick.files === undefined ? {} : { files: brick.files }),
              },
            }),
          })
          committedSeq = Number(committed.seq)
          committedSpans = committed.source.sourceSpans
        } else {
          if (action.artifact === undefined) throw new Error('orchestrator: promotion action has no artifact')
          const original = snapshot.originalsById.get(action.artifact.id)
          if (original === undefined) throw new Error('orchestrator: promotion action references an unknown artifact')
          const committed = await commitHigherLodFold({
            session,
            startIndex: action.startIndex,
            endIndex: action.endIndex,
            configHash: this.configHash,
            artifact: original,
          })
          committedSeq = Number(committed.seq)
          committedSpans = committed.source.sourceSpans
          cacheStartIndex = committed.changedStartIndex
        }
        state.foldAliases.set(committedSeq, normalizeSourceSpans(committedSpans))
        this.adjustCacheAfterCommit(state, cacheStartIndex)
        expectedSurface = [...session.surface.nodes].map(Number)
        expectedEventCount = Number(session.seq)
      }
    }
  }

  /** Final-surface invariant diagnostic; runs once after the whole recursion. */
  private async checkStallAfterSettlement(s: SettleContext, snapshot: SettlementSnapshot): Promise<void> {
    const { state, session, signal } = s
    if (signal.aborted) return
    let decision: SolverDecision
    try {
      decision = solve(snapshot.input)
    } catch (error: unknown) {
      this.logger.warn('dsh-ctx-lod: stall check skipped: ' + errorMessage(error))
      return
    }
    const { blocks, brickViews, solverBricks } = snapshot
    const lod0Tokens = blocks.reduce(
      (sum, block) => block.level === 0 && block.kind === 'raw-turn' ? sum + block.currentTokens : sum,
      0,
    )
    const hasPendingBlocking = decision.deferredPendingBricks > 0
      || decision.prebakeRequests.length > 0
      || brickViews.some(view => view.status === 'pending')
    if (lod0Tokens >= s.rules.lod0ReplaceTokens && decision.actions.length === 0 && !hasPendingBlocking) {
      const findBrick = (block: SolverBlock): SolverLod1Brick | undefined => {
        if (solverBricks === undefined || block.turnStartSeq === undefined || block.turnEndSeq === undefined) return undefined
        const blockSpans = normalizeSourceSpans(block.sourceSpans)
        return solverBricks.find(brick =>
          brick.turnStartSeq === block.turnStartSeq
          && brick.turnEndSeq === block.turnEndSeq
          && sameSpanLists(normalizeSourceSpans(brick.sourceSpans), blockSpans))
      }
      const detail = {
        sessionId: String(session.id),
        lod0Tokens,
        lod0ReplaceTokens: s.rules.lod0ReplaceTokens,
        contextWindow: s.contextWindow,
        blocks: blocks.map(block => {
          let reason: string
          if (block.kind === 'opaque') reason = 'opaque'
          else if (block.kind !== 'raw-turn' || block.level !== 0) reason = 'not-lod0'
          else if (block.protected) reason = 'protected'
          else if (block.zoomHeat >= 2) reason = 'zoom-pinned'
          else {
            const brick = findBrick(block)
            if (brick === undefined) reason = 'no-lod1-brick'
            else if (brick.turnSummaryStatus === 'pending') reason = 'pending-turn-summary'
            else if (brick.cardTokens >= block.currentTokens && block.containsInterim !== true) reason = 'unprofitable'
            else reason = 'not-selected'
          }
          return {
            id: block.id,
            range: [block.startIndex, block.endIndex],
            kind: block.kind,
            level: block.level,
            currentTokens: block.currentTokens,
            sourceSpans: block.sourceSpans,
            ...(block.turnStartSeq === undefined ? {} : { turnStartSeq: block.turnStartSeq }),
            ...(block.turnEndSeq === undefined ? {} : { turnEndSeq: block.turnEndSeq }),
            ...(block.containsInterim === true ? { containsInterim: true } : {}),
            reason,
          }
        }),
      }
      const signature = JSON.stringify(detail)
      if (state.lastStallSignature !== signature) {
        state.lastStallSignature = signature
        this.logger.warn('ctxlod:stall-detected ' + signature)
      }
    } else {
      state.lastStallSignature = undefined
    }
  }

  private adjustCacheAfterCommit(state: SessionState, startIndex: number): void {
    if (state.lastCachedNodeSeq !== null) {
      const nodes = [...state.session.surface.nodes].map(Number)
      const cachedIndex = nodes.indexOf(state.lastCachedNodeSeq)
      if (cachedIndex < 0 || cachedIndex >= startIndex) {
        state.lastCachedNodeSeq = startIndex > 0 ? (nodes[startIndex - 1] ?? null) : null
      }
    }
    // Even an unchanged (or still absent) cached boundary wakes cache-gated
    // bakes: a committed fold may have evicted their required parent cards,
    // and waitForCachedParent resolves that stale task only when rechecked.
    this.artifactSource.noteCachedBoundary?.(String(state.session.id), state.lastCachedNodeSeq)
  }

  private noteMainRequest(options: GenerateOptions): void {
    if (options.sessionId === undefined) return
    const state = this.states.get(String(options.sessionId))
    if (state === undefined || !this.guard.isManaged(state.session)) return
    const { weightedUnits, imageCount } = weighGenerateOptions(options)
    const lastNode = state.session.surface.nodes[state.session.surface.nodes.length - 1]
    state.pendingRequest = {
      weightedUnits,
      staticWeightedUnits: weighStaticOptions(options),
      imageCount,
      lastSurfaceNodeSeq: lastNode === undefined ? null : Number(lastNode),
    }
    // Debug-only prefix fingerprint: an in-memory digest of the exact system
    // and leading messages sent upstream, so an unexpected 0% cache read can
    // be checked by comparing two log lines. No request/state side effects.
    if (typeof this.logger.debug === 'function') {
      try {
        const fingerprint = requestPrefixFingerprint(options)
        this.logger.debug('ctxlod:request-prefix ' + JSON.stringify({
          sessionId: String(options.sessionId),
          ...fingerprint,
        }))
      } catch {
        // Best-effort debug logging only.
      }
    }
  }

  private noteCommittedEvent(session: Session, event: SessionEvent): void {
    const usage = usageFromEvent(event)
    if (usage === undefined) return
    const state = this.states.get(String(session.id))
    if (state === undefined || !this.guard.isManaged(session)) return
    const pending = state.pendingRequest
    if (pending === undefined) return
    state.pendingRequest = undefined
    const adopted = state.calibrator.observe({
      weightedUnits: pending.weightedUnits,
      imageCount: pending.imageCount,
      usage,
    })
    if (adopted) state.calibrated = true
    state.historicalUsage = true
    this.scheduleCalibrationPersist(session, state)
    state.baseTokens = state.calibrator.priceUnits(pending.staticWeightedUnits)
    // A successful request always provides the next round's cache boundary.
    // Some routes omit cacheWriteTokens; requiring an explicit nonzero counter
    // would discard the anchor and misreport next-round hot recomputation.
    const present = pending.lastSurfaceNodeSeq !== null
      && session.surface.nodes.some(seq => Number(seq) === pending.lastSurfaceNodeSeq)
    state.lastCachedNodeSeq = present ? pending.lastSurfaceNodeSeq : null
    this.artifactSource.noteCachedBoundary?.(String(session.id), state.lastCachedNodeSeq)
  }

  /**
   * Record successful recall-tool calls. Heat is keyed to immutable source
   * intervals, so a hit on a raw turn survives later LOD1/LOD2 consolidation.
   * Historical card hits additionally contribute their frozen sourceSpans,
   * because a card's own seq is not inside the raw spans of its current owner.
   */
  recordRecall(
    session: Session,
    requestedSeqs: readonly number[],
    recalledCardSpans: readonly (readonly (readonly [number, number])[])[] = [],
  ): void {
    if (this.disposed || !this.guard.isManaged(session)) return
    const state = this.ensureState(session)
    state.calibrator.noteRecall()
    const targets = [...new Set(requestedSeqs)]
    const hitSpans: Span[][] = []
    const covered = new Set<number>()
    const aliased = new Set<number>()
    for (const block of state.blocks) {
      if (block.kind === 'opaque') continue
      const hits = targets.filter(seq =>
        block.foldSeq === seq || block.sourceSpans.some(([start, end]) => seq >= start && seq <= end))
      if (hits.length === 0) continue
      for (const seq of hits) covered.add(seq)
      hitSpans.push(block.sourceSpans.map(([start, end]) => [start, end] as Span))
    }
    for (const seq of targets) {
      if (covered.has(seq)) continue
      const alias = state.foldAliases.get(seq)
      if (alias === undefined) continue
      if (!aliased.has(seq)) {
        aliased.add(seq)
        hitSpans.push(alias.map(([start, end]) => [start, end] as Span))
      }
      covered.add(seq)
    }
    for (const spans of recalledCardSpans) {
      const normalized = normalizeSourceSpans(spans)
      if (normalized.length > 0) hitSpans.push(normalized)
    }
    const uncovered = targets.filter(seq => !covered.has(seq))
    if (hitSpans.length > 0 || uncovered.length > 0) {
      state.heatHits.push({ spans: hitSpans, seqs: uncovered })
    }
  }

  /** Snapshot for tests and host diagnostics; no mutation implied. */
  telemetry(session: Pick<Session, 'id' | 'surface'>): OrchestratorTelemetry | undefined {
    const state = this.states.get(String(session.id))
    if (state === undefined) return undefined
    const nodes = [...session.surface.nodes].map(Number)
    const idx = state.lastCachedNodeSeq === null ? -1 : nodes.indexOf(state.lastCachedNodeSeq)
    return {
      configHash: state.lastConfigHash,
      lastCachedNodeSeq: state.lastCachedNodeSeq,
      lastCachedIdx: idx >= 0 ? idx : null,
      blockCount: state.blocks.length,
      calibrator: state.calibrator.telemetry(),
    }
  }

  /** Direct calibrator access for focused orchestration tests. */
  calibratorOf(session: Pick<Session, 'id'>): TokenCalibrator | undefined {
    return this.states.get(String(session.id))?.calibrator
  }
}
