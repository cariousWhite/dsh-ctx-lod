/**
 * Per-turn background brick factory + intra-turn super-turn pipeline (SPEC v3).
 *
 * Every managed `turn/end` persists a deterministic LOD1 brick. Heavy turns
 * additionally launch one silent hot-prefix self-summary. A single turn that
 * crosses LOD0 P0 (150k) mid-turn instead launches a segment summary over its
 * closed step boundary while skipping the active [User] input; the
 * orchestrator is the only place allowed to commit a ready segment at M0.
 */

import type { Context } from '@deepseek-ai/cordis'
import type { LlmRuntime, TokenUsage } from '@deepseek-ai/dsh-llm'
import type { Session, SessionEvent, SessionMessageProjection } from '@deepseek-ai/dsh-session'
import { foldSurface } from '@deepseek-ai/dsh-session-store'
import { normalizeSourceSpans, ownFoldSourceOf, planFoldSpan, surfaceNodeBelongsToTurn } from '../core/spans.js'
import { indexTurns, lod1CardIdForTurn, turnOpenAt } from '../core/turn-index.js'
import { rawEventText, renderLod1Card } from '../core/lod1.js'
import { estimateTokens } from '../core/tokens.js'
import type { TokenCalibrator } from '../core/token-calibrator.js'
import { PERIODIC_REMINDER_KINDS } from '../core/transcript.js'
import {
  DEFAULT_NON_BODY_SUMMARY_THRESHOLD,
  attachTurnSummaryToLod1Text,
  buildLod1BrickView,
  buildPreviousSegmentAnchor,
  buildSelfSummaryPrompt,
  measureTurnNonBodyTokens,
  parseTurnSegmentRecord,
  parseTurnSummaryRecord,
  restoredLod1Bricks,
  restoredTurnSegments,
  restoredTurnSummaries,
  segmentKey,
  sha256Text,
  turnKey,
  validateTurnSummaryMarkdown,
} from '../core/turn-summary.js'
import { attachRecapSectionsToLod1Text, formatLod1RecapSections, type Lod1RecapSection } from '../core/turn-summary.js'
import {
  type BackgroundBakeStatus,
  type BackgroundBakeTask,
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
import { backoffDelayMs, failureToError, isRetryable, waitForRetry } from './baker.js'
import { safeAppendLodRecord, type AppendRecord, type GuardLogger, type SessionGuard } from './guard.js'
import { runHotPrefixSummary } from './hot-prefix.js'
import { DEFAULT_SOLVER_RULES } from '../core/solver.js'
import { discoverForkPeers, inheritForkLodRecords, type ForkLookup, type ForkPeer } from './fork-inheritance.js'
import { registerBackgroundTaskProvider } from './task-registry.js'
import { UsageLedger, type RecallUsageCategory, type RecallUsageLedger } from './usage-ledger.js'
import type { HotPrefixRunResult } from './hot-prefix.js'

export interface Lod1SegmentReplacement {
  readonly key: string
  readonly turnStartSeq: number
  /** Internal interim segment label (`S1-1`); never an L1 ordinal. */
  readonly segmentId?: string
  readonly startSeq: number
  readonly endSeq: number
  readonly sourceSpans: readonly (readonly [number, number])[]
  readonly text: string
  readonly rawTokens: number
  readonly hasTurnSummary: boolean
  readonly cardId?: string
  readonly mediaRefs?: readonly import('../types.js').LodMediaRef[]
  readonly skills?: readonly import('../types.js').LodSkillRef[]
  readonly files?: readonly import('../types.js').LodFileRef[]
}

export interface Lod1BrickSource {
  /** One-time Fork inheritance/subscription preparation before reading views. */
  prepare?(session: Session): Promise<void>
  list(session: Session, events: readonly SessionEvent[]): readonly Lod1BrickView[]
  /** Ready intra-turn segment bricks for the currently open turn, not yet on surface. */
  listReadySegments?(session: Session, events: readonly SessionEvent[]): readonly Lod1SegmentReplacement[]
  /** Memory-only background summary job snapshot for ctx_recall(list=true). */
  listTasks?(sessionId: string): readonly BackgroundBakeTask[]
  /** Mechanically backfill closed turns that have no formal or background brick yet. */
  replenishClosedTurns?(
    session: Session,
    events?: readonly SessionEvent[],
    signal?: AbortSignal,
  ): Promise<boolean>
}

export interface TurnSummarizerOptions {
  readonly guard: Pick<SessionGuard, 'isManaged'>
  readonly configHash: string
  readonly logger?: GuardLogger
  readonly getProjections?: () => readonly SessionMessageProjection[]
  /** Current route calibration shared with the orchestrator's P0 accounting. */
  readonly getCalibrator?: (session: Session) => Pick<TokenCalibrator, 'priceText'> | undefined
  readonly thresholdTokens?: number
  /** LOD0 original-text pre-bake line (default 150_000) used by step/end segment detection. */
  readonly lod0PrebakeTokens?: number
  /** Minimum original raw tokens a new interim segment must cover (default 50_000). */
  readonly minSegmentRawTokens?: number
  readonly maxRetries?: number
  readonly retryBaseDelayMs?: number
  readonly retryMaxDelayMs?: number
  readonly wait?: (delayMs: number, signal: AbortSignal) => Promise<void>
  readonly now?: () => number
  readonly appendRecord?: AppendRecord
  /** Live/persisted peers used to inherit pre-cut sidecars on a seeded Fork. */
  readonly forkLookup?: ForkLookup
}

export const DEFAULT_TURN_SUMMARY_MAX_RETRIES = 1
export const DEFAULT_MIN_SEGMENT_RAW_TOKENS = 50_000
const DEFAULT_RETRY_BASE_DELAY_MS = 2_000
const DEFAULT_RETRY_MAX_DELAY_MS = 30_000

interface MutableBrick {
  record: Lod1BrickRecord
  status: TurnSummaryStatus
  summaryMarkdown?: string
  summaryRecord?: TurnSummaryRecord
  /** Parent job this inherited pending brick subscribes to (never a second call). */
  waitingOnParentJob?: string
}

interface MutableSegment {
  record: TurnSegmentRecord
  completion?: Promise<void>
  resolveCompletion?: () => void
  waitingOnParentJob?: string
}

interface BrickFollower {
  readonly key: string
  readonly session: Session
  readonly state: FactoryState
  readonly brick: MutableBrick
}

interface SegmentFollower {
  readonly key: string
  readonly session: Session
  readonly state: FactoryState
  readonly segment: MutableSegment
}

interface BrickSummaryJob {
  readonly kind: 'brick'
  readonly key: string
  readonly session: Session
  readonly brick: MutableBrick
  readonly controller: AbortController
  attempts: number
  phase: BackgroundBakeStatus
  readonly startedAt: number
  lastError?: string
  parentCardIds: readonly string[]
  readonly followers?: BrickFollower[]
  /** Present when this brick job closes a segmented super turn in the background. */
  readonly superTurn?: {
    readonly range: { readonly startSeq: number; readonly endSeq: number }
    readonly segments: readonly MutableSegment[]
  }
}

interface SegmentSummaryJob {
  readonly kind: 'segment'
  readonly key: string
  readonly session: Session
  readonly segment: MutableSegment
  readonly record: TurnSegmentRecord
  readonly controller: AbortController
  attempts: number
  phase: BackgroundBakeStatus
  readonly startedAt: number
  lastError?: string
  parentCardIds: readonly string[]
  readonly followers?: SegmentFollower[]
}

type SummaryJob = BrickSummaryJob | SegmentSummaryJob

interface FactoryState {
  readonly bricks: Map<string, MutableBrick>
  readonly segments: Map<string, MutableSegment>
  readonly queue: SummaryJob[]
  active?: SummaryJob
  cancelled: boolean
  /** Terminally failed jobs kept only for read-only status visibility. */
  failed: Map<string, SummaryJob>
}

function finiteNonNegative(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

function abortReason(signal: AbortSignal): unknown {
  return signal.reason ?? new Error('dsh-ctx-lod: operation aborted')
}

function awaitWithSignal<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  if (signal.aborted) return Promise.reject(abortReason(signal))
  return new Promise<T>((resolve, reject) => {
    const cleanup = (): void => { signal.removeEventListener('abort', onAbort) }
    const onAbort = (): void => {
      cleanup()
      reject(abortReason(signal))
    }
    signal.addEventListener('abort', onAbort, { once: true })
    promise.then(
      value => { cleanup(); resolve(value) },
      (error: unknown) => { cleanup(); reject(error) },
    )
  })
}

function withOptionalSignal<T>(promise: Promise<T>, signal: AbortSignal | undefined): Promise<T> {
  return signal === undefined ? promise : awaitWithSignal(promise, signal)
}

/** Only an explicitly completed turn may persist a brick or launch summaries. */
function isCompletedTurnEndEvent(event: SessionEvent | undefined): boolean {
  if (event === undefined || (event.type as string) !== 'turn/end') return false
  const data = event.data as unknown
  if (!isRecord(data)) return false
  const reason = data.reason
  if (reason === 'completed') return true
  return isRecord(reason) && reason.kind === 'completed'
}

function turnEndCompletedAt(events: readonly SessionEvent[], endSeq: number): boolean {
  return isCompletedTurnEndEvent(events[endSeq])
}

/**
 * Surface nodes that belong to one turn's own LOD1 material. Formal committed
 * fold cards (whose seqs may fall inside a later turn's numeric range when
 * committed mid-turn), stale host replacements and system/message nodes are
 * never collected; only this turn's raw nodes and own interim segments remain.
 */
function turnSurfaceNodes(
  events: readonly SessionEvent[],
  surfaceNodes: readonly number[],
  turnStartSeq: number,
  turnEndSeq?: number,
): number[] {
  return surfaceNodes.filter(seq => surfaceNodeBelongsToTurn(events, seq, turnStartSeq, turnEndSeq))
}

function turnRangeEndingAt(events: readonly SessionEvent[], endSeq: number): { startSeq: number; endSeq: number } | undefined {
  if (!Number.isSafeInteger(endSeq) || endSeq < 0 || endSeq >= events.length) return undefined
  if ((events[endSeq]?.type as string) !== 'turn/end') return undefined
  for (let seq = endSeq - 1; seq >= 0; seq -= 1) {
    const type = events[seq]?.type as string | undefined
    if (type === 'turn/start') return { startSeq: seq, endSeq }
    if (type === 'turn/end') return undefined
  }
  return undefined
}

function openTurnAt(events: readonly SessionEvent[], endSeq: number): { startSeq: number } | undefined {
  for (let seq = Math.min(endSeq, events.length - 1); seq >= 0; seq -= 1) {
    const type = events[seq]?.type as string | undefined
    if (type === 'turn/start') return { startSeq: seq }
    if (type === 'turn/end') return undefined
  }
  return undefined
}

function isTurnOpen(events: readonly SessionEvent[], turnStartSeq: number): boolean {
  // A newer turn/start proves the previous turn was cut off (power loss or
  // forced kill), even when no turn/end was ever persisted.
  return turnOpenAt(events, turnStartSeq)
}

function findTurnUserSeq(events: readonly SessionEvent[], startSeq: number, endSeq: number): number | undefined {
  for (let seq = startSeq + 1; seq <= endSeq; seq += 1) {
    const event = events[seq]
    if (event?.type !== 'user/message') continue
    if (ownFoldSourceOf(event) !== undefined) continue
    const data = event.data as unknown
    const source = isRecord(data) && isRecord(data.source) ? data.source : undefined
    const kind = typeof source?.kind === 'string' ? source.kind : undefined
    // Host reminders and classified notices are not the human's question.
    if (kind !== undefined && (kind !== 'user' || PERIODIC_REMINDER_KINDS.has(kind))) continue
    return seq
  }
  return undefined
}

function lastAssistantSeq(events: readonly SessionEvent[], startSeq: number, endSeq: number): number | null {
  for (let seq = endSeq; seq >= startSeq; seq -= 1) {
    if (events[seq]?.type === 'assistant/message') return seq
  }
  return null
}

/**
 * The open turn's own still-unfolded raw volume. Closed turns and applied
 * interim segment cards are both excluded: only raw surface nodes strictly
 * after this turn's `turn/start` count. This is the sole input to Rule B.
 */
function countOpenTurnUnfoldedRawTokens(
  events: readonly SessionEvent[],
  surfaceNodes: readonly number[],
  turnStartSeq: number,
  priceText: (text: string) => number = estimateTokens,
): number {
  let tokens = 0
  for (const seq of surfaceNodes) {
    if (!surfaceNodeBelongsToTurn(events, seq, turnStartSeq)) continue
    const event = events[seq]
    if (event === undefined) continue
    // Interim segment cards are already folded; only unfolded raw nodes count.
    if (ownFoldSourceOf(event) !== undefined) continue
    tokens += priceText(rawEventText(event))
  }
  return tokens
}

function turnOrdinalAt(events: readonly SessionEvent[], turnStartSeq: number): number {
  let ordinal = 0
  for (let seq = 0; seq <= turnStartSeq && seq < events.length; seq += 1) {
    if (events[seq]?.type === 'turn/start') ordinal += 1
  }
  return Math.max(1, ordinal)
}

function segmentApplied(
  events: readonly SessionEvent[],
  surfaceNodes: readonly number[],
  record: TurnSegmentRecord,
): boolean {
  for (const seq of surfaceNodes) {
    const own = ownFoldSourceOf(events[seq])
    if (own === undefined) continue
    if (own.coveredMinSeq <= record.coveredMinSeq && own.coveredMaxSeq >= record.coveredMaxSeq) return true
  }
  return false
}

function usageRecordOf(usage: TokenUsage | undefined): TurnSummaryUsageRecord | undefined {
  if (usage === undefined) return undefined
  if (!finiteNonNegative(usage.inputTokens) || !finiteNonNegative(usage.outputTokens)) return undefined
  const cacheRead = finiteNonNegative(usage.cacheReadTokens) ? usage.cacheReadTokens : 0
  const cacheWrite = finiteNonNegative(usage.cacheWriteTokens) ? usage.cacheWriteTokens : 0
  return {
    inputTokens: usage.inputTokens,
    cacheReadTokens: cacheRead,
    cacheWriteTokens: cacheWrite,
    outputTokens: usage.outputTokens,
    ...(finiteNonNegative(usage.reasoningTokens) ? { reasoningTokens: usage.reasoningTokens } : {}),
    ...(finiteNonNegative(usage.totalTokens) ? { totalTokens: usage.totalTokens } : {}),
  }
}

export class TurnSummarizer implements Lod1BrickSource {
  private readonly llm: LlmRuntime
  private readonly guard: Pick<SessionGuard, 'isManaged'>
  private readonly configHash: string
  private readonly logger: GuardLogger
  private readonly getProjections: (() => readonly SessionMessageProjection[]) | undefined
  private readonly getCalibrator: ((session: Session) => Pick<TokenCalibrator, 'priceText'> | undefined) | undefined
  private readonly thresholdTokens: number
  private readonly lod0PrebakeTokens: number
  private readonly minSegmentRawTokens: number
  private readonly maxRetries: number
  private readonly retryBaseDelayMs: number
  private readonly retryMaxDelayMs: number
  private readonly wait: (delayMs: number, signal: AbortSignal) => Promise<void>
  private readonly now: () => number
  private readonly appendRecord: AppendRecord | undefined
  private readonly states = new Map<string, FactoryState>()
  private readonly jobs = new Map<string, SummaryJob>()
  private readonly handledEnds = new Map<string, Set<number>>()
  private readonly inProgressEnds = new Set<string>()
  private readonly eventChains = new Map<string, Promise<void>>()
  private readonly forkLookup: ForkLookup
  /** One idempotent prepare promise per session. */
  private readonly prepared = new Map<string, Promise<void>>()
  /** Source peer ids discovered for a seeded child. */
  private readonly forkPeerIds = new Map<string, readonly string[]>()
  private readonly statusBindings = new WeakSet<object>()
  private readonly listeners: (() => void)[] = []
  private readonly usageLedger = new UsageLedger()
  private disposed = false

  constructor(ctx: Pick<Context, 'llm'>, options: TurnSummarizerOptions) {
    this.llm = ctx.llm
    this.guard = options.guard
    this.configHash = options.configHash
    this.logger = options.logger ?? console
    this.getProjections = options.getProjections
    this.getCalibrator = options.getCalibrator
    this.thresholdTokens = options.thresholdTokens ?? DEFAULT_NON_BODY_SUMMARY_THRESHOLD
    this.lod0PrebakeTokens = options.lod0PrebakeTokens ?? DEFAULT_SOLVER_RULES.lod0PrebakeTokens
    this.minSegmentRawTokens = options.minSegmentRawTokens ?? DEFAULT_MIN_SEGMENT_RAW_TOKENS
    this.maxRetries = options.maxRetries ?? DEFAULT_TURN_SUMMARY_MAX_RETRIES
    this.retryBaseDelayMs = options.retryBaseDelayMs ?? DEFAULT_RETRY_BASE_DELAY_MS
    this.retryMaxDelayMs = options.retryMaxDelayMs ?? DEFAULT_RETRY_MAX_DELAY_MS
    this.wait = options.wait ?? waitForRetry
    this.now = options.now ?? (() => performance.now())
    this.appendRecord = options.appendRecord
    this.forkLookup = options.forkLookup ?? {}
    if (!finiteNonNegative(this.thresholdTokens)) {
      throw new RangeError('dsh-ctx-lod: turnSummaryThresholdTokens must be finite and non-negative')
    }
    if (!finiteNonNegative(this.lod0PrebakeTokens) || this.lod0PrebakeTokens <= 0) {
      throw new RangeError('dsh-ctx-lod: lod0PrebakeTokens must be positive and finite')
    }
    if (!finiteNonNegative(this.minSegmentRawTokens) || this.minSegmentRawTokens < 0) {
      throw new RangeError('dsh-ctx-lod: minSegmentRawTokens must be finite and non-negative')
    }
    if (!Number.isSafeInteger(this.maxRetries) || this.maxRetries < 0) {
      throw new RangeError('dsh-ctx-lod: turn summary maxRetries must be a non-negative integer')
    }
    if (!finiteNonNegative(this.retryBaseDelayMs) || this.retryBaseDelayMs <= 0) {
      throw new RangeError('dsh-ctx-lod: turn summary retryBaseDelayMs must be positive')
    }
    if (!finiteNonNegative(this.retryMaxDelayMs) || this.retryMaxDelayMs < this.retryBaseDelayMs) {
      throw new RangeError('dsh-ctx-lod: turn summary retryMaxDelayMs must be >= retryBaseDelayMs')
    }
  }

  attach(ctx: Pick<Context, 'on'>): void {
    if (this.disposed || this.listeners.length > 0) return
    this.listeners.push(ctx.on('session/event', (session, event) => {
      if (this.disposed) return
      const type = event.type as string
      if (type !== 'turn/end' && type !== 'step/end') return
      this.scheduleEvent(session, event)
    }))
    this.listeners.push(ctx.on('session/disposed', (session) => {
      this.cancelSession(String(session.id))
    }))
  }

  private scheduleEvent(session: Session, event: SessionEvent): void {
    const id = String(session.id)
    const previous = this.eventChains.get(id) ?? Promise.resolve()
    const next = previous
      .then(() => (event.type as string) === 'step/end'
        ? this.handleStepEnd(session, event)
        : this.handleTurnEnd(session, event))
      .catch((error: unknown) => {
        this.warn('turn event handler failed: ' + errorMessage(error))
      })
      .finally(() => {
        if (this.eventChains.get(id) === next) this.eventChains.delete(id)
      })
    this.eventChains.set(id, next)
  }

  /**
   * One-time, idempotent Fork preparation. Copies only pre-cut sidecars,
   * restores memory factories, and subscribes inherited pending bricks/segments
   * to their parent's existing in-flight Promise instead of re-running an LLM.
   */
  async prepare(session: Session): Promise<void> {
    if (this.disposed || !this.guard.isManaged(session)) return
    if (session.header?.isSeeded !== true || Number(session.inheritedEventCount ?? 0) <= 0) return
    const id = String(session.id)
    let pending = this.prepared.get(id)
    if (pending === undefined) {
      pending = this.prepareOnce(session).catch((error: unknown) => {
        this.warn('Fork inheritance prepare failed for ' + id + ': ' + errorMessage(error))
      })
      this.prepared.set(id, pending)
    }
    await pending
  }

  private async prepareOnce(session: Session): Promise<void> {
    const id = String(session.id)
    const before = await session.readEvents()
    if (this.disposed) return
    const peers = await discoverForkPeers(session, before, this.forkLookup)
    if (peers.length === 0) {
      this.mergePersisted(this.stateOf(id), before, false, session.header?.cwd)
      return
    }
    const appended = await inheritForkLodRecords(session, before, peers, this.appendRecord)
    if (this.disposed) return
    const events = appended > 0 ? await session.readEvents() : before
    const ids = peers.map(peer => peer.id).filter(peerId => peerId !== id)
    this.forkPeerIds.set(id, ids)
    const state = this.stateOf(id)
    // Pending inherited segments must first get a chance to subscribe to the
    // live parent worker. Only an orphan with no live owner is invalidated.
    this.mergePersisted(state, events, true, session.header?.cwd)
    await this.ensureParentFactoryJobs(peers)
    if (this.disposed) return
    // A fast parent job may finish while we are awaiting the ensure pass. Pick
    // up any newly persisted pre-cut sidecars before attaching followers.
    const beforeFollow = await session.readEvents()
    const refreshedPeers: ForkPeer[] = []
    for (const peer of peers) {
      if (peer.session === undefined) {
        refreshedPeers.push(peer)
        continue
      }
      try {
        refreshedPeers.push({ ...peer, events: await peer.session.readEvents() })
      } catch {
        refreshedPeers.push(peer)
      }
    }
    const lateAppended = await inheritForkLodRecords(session, beforeFollow, refreshedPeers, this.appendRecord)
    if (this.disposed) return
    if (lateAppended > 0) this.mergePersisted(state, await session.readEvents(), true, session.header?.cwd)
    for (const brick of state.bricks.values()) {
      if (brick.status !== 'pending' || brick.record.turnSummaryStatus !== 'pending') continue
      this.followParentBrickJob(state, session, brick)
    }
    for (const segment of state.segments.values()) {
      if (this.disposed || state.cancelled) return
      if (segment.record.status !== 'pending') continue
      if (!await this.followParentSegmentJob(state, session, segment)) {
        // No live parent worker owns this orphaned pending marker.
        segment.record = { ...segment.record, status: 'failed' }
      }
    }
  }

  /** Make sure a live parent has actually enqueued its resumable pending jobs. */
  private async ensureParentFactoryJobs(peers: readonly ForkPeer[]): Promise<void> {
    for (const peer of peers) {
      const parent = peer.session
      if (parent === undefined) continue
      const parentId = peer.id
      let events: readonly SessionEvent[]
      try { events = await parent.readEvents() } catch { continue }
      if (this.disposed) return
      const state = this.stateOf(parentId)
      this.mergePersisted(state, events, false, parent.header?.cwd)
      for (const brick of state.bricks.values()) {
        if (brick.status === 'pending' && brick.record.needsTurnSummary
          && turnEndCompletedAt(events, brick.record.turnEndSeq)) {
          this.enqueueSummary(state, parentId, parent, brick)
        }
      }
      for (const segment of state.segments.values()) {
        if (segment.record.status === 'pending') this.enqueueSegmentJob(state, parent, segment)
      }
    }
  }

  private followParentBrickJob(state: FactoryState, session: Session, brick: MutableBrick): boolean {
    const childId = String(session.id)
    const suffix = turnKey(brick.record.turnStartSeq, brick.record.turnEndSeq)
    if (brick.waitingOnParentJob !== undefined) {
      const waiting = this.jobs.get(brick.waitingOnParentJob)
      if (waiting?.kind === 'brick') return true
      brick.waitingOnParentJob = undefined
    }
    for (const parentId of this.forkPeerIds.get(childId) ?? []) {
      const key = 'brick:' + parentId + ':' + suffix
      const job = this.jobs.get(key)
      if (job?.kind !== 'brick') continue
      const follower: BrickFollower = { key: 'brick:' + childId + ':' + suffix, session, state, brick }
      if (!job.followers?.some(item => item.key === follower.key)) job.followers?.push(follower)
      brick.waitingOnParentJob = key
      return true
    }
    return false
  }

  private async followParentSegmentJob(state: FactoryState, session: Session, segment: MutableSegment): Promise<boolean> {
    const childId = String(session.id)
    const record = segment.record
    const suffix = segmentKey(record.turnStartSeq, record.segmentStartSeq, record.segmentEndSeq)
    if (segment.waitingOnParentJob !== undefined) {
      const waiting = this.jobs.get(segment.waitingOnParentJob)
      if (waiting?.kind === 'segment') return true
      segment.waitingOnParentJob = undefined
    }
    for (const parentId of this.forkPeerIds.get(childId) ?? []) {
      const key = 'segment:' + parentId + ':' + suffix
      const job = this.jobs.get(key)
      if (job?.kind === 'segment') {
        const follower: SegmentFollower = { key: 'segment:' + childId + ':' + suffix, session, state, segment }
        if (!job.followers?.some(item => item.key === follower.key)) job.followers?.push(follower)
        segment.waitingOnParentJob = key
        return true
      }
      // The parent task may have finished between the refreshed peer read and
      // this subscription (and been removed from the live job table). Its
      // state holds the terminal record; adopt and persist it rather than
      // misclassifying a successful shared bake as an orphan failure.
      const finished = this.states.get(parentId)?.segments.get(suffix)
      if (finished !== undefined && finished.record.status !== 'pending') {
        const adopted = finished.record
        if (adopted.status === 'ready') {
          try {
            await safeAppendLodRecord(session, TURN_SEGMENT_RECORD_TYPE, adopted, this.appendRecord)
          } catch (error: unknown) {
            this.warn('could not mirror completed parent turn-segment to ' + childId + ': ' + errorMessage(error))
          }
        }
        if (this.disposed || state.cancelled) return true
        segment.record = adopted
        segment.waitingOnParentJob = undefined
        segment.resolveCompletion?.()
        return true
      }
    }
    return false
  }

  dispose(): void {
    if (this.disposed) return
    this.disposed = true
    for (const off of this.listeners.splice(0)) {
      try { off() } catch { /* host scope may already be unwound */ }
    }
    for (const sessionId of [...this.states.keys()]) this.cancelSession(sessionId)
    for (const state of this.states.values()) {
      for (const segment of state.segments.values()) segment.resolveCompletion?.()
    }
    this.jobs.clear()
    this.states.clear()
    this.handledEnds.clear()
    this.inProgressEnds.clear()
    this.eventChains.clear()
    this.prepared.clear()
    this.forkPeerIds.clear()
  }

  private warn(message: string): void {
    try { this.logger.warn('dsh-ctx-lod: ' + message) } catch { /* logging is best-effort */ }
  }

  private bindStatus(session: Session): void {
    if (this.statusBindings.has(session as unknown as object)) return
    this.statusBindings.add(session as unknown as object)
    registerBackgroundTaskProvider(session, () => this.listTasks(String(session.id)))
  }

  private stateOf(sessionId: string): FactoryState {
    let state = this.states.get(sessionId)
    if (state === undefined) {
      state = { bricks: new Map(), segments: new Map(), queue: [], cancelled: false, failed: new Map() }
      this.states.set(sessionId, state)
    }
    return state
  }

  private projections(): readonly SessionMessageProjection[] {
    try { return this.getProjections?.() ?? [] } catch { return [] }
  }

  private mergePersisted(
    state: FactoryState,
    events: readonly SessionEvent[],
    preservePending = false,
    scope?: string,
  ): void {
    const summaries = restoredTurnSummaries(events)
    for (const record of restoredLod1Bricks(events, scope)) {
      const key = turnKey(record.turnStartSeq, record.turnEndSeq)
      let brick = state.bricks.get(key)
      if (brick === undefined) {
        const completed = turnEndCompletedAt(events, record.turnEndSeq)
        // A fresh process has no live job for a persisted pending marker.
        // Completed turns are legal restartable summary work; interrupted or
        // errored turns never spend a summary request and fall back to their
        // durable mechanical brick. A persisted failed state gets one fresh
        // process-local retry budget after restart.
        let status: TurnSummaryStatus = record.turnSummaryStatus
        if (!completed && (status === 'pending' || record.needsTurnSummary)) status = 'failed'
        else if (status === 'failed' && record.needsTurnSummary) status = 'pending'
        brick = { record, status }
        state.bricks.set(key, brick)
      } else if (record.summaryEmbedded === true && brick.record.summaryEmbedded !== true) {
        // A background super-turn closure may have committed its final
        // embedded-summary brick while this factory still held the initial
        // pending mechanical marker. Adopt the newer durable record.
        brick.record = record
        brick.status = 'ready'
      }
      const summary = summaries.get(key)
      if (summary !== undefined && brick.summaryRecord === undefined) {
        brick.status = 'ready'
        brick.summaryMarkdown = summary.summaryMarkdown
        brick.summaryRecord = summary
      }
    }
    for (const record of restoredTurnSegments(events, scope)) {
      const key = segmentKey(record.turnStartSeq, record.segmentStartSeq, record.segmentEndSeq)
      const existing = state.segments.get(key)
      if (existing === undefined) {
        // There can be no in-memory worker for a record first discovered from
        // disk. A pending segment is therefore a dead lock from a prior
        // process: invalidate it. An open super-turn may create a fresh
        // segment on its next step/end; closed turns are covered by backfill.
        const cleaned = record.status === 'pending' && !preservePending
          ? { ...record, status: 'failed' as const }
          : record
        state.segments.set(key, { record: cleaned })
      } else if (existing.record.status === 'pending' && record.status !== 'pending') {
        // A live parent may finish between the two inheritance passes. Adopt
        // its newly persisted ready/failed record instead of keeping pending.
        existing.record = record
        existing.waitingOnParentJob = undefined
        existing.resolveCompletion?.()
      }
    }
  }

  private segmentsForTurn(state: FactoryState, turnStartSeq: number): MutableSegment[] {
    return [...state.segments.values()]
      .filter(segment => segment.record.turnStartSeq === turnStartSeq)
      .sort((a, b) =>
        a.record.segmentStartSeq - b.record.segmentStartSeq
        || a.record.segmentEndSeq - b.record.segmentEndSeq)
  }

  /**
   * Pre-step mechanical backfill for every closed turn that has neither a
   * formal fold nor a per-turn brick. This path performs no LLM work and no
   * summary scheduling; it is the crash-safe invariants floor, not a baker.
   */
  async replenishClosedTurns(
    session: Session,
    suppliedEvents?: readonly SessionEvent[],
    signal?: AbortSignal,
  ): Promise<boolean> {
    if (this.disposed || !this.guard.isManaged(session)) return false
    signal?.throwIfAborted()
    const id = String(session.id)
    const hadPendingHandler = this.eventChains.has(id)
    const previous = this.eventChains.get(id) ?? Promise.resolve()
    let changed = false
    const next = previous.then(async () => {
      if (this.disposed) return
      signal?.throwIfAborted()
      // Reuse the orchestrator's just-read snapshot when no event handler can
      // have appended behind it. Otherwise serialize, then read fresh.
      const events = suppliedEvents !== undefined && !hadPendingHandler
        ? suppliedEvents
        : await withOptionalSignal(session.readEvents(), signal)
      signal?.throwIfAborted()
      // A queued turn/end handler may have appended a brick while we waited.
      // Tell the orchestrator to refresh its pre-backfill snapshot in that case.
      if (suppliedEvents !== undefined && events.length !== suppliedEvents.length) changed = true
      if (this.disposed) return
      const state = this.stateOf(id)
      this.mergePersisted(state, events, false, session.header?.cwd)
      const knownEvents = [...events]
      const surface = foldSurface(knownEvents, this.projections()).nodes.map(Number)
      for (const turn of indexTurns(knownEvents)) {
        signal?.throwIfAborted()
        if (!turn.closed) continue
        const key = turnKey(turn.startSeq, turn.endSeq)
        if (state.bricks.has(key)) continue
        const surfaceNodes = turnSurfaceNodes(knownEvents, surface, turn.startSeq, turn.endSeq)
        if (surfaceNodes.length === 0) continue
        const cardId = lod1CardIdForTurn(knownEvents, turn.startSeq)
        if (cardId === undefined) continue
        let plan
        try {
          plan = planFoldSpan({ events: knownEvents, surfaceNodes }, 0, surfaceNodes.length - 1)
        } catch (error: unknown) {
          this.warn('closed-turn mechanical backfill could not plan turn ' + String(turn.startSeq) + ': ' + errorMessage(error))
          continue
        }
        const card = renderLod1Card({
          events: knownEvents,
          plan,
          configHash: this.configHash,
          cardId,
          ...(session.header?.cwd === undefined ? {} : { cwd: session.header.cwd }),
        })
        if (card.source.kind === 'ctxlod-segment') continue
        const measurement = measureTurnNonBodyTokens(knownEvents, turn.startSeq, turn.endSeq)
        const record: Lod1BrickRecord = {
          schemaVersion: 1,
          turnStartSeq: turn.startSeq,
          turnEndSeq: turn.endSeq,
          lastAssistantSeq: lastAssistantSeq(knownEvents, turn.startSeq, turn.endSeq),
          nonBodyTokens: measurement.nonBodyTokens,
          cardTokens: card.source.cardTokens,
          rawTokens: card.source.rawTokens,
          // Backfill is deliberately mechanical and never calls the summarizer.
          needsTurnSummary: false,
          turnSummaryStatus: 'not-needed',
          contentHash: sha256Text(card.text),
          text: card.text,
          sourceSpans: normalizeSourceSpans(card.source.sourceSpans).map(span => [span[0], span[1]] as [number, number]),
          configHash: this.configHash,
          cardId,
          mediaRefs: card.source.mediaRefs ?? [],
          skills: card.source.skills ?? [],
          files: card.source.files ?? [],
        }
        try {
          const appendedSeq = await withOptionalSignal(
            safeAppendLodRecord(session, LOD1_BRICK_RECORD_TYPE, record, this.appendRecord),
            signal,
          )
          const stored = (await withOptionalSignal(session.readEvents(
            appendedSeq as unknown as Parameters<Session['readEvents']>[0],
            (appendedSeq + 1) as unknown as Parameters<Session['readEvents']>[1],
          ), signal))[0]
          if (stored !== undefined) knownEvents.push(stored)
        } catch (error: unknown) {
          if (signal?.aborted || this.disposed) throw error
          this.warn('could not persist mechanical closed-turn brick ' + key + ': ' + errorMessage(error))
          continue
        }
        if (this.disposed) return
        signal?.throwIfAborted()
        state.bricks.set(key, { record, status: 'not-needed' })
        changed = true
      }
    }).catch((error: unknown) => {
      if (!signal?.aborted && !this.disposed) {
        this.warn('closed-turn mechanical backfill failed: ' + errorMessage(error))
      }
    }).finally(() => {
      if (this.eventChains.get(id) === next) this.eventChains.delete(id)
    })
    this.eventChains.set(id, next)
    await withOptionalSignal(next, signal)
    return changed
  }

  /**
   * Process one committed step/end. When the open turn's LOD0 raw text has
   * crossed P0, bake one segment brick covering the closed steps strictly after
   * the [User] input (and after any already-applied previous segment).
   */
  async handleStepEnd(session: Session, event: SessionEvent): Promise<void> {
    if (this.disposed || !this.guard.isManaged(session)) return
    if ((event.type as string) !== 'step/end') return
    const endSeq = Number(event.seq)
    const events = await session.readEvents()
    if (this.disposed) return
    const open = openTurnAt(events, endSeq)
    if (open === undefined) return
    const state = this.stateOf(String(session.id))
    this.mergePersisted(state, events, false, session.header?.cwd)
    const surface = foldSurface(events.slice(0, endSeq + 1), this.projections())
    const surfaceNodes = turnSurfaceNodes(events, surface.nodes.map(Number), open.startSeq)
    const userSeq = findTurnUserSeq(events, open.startSeq, endSeq)
    if (userSeq === undefined) return
    const calibrator = this.getCalibrator?.(session)
    const priceText = calibrator === undefined ? estimateTokens : (text: string): number => calibrator.priceText(text)
    // Rule B: only this open turn's own unfolded raw volume may trigger an
    // interim segment. Older closed turns never lend their tokens here.
    if (countOpenTurnUnfoldedRawTokens(events, surfaceNodes, open.startSeq, priceText) < this.lod0PrebakeTokens) return
    const segments = this.segmentsForTurn(state, open.startSeq).filter(segment => segment.record.status !== 'failed')
    const latest = segments[segments.length - 1]
    if (latest !== undefined) {
      if (latest.record.status === 'pending') return
      if (latest.record.status === 'ready' && !segmentApplied(events, surfaceNodes, latest.record)) return
    }
    const previousBoundary = latest === undefined ? userSeq : latest.record.segmentEndSeq
    let startIndex = -1
    let endIndex = -1
    for (let index = 0; index < surfaceNodes.length; index += 1) {
      const seq = surfaceNodes[index] as number
      if (seq > endSeq) break
      if (seq <= previousBoundary || seq <= userSeq) continue
      const nodeEvent = events[seq]
      if (nodeEvent === undefined || ownFoldSourceOf(nodeEvent) !== undefined) continue
      if (startIndex < 0) startIndex = index
      endIndex = index
    }
    if (startIndex < 0 || endIndex < startIndex) return
    let candidateRawTokens = 0
    for (let index = startIndex; index <= endIndex; index += 1) {
      const nodeSeq = surfaceNodes[index] as number
      const nodeEvent = events[nodeSeq]
      if (nodeEvent === undefined || ownFoldSourceOf(nodeEvent) !== undefined) continue
      candidateRawTokens += priceText(rawEventText(nodeEvent))
    }
    // A tiny leftover after the previous segment is never sliced again.
    if (candidateRawTokens < this.minSegmentRawTokens) return
    let plan
    try {
      plan = planFoldSpan({ events, surfaceNodes: surfaceNodes.slice(0, endIndex + 1) }, startIndex, endIndex)
    } catch (error: unknown) {
      this.warn('segment boundary planning failed: ' + errorMessage(error))
      return
    }
    if (plan.coveredMinSeq <= previousBoundary) return
    const userIndex = surfaceNodes.indexOf(userSeq)
    if (userIndex >= 0 && plan.startIndex <= userIndex) return
    const segmentId = 'S' + String(turnOrdinalAt(events, open.startSeq)) + '-' + String(segments.length + 1)
    const card = renderLod1Card({
      events,
      plan,
      configHash: this.configHash,
      stage: 'in-turn-segment',
      segmentId,
      turnStartSeq: open.startSeq,
      ...(session.header?.cwd === undefined ? {} : { cwd: session.header.cwd }),
    })
    const measurement = measureTurnNonBodyTokens(events, plan.coveredMinSeq, plan.coveredMaxSeq)
    const record: TurnSegmentRecord = {
      schemaVersion: 1,
      turnStartSeq: open.startSeq,
      segmentId,
      boundarySeq: endSeq,
      // Dense, gap-free log range: Segment_A starts at userSeq+1; Segment_B/C
      // starts at the previous segment's segmentEndSeq+1.
      segmentStartSeq: previousBoundary + 1,
      segmentEndSeq: endSeq,
      surfaceStartSeq: surfaceNodes[plan.startIndex] as number,
      surfaceEndSeq: surfaceNodes[plan.endIndex] as number,
      ...(latest === undefined ? {} : { previousSegmentEndSeq: latest.record.segmentEndSeq }),
      coveredMinSeq: plan.coveredMinSeq,
      coveredMaxSeq: plan.coveredMaxSeq,
      text: card.text,
      contentHash: sha256Text(card.text),
      mechanicalCardTokens: card.source.cardTokens,
      cardTokens: estimateTokens(card.text),
      rawTokens: card.source.rawTokens,
      nonBodyTokens: measurement.nonBodyTokens,
      status: 'pending',
      sourceSpans: normalizeSourceSpans(card.source.sourceSpans).map(span => [span[0], span[1]] as [number, number]),
      configHash: this.configHash,
      ...(card.source.kind === 'ctxlod-segment' ? {} : { cardId: card.source.cardId }),
      mediaRefs: card.source.mediaRefs ?? [],
      skills: card.source.skills ?? [],
      files: card.source.files ?? [],
    }
    try {
      await safeAppendLodRecord(session, TURN_SEGMENT_RECORD_TYPE, record, this.appendRecord)
    } catch (error: unknown) {
      this.warn('could not persist turn segment for turn ' + String(open.startSeq) + ': ' + errorMessage(error))
    }
    if (this.disposed) return
    let resolveCompletion: (() => void) | undefined
    const completion = new Promise<void>(resolve => { resolveCompletion = resolve })
    const segment: MutableSegment = {
      record,
      completion,
      ...(resolveCompletion === undefined ? {} : { resolveCompletion }),
    }
    state.segments.set(segmentKey(record.turnStartSeq, record.segmentStartSeq, record.segmentEndSeq), segment)
    this.enqueueSegmentJob(state, session, segment)
  }

  /**
   * Process one committed turn/end. Regular turns persist one mechanical
   * LOD1 brick and optionally launch a heavy-turn summary. Super turns that
   * already baked segment(s) close their remaining tail and produce one
   * complete turn brick plus a combined summary sidecar.
   */
  async handleTurnEnd(session: Session, event: SessionEvent): Promise<void> {
    if (this.disposed || !this.guard.isManaged(session)) return
    if ((event.type as string) !== 'turn/end') return
    const sessionId = String(session.id)
    const endSeq = Number(event.seq)
    const marker = sessionId + ':' + String(endSeq)
    if (this.handledEnds.get(sessionId)?.has(endSeq) || this.inProgressEnds.has(marker)) return
    this.inProgressEnds.add(marker)
    try {
      const events = await session.readEvents()
      if (this.disposed) return
      const range = turnRangeEndingAt(events, endSeq)
      if (range === undefined) return
      const key = turnKey(range.startSeq, range.endSeq)
      const state = this.stateOf(sessionId)
      this.mergePersisted(state, events, false, session.header?.cwd)
      if (state.bricks.has(key)) {
        this.markEndHandled(sessionId, endSeq)
        return
      }
      // Aborted / errored / interrupted turns: never persist a partial brick
      // and never launch a background LLM self-summary.
      if (!isCompletedTurnEndEvent(event)) {
        this.markEndHandled(sessionId, endSeq)
        return
      }
      const segments = this.segmentsForTurn(state, range.startSeq)
        .filter(segment => segment.record.status !== 'failed')
      if (segments.length > 0) {
        await this.closeSuperTurn(session, state, range, events, segments)
        this.markEndHandled(sessionId, endSeq)
        return
      }

      const surface = foldSurface(events.slice(0, endSeq + 1), this.projections())
      // Only THIS turn's own nodes. Committed formal fold cards (L1/L2+) may
      // carry seqs inside this turn's numeric range when they were committed
      // mid-turn, but they belong to earlier turns and stay out of this card.
      const surfaceNodes = turnSurfaceNodes(events, surface.nodes.map(Number), range.startSeq, range.endSeq)
      if (surfaceNodes.length === 0) return
      const plan = planFoldSpan({ events, surfaceNodes }, 0, surfaceNodes.length - 1)
      const cardId = lod1CardIdForTurn(events, range.startSeq)
      if (cardId === undefined) throw new Error('turn closure has no canonical natural ordinal')
      const card = renderLod1Card({
        events,
        plan,
        configHash: this.configHash,
        cardId,
        ...(session.header?.cwd === undefined ? {} : { cwd: session.header.cwd }),
      })
      const measurement = measureTurnNonBodyTokens(events, range.startSeq, range.endSeq)
      const needsTurnSummary = measurement.nonBodyTokens > this.thresholdTokens
      const record: Lod1BrickRecord = {
        schemaVersion: 1,
        turnStartSeq: range.startSeq,
        turnEndSeq: range.endSeq,
        lastAssistantSeq: lastAssistantSeq(events, range.startSeq, range.endSeq),
        nonBodyTokens: measurement.nonBodyTokens,
        cardTokens: card.source.cardTokens,
        rawTokens: card.source.rawTokens,
        needsTurnSummary,
        turnSummaryStatus: needsTurnSummary ? 'pending' : 'not-needed',
        contentHash: sha256Text(card.text),
        text: card.text,
        sourceSpans: normalizeSourceSpans(card.source.sourceSpans).map(span => [span[0], span[1]] as [number, number]),
        configHash: this.configHash,
        cardId,
        mediaRefs: card.source.mediaRefs ?? [],
        skills: card.source.skills ?? [],
        files: card.source.files ?? [],
      }
      try {
        await safeAppendLodRecord(session, LOD1_BRICK_RECORD_TYPE, record, this.appendRecord)
      } catch (error: unknown) {
        this.warn('could not persist LOD1 brick for turn ' + key + ': ' + errorMessage(error))
      }
      if (this.disposed) return
      const brick: MutableBrick = { record, status: record.turnSummaryStatus }
      state.bricks.set(key, brick)
      this.markEndHandled(sessionId, endSeq)
      if (needsTurnSummary) this.enqueueSummary(state, sessionId, session, brick)
    } finally {
      this.inProgressEnds.delete(marker)
    }
  }

  private markEndHandled(sessionId: string, endSeq: number): void {
    let handled = this.handledEnds.get(sessionId)
    if (handled === undefined) {
      handled = new Set()
      this.handledEnds.set(sessionId, handled)
    }
    handled.add(endSeq)
  }

  private deferSegmentCompletion(): { completion: Promise<void>; resolve: () => void } {
    let resolveCompletion: (() => void) | undefined
    const completion = new Promise<void>(resolve => { resolveCompletion = resolve })
    return {
      completion,
      resolve: () => {
        const resolve = resolveCompletion
        resolveCompletion = undefined
        resolve?.()
      },
    }
  }

  private ensurePendingSegmentJob(state: FactoryState, session: Session, segment: MutableSegment): void {
    if (segment.record.status !== 'pending') return
    if (segment.completion === undefined) {
      const deferred = this.deferSegmentCompletion()
      segment.completion = deferred.completion
      segment.resolveCompletion = deferred.resolve
    }
    if (segment.waitingOnParentJob !== undefined) {
      const waiting = this.jobs.get(segment.waitingOnParentJob)
      if (waiting?.kind === 'segment') return
      segment.waitingOnParentJob = undefined
    }
    this.enqueueSegmentJob(state, session, segment)
  }

  private async closeSuperTurn(
    session: Session,
    state: FactoryState,
    range: { startSeq: number; endSeq: number },
    events: readonly SessionEvent[],
    segments: MutableSegment[],
  ): Promise<void> {
    const lastSegment = segments[segments.length - 1] as MutableSegment
    const surface = foldSurface(events.slice(0, range.endSeq + 1), this.projections())
    // Same strict turn isolation as the regular closure: earlier formal fold
    // cards appended mid-turn never become part of this super-turn's card.
    const surfaceNodes = turnSurfaceNodes(events, surface.nodes.map(Number), range.startSeq, range.endSeq)
    if (surfaceNodes.length === 0) return
    const plan = planFoldSpan({ events, surfaceNodes }, 0, surfaceNodes.length - 1)
    const cardId = lod1CardIdForTurn(events, range.startSeq)
    if (cardId === undefined) throw new Error('super-turn closure has no canonical natural ordinal')
    const card = renderLod1Card({
      events,
      plan,
      configHash: this.configHash,
      cardId,
      ...(session.header?.cwd === undefined ? {} : { cwd: session.header.cwd }),
    })
    if (card.source.kind === 'ctxlod-segment') throw new Error('super-turn closure requires a formal LOD1 render')
    const source = card.source
    const measurement = measureTurnNonBodyTokens(events, range.startSeq, range.endSeq)
    const record: Lod1BrickRecord = {
      schemaVersion: 1,
      turnStartSeq: range.startSeq,
      turnEndSeq: range.endSeq,
      lastAssistantSeq: lastAssistantSeq(events, range.startSeq, range.endSeq),
      nonBodyTokens: measurement.nonBodyTokens,
      cardTokens: source.cardTokens,
      rawTokens: source.rawTokens,
      needsTurnSummary: true,
      turnSummaryStatus: 'pending',
      contentHash: sha256Text(card.text),
      text: card.text,
      sourceSpans: normalizeSourceSpans(source.sourceSpans).map(span => [span[0], span[1]] as [number, number]),
      configHash: this.configHash,
      cardId,
      mediaRefs: source.mediaRefs ?? [],
      skills: source.skills ?? [],
      files: source.files ?? [],
    }
    try {
      await safeAppendLodRecord(session, LOD1_BRICK_RECORD_TYPE, record, this.appendRecord)
    } catch (error: unknown) {
      this.warn('could not persist super-turn LOD1 brick ' + String(range.startSeq) + '..' + String(range.endSeq)
        + ': ' + errorMessage(error))
    }
    if (this.disposed) return
    const brick: MutableBrick = { record, status: 'pending' }
    state.bricks.set(turnKey(range.startSeq, range.endSeq), brick)
    for (const segment of segments) this.ensurePendingSegmentJob(state, session, segment)
    this.enqueueSuperTurnClosure(state, session, brick, { range, segments })
  }

  /** Background super-turn closure: wait for every segment, then summarize only the tail if needed. */
  private async finalizeSuperTurn(job: BrickSummaryJob, signal: AbortSignal): Promise<void> {
    const closure = job.superTurn
    if (closure === undefined) throw new Error('super-turn closure job is missing its frozen range')
    const { range, segments } = closure
    for (const segment of segments) {
      if (segment.completion !== undefined) await awaitWithSignal(segment.completion, signal)
    }
    signal.throwIfAborted()
    if (this.disposed) return
    const record = job.brick.record
    const lastSegment = segments[segments.length - 1] as MutableSegment
    const events = await awaitWithSignal(job.session.readEvents(), signal)
    signal.throwIfAborted()
    const measurement = record.nonBodyTokens
    // Preserve every frozen segment summary in timeline order as labelled
    // recap sections of the single formal LOD1 (stage 1, stage 2, ...).
    const sections: Lod1RecapSection[] = []
    for (let index = 0; index < segments.length; index += 1) {
      const segment = segments[index] as MutableSegment
      const markdown = segment.record.status === 'ready' ? segment.record.summaryMarkdown : undefined
      if (markdown === undefined || markdown.trim().length === 0) continue
      sections.push({
        heading: '本轮工作复盘 · 阶段 ' + String(index + 1),
        markdown,
      })
    }
    const finalAssistant = lastAssistantSeq(events, range.startSeq, range.endSeq)
    const tailStart = lastSegment.record.segmentEndSeq + 1
    const tailEnd = finalAssistant !== null && finalAssistant > lastSegment.record.segmentEndSeq
      ? finalAssistant - 1
      : range.endSeq
    const tailNonBodyTokens = tailStart <= tailEnd
      ? measureTurnNonBodyTokens(events, tailStart, tailEnd).nonBodyTokens
      : 0
    let tailMarkdown: string | undefined
    let tailUsage: TurnSummaryUsageRecord | undefined
    let tailDuration: number | undefined
    let tailRoute: TurnSummaryRecord['route']
    if (tailNonBodyTokens > this.thresholdTokens) {
      const tailPrompt = buildSelfSummaryPrompt({
        hasPrev: true,
        isTurnEnd: true,
        previousAnchor: buildPreviousSegmentAnchor(events, lastSegment.record),
      })
      const result = await runHotPrefixSummary({
        llm: this.llm,
        events,
        endSeq: range.endSeq,
        projections: this.projections(),
        prompt: tailPrompt,
        purpose: 'ctxlod-turn-summary',
        signal,
        now: this.now,
      })
      signal.throwIfAborted()
      if (!result.complete) {
        this.recordSummaryUsage('turn-summary', String(job.session.id), result, false)
        if (result.failure !== undefined) throw failureToError(result.failure)
        throw new Error(result.error ?? 'incremental tail summary returned incomplete output')
      }
      tailMarkdown = validateTurnSummaryMarkdown(result.summaryMarkdown)
      if (tailMarkdown === undefined) {
        this.recordSummaryUsage('turn-summary', String(job.session.id), result, false)
        throw new Error('incremental tail summary returned empty Markdown')
      }
      this.recordSummaryUsage('turn-summary', String(job.session.id), result, true)
      tailUsage = usageRecordOf(result.usage)
      tailDuration = result.durationMs
      if (result.route !== undefined) tailRoute = { provider: result.route.provider, model: result.route.model }
    }
    if (tailMarkdown !== undefined) sections.push({ heading: '尾段收口', markdown: tailMarkdown })
    if (sections.length === 0) throw new Error('super-turn closure has no summary Markdown')
    const combined = formatLod1RecapSections(sections)
    const finalText = attachRecapSectionsToLod1Text(record.text, sections)
    const finalRecord: Lod1BrickRecord = {
      ...record,
      text: finalText,
      cardTokens: estimateTokens(finalText),
      contentHash: sha256Text(finalText),
      turnSummaryStatus: 'ready',
      summaryEmbedded: true,
    }
    const usage = tailUsage ?? lastSegment.record.usage
    const durationMs = tailDuration ?? lastSegment.record.durationMs
    const route = tailRoute ?? lastSegment.record.route
    const summaryRecord: TurnSummaryRecord = {
      schemaVersion: 1,
      turnStartSeq: range.startSeq,
      turnEndSeq: range.endSeq,
      summaryMarkdown: combined,
      contentHash: sha256Text(combined),
      selfSummaryTokens: estimateTokens(combined),
      nonBodyTokens: measurement,
      ...(usage === undefined ? {} : { usage }),
      ...(durationMs === undefined ? {} : { durationMs }),
      ...(route === undefined ? {} : { route }),
    }
    try {
      await safeAppendLodRecord(job.session, LOD1_BRICK_RECORD_TYPE, finalRecord, this.appendRecord)
    } catch (error: unknown) {
      if (signal.aborted || this.disposed) throw signal.reason ?? error
      this.warn('could not persist final super-turn LOD1 brick ' + String(range.startSeq) + '..' + String(range.endSeq)
        + ': ' + errorMessage(error))
    }
    if (this.disposed || signal.aborted) return
    job.brick.record = finalRecord
    job.brick.status = 'ready'
    job.brick.summaryMarkdown = combined
    job.brick.summaryRecord = parseTurnSummaryRecord(summaryRecord) ?? summaryRecord
    try {
      await safeAppendLodRecord(job.session, TURN_SUMMARY_RECORD_TYPE, summaryRecord, this.appendRecord)
    } catch (error: unknown) {
      if (signal.aborted || this.disposed) throw signal.reason ?? error
      this.warn('could not persist super-turn summary for ' + String(range.startSeq) + '..' + String(range.endSeq)
        + ': ' + errorMessage(error))
    }
    if (this.disposed || signal.aborted) return
  }

  /** Effective bricks for currently visible raw turns, restoring sidecars on demand. */
  list(session: Session, events: readonly SessionEvent[]): readonly Lod1BrickView[] {
    if (this.disposed || !this.guard.isManaged(session)) return []
    const sessionId = String(session.id)
    const state = this.stateOf(sessionId)
    this.mergePersisted(state, events, false, session.header?.cwd)
    for (const segment of state.segments.values()) {
      if (segment.record.status === 'pending' && isTurnOpen(events, segment.record.turnStartSeq)) {
        this.ensurePendingSegmentJob(state, session, segment)
      }
    }
    const surface = [...session.surface.nodes].map(Number)
    const views: Lod1BrickView[] = []
    for (const [key, brick] of state.bricks) {
      const { turnStartSeq, turnEndSeq } = brick.record
      // Visibility is defined by this turn's own nodes. A mid-turn committed
      // formal fold card from an earlier turn never keeps this brick visible.
      const visible = surface.some(seq => surfaceNodeBelongsToTurn(events, seq, turnStartSeq, turnEndSeq))
      if (!visible) continue
      if (brick.status === 'pending' && brick.summaryRecord === undefined && brick.record.needsTurnSummary
        && turnEndCompletedAt(events, turnEndSeq)) {
        const jobKey = 'brick:' + sessionId + ':' + key
        const waiting = brick.waitingOnParentJob === undefined
          ? undefined
          : this.jobs.get(brick.waitingOnParentJob)
        if (waiting?.kind === 'brick') {
          // Shared single-flight: the parent job will mirror its summary here.
        } else if (!this.jobs.has(jobKey) && !this.followParentBrickJob(state, session, brick)) {
          this.enqueueSummary(state, sessionId, session, brick)
        }
      }
      const view = buildLod1BrickView(brick.record, brick.summaryRecord)
      views.push(brick.summaryRecord === undefined && view.status !== brick.status
        ? { ...view, status: brick.status }
        : view)
    }
    return views.sort((a, b) =>
      a.record.turnStartSeq - b.record.turnStartSeq || a.record.turnEndSeq - b.record.turnEndSeq)
  }

  listReadySegments(session: Session, events: readonly SessionEvent[]): readonly Lod1SegmentReplacement[] {
    if (this.disposed || !this.guard.isManaged(session)) return []
    const state = this.stateOf(String(session.id))
    this.mergePersisted(state, events, false, session.header?.cwd)
    const surface = [...session.surface.nodes].map(Number)
    const result: Lod1SegmentReplacement[] = []
    for (const segment of state.segments.values()) {
      const record = segment.record
      if (record.status !== 'ready' || record.summaryMarkdown === undefined) continue
      if (!isTurnOpen(events, record.turnStartSeq)) continue
      if (segmentApplied(events, surface, record)) continue
      const turnSurface = surface.filter(seq => surfaceNodeBelongsToTurn(events, seq, record.turnStartSeq))
      const surfaceStart = record.surfaceStartSeq ?? record.coveredMinSeq
      const surfaceEnd = record.surfaceEndSeq ?? record.coveredMaxSeq
      if (!turnSurface.includes(surfaceStart) || !turnSurface.includes(surfaceEnd)) continue
      result.push({
        key: segmentKey(record.turnStartSeq, record.segmentStartSeq, record.segmentEndSeq),
        turnStartSeq: record.turnStartSeq,
        startSeq: surfaceStart,
        endSeq: surfaceEnd,
        sourceSpans: record.sourceSpans,
        text: record.text,
        rawTokens: record.rawTokens,
        hasTurnSummary: true,
        ...(record.segmentId === undefined ? {} : { segmentId: record.segmentId }),
        ...(record.cardId === undefined ? {} : { cardId: record.cardId }),
        ...(record.mediaRefs === undefined ? {} : { mediaRefs: record.mediaRefs }),
        ...(record.skills === undefined ? {} : { skills: record.skills }),
        ...(record.files === undefined ? {} : { files: record.files }),
      })
    }
    return result.sort((a, b) =>
      a.turnStartSeq - b.turnStartSeq || a.startSeq - b.startSeq || a.endSeq - b.endSeq)
  }

  /** Memory-only snapshot of active/queued/cooling/failed heavy summary jobs. */
  listTasks(sessionId: string): BackgroundBakeTask[] {
    if (this.disposed) return []
    const state = this.states.get(sessionId)
    if (state === undefined) return []
    const jobs: SummaryJob[] = []
    const seen = new Set<SummaryJob>()
    const add = (job: SummaryJob): void => {
      if (seen.has(job)) return
      seen.add(job)
      jobs.push(job)
    }
    if (state.active !== undefined) add(state.active)
    for (const queued of state.queue) add(queued)
    for (const failed of state.failed.values()) add(failed)
    const now = this.now()
    return jobs
      .sort((a, b) => a.startedAt - b.startedAt || a.key.localeCompare(b.key))
      .map(job => ({
        kind: job.kind === 'brick' ? 'turn-summary' : 'turn-segment',
        key: job.key,
        parentCardIds: [...job.parentCardIds],
        status: job.phase,
        elapsedMs: Math.max(0, Math.round(now - job.startedAt)),
        attempts: job.attempts,
        ...(job.lastError === undefined ? {} : { lastError: job.lastError }),
      }))
  }

  private enqueueSummary(state: FactoryState, sessionId: string, session: Session, brick: MutableBrick): void {
    if (this.disposed || state.cancelled) return
    this.bindStatus(session)
    const jobKey = 'brick:' + sessionId + ':' + turnKey(brick.record.turnStartSeq, brick.record.turnEndSeq)
    if (this.jobs.has(jobKey)) return
    state.failed.delete(jobKey)
    const job: BrickSummaryJob = {
      kind: 'brick',
      key: jobKey,
      session,
      brick,
      controller: new AbortController(),
      attempts: 0,
      phase: 'queued',
      startedAt: this.now(),
      parentCardIds: brick.record.cardId !== undefined
        ? [brick.record.cardId]
        : ['turn:' + String(brick.record.turnStartSeq) + '-' + String(brick.record.turnEndSeq)],
      followers: [],
    }
    this.jobs.set(jobKey, job)
    state.queue.push(job)
    this.pump(state)
  }

  private enqueueSuperTurnClosure(
    state: FactoryState,
    session: Session,
    brick: MutableBrick,
    superTurn: NonNullable<BrickSummaryJob['superTurn']>,
  ): void {
    if (this.disposed || state.cancelled) return
    const sessionId = String(session.id)
    this.bindStatus(session)
    const jobKey = 'brick:' + sessionId + ':'
      + turnKey(brick.record.turnStartSeq, brick.record.turnEndSeq)
    if (this.jobs.has(jobKey)) return
    state.failed.delete(jobKey)
    const job: BrickSummaryJob = {
      kind: 'brick',
      key: jobKey,
      session,
      brick,
      controller: new AbortController(),
      attempts: 0,
      phase: 'queued',
      startedAt: this.now(),
      parentCardIds: brick.record.cardId !== undefined
        ? [brick.record.cardId]
        : ['turn:' + String(brick.record.turnStartSeq) + '-' + String(brick.record.turnEndSeq)],
      followers: [],
      superTurn,
    }
    this.jobs.set(jobKey, job)
    state.queue.push(job)
    this.pump(state)
  }

  private enqueueSegmentJob(state: FactoryState, session: Session, segment: MutableSegment): void {
    if (this.disposed || state.cancelled) return
    this.bindStatus(session)
    const record = segment.record
    const jobKey = 'segment:' + String(session.id) + ':' + segmentKey(record.turnStartSeq, record.segmentStartSeq, record.segmentEndSeq)
    if (this.jobs.has(jobKey)) return
    state.failed.delete(jobKey)
    const job: SegmentSummaryJob = {
      kind: 'segment',
      key: jobKey,
      session,
      segment,
      record,
      controller: new AbortController(),
      attempts: 0,
      phase: 'queued',
      startedAt: this.now(),
      parentCardIds: record.cardId !== undefined
        ? [record.cardId]
        : ['segment:' + String(record.turnStartSeq) + ':' + String(record.segmentStartSeq) + '-' + String(record.segmentEndSeq)],
      followers: [],
    }
    this.jobs.set(jobKey, job)
    state.queue.push(job)
    this.pump(state)
  }

  private pump(state: FactoryState): void {
    if (this.disposed || state.cancelled || state.active !== undefined || state.queue.length === 0) return
    const job = state.queue.shift() as SummaryJob
    state.active = job
    void this.runJob(state, job)
      .then(undefined, (error: unknown) => {
        this.warn('turn summary worker failed: ' + errorMessage(error))
      })
      .finally(() => {
        this.failWaitingFollowers(job)
        this.jobs.delete(job.key)
        if (job.kind === 'segment') job.segment.resolveCompletion?.()
        if (state.active === job) state.active = undefined
        this.pump(state)
      })
  }

  private async runJob(state: FactoryState, job: SummaryJob): Promise<void> {
    const signal = job.controller.signal
    const maxAttempts = 1 + this.maxRetries
    while (job.attempts < maxAttempts) {
      if (this.disposed || state.cancelled || signal.aborted) return
      job.attempts += 1
      job.phase = 'baking'
      try {
        if (job.kind === 'brick') {
          if (job.superTurn === undefined) await this.summarizeBrickOnce(job, signal)
          else await this.finalizeSuperTurn(job, signal)
          await this.mirrorBrickFollowers(job)
        } else {
          await this.summarizeSegmentOnce(job, signal)
          await this.mirrorSegmentFollowers(job)
        }
        state.failed.delete(job.key)
        return
      } catch (error: unknown) {
        if (this.disposed || state.cancelled || signal.aborted) return
        const message = errorMessage(error)
        job.lastError = message
        const retryable = isRetryable(error, signal)
        if (!retryable || job.attempts >= maxAttempts) {
          job.phase = 'failed'
          state.failed.set(job.key, job)
          if (job.kind === 'brick') {
            job.brick.status = 'failed'
            this.warn('turn summary failed for ' + job.key + ' after ' + String(job.attempts)
              + ' attempt(s): ' + message)
            // Persist the terminal fallback so ctx_recall/list report the true
            // status. A fresh process reclassifies this completed-turn record
            // as retryable work while this process immediately releases L1.
            try {
              const failed: Lod1BrickRecord = { ...job.brick.record, turnSummaryStatus: 'failed' }
              await safeAppendLodRecord(job.session, LOD1_BRICK_RECORD_TYPE, failed, this.appendRecord)
              if (job.brick.status === 'failed') {
                job.brick.record = failed
              }
            } catch (persistError: unknown) {
              this.warn('could not persist failed turn-summary state: ' + errorMessage(persistError))
            }
          } else {
            job.segment.record = { ...job.segment.record, status: 'failed' }
            this.warn('turn segment summary failed for ' + job.key + ' after ' + String(job.attempts)
              + ' attempt(s): ' + message)
          }
          return
        }
        job.phase = 'cooling-down'
        const providerRetryAfterMs = typeof (error as { providerRetryAfterMs?: unknown } | null)?.providerRetryAfterMs === 'number'
          ? (error as { providerRetryAfterMs: number }).providerRetryAfterMs
          : undefined
        const delay = backoffDelayMs(job.attempts, this.retryBaseDelayMs, this.retryMaxDelayMs, providerRetryAfterMs)
        try {
          await this.wait(delay, signal)
        } catch {
          return
        }
      }
    }
  }

  private async summarizeBrickOnce(job: BrickSummaryJob, signal: AbortSignal): Promise<void> {
    signal.throwIfAborted()
    const events = await job.session.readEvents()
    signal.throwIfAborted()
    // Defense in depth: a brick whose turn did not end as completed never
    // spends an auxiliary LLM request, even if it was restored from old logs.
    if (!turnEndCompletedAt(events, job.brick.record.turnEndSeq)) {
      job.brick.status = 'failed'
      return
    }
    const result = await runHotPrefixSummary({
      llm: this.llm,
      events,
      endSeq: job.brick.record.turnEndSeq,
      projections: this.projections(),
      prompt: buildSelfSummaryPrompt({ hasPrev: false, isTurnEnd: true }),
      purpose: 'ctxlod-turn-summary',
      signal,
      now: this.now,
    })
    if (signal.aborted) throw signal.reason ?? new Error('turn summary aborted')
    if (!result.complete) {
      this.recordSummaryUsage('turn-summary', String(job.session.id), result, false)
      if (result.failure !== undefined) throw failureToError(result.failure)
      throw new Error(result.error ?? 'turn summary returned incomplete output')
    }
    const markdown = validateTurnSummaryMarkdown(result.summaryMarkdown)
    if (markdown === undefined) {
      this.recordSummaryUsage('turn-summary', String(job.session.id), result, false)
      throw new Error('turn summary returned empty Markdown')
    }
    this.recordSummaryUsage('turn-summary', String(job.session.id), result, true)
    const usage = usageRecordOf(result.usage)
    const record: TurnSummaryRecord = {
      schemaVersion: 1,
      turnStartSeq: job.brick.record.turnStartSeq,
      turnEndSeq: job.brick.record.turnEndSeq,
      summaryMarkdown: markdown,
      contentHash: sha256Text(markdown),
      selfSummaryTokens: estimateTokens(markdown),
      nonBodyTokens: job.brick.record.nonBodyTokens,
      ...(usage === undefined ? {} : { usage }),
      durationMs: result.durationMs,
      ...(result.route === undefined ? {} : {
        route: { provider: result.route.provider, model: result.route.model },
      }),
    }
    try {
      await safeAppendLodRecord(job.session, TURN_SUMMARY_RECORD_TYPE, record, this.appendRecord)
    } catch (error: unknown) {
      if (signal.aborted || this.disposed) throw signal.reason ?? error
      this.warn('could not persist turn-summary for ' + job.key + '; keeping in-memory: ' + errorMessage(error))
    }
    if (this.disposed || signal.aborted) return
    job.brick.status = 'ready'
    job.brick.summaryMarkdown = markdown
    job.brick.summaryRecord = parseTurnSummaryRecord(record) ?? record
  }

  private async summarizeSegmentOnce(job: SegmentSummaryJob, signal: AbortSignal): Promise<void> {
    signal.throwIfAborted()
    const record = job.record
    const events = await job.session.readEvents()
    signal.throwIfAborted()
    const previous = restoredTurnSegments(events, job.session.header?.cwd)
      .filter(segment => segment.turnStartSeq === record.turnStartSeq
        && segment.segmentEndSeq < record.segmentStartSeq)
      .sort((a, b) => a.segmentEndSeq - b.segmentEndSeq)
      .at(-1)
    const prompt = buildSelfSummaryPrompt({
      hasPrev: previous !== undefined,
      isTurnEnd: false,
      ...(previous === undefined ? {} : {
        previousAnchor: buildPreviousSegmentAnchor(events, previous),
      }),
    })
    const result = await runHotPrefixSummary({
      llm: this.llm,
      events,
      endSeq: record.boundarySeq,
      projections: this.projections(),
      prompt,
      purpose: 'ctxlod-turn-summary',
      signal,
      now: this.now,
    })
    if (signal.aborted) throw signal.reason ?? new Error('turn segment summary aborted')
    if (!result.complete) {
      this.recordSummaryUsage('segment-summary', String(job.session.id), result, false)
      if (result.failure !== undefined) throw failureToError(result.failure)
      throw new Error(result.error ?? 'turn segment summary returned incomplete output')
    }
    const markdown = validateTurnSummaryMarkdown(result.summaryMarkdown)
    if (markdown === undefined) {
      this.recordSummaryUsage('segment-summary', String(job.session.id), result, false)
      throw new Error('turn segment summary returned empty Markdown')
    }
    this.recordSummaryUsage('segment-summary', String(job.session.id), result, true)
    const usage = usageRecordOf(result.usage)
    const effectiveText = attachTurnSummaryToLod1Text(
      record.text,
      record.coveredMinSeq,
      record.coveredMaxSeq,
      markdown,
    )
    const updated: TurnSegmentRecord = {
      ...record,
      text: effectiveText,
      contentHash: sha256Text(effectiveText),
      cardTokens: estimateTokens(effectiveText),
      status: 'ready',
      summaryMarkdown: markdown,
      summaryHash: sha256Text(markdown),
      selfSummaryTokens: estimateTokens(markdown),
      ...(usage === undefined ? {} : { usage }),
      durationMs: result.durationMs,
      ...(result.route === undefined ? {} : {
        route: { provider: result.route.provider, model: result.route.model },
      }),
    }
    if (parseTurnSegmentRecord(updated, job.session.header?.cwd) === undefined) {
      throw new Error('updated turn segment record is invalid')
    }
    try {
      await safeAppendLodRecord(job.session, TURN_SEGMENT_RECORD_TYPE, updated, this.appendRecord)
    } catch (error: unknown) {
      if (signal.aborted || this.disposed) throw signal.reason ?? error
      this.warn('could not persist turn-segment for ' + job.key + '; keeping in-memory: ' + errorMessage(error))
    }
    if (this.disposed || signal.aborted) return
    job.segment.record = updated
  }

  /**
   * Fan a completed parent brick summary out to subscribed Fork children.
   * This is the only write: one shared LLM request, independent child logs.
   */
  private async mirrorBrickFollowers(job: BrickSummaryJob): Promise<void> {
    const summary = job.brick.summaryRecord
    if (summary === undefined) return
    for (const follower of job.followers ?? []) {
      if (this.disposed || follower.state.cancelled) continue
      try {
        await safeAppendLodRecord(follower.session, TURN_SUMMARY_RECORD_TYPE, summary, this.appendRecord)
        follower.brick.summaryRecord = summary
        follower.brick.summaryMarkdown = summary.summaryMarkdown
        follower.brick.status = 'ready'
        follower.brick.waitingOnParentJob = undefined
      } catch (error: unknown) {
        follower.brick.status = 'failed'
        follower.brick.waitingOnParentJob = undefined
        this.warn('could not mirror inherited turn-summary to ' + follower.key + ': ' + errorMessage(error))
      }
    }
  }

  /** Mirror a completed parent interim-summary segment into subscribed children. */
  private async mirrorSegmentFollowers(job: SegmentSummaryJob): Promise<void> {
    const updated = job.segment.record
    if (updated.status !== 'ready') return
    for (const follower of job.followers ?? []) {
      if (this.disposed || follower.state.cancelled) continue
      try {
        await safeAppendLodRecord(follower.session, TURN_SEGMENT_RECORD_TYPE, updated, this.appendRecord)
        follower.segment.record = updated
        follower.segment.waitingOnParentJob = undefined
      } catch (error: unknown) {
        follower.segment.waitingOnParentJob = undefined
        this.warn('could not mirror inherited turn-segment to ' + follower.key + ': ' + errorMessage(error))
      } finally {
        follower.segment.resolveCompletion?.()
      }
    }
  }

  /** A failed/aborted parent job must never leave a child waiting forever. */
  private failWaitingFollowers(job: SummaryJob): void {
    if (job.kind === 'brick') {
      for (const follower of job.followers ?? []) {
        if (follower.brick.waitingOnParentJob !== job.key) continue
        follower.brick.waitingOnParentJob = undefined
        if (follower.brick.status === 'pending') follower.brick.status = 'failed'
      }
    } else {
      for (const follower of job.followers ?? []) {
        if (follower.segment.waitingOnParentJob !== job.key) continue
        follower.segment.waitingOnParentJob = undefined
        follower.segment.resolveCompletion?.()
      }
    }
  }

  private cancelSession(sessionId: string): void {
    const state = this.states.get(sessionId)
    if (state !== undefined) {
      state.cancelled = true
      this.states.delete(sessionId)
      for (const job of state.queue.splice(0)) {
        this.failWaitingFollowers(job)
        job.controller.abort(new Error('dsh-ctx-lod: session disposed'))
        this.jobs.delete(job.key)
        if (job.kind === 'segment') job.segment.resolveCompletion?.()
      }
      if (state.active !== undefined) {
        this.failWaitingFollowers(state.active)
        state.active.controller.abort(new Error('dsh-ctx-lod: session disposed'))
        this.jobs.delete(state.active.key)
        if (state.active.kind === 'segment') state.active.segment.resolveCompletion?.()
      }
      for (const segment of state.segments.values()) segment.resolveCompletion?.()
    }
    this.prepared.delete(sessionId)
    this.forkPeerIds.delete(sessionId)
    this.handledEnds.delete(sessionId)
    this.eventChains.delete(sessionId)
    const markerPrefix = sessionId + ':'
    for (const marker of [...this.inProgressEnds]) {
      if (marker.startsWith(markerPrefix)) this.inProgressEnds.delete(marker)
    }
    this.usageLedger.clear(sessionId)
  }

  /** Snapshot of this summarizer's in-memory backend summary billing. */
  usageLedgerSnapshot(sessionId: string): RecallUsageLedger {
    return this.usageLedger.snapshot(sessionId)
  }

  private recordSummaryUsage(
    category: Extract<RecallUsageCategory, 'turn-summary' | 'segment-summary'>,
    sessionId: string,
    result: HotPrefixRunResult,
    success: boolean,
  ): void {
    // Boundary/no-header exits never invoked the model, so they are not calls.
    if (result.finishKind === 'boundary' || result.finishKind === 'no-header') return
    this.usageLedger.record(sessionId, category, result.usage, success, {
      hotPrefix: true,
    })
  }
}
