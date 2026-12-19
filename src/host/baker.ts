/**
 * Silent background higher-LOD baker.
 *
 * Solver pre-bake requests are queued per session (single-flight key, max one
 * in-flight call per session), dispatched through the public `prepareCall` /
 * `prepared.stream` / `BlockAssembler` path, and converted into validated
 * immutable artifacts. Successful artifacts are stored in memory immediately
 * and persisted as `ignorable: true` plugin sidecar records for restart/fork
 * recovery. This module never edits the session surface, never creates a
 * subagent, and never fills in `sessionId` or `tools` on the auxiliary request.
 */

import type { Context } from '@deepseek-ai/cordis'
import type { ModelSelection } from '@deepseek-ai/dsh-agent'
import { BlockAssembler } from '@deepseek-ai/dsh-llm'
import type {
  GenerateOptions,
  LlmFailure,
  LlmResolvedModelInfo,
  LlmRuntime,
  ReasoningEffortId,
} from '@deepseek-ai/dsh-llm'
import type { Session, SessionEvent, SessionMessageProjection } from '@deepseek-ai/dsh-session'
import { pluginRecordOf } from '@deepseek-ai/dsh-session-store'
import type { PrebakeRequest } from '../core/solver.js'
import {
  collectLod2Parents,
  buildLod2Prompt,
  Lod2Error,
  Lod2InputError,
  Lod2OutputError,
  parseLod2Output,
  parseLodArtifactRecord,
  renderLod2Artifact,
  lodArtifactFromRecord,
} from '../core/lod2.js'
import { formatCardId, nextCardId, parseCardId, type ArchiveFileScope } from '../core/card-meta.js'
import type { BackgroundBakeStatus, BackgroundBakeTask, BakeAdmission, LodArtifact, LodArtifactRecord } from '../types.js'
import { replayBoundary, runHotPrefixSummary } from './hot-prefix.js'
import { withActiveFoldLock } from './commit.js'
import {
  ARTIFACT_RECORD_TYPE,
  safeAppendLodRecord,
  type AppendRecord,
  type GuardLogger,
  type SessionGuard,
} from './guard.js'
import { discoverForkPeers, inheritForkLodRecords, type ForkLookup } from './fork-inheritance.js'
import { registerBackgroundTaskProvider } from './task-registry.js'
import { UsageLedger, type RecallUsageLedger } from './usage-ledger.js'

export interface BakerRoute {
  readonly provider: string
  readonly model: string
}

/** Fresh route/model context captured by the orchestrator at pre-bake emission. */
export interface BakerTrigger {
  readonly session: Session
  readonly modelSelection?: Readonly<ModelSelection>
  /** Last surface node seq confirmed cached by the main-model request (null before the first request). */
  readonly lastCachedNodeSeq?: number | null
}

export interface Lod2BakerOptions {
  readonly guard?: Pick<SessionGuard, 'isManaged'>
  /** Explicit paired summary route. Omit both fields to follow the session route. */
  readonly route?: BakerRoute
  readonly logger?: GuardLogger
  readonly resolveSession?: (sessionId: string) => Session | undefined
  /** Retries after the initial call. The default allows two retries (three calls total). */
  readonly maxRetries?: number
  readonly retryBaseDelayMs?: number
  readonly retryMaxDelayMs?: number
  /** Optional explicit output cap; omit to use the selected adapter's default. */
  readonly maxOutputTokens?: number
  /** Injectable timer for focused tests; production uses an abort-aware sleep. */
  readonly wait?: (delayMs: number, signal: AbortSignal) => Promise<void>
  /** Injectable sidecar appender for focused failure-degradation tests. */
  readonly appendRecord?: AppendRecord
  /** Session message projections used to replay the exact hot prefix. */
  readonly getProjections?: () => readonly SessionMessageProjection[]
  /** Live/persisted peers used to inherit pre-cut artifacts and share parent bakes. */
  readonly forkLookup?: ForkLookup
  /** Injectable elapsed-time clock for status snapshots. */
  readonly now?: () => number
}

interface SessionWarehouse {
  readonly artifacts: LodArtifact[]
  readonly byKey: Map<string, LodArtifact>
  readonly cooled: Set<string>
  /** Permanently cooled jobs retained only for read-only status visibility. */
  readonly failed: Map<string, BakerJob>
  /** Synchronous admission refusals that never became a runnable job. */
  readonly rejected: Map<string, RejectedBake>
}

interface RejectedBake {
  readonly key: string
  readonly targetLevel?: number
  readonly parentFoldSeqs: readonly number[]
  readonly parentCardIds: readonly string[]
  readonly reason: string
  readonly at: number
}

interface MirrorMeta {
  readonly sessionId: string
  readonly request: PrebakeRequest
  readonly parentCardIds: readonly string[]
  readonly at: number
}

interface BakerJob {
  readonly key: string
  readonly request: PrebakeRequest
  readonly session: Session
  readonly selection?: Readonly<ModelSelection>
  readonly headerAtEnqueue?: BakerRoute
  readonly controller: AbortController
  readonly promise: Promise<LodArtifact | undefined>
  readonly resolve: (artifact: LodArtifact | undefined) => void
  attempts: number
  settled: boolean
  phase: BackgroundBakeStatus
  readonly startedAt: number
  lastError?: string
  parentCardIds: readonly string[]
}

interface SessionLane {
  readonly sessionId: string
  readonly queue: BakerJob[]
  running: boolean
  cancelled: boolean
  active?: BakerJob
}

interface ErrorFacts {
  readonly code?: string
  readonly status?: number
  readonly retryAfterMs?: number
}

interface ErrorWithFacts extends Error {
  code?: string
  status?: number
  providerRetryAfterMs?: number
}

const DEFAULT_MAX_RETRIES = 2
const DEFAULT_RETRY_BASE_DELAY_MS = 2_000
const DEFAULT_RETRY_MAX_DELAY_MS = 30_000

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

function finiteNonNegative(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0
}

function positiveInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value > 0
}

function validRoute(route: { readonly provider?: unknown; readonly model?: unknown } | undefined): route is BakerRoute {
  return route !== undefined
    && typeof route.provider === 'string' && route.provider.trim().length > 0
    && typeof route.model === 'string' && route.model.trim().length > 0
}

function headerRouteOf(session: Session): BakerRoute | undefined {
  try {
    const header = session.requestHeader?.()
    return validRoute(header?.config)
      ? { provider: header.config.provider, model: header.config.model }
      : undefined
  } catch {
    return undefined
  }
}

function canonicalParents(seqs: readonly number[]): string {
  return [...new Set(seqs)].sort((a, b) => a - b).join(',')
}

/** Stable single-flight identity: session, target level, canonical parent seqs. */
export function bakerJobKey(sessionId: string, targetLevel: number, parentFoldSeqs: readonly number[]): string {
  return sessionId + ':' + String(targetLevel) + ':' + canonicalParents(parentFoldSeqs)
}

/** Capture the adapter-provided lowest supported reasoning effort without hardcoding a tier. */
export function selectLowestReasoningEffort(
  model: Readonly<LlmResolvedModelInfo>,
): ReasoningEffortId | undefined {
  // The host contract orders `reasoning.efforts` from least to greatest.
  return model.reasoning?.efforts[0]?.id
}

/** Exponential delay after a failed attempt, optionally respecting provider retry-after. */
export function backoffDelayMs(
  failedAttempt: number,
  baseDelayMs: number,
  maxDelayMs: number,
  providerRetryAfterMs?: number,
): number {
  const exponent = Math.max(0, Math.floor(failedAttempt) - 1)
  const exponential = Math.min(maxDelayMs, baseDelayMs * 2 ** exponent)
  if (providerRetryAfterMs !== undefined && Number.isFinite(providerRetryAfterMs) && providerRetryAfterMs > 0) {
    return Math.min(maxDelayMs, Math.max(exponential, providerRetryAfterMs))
  }
  return exponential
}

function abortReason(signal: AbortSignal): unknown {
  return signal.reason ?? new Error('dsh-ctx-lod: background bake aborted')
}

/** Abort-aware timer used for retry backoff. */
export function waitForRetry(delayMs: number, signal: AbortSignal): Promise<void> {
  if (signal.aborted) return Promise.reject(abortReason(signal))
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      signal.removeEventListener('abort', onAbort)
      resolve()
    }, Math.max(0, delayMs))
    const onAbort = (): void => {
      clearTimeout(timer)
      signal.removeEventListener('abort', onAbort)
      reject(abortReason(signal))
    }
    signal.addEventListener('abort', onAbort, { once: true })
  })
}

function factsOf(error: unknown): ErrorFacts {
  if (!isRecord(error)) return {}
  const failure = isRecord(error.failure) ? error.failure : undefined
  const code = typeof error.code === 'string'
    ? error.code
    : typeof failure?.code === 'string' ? failure.code : undefined
  const status = typeof error.status === 'number'
    ? error.status
    : typeof failure?.status === 'number' ? failure.status : undefined
  const retryAfterMs = typeof error.providerRetryAfterMs === 'number'
    ? error.providerRetryAfterMs
    : typeof failure?.providerRetryAfterMs === 'number' ? failure.providerRetryAfterMs : undefined
  return {
    ...(code === undefined ? {} : { code }),
    ...(status === undefined ? {} : { status }),
    ...(retryAfterMs === undefined ? {} : { retryAfterMs }),
  }
}

function isAbortError(error: unknown, signal: AbortSignal): boolean {
  if (signal.aborted) return true
  if (!isRecord(error)) return false
  const facts = factsOf(error)
  return error.name === 'AbortError'
    || facts.code === 'ABORTED'
    || facts.code === 'LOD2_ABORTED'
}

const NON_RETRYABLE_LLM_CODES: ReadonlySet<string> = new Set([
  'AUTH',
  'ACCOUNT_QUOTA',
  'ACCOUNT_SIGN_IN_REQUIRED',
  'ACCOUNT_TOKEN_INVALID',
  'INVALID_CREDENTIAL',
  'MISSING_CREDENTIAL',
  'NO_ADAPTER',
  'NO_CREDENTIAL_STORE',
  'INVALID_CONFIG',
  'INVALID_REQUEST',
  'UNSUPPORTED_REASONING_EFFORT',
  'INVALID_PREPARED_CALL',
  'MODEL_UNSUPPORTED',
  'UNKNOWN_MODEL',
  'CONTEXT_WINDOW_EXCEEDED',
  'REGISTRATION_DISPOSED',
  'INVALID_CATALOG',
  'INVALID_MODEL_INFO',
  'CONTENT_REFUSED',
  'UNSUPPORTED_CONTENT',
  'UNSUPPORTED_OPTION',
  'CLIENT_UPGRADE_REQUIRED',
  'INVALID_MODEL_CONTEXT',
  'INVALID_MODEL_MAX_TOKENS',
  'INVALID_MODEL_REASONING',
  'IMAGE_OFFLOAD_REQUIRED',
  'LOD2_INPUT_INVALID',
  'LOD2_NO_ROUTE',
  'LOD2_STALE_REQUEST',
])

export function isRetryable(error: unknown, signal: AbortSignal): boolean {
  if (isAbortError(error, signal)) return false
  if (error instanceof Lod2Error) return error.retryable
  const facts = factsOf(error)
  if (facts.code !== undefined && NON_RETRYABLE_LLM_CODES.has(facts.code)) return false
  if (facts.status !== undefined && facts.status >= 400 && facts.status < 500) {
    return facts.status === 408 || facts.status === 429
  }
  return true
}

export function failureToError(failure: LlmFailure): ErrorWithFacts {
  const error = new Error(failure.message) as ErrorWithFacts
  error.name = 'Lod2LlmFailure'
  if (typeof failure.code === 'string') error.code = failure.code
  if (typeof failure.status === 'number') error.status = failure.status
  if (typeof failure.providerRetryAfterMs === 'number') error.providerRetryAfterMs = failure.providerRetryAfterMs
  return error
}

/**
 * Restore validated immutable artifacts from this plugin's sidecar records.
 * Unknown/tampered records are ignored and never block projection.
 */
export function restoredLodArtifacts(
  events: readonly SessionEvent[],
  scope?: ArchiveFileScope,
): LodArtifact[] {
  const byId = new Map<string, LodArtifact>()
  for (const event of events) {
    const record = pluginRecordOf(event)
    if (record?.type !== ARTIFACT_RECORD_TYPE) continue
    const parsed = parseLodArtifactRecord(record.data, scope)
    if (parsed === undefined || byId.has(parsed.id)) continue
    byId.set(parsed.id, lodArtifactFromRecord(parsed))
  }
  return [...byId.values()]
}

function surfaceContainsParents(session: Session, request: PrebakeRequest): boolean {
  const nodes = new Set([...session.surface.nodes].map(Number))
  return request.parentFoldSeqs.length > 0
    && request.parentFoldSeqs.every(seq => nodes.has(seq))
}

/** Rightmost target parent in model-visible surface order, or undefined when any parent is absent. */
function rightmostParentSurfaceSeq(session: Session, parentFoldSeqs: readonly number[]): number | undefined {
  const nodes = [...session.surface.nodes].map(Number)
  let rightmostIndex = -1
  for (const seq of parentFoldSeqs) {
    const index = nodes.indexOf(seq)
    if (index < 0) return undefined
    if (index > rightmostIndex) rightmostIndex = index
  }
  return rightmostIndex < 0 ? undefined : nodes[rightmostIndex]
}

export class Lod2Baker {
  private readonly llm: LlmRuntime
  private readonly guard: Pick<SessionGuard, 'isManaged'> | undefined
  private readonly route: BakerRoute | undefined
  private readonly logger: GuardLogger
  private readonly resolveSession: ((sessionId: string) => Session | undefined) | undefined
  private readonly maxRetries: number
  private readonly retryBaseDelayMs: number
  private readonly retryMaxDelayMs: number
  private readonly maxOutputTokens: number | undefined
  private readonly wait: (delayMs: number, signal: AbortSignal) => Promise<void>
  private readonly appendRecord: AppendRecord | undefined
  private readonly getProjections: (() => readonly SessionMessageProjection[]) | undefined
  private readonly forkLookup: ForkLookup
  private readonly now: () => number
  private readonly prepared = new Map<string, Promise<void>>()
  private readonly forkPeerIds = new Map<string, readonly string[]>()
  private readonly mirrorJobs = new Map<string, Promise<LodArtifact | undefined>>()
  private readonly mirrorMeta = new Map<string, MirrorMeta>()
  private readonly cachedBoundaries = new Map<string, number | null>()
  private readonly cacheWaiters = new Map<string, Set<() => void>>()
  private readonly lanes = new Map<string, SessionLane>()
  private readonly stores = new Map<string, SessionWarehouse>()
  private readonly inFlight = new Map<string, BakerJob>()
  private readonly statusBindings = new WeakSet<object>()
  private readonly usageLedger = new UsageLedger()
  private detachSessionDisposed: (() => void) | undefined
  private disposed = false

  constructor(ctx: Pick<Context, 'llm'>, options: Lod2BakerOptions = {}) {
    this.llm = ctx.llm
    this.guard = options.guard
    if (options.route !== undefined && !validRoute(options.route)) {
      throw new RangeError('dsh-ctx-lod: summary provider and model must be configured together as non-empty strings')
    }
    this.route = options.route
    this.logger = options.logger ?? console
    this.resolveSession = options.resolveSession
    this.maxRetries = options.maxRetries ?? DEFAULT_MAX_RETRIES
    this.retryBaseDelayMs = options.retryBaseDelayMs ?? DEFAULT_RETRY_BASE_DELAY_MS
    this.retryMaxDelayMs = options.retryMaxDelayMs ?? DEFAULT_RETRY_MAX_DELAY_MS
    this.maxOutputTokens = options.maxOutputTokens
    this.wait = options.wait ?? waitForRetry
    this.appendRecord = options.appendRecord
    this.getProjections = options.getProjections
    this.forkLookup = options.forkLookup ?? {}
    this.now = options.now ?? (() => performance.now())
    if (!Number.isSafeInteger(this.maxRetries) || this.maxRetries < 0) {
      throw new RangeError('dsh-ctx-lod: maxRetries must be a non-negative integer')
    }
    if (!finiteNonNegative(this.retryBaseDelayMs) || this.retryBaseDelayMs <= 0) {
      throw new RangeError('dsh-ctx-lod: retryBaseDelayMs must be positive')
    }
    if (!finiteNonNegative(this.retryMaxDelayMs) || this.retryMaxDelayMs < this.retryBaseDelayMs) {
      throw new RangeError('dsh-ctx-lod: retryMaxDelayMs must be >= retryBaseDelayMs')
    }
    if (this.maxOutputTokens !== undefined && !positiveInteger(this.maxOutputTokens)) {
      throw new RangeError('dsh-ctx-lod: maxOutputTokens must be a positive integer')
    }
  }

  /** Subscribe to host session disposal so in-flight requests abort immediately. */
  attach(ctx: Pick<Context, 'on'>): void {
    if (this.disposed || this.detachSessionDisposed !== undefined) return
    this.detachSessionDisposed = ctx.on('session/disposed', (session) => {
      this.cancelSession(String(session.id))
    })
  }

  /**
   * One-time idempotent Fork preparation: copy only ancestor artifacts whose
   * complete source coverage precedes inheritedEventCount, then restore them
   * into this child's warehouse. No LLM is called.
   */
  async prepare(session: Session): Promise<void> {
    if (this.disposed || session.header?.isSeeded !== true || Number(session.inheritedEventCount ?? 0) <= 0) return
    if (this.guard !== undefined && !this.guard.isManaged(session)) return
    const id = String(session.id)
    let pending = this.prepared.get(id)
    if (pending === undefined) {
      pending = this.prepareOnce(session).catch((error: unknown) => {
        this.logger.warn('dsh-ctx-lod: Fork artifact inheritance failed for ' + id + ': ' + errorMessage(error))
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
    if (peers.length === 0) return
    const appended = await inheritForkLodRecords(session, before, peers, this.appendRecord)
    if (this.disposed) return
    const events = appended > 0 ? await session.readEvents() : before
    this.forkPeerIds.set(id, peers.map(peer => peer.id).filter(peerId => peerId !== id))
    const store = this.storeOf(id)
    for (const artifact of restoredLodArtifacts(events, session.header?.cwd)) {
      const key = bakerJobKey(id, artifact.level, artifact.parentFoldSeqs ?? [])
      if (store.byKey.has(key)) continue
      store.byKey.set(key, artifact)
      store.artifacts.push(artifact)
    }
  }

  /** Find an ancestor's already queued/running bake for exactly this parent set. */
  private findAncestorBakerJob(childId: string, request: PrebakeRequest): BakerJob | undefined {
    for (const parentId of this.forkPeerIds.get(childId) ?? []) {
      const key = bakerJobKey(parentId, request.targetLevel, request.parentFoldSeqs)
      const job = this.inFlight.get(key)
      if (job !== undefined) return job
    }
    return undefined
  }

  /**
   * Subscribe a Fork child to one parent bake. The returned promise shares
   * the parent's exact in-flight result; only after it succeeds is the same
   * immutable artifact sidecar mirrored into the child log.
   */
  private mirrorAncestorArtifact(
    child: Session,
    key: string,
    parentJob: BakerJob,
  ): Promise<LodArtifact | undefined> {
    const existing = this.mirrorJobs.get(key)
    if (existing !== undefined) return existing
    const childId = String(child.id)
    this.mirrorMeta.set(key, {
      sessionId: childId,
      request: parentJob.request,
      parentCardIds: [...parentJob.parentCardIds],
      at: this.now(),
    })
    const mirrored = parentJob.promise.then(async (artifact) => {
      if (artifact === undefined || this.disposed || !this.stores.has(childId)) return undefined
      if (this.guard !== undefined && !this.guard.isManaged(child)) return undefined
      const store = this.storeOf(childId)
      const already = store.byKey.get(key)
      if (already !== undefined) return already
      try {
        const parentEvents = await parentJob.session.readEvents()
        let record: { type: string; data: unknown } | undefined
        for (const event of parentEvents) {
          const candidate = pluginRecordOf(event)
          if (candidate?.type !== ARTIFACT_RECORD_TYPE) continue
          const parsed = parseLodArtifactRecord(candidate.data)
          if (parsed?.id === artifact.id) record = candidate
        }
        if (record === undefined) throw new Error('completed parent artifact sidecar is missing')
        // Keep the validated original payload byte-for-byte (key order and
        // optional fields included); only the child's envelope seq differs.
        await safeAppendLodRecord(child, ARTIFACT_RECORD_TYPE, record.data as LodArtifactRecord, this.appendRecord)
        store.byKey.set(key, artifact)
        store.artifacts.push(artifact)
        return artifact
      } catch (error: unknown) {
        this.logger.warn('dsh-ctx-lod: could not mirror parent artifact ' + artifact.id + ' to ' + childId + ': ' + errorMessage(error))
        return undefined
      }
    }).catch(() => undefined)
    const tracked = mirrored.finally(() => {
      if (this.mirrorJobs.get(key) === tracked) {
        this.mirrorJobs.delete(key)
        this.mirrorMeta.delete(key)
      }
    })
    this.mirrorJobs.set(key, tracked)
    return tracked
  }

  /** Immutable artifacts currently available for a session (including unpersisted memory fallback). */
  list(sessionId: string): readonly LodArtifact[] {
    const store = this.stores.get(sessionId)
    return store === undefined ? [] : [...store.artifacts]
  }

  /** Memory-only snapshot of waiting/in-flight/cooling/failed bake jobs. */
  listTasks(sessionId: string): BackgroundBakeTask[] {
    if (this.disposed) return []
    const jobs: BakerJob[] = []
    const lane = this.lanes.get(sessionId)
    if (lane !== undefined) {
      if (lane.active !== undefined && !lane.active.settled) jobs.push(lane.active)
      for (const queued of lane.queue) if (!queued.settled) jobs.push(queued)
    }
    const store = this.stores.get(sessionId)
    if (store !== undefined) {
      for (const failed of store.failed.values()) {
        if (!jobs.includes(failed)) jobs.push(failed)
      }
    }
    const now = this.now()
    const result: BackgroundBakeTask[] = jobs
      .sort((a, b) => a.startedAt - b.startedAt || a.key.localeCompare(b.key))
      .map(job => ({
        kind: 'lod2',
        key: job.key,
        targetLevel: job.request.targetLevel,
        parentFoldSeqs: [...job.request.parentFoldSeqs],
        parentCardIds: [...job.parentCardIds],
        status: job.phase,
        elapsedMs: Math.max(0, Math.round(now - job.startedAt)),
        attempts: job.attempts,
        ...(job.lastError === undefined ? {} : { lastError: job.lastError }),
      }))
    if (store !== undefined) {
      for (const rejected of store.rejected.values()) {
        if (jobs.some(job => job.key === rejected.key)) continue
        result.push({
          kind: 'lod2',
          key: rejected.key,
          ...(rejected.targetLevel === undefined ? {} : { targetLevel: rejected.targetLevel }),
          ...(rejected.parentFoldSeqs.length === 0 ? {} : { parentFoldSeqs: [...rejected.parentFoldSeqs] }),
          parentCardIds: [...rejected.parentCardIds],
          status: 'rejected',
          elapsedMs: Math.max(0, Math.round(now - rejected.at)),
          attempts: 0,
          lastError: rejected.reason,
        })
      }
    }
    for (const [key, mirror] of this.mirrorMeta) {
      if (mirror.sessionId !== sessionId) continue
      result.push({
        kind: 'lod2', key,
        targetLevel: mirror.request.targetLevel,
        parentFoldSeqs: [...mirror.request.parentFoldSeqs],
        parentCardIds: [...mirror.parentCardIds],
        status: 'waiting-cache',
        elapsedMs: Math.max(0, Math.round(now - mirror.at)),
        attempts: 0,
        lastError: 'mirroring an ancestor bake',
      })
    }
    return result.sort((a, b) => a.key.localeCompare(b.key))
  }

  /** ArtifactSource spelling used by the orchestrator's live-prefix lock. */
  listBakeTasks(sessionId: string): BackgroundBakeTask[] {
    return this.listTasks(sessionId)
  }

  /** Called by Orchestrator whenever the main-model cached prefix boundary changes. */
  noteCachedBoundary(sessionId: string, lastCachedNodeSeq: number | null): void {
    if (this.disposed) return
    this.cachedBoundaries.set(sessionId, lastCachedNodeSeq)
    const waiters = this.cacheWaiters.get(sessionId)
    if (waiters !== undefined) {
      for (const wake of [...waiters]) wake()
    }
  }

  private projections(): readonly SessionMessageProjection[] {
    try { return this.getProjections?.() ?? [] } catch { return [] }
  }

  private async waitForCachedParent(
    session: Session,
    requiredSeqs: readonly number[],
    signal: AbortSignal,
  ): Promise<void> {
    const sessionId = String(session.id)
    while (true) {
      signal.throwIfAborted()
      const boundary = this.cachedBoundaries.get(sessionId)
      const nodes = [...session.surface.nodes].map(Number)
      const parentIndexes = requiredSeqs.map(seq => nodes.indexOf(seq))
      // A parent consumed by another fold can never become cached again. Exit
      // immediately so bakeOnce rejects the stale request and releases the lane.
      if (parentIndexes.some(index => index < 0)) return
      if (typeof boundary === 'number') {
        const cachedIndex = nodes.indexOf(boundary)
        if (
          cachedIndex >= 0
          && Math.max(...parentIndexes) <= cachedIndex
        ) return
      }
      await new Promise<void>((resolve, reject) => {
        if (signal.aborted) {
          reject(abortReason(signal))
          return
        }
        let waiters = this.cacheWaiters.get(sessionId)
        if (waiters === undefined) {
          waiters = new Set()
          this.cacheWaiters.set(sessionId, waiters)
        }
        const cleanup = (): void => {
          signal.removeEventListener('abort', onAbort)
          const current = this.cacheWaiters.get(sessionId)
          current?.delete(wake)
          if (current !== undefined && current.size === 0) this.cacheWaiters.delete(sessionId)
        }
        const wake = (): void => { cleanup(); resolve() }
        const onAbort = (): void => { cleanup(); reject(abortReason(signal)) }
        waiters.add(wake)
        signal.addEventListener('abort', onAbort, { once: true })
      })
    }
  }

  /** Compatibility wrapper for callers that only consume the eventual artifact. */
  enqueue(request: PrebakeRequest, trigger?: BakerTrigger): Promise<LodArtifact | undefined> {
    return this.submit(request, trigger).promise
  }

  /**
   * Admit one pre-bake request and synchronously return why it did or did not
   * become a runnable job. The eventual promise still never rejects. Every
   * refusal with a session id is also retained as a visible rejected task.
   */
  submit(request: PrebakeRequest, trigger?: BakerTrigger): { admission: BakeAdmission; promise: Promise<LodArtifact | undefined> } {
    const sessionId = typeof request?.sessionId === 'string' ? request.sessionId : ''
    let key = sessionId.length > 0 ? sessionId + '|invalid' : 'invalid'
    const rejected = (reason: string): { admission: BakeAdmission; promise: Promise<LodArtifact | undefined> } => {
      if (sessionId.length > 0 && !this.disposed) {
        const store = this.storeOf(sessionId)
        store.rejected.set(key, {
          key, reason, at: this.now(),
          ...(Number.isSafeInteger(request?.targetLevel) ? { targetLevel: request.targetLevel } : {}),
          parentFoldSeqs: Array.isArray(request?.parentFoldSeqs)
            ? request.parentFoldSeqs.filter((seq): seq is number => typeof seq === 'number' && Number.isSafeInteger(seq))
            : [],
          parentCardIds: request?.parentCardIds !== undefined && request.parentCardIds.length > 0
            ? [...request.parentCardIds]
            : (Array.isArray(request?.parentFoldSeqs) ? request.parentFoldSeqs.map(seq => 'seq:' + String(seq)) : []),
        })
      }
      this.logger.warn('dsh-ctx-lod: pre-bake request rejected (' + reason + ')')
      return { admission: { accepted: false, status: 'rejected', key, reason }, promise: Promise.resolve(undefined) }
    }
    try {
      if (this.disposed) return { admission: { accepted: false, status: 'rejected', key, reason: 'baker disposed' }, promise: Promise.resolve(undefined) }
      const session = trigger?.session ?? (sessionId.length > 0 ? this.resolveSession?.(sessionId) : undefined)
      if (session === undefined || String(session.id) !== sessionId) return rejected('session unavailable or id mismatch')
      if (!Number.isSafeInteger(request.targetLevel) || request.targetLevel < 2) return rejected('invalid targetLevel')
      if (!Array.isArray(request.parentFoldSeqs) || request.parentFoldSeqs.length === 0) return rejected('empty parentFoldSeqs')
      key = bakerJobKey(sessionId, request.targetLevel, request.parentFoldSeqs)
      if (this.guard !== undefined && !this.guard.isManaged(session)) return rejected('session is not managed')
      if (!this.statusBindings.has(session as unknown as object)) {
        this.statusBindings.add(session as unknown as object)
        registerBackgroundTaskProvider(session, () => this.listTasks(String(session.id)))
      }
      if (trigger?.lastCachedNodeSeq !== undefined) {
        this.noteCachedBoundary(sessionId, trigger.lastCachedNodeSeq ?? null)
      }

      const existingJob = this.inFlight.get(key)
      if (existingJob !== undefined) {
        return { admission: { accepted: false, status: 'duplicate', key, reason: 'same-key task already in flight' }, promise: existingJob.promise }
      }
      const store = this.storeOf(sessionId)
      const existingArtifact = store.byKey.get(key)
      if (existingArtifact !== undefined) {
        return { admission: { accepted: false, status: 'duplicate', key, reason: 'artifact already prepared' }, promise: Promise.resolve(existingArtifact) }
      }
      if (store.cooled.has(key)) {
        return { admission: { accepted: false, status: 'rejected', key, reason: 'cooldown active after failed task (clears on restart)' }, promise: Promise.resolve(undefined) }
      }

      // Scenario B: a Fork whose cut precedes this bake mirrors the exact parent
      // job promise. No second LLM request is queued for the identical parents.
      const ancestorJob = this.findAncestorBakerJob(sessionId, request)
      if (ancestorJob !== undefined) {
        return {
          admission: { accepted: true, status: 'waiting-cache', key, reason: 'mirroring ancestor bake' },
          promise: this.mirrorAncestorArtifact(session, key, ancestorJob),
        }
      }

      let resolveJob: (artifact: LodArtifact | undefined) => void = () => undefined
      const promise = new Promise<LodArtifact | undefined>((resolve) => { resolveJob = resolve })
      const headerAtEnqueue = headerRouteOf(session)
      const job: BakerJob = {
        key,
        request,
        session,
        ...(trigger?.modelSelection === undefined ? {} : { selection: trigger.modelSelection }),
        ...(headerAtEnqueue === undefined ? {} : { headerAtEnqueue }),
        controller: new AbortController(),
        promise,
        resolve: resolveJob,
        attempts: 0,
        settled: false,
        phase: 'queued',
        startedAt: this.now(),
        parentCardIds: request.parentCardIds !== undefined && request.parentCardIds.length > 0
          ? [...request.parentCardIds]
          : request.parentFoldSeqs.map(seq => 'seq:' + String(seq)),
      }
      store.rejected.delete(key)
      this.inFlight.set(key, job)
      let lane = this.lanes.get(sessionId)
      if (lane === undefined || lane.cancelled) {
        lane = { sessionId, queue: [], running: false, cancelled: false }
        this.lanes.set(sessionId, lane)
      }
      lane.queue.push(job)
      this.pump(lane)
      return { admission: { accepted: true, status: job.phase, key }, promise }
    } catch (error: unknown) {
      return rejected('admission exception: ' + errorMessage(error))
    }
  }

  /** Abort and forget every queued/in-flight bake for one disposed session. */
  cancelSession(sessionId: string): void {
    const lane = this.lanes.get(sessionId)
    if (lane !== undefined) {
      lane.cancelled = true
      if (this.lanes.get(sessionId) === lane) this.lanes.delete(sessionId)
      for (const job of lane.queue.splice(0)) {
        job.controller.abort(new Error('dsh-ctx-lod: session disposed'))
        this.finishJob(job, undefined)
      }
      if (lane.active !== undefined) {
        lane.active.controller.abort(new Error('dsh-ctx-lod: session disposed'))
        // Settle immediately even if an adapter ignores AbortSignal; late
        // worker unwinding is ignored by finishJob's idempotent guard.
        this.finishJob(lane.active, undefined)
      }
    }
    this.stores.delete(sessionId)
    this.cachedBoundaries.delete(sessionId)
    for (const wake of [...(this.cacheWaiters.get(sessionId) ?? [])]) wake()
    this.cacheWaiters.delete(sessionId)
    this.prepared.delete(sessionId)
    this.forkPeerIds.delete(sessionId)
    for (const [key, meta] of [...this.mirrorMeta]) {
      if (meta.sessionId !== sessionId) continue
      this.mirrorMeta.delete(key)
      this.mirrorJobs.delete(key)
    }
    this.usageLedger.clear(sessionId)
  }

  /** Snapshot of this baker's in-memory LOD2+ backend billing. */
  usageLedgerSnapshot(sessionId: string): RecallUsageLedger {
    return this.usageLedger.snapshot(sessionId)
  }

  /** Plugin unload: abort every lane and prevent any further model call. */
  dispose(): void {
    if (this.disposed) return
    this.disposed = true
    if (this.detachSessionDisposed !== undefined) {
      try { this.detachSessionDisposed() } catch { /* host event scope may already be unwound */ }
      this.detachSessionDisposed = undefined
    }
    for (const sessionId of [...this.lanes.keys()]) this.cancelSession(sessionId)
    this.lanes.clear()
    this.inFlight.clear()
    this.stores.clear()
    this.cachedBoundaries.clear()
    this.cacheWaiters.clear()
    this.prepared.clear()
    this.forkPeerIds.clear()
    this.mirrorJobs.clear()
    this.mirrorMeta.clear()
  }

  private storeOf(sessionId: string): SessionWarehouse {
    let store = this.stores.get(sessionId)
    if (store === undefined) {
      store = { artifacts: [], byKey: new Map(), cooled: new Set(), failed: new Map(), rejected: new Map() }
      this.stores.set(sessionId, store)
    }
    return store
  }

  private finishJob(job: BakerJob, artifact: LodArtifact | undefined): void {
    if (job.settled) return
    job.settled = true
    if (this.inFlight.get(job.key) === job) this.inFlight.delete(job.key)
    job.resolve(artifact)
  }

  private pump(lane: SessionLane): void {
    if (this.disposed || lane.cancelled || lane.running || lane.queue.length === 0) return
    const laneStillCurrent = this.lanes.get(lane.sessionId) === lane
    if (!laneStillCurrent) return
    const job = lane.queue.shift() as BakerJob
    lane.running = true
    lane.active = job
    void this.runJob(lane, job).then(
      (artifact) => { this.finishJob(job, artifact) },
      (error: unknown) => {
        try { this.logger.warn('dsh-ctx-lod: background bake worker failed: ' + errorMessage(error)) } catch { /* logging is best-effort */ }
        this.finishJob(job, undefined)
      },
    ).finally(() => {
      lane.running = false
      lane.active = undefined
      if (this.lanes.get(lane.sessionId) === lane && !lane.cancelled) this.pump(lane)
    }).catch(() => { /* no worker failure may become an unhandled rejection */ })
  }

  private async runJob(lane: SessionLane, job: BakerJob): Promise<LodArtifact | undefined> {
    const signal = job.controller.signal
    const maxAttempts = 1 + this.maxRetries
    while (job.attempts < maxAttempts) {
      if (this.disposed || lane.cancelled || signal.aborted) return undefined
      job.attempts += 1
      job.phase = 'baking'
      try {
        const artifact = await this.bakeOnce(job, signal)
        this.stores.get(lane.sessionId)?.failed.delete(job.key)
        return artifact
      } catch (error: unknown) {
        if (this.disposed || lane.cancelled || isAbortError(error, signal)) return undefined
        const message = errorMessage(error)
        job.lastError = message
        const retryable = isRetryable(error, signal)
        const facts = factsOf(error)
        const store = this.stores.get(lane.sessionId)
        if (!retryable || job.attempts >= maxAttempts) {
          store?.cooled.add(job.key)
          job.phase = 'failed'
          store?.failed.set(job.key, job)
          this.logger.warn('dsh-ctx-lod: background bake cooled ' + job.key + ' after '
            + String(job.attempts) + ' attempt(s): ' + message)
          return undefined
        }
        const delay = backoffDelayMs(job.attempts, this.retryBaseDelayMs, this.retryMaxDelayMs, facts.retryAfterMs)
        job.phase = 'cooling-down'
        this.logger.warn('dsh-ctx-lod: background bake attempt ' + String(job.attempts) + ' failed for '
          + job.key + ': ' + message + '; retrying in ' + String(delay) + 'ms')
        try {
          await this.wait(delay, signal)
        } catch {
          return undefined
        }
      }
    }
    return undefined
  }

  private async bakeOnce(job: BakerJob, signal: AbortSignal): Promise<LodArtifact> {
    signal.throwIfAborted()
    const sessionId = String(job.session.id)
    const cwd = job.session.header?.cwd
    if (!surfaceContainsParents(job.session, job.request)) {
      throw new Lod2InputError('pre-bake parents are no longer present on the current surface (stale request)')
    }
    let events = await job.session.readEvents()
    signal.throwIfAborted()
    if (!surfaceContainsParents(job.session, job.request)) {
      throw new Lod2InputError('pre-bake parents were consumed while reading the event snapshot')
    }
    let parents = collectLod2Parents(events, job.request, cwd)
    job.parentCardIds = parents.map(parent => parent.cardId ?? ('seq:' + String(parent.seq)))
    let prompt = buildLod2Prompt({ targetLevel: job.request.targetLevel, parents })

    // Default route (no explicit summaryProvider/summaryModel): reuse the exact
    // main-model hot prefix truncated at the last target card so the call shares
    // the original system/tools/ToolHistory KV cache. Explicit independent
    // routes always use the cold start path below.
    let useHotPrefix = this.route === undefined
    let hotBoundarySeq: number | undefined
    let hotThroughNodeSeq: number | undefined
    if (useHotPrefix) {
      const lastParentSeq = Math.max(...job.request.parentFoldSeqs)
      let headerAvailable = false
      try {
        const replayEndSeq = Math.max(lastParentSeq, events.length - 1)
        headerAvailable = replayBoundary(events, replayEndSeq, this.projections()).header !== undefined
      } catch {
        headerAvailable = false
      }
      if (!headerAvailable) {
        // Test fixtures / malformed logs without a replayable request/header:
        // automatically fall back to an independent cold call.
        useHotPrefix = false
      } else {
        job.phase = 'waiting-cache'
        await this.waitForCachedParent(job.session, job.request.parentFoldSeqs, signal)
        job.phase = 'baking'
        signal.throwIfAborted()
        if (this.disposed || !surfaceContainsParents(job.session, job.request)) {
          throw new Lod2InputError('pre-bake parents became stale while waiting for the main-model cache boundary')
        }
        events = await job.session.readEvents()
        signal.throwIfAborted()
        if (!surfaceContainsParents(job.session, job.request)) {
          throw new Lod2InputError('pre-bake parents were consumed while waiting for the cache boundary')
        }
        parents = collectLod2Parents(events, job.request, cwd)
        job.parentCardIds = parents.map(parent => parent.cardId ?? ('seq:' + String(parent.seq)))
        prompt = buildLod2Prompt({ targetLevel: job.request.targetLevel, parents })
        // Replay through the newest log snapshot so left-side replacements with
        // higher seqs and the latest request/header are included; throughNodeSeq
        // then cuts strictly at the rightmost target parent in surface order.
        hotBoundarySeq = Math.max(lastParentSeq, events.length - 1)
        hotThroughNodeSeq = rightmostParentSurfaceSeq(job.session, job.request.parentFoldSeqs)
        if (hotThroughNodeSeq === undefined) {
          throw new Lod2InputError('pre-bake parents are no longer present on the current surface (stale request)')
        }
      }
    }

    let parsed: ReturnType<typeof parseLod2Output> | undefined
    if (useHotPrefix && hotBoundarySeq !== undefined) {
      const result = await runHotPrefixSummary({
        llm: this.llm,
        events,
        endSeq: hotBoundarySeq,
        ...(hotThroughNodeSeq === undefined ? {} : { throughNodeSeq: hotThroughNodeSeq }),
        projections: this.projections(),
        prompt: prompt.prompt,
        purpose: 'ctxlod-lod2',
        signal,
      })
      signal.throwIfAborted()
      if (result.finishKind === 'no-header' || result.finishKind === 'boundary') {
        useHotPrefix = false
      } else {
        if (!result.complete) {
          this.usageLedger.record(sessionId, 'lod2-plus', result.usage, false, { hotPrefix: true })
          if (result.failure !== undefined) throw failureToError(result.failure)
          const code = result.finishKind === 'max-tokens'
            ? 'LOD2_OUTPUT_TRUNCATED'
            : result.toolCallsAttempted.length > 0
              ? 'LOD2_OUTPUT_TOOL_CALL'
              : 'LOD2_OUTPUT_FAILED'
          throw new Lod2OutputError(code, result.error ?? 'LOD2 hot-prefix summary did not complete')
        }
        try {
          parsed = parseLod2Output(result.summaryMarkdown ?? '')
        } catch (error) {
          this.usageLedger.record(sessionId, 'lod2-plus', result.usage, false, { hotPrefix: true })
          throw error
        }
        this.usageLedger.record(sessionId, 'lod2-plus', result.usage, true, { hotPrefix: true })
      }
    }

    if (parsed === undefined) {
      const route = this.resolveRoute(job)
      if (route === undefined) {
        const error = new Lod2Error('no explicit summary route and no current session route are available', 'LOD2_NO_ROUTE', false)
        throw error
      }
      const call = await this.llm.prepareCall({
        provider: route.provider,
        model: route.model,
        ...(this.maxOutputTokens === undefined ? {} : { maxTokens: this.maxOutputTokens }),
      }, signal, (controls, model) => {
        const effort = selectLowestReasoningEffort(model)
        return effort === undefined ? controls : { ...controls, reasoningEffort: effort }
      })
      signal.throwIfAborted()

      // Deliberately no sessionId and no tools: this independent cold call
      // cannot write the main conversation or inherit its tool surface.
      const options: GenerateOptions = {
        ...call.config,
        messages: [{ role: 'user', content: [{ type: 'text', text: prompt.coldPrompt }] }],
        purpose: 'ctxlod-lod2',
        signal,
      }
      const assembler = new BlockAssembler()
      let coldSuccess = false
      try {
        for await (const chunk of call.stream(options)) {
          signal.throwIfAborted()
          assembler.push(chunk)
        }
        signal.throwIfAborted()

        const finish = assembler.finish
        if (finish.kind === 'aborted') {
          const error = new Error(finish.failure.message) as ErrorWithFacts
          error.name = 'AbortError'
          error.code = finish.failure.code
          throw error
        }
        if (finish.kind === 'error') throw failureToError(finish.failure)
        if (finish.kind === 'max-tokens') {
          throw new Lod2OutputError('LOD2_OUTPUT_TRUNCATED', 'background bake reached maxOutputTokens before completing the Markdown summary')
        }

        const blocks = assembler.blocks()
        if (finish.kind === 'tool-calls' || blocks.some(block => block.type === 'tool-call')) {
          throw new Lod2OutputError('LOD2_OUTPUT_TOOL_CALL', 'background bake attempted a tool call instead of returning a Markdown summary')
        }
        const textParts: string[] = []
        for (const block of blocks) {
          if (block.type === 'text') {
            textParts.push(block.text)
            continue
          }
          if (block.type === 'reasoning') continue
          throw new Lod2OutputError('LOD2_OUTPUT_INVALID_MARKDOWN', 'background bake returned non-text block "' + block.type + '"')
        }
        parsed = parseLod2Output(textParts.join(''))
        coldSuccess = true
      } finally {
        this.usageLedger.record(sessionId, 'lod2-plus', assembler.usage, coldSuccess, {
          coldFallback: this.route === undefined,
        })
      }
    }

    signal.throwIfAborted()

    // Acceptance, memory publication, and sidecar append share the fold lock:
    // a fold cannot consume these parents between the liveness check and the
    // append of a now-dead artifact.
    let rendered: ReturnType<typeof renderLod2Artifact> | undefined
    await withActiveFoldLock(job.session, async () => {
      signal.throwIfAborted()
      if (this.disposed || !surfaceContainsParents(job.session, job.request)) {
        throw new Lod2InputError('pre-bake parents became stale before artifact acceptance')
      }
      // Allocate the next short Ln-id from committed surface cards plus both
      // restored and in-memory artifact reservations while holding the
      // per-session fold lock, so concurrent bakes stay unique.
      const acceptanceEvents = await job.session.readEvents()
      signal.throwIfAborted()
      if (this.disposed || !surfaceContainsParents(job.session, job.request)) {
        throw new Lod2InputError('pre-bake parents became stale while allocating the artifact id')
      }
      let cardId = nextCardId(acceptanceEvents, job.request.targetLevel)
      const storeForIds = this.storeOf(String(job.session.id))
      const allocatedOrdinal = parseCardId(cardId)?.ordinal ?? 0
      let maxPriorOrdinal = 0
      // maxCardOrdinal counts only surface-committed folds. Higher-LOD
      // artifact sidecars still carry an id reserved at acceptance time, so
      // include both memory and restored immutable artifacts here.
      for (const prior of [
        ...storeForIds.artifacts,
        ...restoredLodArtifacts(acceptanceEvents, job.session.header?.cwd),
      ]) {
        const parsed = parseCardId(prior.cardId)
        if (parsed !== undefined && parsed.level === job.request.targetLevel && parsed.ordinal > maxPriorOrdinal) {
          maxPriorOrdinal = parsed.ordinal
        }
      }
      if (maxPriorOrdinal >= allocatedOrdinal) {
        cardId = formatCardId(job.request.targetLevel, maxPriorOrdinal + 1)
      }
      rendered = renderLod2Artifact({
        level: job.request.targetLevel,
        parents,
        parsed,
        cardId,
        ...(cwd === undefined ? {} : { cwd }),
      })
      // Memory availability comes first: a sidecar failure must not discard a
      // fully validated artifact from the current process.
      const store = this.storeOf(String(job.session.id))
      store.byKey.set(job.key, rendered.artifact)
      store.artifacts.push(rendered.artifact)
      try {
        await safeAppendLodRecord(
          job.session,
          ARTIFACT_RECORD_TYPE,
          rendered.record,
          this.appendRecord,
        )
      } catch (error: unknown) {
        if (signal.aborted || this.disposed) throw abortReason(signal)
        // Sidecar durability is best-effort. The live artifact remains available;
        // a restart simply re-bakes from the frozen parents if needed.
        this.logger.warn('dsh-ctx-lod: could not persist artifact ' + rendered.artifact.id
          + '; keeping in-memory fallback: ' + errorMessage(error))
      }
    })
    signal.throwIfAborted()
    if (this.disposed) throw abortReason(signal)
    if (rendered === undefined) throw new Lod2InputError('pre-bake produced no artifact')
    return rendered.artifact
  }

  private resolveRoute(job: BakerJob): BakerRoute | undefined {
    if (validRoute(this.route)) return { provider: this.route.provider, model: this.route.model }
    const header = headerRouteOf(job.session)
    const headerChanged = header !== undefined && job.headerAtEnqueue !== undefined
      && (header.provider !== job.headerAtEnqueue.provider || header.model !== job.headerAtEnqueue.model)
    // A long-queued bake must follow a newer committed route after the main
    // conversation switches models. Otherwise the enqueue-time step selection
    // is the freshest available route hint.
    if (headerChanged) return header
    if (validRoute(job.selection)) {
      return { provider: job.selection.provider, model: job.selection.model }
    }
    if (header !== undefined) return header
    const context = job.session.requestContext?.()
    if (validRoute(context)) return { provider: context.provider, model: context.model }
    return undefined
  }
}
