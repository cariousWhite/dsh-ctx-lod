/**
 * Atomic commits: render or accept one immutable card, then append one
 * user/message `surfaceOp: replace` carrying the frozen text and provenance.
 * Active-fold mutex + node snapshot optimistic check prevent overlapping writes.
 */

import { randomUUID } from 'node:crypto'
import type { Session, SessionEvent, SessionEventInput, SessionSeq } from '@deepseek-ai/dsh-session'
import type { SystemMessage, UserMessage } from '@deepseek-ai/dsh-llm'
import {
  lodKindForLevel,
  lodLevelOfKind,
  isInterimSegmentSource,
  type LodOwnSource,
  type LodDescendantRange,
  type LodDirective,
  type LodFileRef,
  type LodArtifact,
  type LodFoldSource,
  type LodMediaRef,
  type LodSkillRef,
} from '../types.js'
import { renderLod1Card, withLod1CardId } from '../core/lod1.js'
import { mergeSystemMessages } from '../core/system-merge.js'
import { formatFoldNotice } from '../core/fold-notice.js'
import { collectLod1Anchors } from '../core/lod2.js'
import { buildMediaRegistry, nextCardId, normalizeCardId, normalizeFileRefs, normalizeMediaRefs, normalizeSkillRefs } from '../core/card-meta.js'
import { estimateTokens } from '../core/tokens.js'
import { lod1CardIdForTurn, turnContainingSeq } from '../core/turn-index.js'
import {
  normalizeSourceSpans,
  ownFoldSourceOf,
  planFoldSpan,
  surfaceNodeBelongsToTurn,
  type FoldSpanPlan,
  type Span,
} from '../core/spans.js'

export class FoldConflictError extends Error {
  readonly code = 'CTXLOD_FOLD_CONFLICT'
  constructor(message: string) {
    super(message)
    this.name = 'FoldConflictError'
  }
}

const activeFolds = new Map<string, Promise<void>>()

/** Serialize all ctxlod fold commits per session. Re-entrant use will wait, so never nest. */
export async function withActiveFoldLock<T>(session: Pick<Session, 'id'>, task: () => Promise<T>): Promise<T> {
  const key = String(session.id)
  const previous = activeFolds.get(key) ?? Promise.resolve()
  const current = previous.catch(() => undefined).then(task)
  const settled = current.then(() => undefined, () => undefined)
  activeFolds.set(key, settled)
  try {
    return await current
  } finally {
    if (activeFolds.get(key) === settled) activeFolds.delete(key)
  }
}

export interface CommitLod1FoldOptions {
  readonly session: Session
  readonly startIndex: number
  readonly endIndex: number
  readonly configHash: string
  /** Commit-order L1 id allocated by the batch for a formal surface fold. */
  readonly cardId?: string
  /** Prebuilt per-turn brick bytes; committed verbatim even when a summary was attached. */
  readonly prebuilt?: {
    readonly text: string
    readonly rawTokens: number
    /** Exact raw source intervals this prebuilt card covers; must equal the aligned plan. */
    readonly sourceSpans: readonly (readonly [number, number])[]
    readonly hasTurnSummary?: boolean
    readonly cardId?: string
    readonly mediaRefs?: readonly LodMediaRef[]
    readonly skills?: readonly LodSkillRef[]
    readonly files?: readonly LodFileRef[]
    /** Present for an interim `ctxlod-segment` commit (never an L1 ordinal). */
    readonly segmentId?: string
    readonly turnStartSeq?: number
  }
}

export interface CommitLod1FoldResult {
  readonly seq: SessionSeq
  readonly plan: FoldSpanPlan
  readonly source: LodOwnSource
  readonly text: string
  readonly message: UserMessage
  readonly baselineNodeCount: number
  readonly hasTurnSummary: boolean
}

export interface CommitHigherLodFoldOptions {
  readonly session: Session
  readonly startIndex: number
  readonly endIndex: number
  readonly configHash: string
  /** Immutable pre-baked text; committed verbatim over lower-level own folds. */
  readonly artifact: LodArtifact
}

export interface CommitHigherLodFoldResult {
  readonly seq: SessionSeq
  readonly plan: FoldSpanPlan
  readonly source: LodFoldSource
  readonly text: string
  readonly message: UserMessage
  readonly baselineNodeCount: number
  readonly artifactId: string
  readonly parentFoldSeqs: readonly number[]
  /** Earliest surface index changed, including a merged left system or inserted settled system. */
  readonly changedStartIndex: number
  /** Present when system/retry barriers were crossed and gravity compaction ran. */
  readonly gravity?: {
    readonly mergedSystemSeq?: SessionSeq
    readonly settledSystemSeq?: SessionSeq
    readonly consumedSystemSeqs: readonly number[]
    readonly consumedRetrySeqs: readonly number[]
  }
}

function nodesEqual(a: readonly number[], b: readonly number[]): boolean {
  if (a.length !== b.length) return false
  for (let index = 0; index < a.length; index += 1) {
    if (Number(a[index]) !== Number(b[index])) return false
  }
  return true
}

function isSystemPromptNode(event: SessionEvent | undefined): boolean {
  return event?.type === 'system/message'
}

function isEmptyRetryControl(event: SessionEvent | undefined): boolean {
  if (event?.type !== 'user/message') return false
  const data = event.data as unknown
  if (typeof data !== 'object' || data === null || Array.isArray(data)) return false
  const record = data as Record<string, unknown>
  const source = record['source']
  return typeof source === 'object' && source !== null && !Array.isArray(source)
    && (source as Record<string, unknown>)['kind'] === 'retry'
    && Array.isArray(record['content']) && record['content'].length === 0
}

function systemMessageOf(event: SessionEvent): SystemMessage {
  if (event.type !== 'system/message') throw new FoldConflictError('expected a system/message node')
  const data = event.data as unknown
  const record = typeof data === 'object' && data !== null ? data as Record<string, unknown> : undefined
  const message = record?.['message'] as SystemMessage | undefined
  if (message === undefined || message.role !== 'system') {
    throw new FoldConflictError('system/message at seq ' + String(event.seq) + ' has no system message body')
  }
  return message
}

function assertSurfaceAt(session: Session, expectedNodes: readonly number[], expectedEventCount: number): void {
  const current = [...session.surface.nodes].map(Number)
  if (current.length !== expectedNodes.length || current.some((seq, index) => seq !== expectedNodes[index])) {
    throw new FoldConflictError('surface changed while preparing gravity compaction')
  }
  if (Number(session.seq) !== expectedEventCount) {
    throw new FoldConflictError('log changed while preparing gravity compaction')
  }
}

/** Use the live turn/step envelope expected by system/message events. */
function currentEnvelope(events: readonly SessionEvent[]): { readonly turn: number; readonly step: number } {
  let turn = 1
  let step = 1
  for (let index = events.length - 1; index >= 0; index -= 1) {
    const data = events[index]?.data as unknown
    if (typeof data !== 'object' || data === null || Array.isArray(data)) continue
    const record = data as Record<string, unknown>
    if (typeof record['turn'] === 'number' && Number.isSafeInteger(record['turn'])) {
      turn = record['turn']
      if (typeof record['step'] === 'number' && Number.isSafeInteger(record['step'])) step = record['step']
      break
    }
  }
  return { turn, step }
}

function finiteNonNegative(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0
}

interface FoldBaseline {
  readonly baselineNodes: number[]
  readonly baselineNodeCount: number
  readonly events: readonly SessionEvent[]
  readonly plan: FoldSpanPlan
}

async function captureFoldBaseline(
  session: Session,
  startIndex: number,
  endIndex: number,
): Promise<FoldBaseline> {
  const baselineNodes = [...session.surface.nodes].map(Number)
  const baselineNodeCount = baselineNodes.length
  if (!Number.isInteger(startIndex) || !Number.isInteger(endIndex) || startIndex < 0 || endIndex >= baselineNodeCount || startIndex > endIndex) {
    throw new FoldConflictError('invalid fold surface range ' + String(startIndex) + '..' + String(endIndex) + ' for ' + String(baselineNodeCount) + ' nodes')
  }
  const events = await session.readEvents()
  for (const nodeSeq of baselineNodes) {
    if (events[nodeSeq] === undefined) throw new FoldConflictError('surface node seq ' + String(nodeSeq) + ' is missing from the event snapshot')
  }
  const plan = planFoldSpan({ events, surfaceNodes: baselineNodes }, startIndex, endIndex)
  return { baselineNodes, baselineNodeCount, events, plan }
}

function assertSnapshotUnchanged(session: Session, baseline: FoldBaseline): void {
  // Nothing between this optimistic check and the synchronous append may await.
  const currentNodes = [...session.surface.nodes].map(Number)
  if (currentNodes.length !== baseline.baselineNodeCount || !nodesEqual(currentNodes, baseline.baselineNodes)) {
    throw new FoldConflictError('surface changed while preparing fold: baseline ' + String(baseline.baselineNodeCount) + ' nodes, now ' + String(currentNodes.length) + ' nodes')
  }
  if (Number(session.seq) !== baseline.events.length) {
    throw new FoldConflictError('log changed while preparing fold: snapshot ' + String(baseline.events.length) + ' events, now ' + String(session.seq))
  }
}

function appendFrozenReplacement(
  session: Session,
  baseline: FoldBaseline,
  text: string,
  source: LodOwnSource,
): { seq: SessionSeq; message: UserMessage } {
  const message: UserMessage = {
    id: randomUUID() as UserMessage['id'],
    role: 'user',
    content: [{ type: 'text', text }],
    source,
  }
  assertSnapshotUnchanged(session, baseline)
  // Causal alignment can widen the requested indices; the host replace range
  // must shadow exactly the expanded surface slice whose nodes we cite.
  const startSeq = baseline.baselineNodes[baseline.plan.startIndex] as SessionSeq
  const endSeq = baseline.baselineNodes[baseline.plan.endIndex] as SessionSeq
  const appended = session.append('user/message', message, {
    surfaceOp: { op: 'replace', startSeq, endSeq },
    sourceEventSeqs: baseline.plan.sourceEventSeqs.map(seq => Number(seq)) as SessionSeq[],
  })
  return { seq: appended.seq, message }
}

function isInterimNode(events: readonly SessionEvent[], seq: number): boolean {
  const own = ownFoldSourceOf(events[seq])
  return own !== undefined && isInterimSegmentSource(own)
}

/**
 * Absorbing interim segments is legal only as one atomic merge of the whole
 * current surface slice of the SAME closed turn (including its [User] and
 * remaining raw tail). Completed formal LOD1/LOD2+ nodes stay immutable.
 */
function assertSameClosedTurnAbsorption(baseline: FoldBaseline, plan: FoldSpanPlan): void {
  const firstSeq = baseline.baselineNodes[plan.startIndex]
  if (firstSeq === undefined) throw new FoldConflictError('interim absorption has no start surface node')
  const indexedTurn = turnContainingSeq(baseline.events, firstSeq)
  const turn = indexedTurn?.closed === true ? indexedTurn : undefined
  if (turn === undefined) {
    throw new FoldConflictError('interim segments may only be absorbed inside one closed turn')
  }
  for (const nodeSeq of plan.sourceEventSeqs) {
    if (!isInterimNode(baseline.events, nodeSeq)) continue
    const indexedNodeTurn = turnContainingSeq(baseline.events, nodeSeq)
    const nodeTurn = indexedNodeTurn?.closed === true ? indexedNodeTurn : undefined
    if (nodeTurn === undefined
      || nodeTurn.startSeq !== turn.startSeq
      || nodeTurn.endSeq !== turn.endSeq) {
      throw new FoldConflictError('interim segment at seq ' + String(nodeSeq)
        + ' belongs to a different turn than the target range')
    }
  }
  let firstIndex = -1
  let lastIndex = -1
  for (let index = 0; index < baseline.baselineNodes.length; index += 1) {
    const seq = baseline.baselineNodes[index] as number
    // Formal fold cards from earlier turns may sit inside this closed turn's
    // numeric range (committed mid-turn) but never belong to its own slice.
    if (!surfaceNodeBelongsToTurn(baseline.events, seq, turn.startSeq, turn.endSeq)) continue
    if (firstIndex < 0) firstIndex = index
    lastIndex = index
  }
  if (plan.startIndex !== firstIndex || plan.endIndex !== lastIndex) {
    throw new FoldConflictError('interim absorption must cover the whole closed turn surface '
      + String(firstIndex) + '..' + String(lastIndex) + ', got '
      + String(plan.startIndex) + '..' + String(plan.endIndex))
  }
}

/**
 * Fold surface indices [startIndex..endIndex] into one immutable LOD1 card.
 * The range is causally aligned by spans.planFoldSpan before rendering.
 */
export async function commitLod1Fold(options: CommitLod1FoldOptions): Promise<CommitLod1FoldResult> {
  const { session, startIndex, endIndex, configHash } = options
  const cwd = session.header?.cwd

  return withActiveFoldLock(session, async () => {
    const baseline = await captureFoldBaseline(session, startIndex, endIndex)
    const { events, plan } = baseline
    if (options.prebuilt !== undefined) {
      const prebuiltSpans = options.prebuilt.sourceSpans
      if (!Array.isArray(prebuiltSpans)
        || !spansEqual(normalizeSourceSpans(prebuiltSpans), normalizeSourceSpans(plan.sourceSpans))) {
        throw new FoldConflictError('prebuilt LOD1 sourceSpans do not exactly cover the selected range')
      }
    }

    // Phase 2 folds ordinary material plus (only for its own closed turn) the
    // temporary ctxlod-segment cards; formal LOD cards remain read-only.
    let hasInterim = false
    for (const nodeSeq of plan.sourceEventSeqs) {
      const own = ownFoldSourceOf(events[nodeSeq])
      if (own !== undefined) {
        if (isInterimSegmentSource(own)) {
          hasInterim = true
          continue
        }
        throw new FoldConflictError('range ' + String(startIndex) + '..' + String(endIndex) + ' contains an existing ctxlod fold node at seq ' + String(nodeSeq))
      }
      if (isSystemPromptNode(events[nodeSeq])) {
        throw new FoldConflictError('range ' + String(startIndex) + '..' + String(endIndex) + ' contains a system/message node at seq ' + String(nodeSeq))
      }
    }
    if (hasInterim) assertSameClosedTurnAbsorption(baseline, plan)

    let text: string
    let rawTokens: number
    let hasTurnSummary: boolean
    let source: LodOwnSource
    let prebuilt: NonNullable<CommitLod1FoldOptions['prebuilt']> | undefined = options.prebuilt
    if (prebuilt === undefined) {
      // Direct folds without a sidecar still render with their turn-bound id
      // from the first byte; the final text below is then frozen unchanged.
      const directTurn = turnContainingSeq(events, plan.coveredMinSeq)
      const directCardId = directTurn === undefined ? undefined : lod1CardIdForTurn(events, directTurn.startSeq)
      const card = renderLod1Card({
        events,
        plan,
        configHash,
        cardId: directCardId ?? null,
        ...(cwd === undefined ? {} : { cwd }),
      })
      if (card.source.kind === 'ctxlod-segment') throw new FoldConflictError('direct LOD1 fold rendered an interim segment')
      prebuilt = {
        text: card.text,
        rawTokens: card.source.rawTokens,
        sourceSpans: plan.sourceSpans,
        ...(card.source.hasTurnSummary === true ? { hasTurnSummary: true } : {}),
        ...(card.source.mediaRefs === undefined ? {} : { mediaRefs: card.source.mediaRefs }),
        ...(card.source.skills === undefined ? {} : { skills: card.source.skills }),
        ...(card.source.files === undefined ? {} : { files: card.source.files }),
      }
    }
    if (typeof prebuilt.text !== 'string' || prebuilt.text.trim().length === 0) {
      throw new FoldConflictError('prebuilt LOD1 card text must be a non-empty string')
    }
    if (!finiteNonNegative(prebuilt.rawTokens)) {
      throw new FoldConflictError('prebuilt LOD1 rawTokens must be non-negative')
    }
    rawTokens = prebuilt.rawTokens
    hasTurnSummary = prebuilt.hasTurnSummary === true
    if (prebuilt.cardId !== undefined && normalizeCardId(prebuilt.cardId) === undefined) {
      throw new FoldConflictError('prebuilt LOD1 cardId must match L1-{n}')
    }
    // Explicit/legacy ids are fallbacks only: a real turn always keeps its
    // natural L1-N identity (old cross-turn/commit-order ids are normalized).
    const explicitCardId = options.cardId
    if (explicitCardId !== undefined && normalizeCardId(explicitCardId) === undefined) {
      throw new FoldConflictError('LOD1 commit cardId must match L1-{n}')
    }
    const requestedCardId = normalizeCardId(explicitCardId) ?? normalizeCardId(prebuilt.cardId)
    const anchors = collectLod1Anchors(events, plan.sourceSpans, cwd)
    const registry = buildMediaRegistry(events)
    const fallbackMedia: LodMediaRef[] = []
    for (const image of anchors.images) {
      const ref = registry.byAttachment.get(image.attachmentId)
      if (ref !== undefined) fallbackMedia.push({ ...ref })
    }
    const mediaRefs = prebuilt.mediaRefs === undefined ? fallbackMedia : normalizeMediaRefs(prebuilt.mediaRefs)
    const skills = prebuilt.skills === undefined
      ? anchors.skills.map(skill => ({ seq: skill.seq, name: skill.name }))
      : normalizeSkillRefs(prebuilt.skills)
    const files = prebuilt.files === undefined
      ? anchors.files.map(file => ({ seq: file.seq, path: file.path }))
      : normalizeFileRefs(prebuilt.files, cwd)
    if (prebuilt.segmentId !== undefined) {
      const segmentId = prebuilt.segmentId.trim()
      if (segmentId.length === 0) throw new FoldConflictError('prebuilt segmentId must be a non-empty string')
      text = prebuilt.text
      const cardTokens = estimateTokens(text)
      source = {
        kind: 'ctxlod-segment',
        form: 'notice',
        summary: formatFoldNotice({
          level: 1,
          id: segmentId,
          sourceSpans: plan.sourceSpans,
          rawTokens,
          cardTokens,
          hasTurnSummary,
          gravityMerged: plan.sourceEventSeqs.some(seq => isSystemPromptNode(events[seq])),
        }),
        schemaVersion: 1,
        configHash,
        segmentId,
        level: 1,
        stage: 'in-turn-segment',
        ...(prebuilt.turnStartSeq === undefined
          ? {}
          : { turnStartSeq: prebuilt.turnStartSeq }),
        coveredMinSeq: plan.coveredMinSeq,
        coveredMaxSeq: plan.coveredMaxSeq,
        sourceSpans: plan.sourceSpans.map(([start, end]) => [start, end] as [number, number]),
        mediaRefs,
        skills,
        files,
        rawTokens,
        cardTokens,
        nodeCount: plan.nodeCount,
        ...(hasTurnSummary ? { hasTurnSummary: true } : {}),
      }
    } else {
      const turnStart = prebuilt.turnStartSeq ?? turnContainingSeq(events, plan.coveredMinSeq)?.startSeq
      const turnCardId = turnStart === undefined ? undefined : lod1CardIdForTurn(events, turnStart)
      const cardId = turnCardId ?? requestedCardId ?? nextCardId(events, 1)
      // New cards are already born with their permanent turn-bound id and are
      // frozen byte-for-byte. Only legacy unnumbered/misnumbered sidecars need
      // the single header line rewritten at commit time.
      const existing = /^LOD1级归档，id：[^\r\n]*/.exec(prebuilt.text)
      text = existing !== null && normalizeCardId(existing[0].slice('LOD1级归档，id：'.length)) === cardId
        ? prebuilt.text
        : withLod1CardId(prebuilt.text, cardId)
      const cardTokens = estimateTokens(text)
      source = {
        kind: 'ctxlod-lod1',
        form: 'notice',
        summary: formatFoldNotice({
          level: 1,
          id: cardId,
          sourceSpans: plan.sourceSpans,
          rawTokens,
          cardTokens,
          hasTurnSummary,
          gravityMerged: plan.sourceEventSeqs.some(seq => isSystemPromptNode(events[seq])),
        }),
        schemaVersion: 1,
        configHash,
        cardId,
        level: 1,
        coveredMinSeq: plan.coveredMinSeq,
        coveredMaxSeq: plan.coveredMaxSeq,
        sourceSpans: plan.sourceSpans.map(([start, end]) => [start, end] as [number, number]),
        childCardIds: [],
        descendantRanges: [],
        mediaRefs,
        skills,
        files,
        rawTokens,
        cardTokens,
        nodeCount: plan.nodeCount,
        ...(hasTurnSummary ? { hasTurnSummary: true } : {}),
      }
    }
    const appended = appendFrozenReplacement(session, baseline, text, source)
    return {
      seq: appended.seq,
      plan,
      source,
      text,
      message: appended.message,
      baselineNodeCount: baseline.baselineNodeCount,
      hasTurnSummary,
    }
  })
}

function sameSortedNumbers(left: readonly number[], right: readonly number[]): boolean {
  const a = [...new Set(left)].sort((x, y) => x - y)
  const b = [...new Set(right)].sort((x, y) => x - y)
  return a.length === left.length && b.length === right.length
    && a.length === b.length && a.every((value, index) => value === b[index])
}

function spansEqual(left: readonly Span[], right: readonly Span[]): boolean {
  return left.length === right.length
    && left.every((span, index) => span[0] === right[index]?.[0] && span[1] === right[index]?.[1])
}

/**
 * Commit an immutable pre-baked higher-LOD artifact over a contiguous range of
 * exactly one lower level of this plugin's frozen folds. Text is verbatim and
 * only provenance/token metadata are assembled here.
 */
export async function commitHigherLodFold(options: CommitHigherLodFoldOptions): Promise<CommitHigherLodFoldResult> {
  const { session, startIndex, endIndex, configHash, artifact } = options
  if (!Number.isSafeInteger(artifact.level) || artifact.level < 2) {
    throw new FoldConflictError('higher-LOD artifact level must be an integer >= 2')
  }
  if (typeof artifact.text !== 'string' || artifact.text.length === 0) {
    throw new FoldConflictError('higher-LOD artifact text must be a non-empty string')
  }
  if (!finiteNonNegative(artifact.cardTokens)) {
    throw new FoldConflictError('higher-LOD artifact cardTokens must be finite and non-negative')
  }
  if (!Array.isArray(artifact.parentFoldSeqs) || artifact.parentFoldSeqs.length === 0) {
    throw new FoldConflictError('higher-LOD artifact must name its parent frozen fold seqs')
  }
  const expectedParents = artifact.parentFoldSeqs
  if (!Array.isArray(artifact.sourceSpans)) {
    throw new FoldConflictError('higher-LOD artifact sourceSpans must be an array')
  }
  const artifactSpans = normalizeSourceSpans(artifact.sourceSpans)
  if (artifactSpans.length === 0) {
    throw new FoldConflictError('higher-LOD artifact must carry sourceSpans')
  }

  return withActiveFoldLock(session, async () => {
    const baseline = await captureFoldBaseline(session, startIndex, endIndex)
    const { events, plan } = baseline
    if (plan.startIndex !== startIndex || plan.endIndex !== endIndex) {
      throw new FoldConflictError('higher-LOD artifact range cannot expand causally: requested '
        + String(startIndex) + '..' + String(endIndex) + ', aligned '
        + String(plan.startIndex) + '..' + String(plan.endIndex))
    }
    const requiredParentLevel = artifact.level - 1
    const actualParents: number[] = []
    const parentSpans: Span[] = []
    const interveningSystemSeqs: number[] = []
    const consumedRetrySeqs: number[] = []
    let rawTokens = 0
    for (const nodeSeq of plan.sourceEventSeqs) {
      const event = events[nodeSeq]
      const own = ownFoldSourceOf(event)
      if (own !== undefined) {
        if (own.stage === 'in-turn-segment') {
          throw new FoldConflictError('higher-LOD artifact cannot consume an interim ctxlod-segment parent at seq '
            + String(nodeSeq))
        }
        const level = lodLevelOfKind(own.kind)
        if (level !== requiredParentLevel) {
          throw new FoldConflictError('higher-LOD artifact level ' + String(artifact.level)
            + ' requires parent level ' + String(requiredParentLevel)
            + ', found ' + String(own.kind) + ' at seq ' + String(nodeSeq))
        }
        actualParents.push(Number(nodeSeq))
        parentSpans.push(...normalizeSourceSpans(own.sourceSpans))
        rawTokens += own.rawTokens
        continue
      }
      if (isSystemPromptNode(event)) {
        interveningSystemSeqs.push(Number(nodeSeq))
        continue
      }
      if (isEmptyRetryControl(event)) {
        consumedRetrySeqs.push(Number(nodeSeq))
        continue
      }
      throw new FoldConflictError('higher-LOD artifact may only replace frozen own folds; seq '
        + String(nodeSeq) + ' is not a ctxlod level ' + String(requiredParentLevel) + ' artifact')
    }
    if (!sameSortedNumbers(expectedParents, actualParents)) {
      throw new FoldConflictError('higher-LOD artifact parentFoldSeqs do not match the selected frozen folds')
    }
    const actualParentSpans = normalizeSourceSpans(parentSpans)
    if (!spansEqual(artifactSpans, actualParentSpans)) {
      throw new FoldConflictError('higher-LOD artifact sourceSpans do not exactly cover the selected frozen folds')
    }

    if (artifact.cardId !== undefined && normalizeCardId(artifact.cardId) === undefined) {
      throw new FoldConflictError('higher-LOD artifact cardId must match L{n}-{n}')
    }
    const cardId = normalizeCardId(artifact.cardId) ?? nextCardId(events, artifact.level)
    const childCardIds = (artifact.childCardIds ?? []).map(id => normalizeCardId(id)).filter((id): id is string => id !== undefined)
    const descendantRanges: LodDescendantRange[] = (artifact.descendantRanges ?? []).map(item => ({ ...item }))
    const mediaRefs: LodMediaRef[] = normalizeMediaRefs(artifact.mediaRefs)
    const skills: LodSkillRef[] = normalizeSkillRefs(artifact.skills)
    const files: LodFileRef[] = normalizeFileRefs(artifact.files, session.header?.cwd)
    const directives: LodDirective[] = (artifact.directives ?? []).map(item => ({ ...item }))
    const summary = artifact.summary ?? ''
    const source: LodFoldSource = {
      kind: lodKindForLevel(artifact.level),
      form: 'notice',
      schemaVersion: 1,
      configHash,
      cardId,
      level: artifact.level,
      coveredMinSeq: actualParentSpans[0]![0],
      coveredMaxSeq: actualParentSpans[actualParentSpans.length - 1]![1],
      sourceSpans: actualParentSpans.map(([start, end]) => [start, end] as [number, number]),
      parentFoldSeqs: actualParents,
      childCardIds,
      descendantRanges,
      mediaRefs,
      skills,
      files,
      directives,
      summary: formatFoldNotice({
        level: artifact.level,
        id: cardId,
        sourceSpans: actualParentSpans,
        rawTokens,
        cardTokens: artifact.cardTokens,
        gravityMerged: interveningSystemSeqs.length > 0,
        childCardIds,
      }),
      ...(summary.length === 0 ? {} : { modelSummary: summary }),
      rawTokens,
      cardTokens: artifact.cardTokens,
      nodeCount: plan.nodeCount,
    }
    let seq: SessionSeq
    let message: UserMessage
    let changedStartIndex = startIndex
    let mergedSystemSeq: SessionSeq | undefined
    let settledSystemSeq: SessionSeq | undefined
    if (interveningSystemSeqs.length === 0) {
      const appended = appendFrozenReplacement(session, baseline, artifact.text, source)
      seq = appended.seq
      message = appended.message
    } else {
      const systemEvents = interveningSystemSeqs.map(nodeSeq => {
        const event = events[nodeSeq]
        if (event === undefined) throw new FoldConflictError('missing system/message at seq ' + String(nodeSeq))
        return event
      })
      const leftIndex = startIndex - 1
      const leftSeq = leftIndex >= 0 ? baseline.baselineNodes[leftIndex] as number : undefined
      const leftEvent = leftSeq === undefined ? undefined : events[leftSeq]
      if (leftEvent?.type === 'system/message') {
        // Gravity lands on the adjacent system head: merge all collided sections
        // into that existing position and collapse the card range in one host batch.
        const groupSeqs = [Number(leftSeq), ...interveningSystemSeqs]
        const groupSet = new Set(groupSeqs)
        const externalMessages = events
          .filter(event => event.type === 'system/message' && !groupSet.has(Number(event.seq)))
          .map(event => ({ seq: Number(event.seq), message: systemMessageOf(event) }))
        const laterMessages = baseline.baselineNodes.slice(endIndex + 1)
          .map(nodeSeq => events[nodeSeq])
          .filter((event): event is SessionEvent => event?.type === 'system/message')
          .map(systemMessageOf)
        const hasEarlierSystemMessages = baseline.baselineNodes.slice(0, leftIndex)
          .some(nodeSeq => events[nodeSeq]?.type === 'system/message')
        const merged = mergeSystemMessages([
          systemMessageOf(leftEvent),
          ...systemEvents.map(systemMessageOf),
        ], {
          sourceSeqs: groupSeqs,
          externalMessages,
          laterMessages,
          hasEarlierSystemMessages,
        })
        const cardMessage: UserMessage = {
          id: randomUUID() as UserMessage['id'],
          role: 'user',
          content: [{ type: 'text', text: artifact.text }],
          source,
        }
        const batch: SessionEventInput[] = [
          ['system/message', { ...currentEnvelope(events), message: merged }, {
            surfaceOp: { op: 'replace', startSeq: leftSeq as SessionSeq, endSeq: leftSeq as SessionSeq },
            sourceEventSeqs: [leftSeq as number, ...interveningSystemSeqs] as SessionSeq[],
          }],
          ['user/message', cardMessage, {
            surfaceOp: {
              op: 'replace',
              startSeq: baseline.baselineNodes[startIndex] as SessionSeq,
              endSeq: baseline.baselineNodes[endIndex] as SessionSeq,
            },
            sourceEventSeqs: plan.sourceEventSeqs.map(Number) as SessionSeq[],
          }],
        ]
        assertSurfaceAt(session, baseline.baselineNodes, baseline.events.length)
        const appended = session.append(batch)
        if (appended.length !== 2) throw new Error('gravity batch append returned an unexpected event count')
        mergedSystemSeq = appended[0]!.seq
        seq = appended[1]!.seq
        message = cardMessage
        changedStartIndex = leftIndex
      } else {
        // A frozen higher-level card floor is never crossed. Materials coalesce
        // into one settled system message inserted just left of the new card,
        // then the remaining parent range collapses in the same atomic batch.
        const groupSeqs = [...interveningSystemSeqs]
        const groupSet = new Set(groupSeqs)
        const externalMessages = events
          .filter(event => event.type === 'system/message' && !groupSet.has(Number(event.seq)))
          .map(event => ({ seq: Number(event.seq), message: systemMessageOf(event) }))
        const laterMessages = baseline.baselineNodes.slice(endIndex + 1)
          .map(nodeSeq => events[nodeSeq])
          .filter((event): event is SessionEvent => event?.type === 'system/message')
          .map(systemMessageOf)
        const merged = mergeSystemMessages(systemEvents.map(systemMessageOf), {
          sourceSeqs: groupSeqs,
          externalMessages,
          laterMessages,
          hasEarlierSystemMessages: true,
        })
        const firstSeq = baseline.baselineNodes[startIndex] as SessionSeq
        const remainingStart = baseline.baselineNodes[startIndex + 1]
        if (remainingStart === undefined) {
          throw new FoldConflictError('gravity settlement requires another parent card after its insertion slot')
        }
        const cardMessage: UserMessage = {
          id: randomUUID() as UserMessage['id'],
          role: 'user',
          content: [{ type: 'text', text: artifact.text }],
          source,
        }
        const batch: SessionEventInput[] = [
          ['system/message', { ...currentEnvelope(events), message: merged }, {
            surfaceOp: { op: 'replace', startSeq: firstSeq, endSeq: firstSeq },
            sourceEventSeqs: [Number(firstSeq), ...interveningSystemSeqs] as SessionSeq[],
          }],
          ['user/message', cardMessage, {
            surfaceOp: {
              op: 'replace',
              startSeq: remainingStart as SessionSeq,
              endSeq: baseline.baselineNodes[endIndex] as SessionSeq,
            },
            sourceEventSeqs: plan.sourceEventSeqs.map(Number) as SessionSeq[],
          }],
        ]
        assertSurfaceAt(session, baseline.baselineNodes, baseline.events.length)
        const appended = session.append(batch)
        if (appended.length !== 2) throw new Error('gravity batch append returned an unexpected event count')
        settledSystemSeq = appended[0]!.seq
        seq = appended[1]!.seq
        message = cardMessage
        changedStartIndex = startIndex
      }
    }
    return {
      seq,
      plan,
      source,
      text: artifact.text,
      message,
      baselineNodeCount: baseline.baselineNodeCount,
      artifactId: artifact.id,
      parentFoldSeqs: actualParents,
      changedStartIndex,
      ...(interveningSystemSeqs.length === 0 && consumedRetrySeqs.length === 0 ? {} : {
        gravity: {
          ...(mergedSystemSeq === undefined ? {} : { mergedSystemSeq }),
          ...(settledSystemSeq === undefined ? {} : { settledSystemSeq }),
          consumedSystemSeqs: interveningSystemSeqs,
          consumedRetrySeqs,
        },
      }),
    }
  })
}
