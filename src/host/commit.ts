/**
 * Atomic commits: render or accept one immutable card, then append one
 * user/message `surfaceOp: replace` carrying the frozen text and provenance.
 * Active-fold mutex + node snapshot optimistic check prevent overlapping writes.
 */

import { randomUUID } from 'node:crypto'
import type { Session, SessionEvent, SessionSeq } from '@deepseek-ai/dsh-session'
import type { UserMessage } from '@deepseek-ai/dsh-llm'
import {
  lodKindForLevel,
  lodLevelOfKind,
  lodNameForLevel,
  type LodArtifact,
  type LodFoldSource,
} from '../types.js'
import { renderLod1Card } from '../core/lod1.js'
import { estimateTokens } from '../core/tokens.js'
import { normalizeSourceSpans, ownFoldSourceOf, planFoldSpan, type FoldSpanPlan, type Span } from '../core/spans.js'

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
  /** Prebuilt per-turn brick bytes; committed verbatim even when a summary was attached. */
  readonly prebuilt?: {
    readonly text: string
    readonly rawTokens: number
    readonly hasTurnSummary?: boolean
  }
}

export interface CommitLod1FoldResult {
  readonly seq: SessionSeq
  readonly plan: FoldSpanPlan
  readonly source: LodFoldSource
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
  source: LodFoldSource,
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

/**
 * Fold surface indices [startIndex..endIndex] into one immutable LOD1 card.
 * The range is causally aligned by spans.planFoldSpan before rendering.
 */
export async function commitLod1Fold(options: CommitLod1FoldOptions): Promise<CommitLod1FoldResult> {
  const { session, startIndex, endIndex, configHash } = options

  return withActiveFoldLock(session, async () => {
    const baseline = await captureFoldBaseline(session, startIndex, endIndex)
    const { events, plan } = baseline

    // Phase 2 folds only currently-ordinary material. Existing ctxlod cards
    // are permanently read-only; higher-LOD promotion belongs to commitHigherLodFold.
    for (const nodeSeq of plan.sourceEventSeqs) {
      if (ownFoldSourceOf(events[nodeSeq]) !== undefined) {
        throw new FoldConflictError('range ' + String(startIndex) + '..' + String(endIndex) + ' contains an existing ctxlod fold node at seq ' + String(nodeSeq))
      }
      if (isSystemPromptNode(events[nodeSeq])) {
        throw new FoldConflictError('range ' + String(startIndex) + '..' + String(endIndex) + ' contains a system/message node at seq ' + String(nodeSeq))
      }
    }

    let text: string
    let rawTokens: number
    let hasTurnSummary: boolean
    if (options.prebuilt === undefined) {
      const card = renderLod1Card({ events, plan, configHash })
      text = card.text
      rawTokens = card.source.rawTokens
      hasTurnSummary = card.source.hasTurnSummary === true
    } else {
      if (typeof options.prebuilt.text !== 'string' || options.prebuilt.text.trim().length === 0) {
        throw new FoldConflictError('prebuilt LOD1 card text must be a non-empty string')
      }
      if (!finiteNonNegative(options.prebuilt.rawTokens)) {
        throw new FoldConflictError('prebuilt LOD1 rawTokens must be non-negative')
      }
      text = options.prebuilt.text
      rawTokens = options.prebuilt.rawTokens
      hasTurnSummary = options.prebuilt.hasTurnSummary === true
    }
    const source: LodFoldSource = {
      kind: 'ctxlod-lod1',
      form: 'notice',
      summary: 'ctxlod-lod1 frozen history seq ' + String(plan.coveredMinSeq) + '..' + String(plan.coveredMaxSeq)
        + ' (' + String(plan.nodeCount) + ' nodes)',
      schemaVersion: 1,
      configHash,
      coveredMinSeq: plan.coveredMinSeq,
      coveredMaxSeq: plan.coveredMaxSeq,
      sourceSpans: plan.sourceSpans.map(([start, end]) => [start, end] as [number, number]),
      rawTokens,
      cardTokens: estimateTokens(text),
      nodeCount: plan.nodeCount,
      ...(hasTurnSummary ? { hasTurnSummary: true } : {}),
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
    if (!spansEqual(artifactSpans, plan.sourceSpans)) {
      throw new FoldConflictError('higher-LOD artifact sourceSpans do not exactly cover the target range')
    }

    const requiredParentLevel = artifact.level - 1
    const actualParents: number[] = []
    let rawTokens = 0
    for (const nodeSeq of plan.sourceEventSeqs) {
      const event = events[nodeSeq]
      const own = ownFoldSourceOf(event)
      if (own !== undefined) {
        const level = lodLevelOfKind(own.kind)
        if (level !== requiredParentLevel) {
          throw new FoldConflictError('higher-LOD artifact level ' + String(artifact.level)
            + ' requires parent level ' + String(requiredParentLevel)
            + ', found ' + String(own.kind) + ' at seq ' + String(nodeSeq))
        }
        actualParents.push(Number(nodeSeq))
        rawTokens += own.rawTokens
        continue
      }
      if (isSystemPromptNode(event)) {
        throw new FoldConflictError('higher-LOD artifact range contains a system/message node at seq ' + String(nodeSeq))
      }
      throw new FoldConflictError('higher-LOD artifact may only replace frozen own folds; seq '
        + String(nodeSeq) + ' is not a ctxlod level ' + String(requiredParentLevel) + ' artifact')
    }
    if (!sameSortedNumbers(expectedParents, actualParents)) {
      throw new FoldConflictError('higher-LOD artifact parentFoldSeqs do not match the selected frozen folds')
    }

    const levelName = lodNameForLevel(artifact.level)
    const range = String(plan.coveredMinSeq) + '..' + String(plan.coveredMaxSeq)
    const source: LodFoldSource = {
      kind: lodKindForLevel(artifact.level),
      form: 'notice',
      summary: 'ctxlod-' + levelName + ' frozen history seq ' + range + ' (' + String(plan.nodeCount) + ' nodes)',
      schemaVersion: 1,
      configHash,
      coveredMinSeq: plan.coveredMinSeq,
      coveredMaxSeq: plan.coveredMaxSeq,
      sourceSpans: plan.sourceSpans.map(([start, end]) => [start, end] as [number, number]),
      parentFoldSeqs: actualParents,
      rawTokens,
      cardTokens: artifact.cardTokens,
      nodeCount: plan.nodeCount,
    }
    const appended = appendFrozenReplacement(session, baseline, artifact.text, source)
    return {
      seq: appended.seq,
      plan,
      source,
      text: artifact.text,
      message: appended.message,
      baselineNodeCount: baseline.baselineNodeCount,
      artifactId: artifact.id,
      parentFoldSeqs: actualParents,
    }
  })
}
