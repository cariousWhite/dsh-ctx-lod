/**
 * Atomic Phase 2 commit: render one deterministic LOD1 card, then append one
 * user/message replace event carrying the frozen text and all source metadata.
 * Active-fold mutex + node snapshot optimistic check prevent concurrent overlap.
 */

import { randomUUID } from 'node:crypto'
import type { Session, SessionEvent, SessionSeq } from '@deepseek-ai/dsh-session'
import type { UserMessage } from '@deepseek-ai/dsh-llm'
import type { LodFoldSource } from '../types.js'
import { renderLod1Card } from '../core/lod1.js'
import { ownFoldSourceOf, planFoldSpan, type FoldSpanPlan } from '../core/spans.js'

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
}

export interface CommitLod1FoldResult {
  readonly seq: SessionSeq
  readonly plan: FoldSpanPlan
  readonly source: LodFoldSource
  readonly text: string
  readonly message: UserMessage
  readonly baselineNodeCount: number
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

/**
 * Fold surface indices [startIndex..endIndex] into one immutable LOD1 card.
 * The range is causally aligned by spans.planFoldSpan before rendering.
 */
export async function commitLod1Fold(options: CommitLod1FoldOptions): Promise<CommitLod1FoldResult> {
  const { session, startIndex, endIndex, configHash } = options

  return withActiveFoldLock(session, async () => {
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

    // Phase 2 only folds currently-ordinary material. Existing ctxlod cards are
    // permanently read-only; LOD2 promotion belongs to Phase 3 and must absorb
    // their frozen source metadata rather than re-rendering LOD1.
    for (const nodeSeq of plan.sourceEventSeqs) {
      if (ownFoldSourceOf(events[nodeSeq]) !== undefined) {
        throw new FoldConflictError('range ' + String(startIndex) + '..' + String(endIndex) + ' contains an existing ctxlod fold node at seq ' + String(nodeSeq))
      }
      if (isSystemPromptNode(events[nodeSeq])) {
        throw new FoldConflictError('range ' + String(startIndex) + '..' + String(endIndex) + ' contains a system/message node at seq ' + String(nodeSeq))
      }
    }

    const card = renderLod1Card({ events, plan, configHash })
    // Nothing between this optimistic check and the synchronous append may await.
    const currentNodes = [...session.surface.nodes].map(Number)
    if (currentNodes.length !== baselineNodeCount || !nodesEqual(currentNodes, baselineNodes)) {
      throw new FoldConflictError('surface changed while preparing fold: baseline ' + String(baselineNodeCount) + ' nodes, now ' + String(currentNodes.length) + ' nodes')
    }
    if (Number(session.seq) !== events.length) {
      throw new FoldConflictError('log changed while preparing fold: snapshot ' + String(events.length) + ' events, now ' + String(session.seq))
    }

    const message: UserMessage = {
      id: randomUUID() as UserMessage['id'],
      role: 'user',
      content: [{ type: 'text', text: card.text }],
      source: card.source,
    }
    // Causal alignment can widen the requested indices; the host replace range
    // must shadow exactly the expanded surface slice whose nodes we cite.
    const startSeq = baselineNodes[plan.startIndex] as SessionSeq
    const endSeq = baselineNodes[plan.endIndex] as SessionSeq
    const appended = session.append('user/message', message, {
      surfaceOp: { op: 'replace', startSeq, endSeq },
      sourceEventSeqs: plan.sourceEventSeqs.map(seq => Number(seq)) as SessionSeq[],
    })
    return {
      seq: appended.seq,
      plan,
      source: card.source,
      text: card.text,
      message,
      baselineNodeCount,
    }
  })
}
