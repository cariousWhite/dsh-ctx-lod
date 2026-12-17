/** Canonical turn identity and natural turn order derived only from turn/start events. */
import type { SessionEvent } from '@deepseek-ai/dsh-session'
import { formatCardId } from './card-meta.js'

export type TurnCloseReason = 'end' | 'implicit' | 'open'
export interface CanonicalTurn {
  /** 1-based ordinal among all turn/start events in append order. */
  readonly ordinal: number
  readonly startSeq: number
  /** Inclusive. For an implicitly closed turn this is the seq before the next start. */
  readonly endSeq: number
  readonly closed: boolean
  readonly closeReason: TurnCloseReason
}

/** A later turn/start proves the previous turn can no longer receive events. */
export function indexTurns(events: readonly SessionEvent[]): CanonicalTurn[] {
  const turns: { ordinal: number; startSeq: number; endSeq: number; closed: boolean; closeReason: TurnCloseReason }[] = []
  let open: (typeof turns)[number] | undefined
  for (let idx = 0; idx < events.length; idx += 1) {
    const event = events[idx]
    if (event === undefined) continue
    const seq = Number(event.seq)
    if (event.type === 'turn/start') {
      if (open !== undefined) {
        open.endSeq = Math.max(open.startSeq, seq - 1)
        open.closed = true
        open.closeReason = 'implicit'
      }
      open = { ordinal: turns.length + 1, startSeq: seq, endSeq: seq, closed: false, closeReason: 'open' }
      turns.push(open)
      continue
    }
    if (event.type === 'turn/end' && open !== undefined) {
      open.endSeq = seq
      open.closed = true
      open.closeReason = 'end'
      open = undefined
    }
  }
  if (open !== undefined) {
    open.endSeq = Math.max(open.startSeq, events.length - 1)
  }
  return turns
}

export function turnOrdinalForStart(events: readonly SessionEvent[], startSeq: number): number | undefined {
  return indexTurns(events).find(turn => turn.startSeq === startSeq)?.ordinal
}

export function turnContainingSeq(events: readonly SessionEvent[], seq: number): CanonicalTurn | undefined {
  return indexTurns(events).find(turn => turn.startSeq <= seq && seq <= turn.endSeq)
}

export function turnOpenAt(events: readonly SessionEvent[], startSeq: number): boolean {
  const turn = indexTurns(events).find(item => item.startSeq === startSeq)
  return turn !== undefined && !turn.closed
}

/** Official L1 id is bound at birth to the natural ordinal of its turn/start. */
export function lod1CardIdForTurn(events: readonly SessionEvent[], turnStartSeq: number): string | undefined {
  const ordinal = turnOrdinalForStart(events, turnStartSeq)
  return ordinal === undefined ? undefined : formatCardId(1, ordinal)
}
