/**
 * Read-only Fork lineage discovery and lossless sidecar inheritance.
 *
 * A child inherits only raw events [0, inheritedEventCount). Parent sidecars
 * written after that cut (completed bricks, summaries, interim segments, or
 * higher-LOD artifacts) are copied only when their complete original coverage
 * lies strictly before the cut. Future parent records are never visible to
 * the child. All writes go through safeAppendLodRecord into the CHILD log.
 */

import type { Session, SessionEvent } from '@deepseek-ai/dsh-session'
import { pluginRecordOf } from '@deepseek-ai/dsh-session-store'
import { canonicalJson, safeAppendLodRecord, type AppendRecord } from './guard.js'
import { ARTIFACT_RECORD_TYPE } from './guard.js'
import {
  LOD1_BRICK_RECORD_TYPE,
  TURN_SEGMENT_RECORD_TYPE,
  TURN_SUMMARY_RECORD_TYPE,
  type LodArtifactRecord,
  type Lod1BrickRecord,
  type TurnSegmentRecord,
  type TurnSummaryRecord,
} from '../types.js'
import { parseLodArtifactRecord } from '../core/lod2.js'
import type { ArchiveFileScope } from '../core/card-meta.js'
import {
  parseLod1BrickRecord,
  parseTurnSegmentRecord,
  parseTurnSummaryRecord,
} from '../core/turn-summary.js'

/** Structural subset of the official persistence service; tests may omit it. */
export interface ForkPersistenceLike {
  list(): Promise<readonly { readonly header: Session['header'] }[]>
  open(id: Session['id'], access: 'read'): Promise<{
    read(offset?: number, length?: number): Promise<{ readonly events: readonly SessionEvent[] }>
    close(): Promise<void>
  }>
}

export interface ForkLookup {
  readonly resolveSession?: (id: string) => Session | undefined
  readonly listSessions?: () => readonly Session[]
  readonly getPersistence?: () => ForkPersistenceLike | undefined
}

export interface ForkPeer {
  readonly id: string
  readonly events: readonly SessionEvent[]
  /** Present only for a live peer; used to subscribe to in-flight work. */
  readonly session?: Session
}

export type InheritedLodRecord =
  | { readonly type: typeof LOD1_BRICK_RECORD_TYPE; readonly data: Lod1BrickRecord; readonly raw: unknown; readonly coverageEnd: number }
  | { readonly type: typeof TURN_SUMMARY_RECORD_TYPE; readonly data: TurnSummaryRecord; readonly raw: unknown; readonly coverageEnd: number }
  | { readonly type: typeof TURN_SEGMENT_RECORD_TYPE; readonly data: TurnSegmentRecord; readonly raw: unknown; readonly coverageEnd: number }
  | { readonly type: typeof ARTIFACT_RECORD_TYPE; readonly data: LodArtifactRecord; readonly raw: unknown; readonly coverageEnd: number }

function sameInheritedPrefix(
  child: readonly SessionEvent[],
  parent: readonly SessionEvent[],
  cut: number,
): boolean {
  if (cut <= 0 || child.length < cut || parent.length < cut) return false
  for (let seq = 0; seq < cut; seq += 1) {
    if (JSON.stringify(child[seq]) !== JSON.stringify(parent[seq])) return false
  }
  return true
}

function normalizedInheritedRecord(
  type: string,
  raw: unknown,
  scope?: ArchiveFileScope,
): InheritedLodRecord | undefined {
  switch (type) {
    case LOD1_BRICK_RECORD_TYPE: {
      const data = parseLod1BrickRecord(raw, scope)
      return data === undefined ? undefined : { type, data, raw, coverageEnd: data.turnEndSeq }
    }
    case TURN_SUMMARY_RECORD_TYPE: {
      const data = parseTurnSummaryRecord(raw)
      return data === undefined ? undefined : { type, data, raw, coverageEnd: data.turnEndSeq }
    }
    case TURN_SEGMENT_RECORD_TYPE: {
      const data = parseTurnSegmentRecord(raw, scope)
      return data === undefined
        ? undefined
        : {
            type,
            data,
            raw,
            coverageEnd: Math.max(data.coveredMaxSeq, data.boundarySeq, data.segmentEndSeq),
          }
    }
    case ARTIFACT_RECORD_TYPE: {
      const data = parseLodArtifactRecord(raw, scope)
      if (data === undefined || data.sourceSpans.length === 0) return undefined
      const coverageEnd = Math.max(
        ...data.sourceSpans.map(span => span[1]),
        ...data.parentFoldSeqs,
      )
      return { type, data, raw, coverageEnd }
    }
    default:
      return undefined
  }
}

function recordKey(record: Pick<InheritedLodRecord, 'type' | 'raw'>): string {
  return record.type + '|' + canonicalJson(record.raw)
}

/** True only for a fully validated ctxlod sidecar wholly before the future cut. */
export function inheritedRecordFromEvent(
  event: SessionEvent,
  cut: number,
  scope?: ArchiveFileScope,
): InheritedLodRecord | undefined {
  if (!Number.isSafeInteger(cut) || cut <= 0) return undefined
  const record = pluginRecordOf(event)
  if (record === undefined) return undefined
  const parsed = normalizedInheritedRecord(record.type, record.data, scope)
  // Strict: any coverage reaching the cut is future information and is dropped.
  return parsed === undefined || parsed.coverageEnd >= cut ? undefined : parsed
}

/**
 * Discover likely source Sessions for a seeded Fork. DSH stores parentSession
 * on side/subagent/rewind children but omits it on ordinary human forks, so
 * live peers and finally official persisted sessions are matched by exact
 * inherited-prefix bytes. Only earlier-created sessions are eligible.
 */
export async function discoverForkPeers(
  session: Session,
  childEvents: readonly SessionEvent[],
  lookup: ForkLookup = {},
): Promise<ForkPeer[]> {
  const cut = Number(session.inheritedEventCount ?? 0)
  if (session.header?.isSeeded !== true || !Number.isSafeInteger(cut) || cut <= 0) return []
  const childId = String(session.id)
  const created = Number(session.header?.createdAt ?? 0)
  const peers = new Map<string, ForkPeer>()
  const directId = session.header?.parentSession === undefined ? undefined : String(session.header.parentSession)
  const live = lookup.listSessions?.() ?? []
  const liveIds = [
    ...(directId === undefined ? [] : [directId]),
    ...live.map(item => String(item.id)),
  ]
  for (const id of [...new Set(liveIds)]) {
    if (id === childId || peers.has(id)) continue
    const candidate = lookup.resolveSession?.(id) ?? live.find(item => String(item.id) === id)
    if (candidate === undefined) continue
    const candidateCreated = Number(candidate.header?.createdAt ?? 0)
    if (created > 0 && candidateCreated > created) continue
    let candidateEvents: readonly SessionEvent[]
    try { candidateEvents = await candidate.readEvents() } catch { continue }
    if (!sameInheritedPrefix(childEvents, candidateEvents, cut)) continue
    peers.set(id, { id, events: candidateEvents, session: candidate })
  }
  if (peers.size > 0) return [...peers.values()]
  const persistence = lookup.getPersistence?.()
  if (persistence === undefined) return []
  let listed: readonly { readonly header: Session['header'] }[]
  try { listed = await persistence.list() } catch { return [] }
  for (const item of listed) {
    const id = String(item.header?.id ?? '')
    if (id.length === 0 || id === childId || peers.has(id)) continue
    const candidateCreated = Number(item.header?.createdAt ?? 0)
    if (created > 0 && candidateCreated > created) continue
    // Avoid reopening sessions that cannot contain the inherited prefix.
    const eventCount = Number((item as { eventCount?: unknown }).eventCount)
    if (Number.isFinite(eventCount) && eventCount > 0 && eventCount < cut) continue
    let handle: Awaited<ReturnType<ForkPersistenceLike['open']>> | undefined
    try {
      handle = await persistence.open(id as Session['id'], 'read')
      // Cheap anchor probe first: most historical sessions share neither the
      // first nor the event just before the cut. Only exact matches pay for
      // the full inherited-prefix read.
      const firstAnchor = await handle.read(0, 1)
      const first = firstAnchor.events[0]
      if (first === undefined || JSON.stringify(first) !== JSON.stringify(childEvents[0])) continue
      if (cut > 1) {
        const lastAnchor = await handle.read(cut - 1, 1)
        const last = lastAnchor.events[0]
        if (last === undefined || JSON.stringify(last) !== JSON.stringify(childEvents[cut - 1])) continue
      }
      const prefix = await handle.read(0, cut)
      const prefixEvents = prefix.events.slice(0, cut)
      if (prefixEvents.length < cut || !sameInheritedPrefix(childEvents, prefixEvents, cut)) continue
      const tail = await handle.read(cut)
      const tailEvents = tail.events.filter(event => Number(event.seq) >= cut)
      peers.set(id, { id, events: [...prefixEvents, ...tailEvents] })
    } catch {
      // Absent/migration-blocked/unreadable historical sessions degrade quietly.
    } finally {
      try { await handle?.close() } catch { /* read-handle close is best effort */ }
    }
  }
  return [...peers.values()]
}

/**
 * Append only missing inherited sidecars to the child. Exact canonical data
 * dedupe makes repeated prepare/restart safe. Returns the number appended.
 */
export async function inheritForkLodRecords(
  session: Session,
  childEvents: readonly SessionEvent[],
  peers: readonly ForkPeer[],
  appendRecord?: AppendRecord,
): Promise<number> {
  const cut = Number(session.inheritedEventCount ?? 0)
  if (cut <= 0) return 0
  const existing = new Set<string>()
  for (const event of childEvents) {
    const record = pluginRecordOf(event)
    if (record === undefined) continue
    const parsed = normalizedInheritedRecord(record.type, record.data, session.header?.cwd)
    if (parsed !== undefined) existing.add(recordKey(parsed))
  }
  const append = safeAppendLodRecord as unknown as (
    target: Session, type: InheritedLodRecord['type'], data: unknown, appender?: AppendRecord,
  ) => Promise<number>
  let appended = 0
  for (const peer of peers) {
    for (const event of peer.events) {
      const record = inheritedRecordFromEvent(event, cut, session.header?.cwd)
      if (record === undefined) continue
      const key = recordKey(record)
      if (existing.has(key)) continue
      await append(session, record.type, record.raw, appendRecord)
      existing.add(key)
      appended += 1
    }
  }
  return appended
}
