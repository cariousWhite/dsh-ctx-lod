/**
 * Stable short archive/media ids and deterministic session-wide media registry.
 * These helpers read only structured event metadata and raw content blocks;
 * they never parse card Markdown text.
 */

import { tmpdir } from 'node:os'
import { posix } from 'node:path'
import type { SessionEvent } from '@deepseek-ai/dsh-session'
import { pluginRecordOf } from '@deepseek-ai/dsh-session-store'
import {
  LOD1_BRICK_RECORD_TYPE,
  isInterimSegmentSource,
  lodLevelOfKind,
  type LodFileRef,
  type LodMediaRef,
  type LodSkillRef,
  type LodOwnSource,
} from '../types.js'

const CARD_ID_PATTERN = /^[Ll]([1-9]\d*)-([1-9]\d*)$/
const MEDIA_ID_PATTERN = /^[Mm]-([1-9]\d*)$/

export interface ParsedCardId {
  readonly level: number
  readonly ordinal: number
}

export interface ParsedMediaId {
  readonly ordinal: number
}

export function parseCardId(raw: unknown): ParsedCardId | undefined {
  if (typeof raw !== 'string') return undefined
  const match = CARD_ID_PATTERN.exec(raw.trim())
  if (match === null) return undefined
  return { level: Number(match[1]), ordinal: Number(match[2]) }
}

export function normalizeCardId(raw: unknown): string | undefined {
  const parsed = parseCardId(raw)
  return parsed === undefined ? undefined : 'L' + String(parsed.level) + '-' + String(parsed.ordinal)
}

export function parseMediaId(raw: unknown): ParsedMediaId | undefined {
  if (typeof raw !== 'string') return undefined
  const match = MEDIA_ID_PATTERN.exec(raw.trim())
  if (match === null) return undefined
  return { ordinal: Number(match[1]) }
}

export function normalizeMediaId(raw: unknown): string | undefined {
  const parsed = parseMediaId(raw)
  return parsed === undefined ? undefined : 'M-' + String(parsed.ordinal)
}

export function formatCardId(level: number, ordinal: number): string {
  return 'L' + String(level) + '-' + String(ordinal)
}

export function formatMediaId(ordinal: number): string {
  return 'M-' + String(ordinal)
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

/**
 * Highest ordinal already committed to the model-visible surface for one
 * level. Only formal `ctxlod-lodN` replacement messages count. New L1 ids
 * are bound to natural turn ordinals at birth, and newly accepted L2+ artifacts
 * receive their id from the baker; this committed maximum remains the legacy
 * fallback and allocator for higher levels. Legacy logs keep their committed ids.
 */
export function maxCardOrdinal(events: readonly SessionEvent[], level: number): number {
  let max = 0
  const note = (candidate: unknown): void => {
    const parsed = parseCardId(candidate)
    if (parsed !== undefined && parsed.level === level && parsed.ordinal > max) max = parsed.ordinal
  }
  for (const event of events) {
    if (event === undefined) continue
    const data = event.data as unknown
    if (event.type === 'user/message' && isRecord(data) && isRecord(data.source)) {
      const kindLevel = lodLevelOfKind(data.source.kind)
      if (kindLevel !== undefined && kindLevel === level) note(data.source.cardId)
    }
  }
  return max
}

export function nextCardId(events: readonly SessionEvent[], level: number): string {
  return formatCardId(level, maxCardOrdinal(events, level) + 1)
}

export interface Lod1IdOccupant {
  readonly cardId: string
  readonly ordinal: number
  readonly source: 'surface-card' | 'brick'
  /** Owning turn start seq when derivable from the durable log. */
  readonly turnStartSeq?: number
}

interface TurnRange {
  readonly startSeq: number
  readonly endSeq: number
  readonly ordinal: number
}

function turnRangesOf(events: readonly SessionEvent[]): TurnRange[] {
  const ranges: { startSeq: number; endSeq: number; ordinal: number; closed: boolean }[] = []
  let open: (typeof ranges)[number] | undefined
  let maxSeq = -1
  for (let index = 0; index < events.length; index += 1) {
    const event = events[index]
    if (event === undefined) continue
    const seq = Number(event.seq)
    if (Number.isFinite(seq)) maxSeq = Math.max(maxSeq, seq)
    const type = event.type as string
    if (type === 'turn/start') {
      if (open !== undefined) {
        open.endSeq = Math.max(open.startSeq, Number.isFinite(seq) ? seq - 1 : index - 1)
        open.closed = true
      }
      const startSeq = Number.isFinite(seq) ? seq : index
      open = { startSeq, endSeq: startSeq, ordinal: ranges.length + 1, closed: false }
      ranges.push(open)
      continue
    }
    if (type === 'turn/end' && open !== undefined) {
      open.endSeq = Number.isFinite(seq) ? seq : index
      open.closed = true
      open = undefined
    }
  }
  if (open !== undefined) open.endSeq = Math.max(open.startSeq, maxSeq, events.length - 1)
  return ranges.map(({ startSeq, endSeq, ordinal }) => ({ startSeq, endSeq, ordinal }))
}

function ownerTurnOfSource(
  ranges: readonly TurnRange[],
  source: Record<string, unknown>,
): TurnRange | undefined {
  const spans = Array.isArray(source.sourceSpans) ? source.sourceSpans : []
  let min = typeof source.coveredMinSeq === 'number' ? source.coveredMinSeq : Number.POSITIVE_INFINITY
  let max = typeof source.coveredMaxSeq === 'number' ? source.coveredMaxSeq : Number.NEGATIVE_INFINITY
  for (const raw of spans) {
    if (!Array.isArray(raw) || raw.length < 2) continue
    const start = Number(raw[0])
    const end = Number(raw[1])
    if (Number.isFinite(start)) min = Math.min(min, start)
    if (Number.isFinite(end)) max = Math.max(max, end)
  }
  if (!Number.isFinite(min) || !Number.isFinite(max)) return undefined
  const containing = ranges.find(range => range.startSeq <= min && range.endSeq >= max)
  if (containing !== undefined) return containing
  // Old malformed logs may have spans that cross a fold seq; the turn that
  // contains the first covered raw node is still the best owner.
  return ranges.find(range => range.startSeq <= min && range.endSeq >= min)
    ?? ranges.find(range => range.startSeq <= max && range.endSeq >= max)
}

/**
 * Collect every L1-N id already claimed in this session, from both formally
 * committed `ctxlod-lod1` replacement cards and persisted per-turn brick
 * sidecars. Legacy logs may contain the same id twice for different turns;
 * callers keep both occupants so allocation can avoid and recall can prefer.
 */
export function collectLod1IdOccupants(events: readonly SessionEvent[]): Lod1IdOccupant[] {
  const ranges = turnRangesOf(events)
  const occupants: Lod1IdOccupant[] = []
  for (const event of events) {
    if (event === undefined) continue
    if (event.type === 'user/message') {
      const data = event.data as unknown
      if (isRecord(data) && isRecord(data.source)) {
        const source = data.source
        if (source.kind === 'ctxlod-lod1' && !isInterimSegmentSource(source as unknown as LodOwnSource)) {
          const cardId = normalizeCardId(source.cardId)
          const parsed = parseCardId(cardId)
          if (cardId !== undefined && parsed?.level === 1) {
            const owner = ownerTurnOfSource(ranges, source)
            occupants.push({
              cardId,
              ordinal: parsed.ordinal,
              source: 'surface-card',
              ...(owner === undefined ? {} : { turnStartSeq: owner.startSeq }),
            })
          }
        }
      }
    }
    const record = pluginRecordOf(event)
    const rawType = (event as { readonly type?: string }).type
    const rawData = (event as { readonly data?: unknown }).data
    const rawBrick = record?.type === LOD1_BRICK_RECORD_TYPE
      ? record.data
      : rawType === LOD1_BRICK_RECORD_TYPE && isRecord(rawData) ? rawData : undefined
    if (!isRecord(rawBrick)) continue
    const cardId = normalizeCardId(rawBrick.cardId)
    const parsed = parseCardId(cardId)
    if (cardId === undefined || parsed?.level !== 1) continue
    occupants.push({
      cardId,
      ordinal: parsed.ordinal,
      source: 'brick',
      ...(typeof rawBrick.turnStartSeq === 'number' && Number.isSafeInteger(rawBrick.turnStartSeq)
        ? { turnStartSeq: rawBrick.turnStartSeq }
        : {}),
    })
  }
  return occupants
}

/**
 * Allocate a globally unique L1 id for one turn. Fresh turns keep the natural
 * ordinal; an existing persisted same-turn id is preserved, and only a legacy
 * cross-turn collision moves this turn above every id owned by other turns.
 */
export function allocLod1CardId(
  events: readonly SessionEvent[],
  turnStartSeq: number,
  naturalOrdinal: number,
  occupants: readonly Lod1IdOccupant[] = collectLod1IdOccupants(events),
): string {
  const otherOrdinals = new Set<number>()
  const ownIds = new Set<string>()
  for (const occupant of occupants) {
    if (occupant.turnStartSeq === turnStartSeq) ownIds.add(occupant.cardId)
    else otherOrdinals.add(occupant.ordinal)
  }
  const naturalCardId = formatCardId(1, naturalOrdinal)
  if (!otherOrdinals.has(naturalOrdinal)) {
    if (ownIds.has(naturalCardId)) return naturalCardId
    // Preserve a legacy turn-bound id already persisted for this same turn
    // (even when its ordinal differs from the natural one), so repeated
    // reads/commits cannot drift away from the frozen card/brick.
    const stableOwn = [...ownIds]
      .map(cardId => ({ cardId, ordinal: parseCardId(cardId)?.ordinal ?? 0 }))
      .filter(candidate => !otherOrdinals.has(candidate.ordinal))
      .sort((a, b) => a.ordinal - b.ordinal)[0]
    return stableOwn?.cardId ?? naturalCardId
  }
  const reusable = [...ownIds]
    .map(cardId => ({ cardId, ordinal: parseCardId(cardId)?.ordinal ?? 0 }))
    .filter(candidate => !otherOrdinals.has(candidate.ordinal))
    .sort((a, b) => a.ordinal - b.ordinal)[0]
  if (reusable !== undefined) return reusable.cardId
  let maxOther = 0
  for (const ordinal of otherOrdinals) if (ordinal > maxOther) maxOther = ordinal
  return formatCardId(1, maxOther + 1)
}

export interface ImageAttachmentInfo {
  readonly attachmentId: string
  readonly mediaType?: string
  readonly bytes?: number
  readonly width?: number
  readonly height?: number
  readonly name?: string
}

export function imageAttachmentOf(block: unknown): ImageAttachmentInfo | undefined {
  if (!isRecord(block) || block.type !== 'image' || !isRecord(block.attachment)) return undefined
  const attachment = block.attachment
  if (typeof attachment.attachmentId !== 'string' || attachment.attachmentId.length === 0) return undefined
  return {
    attachmentId: attachment.attachmentId,
    ...(typeof attachment.mediaType === 'string' ? { mediaType: attachment.mediaType } : {}),
    ...(typeof attachment.bytes === 'number' ? { bytes: attachment.bytes } : {}),
    ...(typeof attachment.width === 'number' ? { width: attachment.width } : {}),
    ...(typeof attachment.height === 'number' ? { height: attachment.height } : {}),
    ...(typeof attachment.name === 'string' ? { name: attachment.name } : {}),
  }
}

/** Content-block arrays carried by one raw session event. */
export function imageBlocksOfEvent(event: SessionEvent | undefined): readonly unknown[] {
  if (event === undefined) return []
  const data = event.data as unknown
  if (!isRecord(data)) return []
  if (event.type === 'user/message') return Array.isArray(data.content) ? data.content : []
  if ((event.type as string) === 'tool/ptc-dispatch') return Array.isArray(data.content) ? data.content : []
  if (isRecord(data.message) && Array.isArray(data.message.content)) return data.message.content
  return []
}

export interface MediaRegistry {
  readonly refs: readonly LodMediaRef[]
  readonly byAttachment: ReadonlyMap<string, LodMediaRef>
  readonly byMediaId: ReadonlyMap<string, LodMediaRef>
}

/**
 * Assign M-1, M-2, ... by first raw-session appearance (attachmentId deduped).
 * Pure function of the append-only log, therefore identical after restart and
 * on every fork that inherited the same prefix.
 */
export function buildMediaRegistry(events: readonly SessionEvent[]): MediaRegistry {
  const sorted = events
    .map((event, index) => ({ event, index }))
    .filter((item): item is { event: SessionEvent; index: number } => item.event !== undefined)
    .sort((a, b) => Number(a.event.seq) - Number(b.event.seq) || a.index - b.index)
  const seen = new Set<string>()
  const refs: LodMediaRef[] = []
  for (const { event } of sorted) {
    for (const block of imageBlocksOfEvent(event)) {
      const info = imageAttachmentOf(block)
      if (info === undefined || seen.has(info.attachmentId)) continue
      seen.add(info.attachmentId)
      const ref: LodMediaRef = {
        mediaId: formatMediaId(refs.length + 1),
        seq: Number(event.seq),
        attachmentId: info.attachmentId,
        ...(info.mediaType === undefined ? {} : { mime: info.mediaType }),
      }
      refs.push(ref)
    }
  }
  return {
    refs,
    byAttachment: new Map(refs.map(ref => [ref.attachmentId, ref])),
    byMediaId: new Map(refs.map(ref => [ref.mediaId, ref])),
  }
}

export function inlineMediaPlaceholder(mediaId: string): string {
  return '（附图片 [' + mediaId + ']）'
}

export function normalizeMediaRefs(raw: unknown): LodMediaRef[] {
  if (!Array.isArray(raw)) return []
  const result: LodMediaRef[] = []
  const seen = new Set<string>()
  for (const item of raw) {
    if (!isRecord(item)) continue
    const mediaId = normalizeMediaId(item.mediaId)
    if (mediaId === undefined || seen.has(mediaId)) continue
    if (typeof item.seq !== 'number' || !Number.isSafeInteger(item.seq) || item.seq < 0) continue
    if (typeof item.attachmentId !== 'string' || item.attachmentId.length === 0) continue
    seen.add(mediaId)
    result.push({
      mediaId,
      seq: item.seq,
      attachmentId: item.attachmentId,
      ...(typeof item.mime === 'string' && item.mime.length > 0 ? { mime: item.mime } : {}),
    })
  }
  return result.sort((a, b) => Number(a.mediaId.slice(2)) - Number(b.mediaId.slice(2)))
}

export function normalizeSkillRefs(raw: unknown): LodSkillRef[] {
  if (!Array.isArray(raw)) return []
  const result: LodSkillRef[] = []
  const seen = new Set<string>()
  for (const item of raw) {
    if (!isRecord(item) || typeof item.seq !== 'number' || !Number.isSafeInteger(item.seq) || item.seq < 0) continue
    if (typeof item.name !== 'string' || item.name.trim().length === 0) continue
    const name = item.name.trim()
    if (seen.has(name)) continue
    seen.add(name)
    result.push({ seq: item.seq, name })
  }
  return result.sort((a, b) => a.seq - b.seq || (a.name < b.name ? -1 : a.name > b.name ? 1 : 0))
}

/** Session/workspace context used to canonicalize archive file references. */
export interface ArchiveFileOptions {
  /** Canonical session working directory (normally the repository root). */
  readonly cwd?: string
  /** Alternate explicit repository root; takes precedence over `cwd`. */
  readonly workspaceRoot?: string
  /** Additional temporary directory roots (defaults cover OS temp locations). */
  readonly tempRoots?: readonly string[]
}

export type ArchiveFileScope = string | ArchiveFileOptions

function archiveScopeOf(scope?: ArchiveFileScope): ArchiveFileOptions {
  return typeof scope === 'string' ? { cwd: scope } : scope ?? {}
}

function normalizeSlashPath(raw: string): string {
  let value = raw.trim()
  if (value.length >= 2
    && ((value.startsWith('"') && value.endsWith('"'))
      || (value.startsWith("'") && value.endsWith("'")))) {
    value = value.slice(1, -1).trim()
  }
  if (value.length === 0) return ''
  value = value.replace(/\\/g, '/')
  // posix.normalize collapses a leading double slash, but that prefix is the
  // UNC server marker on Windows. Normalize the remainder and restore it.
  const unc = value.startsWith('//')
  let normalized = posix.normalize(unc ? value.slice(2) : value)
  if (normalized === '.') return ''
  if (unc) normalized = '//' + normalized.replace(/^\/+/, '')
  if (normalized.length > 1 && normalized.endsWith('/') && !/^[A-Za-z]:\/$/.test(normalized)) {
    normalized = normalized.slice(0, -1)
  }
  return normalized
}

function isCaseInsensitiveArchivePath(...paths: readonly string[]): boolean {
  return paths.some(path => /^[A-Za-z]:\//.test(path) || path.startsWith('//'))
}

function pathStartsWithRoot(path: string, root: string): boolean {
  if (isCaseInsensitiveArchivePath(path, root)) {
    const lowerPath = path.toLowerCase()
    const lowerRoot = root.toLowerCase()
    return lowerPath === lowerRoot
      || (lowerRoot.endsWith('/') ? lowerPath.startsWith(lowerRoot) : lowerPath.startsWith(lowerRoot + '/'))
  }
  return path === root
    || (root.endsWith('/') ? path.startsWith(root) : path.startsWith(root + '/'))
}

/**
 * Canonical archive path: trim quotes, use `/`, collapse `.`/`..`, strip the
 * session cwd (or explicit workspace root), and return `undefined` for an
 * empty/root-only path. Absolute paths outside the workspace are preserved.
 */
export function normalizeArchiveFilePath(raw: string, scope?: ArchiveFileScope): string | undefined {
  if (typeof raw !== 'string' || raw.trim().length === 0) return undefined
  let path = normalizeSlashPath(raw)
  if (path.length === 0) return undefined
  const options = archiveScopeOf(scope)
  const rootRaw = options.workspaceRoot ?? options.cwd ?? process.cwd()
  const root = typeof rootRaw === 'string' ? normalizeSlashPath(rootRaw) : ''
  if (root.length > 0 && pathStartsWithRoot(path, root)) {
    if (path === root) return undefined
    path = path.slice(root.endsWith('/') ? root.length : root.length + 1)
  }
  return path.length === 0 || path === '.' ? undefined : path
}

function isWithinArchiveRoot(path: string, rootRaw: string): boolean {
  const root = normalizeSlashPath(rootRaw)
  return root.length > 0 && pathStartsWithRoot(path, root)
}

/**
 * True for ephemeral artifacts that must never enter the durable archive
 * index: `tmp-`/`temp-` basenames, `.tmp`/`.bak` extensions, OS temp roots
 * (`%TEMP%`, `AppData/Local/Temp`, `/tmp`, ...), and explicit `tempRoots`.
 */
export function isTemporaryArchiveFilePath(path: string, scope?: ArchiveFileScope): boolean {
  const normalized = normalizeSlashPath(path)
  if (normalized.length === 0) return true
  const base = normalized.slice(normalized.lastIndexOf('/') + 1).toLowerCase()
  if (base.startsWith('tmp-') || base.startsWith('temp-')) return true
  if (base.endsWith('.tmp') || base.endsWith('.bak')) return true
  const lower = normalized.toLowerCase()
  if (lower.startsWith('/tmp/') || lower.startsWith('/var/tmp/')
    || lower.startsWith('/private/tmp/') || lower.startsWith('/private/var/tmp/')) return true
  if (lower.startsWith('tmp/') || lower.startsWith('temp/')) return true
  if (lower.startsWith('%temp%/') || lower.startsWith('%tmp%/')) return true
  if (/^[a-z]:\/users\/[^/]+\/appdata\/local\/temp(?:\/|$)/.test(lower)) return true
  if (/^[a-z]:\/temp(?:\/|$)/.test(lower)) return true
  if (/(?:^|\/)appdata\/local\/temp(?:\/|$)/.test(lower)) return true
  const options = archiveScopeOf(scope)
  const roots = [
    tmpdir(),
    process.env.TEMP,
    process.env.TMP,
    ...(options.tempRoots ?? []),
  ]
  for (const root of roots) {
    if (typeof root === 'string' && root.trim().length > 0 && isWithinArchiveRoot(normalized, root)) {
      return true
    }
  }
  return false
}

/**
 * Archive index priority tiers: production source, core docs/templates/config,
 * tests, then everything else. Lower is retained first at the cap.
 */
export function archiveFilePriority(path: string): number {
  const normalized = normalizeSlashPath(path).toLowerCase()
  if (normalized === 'src' || normalized.startsWith('src/')) return 0
  if (normalized === 'templates' || normalized.startsWith('templates/')) return 1
  if (normalized === 'docs' || normalized.startsWith('docs/')) return 1
  if (normalized === 'readme.md' || normalized === 'spec.md') return 1
  if (!normalized.includes('/') && /\.(?:md|json|ya?ml|toml)$/.test(normalized)) return 1
  if (normalized === 'test' || normalized.startsWith('test/')) return 2
  if (/(?:^|\/)[^/]+\.(?:test|spec)\.[^/]+$/.test(normalized)) return 2
  return 3
}

/** Deterministic ordering: priority tier, lower-case path, exact path, seq. */
export function sortArchiveFileRefs<T extends { readonly seq: number; readonly path: string }>(
  files: readonly T[],
): T[] {
  return [...files].sort((a, b) => {
    const tier = archiveFilePriority(a.path) - archiveFilePriority(b.path)
    if (tier !== 0) return tier
    const lowerA = a.path.toLowerCase()
    const lowerB = b.path.toLowerCase()
    if (lowerA !== lowerB) return lowerA < lowerB ? -1 : 1
    if (a.path !== b.path) return a.path < b.path ? -1 : 1
    return a.seq - b.seq
  })
}

export function normalizeFileRefs(raw: unknown, scope?: ArchiveFileScope): LodFileRef[] {
  if (!Array.isArray(raw)) return []
  const options = archiveScopeOf(scope)
  const rootRaw = options.workspaceRoot ?? options.cwd ?? process.cwd()
  const caseInsensitiveScope = typeof rootRaw === 'string'
    && isCaseInsensitiveArchivePath(normalizeSlashPath(rootRaw))
  const byPath = new Map<string, LodFileRef>()
  for (const item of raw) {
    if (!isRecord(item) || typeof item.seq !== 'number' || !Number.isSafeInteger(item.seq) || item.seq < 0) continue
    if (typeof item.path !== 'string' || item.path.trim().length === 0) continue
    const path = normalizeArchiveFilePath(item.path, scope)
    if (path === undefined || isTemporaryArchiveFilePath(path, scope)) continue
    const key = caseInsensitiveScope || isCaseInsensitiveArchivePath(path) ? path.toLowerCase() : path
    const existing = byPath.get(key)
    if (existing === undefined || item.seq < existing.seq) byPath.set(key, { seq: item.seq, path })
  }
  return sortArchiveFileRefs([...byPath.values()])
}
