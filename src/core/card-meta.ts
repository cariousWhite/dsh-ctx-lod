/**
 * Stable short archive/media ids and deterministic session-wide media registry.
 * These helpers read only structured event metadata and raw content blocks;
 * they never parse card Markdown text.
 */

import type { SessionEvent } from '@deepseek-ai/dsh-session'
import { pluginRecordOf } from '@deepseek-ai/dsh-session-store'
import {
  lodLevelOfKind,
  type LodFileRef,
  type LodMediaRef,
  type LodSkillRef,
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
 * Highest ordinal already committed or reserved by a persisted sidecar for one
 * level. Reservations include LOD1 turn/segment bricks and pre-baked higher
 * artifacts, so ids stay unique across concurrent bakes, restart, and Fork.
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
    const record = pluginRecordOf(event)
    if (record !== undefined && isRecord(record.data)) note(record.data.cardId)
  }
  return max
}

export function nextCardId(events: readonly SessionEvent[], level: number): string {
  return formatCardId(level, maxCardOrdinal(events, level) + 1)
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

export function normalizeFileRefs(raw: unknown): LodFileRef[] {
  if (!Array.isArray(raw)) return []
  const result: LodFileRef[] = []
  const seen = new Set<string>()
  for (const item of raw) {
    if (!isRecord(item) || typeof item.seq !== 'number' || !Number.isSafeInteger(item.seq) || item.seq < 0) continue
    if (typeof item.path !== 'string' || item.path.trim().length === 0) continue
    const path = item.path.trim()
    if (seen.has(path)) continue
    seen.add(path)
    result.push({ seq: item.seq, path })
  }
  return result.sort((a, b) => a.seq - b.seq || (a.path < b.path ? -1 : a.path > b.path ? 1 : 0))
}
