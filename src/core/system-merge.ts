/**
 * Deterministic, admission-compatible merge of system messages that collide
 * during higher-LOD gravity compaction.
 *
 * Structured DSH `system-prompt` deltas are folded by section name (newer wins),
 * notices are dropped, and the canonical sections are emitted in prompt order.
 * Legacy/reset/complete/unstructured inputs never guess at semantics: their
 * blocks are concatenated in order and the replacement carries an empty delta,
 * leaving DSH's committed section projection unchanged.
 */

import { randomUUID } from 'node:crypto'
import type { SystemMessage } from '@deepseek-ai/dsh-llm'

interface EffectiveActive {
  readonly kind: 'active'
  readonly name: string
  readonly order: number
  readonly text: string
}

interface EffectiveRetired {
  readonly kind: 'retired'
  readonly name: string
  readonly notices: readonly string[]
}

type EffectiveSection = EffectiveActive | EffectiveRetired

interface StructuredInput {
  readonly sections: readonly unknown[]
}

export interface MergeSystemMessagesOptions {
  /**
   * System messages appended after the merged group in the complete session
   * log. Any section they touch (or replace wholesale via reset/complete) must
   * not be written back to the host projection by the newer merged event.
   */
  readonly laterMessages?: readonly SystemMessage[]
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

/** Only plain incremental section updates are safely canonicalizable without
 * knowing unrelated system messages outside this merge group. */
function structuredInput(message: SystemMessage): StructuredInput | undefined {
  const source = message.source as unknown
  if (!isRecord(source) || source.kind !== 'system-prompt') return undefined
  if (source.reset === true || source.complete === true) return undefined
  if (!Array.isArray(source.sections) || !Array.isArray(message.content)) return undefined
  const names = new Set<string>()
  for (const raw of source.sections) {
    if (!isRecord(raw) || typeof raw.name !== 'string' || raw.name.length === 0) return undefined
    if (names.has(raw.name)) return undefined
    names.add(raw.name)
    if (raw.state === 'retired') {
      if ('contentIndex' in raw && raw.contentIndex !== undefined) return undefined
      if (raw.noticeIndex !== undefined && !validNoticeIndexes(message, raw.noticeIndex)) return undefined
      continue
    }
    if (raw.state !== 'active' || !Number.isFinite(raw.order)) return undefined
    if (typeof raw.contentIndex !== 'number' || !Number.isSafeInteger(raw.contentIndex) || raw.contentIndex < 0) return undefined
    const block = message.content[raw.contentIndex] as unknown
    if (!isRecord(block) || block.type !== 'text' || typeof block.text !== 'string') return undefined
    if (raw.noticeIndex !== undefined && !validNoticeIndexes(message, raw.noticeIndex)) return undefined
  }
  return { sections: source.sections }
}

function validNoticeIndexes(message: SystemMessage, raw: unknown): raw is readonly number[] {
  if (!Array.isArray(raw)) return false
  for (const index of raw) {
    if (typeof index !== 'number' || !Number.isSafeInteger(index) || index < 0) return false
    const block = message.content[index] as unknown
    if (!isRecord(block) || block.type !== 'text' || typeof block.text !== 'string') return false
  }
  return true
}

function canonicalMessage(message: SystemMessage): boolean {
  const source = message.source as unknown
  return isRecord(source) && source.kind === 'system-prompt' && structuredInput(message) !== undefined
}

function compareText(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0
}

function fallbackMessage(messages: readonly SystemMessage[]): SystemMessage {
  const content = messages.flatMap(message => message.content.map(block => {
    if (block.type === 'text') return { type: 'text' as const, text: block.text }
    return { type: 'text' as const, text: JSON.stringify(block) }
  }))
  return {
    id: randomUUID() as SystemMessage['id'],
    role: 'system',
    content,
    source: { kind: 'system-prompt', sections: [] },
  }
}

/**
 * Merge system messages in surface order. The rightmost contribution for each
 * section wins; sections are emitted by ascending order, then code-unit name.
 * The replacement is an ordinary delta (never reset) so DSH's log projection
 * and concurrent prompts outside this group are preserved byte-for-byte.
 */
export function mergeSystemMessages(
  messages: readonly SystemMessage[],
  options: MergeSystemMessagesOptions = {},
): SystemMessage {
  if (messages.length === 0) throw new RangeError('mergeSystemMessages requires at least one message')
  if (messages.some(message => !canonicalMessage(message))) return fallbackMessage(messages)
  const effective = new Map<string, EffectiveSection>()
  const activeInGroup = new Set<string>()
  for (const message of messages) {
    const source = message.source as unknown as StructuredInput
    for (const raw of source.sections) {
      const section = raw as Record<string, unknown>
      const name = section.name as string
      if (section.state === 'retired') {
        if (activeInGroup.has(name)) {
          effective.delete(name)
        } else {
          const noticeIndexes = section.noticeIndex as readonly number[] | undefined
          const notices = (noticeIndexes ?? []).map(index =>
            (message.content[index] as unknown as { readonly text: string }).text)
          effective.set(name, { kind: 'retired', name, notices })
        }
        continue
      }
      const block = message.content[section.contentIndex as number] as { readonly text: string }
      activeInGroup.add(name)
      effective.set(name, { kind: 'active', name, order: section.order as number, text: block.text })
    }
  }
  const superseded = collectLaterSupersession(options.laterMessages ?? [])
  const remaining = [...effective.values()].filter(section =>
    !superseded.all && !superseded.names.has(section.name))
  const active = remaining
    .filter((section): section is EffectiveActive => section.kind === 'active')
    .sort((a, b) => a.order - b.order || compareText(a.name, b.name))
  const retired = remaining
    .filter((section): section is EffectiveRetired => section.kind === 'retired')
    .sort((a, b) => compareText(a.name, b.name))
  const content: { type: 'text'; text: string }[] = []
  type OutputSection =
    | { readonly name: string; readonly order: number; readonly state: 'active'; readonly contentIndex: number }
    | { readonly name: string; readonly state: 'retired'; readonly noticeIndex?: readonly number[] }
  const sections: OutputSection[] = []
  for (const section of active) {
    const contentIndex = content.length
    content.push({ type: 'text', text: section.text })
    sections.push({ name: section.name, order: section.order, state: 'active', contentIndex })
  }
  for (const section of retired) {
    const noticeIndex: number[] = []
    for (const notice of section.notices) {
      noticeIndex.push(content.length)
      content.push({ type: 'text', text: notice })
    }
    sections.push(noticeIndex.length === 0
      ? { name: section.name, state: 'retired' }
      : { name: section.name, state: 'retired', noticeIndex })
  }
  return {
    id: randomUUID() as SystemMessage['id'],
    role: 'system',
    content,
    source: {
      kind: 'system-prompt',
      sections,
    },
  }
}

function collectLaterSupersession(messages: readonly SystemMessage[]): {
  readonly all: boolean
  readonly names: ReadonlySet<string>
} {
  const names = new Set<string>()
  for (const message of messages) {
    const source = message.source as unknown
    if (!isRecord(source) || source.kind !== 'system-prompt') return { all: true, names }
    if (source.reset === true || source.complete === true) return { all: true, names }
    if (!Array.isArray(source.sections)) return { all: true, names }
    for (const raw of source.sections) {
      if (!isRecord(raw) || typeof raw.name !== 'string') return { all: true, names }
      names.add(raw.name)
    }
  }
  return { all: false, names }
}
