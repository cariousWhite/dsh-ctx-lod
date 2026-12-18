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

interface EffectiveSection {
  readonly name: string
  readonly order: number
  readonly text: string
}

interface StructuredInput {
  readonly sections: readonly unknown[]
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
      continue
    }
    if (raw.state !== 'active' || !Number.isFinite(raw.order)) return undefined
    if (typeof raw.contentIndex !== 'number' || !Number.isSafeInteger(raw.contentIndex) || raw.contentIndex < 0) return undefined
    const block = message.content[raw.contentIndex] as unknown
    if (!isRecord(block) || block.type !== 'text' || typeof block.text !== 'string') return undefined
    if (raw.noticeIndex !== undefined && !Array.isArray(raw.noticeIndex)) return undefined
  }
  return { sections: source.sections }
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
export function mergeSystemMessages(messages: readonly SystemMessage[]): SystemMessage {
  if (messages.length === 0) throw new RangeError('mergeSystemMessages requires at least one message')
  if (messages.some(message => !canonicalMessage(message))) return fallbackMessage(messages)
  const effective = new Map<string, EffectiveSection>()
  for (const message of messages) {
    const source = message.source as unknown as StructuredInput
    for (const raw of source.sections) {
      const section = raw as Record<string, unknown>
      const name = section.name as string
      if (section.state === 'retired') {
        effective.delete(name)
        continue
      }
      const block = message.content[section.contentIndex as number] as { readonly text: string }
      effective.set(name, { name, order: section.order as number, text: block.text })
    }
  }
  const sections = [...effective.values()].sort((a, b) => a.order - b.order || compareText(a.name, b.name))
  const content = sections.map(section => ({ type: 'text' as const, text: section.text }))
  return {
    id: randomUUID() as SystemMessage['id'],
    role: 'system',
    content,
    source: {
      kind: 'system-prompt',
      sections: sections.map((section, contentIndex) => ({
        name: section.name,
        order: section.order,
        state: 'active' as const,
        contentIndex,
      })),
    },
  }
}
