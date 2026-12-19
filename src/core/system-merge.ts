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

interface StructuredScan {
  readonly sections: readonly unknown[]
  readonly touched: ReadonlySet<string>
  readonly activeNames: ReadonlySet<string>
  readonly retiredNames: ReadonlySet<string>
}

export interface SequencedSystemMessage {
  readonly seq: number
  readonly message: SystemMessage
}

export interface MergeSystemMessagesOptions {
  /**
   * System messages appended after the merged group in the complete session
   * log. Any section they touch (or replace wholesale via reset/complete) must
   * not be written back to the host projection by the newer merged event.
   */
  readonly laterMessages?: readonly SystemMessage[]
  /** True when a surviving system message exists left of this merge group. */
  readonly hasEarlierSystemMessages?: boolean
  /** Event seqs parallel to `messages`, used to avoid overwriting newer deltas. */
  readonly sourceSeqs?: readonly number[]
  /**
   * Every system/message outside the merge group with its log seq. Host
   * projection is append-only, so any non-group delta newer than a section's
   * own source seq must suppress writing that section at the new merged seq.
   */
  readonly externalMessages?: readonly SequencedSystemMessage[]
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

/**
 * Validate the section metadata and optionally require every content block to
 * be referenced. Host section projection only consumes the referenced blocks;
 * internal merging additionally needs all blocks indexed so a later merge can
 * safely canonicalize the message.
 */
function scanStructuredSections(
  message: SystemMessage,
  requireAllBlocksReferenced: boolean,
): StructuredScan | undefined {
  const source = message.source as unknown
  if (!isRecord(source) || source.kind !== 'system-prompt') return undefined
  if (source.reset === true || source.complete === true) return undefined
  if (!Array.isArray(source.sections) || !Array.isArray(message.content)) return undefined
  for (const block of message.content) {
    if (!isRecord(block) || block.type !== 'text' || typeof block.text !== 'string') return undefined
  }
  const names = new Set<string>()
  const touched = new Set<string>()
  const activeNames = new Set<string>()
  const retiredNames = new Set<string>()
  const referenced = new Set<number>()
  for (const raw of source.sections) {
    if (!isRecord(raw) || typeof raw.name !== 'string' || raw.name.length === 0) return undefined
    if (names.has(raw.name)) return undefined
    names.add(raw.name)
    touched.add(raw.name)
    if (raw.state === 'retired') {
      if ('contentIndex' in raw && raw.contentIndex !== undefined) return undefined
      retiredNames.add(raw.name)
      if (raw.noticeIndex !== undefined) {
        if (!validNoticeIndexes(message, raw.noticeIndex)) return undefined
        for (const index of raw.noticeIndex) referenced.add(index)
      }
      continue
    }
    if (raw.state !== 'active' || !Number.isFinite(raw.order)) return undefined
    if (typeof raw.contentIndex !== 'number' || !Number.isSafeInteger(raw.contentIndex) || raw.contentIndex < 0) return undefined
    const block = message.content[raw.contentIndex] as unknown
    if (!isRecord(block) || block.type !== 'text' || typeof block.text !== 'string') return undefined
    activeNames.add(raw.name)
    referenced.add(raw.contentIndex)
    if (raw.noticeIndex !== undefined) {
      if (!validNoticeIndexes(message, raw.noticeIndex)) return undefined
      for (const index of raw.noticeIndex) referenced.add(index)
    }
  }
  if (requireAllBlocksReferenced) {
    // Unindexed blocks are invisible to section folding. Treat such messages
    // as opaque internally so a subsequent merge concatenates them instead of
    // silently losing their content.
    for (let index = 0; index < message.content.length; index += 1) {
      if (!referenced.has(index)) return undefined
    }
  }
  return { sections: source.sections, touched, activeNames, retiredNames }
}

/** Only plain incremental section updates are safely canonicalizable without
 * knowing unrelated system messages outside this merge group. */
function structuredInput(message: SystemMessage): StructuredScan | undefined {
  const scan = scanStructuredSections(message, true)
  return scan === undefined ? undefined : scan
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
  const sourceSeqByName = new Map<string, number>()
  for (let messageIndex = 0; messageIndex < messages.length; messageIndex += 1) {
    const message = messages[messageIndex] as SystemMessage
    const sourceSeq = options.sourceSeqs?.[messageIndex]
    const source = message.source as unknown as { readonly sections: readonly unknown[] }
    for (const raw of source.sections) {
      const section = raw as Record<string, unknown>
      const name = section.name as string
      if (section.state === 'retired') {
        if (activeInGroup.has(name) && options.hasEarlierSystemMessages !== true) {
          effective.delete(name)
          sourceSeqByName.delete(name)
        } else {
          const noticeIndexes = section.noticeIndex as readonly number[] | undefined
          const notices = (noticeIndexes ?? []).map(index =>
            (message.content[index] as unknown as { readonly text: string }).text)
          effective.set(name, { kind: 'retired', name, notices })
          if (sourceSeq !== undefined) sourceSeqByName.set(name, sourceSeq)
          else sourceSeqByName.delete(name)
        }
        continue
      }
      const block = message.content[section.contentIndex as number] as { readonly text: string }
      activeInGroup.add(name)
      effective.set(name, { kind: 'active', name, order: section.order as number, text: block.text })
      if (sourceSeq !== undefined) sourceSeqByName.set(name, sourceSeq)
      else sourceSeqByName.delete(name)
    }
  }
  const later = inspectLaterMessages(options.laterMessages ?? [])
  let contentSupersededNames: ReadonlySet<string> = new Set<string>()
  let sourceSupersededNames: ReadonlySet<string> = new Set<string>()
  let suppressAllSourceSections = false
  if (options.externalMessages !== undefined) {
    const sourceSeqs = (options.sourceSeqs ?? [...sourceSeqByName.values()])
      .filter(seq => Number.isFinite(seq))
    const minSourceSeq = sourceSeqs.length === 0 ? Number.NEGATIVE_INFINITY : Math.min(...sourceSeqs)
    const externalNames = new Set<string>()
    for (const item of options.externalMessages) {
      const inspected = inspectIncrementalSystemMessage(item.message)
      if (inspected === undefined) {
        // A wholesale reset/complete/opaque write only threatens this group
        // when it is newer than every group source snapshot. Earlier history
        // is already represented by the group's own states and must not cause
        // permanent suppression (R3-M1).
        if (item.seq > minSourceSeq) {
          suppressAllSourceSections = true
          break
        }
        continue
      }
      for (const name of inspected.touched) {
        const sourceSeq = sourceSeqByName.get(name)
        if (sourceSeq === undefined || item.seq > sourceSeq) externalNames.add(name)
      }
    }
    sourceSupersededNames = externalNames
    // Model-visible content may only drop an old section for a confirmed,
    // valid right-side update or retirement. Reset/complete/opaque later
    // messages preserve all merged content and only suppress host write-back.
    if (!later.unsafe) {
      contentSupersededNames = new Set([...later.activeNames, ...later.retiredNames])
    }
  } else if (later.unsafe) {
    suppressAllSourceSections = true
  } else {
    sourceSupersededNames = later.touched
    contentSupersededNames = new Set([...later.activeNames, ...later.retiredNames])
  }
  const remaining = [...effective.values()].filter(section => !contentSupersededNames.has(section.name))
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
    if (!suppressAllSourceSections && !sourceSupersededNames.has(section.name)) {
      sections.push({ name: section.name, order: section.order, state: 'active', contentIndex })
    }
  }
  for (const section of retired) {
    const noticeIndex: number[] = []
    for (const notice of section.notices) {
      noticeIndex.push(content.length)
      content.push({ type: 'text', text: notice })
    }
    if (!suppressAllSourceSections && !sourceSupersededNames.has(section.name)) {
      sections.push(noticeIndex.length === 0
        ? { name: section.name, state: 'retired' }
        : { name: section.name, state: 'retired', noticeIndex })
    }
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

function inspectIncrementalSystemMessage(message: SystemMessage): IncrementalInspection | undefined {
  const scan = scanStructuredSections(message, false)
  return scan === undefined
    ? undefined
    : { touched: scan.touched, activeNames: scan.activeNames, retiredNames: scan.retiredNames }
}

interface IncrementalInspection {
  readonly touched: ReadonlySet<string>
  readonly activeNames: ReadonlySet<string>
  readonly retiredNames: ReadonlySet<string>
}

function inspectLaterMessages(messages: readonly SystemMessage[]): {
  readonly unsafe: boolean
  readonly touched: ReadonlySet<string>
  readonly activeNames: ReadonlySet<string>
  readonly retiredNames: ReadonlySet<string>
} {
  const names = new Set<string>()
  const activeNames = new Set<string>()
  const retiredNames = new Set<string>()
  for (const message of messages) {
    const inspected = inspectIncrementalSystemMessage(message)
    if (inspected === undefined) {
      return { unsafe: true, touched: new Set(), activeNames: new Set(), retiredNames: new Set() }
    }
    for (const name of inspected.touched) names.add(name)
    for (const name of inspected.activeNames) activeNames.add(name)
    for (const name of inspected.retiredNames) retiredNames.add(name)
  }
  return { unsafe: false, touched: names, activeNames, retiredNames }
}
