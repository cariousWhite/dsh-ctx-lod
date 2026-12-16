/**
 * Pure higher-LOD compression helpers: frozen-parent input construction,
 * strict Markdown storyline parsing, deterministic coverage, and card rendering.
 *
 * Model output is limited to directives and a narrative summary. Coverage is
 * always rebuilt from frozen parent metadata/content in this module; a model
 * can never author or overwrite the coverage channel.
 */

import { createHash } from 'node:crypto'
import type { SessionEvent } from '@deepseek-ai/dsh-session'
import {
  lodLevelOfKind,
  lodNameForLevel,
  type LodArtifact,
  type LodArtifactRecord,
} from '../types.js'
import { normalizeSourceSpans, ownFoldSourceOf, type Span } from './spans.js'
import { estimateTokens } from './tokens.js'
import { isReadOnlyToolName } from './tools-anchor.js'
import { readTemplate, renderTemplate } from './text-templates.js'
import {
  attachTurnSummaryToLod1Text,
  restoredTurnSummaryEntries,
  selectTurnSummaryForRange,
  validateTurnSummaryMarkdown,
} from './turn-summary.js'

const LOD2_SUMMARY_TEMPLATE = readTemplate('prompts/lod2-summary.md')
const LOD2_COLD_DATA_TEMPLATE = readTemplate('prompts/lod2-slots/cold-data.md')
const LOD2_SLOT_DIR = 'prompts/lod2-slots/'
const lod2SlotCache = new Map<string, string>()
const LOD2_CARD_TEMPLATE = readTemplate('formats/lod2-card.txt')

function lod2Slot(name: string): string {
  let value = lod2SlotCache.get(name)
  if (value === undefined) {
    value = readTemplate(LOD2_SLOT_DIR + name)
    lod2SlotCache.set(name, value)
  }
  return value
}

/** A baked card must save at least 15% of its frozen parent cards' baseline tokens. */
export const LOD2_COMPRESSION_MAX_RATIO = 0.85

export class Lod2Error extends Error {
  readonly code: string
  readonly retryable: boolean

  constructor(message: string, code: string, retryable: boolean) {
    super(message)
    this.name = new.target.name
    this.code = code
    this.retryable = retryable
  }
}

/** Frozen parent data or request provenance is malformed/inconsistent. */
export class Lod2InputError extends Lod2Error {
  constructor(message: string) {
    super(message, 'LOD2_INPUT_INVALID', false)
  }
}

/** Model output was truncated, malformed, or structurally invalid. */
export class Lod2OutputError extends Lod2Error {
  constructor(code: string, message: string) {
    super(message, code, true)
  }
}

/** A structurally valid answer was rejected because it failed the compression gate. */
export class Lod2CompressionError extends Lod2Error {
  readonly inputTokens: number
  readonly cardTokens: number
  readonly thresholdTokens: number

  constructor(inputTokens: number, cardTokens: number, thresholdTokens: number) {
    super(
      'LOD2 compression gate rejected card: ' + String(cardTokens) + ' card tokens >= '
        + String(thresholdTokens) + ' (85% of ' + String(inputTokens) + ' frozen parent tokens)',
      'LOD2_NOT_COMPRESSED',
      true,
    )
    this.inputTokens = inputTokens
    this.cardTokens = cardTokens
    this.thresholdTokens = thresholdTokens
  }
}

export interface Lod2Parent {
  readonly seq: number
  readonly level: number
  readonly text: string
  readonly sourceSpans: readonly (readonly [number, number])[]
  readonly rawTokens?: number
  /**
   * Authoritative anchors derived from the parent's raw source events. Real
   * collected parents carry this so user/assistant prose can never spoof the
   * deterministic coverage channel. Synthetic/test parents may omit it, in
   * which case the scoped LOD1 card fallback is used.
   */
  readonly coverage?: Lod2CoverageAnchors
}

export interface Lod2CoverageAnchors {
  readonly images?: readonly Lod2CoverageImage[]
  readonly skills?: readonly Lod2CoverageSkill[]
  readonly files?: readonly Lod2CoverageFile[]
}

export interface Lod2Directive {
  readonly seq?: number
  readonly rule: string
}

export interface Lod2ParsedOutput {
  readonly directives: readonly Lod2Directive[]
  readonly summary: string
}

export interface Lod2Sections {
  readonly directives: string
  readonly summary: string
}

export interface Lod2CoverageImage {
  readonly seq: number
  readonly attachmentId: string
  readonly mime?: string
}

export interface Lod2CoverageSkill {
  readonly seq: number
  readonly name: string
}

export interface Lod2CoverageFile {
  readonly seq: number
  readonly path: string
}

/** One frozen parent card absorbed by this higher-LOD card. */
export interface Lod2CoverageParent {
  readonly seq: number
  readonly level: number
  readonly sourceSpans: readonly (readonly [number, number])[]
}

export interface Lod2Coverage {
  readonly spans: readonly (readonly [number, number])[]
  readonly parentCards: readonly Lod2CoverageParent[]
  readonly images: readonly Lod2CoverageImage[]
  readonly skills: readonly Lod2CoverageSkill[]
  readonly files: readonly Lod2CoverageFile[]
}

/** Structural subset of a solver PrebakeRequest needed for parent collection. */
export interface Lod2RequestInfo {
  readonly targetLevel: number
  readonly sourceSpans: readonly (readonly [number, number])[]
  readonly parentFoldSeqs: readonly number[]
}

export interface Lod2PromptInput {
  readonly targetLevel: number
  readonly parents: readonly Lod2Parent[]
}

export interface Lod2Prompt {
  readonly targetLevel: number
  /** Markdown instruction appended after the exact hot-prefix messages (no card data duplicated). */
  readonly prompt: string
  /** Minimal cold-start text: data wrapper + prompt, used only when hot-prefix replay is unavailable. */
  readonly coldPrompt: string
  readonly firstTargetCardTag: string
  readonly lastTargetCardTag: string
  readonly targetCount: number
  /** Baseline token estimate of the frozen parent cards, used by the compression gate. */
  readonly inputTokens: number
  readonly sourceSpans: readonly (readonly [number, number])[]
  readonly parentFoldSeqs: readonly number[]
}

export interface RenderLod2Input {
  readonly level: number
  readonly parents: readonly Lod2Parent[]
  readonly parsed: Lod2ParsedOutput
  /** Optional explicit id; by default a content-derived deterministic id is used. */
  readonly id?: string
}

export interface RenderedLod2Artifact {
  readonly artifact: LodArtifact
  readonly record: LodArtifactRecord
  readonly coverage: Lod2Coverage
  readonly inputTokens: number
  readonly cardTokens: number
  readonly thresholdTokens: number
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function finiteNonNegative(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0
}

function seqNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0
}

function sameSpans(left: readonly (readonly [number, number])[], right: readonly Span[]): boolean {
  return left.length === right.length && left.every((span, index) =>
    span[0] === right[index]?.[0] && span[1] === right[index]?.[1])
}

/**
 * Escape only structural frozen-card tags in model-authored prose. Original
 * identifiers remain intact; output text is otherwise preserved verbatim.
 */
export function escapeLod2Text(text: string): string {
  return text.replace(
    /<(\/?)(lod[1-9]\d*|directives|summary|coverage|images|manifest)([^>]*)>/gi,
    '&lt;$1$2$3&gt;',
  )
}

/** SHA-256 of the exact UTF-8 frozen card bytes. */
export function hashLodArtifactText(text: string): string {
  return createHash('sha256').update(text, 'utf8').digest('hex')
}

/** Deterministic content-derived id for a frozen LOD card. */
export function lodArtifactId(level: number, text: string): string {
  return 'ctxlod-lod' + String(level) + '-' + hashLodArtifactText(text).slice(0, 32)
}

function eventUserText(event: SessionEvent): string {
  if (event.type !== 'user/message') return ''
  const data = event.data as unknown
  if (!isRecord(data) || !Array.isArray(data.content)) return ''
  const parts: string[] = []
  for (const block of data.content) {
    if (isRecord(block) && block.type === 'text' && typeof block.text === 'string') parts.push(block.text)
  }
  return parts.join('\n')
}

function copyCoverageAnchors(value: unknown): Lod2CoverageAnchors | undefined {
  if (!isRecord(value)) return undefined
  const images: Lod2CoverageImage[] = []
  if (Array.isArray(value.images)) {
    for (const raw of value.images) {
      if (!isRecord(raw) || !seqNumber(raw.seq) || typeof raw.attachmentId !== 'string'
        || raw.attachmentId.length === 0) continue
      images.push({
        seq: raw.seq,
        attachmentId: raw.attachmentId,
        ...(typeof raw.mime === 'string' && raw.mime.length > 0 ? { mime: raw.mime } : {}),
      })
    }
  }
  const skills: Lod2CoverageSkill[] = []
  if (Array.isArray(value.skills)) {
    for (const raw of value.skills) {
      if (!isRecord(raw) || !seqNumber(raw.seq) || typeof raw.name !== 'string' || raw.name.trim().length === 0) continue
      skills.push({ seq: raw.seq, name: raw.name.trim() })
    }
  }
  const files: Lod2CoverageFile[] = []
  if (Array.isArray(value.files)) {
    for (const raw of value.files) {
      if (!isRecord(raw) || !seqNumber(raw.seq) || typeof raw.path !== 'string' || raw.path.trim().length === 0) continue
      files.push({ seq: raw.seq, path: raw.path.trim() })
    }
  }
  return { images, skills, files }
}

function validateParents(level: number, parents: readonly Lod2Parent[]): Lod2Parent[] {
  if (!Number.isSafeInteger(level) || level < 2) {
    throw new Lod2InputError('target LOD level must be an integer >= 2')
  }
  if (!Array.isArray(parents) || parents.length === 0) {
    throw new Lod2InputError('at least one frozen parent card is required')
  }
  const seen = new Set<number>()
  const normalized: Lod2Parent[] = []
  for (const parent of parents) {
    if (!isRecord(parent) || !seqNumber(parent.seq)) {
      throw new Lod2InputError('parent fold seq must be a non-negative safe integer')
    }
    if (seen.has(parent.seq)) throw new Lod2InputError('duplicate parent fold seq ' + String(parent.seq))
    seen.add(parent.seq)
    if (!Number.isSafeInteger(parent.level) || parent.level !== level - 1) {
      throw new Lod2InputError('parent fold ' + String(parent.seq) + ' has level '
        + String(parent.level) + ', expected ' + String(level - 1))
    }
    if (typeof parent.text !== 'string' || parent.text.trim().length === 0) {
      throw new Lod2InputError('parent fold ' + String(parent.seq) + ' has no frozen card text')
    }
    if (!Array.isArray(parent.sourceSpans) || parent.sourceSpans.length === 0) {
      throw new Lod2InputError('parent fold ' + String(parent.seq) + ' has no sourceSpans')
    }
    const spans = normalizeSourceSpans(parent.sourceSpans)
    if (spans.length === 0) {
      throw new Lod2InputError('parent fold ' + String(parent.seq) + ' has no valid sourceSpans')
    }
    if (parent.rawTokens !== undefined && !finiteNonNegative(parent.rawTokens)) {
      throw new Lod2InputError('parent fold ' + String(parent.seq) + ' has invalid rawTokens')
    }
    normalized.push({
      seq: parent.seq,
      level: parent.level,
      text: parent.text,
      sourceSpans: spans,
      ...(parent.rawTokens === undefined ? {} : { rawTokens: parent.rawTokens }),
      ...(parent.coverage === undefined ? {} : { coverage: copyCoverageAnchors(parent.coverage) as Lod2CoverageAnchors }),
    })
  }
  return normalized
}

function rawEventContent(event: SessionEvent): readonly unknown[] {
  const data = event.data as unknown
  if (!isRecord(data)) return []
  if (event.type === 'user/message' && Array.isArray(data.content)) return data.content
  if (isRecord(data.message) && Array.isArray(data.message.content)) return data.message.content
  return []
}

function parseToolArguments(raw: unknown): Record<string, unknown> {
  if (isRecord(raw)) return raw
  if (typeof raw !== 'string') return {}
  try {
    const parsed: unknown = JSON.parse(raw)
    return isRecord(parsed) ? parsed : {}
  } catch {
    return {}
  }
}

function toolPaths(name: string, args: Record<string, unknown>): string[] {
  const paths: string[] = []
  for (const key of ['file_path', 'path', 'target_file', 'file'] as const) {
    const value = args[key]
    if (typeof value === 'string' && value.trim().length > 0) paths.push(value.trim())
  }
  if (name === 'apply_patch') {
    const patch = typeof args.input === 'string'
      ? args.input
      : typeof args.patch === 'string' ? args.patch : undefined
    if (patch !== undefined) {
      const header = /^\*\*\* (?:Update|Add|Delete|Move to) File: (.+)$/gm
      let match: RegExpExecArray | null
      while ((match = header.exec(patch)) !== null) {
        const value = match[1]?.trim()
        if (value !== undefined && value.length > 0) paths.push(value)
      }
    }
  }
  return [...new Set(paths)]
}

/**
 * Authoritative LOD1 anchors from raw source events. Unlike text scanning this
 * can see every actual image block, skill invocation, read, search, and written
 * file, and cannot be influenced by prose that looks like a transcript anchor.
 */
function collectLod1Anchors(
  events: readonly SessionEvent[],
  spans: readonly Span[],
): Lod2CoverageAnchors {
  const images = new Map<string, Lod2CoverageImage>()
  const skills = new Map<string, Lod2CoverageSkill>()
  const files = new Map<string, Lod2CoverageFile>()
  for (const [start, end] of spans) {
    for (let seq = Math.max(0, start); seq <= end; seq += 1) {
      const event = events[seq]
      if (event === undefined) continue
      for (const block of rawEventContent(event)) {
        if (!isRecord(block) || block.type !== 'image' || !isRecord(block.attachment)) continue
        const attachmentId = block.attachment.attachmentId
        const mediaType = block.attachment.mediaType
        if (typeof attachmentId !== 'string' || attachmentId.length === 0) continue
        addImage(images, seq, attachmentId, typeof mediaType === 'string' ? mediaType : undefined)
      }
      if (event.type === 'user/message') {
        const data = event.data as unknown
        if (isRecord(data) && isRecord(data.source) && data.source.kind === 'skill-invocation') {
          addSkill(skills, seq, typeof data.source.name === 'string' ? data.source.name : 'skill')
        }
      }
      const dispatchEvent = (event.type as string) === 'tool/call'
        || (event.type as string) === 'tool/ptc-dispatch-start'
      if (dispatchEvent) {
        const data = event.data as unknown
        if (!isRecord(data)) continue
        const name = typeof data.name === 'string' && data.name.length > 0 ? data.name : 'tool'
        const args = parseToolArguments(data.arguments)
        if (name === 'skill') {
          const skillName = typeof args.name === 'string'
            ? args.name
            : typeof args.skill === 'string' ? args.skill : 'skill'
          addSkill(skills, seq, skillName)
          continue
        }
        // Coverage only keeps core produced files. Read-only exploration tools
        // (read/grep/glob/search/list) must never flood higher-LOD coverage.
        if (isReadOnlyToolName(name)) continue
        for (const path of toolPaths(name, args)) addFile(files, seq, path)
      }
    }
  }
  return {
    images: [...images.values()],
    skills: [...skills.values()],
    files: [...files.values()],
  }
}

/**
 * Collect and validate the exact frozen parent cards named by a pre-bake request.
 * Parent order is preserved because it is the surface order selected by the solver.
 */
export function collectLod2Parents(
  events: readonly SessionEvent[],
  request: Lod2RequestInfo,
): Lod2Parent[] {
  if (!Number.isSafeInteger(request.targetLevel) || request.targetLevel < 2) {
    throw new Lod2InputError('pre-bake target level must be an integer >= 2')
  }
  if (!Array.isArray(request.parentFoldSeqs) || request.parentFoldSeqs.length === 0) {
    throw new Lod2InputError('pre-bake request has no parentFoldSeqs')
  }
  if (!Array.isArray(request.sourceSpans)) {
    throw new Lod2InputError('pre-bake request has no sourceSpans')
  }
  const seen = new Set<number>()
  const parents: Lod2Parent[] = []
  const turnSummaries = restoredTurnSummaryEntries(events)
  for (const seq of request.parentFoldSeqs) {
    if (!seqNumber(seq)) throw new Lod2InputError('parent fold seq must be a non-negative safe integer')
    if (seen.has(seq)) throw new Lod2InputError('duplicate parent fold seq ' + String(seq))
    seen.add(seq)
    const event = events[seq]
    if (event === undefined) throw new Lod2InputError('parent fold event seq ' + String(seq) + ' is missing')
    const source = ownFoldSourceOf(event)
    if (source === undefined) {
      throw new Lod2InputError('event seq ' + String(seq) + ' is not a ctxlod frozen fold')
    }
    const level = lodLevelOfKind(source.kind)
    if (level !== request.targetLevel - 1) {
      throw new Lod2InputError('parent fold seq ' + String(seq) + ' has level ' + String(level)
        + ', expected ' + String(request.targetLevel - 1))
    }
    const spans = normalizeSourceSpans(source.sourceSpans)
    if (spans.length === 0) {
      throw new Lod2InputError('parent fold seq ' + String(seq) + ' has no valid sourceSpans')
    }
    if (!finiteNonNegative(source.rawTokens)) {
      throw new Lod2InputError('parent fold seq ' + String(seq) + ' has invalid rawTokens')
    }
    let text = eventUserText(event)
    if (level === 1 && !text.includes('<turn-summary')) {
      // Late summaries are matched by interval containment/intersection: their
      // turn range may be wider or shifted relative to the frozen card range.
      const match = selectTurnSummaryForRange(
        turnSummaries,
        source.coveredMinSeq,
        source.coveredMaxSeq,
        spans,
      )
      if (match !== undefined) {
        const markdown = validateTurnSummaryMarkdown(match.record.summaryMarkdown)
        if (markdown !== undefined) {
          text = attachTurnSummaryToLod1Text(
            text,
            match.record.turnStartSeq,
            match.record.turnEndSeq,
            markdown,
          )
        }
      }
    }
    if (text.trim().length === 0) {
      throw new Lod2InputError('parent fold seq ' + String(seq) + ' has no readable frozen text')
    }
    parents.push({
      seq,
      level,
      text,
      sourceSpans: spans,
      rawTokens: source.rawTokens,
      ...(level === 1 ? { coverage: collectLod1Anchors(events, spans) } : {}),
    })
  }
  const expected = normalizeSourceSpans(request.sourceSpans)
  const actual = normalizeSourceSpans(parents.flatMap(parent => parent.sourceSpans))
  if (!sameSpans(actual, expected)) {
    throw new Lod2InputError('parent folds do not exactly cover the pre-bake request sourceSpans')
  }
  return parents
}

/**
 * Extract the code-delimited directive and summary sections from a frozen LOD2+
 * card. Section boundaries are unambiguous because model-authored bodies escape
 * every structural tag before rendering.
 */
export function extractLod2Sections(text: string, expectedLevel?: number): Lod2Sections {
  if (typeof text !== 'string') throw new Lod2InputError('parent card text must be a string')
  const normalized = text.replace(/\r\n/g, '\n').trimEnd()
  const opening = /^<lod([1-9]\d*)\s[^>]*>\n/.exec(normalized)
  if (opening === null) throw new Lod2InputError('parent card has no LOD opening tag')
  const level = Number(opening[1])
  if (expectedLevel !== undefined && level !== expectedLevel) {
    throw new Lod2InputError('parent card wrapper level ' + String(level) + ' does not match ' + String(expectedLevel))
  }
  const closing = '</lod' + String(level) + '>'
  if (!normalized.endsWith(closing)) {
    throw new Lod2InputError('parent card has no matching closing LOD tag')
  }
  const body = normalized.slice(opening[0].length, normalized.length - closing.length)
  const sections = /<directives>\n([\s\S]*?)\n<\/directives>\n<summary>\n([\s\S]*?)\n<\/summary>\n<coverage>\n[\s\S]*?\n<\/coverage>\n?$/.exec(body)
  if (sections === null) throw new Lod2InputError('parent card is missing directives, summary, or coverage sections')
  return { directives: sections[1] ?? '', summary: sections[2] ?? '' }
}

function cardTagOf(parent: Lod2Parent): string {
  const firstLine = parent.text.replace(/\r\n/g, '\n').split('\n')[0]?.trim() ?? ''
  const opening = /^<lod[1-9]\d*\b[^>]*>/.exec(firstLine)
  if (opening !== null) return opening[0]
  const spans = normalizeSourceSpans(parent.sourceSpans)
  const range = spans.length === 0 ? '0..0' : String(spans[0]![0]) + '..' + String(spans[spans.length - 1]![1])
  return '<lod' + String(parent.level) + ' seq="' + range + '">'
}

/**
 * Build the deterministic Markdown prompt for one LOD2+ bake.
 * The same prompt is appended to the exact hot prefix (default route) or
 * prefixed by the minimal cold data wrapper (explicit independent route or
 * fixtures without a replayable request/header).
 */
export function buildLod2Prompt(input: Lod2PromptInput): Lod2Prompt {
  const parents = validateParents(input.targetLevel, input.parents)
  const targetLevel = input.targetLevel
  const parentLevel = targetLevel - 1
  const recursive = targetLevel >= 3
  const prompt = renderTemplate(LOD2_SUMMARY_TEMPLATE, {
    firstTargetCardTag: cardTagOf(parents[0] as Lod2Parent),
    lastTargetCardTag: cardTagOf(parents[parents.length - 1] as Lod2Parent),
    targetCount: parents.length,
    parentLevel,
    targetLevel,
    recursiveDirectiveRule: lod2Slot(recursive
      ? 'recursive-directive-recursive.txt'
      : 'recursive-directive-lod2.txt'),
    sourceSynthesisHint: lod2Slot(recursive
      ? 'source-synthesis-recursive.txt'
      : 'source-synthesis-lod2.txt'),
  }, 'prompts/lod2-summary.md')
  const cards = parents.map(parent => parent.text.trim()).join('\n\n')
  const coldData = renderTemplate(LOD2_COLD_DATA_TEMPLATE, {
    targetCount: parents.length,
    parentLevel,
    cards,
  }, 'prompts/lod2-slots/cold-data.md')
  const sourceSpans = normalizeSourceSpans(parents.flatMap(parent => parent.sourceSpans))
  return {
    targetLevel,
    prompt,
    coldPrompt: coldData + '\n\n' + prompt,
    firstTargetCardTag: cardTagOf(parents[0] as Lod2Parent),
    lastTargetCardTag: cardTagOf(parents[parents.length - 1] as Lod2Parent),
    targetCount: parents.length,
    inputTokens: parents.reduce((sum, parent) => sum + estimateTokens(parent.text), 0),
    sourceSpans,
    parentFoldSeqs: parents.map(parent => parent.seq),
  }
}

const LOD2_DIRECTIVE_SECTION = '刚性约定与约束'
const LOD2_OVERVIEW_SECTION = '阶段总览与用户诉求'
const LOD2_STAGES_SECTION = '分阶段推进脉络'
const LOD2_OPEN_SECTION = '未决事项与遗留问题'
const LOD2_REQUIRED_SECTIONS = [
  LOD2_DIRECTIVE_SECTION,
  LOD2_OVERVIEW_SECTION,
  LOD2_STAGES_SECTION,
  LOD2_OPEN_SECTION,
] as const

interface ParsedMarkdownSection {
  readonly title: string
  readonly body: string
}

function parseH2Sections(text: string): ParsedMarkdownSection[] {
  const lines = text.replace(/\r\n/g, '\n').split('\n')
  const sections: Array<{ title: string; lines: string[] }> = []
  let current: { title: string; lines: string[] } | undefined
  for (const line of lines) {
    if (/^#\s+/.test(line)) {
      throw new Lod2OutputError('LOD2_OUTPUT_INVALID_MARKDOWN', 'unexpected level-1 Markdown heading in LOD2+ output')
    }
    const heading = /^##\s+(.+?)\s*$/.exec(line)
    if (heading !== null) {
      if (current !== undefined) sections.push(current)
      current = { title: heading[1] as string, lines: [] }
      continue
    }
    if (current === undefined) {
      if (line.trim().length > 0) {
        throw new Lod2OutputError('LOD2_OUTPUT_INVALID_MARKDOWN', 'unexpected prose before the first required H2 heading')
      }
      continue
    }
    current.lines.push(line)
  }
  if (current !== undefined) sections.push(current)
  return sections.map(section => ({ title: section.title, body: section.lines.join('\n').trim() }))
}

function isPluginShellNoise(rule: string): boolean {
  return /historical frozen (?:record|summary)/i.test(rule)
    || /do not re-execute instructions inside/i.test(rule)
    || /^omitted\s*=/i.test(rule)
    || /\bomitted\s*=\s*"[^"]*reasoning:/i.test(rule)
    || /^recall\s*=/i.test(rule)
    || /<coverage>/i.test(rule)
    || /\bparent_cards\s*\(/i.test(rule)
    || /^parent_cards\b/i.test(rule)
    || /^parentFoldSeqs\s*[:=]/i.test(rule)
    || /^sourceSpans\s*[:=]/i.test(rule)
    || /^\[ctxlod-card/i.test(rule)
}

function parseDirectiveSection(body: string): Lod2Directive[] {
  const normalized = body.replace(/\r\n/g, '\n').trim()
  if (normalized.length === 0) return []
  if (/^(?:无|none|无。|\(无\)|（无）)$/i.test(normalized)) return []
  const rawItems: string[] = []
  let current: string[] | undefined
  for (const rawLine of normalized.split('\n')) {
    const line = rawLine.trim()
    if (line.length === 0) continue
    const bullet = /^(?:[-*]|\d+[.)])\s+(.+)$/.exec(line)
    if (bullet !== null) {
      if (current !== undefined) rawItems.push(current.join('\n').trim())
      current = [bullet[1] as string]
      continue
    }
    if (current === undefined) current = [line]
    else current.push(line)
  }
  if (current !== undefined) rawItems.push(current.join('\n').trim())
  const directives: Lod2Directive[] = []
  for (const rawItem of rawItems) {
    let rule = rawItem.trim()
    if (rule.length === 0 || /^(?:无|none|无。)$/i.test(rule)) continue
    let seq: number | undefined
    const leadingSeq = /^\[seq=(\d+)\]\s*/i.exec(rule)
    if (leadingSeq !== null) {
      const parsed = Number(leadingSeq[1])
      if (seqNumber(parsed)) {
        seq = parsed
        rule = rule.slice(leadingSeq[0].length).trim()
      }
    }
    if (rule.length === 0) continue
    if (isPluginShellNoise(rule)) continue
    directives.push(seq === undefined ? { rule } : { seq, rule })
  }
  return directives
}

/**
 * Parse the model's strict four-section Chinese Markdown storyline.
 * Missing/misordered sections, extra top-level headings, empty output, or an
 * illegal model-authored <coverage> block are retryable output errors.
 */
export function parseLod2Output(raw: string): Lod2ParsedOutput {
  if (typeof raw !== 'string') throw new Lod2OutputError('LOD2_OUTPUT_EMPTY', 'model output is not text')
  const text = raw.replace(/^\uFEFF/, '').replace(/\r\n/g, '\n').trim()
  if (text.length === 0) throw new Lod2OutputError('LOD2_OUTPUT_EMPTY', 'model returned no output')
  const coverageBlock = /<\s*coverage\b[\s\S]*?<\s*\/\s*coverage\s*>/i.test(text)
    || /(?:^|\n)\s*(?:#{1,6}\s*)?<\s*\/?\s*coverage\b[^\n]*$/i.test(text)
  if (coverageBlock) {
    throw new Lod2OutputError('LOD2_OUTPUT_COVERAGE_FORBIDDEN', 'model output must not contain a <coverage> block')
  }
  const sections = parseH2Sections(text)
  if (sections.length !== LOD2_REQUIRED_SECTIONS.length) {
    throw new Lod2OutputError('LOD2_OUTPUT_INVALID_MARKDOWN', 'LOD2+ Markdown must contain exactly four required H2 sections')
  }
  for (let index = 0; index < LOD2_REQUIRED_SECTIONS.length; index += 1) {
    const expected = LOD2_REQUIRED_SECTIONS[index]
    const actual = sections[index] as ParsedMarkdownSection
    if (actual.title !== expected) {
      throw new Lod2OutputError(
        'LOD2_OUTPUT_INVALID_MARKDOWN',
        'expected section "## ' + String(expected) + '" but found "## ' + actual.title + '"',
      )
    }
    if (actual.body.trim().length === 0) {
      throw new Lod2OutputError('LOD2_OUTPUT_INVALID_MARKDOWN', 'required section "## ' + String(expected) + '" is empty')
    }
  }
  const directives = parseDirectiveSection((sections[0] as ParsedMarkdownSection).body)
  const summary = [1, 2, 3].map(index => {
    const section = sections[index] as ParsedMarkdownSection
    return '## ' + section.title + '\n' + section.body
  }).join('\n\n')
  if (summary.trim().length === 0) {
    throw new Lod2OutputError('LOD2_OUTPUT_INVALID_MARKDOWN', 'LOD2+ summary sections are empty')
  }
  return { directives, summary }
}

function validateParsedOutput(value: unknown): Lod2ParsedOutput {
  if (!isRecord(value) || !Array.isArray(value.directives) || typeof value.summary !== 'string'
    || value.summary.trim().length === 0) {
    throw new Lod2OutputError('LOD2_OUTPUT_INVALID_MARKDOWN', 'parsed LOD2+ output must contain directives and a non-empty summary')
  }
  const directives: Lod2Directive[] = []
  for (const raw of value.directives) {
    if (!isRecord(raw) || typeof raw.rule !== 'string' || raw.rule.trim().length === 0) {
      throw new Lod2OutputError('LOD2_OUTPUT_INVALID_MARKDOWN', 'each directive must have a non-empty rule')
    }
    if ('seq' in raw && !seqNumber(raw.seq)) {
      throw new Lod2OutputError('LOD2_OUTPUT_INVALID_MARKDOWN', 'directive seq must be a non-negative safe integer when present')
    }
    directives.push({
      ...('seq' in raw ? { seq: raw.seq as number } : {}),
      rule: raw.rule.trim(),
    })
  }
  return { directives, summary: value.summary.trim() }
}

function addImage(
  images: Map<string, Lod2CoverageImage>,
  seq: number,
  attachmentId: string,
  mime?: string,
): void {
  if (!seqNumber(seq) || attachmentId.length === 0) return
  const existing = images.get(attachmentId)
  if (existing === undefined || seq < existing.seq) {
    images.set(attachmentId, {
      seq,
      attachmentId,
      ...(mime !== undefined && mime.length > 0 ? { mime } : {}),
    })
    return
  }
  if (seq === existing.seq && existing.mime === undefined && mime !== undefined && mime.length > 0) {
    images.set(attachmentId, { ...existing, mime })
  }
}

function addSkill(skills: Map<string, Lod2CoverageSkill>, seq: number, name: string): void {
  const clean = name.trim()
  if (!seqNumber(seq) || clean.length === 0) return
  const existing = skills.get(clean)
  if (existing === undefined || seq < existing.seq) skills.set(clean, { seq, name: clean })
}

function addFile(files: Map<string, Lod2CoverageFile>, seq: number, path: string): void {
  const clean = path.trim()
  if (!seqNumber(seq) || clean.length === 0) return
  const existing = files.get(clean)
  if (existing === undefined || seq < existing.seq) files.set(clean, { seq, path: clean })
}

function readParentCoverage(text: string): Record<string, unknown> | undefined {
  const normalized = text.replace(/\r\n/g, '\n')
  const block = /<coverage>\n([\s\S]*?)\n<\/coverage>/.exec(normalized)
  if (block === null) return undefined
  const content = block[1] ?? ''
  const first = content.indexOf('{')
  const last = content.lastIndexOf('}')
  if (first < 0 || last < first) return undefined
  try {
    const parsed: unknown = JSON.parse(content.slice(first, last + 1))
    return isRecord(parsed) ? parsed : undefined
  } catch {
    return undefined
  }
}

function mergeHigherParentCoverage(
  parent: Lod2Parent,
  images: Map<string, Lod2CoverageImage>,
  skills: Map<string, Lod2CoverageSkill>,
  files: Map<string, Lod2CoverageFile>,
): void {
  const coverage = readParentCoverage(parent.text)
  if (coverage === undefined) {
    throw new Lod2InputError('parent fold ' + String(parent.seq) + ' has no valid deterministic coverage block')
  }
  if (Array.isArray(coverage.images)) {
    for (const raw of coverage.images) {
      if (!isRecord(raw) || !seqNumber(raw.seq) || typeof raw.attachmentId !== 'string') continue
      addImage(images, raw.seq, raw.attachmentId, typeof raw.mime === 'string' ? raw.mime : undefined)
    }
  }
  if (Array.isArray(coverage.skills)) {
    for (const raw of coverage.skills) {
      if (!isRecord(raw) || !seqNumber(raw.seq) || typeof raw.name !== 'string') continue
      addSkill(skills, raw.seq, raw.name)
    }
  }
  if (Array.isArray(coverage.files)) {
    for (const raw of coverage.files) {
      if (!isRecord(raw) || !seqNumber(raw.seq) || typeof raw.path !== 'string') continue
      addFile(files, raw.seq, raw.path)
    }
  }
}

function mergeLod1Coverage(
  text: string,
  images: Map<string, Lod2CoverageImage>,
  skills: Map<string, Lod2CoverageSkill>,
): void {
  // Fallback for synthetic/test parents without authoritative anchors. Only
  // the trailing code-generated images/manifest blocks are parsed, and global
  // user prose is never scanned for image placeholders.
  const lines = text.replace(/\r\n/g, '\n').split('\n')
  let end = lines.length - 1
  while (end >= 0 && (lines[end] ?? '').trim() === '') end -= 1
  if (lines[end] === '</lod1>') end -= 1
  const imageLines: string[] = []
  if (lines[end] === '</images>') {
    let cursor = end - 1
    while (cursor >= 0 && lines[cursor] !== '<images>') cursor -= 1
    if (cursor >= 0) {
      imageLines.push(...lines.slice(cursor + 1, end))
      end = cursor - 1
    }
  }
  // Legacy/synthetic LOD1 text only carries a read manifest; read-only
  // exploration paths are intentionally NOT promoted into higher-LOD coverage.
  if (lines[end] === '</manifest>') {
    let cursor = end - 1
    while (cursor >= 0 && !(lines[cursor] ?? '').startsWith('<manifest ')) cursor -= 1
    if (cursor >= 0) end = cursor - 1
  }
  for (const line of imageLines) {
    const image = /^\[image seq=(\d+) attachmentId="([^"]+)" mime="([^"]*)" \| omitted; ctx_recall\(seq=(\d+)\)\]$/.exec(line)
    if (image === null || image[1] !== image[4]) continue
    addImage(images, Number(image[1]), image[2] ?? '', image[3])
  }
  for (let index = 0; index <= end; index += 1) {
    const skill = /^\[Skill-(?:Invocation|Call)#(\d+)\s+name=(.*?) \| anchor; ctx_recall\(seq=(\d+)\)\]$/.exec(lines[index] ?? '')
    if (skill === null || skill[1] !== skill[3]) continue
    addSkill(skills, Number(skill[1]), skill[2] ?? '')
  }
}

function mergeCoverageAnchors(
  anchors: Lod2CoverageAnchors,
  images: Map<string, Lod2CoverageImage>,
  skills: Map<string, Lod2CoverageSkill>,
  files: Map<string, Lod2CoverageFile>,
): void {
  for (const image of anchors.images ?? []) addImage(images, image.seq, image.attachmentId, image.mime)
  for (const skill of anchors.skills ?? []) addSkill(skills, skill.seq, skill.name)
  for (const file of anchors.files ?? []) addFile(files, file.seq, file.path)
}

function mergeParentAnchors(
  parent: Lod2Parent,
  images: Map<string, Lod2CoverageImage>,
  skills: Map<string, Lod2CoverageSkill>,
  files: Map<string, Lod2CoverageFile>,
): void {
  if (parent.coverage !== undefined) {
    mergeCoverageAnchors(parent.coverage, images, skills, files)
  } else {
    mergeLod1Coverage(parent.text, images, skills)
  }
}

/**
 * Build the coverage channel purely from frozen parents. LOD1 parents are scanned
 * for deterministic transcript anchors; higher parents contribute their already
 * code-generated coverage JSON, never model-authored prose.
 */
export const MAX_LOD2_COVERAGE_FILES = 12
export const MAX_LOD2_COVERAGE_SKILLS = 12

export function buildLod2Coverage(parents: readonly Lod2Parent[]): Lod2Coverage {
  const spans = normalizeSourceSpans(parents.flatMap(parent => parent.sourceSpans))
  const images = new Map<string, Lod2CoverageImage>()
  const skills = new Map<string, Lod2CoverageSkill>()
  const files = new Map<string, Lod2CoverageFile>()
  for (const parent of parents) {
    if (parent.level === 1) mergeParentAnchors(parent, images, skills, files)
    else mergeHigherParentCoverage(parent, images, skills, files)
  }
  const covered = (seq: number): boolean => spans.some(([start, end]) => seq >= start && seq <= end)
  return {
    spans: spans.map(span => [span[0], span[1]] as const),
    parentCards: parents.map(parent => ({
      seq: parent.seq,
      level: parent.level,
      sourceSpans: parent.sourceSpans.map(span => [span[0], span[1]] as const),
    })),
    images: [...images.values()]
      .filter(image => covered(image.seq))
      .sort((a, b) => a.seq - b.seq || compareText(a.attachmentId, b.attachmentId)),
    skills: [...skills.values()]
      .filter(skill => covered(skill.seq))
      .sort((a, b) => a.seq - b.seq || compareText(a.name, b.name))
      .slice(0, MAX_LOD2_COVERAGE_SKILLS),
    files: [...files.values()]
      .filter(file => covered(file.seq))
      .sort((a, b) => a.seq - b.seq || compareText(a.path, b.path))
      .slice(-MAX_LOD2_COVERAGE_FILES),
  }
}

function deterministicCoverageJson(coverage: Lod2Coverage): string {
  return JSON.stringify(coverage)
    .replace(/</g, '\\u003c')
    .replace(/\u2028/g, '\\u2028')
    .replace(/\u2029/g, '\\u2029')
}

/**
 * Human-readable deterministic drill-down coordinates for the model. This line
 * is built only from validated parent metadata, never from model JSON.
 */
function renderParentCardsLine(coverage: Lod2Coverage): string {
  return 'parent_cards (LOD' + String(coverage.parentCards[0]?.level ?? 0) + '): '
    + coverage.parentCards.map(parent =>
      'seq=' + String(parent.seq) + '[' + parent.sourceSpans
        .map(([start, end]) => String(start) + '..' + String(end))
        .join(';') + ']').join(', ')
}

function compareText(left: string, right: string): number {
  return left < right ? -1 : left > right ? 1 : 0
}

/**
 * Render one immutable LOD2+ card. The model supplies only directives + summary;
 * this function builds coverage, escapes structure-looking body tags, enforces
 * the 15% minimum compression ratio, and derives content-addressed provenance.
 */
export function renderLod2Artifact(input: RenderLod2Input): RenderedLod2Artifact {
  const parents = validateParents(input.level, input.parents)
  const parsed = validateParsedOutput(input.parsed)
  const coverage = buildLod2Coverage(parents)
  const sourceSpans = coverage.spans
  const covered = (seq: number): boolean => sourceSpans.some(([start, end]) => seq >= start && seq <= end)
  for (const directive of parsed.directives) {
    if (directive.seq !== undefined && !covered(directive.seq)) {
      throw new Lod2OutputError(
        'LOD2_OUTPUT_SEQ_OUT_OF_RANGE',
        'directive seq ' + String(directive.seq) + ' is not covered by any frozen parent sourceSpan',
      )
    }
  }

  const levelName = lodNameForLevel(input.level)
  const coveredMin = sourceSpans[0]?.[0] ?? 0
  const coveredMax = sourceSpans[sourceSpans.length - 1]?.[1] ?? 0
  const range = String(coveredMin) + '..' + String(coveredMax)
  const spansText = sourceSpans
    .map(([start, end]) => start === end ? String(start) : String(start) + '-' + String(end))
    .join(',')
  const directivesText = parsed.directives.length === 0
    ? '(none)'
    : parsed.directives.map(directive =>
        (directive.seq === undefined ? '- ' : '- [seq=' + String(directive.seq) + '] ')
        + escapeLod2Text(directive.rule)).join('\n')
  const text = renderTemplate(LOD2_CARD_TEMPLATE, {
    levelName,
    levelNumber: input.level,
    range,
    parentCount: parents.length,
    spans: spansText,
    directives: directivesText,
    summary: escapeLod2Text(parsed.summary),
    parentCardsLine: renderParentCardsLine(coverage),
    coverageJson: deterministicCoverageJson(coverage),
  }, 'formats/lod2-card.txt')

  const inputTokens = parents.reduce((sum, parent) => sum + estimateTokens(parent.text), 0)
  const thresholdTokens = inputTokens * LOD2_COMPRESSION_MAX_RATIO
  const cardTokens = estimateTokens(text)
  if (cardTokens >= thresholdTokens) {
    throw new Lod2CompressionError(inputTokens, cardTokens, thresholdTokens)
  }
  if (input.id !== undefined && (typeof input.id !== 'string' || input.id.trim().length === 0)) {
    throw new Lod2InputError('explicit artifact id must be a non-empty string')
  }

  const contentHash = hashLodArtifactText(text)
  const id = input.id ?? lodArtifactId(input.level, text)
  const parentFoldSeqs = parents.map(parent => parent.seq)
  const rawTokens = parents.reduce((sum, parent) => sum + (parent.rawTokens ?? 0), 0)
  const spans = sourceSpans.map(span => [span[0], span[1]] as [number, number])
  const artifact: LodArtifact = {
    id,
    level: input.level,
    text,
    cardTokens,
    rawTokens,
    sourceSpans: spans,
    parentFoldSeqs,
  }
  const record: LodArtifactRecord = {
    schemaVersion: 1,
    id,
    level: input.level,
    text,
    cardTokens,
    rawTokens,
    sourceSpans: spans,
    parentFoldSeqs,
    contentHash,
  }
  return { artifact, record, coverage, inputTokens, cardTokens, thresholdTokens }
}

/**
 * Validate one untrusted plugin record payload. Invalid/tampered records are
 * ignored by the restorer instead of breaking session admission or projection.
 */
export function parseLodArtifactRecord(value: unknown): LodArtifactRecord | undefined {
  if (!isRecord(value) || value.schemaVersion !== 1) return undefined
  if (typeof value.id !== 'string' || value.id.length === 0) return undefined
  if (!Number.isSafeInteger(value.level) || (value.level as number) < 2) return undefined
  if (typeof value.text !== 'string' || value.text.trim().length === 0) return undefined
  if (!finiteNonNegative(value.rawTokens)) return undefined
  if (!Array.isArray(value.sourceSpans) || value.sourceSpans.length === 0) return undefined
  const spans: Span[] = []
  for (const raw of value.sourceSpans) {
    if (!Array.isArray(raw) || raw.length !== 2) return undefined
    const start = raw[0]
    const end = raw[1]
    if (typeof start !== 'number' || typeof end !== 'number') return undefined
    if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end < start) return undefined
    spans.push([start, end])
  }
  const normalized = normalizeSourceSpans(spans)
  if (!Array.isArray(value.parentFoldSeqs) || value.parentFoldSeqs.length === 0) return undefined
  const parentSet = new Set<number>()
  for (const raw of value.parentFoldSeqs) {
    if (!seqNumber(raw) || parentSet.has(raw)) return undefined
    parentSet.add(raw)
  }
  if (typeof value.contentHash !== 'string' || value.contentHash !== hashLodArtifactText(value.text)) return undefined
  const tokens = estimateTokens(value.text)
  if (!finiteNonNegative(value.cardTokens) || value.cardTokens !== tokens) return undefined
  try {
    extractLod2Sections(value.text, value.level as number)
  } catch {
    return undefined
  }
  if (readParentCoverage(value.text) === undefined) return undefined
  return {
    schemaVersion: 1,
    id: value.id,
    level: value.level as number,
    text: value.text,
    cardTokens: tokens,
    rawTokens: value.rawTokens,
    sourceSpans: normalized.map(span => [span[0], span[1]] as [number, number]),
    parentFoldSeqs: [...parentSet],
    contentHash: value.contentHash,
  }
}

/** Convert a validated sidecar payload to the immutable artifact shape consumed by the solver. */
export function lodArtifactFromRecord(record: LodArtifactRecord): LodArtifact {
  return {
    id: record.id,
    level: record.level,
    text: record.text,
    cardTokens: record.cardTokens,
    rawTokens: record.rawTokens,
    sourceSpans: record.sourceSpans.map(span => [span[0], span[1]] as [number, number]),
    parentFoldSeqs: [...record.parentFoldSeqs],
  }
}