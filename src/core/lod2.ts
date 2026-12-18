/**
 * Pure Markdown higher-LOD compression helpers. Structured provenance lives in
 * frozen data.source metadata, never in regex-parsed card Markdown.
 */

import { createHash } from 'node:crypto'
import type { SessionEvent } from '@deepseek-ai/dsh-session'
import {
  lodLevelOfKind,
  type LodArtifact,
  type LodArtifactRecord,
  type LodDescendantRange,
  type LodDirective,
  type LodFileRef,
  type LodMediaRef,
  type LodSkillRef,
} from '../types.js'
import { normalizeSourceSpans, ownFoldSourceOf, type Span } from './spans.js'
import { estimateTokens } from './tokens.js'
import { isReadOnlyToolName } from './tools-anchor.js'
import { readTemplate, renderTemplate } from './text-templates.js'
import {
  formatCardId,
  isTemporaryArchiveFilePath,
  normalizeArchiveFilePath,
  normalizeCardId,
  normalizeFileRefs,
  normalizeMediaRefs,
  sortArchiveFileRefs,
  type ArchiveFileScope,
} from './card-meta.js'
import {
  attachTurnSummaryToLod1Text,
  restoredTurnSummaryEntries,
  selectTurnSummaryForRange,
  validateTurnSummaryMarkdown,
} from './turn-summary.js'
import { escapeNestedArchiveBoundaries } from './archive-boundaries.js'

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

export class Lod2InputError extends Lod2Error {
  constructor(message: string) {
    super(message, 'LOD2_INPUT_INVALID', false)
  }
}

export class Lod2OutputError extends Lod2Error {
  constructor(code: string, message: string) {
    super(message, code, true)
  }
}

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
  /** Tokens of the frozen on-surface card, excluding a late non-surface summary. */
  readonly surfaceCardTokens?: number
  readonly sourceSpans: readonly (readonly [number, number])[]
  readonly rawTokens?: number
  readonly cardId?: string
  readonly childCardIds?: readonly string[]
  readonly descendantRanges?: readonly LodDescendantRange[]
  readonly mediaRefs?: readonly LodMediaRef[]
  readonly skills?: readonly LodSkillRef[]
  readonly files?: readonly LodFileRef[]
}

export interface Lod2CoverageImage {
  readonly mediaId: string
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

export interface Lod2CoverageParent {
  readonly seq: number
  readonly level: number
  readonly cardId?: string
  readonly sourceSpans: readonly (readonly [number, number])[]
}

export interface Lod2Coverage {
  readonly spans: readonly (readonly [number, number])[]
  readonly parentCards: readonly Lod2CoverageParent[]
  readonly images: readonly Lod2CoverageImage[]
  readonly skills: readonly Lod2CoverageSkill[]
  readonly files: readonly Lod2CoverageFile[]
}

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
  readonly prompt: string
  readonly coldPrompt: string
  readonly firstTargetCardId: string
  readonly lastTargetCardId: string
  readonly targetCount: number
  readonly inputTokens: number
  readonly sourceSpans: readonly (readonly [number, number])[]
  readonly parentFoldSeqs: readonly number[]
}

export interface RenderLod2Input {
  readonly level: number
  readonly parents: readonly Lod2Parent[]
  readonly parsed: Lod2ParsedOutput
  /** Stable short card id allocated by the session log, e.g. L2-1. */
  readonly cardId?: string
  /** Optional explicit content-addressed artifact id (defaults to content hash id). */
  readonly id?: string
  /** Session cwd used to canonicalize archive file refs; defaults to process cwd. */
  readonly cwd?: string
  /** Explicit workspace root; takes precedence over `cwd` when present. */
  readonly workspaceRoot?: string
  /** Additional temp roots excluded from archive file metadata. */
  readonly tempRoots?: readonly string[]
}

export interface Lod2ParsedOutput {
  readonly directives: readonly LodDirective[]
  readonly summary: string
}

export interface RenderedLod2Artifact {
  readonly artifact: LodArtifact
  readonly record: LodArtifactRecord
  readonly coverage: Lod2Coverage
  readonly inputTokens: number
  readonly cardTokens: number
  readonly thresholdTokens: number
  readonly cardId: string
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

/** Retained for model-prose safety: never emit literal legacy structural tags. */
export function escapeLod2Text(text: string): string {
  return text.replace(
    /<(\/?)(lod[1-9]\d*|directives|summary|coverage|images|manifest)([^>]*)>/gi,
    '&lt;$1$2$3&gt;',
  )
}

export function hashLodArtifactText(text: string): string {
  return createHash('sha256').update(text, 'utf8').digest('hex')
}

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

function normalizeSkills(raw: unknown): LodSkillRef[] {
  if (!Array.isArray(raw)) return []
  const result: LodSkillRef[] = []
  const seen = new Set<string>()
  for (const item of raw) {
    if (!isRecord(item) || !seqNumber(item.seq) || typeof item.name !== 'string' || item.name.trim().length === 0) continue
    const name = item.name.trim()
    if (seen.has(name)) continue
    seen.add(name)
    result.push({ seq: item.seq, name })
  }
  return result.sort((a, b) => a.seq - b.seq || (a.name < b.name ? -1 : a.name > b.name ? 1 : 0))
}

function normalizeFiles(raw: unknown, scope?: ArchiveFileScope): LodFileRef[] {
  return normalizeFileRefs(raw, scope)
}

function normalizeDescendantRanges(raw: unknown): LodDescendantRange[] {
  if (!Array.isArray(raw)) return []
  const result: LodDescendantRange[] = []
  const seen = new Set<number>()
  for (const item of raw) {
    if (!isRecord(item) || !Number.isSafeInteger(item.level) || (item.level as number) < 1) continue
    if (typeof item.firstId !== 'string' || typeof item.lastId !== 'string') continue
    const firstId = normalizeCardId(item.firstId)
    const lastId = normalizeCardId(item.lastId)
    if (firstId === undefined || lastId === undefined || seen.has(item.level as number)) continue
    seen.add(item.level as number)
    result.push({ level: item.level as number, firstId, lastId })
  }
  return result.sort((a, b) => b.level - a.level)
}

function normalizeDirectives(raw: unknown): LodDirective[] {
  if (!Array.isArray(raw)) return []
  const result: LodDirective[] = []
  for (const item of raw) {
    if (!isRecord(item) || typeof item.rule !== 'string' || item.rule.trim().length === 0) continue
    if (item.seq !== undefined && !seqNumber(item.seq)) continue
    result.push({ ...(item.seq === undefined ? {} : { seq: item.seq }), rule: item.rule.trim() })
  }
  return result
}

function validateParents(
  level: number,
  parents: readonly Lod2Parent[],
  scope?: ArchiveFileScope,
): Lod2Parent[] {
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
    if (parent.surfaceCardTokens !== undefined && !finiteNonNegative(parent.surfaceCardTokens)) {
      throw new Lod2InputError('parent fold ' + String(parent.seq) + ' has invalid surfaceCardTokens')
    }
    const cardId = normalizeCardId(parent.cardId)
    if (cardId === undefined) {
      throw new Lod2InputError('parent fold ' + String(parent.seq) + ' has no valid structured cardId')
    }
    normalized.push({
      seq: parent.seq,
      level: parent.level,
      text: parent.text,
      ...(parent.surfaceCardTokens === undefined ? {} : { surfaceCardTokens: parent.surfaceCardTokens }),
      sourceSpans: spans,
      cardId,
      ...(parent.rawTokens === undefined ? {} : { rawTokens: parent.rawTokens }),
      ...(Array.isArray(parent.childCardIds) ? { childCardIds: parent.childCardIds.filter((id): id is string => typeof id === 'string') } : {}),
      ...(parent.descendantRanges === undefined ? {} : { descendantRanges: normalizeDescendantRanges(parent.descendantRanges) }),
      ...(parent.mediaRefs === undefined ? {} : { mediaRefs: normalizeMediaRefs(parent.mediaRefs) }),
      ...(parent.skills === undefined ? {} : { skills: normalizeSkills(parent.skills) }),
      ...(parent.files === undefined ? {} : { files: normalizeFiles(parent.files, scope) }),
    })
  }
  return normalized
}

function rawEventContent(event: SessionEvent): readonly unknown[] {
  const data = event.data as unknown
  if (!isRecord(data)) return []
  if (event.type === 'user/message' && Array.isArray(data.content)) return data.content
  if ((event.type as string) === 'tool/ptc-dispatch' && Array.isArray(data.content)) return data.content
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
  for (const key of ['file_path', 'filePath', 'path', 'target_file', 'file'] as const) {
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

export interface Lod1AnchorCoverage {
  readonly images: readonly { readonly seq: number; readonly attachmentId: string; readonly mime?: string }[]
  readonly skills: readonly Lod2CoverageSkill[]
  readonly files: readonly Lod2CoverageFile[]
}

/** Deterministic raw-event anchors for one LOD1 coverage: images, skills, produced files. */
export function collectLod1Anchors(
  events: readonly SessionEvent[],
  spans: readonly Span[],
  scope?: ArchiveFileScope,
): Lod1AnchorCoverage {
  const images = new Map<string, { seq: number; attachmentId: string; mime?: string }>()
  const skills = new Map<string, Lod2CoverageSkill>()
  const files = new Map<string, Lod2CoverageFile>()
  const addImage = (seq: number, attachmentId: string, mime?: string): void => {
    const existing = images.get(attachmentId)
    if (existing === undefined || seq < existing.seq) {
      images.set(attachmentId, { seq, attachmentId, ...(mime !== undefined && mime.length > 0 ? { mime } : {}) })
    } else if (seq === existing.seq && existing.mime === undefined && mime !== undefined && mime.length > 0) {
      images.set(attachmentId, { ...existing, mime })
    }
  }
  const addSkill = (seq: number, name: string): void => {
    const clean = name.trim()
    if (!seqNumber(seq) || clean.length === 0) return
    const existing = skills.get(clean)
    if (existing === undefined || seq < existing.seq) skills.set(clean, { seq, name: clean })
  }
  const addFile = (seq: number, path: string): void => {
    const clean = normalizeArchiveFilePath(path, scope)
    if (!seqNumber(seq) || clean === undefined || isTemporaryArchiveFilePath(clean, scope)) return
    const existing = files.get(clean)
    if (existing === undefined || seq < existing.seq) files.set(clean, { seq, path: clean })
  }
  for (const [start, end] of spans) {
    for (let seq = Math.max(0, start); seq <= end; seq += 1) {
      const event = events[seq]
      if (event === undefined) continue
      for (const block of rawEventContent(event)) {
        if (!isRecord(block) || block.type !== 'image' || !isRecord(block.attachment)) continue
        const attachmentId = block.attachment.attachmentId
        const mediaType = block.attachment.mediaType
        if (typeof attachmentId !== 'string' || attachmentId.length === 0) continue
        addImage(seq, attachmentId, typeof mediaType === 'string' ? mediaType : undefined)
      }
      if (event.type === 'user/message') {
        const data = event.data as unknown
        if (isRecord(data) && isRecord(data.source) && data.source.kind === 'skill-invocation') {
          addSkill(seq, typeof data.source.name === 'string' ? data.source.name : 'skill')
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
          addSkill(seq, skillName)
          continue
        }
        if (isReadOnlyToolName(name)) continue
        for (const path of toolPaths(name, args)) addFile(seq, path)
      }
    }
  }
  return {
    images: [...images.values()].sort((a, b) => a.seq - b.seq || (a.attachmentId < b.attachmentId ? -1 : 1)),
    skills: [...skills.values()].sort((a, b) => a.seq - b.seq || (a.name < b.name ? -1 : a.name > b.name ? 1 : 0)),
    files: sortArchiveFileRefs([...files.values()]),
  }
}

/**
 * Collect and validate the exact frozen parent cards named by a pre-bake request.
 * All structured metadata is read directly from data.source.
 */
export function collectLod2Parents(
  events: readonly SessionEvent[],
  request: Lod2RequestInfo,
  scope?: ArchiveFileScope,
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
    if (source.kind === 'ctxlod-segment' || source.stage === 'in-turn-segment') {
      throw new Lod2InputError('event seq ' + String(seq) + ' is an interim ctxlod-segment, not a formal LOD parent')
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
    const cardId = normalizeCardId(source.cardId)
    if (cardId === undefined) {
      throw new Lod2InputError('parent fold seq ' + String(seq) + ' has no structured cardId')
    }
    let text = eventUserText(event)
    // This is the actual frozen card cost the solver sees. A late sidecar
    // summary is not on the surface yet, so it must not raise the 85% gate:
    // doing so could accept a card the solver then rejects forever.
    const surfaceCardTokens = estimateTokens(text)
    if (level === 1 && source.hasTurnSummary !== true) {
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
      surfaceCardTokens,
      sourceSpans: spans,
      rawTokens: source.rawTokens,
      cardId,
      childCardIds: Array.isArray(source.childCardIds) ? source.childCardIds.filter((id): id is string => typeof id === 'string') : [],
      descendantRanges: normalizeDescendantRanges(source.descendantRanges),
      mediaRefs: normalizeMediaRefs(source.mediaRefs),
      skills: normalizeSkills(source.skills),
      files: normalizeFiles(source.files, scope),
    })
  }
  const expected = normalizeSourceSpans(request.sourceSpans)
  const actual = normalizeSourceSpans(parents.flatMap(parent => parent.sourceSpans))
  if (!sameSpans(actual, expected)) {
    throw new Lod2InputError('parent folds do not exactly cover the pre-bake request sourceSpans')
  }
  return parents
}

/** Validate parent ids and derive deterministic short-id range summaries. */
export function buildDescendantRanges(level: number, parents: readonly Lod2Parent[]): LodDescendantRange[] {
  const ranges: LodDescendantRange[] = []
  for (let lower = level - 1; lower >= 1; lower -= 1) {
    const ids: string[] = []
    for (const parent of parents) {
      if (parent.level === lower && parent.cardId !== undefined) {
        ids.push(parent.cardId)
        continue
      }
      const range = parent.descendantRanges?.find(item => item.level === lower)
      if (range !== undefined) ids.push(range.firstId, range.lastId)
    }
    if (ids.length > 0) ranges.push({ level: lower, firstId: ids[0] as string, lastId: ids[ids.length - 1] as string })
  }
  return ranges
}

export function buildLod2Prompt(input: Lod2PromptInput): Lod2Prompt {
  const parents = validateParents(input.targetLevel, input.parents)
  const targetLevel = input.targetLevel
  const parentLevel = targetLevel - 1
  const recursive = targetLevel >= 3
  const firstTargetCardId = parents[0]?.cardId as string
  const lastTargetCardId = parents[parents.length - 1]?.cardId as string
  const prompt = renderTemplate(LOD2_SUMMARY_TEMPLATE, {
    firstTargetCardId,
    lastTargetCardId,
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
    firstTargetCardId,
    lastTargetCardId,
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
const LOD2_CORE_SECTIONS = [
  LOD2_DIRECTIVE_SECTION,
  LOD2_OVERVIEW_SECTION,
  LOD2_STAGES_SECTION,
] as const
const LOD2_SECTION_RANK = new Map<string, number>(LOD2_REQUIRED_SECTIONS.map((title, index) => [title, index]))
type Lod2SectionKey = 'directives' | 'overview' | 'stages' | 'open'
const LOD2_SECTION_ALIASES = new Map<string, { readonly key: Lod2SectionKey; readonly title: string }>([
  [LOD2_DIRECTIVE_SECTION, { key: 'directives', title: LOD2_DIRECTIVE_SECTION }],
  ['阶段约定与约束', { key: 'directives', title: LOD2_DIRECTIVE_SECTION }],
  [LOD2_OVERVIEW_SECTION, { key: 'overview', title: LOD2_OVERVIEW_SECTION }],
  [LOD2_STAGES_SECTION, { key: 'stages', title: LOD2_STAGES_SECTION }],
  [LOD2_OPEN_SECTION, { key: 'open', title: LOD2_OPEN_SECTION }],
  ['阶段未决事项', { key: 'open', title: LOD2_OPEN_SECTION }],
])

interface ParsedMarkdownSection {
  readonly title: string
  readonly body: string
}

/** Normalize harmless heading decoration/enumeration/full-width punctuation. */
function normalizeLod2Heading(rawTitle: string): string {
  let title = rawTitle.normalize('NFKC').trim()
  title = title.replace(/\s+#+\s*$/, '')
  const trimWrappers = (): void => {
    const pairs: Readonly<Record<string, string>> = {
      '(': ')', '[': ']', '{': '}', '*': '*', '_': '_', '`': '`', '~': '~',
      '"': '"', "'": "'", '“': '”', '‘': '’', '「': '」', '『': '』',
      '【': '】', '<': '>', '《': '》',
    }
    while (title.length >= 2) {
      const expected = pairs[title[0] as string]
      if (expected === undefined || title[title.length - 1] !== expected) break
      title = title.slice(1, -1).trim()
    }
  }
  const trimPunctuation = (): void => {
    title = title.replace(/[：:。.!！?？]+$/, '')
  }
  trimPunctuation()
  trimWrappers()
  trimPunctuation()
  title = title.replace(/^第\s*[0-9一二三四五六七八九十百]+\s*[章节部分]?\s*[、.．:：\-—]?\s*/, '')
  title = title.replace(/^[（(\[【]?\s*(?:[0-9]+(?:\.[0-9]+)*|[一二三四五六七八九十百]+)\s*[）)\]】]?\s*[、.．:：\-—]\s*/, '')
  trimWrappers()
  title = title.replace(/\s+/g, '')
  trimPunctuation()
  trimWrappers()
  return title
}

/** Drop a model-echoed time anchor suffix such as `（截至 L2-1；...）`. */
function withoutLod2AnchorSuffix(normalizedTitle: string): string {
  let title = normalizedTitle
  while (/\([^()]*\)$/.test(title)) title = title.replace(/\([^()]*\)$/, '')
  return title
}

function lod2SectionOf(normalizedTitle: string): { readonly key: Lod2SectionKey; readonly title: string } | undefined {
  let candidate = normalizedTitle
  for (let pass = 0; pass < 4; pass += 1) {
    const direct = LOD2_SECTION_ALIASES.get(candidate)
    if (direct !== undefined) return direct
    // Strip an echoed time anchor first, then paired decorations that enclosed
    // it (e.g. `**约束**（截至 L1-3）`), and finally a newly exposed anchor.
    const next = normalizeLod2Heading(withoutLod2AnchorSuffix(candidate))
    if (next === candidate) break
    candidate = next
  }
  return LOD2_SECTION_ALIASES.get(candidate)
}

function parseLod2Sections(text: string): ParsedMarkdownSection[] {
  const lines = text.replace(/\r\n/g, '\n').split('\n')
  const sections: Array<{ title: string; lines: string[] }> = []
  const seen = new Set<string>()
  let lastRank = -1
  let current: { title: string; lines: string[] } | undefined
  let fenceChar: string | undefined
  let fenceLength = 0
  for (const line of lines) {
    if (fenceChar !== undefined) {
      const closing = /^\s{0,3}(`{3,}|~{3,})\s*$/.exec(line)
      if (closing !== null && closing[1]?.[0] === fenceChar && closing[1].length >= fenceLength) {
        fenceChar = undefined
        fenceLength = 0
      }
      current?.lines.push(line)
      continue
    }
    const opening = /^\s{0,3}(`{3,}|~{3,})(.*)$/.exec(line)
    if (opening !== null && current !== undefined
      && (opening[1]?.[0] !== '`' || !(opening[2] ?? '').includes('`'))) {
      fenceChar = opening[1]?.[0]
      fenceLength = opening[1]?.length ?? 0
      current.lines.push(line)
      continue
    }
    if (/^\s{0,3}#(?!#)/.test(line)) {
      throw new Lod2OutputError('LOD2_OUTPUT_INVALID_MARKDOWN', 'unexpected level-1 Markdown heading in LOD2+ output')
    }
    const heading = /^\s{0,3}(#{2,3})\s*(.+?)\s*$/.exec(line)
    if (heading !== null) {
      const level = (heading[1] as string).length
      const rawTitle = heading[2] as string
      const normalizedTitle = normalizeLod2Heading(rawTitle)
      if (/^归档索引(?:\s*[（(][^()]*[）)])?$/.test(normalizedTitle)) {
        throw new Lod2OutputError('LOD2_OUTPUT_ARCHIVE_INDEX_FORBIDDEN', 'model output must not author the generated archive index')
      }
      const descriptor = lod2SectionOf(normalizedTitle)
      if (descriptor !== undefined) {
        const rank = LOD2_SECTION_RANK.get(descriptor.title) as number
        if (seen.has(descriptor.key)) {
          throw new Lod2OutputError('LOD2_OUTPUT_INVALID_MARKDOWN', 'duplicate LOD2+ section "' + normalizedTitle + '"')
        }
        if (rank < lastRank) {
          throw new Lod2OutputError('LOD2_OUTPUT_INVALID_MARKDOWN', 'LOD2+ sections must stay in canonical order')
        }
        seen.add(descriptor.key)
        lastRank = rank
        if (current !== undefined) sections.push(current)
        current = { title: descriptor.title, lines: [] }
        continue
      }
      if (level === 2) {
        throw new Lod2OutputError('LOD2_OUTPUT_INVALID_MARKDOWN', 'unexpected level-2 heading in LOD2+ output: ' + rawTitle.trim())
      }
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
  if (sections.length === 0) return []
  const present = new Set(sections.map(section => section.title))
  for (const required of LOD2_CORE_SECTIONS) {
    if (!present.has(required)) {
      throw new Lod2OutputError('LOD2_OUTPUT_INVALID_MARKDOWN', 'missing required LOD2+ section "' + required + '"')
    }
  }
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
    || /^LOD[1-9]\d*级(?:阶段)?归档[，,]\s*id[:：]/i.test(rule)
    || /^原始步骤seq范围[:：]/i.test(rule)
    || /^下级LOD[1-9]\d*范围[:：]/i.test(rule)
    || /^归档索引$/i.test(rule)
    || /^操作索引$/i.test(rule)
    || /^已读：/.test(rule)
    || /^媒体：\[M-[1-9]\d*\]/.test(rule)
    || /^关键文件：/.test(rule)
    || /^技能调用：/.test(rule)
}

function isNoneBody(body: string): boolean {
  return /^(?:无|none|无。|\(无\)|（无）)$/i.test(body.trim())
}

function parseDirectiveSection(body: string): LodDirective[] {
  const normalized = body.replace(/\r\n/g, '\n').trim()
  if (normalized.length === 0) return []
  if (isNoneBody(normalized)) return []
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
  const directives: LodDirective[] = []
  for (const rawItem of rawItems) {
    let rule = rawItem.trim()
    if (rule.length === 0 || isNoneBody(rule)) continue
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
 * Parse the model's four-section Chinese Markdown storyline. Headings may use
 * ## or ### with harmless decoration/numbering; the final open-items section
 * may be omitted (treated as none) and is omitted from the summary when '无'.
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
  if (/(?:^|\n)\s{0,3}#{2,3}\s*(?:[*_`~【】\[\]「」『』]*)\s*归档索引\s*(?:[（(][^\n]*[）)])?\s*(?:\n|$)/.test(text)) {
    throw new Lod2OutputError('LOD2_OUTPUT_ARCHIVE_INDEX_FORBIDDEN', 'model output must not author the generated archive index')
  }
  const sections = parseLod2Sections(text)
  const byTitle = new Map(sections.map(section => [section.title, section]))
  for (const expected of LOD2_CORE_SECTIONS) {
    const actual = byTitle.get(expected)
    if (actual === undefined) {
      throw new Lod2OutputError('LOD2_OUTPUT_INVALID_MARKDOWN', 'missing required section "' + expected + '"')
    }
    if (actual.body.trim().length === 0) {
      throw new Lod2OutputError('LOD2_OUTPUT_INVALID_MARKDOWN', 'required section "' + expected + '" is empty')
    }
  }
  const open = byTitle.get(LOD2_OPEN_SECTION)
  if (open !== undefined && open.body.trim().length === 0) {
    throw new Lod2OutputError('LOD2_OUTPUT_INVALID_MARKDOWN', 'section "' + LOD2_OPEN_SECTION + '" is empty')
  }
  const directives = parseDirectiveSection((byTitle.get(LOD2_DIRECTIVE_SECTION) as ParsedMarkdownSection).body)
  const kept = [
    byTitle.get(LOD2_OVERVIEW_SECTION) as ParsedMarkdownSection,
    byTitle.get(LOD2_STAGES_SECTION) as ParsedMarkdownSection,
    ...(open === undefined ? [] : [open]),
  ].filter(section => !(section.title === LOD2_OPEN_SECTION && isNoneBody(section.body)))
  const summary = kept.map(section => '### ' + section.title + '\n' + section.body).join('\n\n')
  if (summary.trim().length === 0) {
    throw new Lod2OutputError('LOD2_OUTPUT_INVALID_MARKDOWN', 'LOD2+ summary sections are empty')
  }
  return { directives, summary }
}

/** Backward-compatible descriptive alias for callers using the Markdown parser name. */
export function parseLod2Markdown(raw: string): Lod2ParsedOutput {
  return parseLod2Output(raw)
}

function validateParsedOutput(value: unknown): Lod2ParsedOutput {
  if (!isRecord(value) || !Array.isArray(value.directives) || typeof value.summary !== 'string'
    || value.summary.trim().length === 0) {
    throw new Lod2OutputError('LOD2_OUTPUT_INVALID_MARKDOWN', 'parsed LOD2+ output must contain directives and a non-empty summary')
  }
  const directives: LodDirective[] = []
  for (const raw of value.directives) {
    if (!isRecord(raw) || typeof raw.rule !== 'string' || raw.rule.trim().length === 0) {
      throw new Lod2OutputError('LOD2_OUTPUT_INVALID_MARKDOWN', 'each directive must have a non-empty rule')
    }
    if (raw.seq !== undefined && !seqNumber(raw.seq)) {
      throw new Lod2OutputError('LOD2_OUTPUT_INVALID_MARKDOWN', 'directive seq must be a non-negative safe integer when present')
    }
    directives.push({
      ...(raw.seq !== undefined ? { seq: raw.seq as number } : {}),
      rule: raw.rule.trim(),
    })
  }
  return { directives, summary: value.summary.trim() }
}

export const MAX_LOD2_COVERAGE_FILES = 12
export const MAX_LOD2_COVERAGE_SKILLS = 12

/** Build coverage purely from frozen parent structured metadata. */
export function buildLod2Coverage(
  parents: readonly Lod2Parent[],
  scope?: ArchiveFileScope,
): Lod2Coverage {
  const spans = normalizeSourceSpans(parents.flatMap(parent => parent.sourceSpans))
  const images = new Map<string, Lod2CoverageImage>()
  const skills = new Map<string, Lod2CoverageSkill>()
  const files = new Map<string, Lod2CoverageFile>()
  const covered = (seq: number): boolean => spans.some(([start, end]) => seq >= start && seq <= end)
  const addImage = (image: LodMediaRef): void => {
    const existing = images.get(image.attachmentId)
    if (existing === undefined || image.seq < existing.seq) {
      images.set(image.attachmentId, {
        mediaId: image.mediaId,
        seq: image.seq,
        attachmentId: image.attachmentId,
        ...(image.mime === undefined ? {} : { mime: image.mime }),
      })
    } else if (image.seq === existing.seq && existing.mime === undefined && image.mime !== undefined) {
      images.set(image.attachmentId, { ...existing, mime: image.mime })
    }
  }
  const addSkill = (skill: LodSkillRef): void => {
    const existing = skills.get(skill.name)
    if (existing === undefined || skill.seq < existing.seq) skills.set(skill.name, { seq: skill.seq, name: skill.name })
  }
  const addFile = (file: LodFileRef): void => {
    const path = normalizeArchiveFilePath(file.path, scope)
    if (path === undefined || isTemporaryArchiveFilePath(path, scope) || !covered(file.seq)) return
    const existing = files.get(path)
    if (existing === undefined || file.seq < existing.seq) files.set(path, { seq: file.seq, path })
  }
  for (const parent of parents) {
    for (const image of parent.mediaRefs ?? []) addImage(image)
    for (const skill of parent.skills ?? []) addSkill(skill)
    for (const file of parent.files ?? []) addFile(file)
  }
  return {
    spans: spans.map(span => [span[0], span[1]] as const),
    parentCards: parents.map(parent => ({
      seq: parent.seq,
      level: parent.level,
      ...(parent.cardId === undefined ? {} : { cardId: parent.cardId }),
      sourceSpans: parent.sourceSpans.map(span => [span[0], span[1]] as const),
    })),
    images: [...images.values()]
      .filter(image => covered(image.seq))
      .sort((a, b) => a.seq - b.seq || (a.attachmentId < b.attachmentId ? -1 : 1)),
    skills: [...skills.values()]
      .filter(skill => covered(skill.seq))
      .sort((a, b) => a.seq - b.seq || (a.name < b.name ? -1 : a.name > b.name ? 1 : 0))
      .slice(0, MAX_LOD2_COVERAGE_SKILLS),
    files: sortArchiveFileRefs([...files.values()]).slice(0, MAX_LOD2_COVERAGE_FILES),
  }
}

function spanRangeText(min: number, max: number): string {
  return String(min) + '-' + String(max)
}

function renderArchiveIndex(coverage: Lod2Coverage): string[] {
  const lines: string[] = []
  for (const media of coverage.images) {
    lines.push('- 媒体：[' + media.mediaId + ']（' + (media.mime ?? 'unknown') + '）')
  }
  for (const file of coverage.files) lines.push('- 关键文件：' + file.path)
  for (const skill of coverage.skills) lines.push('- 技能：' + skill.name)
  return lines
}

/**
 * The card format template owns the literal time-anchored directives heading
 * and archive-index heading. Remove optional blocks absent from this card so
 * an absent section never leaves blank lines or unresolved placeholders.
 */
function expandLod2FormatBlocks(
  template: string,
  included: { readonly directives: boolean; readonly archiveIndex: boolean },
): string {
  return template.replace(
    /\{\{#if (directives|archiveIndex)\}\}([\s\S]*?)\{\{\/if\}\}/g,
    (_match, name: string, body: string) => {
      if (name === 'directives') return included.directives ? body : ''
      if (name === 'archiveIndex') return included.archiveIndex ? body : ''
      return ''
    },
  )
}

function lod2DirectiveHeading(lastParentId: string): string {
  return '阶段约定与约束（截至 ' + lastParentId + '；如后续归档有更新，以后续为准）'
}

function lod2OpenItemsHeading(lastParentId: string): string {
  return '阶段未决事项（截至 ' + lastParentId + '）'
}

/**
 * Rewrite only the time-sensitive H3 section headings in the model summary.
 * New anchored headings from another pass are normalized to this card's
 * actual last direct parent id; ordinary H4 stage milestones remain intact.
 */
function renderLod2Summary(summary: string, lastParentId: string): string {
  return summary.replace(/\r\n/g, '\n').split('\n').map(line => {
    const heading = /^(\s{0,3})(#{2,3})\s+(.+?)\s*$/.exec(line)
    if (heading === null) return line
    const normalized = normalizeLod2Heading(heading[3] as string)
    const section = lod2SectionOf(normalized)
    if (section?.key === 'directives') return '### ' + lod2DirectiveHeading(lastParentId)
    if (section?.key === 'open') return '### ' + lod2OpenItemsHeading(lastParentId)
    return line
  }).join('\n')
}

/**
 * Render one immutable LOD2+ pure-Markdown card. Model output supplies only
 * directives + narrative; coverage/index are rebuilt from structured parents.
 */
export function renderLod2Artifact(input: RenderLod2Input): RenderedLod2Artifact {
  const parents = validateParents(input.level, input.parents, input)
  const parsed = validateParsedOutput(input.parsed)
  const coverage = buildLod2Coverage(parents, input)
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
  let cardId: string | undefined
  if (input.cardId === undefined) cardId = formatCardId(input.level, 1)
  else {
    cardId = normalizeCardId(input.cardId)
    if (cardId === undefined) throw new Lod2InputError('explicit cardId must match L{n}-{n}, e.g. L2-1')
  }
  const coveredMin = sourceSpans[0]?.[0] ?? 0
  const coveredMax = sourceSpans[sourceSpans.length - 1]?.[1] ?? 0
  const seqRange = spanRangeText(coveredMin, coveredMax)
  const descendantRanges = buildDescendantRanges(input.level, parents)
  const descendantLine = descendantRanges.map(range =>
    '下级LOD' + String(range.level) + '范围：' + (range.firstId === range.lastId
      ? range.firstId
      : range.firstId + ' - ' + range.lastId)).join('，')
  const lastParentId = parents[parents.length - 1]?.cardId as string
  const directivesBody = parsed.directives.map(directive =>
    '- ' + (directive.seq === undefined ? '' : '[seq=' + String(directive.seq) + '] ')
      + escapeNestedArchiveBoundaries(escapeLod2Text(directive.rule))).join('\n')
  const summaryBody = renderLod2Summary(
    escapeNestedArchiveBoundaries(escapeLod2Text(parsed.summary)),
    lastParentId,
  )
  const indexLines = renderArchiveIndex(coverage)
  const archiveIndexBody = indexLines.join('\n')
  const template = expandLod2FormatBlocks(LOD2_CARD_TEMPLATE, {
    directives: parsed.directives.length > 0,
    archiveIndex: indexLines.length > 0,
  })
  const text = renderTemplate(template, {
    levelNumber: input.level,
    cardId,
    descendantLine,
    seqRange,
    lastParentId,
    directivesBody,
    summaryBody,
    archiveIndexBody,
  }, 'formats/lod2-card.txt')

  const inputTokens = parents.reduce((sum, parent) =>
    sum + (parent.surfaceCardTokens ?? estimateTokens(parent.text)), 0)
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
  const childCardIds = parents.map(parent => parent.cardId as string)
  const mediaRefs: LodMediaRef[] = coverage.images.map(image => ({
    mediaId: image.mediaId,
    seq: image.seq,
    attachmentId: image.attachmentId,
    ...(image.mime === undefined ? {} : { mime: image.mime }),
  }))
  const artifact: LodArtifact = {
    id,
    level: input.level,
    text,
    cardTokens,
    rawTokens,
    sourceSpans: spans,
    parentFoldSeqs,
    cardId,
    childCardIds,
    descendantRanges,
    mediaRefs,
    skills: coverage.skills,
    files: coverage.files,
    directives: parsed.directives.map(directive => ({ ...directive })),
    summary: parsed.summary,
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
    cardId,
    childCardIds,
    descendantRanges,
    mediaRefs,
    skills: coverage.skills,
    files: coverage.files,
    directives: artifact.directives ?? [],
    summary: parsed.summary,
  }
  return { artifact, record, coverage, inputTokens, cardTokens, thresholdTokens, cardId }
}

/** Validate one untrusted persisted higher-LOD sidecar record. */
export function parseLodArtifactRecord(value: unknown, scope?: ArchiveFileScope): LodArtifactRecord | undefined {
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
  const cardId = normalizeCardId(value.cardId)
  if (cardId === undefined) return undefined
  if (!Array.isArray(value.childCardIds) || value.childCardIds.some(id => normalizeCardId(id) === undefined)) return undefined
  const childCardIds = value.childCardIds.map(id => normalizeCardId(id) as string)
  const descendantRanges = normalizeDescendantRanges(value.descendantRanges)
  const mediaRefs = normalizeMediaRefs(value.mediaRefs)
  const skills = normalizeSkills(value.skills)
  const files = normalizeFiles(value.files, scope)
  if (!Array.isArray(value.directives)) return undefined
  const directives: LodDirective[] = []
  for (const raw of value.directives) {
    if (!isRecord(raw) || typeof raw.rule !== 'string' || raw.rule.trim().length === 0) return undefined
    if (raw.seq !== undefined && !seqNumber(raw.seq)) return undefined
    directives.push({ ...(raw.seq === undefined ? {} : { seq: raw.seq }), rule: raw.rule.trim() })
  }
  if (typeof value.summary !== 'string' || value.summary.trim().length === 0) return undefined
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
    cardId,
    childCardIds,
    descendantRanges,
    mediaRefs,
    skills,
    files,
    directives,
    summary: value.summary,
  }
}

export function lodArtifactFromRecord(record: LodArtifactRecord): LodArtifact {
  return {
    id: record.id,
    level: record.level,
    text: record.text,
    cardTokens: record.cardTokens,
    rawTokens: record.rawTokens,
    sourceSpans: record.sourceSpans.map(span => [span[0], span[1]] as [number, number]),
    parentFoldSeqs: [...record.parentFoldSeqs],
    ...(record.cardId === undefined ? {} : { cardId: record.cardId }),
    ...(record.childCardIds === undefined ? {} : { childCardIds: [...record.childCardIds] }),
    ...(record.descendantRanges === undefined ? {} : { descendantRanges: record.descendantRanges.map(range => ({ ...range })) }),
    ...(record.mediaRefs === undefined ? {} : { mediaRefs: record.mediaRefs.map(ref => ({ ...ref })) }),
    ...(record.skills === undefined ? {} : { skills: record.skills.map(skill => ({ ...skill })) }),
    ...(record.files === undefined ? {} : { files: record.files.map(file => ({ ...file })) }),
    ...(record.directives === undefined ? {} : { directives: record.directives.map(directive => ({ ...directive })) }),
    ...(record.summary === undefined ? {} : { summary: record.summary }),
  }
}
