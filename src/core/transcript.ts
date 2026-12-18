/**
 * Deterministic LOD1 transcript builder. Renders pure native Markdown while
 * preserving human/assistant/subagent and outbound prompt bodies verbatim.
 * Mechanical tool activity is summarized in chronological operation-index
 * blocks, so a mid-turn user message keeps its true before/after position.
 */

import type { SessionEvent } from '@deepseek-ai/dsh-session'
import { lodLevelOfKind, type LodMediaRef } from '../types.js'
import { estimateTokens } from './tokens.js'
import {
  buildMediaRegistry,
  imageAttachmentOf,
  inlineMediaPlaceholder,
  type MediaRegistry,
} from './card-meta.js'
import {
  MESSAGE_TOOLS,
  ToolAnchorBuilder,
} from './tools-anchor.js'

export interface OmittedMetrics {
  reasoningTokens: number
  toolArgsTokens: number
  toolOutTokens: number
  imageCount: number
}

export interface TranscriptImage {
  readonly seq: number
  readonly attachmentId: string
  readonly mediaType: string
  readonly mediaId: string
  readonly name?: string
}

export interface TranscriptBuild {
  readonly lines: string[]
  readonly images: TranscriptImage[]
  readonly mediaRefs: LodMediaRef[]
  readonly metrics: OmittedMetrics
}

/** Periodic injected reminders are omitted from LOD1 body; other contexts keep anchors. */
export const PERIODIC_REMINDER_KINDS: ReadonlySet<string> = new Set([
  'time-context',
  'runtime-context',
  'ptc-mode',
  'repeat-tool-reminder',
  'todo-reminder',
  'latest-reminder',
  'skill-catalog',
  'user-approval',
])

/**
 * Bounded wrapper trailer removal: anchored to the very end, one line, at most
 * 300 non-newline chars after a short lead. Never uses a greedy [\s\S]* matcher.
 */
export const DELEGATION_TRAILER = /(?:\r?\n){1,2}(?:When you finish[^\n]{0,260}(?:send_message|report|reply|respond)[^\n]{0,40}|Use [\x60]?send_message[\x60]?[^\n]{0,300}|You can reply[^\n]{0,300}|To reply[^\n]{0,300}|Reply (?:to|using)[^\n]{0,300})\s*$/i

export const AGENT_MESSAGE_PREFIX = /^Agent (.+?) sent a message:[ \t]*(?:\r?\n)?/
export const SUBAGENT_SETTLED_PREFIX = /^Background subagent (.+?) (?:finished|was stopped|ran out of room|declined|failed|ended)\b[^\n]*(?:(?:\r?\n)+|$)/
export const CLOSING_MESSAGE_LABEL = /^(?:\s*\r?\n)*[ \t]*Its closing message:[ \t]*(?:\r?\n)?/

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function oneLine(text: string, maxChars = 160): string {
  const clean = text.replace(/\s+/g, ' ').trim()
  return clean.length <= maxChars ? clean : clean.slice(0, Math.max(0, maxChars - 1)) + '…'
}

function textStrings(blocks: readonly unknown[]): string[] {
  const texts: string[] = []
  for (const block of blocks) {
    if (isRecord(block) && block.type === 'text' && typeof block.text === 'string') texts.push(block.text)
  }
  return texts
}

function joinTextBlocks(texts: readonly string[]): string {
  return texts.join('\n')
}

function blockDigest(blocks: readonly unknown[]): string {
  const parts: string[] = []
  for (const block of blocks) {
    if (!isRecord(block)) continue
    const type = typeof block.type === 'string' ? block.type : 'unknown'
    if (type === 'tool-addition' || type === 'tool-removal') {
      parts.push(type + ':' + String(block.toolName ?? '?'))
    } else if (type === 'tool-call') {
      parts.push('tool-call:' + String(block.name ?? '?'))
    } else {
      parts.push(type)
    }
  }
  return parts.join(',') || 'empty'
}

export function stripAgentMessage(blocks: readonly unknown[]): { name: string; text: string } {
  const texts = textStrings(blocks)
  let name = 'agent'
  const first = texts[0]
  if (first !== undefined) {
    const match = AGENT_MESSAGE_PREFIX.exec(first)
    if (match !== null) {
      name = (match[1] ?? 'agent').trim() || 'agent'
      const rest = first.slice(match[0].length)
      if (rest.trim().length === 0) texts.shift()
      else texts[0] = rest
    }
  }
  let text = joinTextBlocks(texts)
  text = text.replace(DELEGATION_TRAILER, '')
  return { name, text }
}

export function stripSubagentSettlement(blocks: readonly unknown[], fallbackName = 'subagent'): { name: string; text: string } {
  const texts = textStrings(blocks)
  let name: string | undefined
  const first = texts[0]
  if (first !== undefined) {
    const match = SUBAGENT_SETTLED_PREFIX.exec(first)
    if (match !== null) {
      name = (match[1] ?? '').trim()
      const rest = first.slice(match[0].length)
      if (rest.trim().length === 0) texts.shift()
      else texts[0] = rest
    }
  }
  let closingLabelStripped = false
  for (let index = 0; index < texts.length; index += 1) {
    const current = texts[index]!
    if (current.trim() === 'Its closing message:') {
      texts.splice(index, 1)
      closingLabelStripped = true
      break
    }
    if (CLOSING_MESSAGE_LABEL.test(current)) {
      texts[index] = current.replace(CLOSING_MESSAGE_LABEL, '')
      closingLabelStripped = true
      break
    }
  }
  if (!closingLabelStripped) {
    // No label present: preserve all remaining text exactly.
  }
  return { name: name !== undefined && name.length > 0 ? name : fallbackName, text: joinTextBlocks(texts) }
}

function contentOfMessage(data: unknown): readonly unknown[] {
  if (!isRecord(data)) return []
  if (Array.isArray(data.content)) return data.content
  if (isRecord(data.message) && Array.isArray(data.message.content)) return data.message.content
  return []
}

function userContent(data: unknown): readonly unknown[] {
  if (!isRecord(data) || !Array.isArray(data.content)) return []
  return data.content
}

function userSource(data: unknown): Record<string, unknown> {
  if (!isRecord(data) || !isRecord(data.source)) return {}
  return data.source
}

function sourceKindOf(source: Record<string, unknown>): string | undefined {
  return typeof source.kind === 'string' ? source.kind : undefined
}

function reasoningTokensOf(blocks: readonly unknown[]): number {
  let total = 0
  for (const block of blocks) {
    if (isRecord(block) && block.type === 'reasoning' && typeof block.text === 'string') total += estimateTokens(block.text)
  }
  return total
}

function resultCallIdOf(event: SessionEvent): string | undefined {
  if (event.type !== 'tool/result') return undefined
  const data = event.data as unknown
  if (!isRecord(data) || !isRecord(data.message)) return undefined
  if (typeof data.message.toolCallId === 'string' && data.message.toolCallId.length > 0) {
    return data.message.toolCallId
  }
  if (isRecord(data.message.source) && typeof data.message.source.callId === 'string' && data.message.source.callId.length > 0) {
    return data.message.source.callId
  }
  return undefined
}

function isErrorResultOf(event: SessionEvent): boolean {
  if (event.type !== 'tool/result') return false
  const data = event.data as unknown
  return isRecord(data) && isRecord(data.message) && data.message.isError === true
}

function toolCallData(event: SessionEvent): { name: string; callId?: string; arguments: string } {
  const data = (event.type === 'tool/call' ? event.data : {}) as unknown
  if (!isRecord(data)) return { name: 'tool', arguments: '' }
  return {
    name: typeof data.name === 'string' && data.name.length > 0 ? data.name : 'tool',
    ...(typeof data.callId === 'string' ? { callId: data.callId } : {}),
    arguments: typeof data.arguments === 'string' ? data.arguments : JSON.stringify(data.arguments ?? ''),
  }
}

function parseArgs(argumentsRaw: string): Record<string, unknown> {
  try {
    const parsed: unknown = JSON.parse(argumentsRaw)
    return isRecord(parsed) ? parsed : {}
  } catch {
    return {}
  }
}

function argText(args: Record<string, unknown>, key: string): string | undefined {
  const value = args[key]
  return typeof value === 'string' ? value : undefined
}

function declaredReadOnly(data: unknown): boolean | undefined {
  if (!isRecord(data)) return undefined
  for (const key of ['readOnly', 'read_only', 'isReadOnly', 'is_read_only', 'readOnlyHint'] as const) {
    if (typeof data[key] === 'boolean') return data[key] as boolean
  }
  const annotations = data.annotations
  if (isRecord(annotations) && typeof annotations.readOnlyHint === 'boolean') return annotations.readOnlyHint
  return undefined
}

export function imagePlaceholder(image: TranscriptImage): string {
  return inlineMediaPlaceholder(image.mediaId)
}

export interface TranscriptOptions {
  readonly mediaRegistry?: MediaRegistry
  /** Optional pre-processing (e.g. archive dedupe) before role-label safety quoting. */
  readonly transformText?: (text: string) => string
}

/**
 * Build ordered pure-Markdown LOD1 body lines from raw events already selected
 * by source spans. Input order must be ascending seq and contain each event once.
 */
export function buildTranscript(events: readonly SessionEvent[], options: TranscriptOptions = {}): TranscriptBuild {
  const lines: string[] = []
  const indexLines: string[] = []
  const anchors = new ToolAnchorBuilder()
  const metrics: OmittedMetrics = { reasoningTokens: 0, toolArgsTokens: 0, toolOutTokens: 0, imageCount: 0 }
  const registry = options.mediaRegistry ?? buildMediaRegistry(events)
  const images: TranscriptImage[] = []
  const mediaRefs: LodMediaRef[] = []
  const seenAttachments = new Set<string>()
  const displayedAttachments = new Set<string>()
  const failureWatchedCalls = new Map<string, { name: string; seq: number }>()
  // Nested PTC calls execute inside an enclosing tool call. Index entries they
  // emit (skill loads, nested failures) are buffered until the enclosing
  // action is flushed, so they can never force a still-pending outer action
  // into the index before its own tool/result arrives.
  const deferredIndexLines: string[] = []

  const registerImage = (raw: unknown, seq: number): { ref: LodMediaRef; mediaType: string } | undefined => {
    if (!isRecord(raw) || raw.type !== 'image') return undefined
    metrics.imageCount += 1
    const info = imageAttachmentOf(raw)
    if (info === undefined) return undefined
    const ref = registry.byAttachment.get(info.attachmentId)
    if (ref === undefined) return undefined
    const mediaType = info.mediaType ?? ref.mime ?? 'image/png'
    if (!seenAttachments.has(info.attachmentId)) {
      seenAttachments.add(info.attachmentId)
      images.push({
        seq,
        attachmentId: info.attachmentId,
        mediaType,
        mediaId: ref.mediaId,
        ...(info.name === undefined ? {} : { name: info.name }),
      })
      mediaRefs.push(ref)
    }
    return { ref, mediaType }
  }

  const inlineImage = (raw: unknown, seq: number): string | undefined => {
    const registered = registerImage(raw, seq)
    if (registered === undefined) return undefined
    const { ref } = registered
    if (displayedAttachments.has(ref.attachmentId)) return undefined
    displayedAttachments.add(ref.attachmentId)
    return inlineMediaPlaceholder(ref.mediaId)
  }

  const indexImage = (raw: unknown, seq: number): string | undefined => {
    const registered = registerImage(raw, seq)
    if (registered === undefined) return undefined
    const { ref, mediaType } = registered
    if (displayedAttachments.has(ref.attachmentId)) return undefined
    displayedAttachments.add(ref.attachmentId)
    return '- 媒体：[' + ref.mediaId + ']（' + mediaType + '）'
  }

  const renderInlineBlocks = (blocks: readonly unknown[], seq: number): string => {
    let out = ''
    for (const block of blocks) {
      if (!isRecord(block)) continue
      if (block.type === 'text' && typeof block.text === 'string') {
        if (block.text.length === 0) continue
        if (out.length > 0 && !out.endsWith('\n')) out += '\n'
        out += block.text
      } else if (block.type === 'image') {
        const placeholder = inlineImage(block, seq)
        if (placeholder !== undefined) out += placeholder
      }
    }
    return out
  }

  const blocksWithInlineImages = (blocks: readonly unknown[], seq: number): unknown[] => {
    const transformed: unknown[] = []
    for (const block of blocks) {
      if (!isRecord(block)) continue
      if (block.type === 'text' && typeof block.text === 'string') {
        transformed.push(block)
      } else if (block.type === 'image') {
        const placeholder = inlineImage(block, seq)
        if (placeholder === undefined) continue
        const last = transformed[transformed.length - 1]
        if (isRecord(last) && last.type === 'text' && typeof last.text === 'string') {
          transformed[transformed.length - 1] = { type: 'text', text: last.text + placeholder }
        } else {
          transformed.push({ type: 'text', text: placeholder })
        }
      }
    }
    return transformed
  }

  const observeSilentImages = (blocks: readonly unknown[], seq: number): void => {
    for (const block of blocks) {
      if (isRecord(block) && block.type === 'image') registerImage(block, seq)
    }
  }

  const observeToolImages = (blocks: readonly unknown[], seq: number): void => {
    for (const block of blocks) {
      if (!isRecord(block) || block.type !== 'image') continue
      const bullet = indexImage(block, seq)
      if (bullet !== undefined) indexLines.push(bullet)
    }
  }

  const flushIndexOps = (): void => {
    indexLines.push(...anchors.flushOps())
    if (deferredIndexLines.length > 0) indexLines.push(...deferredIndexLines.splice(0))
  }

  const emitIndexOps = (): void => {
    if (indexLines.length === 0) return
    if (lines.length > 0) lines.push('')
    lines.push('**操作索引**：')
    lines.push(...indexLines)
    indexLines.length = 0
  }

  const pushLabeled = (label: string, text: string, flush = true): void => {
    if (flush) {
      flushIndexOps()
      emitIndexOps()
    }
    if (lines.length > 0) lines.push('')
    // User/assistant prose may quote a transcript label verbatim. Quote such
    // top-level lookalikes so deterministic recap insertion can still rely on
    // the renderer-owned labels and never cut through message content.
    const transformed = options.transformText?.(text) ?? text
    const safeText = transformed.split('\n').map(line =>
      /^\s{0,3}\*\*(?:用户|助手回复|操作索引)\*\*[：:]/.test(line) ? '> ' + line : line,
    ).join('\n')
    lines.push(safeText.length > 0 ? label + '\n' + safeText : label)
  }

  const handleToolCall = (
    seq: number,
    rawName: unknown,
    rawCallId: unknown,
    rawArguments: unknown,
    explicitReadOnly?: boolean,
    nested = false,
    rootCallId?: string,
  ): void => {
    const name = typeof rawName === 'string' && rawName.length > 0 ? rawName : 'tool'
    const callId = typeof rawCallId === 'string' && rawCallId.length > 0 ? rawCallId : undefined
    const argumentsText = typeof rawArguments === 'string'
      ? rawArguments
      : JSON.stringify(rawArguments ?? '')
    const args = parseArgs(argumentsText)
    if (MESSAGE_TOOLS.has(name)) {
      if (nested && rootCallId !== undefined) {
        anchors.observeCall({
          seq,
          ...(callId === undefined ? {} : { callId }),
          rootCallId,
          name,
          arguments: argumentsText,
        })
      }
      if (name === 'subagent' || name === 'subagent_fork') {
        const agentName = argText(args, 'name') ?? argText(args, 'description') ?? 'subagent'
        const prompt = argText(args, 'prompt') ?? argumentsText
        pushLabeled('**发往子代理 (' + oneLine(agentName, 80) + ')**：', prompt, !nested)
        if (callId !== undefined) failureWatchedCalls.set(callId, { name, seq })
        return
      }
      if (name === 'send_message') {
        const target = argText(args, 'agent') ?? argText(args, 'recipient') ?? argText(args, 'to') ?? 'agent'
        const message = argText(args, 'message') ?? argumentsText
        pushLabeled('**发往代理 (' + oneLine(target, 80) + ')**：', message, !nested)
        if (callId !== undefined) failureWatchedCalls.set(callId, { name, seq })
        return
      }
      if (name === 'schedule_create') {
        const title = argText(args, 'title') ?? 'schedule'
        const prompt = argText(args, 'prompt') ?? argumentsText
        pushLabeled('**定时任务 (' + oneLine(title, 100) + ')**：', prompt, !nested)
        if (callId !== undefined) failureWatchedCalls.set(callId, { name, seq })
        return
      }
    }
    metrics.toolArgsTokens += estimateTokens(argumentsText)
    if (name === 'skill') {
      if (nested && rootCallId !== undefined) {
        anchors.observeCall({
          seq,
          ...(callId === undefined ? {} : { callId }),
          rootCallId,
          name,
          arguments: argumentsText,
        })
      }
      const skillName = argText(args, 'name') ?? argText(args, 'skill') ?? 'skill'
      const line = '- 技能调用：' + oneLine(skillName, 80)
      if (nested) {
        deferredIndexLines.push(line)
      } else {
        flushIndexOps()
        indexLines.push(line)
      }
      if (callId !== undefined) failureWatchedCalls.set(callId, { name, seq })
      return
    }
    anchors.observeCall({
      seq,
      ...(callId === undefined ? {} : { callId }),
      ...(rootCallId === undefined ? {} : { rootCallId }),
      name,
      arguments: argumentsText,
      ...(explicitReadOnly === undefined ? {} : { readOnly: explicitReadOnly }),
    })
  }

  const handleToolResult = (
    seq: number,
    callId: string | undefined,
    isError: boolean,
    blocks: readonly unknown[],
    nested = false,
  ): void => {
    observeToolImages(blocks, seq)
    metrics.reasoningTokens += reasoningTokensOf(blocks)
    metrics.toolOutTokens += estimateTokens(joinTextBlocks(textStrings(blocks)))
    if (isError && callId !== undefined) {
      const watched = failureWatchedCalls.get(callId)
      if (watched !== undefined) {
        const line = '- 工具失败：' + watched.name + '（调用 seq=' + String(watched.seq)
          + '，结果 seq=' + String(seq) + '）'
        if (nested) deferredIndexLines.push(line)
        else {
          flushIndexOps()
          indexLines.push(line)
        }
      }
    }
    anchors.observeResult({
      seq,
      ...(callId === undefined ? {} : { callId }),
      isError,
    })
  }

  for (let index = 0; index < events.length; index += 1) {
    const event = events[index]!
    const seq = Number(event.seq)
    const type = event.type

    if (type === 'assistant/message') {
      const blocks = contentOfMessage(event.data as unknown)
      metrics.reasoningTokens += reasoningTokensOf(blocks)
      const text = renderInlineBlocks(blocks, seq)
      if (text.length > 0) pushLabeled('**助手回复**：', text)
      continue
    }

    if (type === 'user/message') {
      const blocks = userContent(event.data as unknown)
      metrics.reasoningTokens += reasoningTokensOf(blocks)
      const source = userSource(event.data as unknown)
      const kind = sourceKindOf(source)
      if (kind !== undefined && (kind === 'ctxlod-segment' || lodLevelOfKind(kind) !== undefined)) {
        // Own frozen replacement cards are archives, never conversation
        // content. A dense raw source span may numerically step over an
        // interim segment event appended later in the same open turn; skip it
        // so its summary text is never duplicated into this transcript.
        observeSilentImages(blocks, seq)
        continue
      }
      if (kind !== undefined && PERIODIC_REMINDER_KINDS.has(kind)) {
        observeSilentImages(blocks, seq)
        continue
      }
      if (kind === undefined || kind === 'user') {
        pushLabeled('**用户**：', renderInlineBlocks(blocks, seq))
        continue
      }
      if (kind === 'agent-message') {
        const stripped = stripAgentMessage(blocksWithInlineImages(blocks, seq))
        pushLabeled('**父代理 (' + oneLine(stripped.name, 60) + ')**：', stripped.text)
        continue
      }
      if (kind === 'subagent-settled') {
        const fallback = typeof source.senderSessionId === 'string' ? source.senderSessionId : 'subagent'
        const stripped = stripSubagentSettlement(blocksWithInlineImages(blocks, seq), fallback)
        pushLabeled('**子代理 (' + oneLine(stripped.name, 60) + ')**：', stripped.text)
        continue
      }
      if (kind === 'skill-invocation') {
        observeSilentImages(blocks, seq)
        flushIndexOps()
        const name = typeof source.name === 'string' ? source.name : 'skill'
        indexLines.push('- 技能调用：' + oneLine(name, 80))
        continue
      }
      const surfaceOp = (event as unknown as { surfaceOp?: unknown }).surfaceOp
      if (surfaceOp !== null && typeof surfaceOp === 'object') {
        // A foreign replacement (e.g. a host compaction checkpoint) is kept as
        // an opaque, fully readable context body; never expand its shadowed seqs.
        pushLabeled('**上下文 (' + oneLine(kind, 80) + ')**：', renderInlineBlocks(blocks, seq))
        continue
      }
      observeSilentImages(blocks, seq)
      // Unclassified user-role notices (approval prompts, host context, ...)
      // are not part of the conversation body and never enter the operation
      // index. Only real user messages, agent/subagent relays, skill loads and
      // business-rule developer context keep first-class entries.
      continue
    }

    if (type === 'system/message') {
      // System prompts/instructions never enter a single-turn LOD1 card or its
      // operation index; keep only silent image bookkeeping.
      const blocks = contentOfMessage(event.data as unknown)
      observeSilentImages(blocks, seq)
      metrics.reasoningTokens += reasoningTokensOf(blocks)
      continue
    }

    if (type === 'developer/message') {
      const blocks = contentOfMessage(event.data as unknown)
      observeSilentImages(blocks, seq)
      metrics.reasoningTokens += reasoningTokensOf(blocks)
      const data = event.data as unknown
      const msg = isRecord(data) && isRecord(data.message) ? data.message : {}
      const source = isRecord(msg.source) ? msg.source : {}
      const kind = typeof source.kind === 'string' ? source.kind : 'unknown'
      if (PERIODIC_REMINDER_KINDS.has(kind)) continue
      flushIndexOps()
      indexLines.push('- 开发上下文：' + oneLine(kind, 60) + '（' + blockDigest(blocks) + '）')
      continue
    }

    if (type === 'tool/call') {
      const data = event.data as unknown
      const call = toolCallData(event)
      handleToolCall(seq, call.name, call.callId, data && isRecord(data) ? data.arguments : call.arguments, declaredReadOnly(data))
      continue
    }

    if ((type as string) === 'tool/ptc-dispatch-start') {
      const data = event.data as unknown
      if (!isRecord(data)) continue
      handleToolCall(
        seq,
        data.name,
        data.subCallId,
        data.arguments,
        declaredReadOnly(data),
        true,
        typeof data.rootCallId === 'string' ? data.rootCallId : undefined,
      )
      continue
    }

    if ((type as string) === 'tool/ptc-dispatch') {
      const data = event.data as unknown
      if (!isRecord(data)) continue
      const blocks = Array.isArray(data.content) ? data.content : []
      handleToolResult(
        seq,
        typeof data.subCallId === 'string' ? data.subCallId : undefined,
        data.isError === true,
        blocks,
        true,
      )
      continue
    }

    if (type === 'tool/result') {
      const blocks = contentOfMessage(event.data as unknown)
      handleToolResult(seq, resultCallIdOf(event), isErrorResultOf(event), blocks)
      continue
    }
  }

  flushIndexOps()
  indexLines.push(...anchors.finish().lines)
  emitIndexOps()
  return { lines, images, mediaRefs, metrics }
}
