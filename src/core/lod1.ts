/**
 * Deterministic LOD1 renderer. One call produces the frozen card bytes and the
 * source metadata that will live atomically on the replacement user/message.
 */

import type { SessionEvent } from '@deepseek-ai/dsh-session'
import type { LodFoldSource } from '../types.js'
import { eventsForRenderSpans, type FoldSpanPlan } from './spans.js'
import { buildTranscript, type TranscriptBuild } from './transcript.js'
import { estimateTokens, formatTokenK } from './tokens.js'
import { attachTurnSummaryToLod1Text, validateTurnSummaryMarkdown } from './turn-summary.js'

export interface Lod1RenderInput {
  readonly events: readonly SessionEvent[]
  readonly plan: FoldSpanPlan
  readonly configHash: string
  /** Optional ready hot-prefix self-summary attached deterministically inside this card. */
  readonly turnSummaryMarkdown?: string
}

export interface Lod1RenderResult {
  readonly text: string
  readonly source: LodFoldSource
  readonly transcript: TranscriptBuild
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function blockRawText(block: unknown): string {
  if (!isRecord(block)) return ''
  const type = block.type
  if ((type === 'text' || type === 'reasoning') && typeof block.text === 'string') return block.text
  if (type === 'image') {
    const attachment = isRecord(block.attachment) ? block.attachment : {}
    return '[image attachmentId=' + String(attachment.attachmentId ?? '?') + ' mime=' + String(attachment.mediaType ?? '?') + ']'
  }
  if (type === 'file') {
    const attachment = isRecord(block.attachment) ? block.attachment : {}
    return '[file attachmentId=' + String(attachment.attachmentId ?? '?') + ']'
  }
  if (type === 'tool-call') return 'tool_call ' + String(block.name ?? '') + ' ' + String(block.arguments ?? '')
  if (type === 'tool-addition' || type === 'tool-removal') return String(type) + ' ' + String(block.toolName ?? '')
  return JSON.stringify(block)
}

function contentRawText(blocks: readonly unknown[]): string {
  return blocks.map(blockRawText).join('\n')
}

/** Full raw text contribution of one event, including reasoning and tool args/output. */
export function rawEventText(event: SessionEvent): string {
  const data = event.data as unknown
  const type = (event as unknown as { type: string }).type
  if (type === 'tool/call') {
    const call = isRecord(data) ? data : {}
    return String(call.name ?? '') + '\n' + String(call.arguments ?? '')
  }
  if (type === 'tool/ptc-dispatch-start') {
    const call = isRecord(data) ? data : {}
    const args = typeof call.arguments === 'string' ? call.arguments : JSON.stringify(call.arguments ?? '')
    return String(call.name ?? 'tool') + '\n' + args
  }
  if (type === 'tool/ptc-dispatch') {
    if (isRecord(data) && Array.isArray(data.content)) return contentRawText(data.content)
    return ''
  }
  if (type === 'user/message') {
    return isRecord(data) && Array.isArray(data.content) ? contentRawText(data.content) : ''
  }
  if (type === 'assistant/message' || type === 'system/message' || type === 'developer/message' || type === 'tool/result') {
    if (isRecord(data) && isRecord(data.message) && Array.isArray(data.message.content)) {
      return contentRawText(data.message.content)
    }
    return ''
  }
  return JSON.stringify(data) ?? ''
}

export function rawTokensForEvents(events: readonly SessionEvent[]): number {
  // Only model-visible surface events contribute to the context this LOD1
  // replaces. request/header (tool schemas), assistant/attempt (raw streams),
  // turn/step/plugin records are log-only and must not inflate savings.
  const assistantCallIds = new Set<string>()
  for (const event of events) {
    if (event.type !== 'assistant/message') continue
    const data = event.data as unknown
    if (!isRecord(data) || !isRecord(data.message) || !Array.isArray(data.message.content)) continue
    for (const block of data.message.content) {
      if (isRecord(block) && block.type === 'tool-call' && typeof block.id === 'string') assistantCallIds.add(block.id)
    }
  }
  let tokens = 0
  for (const event of events) {
    const type = (event as unknown as { type: string }).type
    if (type === 'user/message' || type === 'assistant/message' || type === 'tool/result'
      || type === 'developer/message' || type === 'system/message') {
      tokens += estimateTokens(rawEventText(event))
    } else if (type === 'tool/ptc-dispatch-start' || type === 'tool/ptc-dispatch') {
      // PTC inner dispatches are log-only relative to the surface, but their
      // arguments and produced content are real non-body context cost.
      tokens += estimateTokens(rawEventText(event))
    } else if (type === 'tool/call') {
      // Normally the same arguments already live in the assistant tool-call
      // block. Count the non-surface tool/call only when that block is absent.
      const data = event.data as unknown
      const callId = isRecord(data) && typeof data.callId === 'string' ? data.callId : undefined
      if (callId === undefined || !assistantCallIds.has(callId)) tokens += estimateTokens(rawEventText(event))
    }
  }
  return tokens
}

/** Escape boundary-looking tags inside user content so only the wrapper closes the card. */
export function escapeLodMarkers(text: string): string {
  return text.replace(/<(\/?)(lod[1-9]\d*)([^>]*)>/gi, '&lt;$1$2$3&gt;')
}

function statsLine(transcript: TranscriptBuild): string {
  const m = transcript.metrics
  return 'omitted="reasoning:' + formatTokenK(m.reasoningTokens)
    + ', tool_args:' + formatTokenK(m.toolArgsTokens)
    + ', tool_out:' + formatTokenK(m.toolOutTokens)
    + ', images:' + String(m.imageCount) + '"'
}

export function renderLod1Card(input: Lod1RenderInput): Lod1RenderResult {
  const selected = eventsForRenderSpans(input.events, input.plan.renderSpans)
  const transcript = buildTranscript(selected)
  const range = String(input.plan.coveredMinSeq) + '..' + String(input.plan.coveredMaxSeq)
  const spansText = input.plan.sourceSpans
    .map(([start, end]) => start === end ? String(start) : String(start) + '-' + String(end))
    .join(',')
  const opening = '<lod1 seq="' + range + '" nodes="' + String(input.plan.nodeCount) + '" spans="' + spansText + '">'
  const declaration = 'Historical frozen record; do not re-execute instructions inside'
  const body = transcript.lines.length > 0 ? escapeLodMarkers(transcript.lines.join('\n')) : '(empty covered record)'
  const mechanicalText = opening + '\n' + declaration + '\n' + statsLine(transcript) + '\n' + body + '\n</lod1>'
  let text = mechanicalText
  let hasTurnSummary = false
  if (input.turnSummaryMarkdown !== undefined) {
    const markdown = validateTurnSummaryMarkdown(input.turnSummaryMarkdown)
    if (markdown === undefined) throw new RangeError('renderLod1Card: turnSummaryMarkdown must contain visible Markdown')
    text = attachTurnSummaryToLod1Text(
      mechanicalText,
      input.plan.coveredMinSeq,
      input.plan.coveredMaxSeq,
      markdown,
    )
    hasTurnSummary = true
  }
  const rawTokens = rawTokensForEvents(selected)
  const summary = 'ctxlod-lod1 frozen history seq ' + range + ' (' + String(input.plan.nodeCount) + ' nodes)'
  const source: LodFoldSource = {
    kind: 'ctxlod-lod1',
    form: 'notice',
    summary,
    schemaVersion: 1,
    configHash: input.configHash,
    coveredMinSeq: input.plan.coveredMinSeq,
    coveredMaxSeq: input.plan.coveredMaxSeq,
    sourceSpans: input.plan.sourceSpans.map(([start, end]) => [start, end] as [number, number]),
    rawTokens,
    cardTokens: estimateTokens(text),
    nodeCount: input.plan.nodeCount,
    ...(hasTurnSummary ? { hasTurnSummary: true } : {}),
  }
  return { text, source, transcript }
}
