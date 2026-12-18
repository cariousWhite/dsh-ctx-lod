/**
 * Shared hot-prefix reconstruction: replay the exact surface at a log
 * boundary, reuse its request/header and tool history, and make one silent
 * auxiliary call without a session id or tool execution.
 */

import { createHash } from 'node:crypto'
import { BlockAssembler, callConfigEquals } from '@deepseek-ai/dsh-llm'
import type {
  GenerateOptions,
  LlmCallConfig,
  LlmFailure,
  LlmRuntime,
  Message,
  RequestMessage,
  TokenUsage,
  ToolHistory,
  ToolSchema,
} from '@deepseek-ai/dsh-llm'
import { deriveEventMessage } from '@deepseek-ai/dsh-session'
import type { SessionEvent, SessionMessageProjection } from '@deepseek-ai/dsh-session'
import { foldSurface } from '@deepseek-ai/dsh-session-store'

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

function abortReason(signal: AbortSignal): unknown {
  return signal.reason ?? new Error('dsh-ctx-lod: operation aborted')
}

function waitForAbortable<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  if (signal.aborted) return Promise.reject(abortReason(signal))
  return new Promise<T>((resolve, reject) => {
    const cleanup = (): void => { signal.removeEventListener('abort', onAbort) }
    const onAbort = (): void => {
      cleanup()
      reject(abortReason(signal))
    }
    signal.addEventListener('abort', onAbort, { once: true })
    promise.then(
      value => { cleanup(); resolve(value) },
      (error: unknown) => { cleanup(); reject(error) },
    )
  })
}

async function nextWithAbort<T>(iterator: AsyncIterator<T>, signal: AbortSignal): Promise<IteratorResult<T>> {
  if (signal.aborted) throw abortReason(signal)
  try {
    return await waitForAbortable(iterator.next(), signal)
  } catch (error: unknown) {
    if (signal.aborted) {
      try {
        const closing = iterator.return?.()
        if (closing !== undefined) void Promise.resolve(closing).catch(() => undefined)
      } catch {
        // The transport may already have torn down its stream.
      }
    }
    throw error
  }
}

function sha256(text: string): string {
  return createHash('sha256').update(text, 'utf8').digest('hex')
}

/**
 * Reconstruct the capability-independent ToolHistory snapshot at a log boundary.
 * This mirrors the public session behavior without needing a live session state.
 */
export function reconstructToolHistoryAt(
  events: readonly SessionEvent[],
  endSeq: number,
  visibleNodes?: readonly number[],
): ToolHistory | undefined {
  const limit = Math.min(endSeq, events.length - 1)
  const pool: ToolSchema[] = []
  const poolText = new Map<string, number>()
  const headerTools = new Map<number, number[]>()
  let declared: Record<string, number> = Object.create(null) as Record<string, number>
  let active: number[] = []
  let available: string[] = []
  let baselineSeq: number | undefined
  let series: {
    tools: number[]
    updates: Array<{ messageId: any; additions: number[] }>
  } | undefined

  const intern = (tools: readonly ToolSchema[]): { ids: number[]; texts: string[] } => {
    const ids: number[] = []
    const texts: string[] = []
    for (const tool of tools) {
      const text = JSON.stringify(tool)
      texts.push(text)
      let id = poolText.get(text)
      if (id === undefined) {
        id = pool.length
        pool.push(tool)
        poolText.set(text, id)
      }
      ids.push(id)
    }
    return { ids, texts }
  }
  const visible = visibleNodes === undefined ? undefined : new Set(visibleNodes.map(Number))

  for (let seq = 0; seq <= limit; seq += 1) {
    const event = events[seq]
    if (event === undefined) continue
    if (event.type === 'request/header') {
      const data = event.data as any
      const tools: ToolSchema[] = Array.isArray(data?.header?.tools) ? data.header.tools : []
      const { ids, texts } = intern(tools)
      headerTools.set(Number(event.seq), ids)
      let redeclared = false
      tools.forEach((tool, position) => {
        const before = declared[tool.name]
        if (before === undefined) return
        if (JSON.stringify(pool[before]) !== texts[position]) redeclared = true
      })
      if (baselineSeq === undefined || data.reason === 'series' || data.startsSeries === true || redeclared) {
        baselineSeq = Number(event.seq)
        declared = Object.create(null) as Record<string, number>
        tools.forEach((tool, position) => { declared[tool.name] = ids[position] as number })
        series = { tools: [...ids], updates: [] }
        available = [...new Set(tools.map(tool => tool.name))]
      }
      active = ids
      continue
    }
    if (event.type !== 'developer/message') continue
    if (visible !== undefined && !visible.has(Number(event.seq))) continue
    const data = event.data as any
    const message = data?.message
    if (!isRecord(message) || !Array.isArray(message.content)) continue
    const declaredBy = data.headerSeq === undefined ? undefined : headerTools.get(Number(data.headerSeq))
    const additions: number[] = []
    for (const block of message.content) {
      if (!isRecord(block)) continue
      if (block.type === 'tool-addition' && typeof block.toolName === 'string') {
        const id = declaredBy?.find(index => pool[index]?.name === block.toolName)
        if (id === undefined) return undefined
        additions.push(id)
        declared[block.toolName] = id
        if (!available.includes(block.toolName)) available = [...available, block.toolName]
      } else if (block.type === 'tool-removal' && typeof block.toolName === 'string') {
        available = available.filter(name => name !== block.toolName)
      }
    }
    if (series !== undefined) {
      series = {
        ...series,
        updates: [...series.updates, { messageId: message.id, additions }],
      }
    }
  }

  if (baselineSeq === undefined || series === undefined) return undefined
  if (active.some(id => pool[id] === undefined)) return undefined
  const activeNames = active.map(id => pool[id]!.name)
  if (activeNames.length !== available.length || activeNames.some(name => !available.includes(name))) {
    return { tools: active.map(id => pool[id]!), updates: [] }
  }
  return {
    tools: series.tools.map(id => pool[id]!),
    updates: series.updates.map(update => ({
      messageId: update.messageId,
      additions: update.additions.map(id => pool[id]!),
    })),
  }
}

export interface BoundaryReplay {
  readonly nodes: readonly number[]
  readonly messages: readonly Message[]
  readonly header: {
    readonly seq: number
    readonly config: LlmCallConfig
    readonly tools?: readonly ToolSchema[]
  } | undefined
  readonly toolHistory: ToolHistory | undefined
}

export function replayBoundary(
  events: readonly SessionEvent[],
  endSeq: number,
  projections: readonly SessionMessageProjection[] = [],
  throughNodeSeq?: number,
): BoundaryReplay {
  const prefix = events.slice(0, endSeq + 1)
  const surface = foldSurface(prefix, projections)
  const allNodes = surface.nodes.map(Number)
  let nodes = allNodes
  if (throughNodeSeq !== undefined) {
    const stopIndex = allNodes.indexOf(throughNodeSeq)
    if (stopIndex < 0) {
      throw new Error(`boundary prefix has no surface node at seq ${String(throughNodeSeq)}`)
    }
    nodes = allNodes.slice(0, stopIndex + 1)
  }
  const messages: Message[] = []
  for (const seq of nodes) {
    const event = events[seq]
    if (event === undefined) continue
    const message = deriveEventMessage(event, surface.projectedMessages)
    if (message !== null) messages.push(message)
  }
  let headerEvent: any
  for (let seq = endSeq; seq >= 0; seq -= 1) {
    const event = events[seq]
    if (event?.type === 'request/header') {
      headerEvent = event
      break
    }
  }
  const rawHeader = headerEvent?.data?.header
  const header = isRecord(rawHeader) && isRecord(rawHeader.config)
    ? {
        seq: Number(headerEvent.seq),
        config: rawHeader.config as unknown as LlmCallConfig,
        ...(Array.isArray(rawHeader.tools) ? { tools: rawHeader.tools as ToolSchema[] } : {}),
      }
    : undefined
  return {
    nodes,
    messages,
    header,
    toolHistory: reconstructToolHistoryAt(events, endSeq, nodes),
  }
}

export function prefixFingerprint(
  config: LlmCallConfig,
  tools: readonly ToolSchema[] | undefined,
  messages: readonly Message[],
): string {
  return sha256(JSON.stringify({ config, tools: tools ?? null, messages }))
}

export interface HotPrefixToolAttempt {
  readonly id: string | null
  readonly name: string
}

export type HotPrefixPurpose = 'ctxlod-turn-summary' | 'ctxlod-exp-turn-summary' | 'ctxlod-lod2'

export interface HotPrefixRunInput {
  readonly llm: Pick<LlmRuntime, 'prepareCall'>
  readonly events: readonly SessionEvent[]
  readonly endSeq: number
  /** Optional inclusive surface-order stop; the log prefix ends at `endSeq` while only nodes through this target are shown. */
  readonly throughNodeSeq?: number
  readonly projections?: readonly SessionMessageProjection[]
  readonly prompt: string
  readonly purpose: HotPrefixPurpose
  readonly signal: AbortSignal
  readonly now?: () => number
}

export interface HotPrefixRunResult {
  readonly ok: boolean
  readonly complete: boolean
  readonly summaryMarkdown?: string
  readonly error?: string
  readonly usage?: TokenUsage
  readonly route?: {
    readonly provider: string
    readonly model: string
    readonly reasoningEffort?: string
    readonly maxTokens?: number
  }
  readonly finishKind: string
  /** Structured provider failure, when the LLM stream finished with an error. */
  readonly failure?: LlmFailure
  readonly durationMs: number
  readonly prefixFingerprint?: string
  readonly requestHeaderSeq?: number
  readonly configMatchesLoggedHeader?: boolean
  readonly toolHistoryAvailable?: boolean
  readonly toolsCount?: number
  readonly toolCallsAttempted: readonly HotPrefixToolAttempt[]
}

function routeOf(config: LlmCallConfig): NonNullable<HotPrefixRunResult['route']> {
  return {
    provider: config.provider,
    model: config.model,
    ...(config.reasoningEffort === undefined ? {} : { reasoningEffort: String(config.reasoningEffort) }),
    ...(config.maxTokens === undefined ? {} : { maxTokens: config.maxTokens }),
  }
}

/** Execute exactly one silent hot-prefix summary call against a stored boundary. */
export async function runHotPrefixSummary(input: HotPrefixRunInput): Promise<HotPrefixRunResult> {
  const now = input.now ?? (() => performance.now())
  const signal = input.signal
  let boundary: BoundaryReplay
  try {
    signal.throwIfAborted()
    boundary = replayBoundary(input.events, input.endSeq, input.projections ?? [], input.throughNodeSeq)
  } catch (error: unknown) {
    if (signal.aborted) throw error
    return {
      ok: false, complete: false, finishKind: 'boundary',
      error: 'cannot reconstruct boundary prefix: ' + errorMessage(error),
      durationMs: 0, toolCallsAttempted: [],
    }
  }
  const header = boundary.header
  if (header === undefined) {
    return {
      ok: false, complete: false, finishKind: 'no-header',
      error: 'no request/header exists at or before boundary ' + String(input.endSeq),
      durationMs: 0, toolCallsAttempted: [],
    }
  }
  const startedAt = now()
  const requestMessages: RequestMessage[] = [
    ...boundary.messages,
    { role: 'user', content: [{ type: 'text', text: input.prompt }] },
  ]
  let prepared: Awaited<ReturnType<LlmRuntime['prepareCall']>> | undefined
  let assembler: BlockAssembler | undefined
  try {
    signal.throwIfAborted()
    prepared = await waitForAbortable(input.llm.prepareCall(header.config, signal), signal)
    const fingerprint = prefixFingerprint(header.config, header.tools, boundary.messages)
    const options: GenerateOptions = {
      ...prepared.config,
      messages: requestMessages,
      ...(header.tools === undefined ? {} : { tools: [...header.tools] }),
      ...(boundary.toolHistory === undefined ? {} : { toolHistory: boundary.toolHistory }),
      purpose: input.purpose,
      signal,
    }
    assembler = new BlockAssembler()
    const iterator = prepared.stream(options)[Symbol.asyncIterator]()
    while (true) {
      const next = await nextWithAbort(iterator, signal)
      if (next.done === true) break
      signal.throwIfAborted()
      assembler.push(next.value)
    }
    const finish = assembler.finish
    const blocks = finish.kind === 'error' || finish.kind === 'aborted' ? [] : assembler.blocks()
    const toolCallsAttempted: HotPrefixToolAttempt[] = blocks
      .filter(block => block.type === 'tool-call')
      .map(block => {
        const call = block as Extract<typeof block, { type: 'tool-call' }>
        return { id: call.id === undefined ? null : String(call.id), name: call.name }
      })
    const summaryMarkdown = blocks
      .filter(block => block.type === 'text')
      .map(block => (block as Extract<typeof block, { type: 'text' }>).text)
      .join('')
    let error: string | undefined
    if (finish.kind === 'error') {
      error = 'LLM finish error (' + finish.failure.code + '): ' + finish.failure.message
    } else if (finish.kind === 'aborted') {
      error = 'LLM stream aborted (' + finish.failure.code + '): ' + finish.failure.message
    } else if (finish.kind === 'max-tokens') {
      error = 'LLM output reached max-tokens before completing the summary'
    } else if (toolCallsAttempted.length > 0) {
      error = 'model attempted tool call(s): ' + toolCallsAttempted.map(call => call.name).join(', ')
    } else if (finish.kind !== 'stop') {
      error = 'LLM finished with unsupported finish kind ' + String(finish.kind)
    } else if (summaryMarkdown.trim().length === 0) {
      error = 'model returned no visible Markdown summary'
    }
    const complete = error === undefined && finish.kind === 'stop'
    const failure = finish.kind === 'error' || finish.kind === 'aborted'
      ? finish.failure
      : undefined
    return {
      ok: complete,
      complete,
      ...(summaryMarkdown.length === 0 ? {} : { summaryMarkdown }),
      ...(error === undefined ? {} : { error }),
      ...(assembler.usage === undefined ? {} : { usage: assembler.usage }),
      route: routeOf(prepared.config),
      finishKind: finish.kind,
      ...(failure === undefined ? {} : { failure }),
      durationMs: Math.max(0, now() - startedAt),
      prefixFingerprint: fingerprint,
      requestHeaderSeq: header.seq,
      configMatchesLoggedHeader: callConfigEquals(prepared.config, header.config),
      toolHistoryAvailable: boundary.toolHistory !== undefined,
      toolsCount: header.tools?.length ?? 0,
      toolCallsAttempted,
    }
  } catch (error: unknown) {
    if (signal.aborted) throw error
    const nested = isRecord(error) && isRecord(error.failure) ? error.failure : error
    const failure = isRecord(nested)
      && typeof nested.message === 'string' && typeof nested.code === 'string'
      ? {
          message: nested.message,
          code: nested.code,
          ...(typeof nested.status === 'number' ? { status: nested.status } : {}),
          ...(typeof nested.providerRetryAfterMs === 'number'
            ? { providerRetryAfterMs: nested.providerRetryAfterMs }
            : {}),
        } satisfies LlmFailure
      : undefined
    return {
      ok: false,
      complete: false,
      error: 'hot-prefix summary call failed: ' + errorMessage(error),
      ...(assembler?.usage === undefined ? {} : { usage: assembler.usage }),
      ...(prepared === undefined ? {} : { route: routeOf(prepared.config) }),
      finishKind: 'thrown',
      ...(failure === undefined ? {} : { failure }),
      durationMs: Math.max(0, now() - startedAt),
      toolCallsAttempted: [],
    }
  }
}

export function sha256Prefix(text: string): string {
  return sha256(text)
}
