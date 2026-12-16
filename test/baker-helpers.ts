import { createHash } from 'node:crypto'
import { vi } from 'vitest'
import type { GenerateOptions, StreamChunk } from '@deepseek-ai/dsh-llm'
import type { Session } from '@deepseek-ai/dsh-session'
import { commitLod1Fold } from '../src/host/commit.js'
import { SessionGuard } from '../src/host/guard.js'
import { normalizeSourceSpans } from '../src/core/spans.js'
import type { PrebakeRequest } from '../src/core/solver.js'
import {
  appendAssistantMessage,
  appendUserMessage,
  createRealSession,
  type MemorySessionData,
} from './fixtures.js'

export function quietLogger(): { warnings: string[]; warn: (message: string) => void } {
  const warnings: string[] = []
  return { warnings, warn: (message: string) => { warnings.push(message) } }
}

export function deferred<T = void>(): {
  promise: Promise<T>
  resolve: (value: T | PromiseLike<T>) => void
  reject: (reason?: unknown) => void
} {
  let resolve!: (value: T | PromiseLike<T>) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej })
  return { promise, resolve, reject }
}

export async function waitForAbort(signal?: AbortSignal): Promise<void> {
  if (signal === undefined) return new Promise<void>(() => undefined)
  await new Promise<void>((resolve, reject) => {
    if (signal.aborted) {
      reject(new Error('aborted'))
      return
    }
    const onAbort = (): void => {
      signal.removeEventListener('abort', onAbort)
      reject(new Error('aborted'))
    }
    signal.addEventListener('abort', onAbort, { once: true })
  })
}

export function successChunks(text: string): StreamChunk[] {
  return [
    { type: 'block-start', index: 0, blockType: 'text' },
    { type: 'text-delta', index: 0, text },
    { type: 'block-end', index: 0, block: { type: 'text', text } },
    { type: 'usage', usage: { inputTokens: 100, outputTokens: 20 } },
    { type: 'finish', reason: { kind: 'stop' } },
  ]
}

export function successPlan(text: string): (index: number, options?: GenerateOptions) => AsyncIterable<StreamChunk> {
  return async function* (): AsyncIterable<StreamChunk> {
    yield* successChunks(text)
  }
}

export interface FakeCall {
  readonly config: any
  readonly model: any
  options?: GenerateOptions
}

export interface FakeLlmInput {
  readonly efforts?: readonly string[]
  readonly plan: (index: number, options: GenerateOptions, signal?: AbortSignal) => AsyncIterable<StreamChunk>
}

export function createFakeLlm(input: FakeLlmInput): {
  prepareCall: ReturnType<typeof vi.fn>
  calls: FakeCall[]
  resolveModelInfo?: ReturnType<typeof vi.fn>
} {
  const calls: FakeCall[] = []
  const prepareCall = vi.fn(async (
    config: any,
    signal?: AbortSignal,
    configure?: (controls: any, model: any) => any,
  ) => {
    if (signal?.aborted) throw signal.reason ?? new Error('aborted')
    const model: any = {
      provider: config.provider,
      id: config.model,
      name: config.model,
      ...(input.efforts === undefined
        ? {}
        : { reasoning: { efforts: input.efforts.map(id => ({ id, name: id })) } }),
    }
    const controls: any = {
      ...(config.maxTokens === undefined ? {} : { maxTokens: config.maxTokens }),
      ...(config.reasoningEffort === undefined ? {} : { reasoningEffort: config.reasoningEffort }),
    }
    const selected = configure === undefined ? controls : configure(controls, model)
    if (selected.reasoningEffort !== undefined
      && !(input.efforts ?? []).includes(selected.reasoningEffort)) {
      const error = new Error('unsupported reasoning effort ' + String(selected.reasoningEffort)) as Error & { code: string }
      error.code = 'UNSUPPORTED_REASONING_EFFORT'
      throw error
    }
    const resolvedConfig: any = { ...config, ...selected }
    const index = calls.length
    const record: FakeCall = { config: resolvedConfig, model }
    calls.push(record)
    let dispatched = false
    return {
      config: resolvedConfig,
      stream(options: GenerateOptions) {
        if (dispatched) throw new Error('prepared call dispatched more than once')
        dispatched = true
        record.options = options
        return input.plan(index, options, signal)
      },
    }
  })
  return { prepareCall, calls }
}

export function markdownAnswer(summary: string, directives: Array<{ seq?: number; rule: string }> = []): string {
  const directiveLines = directives.length === 0
    ? ['无']
    : directives.map(directive =>
      '- ' + (directive.seq === undefined ? '' : '[seq=' + String(directive.seq) + '] ') + directive.rule)
  return [
    '## 刚性约定与约束',
    ...directiveLines,
    '## 阶段总览与用户诉求',
    summary,
    '## 分阶段推进脉络',
    '- 阶段目标与做法：' + summary,
    '- 最终解决与验证结果：已完成验证。',
    '## 未决事项与遗留问题',
    '无',
  ].join('\n')
}

/** @deprecated use markdownAnswer; kept as an alias for older fixture imports. */
export const jsonAnswer = markdownAnswer

export interface Lod1SessionFixture {
  readonly session: Session
  readonly data: MemorySessionData
  readonly guard: SessionGuard
  readonly folds: Awaited<ReturnType<typeof commitLod1Fold>>[]
}

/** Real Session with a durable state marker and N full deterministic LOD1 folds. */
export async function managedLod1Session(
  id: string,
  foldCount = 2,
  short = false,
): Promise<Lod1SessionFixture> {
  const { session, data } = createRealSession(id)
  const guard = new SessionGuard({ configHash: 'cfg', logger: { warn() {} } })
  guard.noteSessionCreated(session)
  if (await guard.classify(session) !== 'managed') throw new Error('fixture session was not admitted')
  for (let turn = 1; turn <= foldCount; turn += 1) {
    session.append('turn/start', { turn })
    appendUserMessage(session,
      short
        ? 'Hi'
        : 'Requirement ' + String(turn) + ': keep deepseek-v4.1-flash, threshold 0.85, and D:\\Development\\AI\\dsh-ctx-lod. ' + 'u'.repeat(900))
    appendAssistantMessage(session,
      short
        ? 'Ok'
        : 'Conclusion ' + String(turn) + ': stage complete; verification remains. ' + 'a'.repeat(700))
    session.append('turn/end', { turn, reason: { kind: 'completed' } })
  }
  const folds: Awaited<ReturnType<typeof commitLod1Fold>>[] = []
  for (let index = 0; index < foldCount; index += 1) {
    folds.push(await commitLod1Fold({
      session,
      startIndex: index,
      endIndex: index + 1,
      configHash: 'cfg',
    }))
  }
  return { session, data, guard, folds }
}

export function makePrebakeRequest(
  session: Pick<Session, 'id'>,
  folds: readonly Awaited<ReturnType<typeof commitLod1Fold>>[],
  overrides: Partial<PrebakeRequest> = {},
): PrebakeRequest {
  const parentFoldSeqs = overrides.parentFoldSeqs ?? folds.map(fold => Number(fold.seq))
  const sourceSpans = overrides.sourceSpans
    ?? normalizeSourceSpans(folds.flatMap(fold => fold.source.sourceSpans))
  return {
    key: 'prebake:' + parentFoldSeqs.join(','),
    sessionId: String(session.id),
    targetLevel: 2,
    startIndex: 0,
    endIndex: Math.max(0, folds.length - 1),
    sourceSpans,
    parentFoldSeqs,
    windowTokens: folds.reduce((sum, fold) => sum + fold.source.cardTokens, 0),
    targetTokens: 4_096,
    reason: 'brick-target',
    ...overrides,
  }
}

export interface EventBus {
  on(event: string, listener: (...args: any[]) => void): () => void
  emit(event: string, ...args: any[]): void
  listeners(event: string): Array<(...args: any[]) => void>
}

export function createEventBus(): EventBus {
  const listeners = new Map<string, Set<(...args: any[]) => void>>()
  return {
    on(event, listener) {
      let set = listeners.get(event)
      if (set === undefined) {
        set = new Set()
        listeners.set(event, set)
      }
      set.add(listener)
      return () => { set?.delete(listener) }
    },
    emit(event, ...args) {
      for (const listener of [...(listeners.get(event) ?? [])]) listener(...args)
    },
    listeners(event) {
      return [...(listeners.get(event) ?? [])]
    },
  }
}

export function orchestrationContext(
  llm: any,
  contextWindow = 10_000,
): { ctx: any; bus: EventBus; warnings: string[] } {
  const bus = createEventBus()
  const warnings: string[] = []
  llm.resolveModelInfo = vi.fn(async () => ({
    provider: 'test-provider',
    id: 'test-model',
    name: 'test-model',
    context: { contextWindow },
  }))
  const ctx: any = {
    logger: { warn: (message: string) => { warnings.push(message) } },
    llm,
    on: bus.on,
  }
  return { ctx, bus, warnings }
}

export async function emitPreStep(
  bus: EventBus,
  session: Session,
  selection: { provider: string; model: string } = { provider: 'test-provider', model: 'test-model' },
): Promise<void> {
  const signal = new AbortController().signal
  for (const listener of bus.listeners('agent/pre-step')) {
    let nextCalled = false
    await listener(
      { agent: { session }, messages: [], turn: 1, step: 1, signal, modelSelection: selection },
      async () => { nextCalled = true; return { kind: 'enter', messages: [] } },
    )
    if (!nextCalled) throw new Error('pre-step listener did not call next')
  }
}

export async function waitFor(
  predicate: () => boolean | Promise<boolean>,
  timeoutMs = 3_000,
): Promise<void> {
  const started = Date.now()
  while (Date.now() - started < timeoutMs) {
    if (await predicate()) return
    await new Promise<void>(resolve => setTimeout(resolve, 5))
  }
  throw new Error('timed out waiting for background bake state')
}

export function sha256Json(value: unknown): string {
  return createHash('sha256').update(JSON.stringify(value), 'utf8').digest('hex')
}

export function artifactEvents(events: readonly any[]): any[] {
  return events.filter(event => event.type === 'plugin:ctxlod/artifact')
}