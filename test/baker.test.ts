import { describe, expect, it, vi } from 'vitest'
import type { StreamChunk } from '@deepseek-ai/dsh-llm'
import { appendPluginRecord } from '@deepseek-ai/dsh-session-store'
import {
  backoffDelayMs,
  bakerJobKey,
  Lod2Baker,
  restoredLodArtifacts,
  selectLowestReasoningEffort,
  waitForRetry,
} from '../src/host/baker.js'
import {
  collectLod2Parents,
  hashLodArtifactText,
  renderLod2Artifact,
} from '../src/core/lod2.js'
import { commitHigherLodFold } from '../src/host/commit.js'
import {
  artifactEvents,
  createEventBus,
  createFakeLlm,
  deferred,
  markdownAnswer,
  makePrebakeRequest,
  managedLod1Session,
  quietLogger,
  sha256Json,
  successChunks,
  successPlan,
  waitForAbort,
} from './baker-helpers.js'

const DEFAULT_SELECTION = { provider: 'test-provider', model: 'test-model' } as const
function triggerOf(session: any): { session: any; modelSelection: Readonly<typeof DEFAULT_SELECTION> } {
  return { session, modelSelection: DEFAULT_SELECTION }
}

describe('Lod2Baker official silent call path', () => {
  it('uses an explicit paired route, the lowest supported effort, and persists an ignorable artifact record', async () => {
    const fixture = await managedLod1Session('baker-explicit', 2)
    const fake = createFakeLlm({
      efforts: ['high', 'xhigh', 'max'],
      plan: successPlan(markdownAnswer('Stage complete; verification remains.', [
        { rule: 'Keep deepseek-v4.1-flash and threshold 0.85 exactly.' },
      ])),
    })
    const logger = quietLogger()
    const baker = new Lod2Baker({ llm: fake }, {
      route: { provider: 'summary-provider', model: 'summary-model' },
      logger,
      maxRetries: 0,
      retryBaseDelayMs: 1,
      retryMaxDelayMs: 2,
      maxOutputTokens: 2048,
    })
    try {
      const before = await fixture.session.readEvents()
      const beforeHash = sha256Json(fixture.session.deriveMessages())
      const artifact = await baker.enqueue(makePrebakeRequest(fixture.session, fixture.folds), {
        session: fixture.session,
        modelSelection: { provider: 'selection-provider', model: 'selection-model' },
      })
      expect(artifact).toBeDefined()
      expect(fake.calls).toHaveLength(1)
      expect(fake.calls[0]?.config).toMatchObject({
        provider: 'summary-provider',
        model: 'summary-model',
        reasoningEffort: 'high',
        maxTokens: 2048,
      })
      const options = fake.calls[0]?.options
      expect(options?.purpose).toBe('ctxlod-lod2')
      expect(options?.system).toBeUndefined()
      const coldPrompt = options?.messages[0]?.content?.[0] as { text?: string } | undefined
      expect(options?.messages[0]?.role).toBe('user')
    expect(coldPrompt?.text).toContain('以下是待压缩的 2 张已冻结 LOD1 归档')
      expect(coldPrompt?.text).toContain('## 刚性约定与约束')
    expect(coldPrompt?.text).toContain('LOD1级归档，id：L1-1')
      expect(coldPrompt?.text).toContain('Requirement 1')
      expect(coldPrompt?.text).toContain('## 阶段总览与用户诉求')
      expect(coldPrompt?.text).toContain('压缩合并为一份详尽、脉络清晰的 LOD2 阶段摘要')
      expect(options?.signal).toBeInstanceOf(AbortSignal)
      expect(Object.prototype.hasOwnProperty.call(options, 'sessionId')).toBe(false)
      expect(Object.prototype.hasOwnProperty.call(options, 'tools')).toBe(false)
      expect(options?.provider).toBe('summary-provider')
      expect(options?.model).toBe('summary-model')

      const after = await fixture.session.readEvents()
      expect(after).toHaveLength(before.length + 1)
      expect(after[after.length - 1]).toMatchObject({ type: 'plugin:ctxlod/artifact', ignorable: true })
      const record = artifactEvents(after)[0]?.data
      expect(record).toMatchObject({
        schemaVersion: 1,
        id: artifact?.id,
        level: 2,
        text: artifact?.text,
        cardTokens: artifact?.cardTokens,
        rawTokens: fixture.folds.reduce((sum, fold) => sum + fold.source.rawTokens, 0),
        parentFoldSeqs: fixture.folds.map(fold => Number(fold.seq)),
        contentHash: hashLodArtifactText(artifact?.text ?? ''),
      })
      expect(record.sourceSpans).toEqual(artifact?.sourceSpans)
      expect(restoredLodArtifacts(after)).toEqual([artifact])
      expect(baker.list(String(fixture.session.id))).toEqual([artifact])
      // A sidecar is log-only and cannot change the derived main conversation.
      expect(sha256Json(fixture.session.deriveMessages())).toBe(beforeHash)
      expect(logger.warnings).toEqual([])
    } finally {
      baker.dispose()
    }
  })

  it('falls back to the captured modelSelection, then to the latest requestHeader route', async () => {
    const selectionFixture = await managedLod1Session('baker-route-selection', 2)
    const selectionLlm = createFakeLlm({
      efforts: ['minimal', 'low', 'high'],
      plan: successPlan(markdownAnswer('Selection route result.')),
    })
    const selectionBaker = new Lod2Baker({ llm: selectionLlm }, {
      logger: quietLogger(),
      maxRetries: 0,
      retryBaseDelayMs: 1,
      retryMaxDelayMs: 2,
    })
    try {
      await expect(selectionBaker.enqueue(makePrebakeRequest(selectionFixture.session, selectionFixture.folds), {
        session: selectionFixture.session,
        modelSelection: { provider: 'selection-provider', model: 'selection-model' },
      })).resolves.toBeDefined()
      expect(selectionLlm.calls[0]?.config).toMatchObject({
        provider: 'selection-provider',
        model: 'selection-model',
        reasoningEffort: 'minimal',
      })
      expect(selectionLlm.calls[0]?.config.maxTokens).toBeUndefined()
    } finally {
      selectionBaker.dispose()
    }

    const headerFixture = await managedLod1Session('baker-route-header', 2)
    // The in-memory fixture has no host request-state fold, so expose the
    // exact Session.requestHeader view this test is about.
    const headerView = new Proxy(headerFixture.session, {
      get(target, property, receiver) {
        if (property === 'requestHeader') {
          return () => ({ config: { provider: 'header-provider', model: 'header-model' } })
        }
        const value = Reflect.get(target, property, receiver)
        return typeof value === 'function' ? value.bind(target) : value
      },
    })
    const headerLlm = createFakeLlm({ plan: successPlan(markdownAnswer('Header route result.')) })
    const headerLogger = quietLogger()
    const headerBaker = new Lod2Baker({ llm: headerLlm }, {
      logger: headerLogger,
      maxRetries: 0,
      retryBaseDelayMs: 1,
      retryMaxDelayMs: 2,
      appendRecord: (_session, type, data) => appendPluginRecord(headerFixture.session, type as any, data as any),
    })
    try {
      await expect(headerBaker.enqueue(makePrebakeRequest(headerFixture.session, headerFixture.folds), {
        session: headerView,
      })).resolves.toBeDefined()
      expect(headerLlm.calls[0]?.config).toMatchObject({
        provider: 'header-provider',
        model: 'header-model',
      })
      expect(headerLlm.calls[0]?.config.reasoningEffort).toBeUndefined()
      expect(artifactEvents(await headerFixture.session.readEvents())).toHaveLength(1)
      expect(headerLogger.warnings).toEqual([])
    } finally {
      headerBaker.dispose()
    }
  })

  it('moves queued work to a newer committed route when the session model changes mid-queue', async () => {
    const fixture = await managedLod1Session('baker-route-change', 2)
    let currentHeader = { provider: 'old-header-provider', model: 'old-header-model' }
    const view = new Proxy(fixture.session, {
      get(target, property, receiver) {
        if (property === 'requestHeader') {
          return () => ({ config: { provider: currentHeader.provider, model: currentHeader.model } })
        }
        const value = Reflect.get(target, property, receiver)
        return typeof value === 'function' ? value.bind(target) : value
      },
    })
    const started = deferred<void>()
    const gate = deferred<void>()
    const fake = createFakeLlm({
      efforts: ['low'],
      plan: async function* (index: number): AsyncIterable<StreamChunk> {
        if (index === 0) {
          started.resolve()
          await gate.promise
          yield* successChunks(markdownAnswer('First queued brick.'))
          return
        }
        yield* successChunks(markdownAnswer('Second queued brick.'))
      },
    })
    const baker = new Lod2Baker({ llm: fake }, {
      logger: quietLogger(),
      maxRetries: 0,
      retryBaseDelayMs: 1,
      retryMaxDelayMs: 2,
      appendRecord: (_session, type, data) => appendPluginRecord(fixture.session, type as any, data as any),
    })
    try {
      const first = baker.enqueue(makePrebakeRequest(fixture.session, [fixture.folds[0]!]), {
        session: view,
        modelSelection: { provider: 'old-header-provider', model: 'old-header-model' },
      })
      await started.promise
      const second = baker.enqueue(makePrebakeRequest(fixture.session, [fixture.folds[1]!]), {
        session: view,
        modelSelection: { provider: 'selection-old', model: 'selection-old-model' },
      })
      currentHeader = { provider: 'new-header-provider', model: 'new-header-model' }
      gate.resolve()
      expect(await first).toBeDefined()
      expect(await second).toBeDefined()
      expect(fake.calls).toHaveLength(2)
      expect(fake.calls[1]?.config).toMatchObject({
        provider: 'new-header-provider',
        model: 'new-header-model',
      })
    } finally {
      baker.dispose()
    }
  })

  it('selects the lowest advertised effort without hardcoding unsupported tiers', () => {
    const model = (efforts: string[]) => ({
      provider: 'p',
      id: 'm',
      name: 'm',
      reasoning: { efforts: efforts.map(id => ({ id, name: id })) },
    }) as any
    expect(selectLowestReasoningEffort(model(['high', 'xhigh', 'max']))).toBe('high')
    expect(selectLowestReasoningEffort(model(['minimal', 'low', 'high']))).toBe('minimal')
    expect(selectLowestReasoningEffort({ provider: 'p', id: 'm', name: 'm' } as any)).toBeUndefined()
    expect(selectLowestReasoningEffort(model([]))).toBeUndefined()
    expect(backoffDelayMs(1, 100, 1_000)).toBe(100)
    expect(backoffDelayMs(2, 100, 1_000)).toBe(200)
    expect(backoffDelayMs(3, 100, 1_000)).toBe(400)
    expect(backoffDelayMs(1, 100, 1_000, 350)).toBe(350)
    expect(backoffDelayMs(1, 100, 1_000, 5_000)).toBe(1_000)
    expect(bakerJobKey('session', 2, [3, 1, 2, 1])).toBe('session:2:1,2,3')
  })

  it('bakes recursive LOD3 from only parent directives/summary and preserves deterministic coverage', async () => {
    const fixture = await managedLod1Session('baker-recursive', 2)
    const initialRequest = makePrebakeRequest(fixture.session, fixture.folds)
    const parents = collectLod2Parents(await fixture.session.readEvents(), initialRequest)
    const lod2 = renderLod2Artifact({
      level: 2,
      parents,
      parsed: {
        directives: [{ rule: 'Keep deepseek-v4.1-flash and threshold 0.85 exactly.' }],
        summary: 'Stage detail with verified conclusion. '.repeat(64),
      },
    })
    const committed = await commitHigherLodFold({
      session: fixture.session,
      startIndex: 0,
      endIndex: 1,
      configHash: 'cfg',
      artifact: lod2.artifact,
    })
    const fake = createFakeLlm({
      efforts: ['high', 'xhigh'],
      plan: successPlan(markdownAnswer('Recursive stage is now compact.')),
    })
    const baker = new Lod2Baker({ llm: fake }, {
      logger: quietLogger(),
      maxRetries: 0,
      retryBaseDelayMs: 1,
      retryMaxDelayMs: 2,
    })
    try {
      const request = makePrebakeRequest(fixture.session, [committed as any], {
        key: 'recursive-lod3',
        targetLevel: 3,
      })
      const artifact = await baker.enqueue(request, triggerOf(fixture.session))
      expect(artifact?.level).toBe(3)
      expect(fake.calls).toHaveLength(1)
      expect(fake.calls[0]?.config.reasoningEffort).toBe('high')
      const options = fake.calls[0]?.options
      expect(options?.system).toBeUndefined()
      const input = options?.messages[0]?.content?.[0] as { text?: string } | undefined
      expect(input?.text).toContain('必须保留父卡片 `### 阶段约定与约束（截至 ...；如后续归档有更新，以后续为准）` 小节')
      expect(input?.text).toContain('Keep deepseek-v4.1-flash and threshold 0.85 exactly.')
      expect(input?.text).toContain('Stage detail with verified conclusion.')
      expect(input?.text).not.toContain('"frozenCard"')
      expect(artifact?.text).toContain('LOD3级归档，id：L3-1')
      expect(artifact?.text).toContain('### 阶段总览与用户诉求')
      expect(artifact?.text).not.toContain('<coverage>')
      expect(artifact?.sourceSpans).toEqual(lod2.artifact.sourceSpans)
      expect(artifact?.parentFoldSeqs).toEqual([Number(committed.seq)])
      expect(artifactEvents(await fixture.session.readEvents())).toHaveLength(1)
    } finally {
      baker.dispose()
    }
  })
})

describe('single-flight and per-session queueing', () => {
  it('deduplicates by canonical parent seqs, returns the same artifact, and does not re-bake after success', async () => {
    const fixture = await managedLod1Session('baker-single-flight', 2)
    const started = deferred<void>()
    const gate = deferred<void>()
    const fake = createFakeLlm({
      plan: async function* (): AsyncIterable<StreamChunk> {
        started.resolve()
        await gate.promise
        yield* successChunks(markdownAnswer('Shared stage result.'))
      },
    })
    const baker = new Lod2Baker({ llm: fake }, {
      logger: quietLogger(),
      maxRetries: 0,
      retryBaseDelayMs: 1,
      retryMaxDelayMs: 2,
    })
    try {
      const request = makePrebakeRequest(fixture.session, fixture.folds)
      const first = baker.enqueue(request, triggerOf(fixture.session))
      await started.promise
      const reordered = {
        ...request,
        key: 'another-caller-key',
        parentFoldSeqs: [...request.parentFoldSeqs].reverse(),
      }
      const duplicate = baker.enqueue(reordered, triggerOf(fixture.session))
      expect(duplicate).toBe(first)
      expect(fake.calls).toHaveLength(1)
      gate.resolve()
      const [one, two] = await Promise.all([first, duplicate])
      expect(one).toBeDefined()
      expect(two).toBe(one)
      expect(fake.calls).toHaveLength(1)
      expect(artifactEvents(await fixture.session.readEvents())).toHaveLength(1)
      expect(await baker.enqueue(request, triggerOf(fixture.session))).toBe(one)
      expect(fake.calls).toHaveLength(1)
      expect(baker.list(String(fixture.session.id))).toHaveLength(1)
    } finally {
      baker.dispose()
    }
  })

  it('runs at most one call at a time per session and starts the next queued brick only after completion', async () => {
    const fixture = await managedLod1Session('baker-serial', 2)
    const starts = [deferred<void>(), deferred<void>()]
    const gates = [deferred<void>(), deferred<void>()]
    const fake = createFakeLlm({
      efforts: ['low'],
      plan: async function* (index: number): AsyncIterable<StreamChunk> {
        starts[index]?.resolve()
        await gates[index]?.promise
        yield* successChunks(markdownAnswer('Serial stage ' + String(index + 1) + '.'))
      },
    })
    const baker = new Lod2Baker({ llm: fake }, {
      logger: quietLogger(),
      maxRetries: 0,
      retryBaseDelayMs: 1,
      retryMaxDelayMs: 2,
    })
    try {
      const firstRequest = makePrebakeRequest(fixture.session, [fixture.folds[0]!])
      const secondRequest = makePrebakeRequest(fixture.session, [fixture.folds[1]!])
      const first = baker.enqueue(firstRequest, triggerOf(fixture.session))
      await starts[0]!.promise
      const second = baker.enqueue(secondRequest, triggerOf(fixture.session))
      await new Promise<void>(resolve => setTimeout(resolve, 25))
      expect(fake.calls).toHaveLength(1)
      gates[0]!.resolve()
      const firstArtifact = await first
      expect(firstArtifact).toBeDefined()
      await starts[1]!.promise
      expect(fake.calls).toHaveLength(2)
      gates[1]!.resolve()
      const secondArtifact = await second
      expect(secondArtifact).toBeDefined()
      expect(secondArtifact?.id).not.toBe(firstArtifact?.id)
      expect(artifactEvents(await fixture.session.readEvents())).toHaveLength(2)
      expect(baker.list(String(fixture.session.id))).toHaveLength(2)
    } finally {
      baker.dispose()
    }
  })
})

describe('cancellation', () => {
  const hangingPlan = (started: ReturnType<typeof deferred<void>>) => async function* (
    _index: number,
    options: Parameters<typeof successPlan>[0] extends never ? never : any,
  ): AsyncIterable<StreamChunk> {
    started.resolve()
    yield { type: 'block-start', index: 0, blockType: 'text' } as StreamChunk
    await waitForAbort(options.signal)
  }

  it('aborts the in-flight call and drops queued jobs immediately when the session is disposed', async () => {
    const fixture = await managedLod1Session('baker-abort-session', 2)
    const started = deferred<void>()
    const fake = createFakeLlm({ plan: hangingPlan(started) })
    const waits: number[] = []
    const baker = new Lod2Baker({ llm: fake }, {
      logger: quietLogger(),
      maxRetries: 2,
      retryBaseDelayMs: 100,
      retryMaxDelayMs: 1_000,
      wait: async (delay) => { waits.push(delay) },
    })
    const bus = createEventBus()
    baker.attach({ on: bus.on } as any)
    try {
      const first = baker.enqueue(makePrebakeRequest(fixture.session, [fixture.folds[0]!]), triggerOf(fixture.session))
      await started.promise
      const second = baker.enqueue(makePrebakeRequest(fixture.session, [fixture.folds[1]!]), triggerOf(fixture.session))
      await new Promise<void>(resolve => setTimeout(resolve, 20))
      expect(fake.calls).toHaveLength(1)
      bus.emit('session/disposed', fixture.session)
      expect(await first).toBeUndefined()
      expect(await second).toBeUndefined()
      expect(fake.calls).toHaveLength(1)
      expect(waits).toEqual([])
      expect(artifactEvents(await fixture.session.readEvents())).toHaveLength(0)
      expect(baker.list(String(fixture.session.id))).toEqual([])
      expect(baker.enqueue(makePrebakeRequest(fixture.session, fixture.folds), triggerOf(fixture.session)))
        .toBeInstanceOf(Promise)
    } finally {
      baker.dispose()
    }
  })

  it('aborts in-flight work on plugin unload and refuses further work', async () => {
    const fixture = await managedLod1Session('baker-abort-unload', 2)
    const started = deferred<void>()
    const fake = createFakeLlm({ plan: hangingPlan(started) })
    const waits: number[] = []
    const baker = new Lod2Baker({ llm: fake }, {
      logger: quietLogger(),
      maxRetries: 2,
      retryBaseDelayMs: 100,
      retryMaxDelayMs: 1_000,
      wait: async (delay) => { waits.push(delay) },
    })
    const pending = baker.enqueue(makePrebakeRequest(fixture.session, fixture.folds), triggerOf(fixture.session))
    await started.promise
    baker.dispose()
    expect(await pending).toBeUndefined()
    expect(fake.calls).toHaveLength(1)
    expect(waits).toEqual([])
    expect(artifactEvents(await fixture.session.readEvents())).toHaveLength(0)
    expect(await baker.enqueue(makePrebakeRequest(fixture.session, fixture.folds), triggerOf(fixture.session)))
      .toBeUndefined()
    expect(fake.calls).toHaveLength(1)
  })

  it('settles an active job immediately on unload even when an adapter delays honoring its abort signal', async () => {
    const fixture = await managedLod1Session('baker-slow-abort', 2)
    const started = deferred<void>()
    const release = deferred<void>()
    const fake = createFakeLlm({
      plan: async function* (): AsyncIterable<StreamChunk> {
        started.resolve()
        yield { type: 'block-start', index: 0, blockType: 'text' } as StreamChunk
        await release.promise
        yield* successChunks(markdownAnswer('Late completion must be ignored.'))
      },
    })
    const baker = new Lod2Baker({ llm: fake }, {
      logger: quietLogger(),
      maxRetries: 0,
      retryBaseDelayMs: 1,
      retryMaxDelayMs: 2,
    })
    const pending = baker.enqueue(makePrebakeRequest(fixture.session, fixture.folds), triggerOf(fixture.session))
    await started.promise
    baker.dispose()
    expect(await pending).toBeUndefined()
    release.resolve()
    await new Promise<void>(resolve => setTimeout(resolve, 10))
    expect(fake.calls).toHaveLength(1)
    expect(artifactEvents(await fixture.session.readEvents())).toHaveLength(0)
  })

  it('aborts retry backoff waits cleanly', async () => {
    const controller = new AbortController()
    const waiting = waitForRetry(60_000, controller.signal)
    controller.abort(new Error('cancel backoff'))
    await expect(waiting).rejects.toThrow('cancel backoff')
  })
})

describe('bounded retries, backoff, and graceful degradation', () => {
  it('retries 429 and invalid Markdown, honors provider retry-after, and records only the final artifact', async () => {
    const fixture = await managedLod1Session('baker-retry-success', 2)
    const fake = createFakeLlm({
      efforts: ['low'],
      plan: async function* (index: number): AsyncIterable<StreamChunk> {
        if (index === 0) {
          yield {
            type: 'finish',
            reason: {
              kind: 'error',
              failure: {
                message: 'rate limited',
                code: 'RATE_LIMIT',
                status: 429,
                providerRetryAfterMs: 150,
              },
            },
          } as StreamChunk
          return
        }
        if (index === 1) {
          yield* successChunks('not markdown')
          return
        }
        yield* successChunks(markdownAnswer('Recovered after transient failures.', [
          { rule: 'Keep deepseek-v4.1-flash unchanged.' },
        ]))
      },
    })
    const waits: number[] = []
    const logger = quietLogger()
    const baker = new Lod2Baker({ llm: fake }, {
      logger,
      maxRetries: 2,
      retryBaseDelayMs: 100,
      retryMaxDelayMs: 1_000,
      wait: async (delay) => { waits.push(delay) },
    })
    try {
      const artifact = await baker.enqueue(makePrebakeRequest(fixture.session, fixture.folds), triggerOf(fixture.session))
      expect(artifact).toBeDefined()
      expect(fake.calls).toHaveLength(3)
      expect(waits).toEqual([150, 200])
      expect(artifactEvents(await fixture.session.readEvents())).toHaveLength(1)
      expect(logger.warnings.some(message => message.includes('rate limited'))).toBe(true)
    } finally {
      baker.dispose()
    }
  })

  it('caps network/parse retries, cools the key, and never re-executes it until session disposal', async () => {
    const fixture = await managedLod1Session('baker-retry-exhaust', 2)
    const fake = createFakeLlm({
      plan: async function* (index: number): AsyncIterable<StreamChunk> {
        if (index === 0) throw new TypeError('fetch failed: ECONNRESET')
        yield* successChunks('not markdown')
      },
    })
    const waits: number[] = []
    const logger = quietLogger()
    const baker = new Lod2Baker({ llm: fake }, {
      logger,
      maxRetries: 2,
      retryBaseDelayMs: 100,
      retryMaxDelayMs: 1_000,
      wait: async (delay) => { waits.push(delay) },
    })
    try {
      const request = makePrebakeRequest(fixture.session, fixture.folds)
      expect(await baker.enqueue(request, triggerOf(fixture.session))).toBeUndefined()
      expect(fake.calls).toHaveLength(3)
      expect(waits).toEqual([100, 200])
      expect(artifactEvents(await fixture.session.readEvents())).toHaveLength(0)
      expect(baker.list(String(fixture.session.id))).toEqual([])
      expect(await baker.enqueue(request, triggerOf(fixture.session))).toBeUndefined()
      expect(fake.calls).toHaveLength(3)
      expect(logger.warnings.some(message => message.includes('cooled'))).toBe(true)
    } finally {
      baker.dispose()
    }
  })

  it('retries and then cools a key when the strict compression gate rejects valid output', async () => {
    const fixture = await managedLod1Session('baker-gate-reject', 1, true)
    const fake = createFakeLlm({
      plan: successPlan(markdownAnswer('x'.repeat(3_000))),
    })
    const waits: number[] = []
    const logger = quietLogger()
    const baker = new Lod2Baker({ llm: fake }, {
      logger,
      maxRetries: 1,
      retryBaseDelayMs: 100,
      retryMaxDelayMs: 1_000,
      wait: async (delay) => { waits.push(delay) },
    })
    try {
      const request = makePrebakeRequest(fixture.session, fixture.folds)
      expect(await baker.enqueue(request, triggerOf(fixture.session))).toBeUndefined()
      expect(fake.calls).toHaveLength(2)
      expect(waits).toEqual([100])
      expect(artifactEvents(await fixture.session.readEvents())).toHaveLength(0)
      expect(baker.list(String(fixture.session.id))).toEqual([])
      expect(logger.warnings.some(message => message.includes('compression gate'))).toBe(true)
    } finally {
      baker.dispose()
    }
  })

  it('clears per-session preparation and mirror bookkeeping when a session is disposed', () => {
    const baker = new Lod2Baker({ llm: createFakeLlm({ plan: successPlan() }) }, { logger: quietLogger() })
    const id = 'baker-cancel-cleanup'
    const anyBaker = baker as any
    anyBaker.prepared.set(id, Promise.resolve())
    anyBaker.forkPeerIds.set(id, ['parent'])
    anyBaker.mirrorMeta.set('child-job', { sessionId: id })
    anyBaker.mirrorJobs.set('child-job', Promise.resolve(undefined))
    baker.cancelSession(id)
    expect(anyBaker.prepared.has(id)).toBe(false)
    expect(anyBaker.forkPeerIds.has(id)).toBe(false)
    expect(anyBaker.mirrorMeta.has('child-job')).toBe(false)
    expect(anyBaker.mirrorJobs.has('child-job')).toBe(false)
    baker.dispose()
  })

  it('keeps a validated artifact in memory when sidecar persistence fails and reuses it without another call', async () => {
    const fixture = await managedLod1Session('baker-sidecar-fail', 2)
    const fake = createFakeLlm({ plan: successPlan(markdownAnswer('In-memory fallback is valid.')) })
    const logger = quietLogger()
    let appendCalls = 0
    const failingAppend: any = () => {
      appendCalls += 1
      throw new Error('sidecar disk full')
    }
    const baker = new Lod2Baker({ llm: fake }, {
      logger,
      maxRetries: 0,
      retryBaseDelayMs: 1,
      retryMaxDelayMs: 2,
      appendRecord: failingAppend,
    })
    try {
      const request = makePrebakeRequest(fixture.session, fixture.folds)
      const artifact = await baker.enqueue(request, triggerOf(fixture.session))
      expect(artifact).toBeDefined()
      expect(baker.list(String(fixture.session.id))).toEqual([artifact])
      expect(artifactEvents(await fixture.session.readEvents())).toHaveLength(0)
      expect(appendCalls).toBe(1)
      expect(await baker.enqueue(request, triggerOf(fixture.session))).toBe(artifact)
      expect(fake.calls).toHaveLength(1)
      expect(logger.warnings.some(message => message.includes('keeping in-memory fallback'))).toBe(true)
    } finally {
      baker.dispose()
    }
  })
})
