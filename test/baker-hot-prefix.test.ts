import { describe, expect, it } from 'vitest'
import type { StreamChunk, ToolSchema } from '@deepseek-ai/dsh-llm'
import { SessionGuard } from '../src/host/guard.js'
import { Lod2Baker } from '../src/host/baker.js'
import { commitLod1Fold } from '../src/host/commit.js'
import {
  appendAssistantMessage,
  appendUserMessage,
  createRealSession,
  textBlock,
} from './fixtures.js'
import {
  createFakeLlm,
  makePrebakeRequest,
  markdownAnswer,
  managedLod1Session,
  quietLogger,
  successPlan,
} from './baker-helpers.js'

const TOOL: ToolSchema = {
  name: 'probe',
  description: 'probe tool',
  parameters: { type: 'object', properties: {} },
}

async function hotFixture(id: string): Promise<any> {
  const { session, data } = createRealSession(id)
  const guard = new SessionGuard({ configHash: 'cfg', logger: { warn() {} } })
  guard.noteSessionCreated(session)
  expect(await guard.classify(session)).toBe('managed')
  for (let turn = 1; turn <= 2; turn += 1) {
    session.append('turn/start', { turn })
    appendUserMessage(session, 'Requirement ' + String(turn) + ': keep main-model cache. ' + 'u'.repeat(500))
    if (turn === 1) {
      session.append('request/header', {
        header: {
          config: { provider: 'main-provider', model: 'main-model' },
          tools: [TOOL],
        },
        reason: 'initial',
      } as any)
    }
    appendAssistantMessage(session, [textBlock('Conclusion ' + String(turn) + ' with file src/x.ts. ' + 'a'.repeat(400))])
    session.append('turn/end', { turn, reason: { kind: 'completed' } })
  }
  const folds: any[] = []
  for (let index = 0; index < 2; index += 1) {
    folds.push(await commitLod1Fold({ session, startIndex: index, endIndex: index + 1, configHash: 'cfg' }))
  }
  // New raw content after the target batch must be cut off by the hot prefix boundary.
  session.append('turn/start', { turn: 3 })
  appendUserMessage(session, 'FUTURE_AFTER_TARGET_SECRET')
  appendAssistantMessage(session, 'FUTURE_REPLY_SECRET')
  session.append('turn/end', { turn: 3, reason: { kind: 'completed' } })
  return { session, data, guard, folds }
}

describe('Lod2Baker hot-prefix truncation with cache gate', () => {
  it.each(['AUTH', 'ACCOUNT_QUOTA'])('does not retry a hot-prefix %s failure', async (code) => {
    const fixture = await hotFixture('baker-hot-nonretry-' + code)
    const fake = createFakeLlm({
      efforts: [],
      plan: async function* (): AsyncIterable<StreamChunk> {
        yield {
          type: 'finish',
          reason: { kind: 'error', failure: { message: 'terminal failure', code } },
        } as StreamChunk
      },
    })
    const waits: number[] = []
    const baker = new Lod2Baker({ llm: fake }, {
      logger: quietLogger(), maxRetries: 2, retryBaseDelayMs: 10, retryMaxDelayMs: 100,
      wait: async (delay) => { waits.push(delay) },
    })
    try {
      const artifact = await baker.enqueue(makePrebakeRequest(fixture.session, fixture.folds), {
        session: fixture.session,
        modelSelection: { provider: 'main-provider', model: 'main-model' },
        lastCachedNodeSeq: Number(fixture.folds[1].seq),
      })
      expect(artifact).toBeUndefined()
      expect(fake.calls).toHaveLength(1)
      expect(waits).toEqual([])
    } finally {
      baker.dispose()
    }
  })

  it('passes a hot-prefix 429 providerRetryAfterMs into retry backoff', async () => {
    const fixture = await hotFixture('baker-hot-retry-after')
    const fake = createFakeLlm({
      efforts: [],
      plan: async function* (index: number): AsyncIterable<StreamChunk> {
        if (index === 0) {
          yield {
            type: 'finish',
            reason: {
              kind: 'error',
              failure: {
                message: 'rate limited', code: 'RATE_LIMIT', status: 429, providerRetryAfterMs: 150,
              },
            },
          } as StreamChunk
          return
        }
        yield* successPlan(markdownAnswer('Recovered after hot-prefix rate limit.'))(index)
      },
    })
    const waits: number[] = []
    const baker = new Lod2Baker({ llm: fake }, {
      logger: quietLogger(), maxRetries: 1, retryBaseDelayMs: 10, retryMaxDelayMs: 1_000,
      wait: async (delay) => { waits.push(delay) },
    })
    try {
      const artifact = await baker.enqueue(makePrebakeRequest(fixture.session, fixture.folds), {
        session: fixture.session,
        modelSelection: { provider: 'main-provider', model: 'main-model' },
        lastCachedNodeSeq: Number(fixture.folds[1].seq),
      })
      expect(artifact?.level).toBe(2)
      expect(fake.calls).toHaveLength(2)
      expect(waits).toEqual([150])
    } finally {
      baker.dispose()
    }
  })

  it('keeps every parent in a descending-seq surface batch and cuts only after the rightmost surface parent', async () => {
    const { session } = createRealSession('baker-hot-prefix-nonmonotonic')
    const guard = new SessionGuard({ configHash: 'cfg', logger: { warn() {} } })
    guard.noteSessionCreated(session)
    expect(await guard.classify(session)).toBe('managed')
    for (let turn = 1; turn <= 3; turn += 1) {
      session.append('turn/start', { turn } as any)
      appendUserMessage(session, 'NONMONOTONIC_TURN_' + String(turn) + '_QUESTION ' + 'q'.repeat(300))
      if (turn === 1) {
        session.append('request/header', {
          header: {
            config: { provider: 'main-provider', model: 'main-model' },
            tools: [TOOL],
          },
          reason: 'initial',
        } as any)
      }
      appendAssistantMessage(session, [textBlock('NONMONOTONIC_TURN_' + String(turn) + '_ANSWER ' + 'a'.repeat(300))])
      session.append('turn/end', { turn, reason: { kind: 'completed' } } as any)
    }
    // Fold Turn 2 first, then Turn 1. The later Turn-1 replacement is inserted
    // at the left of the surface, so numeric seq order is [larger, smaller].
    const turn2Fold = await commitLod1Fold({ session, startIndex: 2, endIndex: 3, configHash: 'cfg' })
    const turn1Fold = await commitLod1Fold({ session, startIndex: 0, endIndex: 1, configHash: 'cfg' })
    const p1 = Number(turn1Fold.seq)
    const p2 = Number(turn2Fold.seq)
    expect(p1).toBeGreaterThan(p2)
    const surface = session.surface.nodes.map(Number)
    expect(surface.slice(0, 2)).toEqual([p1, p2])
    expect(surface.length).toBe(4)

    const fake = createFakeLlm({
      efforts: [],
      plan: successPlan(markdownAnswer('Non-monotonic parents were both present in the cached prefix.')),
    })
    const baker = new Lod2Baker({ llm: fake }, {
      logger: quietLogger(), maxRetries: 0, retryBaseDelayMs: 1, retryMaxDelayMs: 2,
    })
    try {
      const request = makePrebakeRequest(session, [turn1Fold, turn2Fold], { parentFoldSeqs: [p1, p2] })
      const artifact = await baker.enqueue(request, {
        session,
        lastCachedNodeSeq: p2,
        modelSelection: { provider: 'main-provider', model: 'main-model' },
      })
      expect(artifact?.level).toBe(2)
      expect(fake.calls).toHaveLength(1)
      const messages = (fake.calls[0]?.options as any).messages as Array<{ content: Array<{ text?: string }> }>
      const serialized = JSON.stringify(messages)
      const textBlocks = messages.flatMap(message => message.content.map(block => block.text ?? ''))
      expect(textBlocks).toContain(turn1Fold.text)
      expect(textBlocks).toContain(turn2Fold.text)
      expect(serialized).toContain('NONMONOTONIC_TURN_1')
      expect(serialized).toContain('NONMONOTONIC_TURN_2')
      expect(serialized).not.toContain('NONMONOTONIC_TURN_3')
      expect(messages[messages.length - 2]?.content[0]?.text).toBe(turn2Fold.text)
    } finally {
      baker.dispose()
    }
  })

  it('reuses the original main request/header/tools and truncates at the last cached target card', async () => {
    const fixture = await hotFixture('baker-hot-prefix')
    const fake = createFakeLlm({
      efforts: [],
      plan: successPlan(markdownAnswer('Hot prefix stage complete; verify next.', [
        { rule: 'Keep main-model route and threshold 0.85.' },
      ])),
    })
    const baker = new Lod2Baker({ llm: fake }, {
      logger: quietLogger(),
      maxRetries: 0,
      retryBaseDelayMs: 1,
      retryMaxDelayMs: 2,
    })
    try {
      const request = makePrebakeRequest(fixture.session, fixture.folds)
      const lastParentSeq = Number(fixture.folds[1].seq)
      const artifact = await baker.enqueue(request, {
        session: fixture.session,
        modelSelection: { provider: 'main-provider', model: 'main-model' },
        lastCachedNodeSeq: lastParentSeq,
      })
      expect(artifact?.level).toBe(2)
      expect(fake.calls).toHaveLength(1)
      expect(fake.calls[0]?.config).toMatchObject({ provider: 'main-provider', model: 'main-model' })
      const options = fake.calls[0]?.options as any
      expect(options.purpose).toBe('ctxlod-lod2')
      expect(options.tools).toEqual([TOOL])
      expect(Object.prototype.hasOwnProperty.call(options, 'sessionId')).toBe(false)
      expect(options.sessionId).toBeUndefined()
      expect(options.system).toBeUndefined()
      const messages = options.messages as Array<{ content: Array<{ text?: string }> }>
      const serialized = JSON.stringify(messages)
      expect(serialized).not.toContain('FUTURE_AFTER_TARGET_SECRET')
      expect(serialized).not.toContain('FUTURE_REPLY_SECRET')
      // Everything up to (and including) the last target card is the exact hot prefix.
      expect(messages[messages.length - 2]?.content[0]?.text).toBe(fixture.folds[1].text)
      expect(serialized).toContain('Requirement 1')
      expect(serialized).toContain('Requirement 2')
      const appendedPrompt = messages[messages.length - 1]?.content[0]?.text ?? ''
      expect(appendedPrompt).toContain('## 刚性约定与约束')
      expect(appendedPrompt).toContain('共 2 段已归档的 LOD1 记录')
      expect(appendedPrompt).not.toContain(fixture.folds[1].text)
      expect(artifact?.text).toContain('LOD2级归档，id：L2-1')
      expect(artifact?.text).toContain('### 阶段约定与约束（截至 L1-2；如后续归档有更新，以后续为准）')
      expect(artifact?.text).toContain('Keep main-model route and threshold 0.85.')
      expect(artifact?.text).toContain('### 阶段总览与用户诉求')
      expect(artifact?.text).not.toContain('<coverage>')
    } finally {
      baker.dispose()
    }
  })

  it('waits until the last target card is confirmed cached by the next main-model request', async () => {
    const fixture = await hotFixture('baker-hot-prefix-defer')
    const fake = createFakeLlm({
      efforts: [],
      plan: successPlan(markdownAnswer('Deferred hot prefix completed.')),
    })
    const baker = new Lod2Baker({ llm: fake }, {
      logger: quietLogger(),
      maxRetries: 0,
      retryBaseDelayMs: 1,
      retryMaxDelayMs: 2,
    })
    try {
      const request = makePrebakeRequest(fixture.session, fixture.folds)
      const lastParentSeq = Number(fixture.folds[1].seq)
      const pending = baker.enqueue(request, {
        session: fixture.session,
        lastCachedNodeSeq: lastParentSeq - 1,
      })
      await new Promise<void>(resolve => setTimeout(resolve, 25))
      expect(fake.calls).toHaveLength(0)
      baker.noteCachedBoundary(String(fixture.session.id), lastParentSeq)
      await expect(pending).resolves.toBeDefined()
      expect(fake.calls).toHaveLength(1)
      const messages = (fake.calls[0]?.options as any).messages as Array<{ content: Array<{ text?: string }> }>
      expect(messages[messages.length - 2]?.content[0]?.text).toBe(fixture.folds[1].text)
      expect(JSON.stringify(messages)).not.toContain('FUTURE_AFTER_TARGET_SECRET')
    } finally {
      baker.dispose()
    }
  })

  it('uses the cold independent path for an explicit summary route even when a hot header exists', async () => {
    const fixture = await hotFixture('baker-explicit-cold')
    const fake = createFakeLlm({
      efforts: ['high'],
      plan: successPlan(markdownAnswer('Cold independent route completed.')),
    })
    const baker = new Lod2Baker({ llm: fake }, {
      route: { provider: 'summary-provider', model: 'summary-model' },
      logger: quietLogger(),
      maxRetries: 0,
      retryBaseDelayMs: 1,
      retryMaxDelayMs: 2,
    })
    try {
      const request = makePrebakeRequest(fixture.session, fixture.folds)
      const artifact = await baker.enqueue(request, { session: fixture.session })
      expect(artifact?.level).toBe(2)
      expect(fake.calls).toHaveLength(1)
      expect(fake.calls[0]?.config).toMatchObject({ provider: 'summary-provider', model: 'summary-model', reasoningEffort: 'high' })
      const options = fake.calls[0]?.options as any
      expect(options.system).toBeUndefined()
      expect(options.tools).toBeUndefined()
      expect(options.sessionId).toBeUndefined()
      const cold = options.messages[0]?.content?.[0]?.text as string
      expect(cold).toContain('以下是待压缩的 2 张已冻结 LOD1 归档')
      expect(cold).toContain('## 刚性约定与约束')
      expect(cold).toContain(fixture.folds[0].text)
      expect(cold).not.toContain('FUTURE_AFTER_TARGET_SECRET')
    } finally {
      baker.dispose()
    }
  })

  it('falls back to a cold call when the fixture has no replayable request/header', async () => {
    const fixture = await managedLod1Session('baker-no-header-fallback', 2)
    const fake = createFakeLlm({
      efforts: [],
      plan: successPlan(markdownAnswer('No-header cold fallback completed.')),
    })
    const baker = new Lod2Baker({ llm: fake }, {
      logger: quietLogger(),
      maxRetries: 0,
      retryBaseDelayMs: 1,
      retryMaxDelayMs: 2,
    })
    try {
      const artifact = await baker.enqueue(makePrebakeRequest(fixture.session, fixture.folds), {
        session: fixture.session,
        modelSelection: { provider: 'test-provider', model: 'test-model' },
      })
      expect(artifact?.level).toBe(2)
      expect(fake.calls).toHaveLength(1)
      const options = fake.calls[0]?.options as any
      expect(options.tools).toBeUndefined()
      expect(options.system).toBeUndefined()
      expect(options.messages[0]?.content?.[0]?.text).toContain('以下是待压缩的 2 张已冻结 LOD1 归档')
    } finally {
      baker.dispose()
    }
  })
})
