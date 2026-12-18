import { describe, expect, it } from 'vitest'
import {
  ARTIFACT_RECORD_TYPE,
  CompactionConflictError,
  SessionGuard,
  assertCompactionAutoDisabled,
  canonicalJson,
  computeConfigHash,
  createOverflowBridge,
  findStateRecord,
  hasConversationHistory,
  safeAppendLodRecord,
} from '../src/host/guard.js'
import {
  FakeSession,
  assistantEvent,
  event,
  fakeAgent,
  userEvent,
} from './fixtures.js'

function markerAppend(): any {
  return (session: FakeSession, type: string, data: unknown) => session.appendFake({ type, data, ignorable: true })
}

function quietLogger(): any {
  const warnings: string[] = []
  return { warnings, warn: (message: string) => warnings.push(message) }
}

describe('config hash and state records', () => {
  it('hashes equivalent objects identically regardless of key order', () => {
    expect(canonicalJson({ b: 1, a: { y: 2, x: 3 } })).toBe('{"a":{"x":3,"y":2},"b":1}')
    expect(computeConfigHash({ a: 1, b: 2 })).toBe(computeConfigHash({ b: 2, a: 1 }))
    expect(computeConfigHash({ a: 1 })).not.toBe(computeConfigHash({ a: 2 }))
  })

  it('requires ignorable:true when reading back an appended state record', async () => {
    const good = new FakeSession('record-good')
    const seq = await safeAppendLodRecord(good as any, {
      schemaVersion: 1, managed: true, activeConfigHash: 'h',
    }, markerAppend())
    expect(seq).toBe(0)
    expect(good.events[0]?.ignorable).toBe(true)
    expect(findStateRecord(good.events as any)).toEqual({ schemaVersion: 1, managed: true, activeConfigHash: 'h' })

    const bad = new FakeSession('record-bad')
    const badAppend: any = (session: FakeSession, type: string, data: unknown) => {
      // Deliberately omit ignorable:true to prove the wrapper fails closed.
      return session.appendFake({ type, data })
    }
    await expect(safeAppendLodRecord(bad as any, {
      schemaVersion: 1, managed: true, activeConfigHash: 'h',
    }, badAppend)).rejects.toThrow(/ignorable:true/)
  })

  it('asserts ignorable:true for artifact sidecar records too', async () => {
    const payload = {
      schemaVersion: 1,
      id: 'artifact-1',
      level: 2,
      text: '<lod2>frozen</lod2>',
      cardTokens: 4,
      rawTokens: 10,
      sourceSpans: [[0, 1]],
      parentFoldSeqs: [2],
      contentHash: 'hash',
    }
    const good = new FakeSession('artifact-record-good')
    const seq = await safeAppendLodRecord(good as any, ARTIFACT_RECORD_TYPE, payload as any, markerAppend())
    expect(seq).toBe(0)
    expect(good.events[0]).toMatchObject({
      type: ARTIFACT_RECORD_TYPE,
      ignorable: true,
      data: payload,
    })

    const bad = new FakeSession('artifact-record-bad')
    const badAppend: any = (session: FakeSession, type: string, data: unknown) => {
      return session.appendFake({ type, data })
    }
    await expect(safeAppendLodRecord(bad as any, ARTIFACT_RECORD_TYPE, payload as any, badAppend))
      .rejects.toThrow(/ignorable:true/)
  })
})

describe('new vs legacy session isolation', () => {
  it('treats initialization-only events as conversation-free', () => {
    expect(hasConversationHistory([
      event(0, 'session/start', {}),
      event(1, 'system/message', { message: { content: [] } }),
    ] as any)).toBe(false)
    expect(hasConversationHistory([userEvent(0, 'hi')] as any)).toBe(true)
  })

  it('adopts a new session even when initialization events already exist before the first prompt', async () => {
    const session = new FakeSession('new-with-init', [
      event(0, 'session/start', {}),
      event(1, 'system/message', { message: { id: 's', role: 'system', content: [], source: { kind: 'system-prompt' } } }),
    ])
    const guard = new SessionGuard({ configHash: 'cfg-new', appendRecord: markerAppend() })
    guard.noteSessionCreated(session as any)
    expect(await guard.classify(session as any)).toBe('managed')
    expect(session.events).toHaveLength(3)
    expect(session.events[2]?.type).toBe('plugin:ctxlod/state')
    expect(session.events[2]?.ignorable).toBe(true)
    const marker = findStateRecord(session.events as any)
    expect(marker).toEqual({ schemaVersion: 1, managed: true, activeConfigHash: 'cfg-new' })
    expect(guard.isManaged(session as any)).toBe(true)

    const before = session.events.length
    expect(await guard.classify(session as any)).toBe('managed')
    expect(session.events).toHaveLength(before)
  })

  it('leaves an old session with conversation history unmarked and hides ctx_recall', async () => {
    const session = new FakeSession('legacy', [userEvent(0, 'old conversation')])
    const guard = new SessionGuard({ configHash: 'cfg', appendRecord: markerAppend() })
    const agent = fakeAgent(session)
    expect(await guard.registerAgent(agent as any)).toBe('legacy')
    expect(session.events).toHaveLength(1)
    expect(findStateRecord(session.events as any)).toBeUndefined()
    expect(guard.isManaged(session as any)).toBe(false)
    expect(agent.restrictions).toEqual([{ deny: ['ctx_recall'] }])

    await guard.registerAgent(agent as any)
    expect(agent.restrictions).toHaveLength(1)
    expect(agent.lifts).toBe(0)

    // A resumed legacy session gets a new Agent object; it must be restricted too.
    const resumedAgent = fakeAgent(session)
    expect(await guard.registerAgent(resumedAgent as any)).toBe('legacy')
    expect(resumedAgent.restrictions).toEqual([{ deny: ['ctx_recall'] }])
    guard.dispose()
    expect(agent.lifts).toBe(1)
    expect(resumedAgent.lifts).toBe(1)
  })

  it('does not adopt a created-while-active session that already contains dialogue', async () => {
    const session = new FakeSession('active-but-old', [userEvent(0, 'existing')])
    const guard = new SessionGuard({ configHash: 'cfg', appendRecord: markerAppend() })
    guard.noteSessionCreated(session as any)
    expect(await guard.classify(session as any)).toBe('legacy')
    expect(session.events).toHaveLength(1)
  })

  it('recognizes a restored managed session by its durable marker', async () => {
    const session = new FakeSession('restored-managed')
    session.appendFake({
      type: 'plugin:ctxlod/state',
      data: { schemaVersion: 1, managed: true, activeConfigHash: 'old-cfg' },
      ignorable: true,
    })
    session.appendFake({ type: 'user/message', data: userEvent(1, 'continued conversation').data })
    session.seq = session.events.length
    const guard = new SessionGuard({ configHash: 'new-cfg', appendRecord: markerAppend() })
    expect(await guard.classify(session as any)).toBe('managed')
    expect(session.events).toHaveLength(2)
    expect(guard.isManaged(session as any)).toBe(true)
  })

  it('keeps unobserved empty and init-only sessions legacy (conservative isolation)', async () => {
    const empty = new FakeSession('empty')
    const guardEmpty = new SessionGuard({ configHash: 'cfg', appendRecord: markerAppend() })
    expect(await guardEmpty.classify(empty as any)).toBe('legacy')
    expect(empty.events).toHaveLength(0)

    const initOnly = new FakeSession('init-only', [event(0, 'session/start', {})])
    const guardOld = new SessionGuard({ configHash: 'cfg', appendRecord: markerAppend() })
    expect(await guardOld.classify(initOnly as any)).toBe('legacy')
    expect(initOnly.events).toHaveLength(1)
  })

  it('does not adopt an unmarked init-only session when agent/created reports source=resume', async () => {
    const session = new FakeSession('resumed-init', [event(0, 'session/start', {})])
    const guard = new SessionGuard({ configHash: 'cfg', appendRecord: markerAppend() })
    const listeners = new Map<string, Function>()
    guard.attach({
      on(event: string, listener: Function) { listeners.set(event, listener); return () => {} },
    } as any)
    listeners.get('session/created')!(session)
    const agent = fakeAgent(session)
    await listeners.get('agent/created')!({ agent, source: 'resume' })
    expect(guard.classificationOf(session as any)).toBe('legacy')
    expect(session.events).toHaveLength(1)
    expect(agent.restrictions).toEqual([{ deny: ['ctx_recall'] }])
  })

  it('fails closed to legacy without folding when the durable state marker write fails', async () => {
    const session = new FakeSession('marker-fails', [event(0, 'session/start', {})])
    let attempts = 0
    const failingAppend: any = () => { attempts += 1; throw new Error('marker storage failed') }
    const guard = new SessionGuard({ configHash: 'cfg', appendRecord: failingAppend, logger: quietLogger() })
    guard.noteSessionCreated(session as any)
    const agent = fakeAgent(session)
    expect(await guard.registerAgent(agent as any, { allowAdoptNew: true })).toBe('legacy')
    session.appendFake({ type: 'user/message', data: userEvent(1, 'first real message').data })
    expect(await guard.classify(session as any)).toBe('legacy')
    expect(guard.isManaged(session as any)).toBe(false)
    expect(guard.stateRecordOf(session as any)).toBeUndefined()
    expect(attempts).toBe(1)
    expect(agent.restrictions).toEqual([{ deny: ['ctx_recall'] }])
  })

  it('keeps a seeded fork of an unmarked session legacy after observing its creation, hiding only ctx_recall', async () => {
    // Real incident shape: the parent was created while the plugin was disabled (no
    // state record), then forked after re-enable. The fork is seeded, inherits the
    // unmarked prefix, and must stay legacy even though session/created was observed.
    const inherited = [
      event(0, 'permission/preset', { preset: 'workspace-write' }),
      userEvent(1, 'conversation from before the plugin was active'),
      assistantEvent(2, 'old reply'),
      event(3, 'session/end-seed', {}),
    ]
    const fork = new FakeSession('fork-of-unmarked', inherited)
    ;(fork as any).header = { version: 4, id: 'fork-of-unmarked', createdAt: 1, isSeeded: true }
    const guard = new SessionGuard({ configHash: 'cfg-fork', appendRecord: markerAppend() })
    const agent = fakeAgent(fork as any)
    guard.noteSessionCreated(fork as any)
    expect(await guard.registerAgent(agent as any, { allowAdoptNew: true })).toBe('legacy')
    expect(fork.events).toHaveLength(inherited.length)
    expect(findStateRecord(fork.events as any)).toBeUndefined()
    expect(guard.isManaged(fork as any)).toBe(false)
    expect(guard.stateRecordOf(fork as any)).toBeUndefined()
    // Only the recall tool is restricted; the globally registered experimental tool is not.
    expect(agent.restrictions).toEqual([{ deny: ['ctx_recall'] }])
  })

  it('keeps a seeded fork managed when its inherited prefix carries the durable state record', async () => {
    const fork = new FakeSession('fork-of-managed', [
      event(0, 'plugin:ctxlod/state', { schemaVersion: 1, managed: true, activeConfigHash: 'older' }, { ignorable: true }),
      userEvent(1, 'conversation from the managed parent'),
      assistantEvent(2, 'managed reply'),
    ])
    ;(fork as any).header = { version: 4, id: 'fork-of-managed', createdAt: 1, isSeeded: true }
    const guard = new SessionGuard({ configHash: 'cfg-fork', appendRecord: markerAppend() })
    const agent = fakeAgent(fork as any)
    guard.noteSessionCreated(fork as any)
    expect(await guard.registerAgent(agent as any, { allowAdoptNew: true })).toBe('managed')
    expect(fork.events).toHaveLength(3)
    expect(guard.isManaged(fork as any)).toBe(true)
    expect(agent.restrictions).toEqual([])
  })

  it('adopts a fresh session when session/created precedes agent/created with startup source', async () => {
    const listeners = new Map<string, Function>()
    const guard = new SessionGuard({ configHash: 'cfg-startup', appendRecord: markerAppend() })
    guard.attach({
      on(event: string, listener: Function) { listeners.set(event, listener); return () => {} },
    } as any)
    const session = new FakeSession('fresh-desktop', [
      event(0, 'permission/preset', { preset: 'workspace-write' }),
      event(1, 'sandbox/mode', { mode: 'workspace-write' }),
      event(2, 'approval/policy', { policy: 'ask' }),
    ])
    ;(session as any).header = { version: 4, id: 'fresh-desktop', createdAt: 0, isSeeded: false }
    const agent = fakeAgent(session as any)
    listeners.get('session/created')!(session)
    await listeners.get('agent/created')!({ agent, source: 'startup' })
    expect(guard.classificationOf(session as any)).toBe('managed')
    expect(session.events[3]).toMatchObject({ type: 'plugin:ctxlod/state', ignorable: true })
    expect(findStateRecord(session.events as any)?.activeConfigHash).toBe('cfg-startup')
    expect(agent.restrictions).toEqual([])
  })

  it('does not append or cache management if disposed while readEvents is pending', async () => {
    const session = new FakeSession('dispose-during-read', [event(0, 'session/start', {})])
    let release!: () => void
    session.readEvents = (() => new Promise(resolve => { release = () => resolve(session.events.slice(0)) })) as any
    const guard = new SessionGuard({ configHash: 'cfg', appendRecord: markerAppend() })
    guard.noteSessionCreated(session as any)
    const pending = guard.classify(session as any)
    expect(typeof release).toBe('function')
    guard.dispose()
    release()
    expect(await pending).toBe('unknown')
    expect(session.events).toHaveLength(1)
    expect(guard.isManaged(session as any)).toBe(false)
  })
})

describe('native compaction ownership and overflow bridge', () => {
  it('passes with no compactor or explicit auto:false and fails closed otherwise', () => {
    expect(() => assertCompactionAutoDisabled(undefined)).not.toThrow()
    expect(() => assertCompactionAutoDisabled({ config: { auto: false } })).not.toThrow()
    expect(() => assertCompactionAutoDisabled({ config: { auto: true } })).toThrow(CompactionConflictError)
    expect(() => assertCompactionAutoDisabled({ config: {} })).toThrow(CompactionConflictError)
    expect(() => assertCompactionAutoDisabled({})).toThrow(CompactionConflictError)
  })

  it('runs one single-flight overflow compaction and retries only after surface progress', async () => {
    const session = new FakeSession('overflow', [userEvent(0, 'long')])
    session.surface.replaceGeneration = 0
    let release!: () => void
    const gate = new Promise<void>(resolve => { release = resolve })
    let compactions = 0
    const compactor: any = {
      async compactIfNeeded(_agent: any, trigger: string, _signal: AbortSignal) {
        compactions += 1
        expect(trigger).toBe('context-overflow')
        await gate
        session.surface.replaceGeneration += 1
        return { ok: true }
      },
    }
    const logger = quietLogger()
    const bridge = createOverflowBridge(compactor, logger)
    const agent = { session } as any
    const signal = new AbortController().signal
    let nextCalls = 0
    const next = async () => { nextCalls += 1; return undefined }

    const first = bridge({ agent, failure: { code: 'CONTEXT_WINDOW_EXCEEDED' }, signal } as any, next)
    const concurrent = await bridge({ agent, failure: { code: 'CONTEXT_WINDOW_EXCEEDED' }, signal } as any, next)
    expect(concurrent).toBeUndefined()
    expect(nextCalls).toBe(1)
    expect(compactions).toBe(1)
    release()
    await expect(first).resolves.toEqual({ kind: 'retry' })
    expect(session.surface.replaceGeneration).toBe(1)
    expect(logger.warnings).toEqual([])
  })

  it('does not retry without durable surface progress and passes through other failures', async () => {
    const session = new FakeSession('no-progress', [userEvent(0, 'long')])
    const compactor: any = { async compactIfNeeded() { return null } }
    const bridge = createOverflowBridge(compactor, quietLogger())
    const agent = { session } as any
    const signal = new AbortController().signal
    let nextCalls = 0
    const next = async () => { nextCalls += 1; return undefined }
    await expect(bridge({ agent, failure: { code: 'CONTEXT_WINDOW_EXCEEDED' }, signal } as any, next)).resolves.toBeUndefined()
    expect(nextCalls).toBe(1)

    let compactCalls = 0
    const counting: any = { async compactIfNeeded() { compactCalls += 1 } }
    const bridge2 = createOverflowBridge(counting, quietLogger())
    await bridge2({ agent, failure: { code: 'RATE_LIMITED' }, signal } as any, next)
    const aborted = new AbortController()
    aborted.abort()
    await bridge2({ agent, failure: { code: 'CONTEXT_WINDOW_EXCEEDED' }, signal: aborted.signal } as any, next)
    expect(compactCalls).toBe(0)
    expect(nextCalls).toBe(3)
  })

  it('logs a compaction error and delegates to the next request-error listener', async () => {
    const session = new FakeSession('overflow-error', [userEvent(0, 'long')])
    const compactor: any = { async compactIfNeeded() { throw new Error('summary exploded') } }
    const logger = quietLogger()
    const bridge = createOverflowBridge(compactor, logger)
    let nextCalls = 0
    const result = await bridge({
      agent: { session } as any,
      failure: { code: 'CONTEXT_WINDOW_EXCEEDED' },
      signal: new AbortController().signal,
    } as any, async () => { nextCalls += 1; return undefined })
    expect(result).toBeUndefined()
    expect(nextCalls).toBe(1)
    expect(logger.warnings.join('\n')).toContain('summary exploded')
  })
})
