import { describe, expect, it } from 'vitest'
import type { PrebakeRequest, SolverRules } from '../src/core/solver.js'
import type { Session } from '@deepseek-ai/dsh-session'
import {
  Lod2Baker,
  restoredLodArtifacts,
} from '../src/host/baker.js'
import { commitHigherLodFold, commitLod1Fold } from '../src/host/commit.js'
import { collectLod2Parents, renderLod2Artifact } from '../src/core/lod2.js'
import {
  Orchestrator,
  selectAvailableLodArtifacts,
} from '../src/host/orchestrator.js'
import { SessionGuard } from '../src/host/guard.js'
import {
  appendAssistantMessage,
  appendUserMessage,
  createRealSession,
  restoreRealSession,
} from './fixtures.js'
import {
  artifactEvents,
  createFakeLlm,
  emitPreStep,
  markdownAnswer,
  makePrebakeRequest,
  managedLod1Session,
  orchestrationContext,
  quietLogger,
  sha256Json,
  successPlan,
  waitFor,
} from './baker-helpers.js'

const RULES: Partial<SolverRules> = {
  // The fixtures are tiny; use small explicit per-layer thresholds so the
  // independent LOD1->LOD2 and LOD2->LOD3 quota edges are exercised quickly.
  lod1PrebakeTokens: 1,
  lod1ReplaceTokens: 1,
  lod2PlusPrebakeTokens: 1,
  lod2PlusReplaceTokens: 1,
}

const STAGE_MARKDOWN = markdownAnswer('Stage complete; verification and the next checkpoint remain unresolved.', [
  { rule: 'Keep deepseek-v4.1-flash, threshold 0.85, and D:\\Development\\AI\\dsh-ctx-lod exactly.' },
])

describe('Phase 3B end-to-end closed loop', () => {
  it('bakes asynchronously, restores the artifact across restart, consumes it without a model call, and keeps derived bytes stable', async () => {
    const fixture = await managedLod1Session('integration-restart', 2)
    const fake = createFakeLlm({
      efforts: ['high', 'xhigh', 'max'],
      plan: successPlan(STAGE_MARKDOWN),
    })
    const { ctx, bus, warnings } = orchestrationContext(fake)
    const requests: PrebakeRequest[] = []
    const baker = new Lod2Baker(ctx, {
      guard: fixture.guard,
      logger: ctx.logger,
      maxRetries: 0,
      retryBaseDelayMs: 1,
      retryMaxDelayMs: 2,
    })
    baker.attach(ctx)
    const orchestrator = new Orchestrator(ctx, {
      configHash: 'cfg',
      guard: fixture.guard,
      logger: ctx.logger,
      solverRules: RULES,
      artifactSource: baker,
      onPrebakeRequest: (request, trigger) => {
        requests.push(request)
        return baker.submit(request, trigger).admission
      },
    })
    orchestrator.attach(ctx)
    try {
      await emitPreStep(bus, fixture.session)
      expect(requests).toHaveLength(1)
      await waitFor(async () => artifactEvents(await fixture.session.readEvents()).length === 1)
      const eventsAfterBake: any[] = await fixture.session.readEvents()
      const recordEvent = artifactEvents(eventsAfterBake)[0]
      expect(recordEvent.ignorable).toBe(true)
      expect(recordEvent.data.parentFoldSeqs).toEqual(fixture.folds.map(fold => Number(fold.seq)))
      const artifact = baker.list(String(fixture.session.id))[0]
      expect(artifact).toBeDefined()
      expect(fake.calls).toHaveLength(1)
      expect(fake.calls[0]?.config).toMatchObject({
        provider: 'test-provider',
        model: 'test-model',
        reasoningEffort: 'high',
      })
      expect(fake.calls[0]?.options?.purpose).toBe('ctxlod-lod2')
      expect(fake.calls[0]?.options?.sessionId).toBeUndefined()
      expect((fake.calls[0]?.options as any)?.tools).toBeUndefined()

      // Simulated restart before the brick is consumed: only the durable
      // sidecar + inherited LOD1 surface exist in this fresh Session.
      const restored = restoreRealSession(String(fixture.session.id), fixture.data.events)
      const restoredGuard = new SessionGuard({ configHash: 'cfg', logger: quietLogger() })
      expect(await restoredGuard.classify(restored.session)).toBe('managed')
      const forbidden = createFakeLlm({
        efforts: ['high'],
        plan: async function* () { throw new Error('restored artifact must not call the LLM') },
      })
      const restoredHarness = orchestrationContext(forbidden)
      const restoredRequests: PrebakeRequest[] = []
      const restoredOrchestrator = new Orchestrator(restoredHarness.ctx, {
        configHash: 'cfg',
        guard: restoredGuard,
        logger: restoredHarness.ctx.logger,
        solverRules: RULES,
        artifactSource: {
          list: () => [],
          listBakeTasks: () => restoredRequests.map(request => ({
            kind: 'lod2' as const, key: request.key, targetLevel: request.targetLevel,
            parentFoldSeqs: [...request.parentFoldSeqs], parentCardIds: [...(request.parentCardIds ?? [])],
            status: 'waiting-cache' as const, elapsedMs: 0, attempts: 1,
          })),
        },
        onPrebakeRequest: (request) => {
          restoredRequests.push(request)
          return { accepted: true, status: 'queued', key: request.key }
        },
      })
      restoredOrchestrator.attach(restoredHarness.ctx)
      try {
        await emitPreStep(restoredHarness.bus, restored.session)
        expect(forbidden.prepareCall).not.toHaveBeenCalled()
        // Recursion continues into the freshly promoted LOD2 layer and emits
        // its L3 pre-bake request in the same pre-step.
        expect(restoredRequests).toHaveLength(1)
        expect(restoredRequests[0]).toMatchObject({ targetLevel: 3 })
        const consumed: any[] = await restored.session.readEvents()
        const lod2Events = consumed.filter(event => event.data?.source?.kind === 'ctxlod-lod2')
        expect(lod2Events).toHaveLength(1)
        expect(lod2Events[0].data.content).toEqual([{ type: 'text', text: artifact?.text }])
        expect(lod2Events[0].data.source.parentFoldSeqs).toEqual(fixture.folds.map(fold => Number(fold.seq)))
        expect(restored.session.surface.nodes).toHaveLength(1)
        expect((restored.session.deriveMessages()[0] as any).content).toEqual([{ type: 'text', text: artifact?.text }])
        expect(lod2Events[0].data.source.cardTokens).toBe(artifact?.cardTokens)
        expect(lod2Events[0].data.source.sourceSpans).toEqual(artifact?.sourceSpans)

        const hash = sha256Json(restored.session.deriveMessages())
        const again = restoreRealSession(String(fixture.session.id), restored.data.events)
        expect(sha256Json(again.session.deriveMessages())).toBe(hash)
        expect(again.session.surface.nodes.map(Number)).toEqual([Number(lod2Events[0].seq)])
        expect(restoredLodArtifacts(consumed)).toHaveLength(1)

        // Once the LOD1 parents are consumed, the old sidecar is stale and is
        // removed from the solver's availableArtifacts set.
        expect(selectAvailableLodArtifacts(
          restoredLodArtifacts(consumed),
          [],
          again.session.surface.nodes.map(Number),
        )).toEqual([])

        // A further live projection must not re-consume the stale LOD2
        // sidecar; the next request, if any, is for the new LOD2 parent.
        await emitPreStep(restoredHarness.bus, restored.session)
        expect(forbidden.prepareCall).not.toHaveBeenCalled()
        expect(restoredRequests).toHaveLength(1)
        expect(restoredRequests[0]).toMatchObject({
          targetLevel: 3,
          parentFoldSeqs: [Number(lod2Events[0].seq)],
        })
        expect(restored.session.surface.nodes.map(Number)).toEqual([Number(lod2Events[0].seq)])
      } finally {
        restoredOrchestrator.dispose()
      }
      expect(warnings).toEqual([])
    } finally {
      orchestrator.dispose()
      baker.dispose()
    }
  })

  it('restores inherited artifacts for a seeded fork and consumes them with zero wait and zero model calls', async () => {
    const fixture = await managedLod1Session('integration-fork', 2)
    const fake = createFakeLlm({ efforts: ['low'], plan: successPlan(STAGE_MARKDOWN) })
    const { ctx, bus } = orchestrationContext(fake)
    const baker = new Lod2Baker(ctx, {
      guard: fixture.guard,
      logger: ctx.logger,
      maxRetries: 0,
      retryBaseDelayMs: 1,
      retryMaxDelayMs: 2,
    })
    const orchestrator = new Orchestrator(ctx, {
      configHash: 'cfg',
      guard: fixture.guard,
      logger: ctx.logger,
      solverRules: RULES,
      artifactSource: baker,
      onPrebakeRequest: (request, trigger) => { void baker.enqueue(request, trigger) },
    })
    orchestrator.attach(ctx)
    try {
      await emitPreStep(bus, fixture.session)
      await waitFor(async () => artifactEvents(await fixture.session.readEvents()).length === 1)
      const artifact = baker.list(String(fixture.session.id))[0]
      expect(artifact).toBeDefined()

      const fork = restoreRealSession(String(fixture.session.id), fixture.data.events, true)
      const forkGuard = new SessionGuard({ configHash: 'cfg', logger: quietLogger() })
      expect(await forkGuard.classify(fork.session)).toBe('managed')
      const inheritedCount = Number(fork.session.seq)
      const forkView = new Proxy(fork.session, {
        get(target, property, receiver) {
          if (property === 'inheritedEventCount') return inheritedCount
          if (property === 'header') return { ...target.header, isSeeded: true }
          const value = Reflect.get(target, property, receiver)
          return typeof value === 'function' ? value.bind(target) : value
        },
      }) as Session

      const forbidden = createFakeLlm({
        efforts: ['low'],
        plan: async function* () { throw new Error('fork artifact must not call the LLM') },
      })
      const forkHarness = orchestrationContext(forbidden)
      const forkRequests: PrebakeRequest[] = []
      const forkOrchestrator = new Orchestrator(forkHarness.ctx, {
        configHash: 'cfg',
        guard: forkGuard,
        logger: forkHarness.ctx.logger,
        solverRules: RULES,
        artifactSource: { list: () => [] },
        onPrebakeRequest: (request) => { forkRequests.push(request) },
      })
      forkOrchestrator.attach(forkHarness.ctx)
      try {
        await emitPreStep(forkHarness.bus, forkView)
        expect(forbidden.prepareCall).not.toHaveBeenCalled()
        // The same recursive check emits the next LOD2->LOD3 pre-bake request.
        expect(forkRequests).toHaveLength(1)
        expect(forkRequests[0]).toMatchObject({ targetLevel: 3 })
        expect(fork.session.surface.nodes).toHaveLength(1)
        const fold = (await fork.session.readEvents()).find(event => event.data?.source?.kind === 'ctxlod-lod2') as any
        expect(fold?.data.content).toEqual([{ type: 'text', text: artifact?.text }])
      } finally {
        forkOrchestrator.dispose()
      }
    } finally {
      orchestrator.dispose()
      baker.dispose()
    }
  })

  it('closes a recursive LOD2→LOD3 Orchestrator + Baker promotion loop without blocking the main pre-step', async () => {
    const fixture = await managedLod1Session('integration-recursive', 2)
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
    const lod2Fold = await commitHigherLodFold({
      session: fixture.session,
      startIndex: 0,
      endIndex: 1,
      configHash: 'cfg',
      artifact: lod2.artifact,
    })
    expect(fixture.session.surface.nodes.map(Number)).toEqual([Number(lod2Fold.seq)])

    const fake = createFakeLlm({
      efforts: ['high', 'xhigh'],
      plan: successPlan(markdownAnswer('Recursive stage is now compact.')),
    })
    const { ctx, bus } = orchestrationContext(fake)
    const requests: PrebakeRequest[] = []
    const baker = new Lod2Baker(ctx, {
      guard: fixture.guard,
      logger: ctx.logger,
      maxRetries: 0,
      retryBaseDelayMs: 1,
      retryMaxDelayMs: 2,
    })
    const orchestrator = new Orchestrator(ctx, {
      configHash: 'cfg',
      guard: fixture.guard,
      logger: ctx.logger,
      solverRules: RULES,
      artifactSource: baker,
      onPrebakeRequest: (request, trigger) => {
        requests.push(request)
        void baker.enqueue(request, trigger)
      },
    })
    orchestrator.attach(ctx)
    try {
      await emitPreStep(bus, fixture.session)
      expect(requests).toHaveLength(1)
      expect(requests[0]).toMatchObject({ targetLevel: 3, parentFoldSeqs: [Number(lod2Fold.seq)] })
      await waitFor(async () => artifactEvents(await fixture.session.readEvents()).length === 1)
      const artifact = baker.list(String(fixture.session.id))[0]
      expect(artifact?.level).toBe(3)
      expect(fake.calls).toHaveLength(1)

      await emitPreStep(bus, fixture.session)
      const events: any[] = await fixture.session.readEvents()
      const lod3 = events.find(event => event.data?.source?.kind === 'ctxlod-lod3')
      expect(lod3).toBeDefined()
      expect(fixture.session.surface.nodes.map(Number)).toEqual([Number(lod3.seq)])
      expect(lod3?.data.content).toEqual([{ type: 'text', text: artifact?.text }])
      expect(lod3?.data.source.parentFoldSeqs).toEqual([Number(lod2Fold.seq)])
      // Recursive settlement now emits L4's pre-bake in this same pre-step.
      await waitFor(() => fake.calls.length === 2)
      expect(fake.calls).toHaveLength(2)
      expect(requests.map(request => request.targetLevel)).toEqual([3, 4])
      expect(sha256Json(fixture.session.deriveMessages())).toBe(
        sha256Json(restoreRealSession(String(fixture.session.id), fixture.data.events).session.deriveMessages()),
      )
    } finally {
      orchestrator.dispose()
      baker.dispose()
    }
  })

  it('leaves a legacy session completely untouched: no projection read, bake, model call, or write', async () => {
    const { session } = createRealSession('integration-legacy')
    session.append('turn/start', { turn: 1 })
    appendUserMessage(session, 'Legacy human conversation before any ctxlod marker. ' + 'L'.repeat(500))
    appendAssistantMessage(session, 'Legacy reply. ' + 'A'.repeat(400))
    session.append('turn/end', { turn: 1, reason: { kind: 'completed' } })
    await commitLod1Fold({ session, startIndex: 0, endIndex: 1, configHash: 'cfg' })
    const guard = new SessionGuard({ configHash: 'cfg', logger: quietLogger() })
    expect(await guard.classify(session)).toBe('legacy')

    const fake = createFakeLlm({ efforts: ['low'], plan: successPlan(STAGE_MARKDOWN) })
    const { ctx, bus } = orchestrationContext(fake)
    const requests: PrebakeRequest[] = []
    const baker = new Lod2Baker(ctx, {
      guard,
      logger: ctx.logger,
      maxRetries: 0,
      retryBaseDelayMs: 1,
      retryMaxDelayMs: 2,
    })
    baker.attach(ctx)
    const orchestrator = new Orchestrator(ctx, {
      configHash: 'cfg',
      guard,
      logger: ctx.logger,
      solverRules: RULES,
      artifactSource: baker,
      onPrebakeRequest: (request, trigger) => {
        requests.push(request)
        void baker.enqueue(request, trigger)
      },
    })
    orchestrator.attach(ctx)
    try {
      const before = await session.readEvents()
      const beforeSurface = [...session.surface.nodes]
      await emitPreStep(bus, session)
      expect(fake.resolveModelInfo).not.toHaveBeenCalled()
      expect(fake.prepareCall).not.toHaveBeenCalled()
      expect(requests).toEqual([])
      expect(baker.list(String(session.id))).toEqual([])
      expect(await session.readEvents()).toHaveLength(before.length)
      expect(session.surface.nodes).toEqual(beforeSurface)
      expect(artifactEvents(await session.readEvents())).toHaveLength(0)
    } finally {
      orchestrator.dispose()
      baker.dispose()
    }
  })
})
