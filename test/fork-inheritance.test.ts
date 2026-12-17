import { describe, expect, it } from 'vitest'
import type { Session } from '@deepseek-ai/dsh-session'
import { estimateTokens } from '../src/core/tokens.js'
import { restoredLod1Bricks, restoredTurnSummaries } from '../src/core/turn-summary.js'
import { SessionGuard } from '../src/host/guard.js'
import { TurnSummarizer } from '../src/host/turn-summarizer.js'
import { Lod2Baker, restoredLodArtifacts } from '../src/host/baker.js'
import {
  appendAssistantMessage, appendUserMessage, createRealSession, reasoningBlock, restoreRealSession, textBlock,
} from './fixtures.js'
import {
  artifactEvents, createFakeLlm, deferred, makePrebakeRequest, managedLod1Session, markdownAnswer,
  successChunks, successPlan, waitFor,
} from './baker-helpers.js'

function appendCompletedTurn(session: Session, turn: number, heavy: boolean, marker: string): number {
  session.append('turn/start', { turn } as any)
  appendUserMessage(session, 'QUESTION_' + marker)
  session.append('request/header', {
    header: {
      config: { provider: 'test-provider', model: 'test-model' },
      tools: [{ name: 'probe', description: 'probe', parameters: { type: 'object', properties: {} } }],
    },
    reason: 'initial',
  } as any)
  appendAssistantMessage(session, heavy
    ? [reasoningBlock('R'.repeat(6000)), textBlock('WORK_' + marker)]
    : textBlock('WORK_' + marker))
  appendAssistantMessage(session, 'FINAL_' + marker)
  return Number(session.append('turn/end', { turn, reason: { kind: 'completed' } } as any).seq)
}

function seededForkView(session: Session, cut: number, parentSession?: string): Session {
  return new Proxy(session, {
    get(target, property, receiver) {
      if (property === 'inheritedEventCount') return cut
      if (property === 'header') {
        return {
          ...target.header,
          isSeeded: true,
          ...(parentSession === undefined ? {} : { parentSession }),
        }
      }
      const value = Reflect.get(target, property, receiver)
      return typeof value === 'function' ? value.bind(target) : value
    },
  }) as Session
}

async function managedParent(id: string): Promise<{ session: Session; guard: SessionGuard; warnings: string[] }> {
  const { session } = createRealSession(id)
  const warnings: string[] = []
  const guard = new SessionGuard({ configHash: 'cfg', logger: { warn: (message: string) => warnings.push(message) } })
  guard.noteSessionCreated(session)
  expect(await guard.classify(session)).toBe('managed')
  return { session, guard, warnings }
}

describe('zero-rebake Fork sidecar inheritance', () => {
  it('inherits completed pre-cut brick + summary, copies nothing covering the cut, and spends zero extra LLM calls', async () => {
    const { session: parent, guard } = await managedParent('fork-source-completed')
    const end1 = appendCompletedTurn(parent, 1, true, 'TURN1')
    const cut = Number(parent.seq)
    const inheritedPrefix = await parent.readEvents()
    expect(end1).toBeLessThan(cut)

    const fake = createFakeLlm({
      plan: async function* () {
        yield* successChunks('## 一、概览\nINHERITED_PARENT_SUMMARY_ONLY')
      },
    })
    const summarizer = new TurnSummarizer({ llm: fake as any }, {
      guard,
      configHash: 'cfg',
      logger: { warn() {} },
      thresholdTokens: 100,
      maxRetries: 0,
    })
    await summarizer.handleTurnEnd(parent, (await parent.readEvents())[end1] as any)
    await waitFor(async () => (await parent.readEvents()).some(event => event.type === 'plugin:ctxlod/turn-summary'))
    expect(fake.calls).toHaveLength(1)
    expect(restoredLod1Bricks(await parent.readEvents())).toHaveLength(1)

    // This future turn is written after the child's cut and must never leak.
    const end2 = appendCompletedTurn(parent, 2, false, 'FUTURE_AFTER_CUT')
    await summarizer.handleTurnEnd(parent, (await parent.readEvents())[end2] as any)
    await waitFor(async () => restoredLod1Bricks(await parent.readEvents()).length === 2)
    expect(fake.calls).toHaveLength(1)

    const child = restoreRealSession('fork-child-completed', inheritedPrefix, true, cut).session
    expect(await guard.classify(child)).toBe('managed')
    const childSummarizer = new TurnSummarizer({ llm: fake as any }, {
      guard,
      configHash: 'cfg',
      logger: { warn() {} },
      thresholdTokens: 100,
      maxRetries: 0,
      forkLookup: {
        resolveSession: id => id === String(parent.id) ? parent : undefined,
        listSessions: () => [parent],
      },
    })
    try {
      await childSummarizer.prepare(child)
      const events = await child.readEvents()
      const bricks = restoredLod1Bricks(events)
      const summaries = restoredTurnSummaries(events)
      expect(fake.calls).toHaveLength(1) // prepare inherited without another summary call
      expect(bricks).toHaveLength(1)
      expect(bricks[0]!.turnEndSeq).toBeLessThan(cut)
      expect(bricks[0]!.text).toContain('QUESTION_TURN1')
      expect(bricks[0]!.text).not.toContain('FUTURE_AFTER_CUT')
      expect(summaries.size).toBe(1)
      expect([...summaries.values()][0]!.summaryMarkdown).toContain('INHERITED_PARENT_SUMMARY_ONLY')
      expect(events.filter(event => event.type === 'plugin:ctxlod/turn-summary')).toHaveLength(1)
      expect(events.filter(event => event.type === 'plugin:ctxlod/lod1-brick')).toHaveLength(1)
      const view = childSummarizer.list(child, events).find(item => item.record.turnStartSeq < cut)!
      expect(view.status).toBe('ready')
      expect(view.hasTurnSummary).toBe(true)
      expect(view.effectiveText).toContain('INHERITED_PARENT_SUMMARY_ONLY')
      expect(view.effectiveText.startsWith('LOD1级归档，id：未分配\n')).toBe(true)
      // Repeated prepare is exactly idempotent.
      const afterFirst = await child.readEvents()
      await childSummarizer.prepare(child)
      expect(await child.readEvents()).toHaveLength(afterFirst.length)
      expect(fake.calls).toHaveLength(1)
    } finally {
      childSummarizer.dispose()
      summarizer.dispose()
    }
  })

  it('subscribes an inherited pending brick to the parent in-flight promise with one shared LLM request', async () => {
    const { session: parent, guard } = await managedParent('fork-source-inflight')
    appendCompletedTurn(parent, 1, true, 'INFLIGHT')
    const cut = Number(parent.seq)
    const prefix = await parent.readEvents()
    const gate = deferred<void>()
    const fake = createFakeLlm({
      plan: async function* () {
        await gate.promise
        yield* successChunks('## 一、概览\nSHARED_INFLIGHT_SUMMARY')
      },
    })
    const lookup = {
      resolveSession: (id: string) => id === String(parent.id) ? parent : undefined,
      listSessions: () => [parent],
    }
    const summarizer = new TurnSummarizer({ llm: fake as any }, {
      guard,
      configHash: 'cfg',
      logger: { warn() {} },
      thresholdTokens: 100,
      maxRetries: 0,
      forkLookup: lookup,
    })
    const child = restoreRealSession('fork-child-inflight', prefix, true, cut).session
    expect(await guard.classify(child)).toBe('managed')
    try {
      const endEvent = (await parent.readEvents()).find(event => event.type === 'turn/end')!
      await summarizer.handleTurnEnd(parent, endEvent)
      await waitFor(async () => restoredLod1Bricks(await parent.readEvents()).length === 1)
      await waitFor(() => fake.calls.length === 1)
      expect(restoredTurnSummaries(await parent.readEvents()).size).toBe(0)

      await summarizer.prepare(child)
      expect(restoredLod1Bricks(await child.readEvents())).toHaveLength(1)
      expect(restoredTurnSummaries(await child.readEvents()).size).toBe(0)
      expect(fake.calls).toHaveLength(1) // just the parent's request; child did not enqueue

      gate.resolve()
      await waitFor(async () => restoredTurnSummaries(await child.readEvents()).size === 1)
      const parentSummary = [...restoredTurnSummaries(await parent.readEvents()).values()][0]!
      const childSummary = [...restoredTurnSummaries(await child.readEvents()).values()][0]!
      expect(childSummary).toEqual(parentSummary)
      expect(childSummary.summaryMarkdown).toContain('SHARED_INFLIGHT_SUMMARY')
      expect(fake.calls).toHaveLength(1)
      const childView = summarizer.list(child, await child.readEvents())[0]!
      expect(childView.status).toBe('ready')
      expect(childView.effectiveText).toContain('SHARED_INFLIGHT_SUMMARY')
      // The parent and child have independent mechanical brick hashes; both stayed frozen.
      const parentBrick = restoredLod1Bricks(await parent.readEvents())[0]!
      const childBrick = restoredLod1Bricks(await child.readEvents())[0]!
      expect(childBrick.contentHash).toBe(parentBrick.contentHash)
      expect(childBrick.text).not.toContain('SHARED_INFLIGHT_SUMMARY')
      expect(childBrick.turnSummaryStatus).toBe('pending')
    } finally {
      gate.resolve()
      summarizer.dispose()
    }
  })

  it('shares one in-flight LOD2 bake with a Fork child and mirrors the immutable artifact sidecar', async () => {
    const fixture = await managedLod1Session('baker-fork-parent', 2)
    const cut = Number(fixture.session.seq)
    const prefix = await fixture.session.readEvents()
    const gate = deferred<void>()
    const llm = createFakeLlm({
      plan: async function* () {
        await gate.promise
        for (const chunk of successChunks(markdownAnswer('Shared LOD2 artifact for both branches.'))) yield chunk
      },
    })
    const child = restoreRealSession('baker-fork-child', prefix, true, cut).session
    const lookup = {
      resolveSession: (id: string) => id === String(fixture.session.id)
        ? fixture.session
        : id === 'baker-fork-child' ? child : undefined,
      listSessions: () => [fixture.session, child],
    }
    const baker = new Lod2Baker({ llm: llm as any }, {
      logger: { warn() {} },
      maxRetries: 0,
      retryBaseDelayMs: 1,
      retryMaxDelayMs: 2,
      forkLookup: lookup,
    })
    try {
      const trigger = { session: fixture.session, modelSelection: { provider: 'test-provider', model: 'test-model' } } as const
      const parentPromise = baker.enqueue(makePrebakeRequest(fixture.session, fixture.folds), trigger)
      await waitFor(() => llm.calls.length === 1)
      await baker.prepare(child)
      const childPromise = baker.enqueue(makePrebakeRequest(child, fixture.folds), {
        session: child,
        modelSelection: trigger.modelSelection,
      })
      expect(llm.calls).toHaveLength(1) // child attached to the parent's in-flight bake
      gate.resolve()
      const [parentArtifact, childArtifact] = await Promise.all([parentPromise, childPromise])
      expect(parentArtifact).toBeDefined()
      expect(childArtifact).toEqual(parentArtifact)
      expect(llm.calls).toHaveLength(1)
      const parentRecords = artifactEvents(await fixture.session.readEvents())
      const childRecords = artifactEvents(await child.readEvents())
      expect(parentRecords).toHaveLength(1)
      expect(childRecords).toHaveLength(1)
      expect(childRecords[0]!.type).toBe(parentRecords[0]!.type)
      expect(childRecords[0]!.data).toEqual(parentRecords[0]!.data)
      expect(childRecords[0]!.ignorable).toBe(true)
      expect(restoredLodArtifacts(await child.readEvents())).toEqual([parentArtifact])
      expect(baker.list(String(child.id))).toEqual([parentArtifact])
    } finally {
      gate.resolve()
      baker.dispose()
    }
  })
})
