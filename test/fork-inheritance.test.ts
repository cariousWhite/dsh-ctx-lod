import { describe, expect, it, vi } from 'vitest'
import type { Session } from '@deepseek-ai/dsh-session'
import { appendPluginRecord } from '@deepseek-ai/dsh-session-store'
import { estimateTokens } from '../src/core/tokens.js'
import { restoredLod1Bricks, restoredTurnSegments, restoredTurnSummaries, sha256Text } from '../src/core/turn-summary.js'
import { hashLodArtifactText } from '../src/core/lod2.js'
import { SessionGuard } from '../src/host/guard.js'
import { TurnSummarizer } from '../src/host/turn-summarizer.js'
import { Orchestrator } from '../src/host/orchestrator.js'
import { executeRecall } from '../src/host/recall.js'
import { ownFoldSourceOf } from '../src/core/spans.js'
import { Lod2Baker, restoredLodArtifacts } from '../src/host/baker.js'
import * as forkInheritance from '../src/host/fork-inheritance.js'
import { discoverForkPeers, inheritedRecordFromEvent } from '../src/host/fork-inheritance.js'
import { TURN_SEGMENT_RECORD_TYPE, TURN_SUMMARY_RECORD_TYPE } from '../src/types.js'
import {
  appendAssistantMessage, appendUserMessage, createRealSession, reasoningBlock, restoreRealSession, textBlock,
} from './fixtures.js'
import {
  artifactEvents, createFakeLlm, deferred, makePrebakeRequest, managedLod1Session, markdownAnswer,
  successChunks, successPlan, waitFor, sha256Json,
} from './baker-helpers.js'

function createForkHarness(contextWindow = 5_000_000): {
  ctx: any
  preStep: (session: Session) => Promise<void>
} {
  const listeners = new Map<string, Function[]>()
  const resolveModelInfo = vi.fn(async () => ({ context: { contextWindow } }))
  const ctx: any = {
    logger: { warn() {} },
    llm: { resolveModelInfo },
    on(event: string, listener: Function) {
      const list = listeners.get(event) ?? []
      list.push(listener)
      listeners.set(event, list)
      return () => {
        const current = listeners.get(event) ?? []
        const index = current.indexOf(listener)
        if (index >= 0) current.splice(index, 1)
      }
    },
  }
  const preStep = async (session: Session): Promise<void> => {
    for (const listener of [...(listeners.get('agent/pre-step') ?? [])]) {
      let nextCalled = false
      await listener(
        {
          agent: { session }, messages: [], turn: 1, step: 1, signal: new AbortController().signal,
          modelSelection: { provider: 'test-provider', model: 'test-model' },
        },
        async () => { nextCalled = true; return { kind: 'enter', messages: [] } },
      )
      expect(nextCalled).toBe(true)
    }
  }
  return { ctx, preStep }
}

/** CJK filler is token-dense, keeping a 200k+ surface test compact. */
function han(tokens: number): string {
  return '汉'.repeat(Math.ceil(tokens / 0.65))
}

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

function appendHugeCompletedTurn(session: Session, turn: number, marker: string): number {
  session.append('turn/start', { turn } as any)
  appendUserMessage(session, 'HUGE_QUESTION_' + marker)
  session.append('request/header', {
    header: {
      config: { provider: 'test-provider', model: 'test-model' },
      tools: [{ name: 'probe', description: 'probe', parameters: { type: 'object', properties: {} } }],
    },
    reason: 'initial',
  } as any)
  appendAssistantMessage(session, [reasoningBlock(han(70_000)), textBlock('HUGE_WORK_' + marker)])
  appendAssistantMessage(session, 'HUGE_FINAL_' + marker)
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
  it('drops pre-cut sidecars whose future parent, boundary, or segment endpoint reaches the Fork cut', () => {
    const artifactText = 'LOD2级归档，id：L2-1\nARTIFACT_FUTURE_PARENT'
    const artifactData = {
      schemaVersion: 1,
      id: 'future-parent-artifact',
      level: 2,
      text: artifactText,
      cardTokens: estimateTokens(artifactText),
      rawTokens: 1,
      sourceSpans: [[0, 10]],
      parentFoldSeqs: [105],
      contentHash: hashLodArtifactText(artifactText),
      cardId: 'L2-1',
      childCardIds: [],
      descendantRanges: [],
      mediaRefs: [],
      skills: [],
      files: [],
      directives: [],
      summary: 'future parent',
    }
    const artifactEvent = {
      seq: 11, ignorable: true, type: 'plugin:ctxlod/artifact', data: artifactData,
    } as any
    expect(inheritedRecordFromEvent(artifactEvent, 100)).toBeUndefined()
    expect(inheritedRecordFromEvent({
      ...artifactEvent,
      data: { ...artifactData, parentFoldSeqs: [10] },
    }, 100)).toBeDefined()

    const segmentText = 'LOD1级阶段归档 SEGMENT_FUTURE_BOUNDARY'
    const segmentData = {
      schemaVersion: 1,
      turnStartSeq: 0,
      segmentId: 'S1-1',
      boundarySeq: 105,
      segmentStartSeq: 11,
      segmentEndSeq: 105,
      coveredMinSeq: 12,
      coveredMaxSeq: 80,
      text: segmentText,
      contentHash: sha256Text(segmentText),
      mechanicalCardTokens: 1,
      cardTokens: estimateTokens(segmentText),
      rawTokens: 1,
      nonBodyTokens: 1,
      status: 'pending',
      sourceSpans: [[12, 80]],
      configHash: 'cfg',
    }
    const segmentEvent = {
      seq: 12, ignorable: true, type: 'plugin:ctxlod/turn-segment', data: segmentData,
    } as any
    expect(inheritedRecordFromEvent(segmentEvent, 100)).toBeUndefined()
    expect(inheritedRecordFromEvent({
      ...segmentEvent,
      data: { ...segmentData, boundarySeq: 90, segmentEndSeq: 90 },
    }, 100)).toBeDefined()
  })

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
      expect(view.effectiveText.startsWith('LOD1级归档，id：L1-1\n')).toBe(true)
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

  it('subscribes an inherited pending segment to its live parent job instead of marking it failed', async () => {
    const { session: parent, guard } = await managedParent('fork-source-pending-segment')
    parent.append('turn/start', { turn: 1 } as any)
    appendUserMessage(parent, 'SEGMENT_PARENT_QUESTION')
    parent.append('request/header', {
      header: { config: { provider: 'test-provider', model: 'test-model' } },
      reason: 'initial',
    } as any)
    parent.append('step/start', { turn: 1, step: 1 } as any)
    appendAssistantMessage(parent, [reasoningBlock('R'.repeat(20_000)), textBlock('SEGMENT_WORK')])
    const end = parent.append('step/end', { turn: 1, step: 1 } as any)
    const prefix = await parent.readEvents()
    const gate = deferred<void>()
    const fake = createFakeLlm({
      efforts: [],
      plan: async function* () {
        await gate.promise
        yield* successChunks('## 复盘\nSHARED_PENDING_SEGMENT_SUMMARY')
      },
    })
    const lookup = {
      resolveSession: (id: string) => id === String(parent.id) ? parent : undefined,
      listSessions: () => [parent],
    }
    const parentSummarizer = new TurnSummarizer({ llm: fake as any }, {
      guard, configHash: 'cfg', logger: { warn() {} }, maxRetries: 0,
      lod0PrebakeTokens: 50, minSegmentRawTokens: 0, getProjections: () => [], forkLookup: lookup,
    })
    try {
      await parentSummarizer.handleStepEnd(parent, prefix[Number(end.seq)] as any)
      await waitFor(() => fake.calls.length === 1)
      const inheritedPrefix = await parent.readEvents()
      const cut = inheritedPrefix.length
      const child = restoreRealSession('fork-child-pending-segment', inheritedPrefix, true, cut).session
      expect(await guard.classify(child)).toBe('managed')
      expect(restoredTurnSegments(await parent.readEvents())[0]?.status).toBe('pending')
      await parentSummarizer.prepare(child)
      expect(restoredTurnSegments(await child.readEvents())[0]?.status).toBe('pending')
      gate.resolve()
      await waitFor(async () =>
        restoredTurnSegments(await child.readEvents())[0]?.status === 'ready')
      expect(restoredTurnSegments(await child.readEvents())[0]?.summaryMarkdown)
        .toContain('SHARED_PENDING_SEGMENT_SUMMARY')
      expect(fake.calls).toHaveLength(1)
    } finally {
      gate.resolve()
      parentSummarizer.dispose()
    }
  })

  it('updates an inherited pending segment to ready when the second inheritance pass reads the finished parent record', async () => {
    const { session: parent, guard } = await managedParent('fork-second-merge-ready')
    parent.append('turn/start', { turn: 1 } as any)
    appendUserMessage(parent, 'SECOND_MERGE_PARENT_QUESTION')
    parent.append('request/header', {
      header: { config: { provider: 'test-provider', model: 'test-model' } },
      reason: 'initial',
    } as any)
    parent.append('step/start', { turn: 1, step: 1 } as any)
    appendAssistantMessage(parent, [reasoningBlock('R'.repeat(20_000)), textBlock('SECOND_MERGE_WORK')])
    const end = parent.append('step/end', { turn: 1, step: 1 } as any)
    const prefix = await parent.readEvents()
    const cut = prefix.length
    const child = restoreRealSession('fork-second-merge-ready-child', prefix, true, cut).session
    expect(await guard.classify(child)).toBe('managed')
    const gate = deferred<void>()
    const fake = createFakeLlm({
      efforts: [],
      plan: async function* () {
        await gate.promise
        yield* successChunks('## 工作总览\nPARENT_JOB_PENDING_SUMMARY')
      },
    })
    const lookup = {
      resolveSession: (id: string) => id === String(parent.id) ? parent : undefined,
      listSessions: () => [parent],
    }
    const parentSummarizer = new TurnSummarizer({ llm: fake as any }, {
      guard, configHash: 'cfg', logger: { warn() {} }, maxRetries: 0,
      lod0PrebakeTokens: 50, minSegmentRawTokens: 0, getProjections: () => [], forkLookup: lookup,
    })
    let flipped = false
    const appendRecord = (target: Session, type: any, data: any): number => {
      const seq = appendPluginRecord(target as any, type, data as any)
      if (target === child && type === TURN_SEGMENT_RECORD_TYPE && data.status === 'pending' && !flipped) {
        flipped = true
        const summaryMarkdown = '## 工作总览\nPARENT_FINISHED_BEFORE_SECOND_MERGE'
        appendPluginRecord(parent, TURN_SEGMENT_RECORD_TYPE, {
          ...data,
          status: 'ready',
          summaryMarkdown,
          summaryHash: sha256Text(summaryMarkdown),
          selfSummaryTokens: estimateTokens(summaryMarkdown),
        } as any)
      }
      return seq
    }
    const childSummarizer = new TurnSummarizer({ llm: fake as any }, {
      guard, configHash: 'cfg', logger: { warn() {} }, maxRetries: 0,
      lod0PrebakeTokens: 50, minSegmentRawTokens: 0, getProjections: () => [], forkLookup: lookup,
      appendRecord,
    })
    try {
      await parentSummarizer.handleStepEnd(parent, prefix[Number(end.seq)] as any)
      await waitFor(() => fake.calls.length === 1)
      expect(restoredTurnSegments(await parent.readEvents())[0]?.status).toBe('pending')
      await childSummarizer.prepare(child)
      expect(flipped).toBe(true)
      const inherited = restoredTurnSegments(await child.readEvents())[0]
      expect(inherited?.status).toBe('ready')
      expect(inherited?.summaryMarkdown).toContain('PARENT_FINISHED_BEFORE_SECOND_MERGE')
    } finally {
      gate.resolve()
      childSummarizer.dispose()
      parentSummarizer.dispose()
    }
  })

  it('keeps a newly appearing parent pending segment pending through the second inheritance pass', async () => {
    const { session: parent, guard } = await managedParent('fork-second-pass-new-pending')
    parent.append('turn/start', { turn: 1 } as any)
    appendUserMessage(parent, 'SECOND_PASS_NEW_PENDING_QUESTION')
    parent.append('request/header', {
      header: { config: { provider: 'test-provider', model: 'test-model' } },
      reason: 'initial',
    } as any)
    parent.append('step/start', { turn: 1, step: 1 } as any)
    appendAssistantMessage(parent, [reasoningBlock('R'.repeat(20_000)), textBlock('FIRST_STEP_PENDING_WORK')])
    const step1End = parent.append('step/end', { turn: 1, step: 1 } as any)
    parent.append('step/start', { turn: 1, step: 2 } as any)
    appendAssistantMessage(parent, [reasoningBlock('R'.repeat(200)), textBlock('SECOND_STEP_RESERVED_RANGE')])
    const step2End = parent.append('step/end', { turn: 1, step: 2 } as any)
    const prefix = await parent.readEvents()
    const cut = prefix.length
    const child = restoreRealSession('fork-second-pass-new-pending-child', prefix, true, cut).session
    expect(await guard.classify(child)).toBe('managed')
    const gate = deferred<void>()
    const fake = createFakeLlm({
      efforts: [],
      plan: async function* () {
        await gate.promise
        yield* successChunks('## 工作总览\nFIRST_PENDING_SHARED_SUMMARY')
      },
    })
    const lookup = {
      resolveSession: (id: string) => id === String(parent.id) ? parent : undefined,
      listSessions: () => [parent],
    }
    const parentSummarizer = new TurnSummarizer({ llm: fake as any }, {
      guard, configHash: 'cfg', logger: { warn() {} }, maxRetries: 0,
      lod0PrebakeTokens: 50, minSegmentRawTokens: 0, getProjections: () => [], forkLookup: lookup,
    })
    let injected = false
    const appendRecord = (target: Session, type: any, data: any): number => {
      const seq = appendPluginRecord(target as any, type, data as any)
      if (!injected && target === child && type === TURN_SEGMENT_RECORD_TYPE && data.segmentId === 'S1-1') {
        injected = true
        const s2 = Number(data.segmentEndSeq) + 1
        const e2 = s2 + 2
        appendPluginRecord(parent, TURN_SEGMENT_RECORD_TYPE, {
          ...data,
          segmentId: 'S1-2',
          boundarySeq: e2,
          segmentStartSeq: s2,
          segmentEndSeq: e2,
          surfaceStartSeq: s2,
          surfaceEndSeq: e2,
          previousSegmentEndSeq: Number(data.segmentEndSeq),
          coveredMinSeq: s2,
          coveredMaxSeq: e2,
          sourceSpans: [[s2, e2]],
        } as any)
      }
      return seq
    }
    const childSummarizer = new TurnSummarizer({ llm: fake as any }, {
      guard, configHash: 'cfg', logger: { warn() {} }, maxRetries: 0,
      lod0PrebakeTokens: 50, minSegmentRawTokens: 0, getProjections: () => [], forkLookup: lookup,
      appendRecord,
    })
    const follow = vi.fn(() => true)
    ;(childSummarizer as any).followParentSegmentJob = follow
    try {
      await parentSummarizer.handleStepEnd(parent, prefix[Number(step1End.seq)] as any)
      await waitFor(() => fake.calls.length === 1)
      await childSummarizer.prepare(child)
      expect(injected).toBe(true)
      expect(follow.mock.calls.some(call => call[2]?.record?.segmentId === 'S1-2')).toBe(true)
      const segments = restoredTurnSegments(await child.readEvents())
      expect(segments.map(segment => segment.segmentId).sort()).toEqual(['S1-1', 'S1-2'])
      expect(segments.every(segment => segment.status === 'pending')).toBe(true)
      expect(Number(step2End.seq)).toBeLessThan(cut)
    } finally {
      gate.resolve()
      childSummarizer.dispose()
      parentSummarizer.dispose()
    }
  })

  it('adopts a parent segment that finishes between the refreshed peer read and the child subscription', async () => {
    const { session: parent, guard } = await managedParent('fork-race-finished-parent-segment')
    parent.append('turn/start', { turn: 1 } as any)
    appendUserMessage(parent, 'RACE_PARENT_QUESTION')
    parent.append('request/header', {
      header: { config: { provider: 'test-provider', model: 'test-model' } },
      reason: 'initial',
    } as any)
    parent.append('step/start', { turn: 1, step: 1 } as any)
    appendAssistantMessage(parent, [reasoningBlock('R'.repeat(20_000)), textBlock('RACE_PARENT_WORK')])
    const end = parent.append('step/end', { turn: 1, step: 1 } as any)
    const prefix = await parent.readEvents()
    const cut = prefix.length
    const child = restoreRealSession('fork-race-finished-parent-child', prefix, true, cut).session
    expect(await guard.classify(child)).toBe('managed')
    const gate = deferred<void>()
    const fake = createFakeLlm({
      efforts: [],
      plan: async function* () {
        await gate.promise
        yield* successChunks('## 工作总览\nRACE_ADOPTED_PARENT_SEGMENT_SUMMARY')
      },
    })
    const lookup = {
      resolveSession: (id: string) => id === String(parent.id) ? parent : undefined,
      listSessions: () => [parent],
    }
    const summarizer = new TurnSummarizer({ llm: fake as any }, {
      guard, configHash: 'cfg', logger: { warn() {} }, maxRetries: 0,
      lod0PrebakeTokens: 50, minSegmentRawTokens: 0, getProjections: () => [], forkLookup: lookup,
    })
    const originalInherit = forkInheritance.inheritForkLodRecords
    let inheritancePasses = 0
    const inheritSpy = vi.spyOn(forkInheritance, 'inheritForkLodRecords').mockImplementation(async (...args: any[]) => {
      inheritancePasses += 1
      if (inheritancePasses === 2) {
        // The refreshed peer snapshot above still carries the pending record.
        // Let the live parent finish before this old snapshot is inherited;
        // the subscription step must discover its terminal in-memory record.
        gate.resolve()
        await waitFor(async () => restoredTurnSegments(await parent.readEvents())[0]?.status === 'ready')
        await waitFor(() => summarizer.listTasks(String(parent.id)).length === 0)
      }
      return originalInherit(...(args as Parameters<typeof originalInherit>))
    })
    try {
      await summarizer.handleStepEnd(parent, prefix[Number(end.seq)] as any)
      await waitFor(() => fake.calls.length === 1)
      expect(restoredTurnSegments(await parent.readEvents())[0]?.status).toBe('pending')
      await summarizer.prepare(child)
      expect(inheritancePasses).toBe(2)
      const adopted = restoredTurnSegments(await child.readEvents())[0]
      expect(adopted?.status).toBe('ready')
      expect(adopted?.summaryMarkdown).toContain('RACE_ADOPTED_PARENT_SEGMENT_SUMMARY')
      expect(fake.calls).toHaveLength(1)
    } finally {
      inheritSpy.mockRestore()
      gate.resolve()
      summarizer.dispose()
    }
  })

  it('skips a duplicate child segment summary while waiting on the parent job and completes closure after mirroring', async () => {
    const { session: parent, guard } = await managedParent('fork-no-duplicate-waiting-child')
    parent.append('turn/start', { turn: 1 } as any)
    appendUserMessage(parent, 'WAITING_CHILD_PARENT_QUESTION')
    parent.append('request/header', {
      header: { config: { provider: 'test-provider', model: 'test-model' } },
      reason: 'initial',
    } as any)
    parent.append('step/start', { turn: 1, step: 1 } as any)
    appendAssistantMessage(parent, [reasoningBlock('R'.repeat(20_000)), textBlock('WAITING_CHILD_WORK')])
    const end = parent.append('step/end', { turn: 1, step: 1 } as any)
    const gate = deferred<void>()
    const fake = createFakeLlm({
      efforts: [],
      plan: async function* () {
        await gate.promise
        yield* successChunks('## 工作总览\nWAITING_CHILD_SHARED_SUMMARY')
      },
    })
    const lookup = {
      resolveSession: (id: string) => id === String(parent.id) ? parent : undefined,
      listSessions: () => [parent],
    }
    const summarizer = new TurnSummarizer({ llm: fake as any }, {
      guard, configHash: 'cfg', logger: { warn() {} }, maxRetries: 0,
      lod0PrebakeTokens: 50, minSegmentRawTokens: 0, getProjections: () => [], forkLookup: lookup,
    })
    try {
      const before = await parent.readEvents()
      await summarizer.handleStepEnd(parent, before[Number(end.seq)] as any)
      await waitFor(() => fake.calls.length === 1)
      const inheritedPrefix = await parent.readEvents()
      const cut = inheritedPrefix.length
      const child = restoreRealSession('fork-no-duplicate-waiting-child-id', inheritedPrefix, true, cut).session
      expect(await guard.classify(child)).toBe('managed')
      await summarizer.prepare(child)
      appendAssistantMessage(child, 'CHILD_FINAL_AFTER_SEGMENT')
      const turnEnd = child.append('turn/end', { turn: 1, reason: { kind: 'completed' } } as any)
      await summarizer.handleTurnEnd(child, turnEnd)
      expect(fake.calls).toHaveLength(1)
      gate.resolve()
      await waitFor(async () => restoredTurnSummaries(await child.readEvents()).size === 1)
      await waitFor(async () => restoredLod1Bricks(await child.readEvents())
        .some(brick => brick.summaryEmbedded === true))
      expect(fake.calls).toHaveLength(1)
      expect([...restoredTurnSummaries(await child.readEvents()).values()][0]?.summaryMarkdown)
        .toContain('WAITING_CHILD_SHARED_SUMMARY')
    } finally {
      gate.resolve()
      summarizer.dispose()
    }
  })

  it('refreshes live peer events before the second inheritance pass', async () => {
    const { session: parent, guard } = await managedParent('fork-source-refresh-peers')
    const end1 = appendCompletedTurn(parent, 1, false, 'REFRESH_ONE')
    const end2 = appendCompletedTurn(parent, 2, false, 'REFRESH_TWO')
    const firstMarkdown = '## 一、概览\nFIRST_PASS_PARENT_SUMMARY'
    const prefix = await parent.readEvents()
    const cut = prefix.length
    const firstStart = Number(prefix.find(event => event.type === 'turn/start')?.seq)
    appendPluginRecord(parent, TURN_SUMMARY_RECORD_TYPE, {
      schemaVersion: 1,
      turnStartSeq: firstStart,
      turnEndSeq: end1,
      summaryMarkdown: firstMarkdown,
      contentHash: sha256Text(firstMarkdown),
      selfSummaryTokens: estimateTokens(firstMarkdown),
      nonBodyTokens: 1,
    })
    const child = restoreRealSession('fork-child-refresh-peers', prefix, true, cut).session
    expect(await guard.classify(child)).toBe('managed')
    const lookup = {
      resolveSession: (id: string) => id === String(parent.id) ? parent : undefined,
      listSessions: () => [parent],
    }
    let triggered = false
    const appendRecord = (target: Session, type: any, data: any): number => {
      const seq = Number(appendPluginRecord(target as any, type, data))
      if (!triggered) {
        triggered = true
        const secondMarkdown = '## 一、概览\nSECOND_PASS_PARENT_SUMMARY'
        const turnStarts = prefix.filter(event => event.type === 'turn/start')
        appendPluginRecord(parent, TURN_SUMMARY_RECORD_TYPE, {
          schemaVersion: 1,
          turnStartSeq: Number(turnStarts[1]?.seq),
          turnEndSeq: end2,
          summaryMarkdown: secondMarkdown,
          contentHash: sha256Text(secondMarkdown),
          selfSummaryTokens: estimateTokens(secondMarkdown),
          nonBodyTokens: 1,
        })
      }
      return seq
    }
    const childSummarizer = new TurnSummarizer({ llm: createFakeLlm({
      efforts: [], plan: successPlan('unused'),
    }) as any }, {
      guard, configHash: 'cfg', logger: { warn() {} }, maxRetries: 0, forkLookup: lookup,
      appendRecord,
    })
    try {
      await childSummarizer.prepare(child)
      expect(triggered).toBe(true)
      expect((await parent.readEvents()).some(event => event.type === TURN_SUMMARY_RECORD_TYPE)).toBe(true)
      const summaries = restoredTurnSummaries(await child.readEvents())
      expect(summaries.size).toBe(2)
      expect([...summaries.values()].map(summary => summary.summaryMarkdown).join('\n'))
        .toContain('SECOND_PASS_PARENT_SUMMARY')
    } finally {
      childSummarizer.dispose()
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

  it('commits inherited and new fork bricks as L1-1..3 on the first 200k+ fold, keeps brick keys stable, and restores byte-identically', async () => {
    const { session: parent, guard } = await managedParent('fork-formal-parent')
    const end1 = appendHugeCompletedTurn(parent, 1, 'PARENT')
    const fake = createFakeLlm({
      efforts: [],
      plan: async function* (index: number) {
        yield* successChunks('## 工作总览\nFORK_SUMMARY_' + String(index))
      },
    })
    const parentSummarizer = new TurnSummarizer({ llm: fake as any }, {
      guard, configHash: 'cfg', logger: { warn() {} }, thresholdTokens: 50_000, maxRetries: 0,
    })
    await parentSummarizer.handleTurnEnd(parent, (await parent.readEvents())[end1] as any)
    await waitFor(async () => restoredTurnSummaries(await parent.readEvents()).size === 1)
    expect(fake.calls).toHaveLength(1)
    const parentEvents = await parent.readEvents()
    const inherited = restoredLod1Bricks(parentEvents)[0]!
    const inheritedId = 'brick:' + String(inherited.turnStartSeq) + '-' + String(inherited.turnEndSeq)
    expect(inherited.cardId).toBe('L1-1')
    expect(inherited.text.startsWith('LOD1级归档，id：L1-1\n')).toBe(true)
    expect((await executeRecall(parent, { id: inheritedId })).text).toContain('FORK_SUMMARY_0')

    const cut = Number(parent.seq)
    const prefix = await parent.readEvents()
    const childId = 'fork-formal-child'
    const child = restoreRealSession(childId, prefix, true, cut).session
    expect(await guard.classify(child)).toBe('managed')
    const lookup = {
      resolveSession: (id: string) => id === String(parent.id) ? parent : id === childId ? child : undefined,
      listSessions: () => [parent, child],
    }
    const childSummarizer = new TurnSummarizer({ llm: fake as any }, {
      guard, configHash: 'cfg', logger: { warn() {} }, thresholdTokens: 50_000, maxRetries: 0, forkLookup: lookup,
    })
    const harness = createForkHarness()
    const orchestrator = new Orchestrator(harness.ctx, {
      configHash: 'cfg', guard, logger: harness.ctx.logger, brickSource: childSummarizer,
    })
    try {
      await childSummarizer.prepare(child)
      const inheritedView = childSummarizer.list(child, await child.readEvents())[0]!
      expect(inheritedView.hasTurnSummary).toBe(true)
      expect(inheritedView.effectiveText).toContain('FORK_SUMMARY_0')
      expect((await executeRecall(child, { id: inheritedId })).text).toContain('FORK_SUMMARY_0')

      for (const turn of [2, 3]) {
        const end = appendHugeCompletedTurn(child, turn, 'CHILD' + String(turn))
        await childSummarizer.handleTurnEnd(child, (await child.readEvents())[end] as any)
        await waitFor(async () => restoredTurnSummaries(await child.readEvents()).size === turn)
      }
      expect(fake.calls).toHaveLength(3)
      const beforeCommit = await child.readEvents()
      expect(restoredLod1Bricks(beforeCommit)).toHaveLength(3)
      expect(restoredLod1Bricks(beforeCommit).map(record => record.cardId)).toEqual(['L1-1', 'L1-2', 'L1-3'])
      expect(restoredLod1Bricks(beforeCommit).every(record => record.text.startsWith('LOD1级归档，id：' + record.cardId + '\n'))).toBe(true)
      expect(beforeCommit.filter(event => ownFoldSourceOf(event)?.kind === 'ctxlod-lod1')).toHaveLength(0)
      const listBefore = await executeRecall(child, { list: true })
      expect(listBefore.archives?.filter(item => item.kind === 'background')).toHaveLength(3)
      expect(listBefore.archives?.filter(item => item.kind === 'background').every(item => item.summaryStatus === 'ready')).toBe(true)

      child.append('turn/start', { turn: 4 } as any)
      orchestrator.attach(harness.ctx)
      await harness.preStep(child)
      const afterCommit = await child.readEvents()
      const surfaceFoldEvents = child.surface.nodes
        .map(seq => afterCommit[Number(seq)])
        .filter(event => event !== undefined && ownFoldSourceOf(event)?.kind === 'ctxlod-lod1') as any[]
      expect(surfaceFoldEvents).toHaveLength(3)
      expect(surfaceFoldEvents.map(event => ownFoldSourceOf(event)!.cardId)).toEqual(['L1-1', 'L1-2', 'L1-3'])
      const starts = surfaceFoldEvents.map(event => ownFoldSourceOf(event)!.coveredMinSeq)
      expect(starts).toEqual([...starts].sort((a, b) => a - b))
      const texts = surfaceFoldEvents.map(event => event.data.content[0].text as string)
      expect(texts[0]).toContain('FORK_SUMMARY_0')
      expect(texts[1]).toContain('FORK_SUMMARY_1')
      expect(texts[2]).toContain('FORK_SUMMARY_2')
      expect(restoredTurnSummaries(afterCommit).size).toBe(3)

      const listAfter = await executeRecall(child, { list: true })
      expect(listAfter.archives?.filter(item => item.kind === 'background')).toHaveLength(0)
      expect(listAfter.archives?.filter(item => item.kind === 'committed').map(item => item.id)).toEqual(['L1-1', 'L1-2', 'L1-3'])
      expect((await executeRecall(child, { id: inheritedId })).text).toContain('FORK_SUMMARY_0')

      const hash = sha256Json(child.deriveMessages())
      const restored = restoreRealSession(childId, afterCommit).session
      expect(sha256Json(restored.deriveMessages())).toBe(hash)
    } finally {
      orchestrator.dispose()
      childSummarizer.dispose()
      parentSummarizer.dispose()
    }
  })
})

describe('persisted Fork parent discovery', () => {
  it('probes prefix anchors and a single tail read instead of rereading every candidate twice', async () => {
    const { session } = createRealSession('fork-anchor-child')
    session.append('turn/start', { turn: 1 } as any)
    appendUserMessage(session, 'anchor question')
    appendAssistantMessage(session, 'anchor answer')
    const childEvents = await session.readEvents()
    const cut = childEvents.length
    expect(cut).toBeGreaterThan(1)
    const child = seededForkView(session, cut)
    const changed = (index: number, time: number) => childEvents.map((event, position) =>
      position === index ? { ...event, time } : event)
    const candidates: Record<string, { events: any[]; calls: [number, number | undefined][] }> = {
      'fork-anchor-first-miss': { events: changed(0, 9_999_999), calls: [] },
      'fork-anchor-last-miss': { events: changed(cut - 1, 9_999_999), calls: [] },
      'fork-anchor-match': {
        events: [...childEvents, { ...childEvents[cut - 1], seq: cut, time: 123 }],
        calls: [],
      },
    }
    const createdAt = Number(session.header?.createdAt ?? 0)
    const peerIds = Object.keys(candidates)
    const lookup: any = {
      getPersistence: () => ({
        list: async () => peerIds.map(id => ({ header: { id, createdAt } })),
        open: async (id: string) => {
          const candidate = candidates[id]!
          return {
            read: async (offset = 0, length?: number) => {
              candidate.calls.push([offset, length])
              const end = length === undefined ? candidate.events.length : offset + length
              return { events: candidate.events.slice(offset, end) }
            },
            close: async () => undefined,
          }
        },
      }),
    }
    const peers = await discoverForkPeers(child, childEvents, lookup)
    expect(peers.map(peer => peer.id)).toEqual(['fork-anchor-match'])
    expect(peers[0]!.events).toHaveLength(cut + 1)
    expect(candidates['fork-anchor-first-miss']!.calls).toEqual([[0, 1]])
    expect(candidates['fork-anchor-last-miss']!.calls).toEqual([[0, 1], [cut - 1, 1]])
    expect(candidates['fork-anchor-match']!.calls).toEqual([[0, 1], [cut - 1, 1], [0, cut], [cut, undefined]])
  })

  it('slices persisted prefix reads defensively when a handle ignores the requested length', async () => {
    const { session } = createRealSession('fork-slice-ignored-length')
    session.append('turn/start', { turn: 1 } as any)
    appendUserMessage(session, 'slice anchor question')
    appendAssistantMessage(session, 'slice anchor answer')
    const childEvents = await session.readEvents()
    const cut = childEvents.length
    const child = seededForkView(session, cut)
    const candidateEvents = [
      ...childEvents,
      { ...childEvents[cut - 1], seq: cut, time: 123 } as any,
    ]
    const calls: [number, number | undefined][] = []
    const createdAt = Number(session.header?.createdAt ?? 0)
    const lookup: any = {
      getPersistence: () => ({
        list: async () => [{ header: { id: 'fork-slice-parent', createdAt } }],
        open: async () => ({
          read: async (offset = 0, length?: number) => {
            calls.push([offset, length])
            return { events: candidateEvents.slice(offset) }
          },
          close: async () => undefined,
        }),
      }),
    }
    const peers = await discoverForkPeers(child, childEvents, lookup)
    expect(peers).toHaveLength(1)
    expect(peers[0]!.events.map(event => Number(event.seq))).toEqual(candidateEvents.map(event => Number(event.seq)))
    expect(new Set(peers[0]!.events.map(event => Number(event.seq))).size).toBe(peers[0]!.events.length)
    expect(calls).toEqual([[0, 1], [cut - 1, 1], [0, cut], [cut, undefined]])
  })
})
