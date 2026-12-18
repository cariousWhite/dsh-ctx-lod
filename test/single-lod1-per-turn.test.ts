import { describe, expect, it, vi } from 'vitest'
import type { ToolSchema } from '@deepseek-ai/dsh-llm'
import type { Session } from '@deepseek-ai/dsh-session'
import { SessionGuard } from '../src/host/guard.js'
import { Orchestrator } from '../src/host/orchestrator.js'
import { TurnSummarizer } from '../src/host/turn-summarizer.js'
import { executeRecall, readFoldCoverage, RECALL_OUTPUT_SCHEMA } from '../src/host/recall.js'
import { validateJsonSchemaValue } from '@deepseek-ai/dsh-tools'
import { restoredLod1Bricks, restoredTurnSegments } from '../src/core/turn-summary.js'
import { normalizeSourceSpans, ownFoldSourceOf } from '../src/core/spans.js'
import { rawEventText } from '../src/core/lod1.js'
import { estimateTokens } from '../src/core/tokens.js'
import {
  appendAssistantMessage,
  appendToolCall,
  appendToolResult,
  appendUserMessage,
  createRealSession,
  reasoningBlock,
  restoreRealSession,
  textBlock,
} from './fixtures.js'
import { createFakeLlm, sha256Json, successChunks, waitFor } from './baker-helpers.js'

const TOOL: ToolSchema = {
  name: 'probe',
  description: 'probe tool',
  parameters: { type: 'object', properties: {} },
}

function appendHeader(session: Session): void {
  session.append('request/header', {
    header: { config: { provider: 'test-provider', model: 'test-model' }, tools: [TOOL] },
    reason: 'initial',
  } as any)
}

function appendStep(session: Session, turn: number, step: number, reasoning: string, text: string) {
  const start = session.append('step/start', { turn, step } as any)
  const assistant = appendAssistantMessage(session, [reasoningBlock(reasoning), textBlock(text)])
  const end = session.append('step/end', { turn, step } as any)
  return { startSeq: Number(start.seq), assistantSeq: Number(assistant.seq), endSeq: Number(end.seq) }
}

/** CJK-weight filler: every 10 chars ≈ 6.5 tokens, so 100k tokens stays compact. */
function han(tokens: number): string {
  return '汉'.repeat(Math.ceil(tokens / 0.65))
}

function surfaceLod0Tokens(session: Session, events: readonly any[]): number {
  let total = 0
  for (const node of session.surface.nodes) {
    const event = events[Number(node)]
    if (event === undefined) continue
    const own = ownFoldSourceOf(event)
    total += own === undefined ? estimateTokens(rawEventText(event)) : own.cardTokens
  }
  return total
}

function createHarness(llm: any, contextWindow = 5_000_000): {
  ctx: any
  warnings: string[]
  preStep: (session: Session) => Promise<void>
} {
  const listeners = new Map<string, Function[]>()
  const warnings: string[] = []
  const completeLlm = {
    ...llm,
    resolveModelInfo: vi.fn(async () => ({ context: { contextWindow } })),
  }
  const ctx: any = {
    logger: { warn(message: string) { warnings.push(message) } },
    llm: completeLlm,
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
    const signal = new AbortController().signal
    for (const listener of [...(listeners.get('agent/pre-step') ?? [])]) {
      let nextCalled = false
      await listener(
        {
          agent: { session },
          messages: [],
          turn: 1,
          step: 1,
          signal,
          modelSelection: { provider: 'test-provider', model: 'test-model' },
        },
        async () => { nextCalled = true; return { kind: 'enter', messages: [] } },
      )
      expect(nextCalled).toBe(true)
    }
  }
  return { ctx, warnings, preStep }
}

async function managed(id: string): Promise<{ session: Session; guard: SessionGuard; warnings: string[] }> {
  const { session } = createRealSession(id)
  const warnings: string[] = []
  const guard = new SessionGuard({ configHash: 'cfg', logger: { warn: (message: string) => warnings.push(message) } })
  guard.noteSessionCreated(session)
  expect(await guard.classify(session)).toBe('managed')
  return { session, guard, warnings }
}

describe('one formal LOD1 per closed turn (interim ctxlod-segment final merger)', () => {
  it('merges a 450k+ super turn into one L1-1 atomically, never slices a 10k Turn 2, and numbers L1-2 next', async () => {
    const { session, guard } = await managed('single-lod1-super-turn')
    const stage1 = '## 阶段一复盘\nSTAGE1_RECAP_MARKER\n' + '甲'.repeat(3000)
    const stage2 = '## 阶段二复盘\nSTAGE2_RECAP_MARKER\n' + '乙'.repeat(3000)
    const tail = '## 尾段复盘\nTAIL_RECAP_MARKER\n' + '丙'.repeat(3000)
    const fake = createFakeLlm({
      efforts: [],
      plan: async function* (index: number) {
        const markdown = [stage1, stage2, tail][index] ?? tail
        for (const chunk of successChunks(markdown)) yield chunk
      },
    })
    const harness = createHarness(fake, 5_000_000)
    const summarizer = new TurnSummarizer({ llm: fake as any }, {
      guard,
      configHash: 'cfg',
      logger: harness.ctx.logger,
      thresholdTokens: 50_000,
      lod0PrebakeTokens: 150_000,
      maxRetries: 0,
    })
    const orchestrator = new Orchestrator(harness.ctx, {
      configHash: 'cfg',
      guard,
      logger: harness.ctx.logger,
      brickSource: summarizer,
    })
    orchestrator.attach(harness.ctx)

    try {
      const turn1Start = Number(session.append('turn/start', { turn: 1 } as any).seq)
      const user1 = appendUserMessage(session, 'TURN1_QUESTION_MARKER: process the huge task')
      appendHeader(session)

      // ~180k raw tokens: crosses P0 (150k) at step/end → interim segment #1.
      const step1 = appendStep(session, 1, 1, han(180_000), 'STEP_ONE_TEXT')
      let events = await session.readEvents()
      expect(surfaceLod0Tokens(session, events)).toBeGreaterThanOrEqual(150_000)
      await summarizer.handleStepEnd(session, events[step1.endSeq] as any)
      await waitFor(async () => restoredTurnSegments(await session.readEvents()).some(seg => seg.status === 'ready'))
      let segments = restoredTurnSegments(await session.readEvents())
      expect(segments).toHaveLength(1)
      expect(segments[0]!.segmentId).toBe('S1-1')
      expect(fake.calls).toHaveLength(1)

      // ~210k raw: crosses M0 (200k) → commit ctxlod-segment #1 (no L1 number).
      session.append('step/start', { turn: 1, step: 2 } as any)
      appendAssistantMessage(session, [
        reasoningBlock(han(30_000)),
        textBlock('STEP_TWO_TEXT'),
        { type: 'tool-call', id: 'call-turn1', name: 'probe', arguments: '{"q":"x"}' } as any,
      ])
      appendToolCall(session, 'probe', { q: 'x' }, 'call-turn1')
      appendToolResult(session, 'call-turn1', 'TOOL_RESULT_OK')
      const step2End = session.append('step/end', { turn: 1, step: 2 } as any)
      events = await session.readEvents()
      await summarizer.handleStepEnd(session, events[Number(step2End.seq)] as any)
      await harness.preStep(session)
      events = await session.readEvents()
      const segment1Event = events.find(event => (event.data as any)?.source?.kind === 'ctxlod-segment')
      expect(segment1Event).toBeDefined()
      expect((segment1Event as any).data.source.segmentId).toBe('S1-1')
      expect((segment1Event as any).data.source.cardId).toBeUndefined()
      expect((segment1Event as any).data.source.stage).toBe('in-turn-segment')
      expect((segment1Event as any).data.content[0].text.startsWith('LOD1级阶段归档，id：S1-1（不含开头用户提问）\n')).toBe(true)
      expect(events.filter(event => (event.data as any)?.source?.kind === 'ctxlod-lod1')).toHaveLength(0)

      // ctx_recall + readFoldCoverage understand the interim segment's sourceSpans.
      const coveredSeq = step1.assistantSeq
      const coverage = await readFoldCoverage(session, [coveredSeq])
      expect(coverage.get(coveredSeq)).toEqual({
        seq: Number((segment1Event as any).seq),
        level: 'lod1',
        stage: 'in-turn-segment',
      })
      const coveredRecall = await executeRecall(session, { seq: String(coveredSeq) })
      expect(coveredRecall.status).toBe('folded')
      expect(coveredRecall.folded).toMatchObject({
        seq: Number((segment1Event as any).seq),
        level: 'lod1',
        stage: 'in-turn-segment',
      })
      expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, coveredRecall)).toEqual([])
      expect((coveredRecall as any).folded.stage).toBe('in-turn-segment')
      const segmentRecall = await executeRecall(session, { seq: String((segment1Event as any).seq) })
      expect(segmentRecall.text).toContain('[ctxlod-card | level=lod1 | cardId=S1-1 | seq=' + String((segment1Event as any).seq))
      expect(segmentRecall.text).toContain('stage=in-turn-segment')

      // ~160k tail after segment #1 → crosses P0 again → interim segment #2.
      const step3 = appendStep(session, 1, 3, han(130_000), 'STEP_THREE_TEXT')
      events = await session.readEvents()
      await summarizer.handleStepEnd(session, events[step3.endSeq] as any)
      await waitFor(async () => restoredTurnSegments(await session.readEvents()).filter(seg => seg.status === 'ready').length >= 2)
      segments = restoredTurnSegments(await session.readEvents())
      expect(segments.map(seg => seg.segmentId)).toEqual(['S1-1', 'S1-2'])
      expect(fake.calls).toHaveLength(2)

      // ~210k open raw again → commit interim segment #2.
      const step4 = appendStep(session, 1, 4, han(50_000), 'STEP_FOUR_TEXT')
      events = await session.readEvents()
      await summarizer.handleStepEnd(session, events[step4.endSeq] as any)
      await harness.preStep(session)
      events = await session.readEvents()
      const segment2Event = events.find(event => (event.data as any)?.source?.segmentId === 'S1-2')
      expect(segment2Event).toBeDefined()
      expect(events.filter(event => (event.data as any)?.source?.kind === 'ctxlod-segment')).toHaveLength(2)
      expect(events.filter(event => (event.data as any)?.source?.kind === 'ctxlod-lod1')).toHaveLength(0)

      // +70k tail (~120k unfolded raw, below P0) → no third tiny segment.
      const step5 = appendStep(session, 1, 5, han(70_000), 'STEP_FIVE_TEXT')
      events = await session.readEvents()
      await summarizer.handleStepEnd(session, events[step5.endSeq] as any)
      expect(restoredTurnSegments(await session.readEvents())).toHaveLength(2)

      // Huge final reply pushes the raw surface over M0 (450k+ original volume).
      const finalAssistant = appendAssistantMessage(session, 'FINAL_REPLY_MARKER ' + han(90_000))
      const turnEnd1 = session.append('turn/end', { turn: 1, reason: { kind: 'completed' } } as any)
      await summarizer.handleTurnEnd(session, turnEnd1)
      await waitFor(async () =>
        restoredLod1Bricks(await session.readEvents()).some(item =>
          item.turnSummaryStatus === 'ready' && item.summaryEmbedded === true))
      expect(fake.calls).toHaveLength(3)
      const afterTurn1 = await session.readEvents()
      const turn1Bricks = restoredLod1Bricks(afterTurn1)
      expect(turn1Bricks).toHaveLength(1)
      const brick = turn1Bricks[0]!
      expect(brick.cardId).toBe('L1-1')
      expect(brick.turnSummaryStatus).toBe('ready')
      expect(brick.summaryEmbedded).toBe(true)
      expect(brick.lastAssistantSeq).toBe(Number(finalAssistant.seq))

      const text = brick.text
      const ordered = [
        'TURN1_QUESTION_MARKER',
        '**本轮工作复盘 · 阶段 1**：',
        'STAGE1_RECAP_MARKER',
        '**本轮工作复盘 · 阶段 2**：',
        'STAGE2_RECAP_MARKER',
        '**尾段收口**：',
        'TAIL_RECAP_MARKER',
        '**操作索引**：',
        'FINAL_REPLY_MARKER',
      ]
      let cursor = -1
      for (const needle of ordered) {
        const at = text.indexOf(needle)
        expect(at, needle).toBeGreaterThan(cursor)
        cursor = at
      }
      expect(text).toContain('**用户**：')
      expect(text).toContain('**助手回复**：')
      expect(text).toContain('- 动作：probe')
      expect(text.split('**操作索引**：').length - 1).toBe(1)
      expect(text.endsWith('\n---')).toBe(true)
      expect(text).not.toContain('{{')
      expect(text.split('STAGE1_RECAP_MARKER').length - 1).toBe(1)
      expect(text.split('STAGE2_RECAP_MARKER').length - 1).toBe(1)
      expect(text.split('TAIL_RECAP_MARKER').length - 1).toBe(1)

      // Still unarchived: whole-session LOD0 is over M0, so Turn 2 must be small.
      expect(surfaceLod0Tokens(session, afterTurn1)).toBeGreaterThanOrEqual(200_000)
      const turn2Start = Number(session.append('turn/start', { turn: 2 } as any).seq)
      appendUserMessage(session, 'TURN2_SMALL_QUESTION')
      appendHeader(session)
      session.append('step/start', { turn: 2, step: 1 } as any)
      appendAssistantMessage(session, [reasoningBlock(han(10_000)), textBlock('TURN2_WORK_TEXT')])
      const step2Turn2End = session.append('step/end', { turn: 2, step: 1 } as any)
      events = await session.readEvents()
      expect(surfaceLod0Tokens(session, events)).toBeGreaterThan(200_000)
      await summarizer.handleStepEnd(session, events[Number(step2Turn2End.seq)] as any)
      events = await session.readEvents()
      expect(restoredTurnSegments(events).filter(seg => seg.turnStartSeq === turn2Start)).toHaveLength(0)
      expect(restoredTurnSegments(events)).toHaveLength(2)

      // First pre-step after Turn 2 started: folds ONLY the closed Turn 1.
      const beforeArchiveSurface = [...session.surface.nodes].map(Number)
      await harness.preStep(session)
      const afterArchive = await session.readEvents()
      const formalFolds = afterArchive.filter(event => ownFoldSourceOf(event)?.kind === 'ctxlod-lod1')
      expect(formalFolds).toHaveLength(1)
      const foldEvent: any = formalFolds[0]
      const foldSource = ownFoldSourceOf(foldEvent)!
      expect(foldSource.cardId).toBe('L1-1')
      expect(foldSource.hasTurnSummary).toBe(true)
      expect(foldSource.coveredMinSeq).toBeLessThanOrEqual(Number(user1.seq))
      expect(foldSource.coveredMaxSeq).toBeGreaterThanOrEqual(Number(finalAssistant.seq))
      const expectedSourceSeqs = beforeArchiveSurface.filter(seq => seq >= turn1Start && seq <= Number(turnEnd1.seq))
      expect(expectedSourceSeqs).toContain(Number(user1.seq))
      expect(expectedSourceSeqs).toContain(Number((segment1Event as any).seq))
      expect(expectedSourceSeqs).toContain(Number((segment2Event as any).seq))
      expect([...foldEvent.sourceEventSeqs].sort((a: number, b: number) => a - b))
        .toEqual([...expectedSourceSeqs].sort((a, b) => a - b))
      expect(session.surface.nodes.map(Number)).not.toContain(Number(user1.seq))
      expect(session.surface.nodes.map(Number)).not.toContain(Number((segment1Event as any).seq))
      expect(session.surface.nodes.map(Number)).not.toContain(Number((segment2Event as any).seq))
      // The 260k+ LOD0 deadlock is gone: only the ~10k open Turn 2 remains at LOD0.
      expect(surfaceLod0Tokens(session, afterArchive)).toBeLessThan(200_000)
      expect(restoredTurnSegments(afterArchive).filter(seg => seg.turnStartSeq === turn2Start)).toHaveLength(0)

      // Turn 2 closes normally: no interim segment; each brick already owns its turn-bound id.
      appendAssistantMessage(session, 'TURN2_FINAL_REPLY')
      const turnEnd2 = session.append('turn/end', { turn: 2, reason: { kind: 'completed' } } as any)
      await summarizer.handleTurnEnd(session, turnEnd2)
      const afterTurn2 = await session.readEvents()
      const allBricks = restoredLod1Bricks(afterTurn2)
      expect(allBricks.map(item => item.cardId)).toEqual(['L1-1', 'L1-2'])
      expect(allBricks[1]!.turnStartSeq).toBe(turn2Start)
      expect(allBricks[1]!.text).toContain('TURN2_SMALL_QUESTION')
      expect(restoredTurnSegments(afterTurn2).filter(seg => seg.turnStartSeq === turn2Start)).toHaveLength(0)
      expect(afterTurn2.filter(event => ownFoldSourceOf(event)?.kind === 'ctxlod-lod1')).toHaveLength(1)

      // No further automatic fold: after L1-1 is archived only the ~10k Turn 2 is LOD0.
      const idleSurface = session.surface.nodes.map(Number)
      await harness.preStep(session)
      expect(session.surface.nodes.map(Number)).toEqual(idleSurface)
      expect(restoredTurnSegments(await session.readEvents())).toHaveLength(2)

      // Restart byte-for-byte stability.
      const before = await session.readEvents()
      const hash = sha256Json(session.deriveMessages())
      const restored = restoreRealSession('single-lod1-super-turn', before)
      expect(sha256Json(restored.session.deriveMessages())).toBe(hash)

      // ctx_recall(id=L1-1) still reaches every original Turn 1 event.
      const byId = await executeRecall(restored.session, { id: 'L1-1' })
      expect(byId.events.length).toBeGreaterThan(0)
      expect(byId.text).toContain('TURN1_QUESTION_MARKER')
      const l1Event = before.find(event => ownFoldSourceOf(event)?.cardId === 'L1-1')!
      const l1Spans = normalizeSourceSpans(ownFoldSourceOf(l1Event)!.sourceSpans)
      const coveredSeqs: number[] = []
      for (const [from, to] of l1Spans) for (let seq = from; seq <= to; seq += 1) coveredSeqs.push(seq)
      const originalChecks: Array<[string, number]> = [
        ['STEP_ONE_TEXT', step1.assistantSeq],
        ['STEP_FIVE_TEXT', step5.assistantSeq],
        ['FINAL_REPLY_MARKER', Number(finalAssistant.seq)],
      ]
      for (const [expectedText, seq] of originalChecks) {
        const recalled = await executeRecall(restored.session, { seq: String(seq), include: ['text'] })
        expect(recalled.text).toContain(expectedText)
      }
      expect(coveredSeqs).toContain(Number(user1.seq))
      expect(coveredSeqs).toContain(Number(step5.assistantSeq))
      expect(coveredSeqs).toContain(Number(finalAssistant.seq))

      expect(harness.warnings.filter(line => line.includes('ctxlod:stall-detected'))).toEqual([])
    } finally {
      orchestrator.dispose()
      summarizer.dispose()
    }
  }, 120_000)

  it('emits ctxlod:stall-detected when LOD0 is over M0 with no action and no pending summary/bake', async () => {
    const { session, guard } = await managed('single-lod1-stall-detected')
    const harness = createHarness(createFakeLlm({ efforts: [], plan: successPlanThrow() }), 5_000_000)
    const rules = {
      lod0PrebakeTokens: 1_000,
      lod0ReplaceTokens: 2_000,
      lod1PrebakeTokens: 1_000_000,
      lod1ReplaceTokens: 1_000_000,
      lod2PlusPrebakeTokens: 1_000_000,
      lod2PlusReplaceTokens: 1_000_000,
      emergencyCeilingRatio: 0.85,
      turnSummaryThresholdTokens: 50_000,
    }
    const orchestrator = new Orchestrator(harness.ctx, {
      configHash: 'cfg',
      guard,
      logger: harness.ctx.logger,
      solverRules: rules,
    })
    orchestrator.attach(harness.ctx)
    try {
      // The still-open turn is protected (pinned): LOD0 is over M0 but no
      // block is foldable, and nothing is pending — the invariant must speak.
      session.append('turn/start', { turn: 1 } as any)
      appendUserMessage(session, 'STALL_OPEN_TURN_QUESTION')
      appendAssistantMessage(session, [reasoningBlock(han(3_000)), textBlock('STALL_WORK')])
      await harness.preStep(session)
      const warning = harness.warnings.find(line => line.includes('ctxlod:stall-detected'))
      expect(warning).toBeDefined()
      const payload = JSON.parse((warning as string).slice((warning as string).indexOf('{')))
      expect(payload.lod0Tokens).toBeGreaterThanOrEqual(2_000)
      expect(Array.isArray(payload.blocks)).toBe(true)
      expect(payload.blocks.length).toBeGreaterThan(0)
      expect(payload.blocks[0]).toMatchObject({ kind: 'raw-turn', reason: 'protected' })
      expect(Array.isArray(payload.blocks[0].range)).toBe(true)
      expect(payload.blocks[0].range[0]).toBe(0)
    } finally {
      orchestrator.dispose()
    }
  })

  it('folds interim segments inside a power-loss turn closed implicitly by the next turn/start', async () => {
    const { session, guard } = await managed('implicit-super-turn-absorption')
    const fake = createFakeLlm({
      efforts: [],
      plan: async function* () {
        for (const chunk of successChunks('## 阶段复盘\nIMPLICIT_SUPER_SEGMENT_MARKDOWN')) yield chunk
      },
    })
    const harness = createHarness(fake)
    const summarizer = new TurnSummarizer({ llm: fake as any }, {
      guard,
      configHash: 'cfg',
      logger: harness.ctx.logger,
      thresholdTokens: 50_000,
      lod0PrebakeTokens: 150_000,
      maxRetries: 0,
    })
    const orchestrator = new Orchestrator(harness.ctx, {
      configHash: 'cfg',
      guard,
      logger: harness.ctx.logger,
      brickSource: summarizer,
      solverRules: {
        lod0PrebakeTokens: 150_000,
        lod0ReplaceTokens: 200_000,
        lod1PrebakeTokens: 1_000_000,
        lod1ReplaceTokens: 2_000_000,
        lod2PlusPrebakeTokens: 1_000_000,
        lod2PlusReplaceTokens: 2_000_000,
      },
    })
    orchestrator.attach(harness.ctx)
    try {
      session.append('turn/start', { turn: 1 } as any)
      appendUserMessage(session, 'IMPLICIT_TURN_QUESTION')
      appendHeader(session)
      const step = appendStep(session, 1, 1, han(180_000), 'IMPLICIT_STEP_WORK')
      await summarizer.handleStepEnd(session, (await session.readEvents())[Number(step.endSeq)] as any)
      await waitFor(async () => restoredTurnSegments(await session.readEvents()).some(seg => seg.status === 'ready'))

      // Push the open turn over M0 so the ready interim card is applied at pre-step.
      appendAssistantMessage(session, [reasoningBlock(han(30_000)), textBlock('OPEN_TAIL_BEFORE_CLOSURE')])
      await harness.preStep(session)
      expect(session.deriveMessages().some(message => JSON.stringify(message).includes('ctxlod-segment'))).toBe(true)

      // A large final reply and a later turn/start close Turn 1 WITHOUT a turn/end event.
      appendAssistantMessage(session, [reasoningBlock(han(200_000)), textBlock('IMPLICIT_FINAL_WORK')])
      const nextTurn = session.append('turn/start', { turn: 2 } as any)
      expect(nextTurn.seq).toBeGreaterThan(Number(step.endSeq))
      await harness.preStep(session)

      const events = await session.readEvents()
      const formal = events.filter(event => ownFoldSourceOf(event)?.kind === 'ctxlod-lod1')
      expect(formal).toHaveLength(1)
      expect(ownFoldSourceOf(formal[0])?.cardId).toBe('L1-1')
      expect(JSON.stringify(formal[0]?.data)).toContain('IMPLICIT_STEP_WORK')
    } finally {
      orchestrator.dispose()
      summarizer.dispose()
    }
  })
})

function successPlanThrow() {
  return async function* () {
    throw new Error('stall test must not call the model')
  }
}
