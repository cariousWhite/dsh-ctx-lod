import { describe, expect, it } from 'vitest'
import type { Session } from '@deepseek-ai/dsh-session'
import { SessionGuard } from '../src/host/guard.js'
import { TurnSummarizer } from '../src/host/turn-summarizer.js'
import { requestPrefixFingerprint } from '../src/host/orchestrator.js'
import { buildTranscript } from '../src/core/transcript.js'
import { ToolAnchorBuilder } from '../src/core/tools-anchor.js'
import { surfaceNodeBelongsToTurn } from '../src/core/spans.js'
import { estimateTokens } from '../src/core/tokens.js'
import {
  measureTurnNonBodyTokens,
  restoredLod1Bricks,
  restoredTurnSummaries,
  sha256Text,
} from '../src/core/turn-summary.js'
import {
  LOD1_BRICK_RECORD_TYPE,
  type Lod1BrickRecord,
} from '../src/types.js'
import {
  appendAssistantMessage,
  appendToolCall,
  appendToolResult,
  appendUserMessage,
  assistantEvent,
  createRealSession,
  event,
  foldSource,
  reasoningBlock,
  textBlock,
  toolCallEvent,
  toolResultEvent,
  userEvent,
} from './fixtures.js'
import { createFakeLlm, successChunks, waitFor } from './baker-helpers.js'
import { appendPluginRecord } from '@deepseek-ai/dsh-session-store'

async function managed(id: string): Promise<{ session: Session; guard: SessionGuard; warnings: string[] }> {
  const { session } = createRealSession(id)
  const warnings: string[] = []
  const guard = new SessionGuard({ configHash: 'cfg', logger: { warn: (message: string) => warnings.push(message) } })
  guard.noteSessionCreated(session)
  expect(await guard.classify(session)).toBe('managed')
  return { session, guard, warnings }
}

function noCallLlm(): ReturnType<typeof createFakeLlm> {
  return createFakeLlm({
    efforts: [],
    plan: async function* () {
      throw new Error('LLM must not be called in this test')
    },
  })
}

function appendHeader(session: Session): void {
  session.append('request/header', {
    header: {
      config: { provider: 'test-provider', model: 'test-model' },
      tools: [{ name: 'probe', description: 'probe tool', parameters: { type: 'object', properties: {} } }],
    },
    reason: 'initial',
  } as any)
}

function expectedNonBody(measured: ReturnType<typeof measureTurnNonBodyTokens>): number {
  return measured.subagentRoundTripTokens + measured.reasoningTokens + measured.toolCallTokens + measured.toolResultTokens
}

/** Append one committed formal LOD1 fold card replacing the turn's raw surface slice. */
function appendFoldCard(
  session: Session,
  options: { cardId: string; turnStartSeq: number; turnEndSeq: number; sourceMarker: string },
): number {
  const nodes = session.surface.nodes.map(Number)
  const shadowed = nodes.filter(seq => seq >= options.turnStartSeq && seq <= options.turnEndSeq)
  expect(shadowed.length).toBeGreaterThan(0)
  const coveredMinSeq = shadowed[0] as number
  const coveredMaxSeq = shadowed[shadowed.length - 1] as number
  const text = 'LOD1级归档，id：' + options.cardId
    + '\n原始步骤seq范围：' + String(coveredMinSeq) + '-' + String(coveredMaxSeq)
    + '\n' + options.sourceMarker + '\n---'
  const source = {
    kind: 'ctxlod-lod1',
    form: 'notice',
    summary: 'ctxlod LOD1 archive ' + options.cardId,
    schemaVersion: 1,
    configHash: 'cfg',
    cardId: options.cardId,
    level: 1,
    coveredMinSeq,
    coveredMaxSeq,
    sourceSpans: [[coveredMinSeq, coveredMaxSeq]],
    childCardIds: [],
    descendantRanges: [],
    mediaRefs: [],
    skills: [],
    files: [],
    rawTokens: 100,
    cardTokens: estimateTokens(text),
    nodeCount: shadowed.length,
  }
  const appended = session.append('user/message', {
    id: 'fold-' + options.cardId,
    role: 'user',
    content: [{ type: 'text', text }],
    source,
  } as any, {
    surfaceOp: { op: 'replace', startSeq: coveredMinSeq, endSeq: coveredMaxSeq },
    sourceEventSeqs: shadowed,
  } as any)
  return Number(appended.seq)
}

describe('real-device regressions: mid-turn formal folds never belong to the closing turn', () => {
  it('classifies surface nodes strictly by ownership: fold cards/old host replaces/system are excluded', () => {
    const events: any[] = []
    events[1] = userEvent(1, 'old turn raw')
    events[2] = userEvent(2, 'old turn raw 2')
    events[6] = userEvent(6, 'TURN5_RAW')
    events[7] = event(7, 'system/message', { message: { content: [textBlock('SYSTEM')], source: { kind: 'system-prompt' } } })
    events[8] = userEvent(8, 'FORMAL_CARD', { source: foldSource('ctxlod-lod1', [[1, 2]], 'L1-1') })
    events[9] = userEvent(9, 'OWN_INTERIM', {
      source: {
        kind: 'ctxlod-segment', form: 'notice', summary: 's', schemaVersion: 1, configHash: 'cfg',
        segmentId: 'S5-1', level: 1, stage: 'in-turn-segment', coveredMinSeq: 6, coveredMaxSeq: 7,
        sourceSpans: [[6, 7]], rawTokens: 1, cardTokens: 1, nodeCount: 1,
      },
    })
    events[10] = userEvent(10, 'EARLIER_INTERIM', {
      source: {
        kind: 'ctxlod-segment', form: 'notice', summary: 's', schemaVersion: 1, configHash: 'cfg',
        segmentId: 'S4-1', level: 1, stage: 'in-turn-segment', coveredMinSeq: 2, coveredMaxSeq: 4,
        sourceSpans: [[2, 4]], rawTokens: 1, cardTokens: 1, nodeCount: 1,
      },
    })
    events[11] = userEvent(11, 'STALE_HOST_REPLACE', {
      extra: { surfaceOp: { op: 'replace', startSeq: 1, endSeq: 2 }, sourceEventSeqs: [1, 2] },
    })
    events[12] = userEvent(12, 'OWN_HOST_REPLACE', {
      extra: { surfaceOp: { op: 'replace', startSeq: 1, endSeq: 6 }, sourceEventSeqs: [1, 6] },
    })
    events[13] = userEvent(13, 'NESTED_OLD_HOST_REPLACE', {
      extra: { surfaceOp: { op: 'replace', startSeq: 1, endSeq: 2 }, sourceEventSeqs: [[1, 2], 2] },
    })
    expect(surfaceNodeBelongsToTurn(events, 6, 5, 20)).toBe(true)
    expect(surfaceNodeBelongsToTurn(events, 7, 5, 20)).toBe(false)
    expect(surfaceNodeBelongsToTurn(events, 8, 5, 20)).toBe(false)
    expect(surfaceNodeBelongsToTurn(events, 9, 5, 20)).toBe(true)
    expect(surfaceNodeBelongsToTurn(events, 10, 5, 20)).toBe(false)
    expect(surfaceNodeBelongsToTurn(events, 11, 5, 20)).toBe(false)
    expect(surfaceNodeBelongsToTurn(events, 12, 5, 20)).toBe(true)
    expect(surfaceNodeBelongsToTurn(events, 13, 5, 20)).toBe(false)
    expect(surfaceNodeBelongsToTurn(events, 2, 5, 20)).toBe(false)
    expect(surfaceNodeBelongsToTurn(events, 9, 5, 6)).toBe(false)
  })

  it('Turn 5 closes into L1-5 without swallowing L1-1..L1-4 committed mid-turn', async () => {
    const { session, guard } = await managed('regression-l1-5')
    const oldTurns: Array<{ startSeq: number; endSeq: number }> = []
    for (let turn = 1; turn <= 4; turn += 1) {
      const start = session.append('turn/start', { turn } as any)
      appendUserMessage(session, 'OLD_TURN_' + String(turn) + '_QUESTION')
      appendAssistantMessage(session, 'OLD_TURN_' + String(turn) + '_ANSWER')
      const end = session.append('turn/end', { turn, reason: { kind: 'completed' } } as any)
      oldTurns.push({ startSeq: Number(start.seq), endSeq: Number(end.seq) })
    }

    const turn5Start = Number(session.append('turn/start', { turn: 5 } as any).seq)
    const turn5User = appendUserMessage(session, 'TURN5_QUESTION_MARKER')
    appendAssistantMessage(session, 'TURN5_EARLY_WORK_MARKER')
    const preFoldLastSurfaceSeq = [...session.surface.nodes].map(Number).at(-1) as number

    // Mirror the incident: L1-1..L1-4 are committed while Turn 5 is still open,
    // in descending action order, so their new seqs sit inside Turn 5's range
    // and their nodes land at the FRONT of the surface array.
    const foldSeqs: number[] = []
    for (let index = 3; index >= 0; index -= 1) {
      const old = oldTurns[index] as { startSeq: number; endSeq: number }
      foldSeqs.push(appendFoldCard(session, {
        cardId: 'L1-' + String(index + 1),
        turnStartSeq: old.startSeq,
        turnEndSeq: old.endSeq,
        sourceMarker: 'OLD_TURN_' + String(index + 1) + '_FOLD_BODY_SECRET',
      }))
    }
    expect(foldSeqs.every(seq => seq >= turn5Start)).toBe(true)

    const postFoldFirstSurfaceSeq = Number(appendAssistantMessage(session, 'TURN5_LATE_WORK_MARKER').seq)
    const turn5Final = appendAssistantMessage(session, 'TURN5_FINAL_ANSWER_MARKER')
    const turn5EndEvent = session.append('turn/end', { turn: 5, reason: { kind: 'completed' } } as any)
    const turn5End = Number(turn5EndEvent.seq)

    const fake = noCallLlm()
    const summarizer = new TurnSummarizer({ llm: fake as any }, {
      guard,
      configHash: 'cfg',
      logger: { warn() {} },
      thresholdTokens: 50_000,
      maxRetries: 0,
    })
    try {
      await summarizer.handleTurnEnd(session, turn5EndEvent as any)
      const events = await session.readEvents()
      const bricks = restoredLod1Bricks(events)
      expect(bricks).toHaveLength(1)
      const brick = bricks[0] as Lod1BrickRecord
      expect(brick.cardId).toBeUndefined()
      expect(brick.text.startsWith('LOD1级归档，id：未分配\n')).toBe(true)
      expect(brick.turnStartSeq).toBe(turn5Start)
      expect(brick.turnEndSeq).toBe(turn5End)

      // The card contains only Turn 5; no old turn body, no old fold card text.
      expect(brick.text).toContain('TURN5_QUESTION_MARKER')
      expect(brick.text).toContain('TURN5_EARLY_WORK_MARKER')
      expect(brick.text).toContain('TURN5_LATE_WORK_MARKER')
      expect(brick.text).toContain('TURN5_FINAL_ANSWER_MARKER')
      for (let turn = 1; turn <= 4; turn += 1) {
        expect(brick.text).not.toContain('OLD_TURN_' + String(turn) + '_QUESTION')
        expect(brick.text).not.toContain('OLD_TURN_' + String(turn) + '_FOLD_BODY_SECRET')
        expect(brick.text).not.toContain('L1-' + String(turn))
      }

      // seqRange and sourceSpans strictly cover Turn 5's own raw nodes only.
      const firstTurn5Seq = Number(turn5User.seq) // approval-like nodes absent here; user is first raw surface node
      expect(brick.text).toContain('原始步骤seq范围：' + String(firstTurn5Seq) + '-' + String(Number(turn5Final.seq)))
      expect(brick.sourceSpans.every(([start, end]) =>
        start >= firstTurn5Seq && end <= Number(turn5Final.seq))).toBe(true)
      const covered: number[] = []
      for (const [start, end] of brick.sourceSpans) {
        for (let seq = start; seq <= end; seq += 1) covered.push(seq)
      }
      for (const seq of foldSeqs) expect(covered).not.toContain(seq)
      expect(covered).not.toContain(Number(turn5EndEvent.seq))
      // Spans bridge the raw log gaps on either side of the mid-turn folds.
      expect(Math.min(...covered)).toBe(firstTurn5Seq)
      expect(Math.max(...covered)).toBe(Number(turn5Final.seq))
      expect(covered).toContain(preFoldLastSurfaceSeq)
      expect(covered).toContain(postFoldFirstSurfaceSeq)
      expect(fake.calls).toHaveLength(0)
    } finally {
      summarizer.dispose()
    }
  })
})

describe('real-device regressions: abnormal turn ends never trigger self-summary', () => {
  it('does not persist bricks or call the LLM for error/aborted/interrupted/cancelled turns, then resumes for completed', async () => {
    const { session, guard } = await managed('regression-abnormal-turn')
    const markdown = '## 工作总览与阶段划分\nRECOVERED_SUMMARY'
    const fake = createFakeLlm({
      efforts: ['minimal'],
      plan: async function* () {
        for (const chunk of successChunks(markdown)) yield chunk
      },
    })
    const summarizer = new TurnSummarizer({ llm: fake as any }, {
      guard,
      configHash: 'cfg',
      logger: { warn() {} },
      thresholdTokens: 100,
      maxRetries: 0,
    })
    try {
      const reasons: any[] = [
        { kind: 'error', error: { message: 'Provider finish_reason: error', code: 'PI_AI_ERROR' } },
        { kind: 'aborted', reason: { kind: 'user' } },
        { kind: 'interrupted' },
        { kind: 'cancelled' },
        { kind: 'blocked' },
      ]
      for (let index = 0; index < reasons.length; index += 1) {
        const turn = index + 1
        session.append('turn/start', { turn } as any)
        appendUserMessage(session, 'FAILED_TURN_' + String(turn) + '_QUESTION')
        appendHeader(session)
        appendAssistantMessage(session, [reasoningBlock('R'.repeat(4000)), textBlock('PARTIAL_WORK')])
        const end = session.append('turn/end', { turn, reason: reasons[index] } as any)
        await summarizer.handleTurnEnd(session, end as any)
      }
      // Give any (incorrectly) queued job a chance to call the fake model.
      await new Promise(resolve => setTimeout(resolve, 25))
      expect(fake.calls).toHaveLength(0)
      let events = await session.readEvents()
      expect(restoredLod1Bricks(events)).toHaveLength(0)
      expect(events.filter(item => item.type === LOD1_BRICK_RECORD_TYPE)).toHaveLength(0)
      expect(restoredTurnSummaries(events).size).toBe(0)

      // A following genuinely completed turn still gets its brick and summary.
      const turn = reasons.length + 1
      session.append('turn/start', { turn } as any)
      appendUserMessage(session, 'HEALTHY_TURN_QUESTION')
      appendHeader(session)
      appendAssistantMessage(session, [reasoningBlock('R'.repeat(4000)), textBlock('HEALTHY_WORK')])
      const end = session.append('turn/end', { turn, reason: { kind: 'completed' } } as any)
      await summarizer.handleTurnEnd(session, end as any)
      await waitFor(async () => restoredTurnSummaries(await session.readEvents()).size === 1)
      events = await session.readEvents()
      const bricks = restoredLod1Bricks(events)
      expect(bricks).toHaveLength(1)
      expect(bricks[0]!.turnEndSeq).toBe(Number(end.seq))
      expect(bricks[0]!.text).toContain('HEALTHY_TURN_QUESTION')
      expect(fake.calls).toHaveLength(1)
    } finally {
      summarizer.dispose()
    }
  })

  it('never restarts a summary for a restored pending brick whose turn ended in error', async () => {
    const { session, guard } = await managed('regression-legacy-error-brick')
    const start = Number(session.append('turn/start', { turn: 1 } as any).seq)
    appendUserMessage(session, 'LEGACY_ERROR_QUESTION')
    appendAssistantMessage(session, [reasoningBlock('R'.repeat(4000)), textBlock('LEGACY_ERROR_WORK')])
    const end = session.append('turn/end', {
      turn: 1,
      reason: { kind: 'error', error: { message: 'PI_AI_ERROR', code: 'PI_AI_ERROR' } },
    } as any)
    const endSeq = Number(end.seq)
    const text = 'LOD1级归档，id：L1-5\n原始步骤seq范围：' + String(start) + '-' + String(endSeq) + '\n**用户**：\nLEGACY\n---'
    const brick: Lod1BrickRecord = {
      schemaVersion: 1,
      turnStartSeq: start,
      turnEndSeq: endSeq,
      lastAssistantSeq: endSeq - 1,
      nonBodyTokens: 500_000,
      cardTokens: estimateTokens(text),
      rawTokens: 900_000,
      needsTurnSummary: true,
      turnSummaryStatus: 'pending',
      contentHash: sha256Text(text),
      text,
      sourceSpans: [[start, endSeq]],
      configHash: 'cfg',
      cardId: 'L1-5',
      mediaRefs: [],
      skills: [],
      files: [],
    }
    appendPluginRecord(session, LOD1_BRICK_RECORD_TYPE, brick)
    const fake = noCallLlm()
    const summarizer = new TurnSummarizer({ llm: fake as any }, {
      guard,
      configHash: 'cfg',
      logger: { warn() {} },
      thresholdTokens: 100,
      maxRetries: 0,
    })
    try {
      const views = summarizer.list(session, await session.readEvents())
      expect(views).toHaveLength(1)
      expect(views[0]!.status).toBe('failed')
      await new Promise(resolve => setTimeout(resolve, 25))
      expect(fake.calls).toHaveLength(0)
    } finally {
      summarizer.dispose()
    }
  })
})

describe('real-device regressions: system/host context is not work-process non-body', () => {
  it('35k system/message + 38k tool output stays below 50k, does not self-summarize, and never renders system/approval noise', async () => {
    const { session, guard } = await managed('regression-l1-1-noise')
    const start = Number(session.append('turn/start', { turn: 1 } as any).seq)
    const systemText = 'S'.repeat(125_000) // ~35,000 tokens
    const system = session.append('system/message', {
      turn: 1,
      step: 1,
      message: {
        id: 'sys-1',
        role: 'system',
        content: [{ type: 'text', text: systemText }],
        source: { kind: 'system-prompt' },
      },
    } as any, { surfaceOp: 'append' } as any)
    const approval = session.append('user/message', {
      id: 'approval-1',
      role: 'user',
      content: [{ type: 'text', text: 'APPROVAL_PROMPT_SHOULD_NOT_APPEAR' }],
      source: { kind: 'user-approval' },
    } as any, { surfaceOp: 'append' } as any)
    const user = appendUserMessage(session, 'USER_QUESTION_TURN1')
    appendAssistantMessage(session, [reasoningBlock('R'.repeat(100)), textBlock('ASSISTANT_REPLY_TURN1')])
    appendToolCall(session, 'probe', { q: 'x' }, 'call-1')
    const toolOutput = 'T'.repeat(135_714) // ~38,000 tokens
    appendToolResult(session, 'call-1', toolOutput)
    const finalAssistant = appendAssistantMessage(session, 'FINAL_ANSWER_TURN1')
    const end = session.append('turn/end', { turn: 1, reason: { kind: 'completed' } } as any)

    const fake = noCallLlm()
    const summarizer = new TurnSummarizer({ llm: fake as any }, {
      guard,
      configHash: 'cfg',
      logger: { warn() {} },
      thresholdTokens: 50_000,
      maxRetries: 0,
    })
    try {
      await summarizer.handleTurnEnd(session, end as any)
      await new Promise(resolve => setTimeout(resolve, 25))
      const events = await session.readEvents()
      const bricks = restoredLod1Bricks(events)
      expect(bricks).toHaveLength(1)
      const brick = bricks[0] as Lod1BrickRecord
      const measured = measureTurnNonBodyTokens(events, start, Number(end.seq))
      expect(measured.otherTokens).toBe(0)
      expect(measured.toolResultTokens).toBeGreaterThanOrEqual(37_000)
      expect(measured.nonBodyTokens).toBe(expectedNonBody(measured))
      expect(measured.nonBodyTokens).toBeLessThan(50_000)
      expect(measured.nonBodyTokens).toBeGreaterThan(37_000)
      expect(brick.nonBodyTokens).toBe(measured.nonBodyTokens)
      expect(brick.needsTurnSummary).toBe(false)
      expect(brick.turnSummaryStatus).toBe('not-needed')
      expect(fake.calls).toHaveLength(0)

      // Rendering purification: no system context / approval noise; real body intact.
      expect(brick.text).not.toContain('系统上下文')
      expect(brick.text).not.toContain('system-prompt（')
      expect(brick.text).not.toContain('user-approval')
      expect(brick.text).not.toContain('APPROVAL_PROMPT_SHOULD_NOT_APPEAR')
      expect(brick.text).not.toContain('SSSSSSSS')
      expect(brick.text).toContain('USER_QUESTION_TURN1')
      expect(brick.text).toContain('ASSISTANT_REPLY_TURN1')
      expect(brick.text).toContain('FINAL_ANSWER_TURN1')
      expect(brick.text).toContain('- 动作：probe')

      // The system/message seq is outside both seqRange and sourceSpans.
      const header = /原始步骤seq范围：(\d+)-(\d+)/.exec(brick.text)
      expect(header).not.toBeNull()
      expect(Number(header![1])).toBeGreaterThan(Number(system.seq))
      expect(Number(header![2])).toBe(Number(finalAssistant.seq))
      expect(brick.text).not.toContain('原始步骤seq范围：' + String(Number(system.seq)) + '-')
      const covered: number[] = []
      for (const [spanStart, spanEnd] of brick.sourceSpans) {
        for (let seq = spanStart; seq <= spanEnd; seq += 1) covered.push(seq)
      }
      expect(covered).not.toContain(Number(system.seq))
      expect(covered).toContain(Number(user.seq))
      expect(covered).toContain(Number(approval.seq))
    } finally {
      summarizer.dispose()
    }
  })
})

describe('real-device regressions: run_code/PTC pairing, operation dedupe and prefix fingerprint', () => {
  it('never flushes an enclosing run_code as (pending) when nested PTC skill/send_message calls run inside it', () => {
    const skillEvents = [
      userEvent(0, 'go'),
      toolCallEvent(1, 'run_code', {
        description: 'Load DSH documentation skill for plugin checks',
        code: 'await tools.skill({ name: "dsh-doc" })',
      }, 'root-skill'),
      event(2, 'tool/ptc-dispatch-start', {
        rootCallId: 'root-skill', parentCallId: 'root-skill', subCallId: 'root-skill:ptc:1',
        name: 'skill', arguments: { name: 'dsh-doc' },
      }),
      event(3, 'tool/ptc-dispatch', {
        rootCallId: 'root-skill', parentCallId: 'root-skill', subCallId: 'root-skill:ptc:1',
        name: 'skill', isError: false, content: [textBlock('SKILL_BODY_SHOULD_NOT_ENTER_MESSAGE_BODY')],
      }),
      toolResultEvent(4, 'root-skill', 'RUN_CODE_SKILL_OUTPUT'),
      assistantEvent(5, 'FINAL_SKILL_REPLY'),
    ]
    const skillText = buildTranscript(skillEvents as any).lines.join('\n')
    expect(skillText).toContain('- 动作：run_code: Load DSH documentation skill for plugin checks (ok)')
    expect(skillText).not.toContain('(pending)')
    expect(skillText).toContain('- 技能调用：dsh-doc')
    const index = skillText.slice(skillText.indexOf('**操作索引**：'))
    expect(index.indexOf('- 动作：run_code')).toBeGreaterThanOrEqual(0)
    expect(index.indexOf('- 技能调用：dsh-doc')).toBeGreaterThan(index.indexOf('- 动作：run_code'))

    const messageEvents = [
      userEvent(0, 'go'),
      toolCallEvent(1, 'run_code', { description: 'Notify the worker and finish', code: 'await tools.send_message(...)' }, 'root-msg'),
      event(2, 'tool/ptc-dispatch-start', {
        rootCallId: 'root-msg', parentCallId: 'root-msg', subCallId: 'root-msg:ptc:1',
        name: 'send_message', arguments: { agent: 'worker', message: 'NESTED_MESSAGE_BODY' },
      }),
      event(3, 'tool/ptc-dispatch', {
        rootCallId: 'root-msg', parentCallId: 'root-msg', subCallId: 'root-msg:ptc:1',
        name: 'send_message', isError: false, content: [textBlock('delivered')],
      }),
      toolResultEvent(4, 'root-msg', 'RUN_CODE_MSG_OUTPUT'),
      assistantEvent(5, 'FINAL_MSG_REPLY'),
    ]
    const messageText = buildTranscript(messageEvents as any).lines.join('\n')
    expect(messageText).toContain('**发往代理 (worker)**：\nNESTED_MESSAGE_BODY')
    expect(messageText).toContain('- 动作：run_code: Notify the worker and finish (ok)')
    expect(messageText).not.toContain('(pending)')
  })

  it('merges adjacent identical actions as (ok ×3) and dedupes list_/get_/read_ argument queries as reads', () => {
    const builder = new ToolAnchorBuilder()
    for (let index = 0; index < 3; index += 1) {
      const callId = 'dup-' + String(index)
      builder.observeCall({
        seq: 10 + index * 2,
        callId,
        name: 'run_code',
        arguments: JSON.stringify({ description: 'Scan all plugin entries', code: 'return 1' }),
      })
      builder.observeResult({ seq: 11 + index * 2, callId, isError: false })
    }
    for (let index = 0; index < 3; index += 1) {
      const callId = 'list-' + String(index)
      builder.observeCall({
        seq: 30 + index * 2,
        callId,
        name: 'plugin_manager',
        arguments: JSON.stringify({ action: 'list_plugins', limit: 100 }),
      })
      builder.observeResult({ seq: 31 + index * 2, callId, isError: false })
    }
    builder.observeCall({
      seq: 40,
      callId: 'bundles',
      name: 'plugin_manager',
      arguments: JSON.stringify({ action: 'list_bundles' }),
    })
    builder.observeResult({ seq: 41, callId: 'bundles', isError: false })
    builder.observeCall({
      seq: 42,
      callId: 'enable',
      name: 'plugin_manager',
      arguments: JSON.stringify({ action: 'enable', entryId: 'ctxlod' }),
    })
    builder.observeResult({ seq: 43, callId: 'enable', isError: false })
    const finished = builder.finish()
    const actions = finished.lines.filter(line => line.startsWith('- 动作：'))
    expect(actions).toEqual([
      '- 动作：run_code: Scan all plugin entries (ok ×3)',
      '- 动作：plugin_manager: enable (ok)',
    ])
    expect(finished.lines).toContain('- 已读：plugin_manager list_plugins')
    expect(finished.lines).toContain('- 已读：plugin_manager list_bundles')
    expect(finished.rawReads).toBe(4)
    expect(finished.retainedReads).toBe(2)

    // Different adjacent signatures never merge.
    const other = new ToolAnchorBuilder()
    other.observeCall({ seq: 1, name: 'run_code', arguments: JSON.stringify({ description: 'first' }) })
    other.observeCall({ seq: 2, name: 'run_code', arguments: JSON.stringify({ description: 'second' }) })
    expect(other.flushOps()).toEqual([
      '- 动作：run_code: first (pending)',
      '- 动作：run_code: second (pending)',
    ])
  })

  it('computes a stable, read-only request prefix fingerprint for cache diagnostics', () => {
    const shared = {
      system: 'SYSTEM PROMPT',
      messages: [
        { role: 'user', content: [{ type: 'text', text: 'PREFIX ONE' }] },
        { role: 'assistant', content: [{ type: 'text', text: 'PREFIX TWO' }] },
      ] as any,
    }
    const first = requestPrefixFingerprint({ system: shared.system, messages: [...shared.messages, { role: 'user', content: [{ type: 'text', text: 'TAIL A' }] }] as any })
    const second = requestPrefixFingerprint({ system: shared.system, messages: [...shared.messages, { role: 'user', content: [{ type: 'text', text: 'TAIL B' }] }] as any })
    expect(first.prefixMessages).toBe(2)
    expect(first.messageCount).toBe(3)
    expect(first.prefixHash).toBe(second.prefixHash)
    expect(first.systemHash).toBe(second.systemHash)
    expect(first.fullHash).not.toBe(second.fullHash)
    const changed = requestPrefixFingerprint({
      system: shared.system,
      messages: [
        { role: 'user', content: [{ type: 'text', text: 'PREFIX ONE CHANGED' }] },
        shared.messages[1],
      ] as any,
    })
    expect(changed.prefixHash).not.toBe(first.prefixHash)
    // Inputs are untouched.
    expect(shared.messages[0].content[0].text).toBe('PREFIX ONE')
    expect(shared.messages[1].content[0].text).toBe('PREFIX TWO')
  })
})
