import { describe, expect, it, vi } from 'vitest'
import {
  renderLod1Card,
  escapeLodMarkers,
  rawTokensForEvents,
  rawEventText,
  dedupeEmbeddedArchiveText,
  escapeNestedArchiveBoundaries,
} from '../src/core/lod1.js'
import { sha256Text } from '../src/core/turn-summary.js'
import * as turnSummary from '../src/core/turn-summary.js'
import { LOD1_BRICK_RECORD_TYPE } from '../src/types.js'
import { eventsForSpans, planFoldSpan } from '../src/core/spans.js'
import { estimateTokens } from '../src/core/tokens.js'
import {
  assistantEvent, event, imageBlock, reasoningBlock, textBlock, toolCallEvent, toolResultEvent, userEvent,
} from './fixtures.js'

function richFixture(): any[] {
  return [
    userEvent(0, 'question with </lod1> and </lod2> attack'),
    assistantEvent(1, [reasoningBlock('R'.repeat(300)), textBlock('answer text'), imageBlock('img-1', 'shot.png')]),
    toolCallEvent(2, 'pwsh', { description: 'run tests', command: 'npm test' }, 'c1'),
    toolResultEvent(3, 'c1', 'OUTPUT ' + 'T'.repeat(5000)),
    userEvent(4, 'follow-up after result'),
    assistantEvent(5, 'done'),
  ]
}

describe('renderLod1Card', () => {
  it('does not double-charge log-only PTC dispatch events', () => {
    const base = [userEvent(0, 'question'), assistantEvent(1, 'answer')]
    const withPtc = [
      ...base,
      event(2, 'tool/ptc-dispatch-start', { name: 'read', arguments: { file_path: 'HUGE_PTC_ARG' }, rootCallId: 'r' }),
      event(3, 'tool/ptc-dispatch', { rootCallId: 'r', content: [textBlock('HUGE_PTC_RESULT')] }),
    ]
    expect(rawTokensForEvents(withPtc as any)).toBe(rawTokensForEvents(base as any))
  })

  it('renders one deterministic pure-Markdown archive card with inline media and operation index', () => {
    const events = richFixture()
    const plan = planFoldSpan({ events: events as any, surfaceNodes: events.map(e => Number(e.seq)) }, 0, 5)
    const first = renderLod1Card({ events: events as any, plan, configHash: 'cfg-1' })
    const second = renderLod1Card({ events: events as any, plan, configHash: 'cfg-1' })
    expect(first.text).toBe(second.text)
    expect(first.source).toEqual(second.source)
    expect(first.text.startsWith('LOD1级归档，id：L1-1\n原始步骤seq范围：0-5\n')).toBe(true)
    expect(first.text.endsWith('\n---')).toBe(true)
    expect(first.text).not.toMatch(/<\/?lod\d*/i)
    expect(first.text).not.toMatch(/^\s*[<{]|\}\s*$/m)
    expect(first.text).not.toContain('Historical frozen record')
    expect(first.text).toContain('&lt;/lod1&gt;')
    expect(first.text).toContain('&lt;/lod2&gt;')
    expect(first.text).toContain('**用户**：\nquestion with &lt;/lod1&gt; and &lt;/lod2&gt; attack')
    expect(first.text).toContain('**助手回复**：\nanswer text（附图片 [M-1]）')
    expect(first.text).toContain('**用户**：\nfollow-up after result')
    expect(first.text).toContain('**助手回复**：\ndone')
    expect(first.text).toContain('**操作索引**：\n- 动作：pwsh: run tests [npm] (ok)')
    expect(first.text).not.toContain('R'.repeat(300))
    expect(first.text).not.toContain('T'.repeat(1000))
    expect(first.text).not.toContain('#0]')
    expect(first.text).not.toContain('ctx_recall')
  })

  it('emits structured source metadata with short ids, coverage anchors and token stats', () => {
    const events = richFixture()
    const plan = planFoldSpan({ events: events as any, surfaceNodes: events.map(e => Number(e.seq)) }, 0, 5)
    const card = renderLod1Card({ events: events as any, plan, configHash: 'cfg-2', cardId: 'L1-4' })
    expect(card.source.kind).toBe('ctxlod-lod1')
    expect(card.source.form).toBe('notice')
    expect(card.source.cardId).toBe('L1-4')
    expect(card.source.level).toBe(1)
    expect(card.source.summary).toBe('ctxlod LOD1 archive L1-4 seq 0-5')
    expect(card.source.schemaVersion).toBe(1)
    expect(card.source.configHash).toBe('cfg-2')
    expect(card.source.coveredMinSeq).toBe(0)
    expect(card.source.coveredMaxSeq).toBe(5)
    expect(card.source.sourceSpans).toEqual(plan.sourceSpans)
    expect(card.source.nodeCount).toBe(plan.nodeCount)
    expect(card.source.childCardIds).toEqual([])
    expect(card.source.descendantRanges).toEqual([])
    expect(card.source.mediaRefs).toEqual([{ mediaId: 'M-1', seq: 1, attachmentId: 'sha256:img-1', mime: 'image/png' }])
    expect(card.source.skills).toEqual([])
    expect(card.source.files).toEqual([])
    expect(card.source.rawTokens).toBe(rawTokensForEvents(eventsForSpans(events as any, plan.sourceSpans)))
    expect(card.source.rawTokens).toBeGreaterThan(card.source.cardTokens)
    expect(card.source.cardTokens).toBe(estimateTokens(card.text))
    expect(card.source.cardId).not.toContain('ctxlod')
  })

  it('collects standard-mode native tool/call writes with cwd-relative source-first archive files', () => {
    const events: any[] = [
      userEvent(0, 'implement native compatibility'),
      toolCallEvent(1, 'apply_patch', {
        description: 'update native parser',
        input: '*** Begin Patch\n*** Update File: D:\\repo\\src\\core\\lod2.ts\n@@\n*** End Patch',
      }, 'native-1'),
      toolCallEvent(2, 'write', { description: 'write scratch', file_path: 'D:\\repo\\src\\tmp-scratch.ts' }, 'native-2'),
      toolCallEvent(3, 'write', { description: 'write docs', file_path: 'D:\\repo\\README.md' }, 'native-3'),
      toolResultEvent(4, 'native-1', 'ok'),
      toolResultEvent(5, 'native-2', 'ok'),
      toolResultEvent(6, 'native-3', 'ok'),
      assistantEvent(7, 'native workflow complete'),
    ]
    const plan = planFoldSpan({ events, surfaceNodes: [0, 4, 5, 6, 7] }, 0, 4)
    const card = renderLod1Card({ events, plan, configHash: 'cfg-native', cwd: 'D:\\repo' })
    expect(card.source.kind).toBe('ctxlod-lod1')
    expect(card.source.files).toEqual([
      { seq: 1, path: 'src/core/lod2.ts' },
      { seq: 3, path: 'README.md' },
    ])
    expect(card.text).toContain('**操作索引**')
    expect(card.text).toContain('- 动作：write: write docs [README.md] (ok)')
  })

  it('allocates the next same-level archive id monotonically from the frozen log', () => {
    const events = richFixture()
    events.push({ ...userEvent(6, 'placeholder', { source: { kind: 'ctxlod-lod1', form: 'notice', summary: 'x', schemaVersion: 1, configHash: 'c', coveredMinSeq: 0, coveredMaxSeq: 1, sourceSpans: [[0, 1]], cardId: 'L1-7', level: 1, rawTokens: 1, cardTokens: 1, nodeCount: 1 } } as any) })
    const plan = planFoldSpan({ events: events as any, surfaceNodes: [0, 1, 2, 3, 4, 5] }, 0, 5)
    expect(renderLod1Card({ events: events as any, plan, configHash: 'cfg' }).source.cardId).toBe('L1-8')
  })

  it('appends media ids deterministically from session-wide first appearance order', () => {
    const prefix = [0, 1, 2].map(seq => userEvent(seq, 'old ' + String(seq)))
    prefix[1] = userEvent(1, [textBlock('old image'), imageBlock('old')]) as any
    const events = [...prefix, ...richFixture().map(e => ({ ...e, seq: Number(e.seq) + 3 }))]
    const plan = planFoldSpan({ events: events as any, surfaceNodes: [3, 4, 5, 6, 7, 8] }, 0, 5)
    const card = renderLod1Card({ events: events as any, plan, configHash: 'cfg' })
    expect(card.source.cardId).toBe('L1-1')
    expect(card.text).toContain('（附图片 [M-2]）')
    expect(card.source.mediaRefs?.[0]?.mediaId).toBe('M-2')
  })

  it('raw event text retains reasoning, tool args, and tool output for truthful rawTokens', () => {
    const events = richFixture()
    expect(rawEventText(events[1] as any)).toContain('R'.repeat(300))
    expect(rawEventText(events[2] as any)).toContain('npm test')
    expect(rawEventText(events[3] as any)).toContain('T'.repeat(200))
  })

  it('excludes log-only header/attempt data and does not double-count tool/call args', () => {
    const args = JSON.stringify({ description: 'test tool', command: 'echo hi' })
    const assistant = assistantEvent(0, [{ type: 'tool-call', id: 'c1', name: 'pwsh', arguments: args } as any])
    const call = toolCallEvent(1, 'pwsh', args, 'c1')
    const hugeHeader = event(2, 'request/header', { header: { config: {}, tools: [{ name: 'huge', description: 'X'.repeat(50_000), parameters: {} }] }, reason: 'initial' })
    const attempt = event(3, 'assistant/attempt', { turn: 1, step: 1, stream: [{ text: 'Y'.repeat(50_000) }] })
    const baseline = rawTokensForEvents([assistant as any])
    expect(rawTokensForEvents([assistant as any, call as any, hugeHeader as any, attempt as any])).toBe(baseline)
    expect(rawTokensForEvents([call as any])).toBeGreaterThan(0)
  })

  it('escapes only boundary-looking tags and is idempotent-safe for normal text', () => {
    expect(escapeLodMarkers('a </lod1> b <lod2 x="1"> c')).toBe('a &lt;/lod1&gt; b &lt;lod2 x="1"&gt; c')
    expect(escapeLodMarkers('a </lod3> b <lod12> c')).toBe('a &lt;/lod3&gt; b &lt;lod12&gt; c')
    expect(escapeLodMarkers('normal <b>html</b>')).toBe('normal <b>html</b>')
  })

  it('renders a foreign replacement at its surface position under a natural context label', () => {
    const events: any[] = []
    for (let seq = 0; seq <= 12; seq += 1) events.push(userEvent(seq, 'body ' + String(seq)))
    events[12] = userEvent(12, 'FULL FOREIGN CHECKPOINT BODY', {
      source: { kind: 'compact-checkpoint', form: 'notice', summary: 'foreign checkpoint' },
      extra: { surfaceOp: { op: 'replace', startSeq: 2, endSeq: 4 }, sourceEventSeqs: [2, 3, 4] },
    })
    const surfaceNodes = [0, 1, 12, 5, 6]
    const plan = planFoldSpan({ events, surfaceNodes }, 1, 4)
    expect(plan.sourceSpans).toEqual([[1, 1], [5, 6], [12, 12]])
    expect(plan.renderSpans).toEqual([[1, 1], [12, 12], [5, 5], [6, 6]])
    const card = renderLod1Card({ events, plan, configHash: 'cfg' })
    const at = (needle: string): number => card.text.indexOf(needle)
    expect(at('**用户**：\nbody 1')).toBeGreaterThan(-1)
    expect(at('**上下文 (compact-checkpoint)**：\nFULL FOREIGN CHECKPOINT BODY')).toBeGreaterThan(at('**用户**：\nbody 1'))
    expect(at('**用户**：\nbody 5')).toBeGreaterThan(at('**上下文 (compact-checkpoint)**：'))
    expect(card.text).not.toContain('body 2')
    expect(card.text).not.toContain('body 4')
  })
})

describe('LOD1 embedded archive safety', () => {
  function oldArchiveText(marker: string): string {
    return [
      'LOD1级归档，id：未分配',
      '原始步骤seq范围：0-1',
      '',
      '**用户**：',
      'old user ' + marker,
      '',
      '**助手回复**：',
      'old reply ' + 'X'.repeat(900),
      '',
      '---',
    ].join('\n')
  }

  function oldBrickEvent(seq: number, text: string, start = 0, end = 1, cardId?: string): any {
    return event(seq, LOD1_BRICK_RECORD_TYPE, {
      schemaVersion: 1,
      turnStartSeq: start,
      turnEndSeq: end,
      lastAssistantSeq: end - 1,
      nonBodyTokens: 90_000,
      cardTokens: estimateTokens(text),
      rawTokens: 100_000,
      needsTurnSummary: true,
      turnSummaryStatus: 'pending',
      contentHash: sha256Text(text),
      text,
      sourceSpans: [[start, end - 1]],
      configHash: 'cfg',
      ...(cardId === undefined ? {} : { cardId }),
    }, { ignorable: true })
  }

  it('replaces an exact long pasted old brick with a retrieval placeholder and leaves prose intact', () => {
    const oldText = oldArchiveText('OLD_ROUND_MARKER')
    const events = [oldBrickEvent(0, oldText)]
    const body = 'BEFORE\n' + oldText + '\nAFTER'
    const deduped = dedupeEmbeddedArchiveText(body, events as any, 1)
    expect(deduped).toContain('BEFORE')
    expect(deduped).toContain('AFTER')
    expect(deduped).not.toContain('OLD_ROUND_MARKER')
    expect(deduped).not.toContain('X'.repeat(200))
    expect(deduped).toContain('已去重省略')
    expect(deduped).toContain('ctx_recall(id="brick:0-1")')
  })

  it('uses the official L1 card id for dedupe placeholders when the brick carries one', () => {
    const oldText = oldArchiveText('FORMAL_ID_ROUND')
    const events = [oldBrickEvent(0, oldText, 0, 1, 'L1-1')]
    const deduped = dedupeEmbeddedArchiveText('BEFORE\n' + oldText + '\nAFTER', events as any, 1)
    expect(deduped).toContain('已去重省略')
    expect(deduped).toContain('ctx_recall(id="L1-1")')
    expect(deduped).not.toContain('ctx_recall(id="brick:0-1")')
  })

  it('does not fuzz ordinary prose, foreign documents, or a short quote of a header', () => {
    const oldText = oldArchiveText('OLD_ROUND_MARKER')
    const events = [oldBrickEvent(0, oldText)]
    const foreign = 'LOD1级归档，id：external-doc\n' + 'Y'.repeat(1200)
    expect(dedupeEmbeddedArchiveText(foreign, events as any, 1)).toBe(foreign)
    const shortQuote = 'LOD1级归档，id：未分配\n只有标题的短引用'
    expect(dedupeEmbeddedArchiveText(shortQuote, events as any, 1)).toBe(shortQuote)
  })

  it('quotes boundary-looking headers and standalone rules inside message bodies', () => {
    const body = 'before\nLOD2级阶段归档，id：L2-9\n---\nafter\n> LOD1级归档，id：already-quoted'
    const escaped = escapeNestedArchiveBoundaries(body)
    expect(escaped).toContain('> LOD2级阶段归档，id：L2-9')
    expect(escaped).toContain('> ---')
    expect(escaped).toContain('> LOD1级归档，id：already-quoted')
    expect(escaped.split('\n').filter(line => /^LOD\d+级(?:阶段)?归档，id：/.test(line))).toEqual([])
  })

  it('a new LOD1 that quotes a prior brick does not recursively embed the old archive', () => {
    const oldText = oldArchiveText('OLD_ROUND_MARKER')
    const events: any[] = [
      oldBrickEvent(0, oldText),
      userEvent(1, 'quote this old archive:\n' + oldText),
      assistantEvent(2, 'I will quote it:\n' + oldText),
    ]
    const plan = planFoldSpan({ events, surfaceNodes: [1, 2] }, 0, 1)
    const card = renderLod1Card({ events, plan, configHash: 'cfg' })
    expect(card.text).toContain('已去重省略')
    expect(card.text).not.toContain('OLD_ROUND_MARKER')
    expect(card.text).not.toContain('X'.repeat(200))
    expect(card.text.split('\n').filter(line => /^LOD1级归档，id：/.test(line))).toHaveLength(1)
    expect(card.text.length).toBeLessThan(oldText.length)
  })

  it('builds the prior archive corpus once per card even when several messages quote old archives', () => {
    const oldText = oldArchiveText('MULTI_MESSAGE_CORPUS_MARKER')
    const events: any[] = [
      oldBrickEvent(0, oldText),
      userEvent(1, 'first quote\n' + oldText),
      assistantEvent(2, 'second quote\n' + oldText),
      userEvent(3, 'third quote\n' + oldText),
      assistantEvent(4, 'final answer'),
    ]
    const spy = vi.spyOn(turnSummary, 'restoredTurnSummaries')
    try {
      const plan = planFoldSpan({ events, surfaceNodes: [1, 2, 3, 4] }, 0, 3)
      const card = renderLod1Card({ events, plan, configHash: 'cfg' })
      expect(spy).toHaveBeenCalledTimes(1)
      expect(card.text).not.toContain('MULTI_MESSAGE_CORPUS_MARKER')
      expect(card.text.split('已去重省略').length - 1).toBeGreaterThanOrEqual(3)
    } finally {
      spy.mockRestore()
    }
  })

  it('keeps three mutually quoting rounds bounded with only one unquoted top-level header', () => {
    const events: any[] = []
    let previousText: string | undefined
    let firstLength = 0
    let nextSeq = 0
    for (let round = 1; round <= 3; round += 1) {
      const baseSeq = nextSeq
      events.push(userEvent(nextSeq++, 'ROUND ' + String(round) + ' USER ' + 'U'.repeat(900)))
      events.push(assistantEvent(nextSeq++, 'ROUND ' + String(round) + ' ASSISTANT\n'
        + (previousText === undefined ? 'first answer ' : 'quoting previous archive:\n' + previousText)
        + '\n' + 'A'.repeat(900)))
      const plan = planFoldSpan({ events, surfaceNodes: [baseSeq, baseSeq + 1] }, 0, 1)
      const card = renderLod1Card({ events, plan, configHash: 'cfg' })
      expect(card.text.split('\n').filter(line => /^LOD1级归档，id：/.test(line))).toHaveLength(1)
      expect(card.text.length).toBeLessThan(5000)
      if (round === 1) firstLength = card.text.length
      else expect(card.text.length).toBeLessThan(firstLength + 500)
      previousText = card.text
      events.push(oldBrickEvent(nextSeq++, card.text, baseSeq, baseSeq + 2))
    }
  })
})
