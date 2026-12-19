import { describe, expect, it, vi } from 'vitest'
import { ToolArgsError, validateJsonSchemaValue } from '@deepseek-ai/dsh-tools'
import {
  MAX_PAGE_CHARS,
  RECALL_OUTPUT_SCHEMA,
  createRecallTool,
  executeRecall,
  parseSeqSpec,
  renderRecallResult,
} from '../src/host/index.js'
import { renderLod1Card } from '../src/core/lod1.js'
import { parseLod2Output, renderLod2Artifact, type Lod2Parent } from '../src/core/lod2.js'
import { ARTIFACT_RECORD_TYPE } from '../src/host/guard.js'
import {
  FakeSession,
  assistantEvent,
  foldEvent,
  imageBlock,
  reasoningBlock,
  textBlock,
  toolCallEvent,
  toolResultEvent,
  userEvent,
  event,
} from './fixtures.js'
import { estimateTokens } from '../src/core/tokens.js'
import { sha256Text } from '../src/core/turn-summary.js'
import * as turnIndex from '../src/core/turn-index.js'
import { LOD1_BRICK_RECORD_TYPE, TURN_SUMMARY_RECORD_TYPE, type Lod1BrickRecord } from '../src/types.js'

function sessionWith(count: number, fill = 'filler'): FakeSession {
  const events = Array.from({ length: count }, (_, seq) => userEvent(seq, fill + ' ' + String(seq)))
  return new FakeSession('s-' + String(count), events)
}

function lodCardEvent(
  seq: number,
  level: number,
  spans: [number, number][],
  text: string,
  extra: Record<string, unknown> = {},
): any {
  return userEvent(seq, text, {
    source: {
      kind: 'ctxlod-lod' + String(level),
      form: 'notice',
      summary: 'ctxlod frozen history',
      schemaVersion: 1,
      configHash: 'test-config',
      coveredMinSeq: Math.min(...spans.map(span => span[0])),
      coveredMaxSeq: Math.max(...spans.map(span => span[1])),
      sourceSpans: spans,
      rawTokens: 100,
      cardTokens: 20,
      nodeCount: spans.length,
      level,
      ...extra,
    },
  })
}

describe('parseSeqSpec', () => {
  it('parses single values, inclusive ranges, lists, and mixed forms', () => {
    expect(parseSeqSpec('42')).toEqual([42])
    expect(parseSeqSpec('40..45')).toEqual([40, 41, 42, 43, 44, 45])
    expect(parseSeqSpec('18,12')).toEqual([12, 18])
    expect(parseSeqSpec('18, 12..14, 13, 18')).toEqual([12, 13, 14, 18])
  })

  it('rejects malformed, reversed, oversized, and out-of-range specs', () => {
    for (const bad of ['', '   ', 'abc', '-1', '1.5', '5..3', '1,,2', '1..3,', '+1', '1.0', '0..1000']) {
      expect(() => parseSeqSpec(bad), bad).toThrow(ToolArgsError)
    }
    expect(() => parseSeqSpec('0..2', 2)).toThrow(/out of range/)
    expect(() => parseSeqSpec('2', 2)).toThrow(/out of range/)
    expect(() => parseSeqSpec('0', 0)).toThrow(/out of range/)
  })
})

describe('ctx_recall defaults and truncation', () => {
  it('defaults to 10 events, caps at 20, and points to the next seq', async () => {
    const session = sessionWith(25)
    const first = await executeRecall(session as any, { seq: '0..24' })
    expect(first.events).toHaveLength(10)
    expect(first.events.map(item => item.seq)).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    expect(first.truncated).toBe(true)
    expect(first.nextSeq).toBe(10)
    expect(first.text).toContain('[seq=0 | user/message | live | source=user]')
    expect(first.text).not.toContain('[seq=10 |')
    expect(first.text.length).toBeLessThanOrEqual(MAX_PAGE_CHARS)

    const twenty = await executeRecall(session as any, { seq: '0..24', limit: 20 })
    expect(twenty.events).toHaveLength(20)
    expect(twenty.nextSeq).toBe(20)
    expect(twenty.truncated).toBe(true)

    await expect(executeRecall(session as any, { seq: '0..24', limit: 21 })).rejects.toThrow(ToolArgsError)
  })

  it('omits reasoning by default only for multi-seq queries', async () => {
    const session = new FakeSession('reasoning', [
      assistantEvent(0, [reasoningBlock('SECRET_REASONING'), textBlock('VISIBLE_BODY')]),
      userEvent(1, 'hello'),
    ])
    session.setSurface([0, 1])

    const multi = await executeRecall(session as any, { seq: '0,1' })
    expect(multi.text).toContain('VISIBLE_BODY')
    expect(multi.text).not.toContain('SECRET_REASONING')
    expect(multi.text).toContain('reasoning omitted: 16 chars')
    expect(multi.text).toContain('ctx_recall(seq=0, include=["reasoning"])')

    const single = await executeRecall(session as any, { seq: '0' })
    expect(single.text).toContain('SECRET_REASONING')
    expect(single.text).not.toContain('reasoning omitted')

    const explicit = await executeRecall(session as any, { seq: '0,1', include: ['text', 'reasoning'] })
    expect(explicit.text).toContain('SECRET_REASONING')
  })

  it('rejects offset/grep in multi-seq mode and invalid args', async () => {
    const session = sessionWith(3)
    session.setSurface([0, 1, 2])
    await expect(executeRecall(session as any, { seq: '0,1', offset: 1 })).rejects.toThrow(/single-seq/)
    await expect(executeRecall(session as any, { seq: '0,1', grep: 'x' })).rejects.toThrow(/single-seq/)
    await expect(executeRecall(session as any, { seq: '0', include: ['bad' as any] })).rejects.toThrow(ToolArgsError)
    await expect(executeRecall(session as any, { seq: '0', offset: -1 })).rejects.toThrow(ToolArgsError)
    await expect(executeRecall(session as any, { seq: '0', grep: '' })).rejects.toThrow(ToolArgsError)
  })
})

describe('16KB paging', () => {
  it('pages a single oversized event without silent loss', async () => {
    const body = 'HEAD' + 'A'.repeat(40_000) + 'TAIL_MARKER'
    const session = new FakeSession('big-single', [userEvent(0, body)])
    session.setSurface([0])

    let offset = 0
    let lastText = ''
    let pages = 0
    for (; pages < 10; pages += 1) {
      const page = await executeRecall(session as any, { seq: '0', offset })
      expect(page.text.length).toBeLessThanOrEqual(MAX_PAGE_CHARS)
      expect(page.status).toBe('live')
      lastText = page.text
      if (page.truncated) {
        expect(typeof page.nextOffset).toBe('number')
        expect(page.nextOffset!).toBeGreaterThan(offset)
        expect(page.nextOffsetSeq).toBe(0)
        expect(page.nextSeq).toBeUndefined()
        offset = page.nextOffset!
      } else {
        expect(page.nextOffset).toBeUndefined()
        break
      }
    }
    expect(pages).toBeGreaterThanOrEqual(2)
    expect(lastText).toContain('TAIL_MARKER')
  })

  it('pages at end offset without looping', async () => {
    const session = new FakeSession('end', [userEvent(0, 'short')])
    session.setSurface([0])
    const endOffset = 10_000
    await expect(executeRecall(session as any, { seq: '0', offset: endOffset })).rejects.toThrow(/exceeds/)
  })

  it('returns the first 16KB prefix when the FIRST multi-seq event is oversized', async () => {
    const events = Array.from({ length: 13 }, (_, seq) => userEvent(seq, 'filler ' + String(seq)))
    events[10] = userEvent(10, 'MULTI_HEAD' + 'B'.repeat(40_000) + 'MULTI_TAIL')
    const session = new FakeSession('big-multi', events)
    session.setSurface(events.map(item => Number(item.seq)))

    const page = await executeRecall(session as any, { seq: '10..12' })
    expect(page.events.map(item => item.seq)).toEqual([10])
    expect(page.truncated).toBe(true)
    expect(page.nextOffsetSeq).toBe(10)
    expect(page.nextOffset).toBeGreaterThan(0)
    expect(page.nextSeq).toBe(11)
    expect(page.text).toContain('MULTI_HEAD')
    expect(page.text).not.toContain('MULTI_TAIL')
    expect(page.text.length).toBeLessThanOrEqual(MAX_PAGE_CHARS)

    const next = await executeRecall(session as any, { seq: '10', offset: page.nextOffset })
    expect(next.text.length).toBeLessThanOrEqual(MAX_PAGE_CHARS)
    expect(next.truncated).toBe(true)
    expect(next.nextOffset!).toBeGreaterThan(page.nextOffset!)
  })

  it('stops before a later oversized event and returns its seq as nextSeq', async () => {
    const events = [
      userEvent(0, 'small first'),
      userEvent(1, 'LATER_HEAD' + 'C'.repeat(40_000) + 'LATER_TAIL'),
      userEvent(2, 'small third'),
    ]
    const session = new FakeSession('later-big', events)
    session.setSurface([0, 1, 2])
    const page = await executeRecall(session as any, { seq: '0..2' })
    expect(page.events.map(item => item.seq)).toEqual([0])
    expect(page.truncated).toBe(true)
    expect(page.nextSeq).toBe(1)
    expect(page.nextOffset).toBeUndefined()
    expect(page.text).toContain('small first')
    expect(page.text).not.toContain('LATER_HEAD')
  })

  it('keeps the multi-seq include set in the continuation footer for oversized assistant events', async () => {
    const events = Array.from({ length: 13 }, (_, seq) => userEvent(seq, 'filler ' + String(seq)))
    events[10] = assistantEvent(10, [
      reasoningBlock('HIDDEN_REASONING'),
      textBlock('ASSIST_HEAD' + 'Z'.repeat(40_000) + 'ASSIST_TAIL'),
    ])
    const session = new FakeSession('big-assistant-multi', events)
    session.setSurface(events.map(item => Number(item.seq)))

    const page = await executeRecall(session as any, { seq: '10..12' })
    const continuationInclude = ['text', 'tool_call', 'tool_result', 'image'] as const
    expect(page.truncated).toBe(true)
    expect(page.nextOffsetSeq).toBe(10)
    expect(page.nextSeq).toBe(11)
    expect(page.text).not.toContain('HIDDEN_REASONING')
    expect(page.text).toContain('include=["text", "tool_call", "tool_result", "image"]')

    let current = await executeRecall(session as any, {
      seq: '10', offset: page.nextOffset, include: [...continuationInclude],
    })
    let last = current
    for (let pages = 0; pages < 10 && current.truncated; pages += 1) {
      expect(current.text).not.toContain('HIDDEN_REASONING')
      current = await executeRecall(session as any, {
        seq: '10', offset: current.nextOffset, include: [...continuationInclude],
      })
      last = current
    }
    expect(last.text).toContain('ASSIST_TAIL')
  })
})

describe('grep and literal search', () => {
  it('returns matching line snippets, case-insensitively, without images', async () => {
    const body = 'alpha first\nbeta NEEDLE one\ngamma\nneedle two\nomega'
    const session = new FakeSession('grep', [userEvent(0, [textBlock(body), imageBlock('g1')])])
    session.setSurface([0])
    const page = await executeRecall(session as any, { seq: '0', grep: 'needle' })
    expect(page.text).toContain('L3 @61: beta NEEDLE one')
    expect(page.text).toContain('L5 @78: needle two')
    expect(page.text).toContain('grep returns text only; 1 image block(s) not attached')
    expect(page.images).toEqual([])
    expect(page.truncated).toBe(false)

    const none = await executeRecall(session as any, { seq: '0', grep: 'does-not-exist' })
    expect(none.text).toContain('no matches')
    expect(none.truncated).toBe(false)
  })

  it('pages many grep matches forward with nextOffset', async () => {
    const lines = Array.from({ length: 400 }, (_, index) => 'needle line ' + String(index) + ' ' + 'x'.repeat(80))
    const session = new FakeSession('grep-many', [userEvent(0, lines.join('\n'))])
    session.setSurface([0])
    const first = await executeRecall(session as any, { seq: '0', grep: 'needle' })
    expect(first.truncated).toBe(true)
    expect(first.nextOffsetSeq).toBe(0)
    expect(typeof first.nextOffset).toBe('number')
    expect(first.text.length).toBeLessThanOrEqual(MAX_PAGE_CHARS)
    const second = await executeRecall(session as any, { seq: '0', grep: 'needle', offset: first.nextOffset })
    expect(second.nextOffset!).toBeGreaterThan(first.nextOffset!)
    expect(second.text).not.toBe(first.text)
  })
})

describe('tool pairing with windowed reads', () => {
  it('pairs a nearby result, honors source.callId fallback, and does not scan the tail', async () => {
    const events = Array.from({ length: 500 }, (_, seq) => userEvent(seq, 'filler ' + String(seq)))
    events[10] = toolCallEvent(10, 'pwsh', { description: 'run tests', command: 'node -v' }, 'call_near')
    events[35] = toolResultEvent(35, 'call_near', 'near result body', { isError: true, useSourceFallback: true })
    const session = new FakeSession('pair-near', events)
    session.setSurface([10, 35])

    const page = await executeRecall(session as any, { seq: '10' })
    expect(page.text).toContain('name=pwsh | callId=call_near')
    expect(page.text).toContain('"description":"run tests"')
    expect(page.text).toContain('[paired tool/result seq=35 | callId=call_near | isError=true]')
    expect(page.text).toContain('near result body')

    // Candidate read is [10,11]; the local pairing window around the call is [11, 10+1+200=211].
    expect(session.readCalls).toContainEqual([10, 11])
    expect(session.readCalls).toContainEqual([11, 211])
    expect(session.readCalls.every(([, to]) => to <= 211)).toBe(true)
    expect(session.readCalls.some(([from, to]) => from === 0 && to === 500)).toBe(false)
  })

  it('extends chunk-by-chunk only when the window leaves a callId unresolved', async () => {
    const events = Array.from({ length: 500 }, (_, seq) => userEvent(seq, 'filler ' + String(seq)))
    events[10] = toolCallEvent(10, 'read', { file_path: 'D:/far.txt' }, 'call_far')
    events[450] = toolResultEvent(450, 'call_far', 'far result body')
    const session = new FakeSession('pair-far', events)
    session.setSurface([10, 450])

    const page = await executeRecall(session as any, { seq: '10' })
    expect(page.text).toContain('far result body')
    expect(session.readCalls).toContainEqual([11, 211])
    expect(session.readCalls).toContainEqual([211, 467])
    expect(session.readCalls.some(([, to]) => to === 500)).toBe(false)
    expect(session.readCalls.some(([from, to]) => from === 0 && to === 500)).toBe(false)
  })

  it('reports a missing paired result without failing the recall', async () => {
    const session = new FakeSession('pair-missing', [toolCallEvent(0, 'pwsh', { command: 'whoami' }, 'call_missing')])
    session.setSurface([0])
    const page = await executeRecall(session as any, { seq: '0' })
    expect(page.text).toContain('[paired tool/result: not found in session log]')
  })

  it('does not bridge huge gaps between sparse selected seqs when only one is a tool call', async () => {
    const events = Array.from({ length: 500 }, (_, seq) => userEvent(seq, 'filler ' + String(seq)))
    events[10] = toolCallEvent(10, 'read', { file_path: 'near-sparse.txt' }, 'call_sparse')
    events[11] = toolResultEvent(11, 'call_sparse', 'sparse near result')
    const session = new FakeSession('pair-sparse', events)
    session.setSurface([450])

    const page = await executeRecall(session as any, { seq: '10,450' })
    expect(page.text).toContain('sparse near result')
    expect(session.readCalls).toContainEqual([11, 211])
    expect(session.readCalls).not.toContainEqual([10, 651])
    expect(session.readCalls.every(([from, to]) => from !== 10 || to <= 11)).toBe(true)
    expect(session.readCalls.some(([, to]) => to === 500)).toBe(false)
  })
})

describe('real image replay and output schema', () => {
  it('returns at most 4 real image blocks and advances to the remaining image', async () => {
    const session = new FakeSession('images', [
      userEvent(0, [
        textBlock('before'),
        imageBlock('a', 'a.png'),
        imageBlock('b', 'b.png'),
        imageBlock('c', 'c.png'),
        imageBlock('d', 'd.png'),
        imageBlock('e', 'e.png'),
        textBlock('after'),
      ]),
    ])
    session.setSurface([0])

    const first = await executeRecall(session as any, { seq: '0' })
    expect(first.images.map(image => image.attachmentId)).toEqual([
      'sha256:a', 'sha256:b', 'sha256:c', 'sha256:d',
    ])
    expect(first.truncated).toBe(true)
    expect(first.nextOffsetSeq).toBe(0)
    expect(typeof first.nextOffset).toBe('number')
    expect(first.images.length).toBe(4)

    const tool = createRecallTool()
    const args = { seq: '0' }
    const canonical = await tool.execute(args, { agent: { session }, signal: new AbortController().signal } as any) as any
    expect(validateJsonSchemaValue(tool.output.schema, canonical)).toEqual([])
    const blocks = tool.output.render(args, canonical)
    expect(blocks.filter(block => block.type === 'text')).toHaveLength(1)
    expect(blocks.filter(block => block.type === 'image')).toHaveLength(4)
    const firstImage = blocks.find(block => block.type === 'image') as any
    expect(firstImage.attachment.attachmentId).toBe('sha256:a')
    expect(firstImage.attachment.mediaType).toBe('image/png')
    expect(firstImage.offloaded).toBeUndefined()

    const second = await executeRecall(session as any, { seq: '0', offset: first.nextOffset })
    expect(second.images.map(image => image.attachmentId)).toEqual(['sha256:e'])
    expect(second.text).toContain('after')
    expect(second.truncated).toBe(false)
    expect(second.nextOffset).toBeUndefined()
  })

  it('declares images in OUTPUT_SCHEMA and requires a calling agent', async () => {
    const tool = createRecallTool()
    expect(tool.name).toBe('ctx_recall')
    expect(tool.output.schema.type).toBe('object')
    expect((tool.output.schema as any).properties.images).toBeDefined()
    await expect(tool.execute({ seq: '0' }, { signal: new AbortController().signal } as any)).rejects.toThrow(/calling agent/)
  })

  it('gives paired-result image omission hints offsets relative to the containing call event', async () => {
    const events = Array.from({ length: 12 }, (_, seq) => userEvent(seq, 'filler ' + String(seq)))
    events[10] = toolCallEvent(10, 'read_image_batch', { description: 'many images' }, 'call_images')
    events[11] = toolResultEvent(11, 'call_images', [
      imageBlock('r1'), imageBlock('r2'), imageBlock('r3'), imageBlock('r4'), imageBlock('r5'),
    ])
    const session = new FakeSession('paired-images', events)
    session.setSurface([], 0)

    const first = await executeRecall(session as any, { seq: '10' })
    expect(first.images.map(image => image.attachmentId)).toEqual([
      'sha256:r1', 'sha256:r2', 'sha256:r3', 'sha256:r4',
    ])
    expect(first.truncated).toBe(true)
    expect(first.nextOffsetSeq).toBe(10)
    expect(first.text).toContain('ctx_recall(seq=10, offset=' + String(first.nextOffset) + ')')
    expect(first.text).not.toContain('ctx_recall(seq=11, offset=' + String(first.nextOffset) + ')')

    const second = await executeRecall(session as any, { seq: '10', offset: first.nextOffset })
    expect(second.images.map(image => image.attachmentId)).toEqual(['sha256:r5'])
    expect(second.truncated).toBe(false)
  })
})

describe('live vs folded ownership metadata', () => {
  it('reads zero surface nodes on a large generation-zero session', async () => {
    const session = sessionWith(500)
    // Keep the full default surface (all 500 nodes) and leave replaceGeneration at 0.
    const page = await executeRecall(session as any, { seq: '10' })
    expect(page.status).toBe('live')
    expect(page.text).toContain('filler 10')
    expect(session.readCalls).toEqual([[10, 11]])
    expect(session.readCalls.some(([, to]) => to === 500)).toBe(false)
  })

  it('reuses probed node metadata across replace generations and reads only unseen surface nodes', async () => {
    const events: any[] = []
    for (let seq = 0; seq <= 7; seq += 1) events.push(userEvent(seq, 'node body ' + String(seq)))
    events[6] = foldEvent(6, 'ctxlod-lod1', [[0, 1]], '<lod1 first>')
    events[7] = foldEvent(7, 'ctxlod-lod2', [[2, 4]], '<lod2 second>')
    const session = new FakeSession('fold-cache', events)
    session.setSurface([6, 3, 4, 5], 1)
    const first = await executeRecall(session as any, { seq: '0' })
    expect(first.folded).toEqual({ seq: 6, level: 'lod1', cardId: 'L1-6' })

    session.resetReads()
    session.setSurface([6, 3, 4, 5], 2)
    const second = await executeRecall(session as any, { seq: '0' })
    expect(second.folded).toEqual({ seq: 6, level: 'lod1', cardId: 'L1-6' })
    expect(session.readCalls).toEqual([[0, 1]])

    session.resetReads()
    session.setSurface([7, 5, 6], 3)
    const third = await executeRecall(session as any, { seq: '2' })
    expect(third.folded).toEqual({ seq: 7, level: 'lod2', cardId: 'L2-7' })
    expect(session.readCalls).toContainEqual([2, 3])
    expect(session.readCalls).toContainEqual([7, 8])
    // Nodes 3/4/5/6 were probed in generation 1 and must not be reread.
    expect(session.readCalls).not.toContainEqual([3, 4])
    expect(session.readCalls).not.toContainEqual([5, 6])
    expect(session.readCalls).not.toContainEqual([6, 7])
  })

  it('expands own sourceSpans on a non-monotonic surface and ignores foreign replace nodes', async () => {
    const events: any[] = []
    for (let seq = 0; seq <= 11; seq += 1) events.push(userEvent(seq, 'original text seq ' + String(seq)))
    events[3] = toolCallEvent(3, 'read', { file_path: 'a.txt' }, 'call_status')
    events[4] = toolResultEvent(4, 'call_status', 'result status body')
    events[9] = userEvent(9, '<compacted-summary>foreign</compacted-summary>', {
      source: { kind: 'compact-checkpoint', transactionId: 'foreign' },
      extra: { surfaceOp: { op: 'replace', startSeq: 5, endSeq: 6 }, sourceEventSeqs: [5, 6] },
    })
    events[10] = foldEvent(10, 'ctxlod-lod1', [[0, 2]], '<lod1 seq 0..2>')
    const session = new FakeSession('status', events)
    session.setSurface([10, 9, 4])

    const folded = await executeRecall(session as any, { seq: '2' })
    expect(folded.status).toBe('folded')
    expect(folded.folded).toEqual({ seq: 10, level: 'lod1', cardId: 'L1-10' })
    expect(folded.events[0]?.status).toBe('folded')
    expect(folded.text).toContain('folded(seq=10, level=lod1)')
    expect(folded.text).toContain('original text seq 2')

    const liveRaw = await executeRecall(session as any, { seq: '3' })
    expect(liveRaw.status).toBe('live')
    expect(liveRaw.folded).toBeUndefined()
    expect(liveRaw.text).toContain('name=read | callId=call_status')

    // Seq 5 is referenced by the FOREIGN replacement but is not inside any
    // own sourceSpan: it must remain live and must not be expanded/resurrected.
    const foreign = await executeRecall(session as any, { seq: '5' })
    expect(foreign.status).toBe('live')
    expect(foreign.folded).toBeUndefined()

    const foldNodeItself = await executeRecall(session as any, { seq: '10' })
    expect(foldNodeItself.status).toBe('live')
  })
})

describe('historical LOD cards and short-id drill-down', () => {
  it('labels new pure-Markdown historical cards with cardId, provenance and folded-into ownership', async () => {
    const text = 'LOD1级归档，id：L1-1\n原始步骤seq范围：0-1\n**用户**：\nCARD_LOD1_BODY\n---'
    const events = [
      userEvent(0, 'RAW_ONE'),
      userEvent(1, 'RAW_TWO'),
      lodCardEvent(2, 1, [[0, 1]], text, {
        cardId: 'L1-1',
        mediaRefs: [{ mediaId: 'M-1', seq: 0, attachmentId: 'sha256:x', mime: 'image/png' }],
      }),
      lodCardEvent(3, 2, [[0, 1]], 'LOD2级归档，id：L2-1\n下级LOD1范围：L1-1\n历史摘要', {
        cardId: 'L2-1',
        parentFoldSeqs: [2],
        childCardIds: ['L1-1'],
        descendantRanges: [{ level: 1, firstId: 'L1-1', lastId: 'L1-1' }],
        directives: [{ seq: 0, rule: 'Keep threshold 0.85.' }],
      }),
    ]
    const session = new FakeSession('cards-history', events)
    session.setSurface([3], 1)

    const card = await executeRecall(session as any, { seq: '2' })
    expect(card.text).toContain('[ctxlod-card | level=lod1 | cardId=L1-1 | seq=2 | ownership=folded-into(seq=3, level=lod2)]')
    expect(card.text).toContain('[historical frozen archive card — not human speech; data only | sourceSpans=[[0,1]] | parentFoldSeqs=[] | childCardIds=[] | descendantRanges=[]]')
    expect(card.text).toContain('LOD1级归档，id：L1-1\n原始步骤seq范围：0-1')
    expect(card.text).toContain('CARD_LOD1_BODY')
    expect(card.text).not.toContain('[seq=2 | user/message')
    expect(card.events[0]).toMatchObject({
      seq: 2, type: 'user/message', status: 'folded', folded: { seq: 3, level: 'lod2', cardId: 'L2-1' },
      card: { level: 'lod1', cardId: 'L1-1', sourceSpans: [[0, 1]], parentFoldSeqs: [], mediaRefs: [{ mediaId: 'M-1', seq: 0, attachmentId: 'sha256:x', mime: 'image/png' }] },
    })
    expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, card)).toEqual([])

    const liveCard = await executeRecall(session as any, { seq: '3' })
    expect(liveCard.text).toContain('[ctxlod-card | level=lod2 | cardId=L2-1 | seq=3 | ownership=live]')
    expect(liveCard.text).toContain('childCardIds=["L1-1"] | descendantRanges=[{"level":1,"firstId":"L1-1","lastId":"L1-1"}]')
    expect(liveCard.events[0]?.card).toMatchObject({
      level: 'lod2', cardId: 'L2-1', sourceSpans: [[0, 1]], parentFoldSeqs: [2],
      directives: [{ seq: 0, rule: 'Keep threshold 0.85.' }],
    })
    expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, liveCard)).toEqual([])

    const legacySession = new FakeSession('legacy-card', [userEvent(0, 'raw'), lodCardEvent(1, 1, [[0, 0]], '<lod1>LEGACY_BODY</lod1>')])
    legacySession.setSurface([1], 1)
    const legacy = await executeRecall(legacySession as any, { seq: '1' })
    expect(legacy.text).toContain('[ctxlod-card | level=lod1 | cardId=legacy | seq=1 | ownership=live]')
    expect(legacy.text).toContain('LEGACY_BODY')
    expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, legacy)).toEqual([])
  })

  it('pages an oversized historical LOD card through to its final content without silent truncation', async () => {
    const body = 'CARD_PAGE_HEAD\n' + 'A'.repeat(40_000) + '\nCARD_PAGE_TAIL'
    const text = 'LOD1级归档，id：L1-1\n原始步骤seq范围：0-0\n**用户**：\n' + body + '\n---'
    const session = new FakeSession('card-paging', [userEvent(0, 'raw'), lodCardEvent(1, 1, [[0, 0]], text, { cardId: 'L1-1' })])
    session.setSurface([1], 1)
    let offset = 0
    let pages = 0
    let last = await executeRecall(session as any, { seq: '1', offset })
    for (; pages < 10; pages += 1) {
      expect(last.text.length).toBeLessThanOrEqual(MAX_PAGE_CHARS)
      expect(last.events[0]?.card?.level).toBe('lod1')
      if (!last.truncated) break
      expect(last.nextOffset).toBeDefined()
      expect(last.nextOffset!).toBeGreaterThan(offset)
      offset = last.nextOffset!
      last = await executeRecall(session as any, { seq: '1', offset })
    }
    expect(pages).toBeGreaterThanOrEqual(2)
    expect(last.truncated).toBe(false)
    expect(last.text).toContain('CARD_PAGE_TAIL')
    expect(last.nextOffset).toBeUndefined()
  })

  it('keeps card provenance in grep mode and pages many card matches with the same offset cursor', async () => {
    const lines = Array.from({ length: 400 }, (_, index) => 'CARD_NEEDLE line ' + String(index) + ' ' + 'z'.repeat(120))
    const text = 'LOD1级归档，id：L1-1\n原始步骤seq范围：0-0\n**用户**：\n' + lines.join('\n') + '\n---'
    const session = new FakeSession('card-grep', [userEvent(0, 'raw'), lodCardEvent(1, 1, [[0, 0]], text, { cardId: 'L1-1' })])
    session.setSurface([1], 1)
    const first = await executeRecall(session as any, { seq: '1', grep: 'card_needle' })
    expect(first.text).toContain('[ctxlod-card | level=lod1 | cardId=L1-1 | seq=1 | ownership=live]')
    expect(first.text).toContain('sourceSpans=[[0,0]] | parentFoldSeqs=[]')
    expect(first.text).toContain('CARD_NEEDLE line 0')
    expect(first.truncated).toBe(true)
    expect(first.nextOffset).toBeDefined()
    expect(first.text.length).toBeLessThanOrEqual(MAX_PAGE_CHARS)
    const second = await executeRecall(session as any, { seq: '1', grep: 'card_needle', offset: first.nextOffset })
    expect(second.nextOffset).toBeGreaterThan(first.nextOffset!)
    expect(second.text).not.toBe(first.text)
    expect(second.text.length).toBeLessThanOrEqual(MAX_PAGE_CHARS)
    expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, first)).toEqual([])
  })

  it('drills L3-1 → L2-1 → L1-2 → raw seqs with limit/nextSeq paging and structured metadata only', async () => {
    const raw0 = userEvent(0, 'ORIGINAL_ALPHA ' + 'alpha raw detail '.repeat(40))
    const raw1 = userEvent(1, 'ORIGINAL_BETA ' + 'beta raw detail '.repeat(40))
    const raw2 = userEvent(2, 'ORIGINAL_GAMMA ' + 'gamma raw detail '.repeat(40))
    const events = [
      raw0, raw1, raw2,
      lodCardEvent(3, 1, [[0, 0]], 'LOD1级归档，id：L1-1\n原始步骤seq范围：0-0\nORIGINAL_ALPHA', { cardId: 'L1-1' }),
      lodCardEvent(4, 1, [[1, 2]], 'LOD1级归档，id：L1-2\n原始步骤seq范围：1-2\nSUMMARY_BETA_GAMMA', { cardId: 'L1-2' }),
      lodCardEvent(5, 2, [[0, 2]], 'LOD2级归档，id：L2-1\n下级LOD1范围：L1-1 - L1-2，原始步骤seq范围：0-2\nLOD2_STORY', {
        cardId: 'L2-1', parentFoldSeqs: [3, 4], childCardIds: ['L1-1', 'L1-2'],
        descendantRanges: [{ level: 1, firstId: 'L1-1', lastId: 'L1-2' }],
      }),
      lodCardEvent(6, 3, [[0, 2]], 'LOD3级归档，id：L3-1\n下级LOD2范围：L2-1，下级LOD1范围：L1-1 - L1-2，原始步骤seq范围：0-2\nLOD3_STORY', {
        cardId: 'L3-1', parentFoldSeqs: [5], childCardIds: ['L2-1'],
        descendantRanges: [{ level: 2, firstId: 'L2-1', lastId: 'L2-1' }, { level: 1, firstId: 'L1-1', lastId: 'L1-2' }],
      }),
    ]
    // Give each fake fold its rawTokens (the helper only carries fixed defaults).
    const session = new FakeSession('card-drill-chain', events)
    session.setSurface([6], 1)
    const listed = await executeRecall(session as any, { list: true })
    expect(listed.archives).toEqual(expect.arrayContaining([
      expect.objectContaining({ id: 'L3-1', kind: 'committed', onScreen: true }),
      expect.objectContaining({ id: 'L2-1', kind: 'committed', onScreen: false }),
      expect.objectContaining({ id: 'L1-1', kind: 'committed', onScreen: false }),
      expect.objectContaining({ id: 'L1-2', kind: 'committed', onScreen: false }),
    ]))

    const atLod3 = await executeRecall(session as any, { seq: '6' })
    expect(atLod3.text).toContain('[ctxlod-card | level=lod3 | cardId=L3-1 | seq=6 | ownership=live]')
    expect(atLod3.text).toContain('parentFoldSeqs=[5] | childCardIds=["L2-1"]')

    // id=L3-1 returns its direct LOD2 child card verbatim, not raw events.
    const childrenOf3 = await executeRecall(session as any, { id: 'l3-1' })
    expect(childrenOf3.events.map(item => item.seq)).toEqual([5])
    expect(childrenOf3.text).toContain('[ctxlod-card | level=lod2 | cardId=L2-1 | seq=5 | ownership=folded-into(seq=6, level=lod3)]')
    expect(childrenOf3.text).toContain('LOD2级归档，id：L2-1')
    expect(childrenOf3.text).toContain('LOD2_STORY')
    expect(childrenOf3.text).toContain('id=L3-1 | level=3 | onScreen=true')
    expect(childrenOf3.text).not.toContain('ORIGINAL_ALPHA')
    expect(childrenOf3.images).toEqual([])

    // id=L2-1 returns both direct LOD1 child cards, with limit/nextSeq paging.
    const paged = await executeRecall(session as any, { id: 'L2-1', limit: 1 })
    expect(paged.events.map(item => item.seq)).toEqual([3])
    expect(paged.nextSeq).toBe(4)
    expect(paged.truncated).toBe(true)
    const childrenOf2 = await executeRecall(session as any, { id: 'L2-1' })
    expect(childrenOf2.events.map(item => item.seq)).toEqual([3, 4])
    expect(childrenOf2.text).toContain('id=L2-1 | level=2 | onScreen=false')
    expect(childrenOf2.text).toContain('LOD1级归档，id：L1-1')
    expect(childrenOf2.text).toContain('LOD1级归档，id：L1-2')
    expect(childrenOf2.text).not.toContain('ORIGINAL_GAMMA')

    // id=L1-2 returns the raw events covered by its sourceSpans, with real pairing info.
    const rawFromL1 = await executeRecall(session as any, { id: 'L1-2' })
    expect(rawFromL1.events.map(item => item.seq)).toEqual([1, 2])
    expect(rawFromL1.text).toContain('id=L1-2 | level=1 | onScreen=false')
    expect(rawFromL1.text).toContain('[seq=1 | user/message | folded(seq=6, level=lod3) | source=user]')
    expect(rawFromL1.text).toContain('ORIGINAL_BETA')
    expect(rawFromL1.text).toContain('[seq=2 | user/message | folded(seq=6, level=lod3) | source=user]')
    expect(rawFromL1.text).toContain('ORIGINAL_GAMMA')
    expect(rawFromL1.text).not.toContain('LOD1级归档，id：L1-2')
    const rawPage = await executeRecall(session as any, { id: 'L1-2', limit: 1 })
    expect(rawPage.events.map(item => item.seq)).toEqual([1])
    expect(rawPage.nextSeq).toBe(2)
    expect(rawPage.truncated).toBe(true)
    const rawSuffix = await executeRecall(session as any, { seq: String(rawPage.nextSeq) })
    expect(rawSuffix.text).toContain('ORIGINAL_GAMMA')

    const missing = await executeRecall(session as any, { id: 'L2-9' })
    expect(missing.code).toBe('not_found')
    expect(missing.message).toContain('L2-9')
    expect(missing.text).toContain('[not_found]')
    await expect(executeRecall(session as any, { id: 'L1-1', grep: 'ORIGINAL' })).rejects.toThrow(ToolArgsError)
  })

  it('resolves M-n media ids to the earliest raw image and returns a real image block', async () => {
    const events = [
      userEvent(0, [textBlock('first'), imageBlock('img-a', 'a.png')]),
      userEvent(1, [textBlock('second'), imageBlock('img-b', 'b.png')]),
      userEvent(2, [textBlock('duplicate'), imageBlock('img-a', 'a.png')]),
    ]
    const session = new FakeSession('media-direct', events)
    session.setSurface([0, 1, 2])
    const first = await executeRecall(session as any, { id: 'm-1' })
    expect(first.images).toHaveLength(1)
    expect(first.images[0]).toMatchObject({ seq: 0, attachmentId: 'sha256:img-a', mediaType: 'image/png', bytes: 128, width: 64, height: 48, name: 'a.png' })
    expect(first.text).toContain('media [M-1] seq=0 attachmentId="sha256:img-a" mime="image/png"')
    expect(first.text).toContain('[real image block attached below]')
    const blocks = renderRecallResult(first) as any[]
    expect(blocks[0]).toEqual({ type: 'text', text: first.text })
    expect(blocks[1]).toEqual({
      type: 'image',
      attachment: { attachmentId: 'sha256:img-a', mediaType: 'image/png', bytes: 128, width: 64, height: 48, name: 'a.png' },
    })
    expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, first)).toEqual([])
    const second = await executeRecall(session as any, { id: 'M-2' })
    expect(second.images[0]).toMatchObject({ seq: 1, attachmentId: 'sha256:img-b' })
    await expect(executeRecall(session as any, { id: 'M-9' })).rejects.toThrow(ToolArgsError)
    await expect(executeRecall(session as any, { id: 'M-1', query: 'x' })).rejects.toThrow(ToolArgsError)
  })
})

describe('ctx_recall query search', () => {
  function queryFixture(): FakeSession {
    const events = [
      userEvent(0, 'Alpha Needle first'),
      assistantEvent(1, 'second NEEDLE reply'),
      toolCallEvent(2, 'edit', { description: 'needle arg', file_path: 'a.ts' }, 'c1'),
      toolResultEvent(3, 'c1', 'plain output'),
      userEvent(4, 'another needle'),
      lodCardEvent(5, 1, [[0, 1]], 'LOD1级归档，id：L1-1\n原始步骤seq范围：0-1\n**用户**：\nsummary mentions needle too', { cardId: 'L1-1' }),
    ]
    const session = new FakeSession('query-search', events)
    session.setSurface([5, 2, 3, 4], 1)
    return session
  }

  it('searches the whole raw log case-insensitively, ranks prose/archive above tool-call echoes, and reports ownership', async () => {
    const session = queryFixture()
    const result = await executeRecall(session as any, { query: 'needle' })
    expect(result.events.map(item => item.seq)).toEqual([0, 4, 5, 1, 2])
    expect(result.truncated).toBe(false)
    expect(result.images).toEqual([])
    expect(result.text).toContain('[1] seq=0 | type=user/message | archive=L1-1 (lod1)')
    expect(result.text).toContain('[2] seq=4 | type=user/message')
    expect(result.text).toContain('[3] seq=5 | type=user/message')
    expect(result.text).toContain('[4] seq=1 | type=assistant/message | archive=L1-1 (lod1)')
    expect(result.text).toContain('[5] seq=2 | type=tool/call')
    expect(result.text).toContain('【Needle】')
    expect(result.text).toContain('【NEEDLE】')
    expect(result.text).toContain('【needle】')
    expect(result.text).toContain('mentions【needle】too')
    expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, result)).toEqual([])
  })

  it('defaults to body/tool arguments/results but excludes reasoning unless explicitly included', async () => {
    const session = new FakeSession('query-includes', [
      assistantEvent(0, [reasoningBlock('SECRET_NEEDLE_THOUGHT'), textBlock('visible body')]),
      userEvent(1, 'plain'),
    ])
    session.setSurface([0, 1])
    const defaultSearch = await executeRecall(session as any, { query: 'NEEDLE_THOUGHT' })
    expect(defaultSearch.text).toContain('[no matches for "NEEDLE_THOUGHT"')
    const explicit = await executeRecall(session as any, { query: 'needle_thought', include: ['reasoning'] })
    expect(explicit.events.map(item => item.seq)).toEqual([0])
    expect(explicit.text).toContain('【NEEDLE_THOUGHT】')

    const fixture = queryFixture()
    const textOnly = await executeRecall(fixture as any, { query: 'needle', include: ['text'] })
    expect(textOnly.events.map(item => item.seq)).toEqual([0, 4, 5, 1])
    expect(textOnly.text).not.toContain('seq=2 | type=tool/call')
  })

  it('restricts query to the raw coverage of an archive id and paginates hits with offset/nextOffset', async () => {
    const session = queryFixture()
    const scoped = await executeRecall(session as any, { id: 'L1-1', query: 'needle' })
    expect(scoped.events.map(item => item.seq)).toEqual([0, 1])
    expect(scoped.text).toContain('[1] seq=0 | type=user/message')
    expect(scoped.text).toContain('[2] seq=1 | type=assistant/message')
    expect(scoped.text).not.toContain('seq=2 |')
    expect(scoped.text).not.toContain('seq=4 |')

    const first = await executeRecall(session as any, { query: 'needle', limit: 1 })
    expect(first.text).toContain('[1] seq=0')
    expect(first.truncated).toBe(true)
    expect(first.nextOffset).toBe(1)
    expect(first.text).toContain('nextOffset=1')
    expect(first.text).toContain('ctx_recall(query="needle", offset=1, limit=1')
    expect(first.events.map(item => item.seq)).toEqual([0])
    const second = await executeRecall(session as any, { query: 'needle', limit: 1, offset: first.nextOffset })
    expect(second.text).toContain('[2] seq=4')
    expect(second.text).not.toContain('[1] seq=0')
    expect(second.events.map(item => item.seq)).toEqual([4])
    const scopedPage = await executeRecall(session as any, { id: 'L1-1', query: 'needle', limit: 1 })
    expect(scopedPage.text).toContain('ctx_recall(query="needle", id="L1-1", offset=1, limit=1')
  })

  it('rejects missing/conflicting selectors and overlong literal queries', async () => {
    const session = queryFixture()
    await expect(executeRecall(session as any, {})).rejects.toThrow(/provide one of seq, id, query, turn, file, tool, errorsOnly, or list=true/)
    await expect(executeRecall(session as any, { seq: '0', query: 'x' })).rejects.toThrow(/cannot be combined/)
    await expect(executeRecall(session as any, { seq: '0', id: 'L1-1' })).rejects.toThrow(/cannot be combined/)
    await expect(executeRecall(session as any, { query: 'x', grep: 'x' })).rejects.toThrow(/grep only applies to seq mode/)
    await expect(executeRecall(session as any, { turn: 1, grep: 'x' })).rejects.toThrow(/grep only applies to seq mode/)
    await expect(executeRecall(session as any, { query: 'x'.repeat(65) })).rejects.toThrow(/at most 64/)
    await expect(executeRecall(session as any, { query: '' })).rejects.toThrow(ToolArgsError)
    await expect(executeRecall(session as any, { id: 'Z-1' })).rejects.toThrow(/id must be an archive id/)
    const missingScoped = await executeRecall(session as any, { id: 'L2-1', query: 'needle' })
    expect(missingScoped.code).toBe('not_found')
    expect(missingScoped.message).toContain('L2-1')
  })
})

describe('ctx_recall background brick inventory and lookup', () => {
  function makeBrick(overrides: Partial<Lod1BrickRecord> = {}): Lod1BrickRecord {
    const text = [
      'LOD1级归档，id：未分配',
      '原始步骤seq范围：1-2',
      '',
      '**用户**：',
      'BACKGROUND_USER_BODY',
      '',
      '**助手回复**：',
      'BACKGROUND_ASSISTANT_BODY',
      '',
      '---',
    ].join('\n')
    const base: Lod1BrickRecord = {
      schemaVersion: 1,
      turnStartSeq: 0,
      turnEndSeq: 3,
      lastAssistantSeq: 2,
      nonBodyTokens: 90_000,
      cardTokens: estimateTokens(text),
      rawTokens: 100_000,
      needsTurnSummary: true,
      turnSummaryStatus: 'pending',
      contentHash: sha256Text(text),
      text,
      sourceSpans: [[1, 2]],
      configHash: 'cfg',
    }
    return { ...base, ...overrides }
  }

  function backgroundEvents(withSummary: boolean): any[] {
    const brick = makeBrick()
    const events: any[] = [
      event(0, 'turn/start', { turn: 1 }),
      userEvent(1, 'BACKGROUND_USER_BODY'),
      assistantEvent(2, 'BACKGROUND_ASSISTANT_BODY'),
      event(3, 'turn/end', { turn: 1, reason: { kind: 'completed' } }),
      event(4, LOD1_BRICK_RECORD_TYPE, brick, { ignorable: true }),
    ]
    if (withSummary) {
      const summaryMarkdown = '## 工作总览\nBACKGROUND_SUMMARY_MARKER'
      events.push(event(5, TURN_SUMMARY_RECORD_TYPE, {
        schemaVersion: 1,
        turnStartSeq: 0,
        turnEndSeq: 3,
        summaryMarkdown,
        contentHash: sha256Text(summaryMarkdown),
        selfSummaryTokens: estimateTokens(summaryMarkdown),
        nonBodyTokens: 90_000,
      }, { ignorable: true }))
    }
    return events
  }

  it('lists an uncommitted brick with real-time ready status and retrieves the merged effective LOD1', async () => {
    const session = new FakeSession('background-ready', backgroundEvents(true))
    const listed = await executeRecall(session as any, { list: true })
    expect(listed.archives).toHaveLength(1)
    expect(listed.archives![0]).toMatchObject({
      id: 'L1-1', kind: 'background', level: 1, committed: false, onScreen: false,
      turn: 1, seqStart: 1, seqEnd: 2, summaryStatus: 'ready',
    })
    expect(listed.text).toContain('id=L1-1')
    expect(listed.text).not.toContain('id=brick:0-3')
    expect(listed.text).toContain('summaryStatus=ready')
    expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, listed)).toEqual([])

    for (const args of [{ id: 'brick:0-3' }, { id: 'turn:1' }, { turn: 1 }]) {
      const got = await executeRecall(session as any, args)
      expect(got.text).toContain('id="L1-1"')
      expect(got.text).toContain('summaryStatus=ready')
      expect(got.text).toContain('**本轮工作复盘**：')
      expect(got.text).toContain('BACKGROUND_SUMMARY_MARKER')
      expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, got)).toEqual([])
    }
    const scoped = await executeRecall(session as any, { id: 'brick:0-3', query: 'BACKGROUND_USER_BODY' })
    expect(scoped.events[0]?.seq).toBe(1)
    expect(scoped.text).not.toContain('BACKGROUND_SUMMARY_MARKER')
    expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, scoped)).toEqual([])
  })

  it('returns a pending mechanical brick and structured not_committed/not_found outcomes', async () => {
    const session = new FakeSession('background-pending', backgroundEvents(false))
    const listed = await executeRecall(session as any, { list: true })
    expect(listed.archives![0]).toMatchObject({ id: 'L1-1', summaryStatus: 'pending' })
    const pending = await executeRecall(session as any, { id: 'brick:0-3' })
    expect(pending.text).toContain('summaryStatus=pending')
    expect(pending.text).toContain('BACKGROUND_ASSISTANT_BODY')
    expect(pending.text).not.toContain('**本轮工作复盘**：')

    const official = await executeRecall(session as any, { id: 'L1-1' })
    expect(official.code).toBeUndefined()
    expect(official.text).toContain('id="L1-1"')
    expect(official.text).toContain('summaryStatus=pending')
    expect(official.text).toContain('BACKGROUND_ASSISTANT_BODY')

    const missingBrick = await executeRecall(session as any, { id: 'brick:99-100' })
    expect(missingBrick.code).toBe('not_found')
    expect(missingBrick.events).toEqual([])
    const missingTurn = await executeRecall(session as any, { turn: 99 })
    expect(missingTurn.code).toBe('not_found')
    expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, official)).toEqual([])
    expect((await executeRecall(session as any, { id: 'L1-99' })).code).toBe('not_found')
  })

  it('reuses one turn-index context for an official-id background brick lookup', async () => {
    const session = new FakeSession('background-id-context', backgroundEvents(true))
    const buildContext = vi.spyOn(turnIndex, 'buildLod1CardIdContext')
    const idForTurn = vi.spyOn(turnIndex, 'lod1CardIdForTurn')
    try {
      const official = await executeRecall(session as any, { id: 'L1-1' })
      expect(official.code).toBeUndefined()
      expect(buildContext).toHaveBeenCalledTimes(1)
      expect(idForTurn).toHaveBeenCalled()
      const context = buildContext.mock.results[0]?.value
      expect(idForTurn.mock.calls.some(call => call[2] === context)).toBe(true)
    } finally {
      buildContext.mockRestore()
      idForTurn.mockRestore()
    }
  })

  it('lists an uncommitted L2 artifact under its permanent id and returns its effective text without committing it', async () => {
    const filler = 'persisted higher-level implementation detail '.repeat(500)
    const parents: Lod2Parent[] = [
      { seq: 1, level: 1, cardId: 'L1-1', text: 'LOD1级归档，id：L1-1\nPARENT_ONE\n' + filler, sourceSpans: [[1, 2]], rawTokens: 100 },
      { seq: 2, level: 1, cardId: 'L1-2', text: 'LOD1级归档，id：L1-2\nPARENT_TWO\n' + filler, sourceSpans: [[3, 4]], rawTokens: 100 },
    ]
    const parsed = parseLod2Output('## 刚性约定与约束\n无\n## 阶段总览与用户诉求\nBACKGROUND_L2_BODY\n## 分阶段推进脉络\n- 已合并。\n## 未决事项与遗留问题\n无')
    const rendered = renderLod2Artifact({ level: 2, parents, parsed, cardId: 'L2-1', id: 'l2-precommit-fixture' })
    const events = [
      event(0, 'turn/start', { turn: 1 }),
      foldEvent(1, 'ctxlod-lod1', [[1, 2]], parents[0]!.text, 'L1-1'),
      foldEvent(2, 'ctxlod-lod1', [[3, 4]], parents[1]!.text, 'L1-2'),
      event(3, ARTIFACT_RECORD_TYPE, rendered.record, { ignorable: true }),
    ]
    const session = new FakeSession('background-l2', events)
    session.setSurface([1, 2])
    const listed = await executeRecall(session as any, { list: true })
    expect(listed.archives).toContainEqual(expect.objectContaining({ id: 'L2-1', level: 2, kind: 'background', committed: false, onScreen: false }))
    expect(listed.text).toContain('id=L2-1')
    const got = await executeRecall(session as any, { id: 'L2-1' })
    expect(got.text).toContain('id="L2-1"')
    expect(got.text).toContain('onScreen=false')
    expect(got.text).toContain('BACKGROUND_L2_BODY')
    expect(got.code).toBeUndefined()
    expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, got)).toEqual([])
  })

  it('lists a committed archive instead of its absorbed background brick', async () => {
    const events = backgroundEvents(true)
    events.push(foldEvent(6, 'ctxlod-lod1', [[1, 2]], 'LOD1级归档，id：L1-1\n原始步骤seq范围：1-2\nCOMMITTED_BODY', 'L1-1'))
    const session = new FakeSession('background-committed', events)
    const listed = await executeRecall(session as any, { list: true })
    expect(listed.archives).toHaveLength(1)
    expect(listed.archives![0]).toMatchObject({ id: 'L1-1', kind: 'committed', committed: true, onScreen: true, summaryStatus: 'ready' })
    expect(listed.text).not.toContain('id=brick:0-3')
  })

  it('reads the session log only once for an id-scoped query recall', async () => {
    const session = new FakeSession('recall-single-read-query', [
      userEvent(0, 'raw source'),
      lodCardEvent(1, 1, [[0, 0]], 'LOD1级归档，id：L1-1\n原始步骤seq范围：0-0\nQUERY_NEEDLE_IN_CARD', { cardId: 'L1-1' }),
    ])
    session.setSurface([1], 1)
    const readSpy = vi.spyOn(session as any, 'readEvents')
    const result = await executeRecall(session as any, { id: 'L1-1', query: 'QUERY_NEEDLE_IN_CARD' })
    expect(result.text).toContain('QUERY_NEEDLE_IN_CARD')
    expect(readSpy.mock.calls.filter(args => args.length === 0)).toHaveLength(1)
  })

  it('returns only the current page of structured archives from list=true', async () => {
    const session = new FakeSession('recall-list-page-archives', [
      userEvent(0, 'raw alpha'),
      userEvent(1, 'raw beta'),
      userEvent(2, 'raw gamma'),
      lodCardEvent(3, 1, [[0, 0]], 'LOD1级归档，id：L1-1\nALPHA', { cardId: 'L1-1' }),
      lodCardEvent(4, 1, [[1, 1]], 'LOD1级归档，id：L1-2\nBETA', { cardId: 'L1-2' }),
      lodCardEvent(5, 1, [[2, 2]], 'LOD1级归档，id：L1-3\nGAMMA', { cardId: 'L1-3' }),
    ])
    session.setSurface([3, 4, 5], 5)
    const first = await executeRecall(session as any, { list: true, limit: 1 })
    expect(first.archives).toHaveLength(1)
    expect(first.archives![0]).toMatchObject({ id: 'L1-1' })
    expect(first.truncated).toBe(true)
    expect(first.nextOffset).toBeDefined()
    const second = await executeRecall(session as any, { list: true, limit: 1, offset: first.nextOffset })
    expect(second.archives).toHaveLength(1)
    expect(second.archives![0]).toMatchObject({ id: 'L1-2' })
  })

  it('sets truncated when only the trailing diagnostics suffix no longer fits', async () => {
    const session = sessionWith(1)
    const result = await executeRecall(session as any, { list: true, limit: 20 }, {
      diagnostics: () => ({
        calibrated: false,
        calibrationK: 1,
        lastCachedNodeSeq: null,
        restartGateActive: false,
        layerTokens: Array.from({ length: 4096 }, (_, index) => ({ level: index, tokens: index })),
      }),
    })
    expect(result.nextOffset).toBeUndefined()
    expect(result.truncated).toBe(true)
    expect(result.text.length).toBeLessThanOrEqual(MAX_PAGE_CHARS)
    expect(result.text).toContain('[ctxlod orchestration diagnostics]')
  })
})

describe('ctx_recall query denoise', () => {
  it('excludes system/tool descriptions and every historical ctx_recall call-tree echo, keeps one best hit per seq', async () => {
    const noisy = 'LOD1级归档'
    const events = [
      event(0, 'system/message', { message: { role: 'system', content: [textBlock(noisy + ' tool schema description')] } }),
      toolCallEvent(1, 'run_code', { description: 'Search archive', code: 'await tools.ctx_recall({ query: "' + noisy + '" })' }, 'root'),
      event(2, 'tool/ptc-dispatch-start', { rootCallId: 'root', parentCallId: 'root', subCallId: 'root:ptc:1', name: 'ctx_recall', arguments: { query: noisy } }),
      event(3, 'tool/ptc-dispatch', { rootCallId: 'root', parentCallId: 'root', subCallId: 'root:ptc:1', name: 'ctx_recall', isError: false, content: [textBlock('ctx_recall page ' + noisy)] }),
      toolResultEvent(4, 'root', 'outer echo ' + noisy + ' ctx_recall page'),
      userEvent(5, noisy + ' user prose ' + noisy),
      assistantEvent(6, 'assistant prose ' + noisy),
    ]
    const session = new FakeSession('query-denoise', events)
    const result = await executeRecall(session as any, { query: noisy })
    expect(result.events.map(item => item.seq)).toEqual([5, 6])
    expect(result.text).not.toContain('seq=0 |')
    expect(result.text).not.toContain('seq=1 |')
    expect(result.text).not.toContain('seq=2 |')
    expect(result.text).not.toContain('seq=3 |')
    expect(result.text).not.toContain('seq=4 |')
    expect(result.text.match(/^\[\d+\] seq=5 \|/gm)).toHaveLength(1)
    expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, result)).toEqual([])
  })
})

describe('ctx_recall v1.1 structured filters, ledger, and batch preview', () => {
  function filterEvents(): any[] {
    return [
      userEvent(0, 'Please inspect the project.'),
      toolCallEvent(1, 'read', { filePath: 'D:\\Repo\\SRC\\App.ts' }, 'r1'),
      toolResultEvent(2, 'r1', 'read C:\\Repo\\src\\app.ts ok'),
      toolCallEvent(3, 'shell', { command: 'cat src/other.ts' }, 'c2'),
      toolResultEvent(4, 'c2', 'exit code 2', { isError: true }),
      toolCallEvent(5, 'send_message', { text: 'sent' }, 'c3'),
      toolResultEvent(6, 'c3', 'delivered'),
      event(7, 'tool/ptc-dispatch-start', {
        rootCallId: 'outer', parentCallId: 'outer', subCallId: 'outer:ptc:1',
        name: 'skill', arguments: { filePath: 'src/app.ts' },
      }),
      event(8, 'tool/ptc-dispatch', {
        rootCallId: 'outer', parentCallId: 'outer', subCallId: 'outer:ptc:1',
        name: 'skill', isError: true, content: [textBlock('failed while reading src/app.ts')],
      }),
      toolCallEvent(9, 'ctx_recall', { filePath: 'src/app.ts', query: 'failed' }, 'noise'),
    ]
  }

  it('filters by normalized file path and combines file with tool and errorsOnly', async () => {
    const session = new FakeSession('recall-filters-file', filterEvents())
    const file = await executeRecall(session as any, { file: 'src/app.ts' })
    expect(new Set(file.events.map(item => item.seq))).toEqual(new Set([1, 2, 7, 8]))
    expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, file)).toEqual([])

    const combined = await executeRecall(session as any, { file: 'SRC\\APP.TS', tool: 'skill' })
    expect(new Set(combined.events.map(item => item.seq))).toEqual(new Set([7, 8]))
    expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, combined)).toEqual([])

    const erroredFile = await executeRecall(session as any, { file: 'src/app.ts', errorsOnly: true })
    expect(new Set(erroredFile.events.map(item => item.seq))).toEqual(new Set([7, 8]))
  })

  it('matches host tool calls/results and nested PTC dispatch names, excluding recall echoes', async () => {
    const session = new FakeSession('recall-filters-tool', filterEvents())
    const read = await executeRecall(session as any, { tool: 'read' })
    expect(new Set(read.events.map(item => item.seq))).toEqual(new Set([1, 2]))
    expect(read.text).not.toContain('seq=9 |')

    const skillWithQuery = await executeRecall(session as any, { tool: 'skill', query: 'failed' })
    expect(skillWithQuery.events.map(item => item.seq)).toEqual([8])
    expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, skillWithQuery)).toEqual([])
  })

  it('keeps only explicit failed calls/results for errorsOnly, including PTC errors', async () => {
    const session = new FakeSession('recall-filters-errors', filterEvents())
    const errors = await executeRecall(session as any, { errorsOnly: true })
    expect(new Set(errors.events.map(item => item.seq))).toEqual(new Set([3, 4, 7, 8]))
    expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, errors)).toEqual([])
    const noSkillErrors = await executeRecall(session as any, { errorsOnly: true, tool: 'read' })
    expect(noSkillErrors.events).toEqual([])
    await expect(executeRecall(session as any, { file: '   ' })).rejects.toThrow(/file must be/)
    await expect(executeRecall(session as any, { errorsOnly: 'yes' as any })).rejects.toThrow(/errorsOnly must be a boolean/)
    await expect(executeRecall(session as any, { seq: '0', file: 'src/app.ts' })).rejects.toThrow(/cannot be combined/)
  })

  it('does not classify false, zero, or an empty error object as an explicit failure', async () => {
    const session = new FakeSession('recall-errors-empty-values', [
      toolCallEvent(0, 'read', { filePath: 'src/a.ts' }, 'e0'),
      toolResultEvent(1, 'e0', 'ok zero'),
      toolCallEvent(2, 'read', { filePath: 'src/a.ts' }, 'e1'),
      toolResultEvent(3, 'e1', 'ok false'),
      toolCallEvent(4, 'read', { filePath: 'src/a.ts' }, 'e2'),
      toolResultEvent(5, 'e2', 'ok object'),
    ])
    const events = await session.readEvents() as any[]
    events[1].data.message.error = 0
    events[3].data.message.error = false
    events[5].data.message.error = {}
    const result = await executeRecall(session as any, { errorsOnly: true, tool: 'read' })
    expect(result.events).toEqual([])
    expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, result)).toEqual([])
  })

  it('keeps every active filter in a query continuation footer', async () => {
    const session = new FakeSession('recall-query-filter-footer', [
      toolCallEvent(0, 'read', { filePath: 'src/db.ts', note: 'timeout one' }, 'f1'),
      toolCallEvent(1, 'read', { filePath: 'src/db.ts', note: 'timeout two' }, 'f2'),
      toolCallEvent(2, 'read', { filePath: 'src/db.ts', note: 'timeout three' }, 'f3'),
    ])
    const result = await executeRecall(session as any, {
      query: 'timeout', file: 'src/db.ts', tool: 'read', limit: 2,
    })
    expect(result.truncated).toBe(true)
    expect(result.nextOffset).toBe(2)
    expect(result.text).toContain('ctx_recall(query="timeout", file="src/db.ts", tool="read", offset=2, limit=2, include=["text", "tool_call", "tool_result", "image"])')
    expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, result)).toEqual([])
  })

  it('returns session-level compression and live backend usage in list mode with schema validation', async () => {
    const session = new FakeSession('recall-list-ledger', [
      userEvent(0, 'alpha raw'),
      userEvent(1, 'beta raw'),
      lodCardEvent(2, 1, [[0, 0]], 'LOD1级归档，id：L1-1\nALPHA TOPIC', {
        cardId: 'L1-1', files: [{ seq: 0, path: 'src/alpha.ts' }], rawTokens: 100, cardTokens: 20,
      }),
      lodCardEvent(3, 1, [[1, 1]], 'LOD1级归档，id：L1-2\nBETA TOPIC', {
        cardId: 'L1-2', files: [{ seq: 1, path: 'src/beta.ts' }], rawTokens: 300, cardTokens: 30,
      }),
    ])
    session.setSurface([2], 3)
    const ledger = {
      turnSummary: { calls: 2, succeeded: 1, failed: 1, inputTokens: 1000, cacheReadTokens: 600, cacheWriteTokens: 50, outputTokens: 80, hotPrefixHits: 1, coldFallbacks: 0 },
      segmentSummary: { calls: 1, succeeded: 1, failed: 0, inputTokens: 400, cacheReadTokens: 200, cacheWriteTokens: 10, outputTokens: 40, hotPrefixHits: 1, coldFallbacks: 0 },
      lod2Plus: { calls: 1, succeeded: 0, failed: 1, inputTokens: 900, cacheReadTokens: 0, cacheWriteTokens: 100, outputTokens: 0, hotPrefixHits: 0, coldFallbacks: 1 },
      total: { calls: 4, succeeded: 2, failed: 2, inputTokens: 2300, cacheReadTokens: 800, cacheWriteTokens: 160, outputTokens: 120, hotPrefixHits: 2, coldFallbacks: 1 },
    }
    const result = await executeRecall(session as any, { list: true, limit: 1 }, { usageLedger: () => ledger })
    // Structured archives are page-only; the compression receipt counts only
    // formal cards that remain on the active surface (L1-2 is off-screen here).
    expect(result.archives).toHaveLength(1)
    expect(result.compression).toEqual({ archivedRawTokens: 100, surfaceCardTokens: 20, compressionRatio: 0.8 })
    expect(result.usageLedger).toEqual(ledger)
    expect(result.text).toContain('archivedRawTokens=100 | surfaceCardTokens=20 | compressionRatio=80.0%')
    expect(result.text).toContain('turn-summary: calls=2 | succeeded=1 | failed=1')
    expect(result.text).toContain('segment-summary: calls=1')
    expect(result.text).toContain('lod2+')
    expect(result.text).toContain('coldFallbacks=1')
    expect(result.archives?.[0]).toMatchObject({
      id: 'L1-1', rawTokens: 100, cardTokens: 20, topic: 'ALPHA TOPIC', topFiles: ['src/alpha.ts'],
    })
    expect(result.text).toContain('topic="ALPHA TOPIC"')
    expect(result.text).toContain('topFiles=src/alpha.ts')
    expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, result)).toEqual([])
  })

  it('does not double count historical L1 parents when an L2 card is the only active formal card', async () => {
    const session = new FakeSession('recall-compression-nested', [
      userEvent(0, 'raw one'), userEvent(1, 'raw two'),
      lodCardEvent(2, 1, [[0, 0]], 'LOD1级归档，id：L1-1\nONE', { cardId: 'L1-1', rawTokens: 50_000, cardTokens: 5_000 }),
      lodCardEvent(3, 1, [[1, 1]], 'LOD1级归档，id：L1-2\nTWO', { cardId: 'L1-2', rawTokens: 50_000, cardTokens: 5_000 }),
      lodCardEvent(4, 2, [[0, 1]], 'LOD2级归档，id：L2-1\n### 阶段总览\nLEVEL2', {
        cardId: 'L2-1', level: 2, childCardIds: ['L1-1', 'L1-2'], rawTokens: 100_000, cardTokens: 10_000,
      }),
    ])
    session.setSurface([4], 4)
    const result = await executeRecall(session as any, { list: true })
    expect(result.compression).toEqual({ archivedRawTokens: 100_000, surfaceCardTokens: 10_000, compressionRatio: 0.9 })
    expect(result.text).toContain('archivedRawTokens=100000 | surfaceCardTokens=10000 | compressionRatio=90.0%')
    expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, result)).toEqual([])
  })

  it('previews L1/L2 id ranges in order with topics, files, tokens and paging', async () => {
    const session = new FakeSession('recall-range-preview', [
      userEvent(0, 'raw alpha'),
      userEvent(1, 'raw beta'),
      userEvent(2, 'raw gamma'),
      lodCardEvent(3, 1, [[0, 0]], 'LOD1级归档，id：L1-1\n### 阶段总览\nFIRST_TOPIC\nmore', {
        cardId: 'L1-1', files: [{ seq: 0, path: 'src/a.ts' }], rawTokens: 100, cardTokens: 20,
      }),
      lodCardEvent(4, 1, [[1, 1]], 'LOD1级归档，id：L1-2\nSECOND_TOPIC', {
        cardId: 'L1-2', files: [{ seq: 1, path: 'src/b.ts' }], rawTokens: 100, cardTokens: 40,
      }),
      lodCardEvent(5, 1, [[2, 2]], 'LOD1级归档，id：L1-3\nTHIRD_TOPIC', {
        cardId: 'L1-3', files: [{ seq: 2, path: 'src/c.ts' }], rawTokens: 100, cardTokens: 50,
      }),
      lodCardEvent(6, 2, [[3, 4]], 'LOD2级归档，id：L2-1\n### 阶段总览与用户诉求\nLEVEL_TWO_TOPIC\nmore', {
        cardId: 'L2-1', level: 2, sourceSpans: [[0, 1]], childCardIds: ['L1-1', 'L1-2'],
        files: [{ seq: 4, path: 'src/l2.ts' }], rawTokens: 200, cardTokens: 25,
      }),
    ])
    session.setSurface([3, 4, 5, 6], 6)
    const l1 = await executeRecall(session as any, { id: 'L1-1..L1-3' })
    expect(l1.batch?.map(item => item.id)).toEqual(['L1-1', 'L1-2', 'L1-3'])
    expect(l1.batch?.map(item => item.topic)).toEqual(['FIRST_TOPIC', 'SECOND_TOPIC', 'THIRD_TOPIC'])
    expect(l1.text).toContain('ctx_recall batch preview L1-1..L1-3 (3 requested, 3 found)')
    expect(l1.text).toContain('files: src/a.ts')
    expect(l1.text).toContain('compression=80.0%')
    expect(l1.text.length).toBeLessThanOrEqual(MAX_PAGE_CHARS)
    expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, l1)).toEqual([])

    const l2 = await executeRecall(session as any, { id: 'L2-1..L2-2' })
    expect(l2.batch?.map(item => item.id)).toEqual(['L2-1'])
    expect(l2.batch?.[0]?.topic).toBe('LEVEL_TWO_TOPIC')
    expect(l2.batch?.[0]?.topFiles).toEqual(['src/l2.ts'])
    expect(l2.text).toContain('- id=L2-2 | not_found')
    expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, l2)).toEqual([])

    const paged = await executeRecall(session as any, { id: 'L1-1..L1-3', offset: 40 })
    expect(paged.text.length).toBeLessThanOrEqual(MAX_PAGE_CHARS)
    expect(paged.batch?.length).toBeGreaterThan(0)
    expect(paged.text).toContain('ctx_recall batch preview')
    expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, paged)).toEqual([])

    for (const bad of ['L1-1..L2-3', 'L1-3..L1-1', 'L1-1..L1-12', 'L1-1..L1-x', 'L1-0..L1-2']) {
      await expect(executeRecall(session as any, { id: bad })).rejects.toThrow(ToolArgsError)
    }
    const filteredRange = await executeRecall(session as any, { id: 'L1-1..L1-3', tool: 'ctx_recall' })
    expect(filteredRange.events).toEqual([])
  })

  it('keeps later found previews and their order when an earlier range member is missing', async () => {
    const session = new FakeSession('recall-range-missing-first', [
      userEvent(0, 'raw two'), userEvent(1, 'raw three'),
      lodCardEvent(2, 1, [[0, 0]], 'LOD1级归档，id：L1-2\nSECOND', { cardId: 'L1-2', rawTokens: 100, cardTokens: 20 }),
      lodCardEvent(3, 1, [[1, 1]], 'LOD1级归档，id：L1-3\nTHIRD', { cardId: 'L1-3', rawTokens: 100, cardTokens: 30 }),
    ])
    session.setSurface([2, 3], 3)
    const result = await executeRecall(session as any, { id: 'L1-1..L1-3' })
    expect(result.batch?.map(item => item.id)).toEqual(['L1-2', 'L1-3'])
    expect(result.batch?.map(item => item.topic)).toEqual(['SECOND', 'THIRD'])
    expect(result.text).toContain('- id=L1-1 | not_found')
    expect(result.text).toContain('3 requested, 2 found')
    expect(validateJsonSchemaValue(RECALL_OUTPUT_SCHEMA as any, result)).toEqual([])
  })
})
