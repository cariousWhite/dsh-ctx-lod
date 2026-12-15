import { describe, expect, it } from 'vitest'
import { ToolArgsError, validateJsonSchemaValue } from '@deepseek-ai/dsh-tools'
import {
  MAX_PAGE_CHARS,
  createRecallTool,
  executeRecall,
  parseSeqSpec,
  renderRecallResult,
} from '../src/host/index.js'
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
} from './fixtures.js'

function sessionWith(count: number, fill = 'filler'): FakeSession {
  const events = Array.from({ length: count }, (_, seq) => userEvent(seq, fill + ' ' + String(seq)))
  return new FakeSession('s-' + String(count), events)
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
    expect(first.folded).toEqual({ seq: 6, level: 'lod1' })

    session.resetReads()
    session.setSurface([6, 3, 4, 5], 2)
    const second = await executeRecall(session as any, { seq: '0' })
    expect(second.folded).toEqual({ seq: 6, level: 'lod1' })
    expect(session.readCalls).toEqual([[0, 1]])

    session.resetReads()
    session.setSurface([7, 5, 6], 3)
    const third = await executeRecall(session as any, { seq: '2' })
    expect(third.folded).toEqual({ seq: 7, level: 'lod2' })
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
    expect(folded.folded).toEqual({ seq: 10, level: 'lod1' })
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
