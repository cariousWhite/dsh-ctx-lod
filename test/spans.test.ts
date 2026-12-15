import { describe, expect, it } from 'vitest'
import {
  eventsForSpans,
  normalizeSourceSpans,
  ownFoldSourceOf,
  planFoldSpan,
} from '../src/core/spans.js'
import {
  assistantEvent,
  event,
  foldEvent,
  toolCallEvent,
  toolResultEvent,
  userEvent,
} from './fixtures.js'

function tc(id: string, name = 'read'): any {
  return { type: 'tool-call', id, name, arguments: '{}' }
}

describe('spans: non-monotonic source intervals', () => {
  it('captures non-surface tool/call events between adjacent ordinary nodes', () => {
    const events = [
      event(0, 'system/message', { message: { content: [] } }),
      userEvent(1, 'task'),
      assistantEvent(2, [tc('c1', 'pwsh')]),
      toolCallEvent(3, 'pwsh', { command: 'echo hi' }, 'c1'),
      toolResultEvent(4, 'c1', 'hi'),
      assistantEvent(5, 'done'),
    ]
    const surfaceNodes = [0, 1, 2, 4, 5]
    const plan = planFoldSpan({ events: events as any, surfaceNodes }, 1, 4)
    expect(plan.sourceEventSeqs).toEqual([1, 2, 4, 5])
    expect(plan.sourceSpans).toEqual([[1, 5]])
    expect(eventsForSpans(events as any, plan.sourceSpans).map(e => e.seq)).toEqual([1, 2, 3, 4, 5])
  })

  it('expands own fold nodes via sourceSpans and scans the post-fold gap to the next ordinary node', () => {
    const events: any[] = []
    for (let seq = 0; seq <= 10; seq += 1) events.push(userEvent(seq, 'body ' + String(seq)))
    events[4] = toolCallEvent(4, 'pwsh', { command: 'echo gap' }, 'gap-call')
    events[5] = toolResultEvent(5, 'gap-call', 'gap result')
    events[10] = foldEvent(10, 'ctxlod-lod1', [[2, 3]], '<lod1>old</lod1>')
    // High seq 10 sits before low seq 5 in surface order (non-monotonic).
    const surfaceNodes = [0, 1, 10, 5, 6]
    const plan = planFoldSpan({ events, surfaceNodes }, 1, 3)
    expect(plan.sourceEventSeqs).toEqual([1, 10, 5])
    expect(plan.sourceSpans).toEqual([[1, 5]])
    expect(ownFoldSourceOf(events[10])?.kind).toBe('ctxlod-lod1')
  })

  it('keeps a foreign replace node opaque and never resurrects its shadowed seqs', () => {
    const events: any[] = []
    for (let seq = 0; seq <= 12; seq += 1) events.push(userEvent(seq, 'old ' + String(seq)))
    events[12] = userEvent(12, '<compacted-summary>foreign checkpoint</compacted-summary>', {
      source: { kind: 'compact-checkpoint', form: 'notice', summary: 'foreign checkpoint' },
      extra: { surfaceOp: { op: 'replace', startSeq: 2, endSeq: 4 }, sourceEventSeqs: [2, 3, 4] },
    })
    const surfaceNodes = [0, 1, 12, 5, 6]
    const plan = planFoldSpan({ events, surfaceNodes }, 1, 3)
    expect(plan.sourceEventSeqs).toEqual([1, 12, 5])
    expect(plan.sourceSpans).toEqual([[1, 1], [5, 5], [12, 12]])
    expect(plan.renderSpans).toEqual([[1, 1], [12, 12], [5, 5]])
    const included = eventsForSpans(events, plan.sourceSpans).map(e => Number(e.seq))
    expect(included).toEqual([1, 5, 12])
    expect(included).not.toContain(2)
    expect(included).not.toContain(3)
    expect(included).not.toContain(4)
  })

  it('normalizes spans by sorting and merging overlap/adjacency', () => {
    expect(normalizeSourceSpans([[5, 6], [1, 2], [3, 4], [2, 3], [8, 8]])).toEqual([[1, 6], [8, 8]])
  })

  it('keeps surface order for a foreign single-node tool/result rewrite and captures the raw tool/call gap', () => {
    const events: any[] = []
    for (let seq = 0; seq <= 50; seq += 1) events.push(userEvent(seq, 'old body ' + String(seq)))
    events[0] = userEvent(0, 'task')
    events[1] = assistantEvent(1, [tc('c1', 'pwsh')])
    events[2] = toolCallEvent(2, 'pwsh', { description: 'run', command: 'echo hi' }, 'c1')
    events[3] = toolResultEvent(3, 'c1', 'old result')
    events[4] = assistantEvent(4, 'final after result')
    events[50] = toolResultEvent(50, 'c1', 'rewritten result')
    Object.assign(events[50], {
      surfaceOp: { op: 'replace', startSeq: 3, endSeq: 3 },
      sourceEventSeqs: [3],
    })
    // Surface order is 0, 1, 50 (rewritten result), 4. Seq 50 is numerically high.
    const surfaceNodes = [0, 1, 50, 4]
    const plan = planFoldSpan({ events, surfaceNodes }, 1, 3)
    expect(plan.sourceEventSeqs).toEqual([1, 50, 4])
    expect(plan.sourceSpans).toEqual([[1, 2], [4, 4], [50, 50]])
    expect(plan.renderSpans).toEqual([[1, 1], [2, 2], [50, 50], [4, 4]])
    expect(plan.renderSpans.some(([start, end]) => start <= 3 && 3 <= end)).toBe(false)
  })

  it('does not endlessly expand for a known-callId tool/call with no result (or orphan result)', () => {
    const events: any[] = []
    for (let seq = 0; seq <= 6; seq += 1) events.push(userEvent(seq, 'body ' + String(seq)))
    events[2] = toolCallEvent(2, 'pwsh', { description: 'cancelled call' }, 'orphan-call-id')
    events[3] = event(3, 'turn/start', { turn: 9 })
    const surfaceNodes = [0, 1, 4, 5, 6]
    const calls = planFoldSpan({ events, surfaceNodes }, 1, 2)
    expect(calls.endIndex).toBe(2)
    expect(calls.sourceSpans).toEqual([[1, 4]])

    const events2: any[] = []
    for (let seq = 0; seq <= 5; seq += 1) events2.push(userEvent(seq, 'body ' + String(seq)))
    events2[3] = toolResultEvent(3, 'orphan-result-id', 'no call')
    const orphan = planFoldSpan({ events: events2, surfaceNodes: [0, 1, 2, 3, 4] }, 3, 3)
    expect(orphan.startIndex).toBe(3)
    expect(orphan.endIndex).toBe(3)
  })

  it('walks chained tool/result rewrites back to the original append node without scanning intermediate shadowed seqs', () => {
    const events: any[] = []
    for (let seq = 0; seq <= 50; seq += 1) events.push(userEvent(seq, 'old body ' + String(seq)))
    events[0] = userEvent(0, 'task')
    events[1] = assistantEvent(1, [tc('c1', 'pwsh')])
    events[2] = toolCallEvent(2, 'pwsh', { command: 'echo hi' }, 'c1')
    events[3] = toolResultEvent(3, 'c1', 'original result')
    events[4] = assistantEvent(4, 'final')
    events[20] = toolResultEvent(20, 'c1', 'first rewrite')
    Object.assign(events[20], { surfaceOp: { op: 'replace', startSeq: 3, endSeq: 3 }, sourceEventSeqs: [3] })
    events[50] = toolResultEvent(50, 'c1', 'second rewrite')
    Object.assign(events[50], { surfaceOp: { op: 'replace', startSeq: 20, endSeq: 20 }, sourceEventSeqs: [20] })
    const plan = planFoldSpan({ events, surfaceNodes: [0, 1, 50, 4] }, 1, 2)
    expect(plan.sourceEventSeqs).toEqual([1, 50])
    expect(plan.sourceSpans).toEqual([[1, 2], [50, 50]])
    expect(plan.renderSpans).toEqual([[1, 1], [2, 2], [50, 50]])
    const covered = plan.sourceSpans.flatMap(([start, end]) => Array.from({ length: end - start + 1 }, (_, i) => start + i))
    expect(covered).not.toContain(3)
    expect(covered.some(seq => seq >= 3 && seq <= 19)).toBe(false)
  })

  it('reports a clear missing-event error even when planning directly with an out-of-range surface node', () => {
    expect(() => planFoldSpan({ events: [], surfaceNodes: [99] }, 0, 0)).toThrow(/missing from the event log/)
  })

  it('does not pick a high-seq replace node as the fallback predecessor for a raw tool/call', () => {
    const events: any[] = []
    for (let seq = 0; seq <= 12; seq += 1) events.push(userEvent(seq, 'body ' + String(seq)))
    events[10] = foldEvent(10, 'ctxlod-lod1', [[1, 5]], '<lod1>old</lod1>')
    Object.assign(events[10], { surfaceOp: { op: 'replace', startSeq: 1, endSeq: 5 }, sourceEventSeqs: [1, 5] })
    // No assistant tool-call block here, forcing locate(raw tool/call seq, fallback).
    events[6] = assistantEvent(6, 'prep')
    events[11] = toolCallEvent(11, 'read', { file_path: 'a' }, 'late-call')
    events[12] = toolResultEvent(12, 'late-call', 'A')
    const surfaceNodes = [0, 10, 6, 12]
    const plan = planFoldSpan({ events, surfaceNodes }, 2, 2)
    // Units align assistant 6 with result 12; never treat high-seq fold node 10 as its anchor.
    expect(plan.startIndex).toBe(2)
    expect(plan.endIndex).toBe(3)
    expect(plan.sourceEventSeqs).toEqual([6, 12])
  })

  it('only recognizes this plugin source.kind as an own fold (strict identity)', () => {
    const foreign = userEvent(0, 'x', { source: { kind: 'compact-checkpoint', sourceSpans: [[0, 1]] } })
    const own = foldEvent(1, 'ctxlod-lod1', [[0, 0]])
    expect(ownFoldSourceOf(foreign as any)).toBeUndefined()
    expect(ownFoldSourceOf(own as any)?.kind).toBe('ctxlod-lod1')
  })
})

describe('spans: causal tool-call/result boundary alignment', () => {
  it('expands a start boundary backwards from a lone tool/result to include its callId-matched call', () => {
    const events = [
      userEvent(0, 'hi'),
      assistantEvent(1, [tc('call-1', 'pwsh')]),
      toolCallEvent(2, 'pwsh', { command: 'echo one' }, 'call-1'),
      toolResultEvent(3, 'call-1', 'one'),
      assistantEvent(4, 'final'),
    ]
    const surfaceNodes = [0, 1, 3, 4]
    const plan = planFoldSpan({ events: events as any, surfaceNodes }, 2, 2)
    expect(plan.startIndex).toBe(1)
    expect(plan.endIndex).toBe(2)
    expect(plan.sourceEventSeqs).toEqual([1, 3])
    expect(plan.sourceSpans).toEqual([[1, 3]])
  })

  it('expands an end boundary to include every result of a multi-tool assistant message', () => {
    const events = [
      userEvent(0, 'hi'),
      assistantEvent(1, [tc('a', 'read'), tc('b', 'grep')]),
      toolCallEvent(2, 'read', { file_path: 'a.txt' }, 'a'),
      toolResultEvent(3, 'a', 'A'),
      toolCallEvent(4, 'grep', { pattern: 'x', path: 'a.txt' }, 'b'),
      toolResultEvent(5, 'b', 'B'),
      assistantEvent(6, 'done'),
    ]
    const surfaceNodes = [0, 1, 3, 5, 6]
    const plan = planFoldSpan({ events: events as any, surfaceNodes }, 1, 1)
    expect(plan.startIndex).toBe(1)
    expect(plan.endIndex).toBe(3)
    expect(plan.sourceSpans).toEqual([[1, 5]])
    expect(plan.sourceEventSeqs).toEqual([1, 3, 5])
  })

  it('uses result callId fallback data.message.source.callId for pairing', () => {
    const events = [
      assistantEvent(0, [tc('fallback-id', 'read')]),
      toolCallEvent(1, 'read', { file_path: 'x' }, 'fallback-id'),
      toolResultEvent(2, 'fallback-id', 'X', { useSourceFallback: true }),
      assistantEvent(3, 'done'),
    ]
    const plan = planFoldSpan({ events: events as any, surfaceNodes: [0, 2, 3] }, 1, 1)
    expect(plan.startIndex).toBe(0)
    expect(plan.endIndex).toBe(1)
    expect(plan.sourceSpans).toEqual([[0, 2]])
  })

  it('falls back to raw call/result counts when callId is unavailable on a result', () => {
    const events = [
      userEvent(0, 'hi'),
      assistantEvent(1, [tc('lost-id', 'pwsh')]),
      toolCallEvent(2, 'pwsh', { command: 'echo hi' }, 'other-id'),
      toolResultEvent(3, 'ignored', 'hi'),
      assistantEvent(4, 'done'),
    ]
    // Make the result carry no usable id at all.
    delete (events[3] as any).data.message.toolCallId
    events[3].data.message.source.callId = undefined
    delete (events[2] as any).data.callId
    const plan = planFoldSpan({ events: events as any, surfaceNodes: [0, 1, 3, 4] }, 2, 2)
    expect(plan.startIndex).toBe(1)
    expect(plan.endIndex).toBe(2)
    expect(plan.sourceSpans).toEqual([[1, 3]])
  })
})
