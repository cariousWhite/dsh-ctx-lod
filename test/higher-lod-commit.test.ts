import { createHash } from 'node:crypto'
import { describe, expect, it } from 'vitest'
import { commitHigherLodFold, commitLod1Fold, FoldConflictError } from '../src/host/commit.js'
import { executeRecall } from '../src/host/recall.js'
import { normalizeSourceSpans, planFoldSpan, type Span } from '../src/core/spans.js'
import type { LodArtifact } from '../src/types.js'
import {
  appendAssistantMessage,
  appendUserMessage,
  createRealSession,
  restoreRealSession,
  type AnyRecord,
} from './fixtures.js'

function sha256(value: unknown): string {
  return createHash('sha256').update(JSON.stringify(value), 'utf8').digest('hex')
}

function appendTurn(session: ReturnType<typeof createRealSession>['session'], turn: number, text: string): void {
  session.append('turn/start', { turn })
  appendUserMessage(session, 'user ' + text)
  appendAssistantMessage(session, 'assistant ' + text)
  session.append('turn/end', { turn, reason: { kind: 'completed' } })
}

function artifact(
  id: string,
  level: number,
  parents: readonly number[],
  cardTokens: number,
  spans: readonly Span[],
  text?: string,
): LodArtifact {
  const cardIds: Record<string, string> = { 'summary-a': 'L2-1', 'l2-a': 'L2-1', 'l2-b': 'L2-2', l3: 'L3-1', l4: 'L4-1' }
  const cardId = cardIds[id] ?? ('L' + String(level) + '-1')
  return {
    id,
    level,
    cardId,
    text: text ?? ('LOD' + String(level) + '级归档，id：' + cardId + '\n原始步骤seq范围：0-0\n' + '历史摘要正文'),
    cardTokens,
    sourceSpans: spans,
    parentFoldSeqs: parents,
    mediaRefs: [],
    skills: [],
    files: [],
    directives: [],
    summary: '历史摘要正文',
  }
}

function union(...groups: readonly (readonly Span[])[]): Span[] {
  return normalizeSourceSpans(groups.flatMap(group => group))
}

async function foldTwoTurns(id: string): Promise<{
  session: ReturnType<typeof createRealSession>['session']
  data: AnyRecord
  first: Awaited<ReturnType<typeof commitLod1Fold>>
  second: Awaited<ReturnType<typeof commitLod1Fold>>
}> {
  const { session, data } = createRealSession(id)
  appendTurn(session, 1, 'one '.repeat(40))
  appendTurn(session, 2, 'two '.repeat(40))
  const first = await commitLod1Fold({ session, startIndex: 0, endIndex: 1, configHash: 'cfg-old' })
  const second = await commitLod1Fold({ session, startIndex: 1, endIndex: 2, configHash: 'cfg-old' })
  expect(session.surface.nodes.map(Number)).toEqual([Number(first.seq), Number(second.seq)])
  return { session, data, first, second }
}

describe('commitHigherLodFold (generic recursive artifacts)', () => {
  it('atomically promotes frozen LOD1 folds to a verbatim LOD2 brick and survives restore', async () => {
    const { session, data, first, second } = await foldTwoTurns('higher-lod2')
    const spans = union(first.source.sourceSpans, second.source.sourceSpans)
    const text = 'LOD2级归档，id：L2-1\n原始步骤seq范围：0-0\n历史摘要正文'
    const brick = artifact('summary-a', 2, [Number(first.seq), Number(second.seq)], 33, spans, text)
    const before = await session.readEvents()
    const committed = await commitHigherLodFold({
      session,
      startIndex: 0,
      endIndex: 1,
      configHash: 'cfg-new',
      artifact: brick,
    })

    expect(committed.seq).toBe(Number(session.seq) - 1)
    expect(committed.text).toBe(text)
    expect(committed.source).toMatchObject({
      kind: 'ctxlod-lod2',
      form: 'notice',
      configHash: 'cfg-new',
      parentFoldSeqs: [Number(first.seq), Number(second.seq)],
      cardTokens: 33,
      rawTokens: first.source.rawTokens + second.source.rawTokens,
      nodeCount: 2,
      cardId: 'L2-1',
      level: 2,
      mediaRefs: [],
      skills: [],
      files: [],
      directives: [],
      summary: expect.stringMatching(/^L2-1 · 覆盖 /),
      modelSummary: '历史摘要正文',
    })
    expect(committed.source.sourceSpans).toEqual(spans)
    expect(committed.plan.sourceEventSeqs).toEqual([Number(first.seq), Number(second.seq)])
    expect(session.surface.nodes.map(Number)).toEqual([Number(committed.seq)])

    const after = await session.readEvents()
    const raw: any = after[Number(committed.seq)]
    expect(raw.surfaceOp).toEqual({
      op: 'replace',
      startSeq: first.seq,
      endSeq: second.seq,
    })
    expect(raw.sourceEventSeqs).toEqual([Number(first.seq), Number(second.seq)])
    expect(raw.data.source.kind).toBe('ctxlod-lod2')
    expect(raw.data.content).toEqual([{ type: 'text', text }])
    // The raw append-only history is untouched; only one new event appeared.
    expect(after.slice(0, before.length).map(event => event.seq)).toEqual(before.map(event => event.seq))
    expect(after).toHaveLength(before.length + 1)

    const derived = session.deriveMessages()
    expect(derived).toHaveLength(1)
    expect((derived[0] as any).content).toEqual([{ type: 'text', text }])
    expect((derived[0] as any).source.kind).toBe('ctxlod-lod2')

    const hash = sha256(session.deriveMessages())
    const restored = restoreRealSession('higher-lod2', data.events)
    expect(sha256(restored.session.deriveMessages())).toBe(hash)
    expect(restored.session.surface.nodes.map(Number)).toEqual([Number(committed.seq)])
    expect((restored.session.deriveMessages()[0] as any).source.kind).toBe('ctxlod-lod2')

    const originalSeq = Number(first.source.coveredMinSeq)
    const recalled = await executeRecall(restored.session, { seq: String(originalSeq) })
    expect(recalled.status).toBe('folded')
    expect(recalled.folded).toEqual({ seq: Number(committed.seq), level: 'lod2', cardId: 'L2-1' })
    expect(recalled.text).toContain('user one')
  })

  it('rejects mismatched coverage, parent seqs, level, or unfrozen targets without appending', async () => {
    const { session, first, second } = await foldTwoTurns('higher-reject')
    const spans = union(first.source.sourceSpans, second.source.sourceSpans)
    const before = await session.readEvents()
    const parents = [Number(first.seq), Number(second.seq)]

    await expect(commitHigherLodFold({
      session,
      startIndex: 0,
      endIndex: 1,
      configHash: 'cfg',
      artifact: artifact('bad-coverage', 2, parents, 20, [[0, 0]]),
    })).rejects.toBeInstanceOf(FoldConflictError)
    await expect(commitHigherLodFold({
      session,
      startIndex: 0,
      endIndex: 1,
      configHash: 'cfg',
      artifact: artifact('bad-parents', 2, [parents[0] as number], 20, spans),
    })).rejects.toBeInstanceOf(FoldConflictError)
    await expect(commitHigherLodFold({
      session,
      startIndex: 0,
      endIndex: 1,
      configHash: 'cfg',
      artifact: artifact('bad-level', 3, parents, 20, spans),
    })).rejects.toBeInstanceOf(FoldConflictError)
    await expect(commitHigherLodFold({
      session,
      startIndex: 0,
      endIndex: 0,
      configHash: 'cfg',
      artifact: artifact('empty-text', 2, [parents[0] as number], 20, first.source.sourceSpans, ''),
    })).rejects.toBeInstanceOf(FoldConflictError)
    await expect(commitHigherLodFold({
      session,
      startIndex: 0,
      endIndex: 1,
      configHash: 'cfg',
      artifact: { ...artifact('bad-spans-type', 2, parents, 20, spans), sourceSpans: null as any },
    })).rejects.toBeInstanceOf(FoldConflictError)

    expect(session.seq).toBe(before.length)
    expect(await session.readEvents()).toHaveLength(before.length)
    expect(session.surface.nodes.map(Number)).toEqual(parents)
  })

  it('rejects raw or foreign surface nodes as higher-LOD parents', async () => {
    const { session } = createRealSession('higher-raw-reject')
    appendTurn(session, 1, 'plain')
    const before = session.seq
    const rawSeq = Number(session.surface.nodes[0])
    await expect(commitHigherLodFold({
      session,
      startIndex: 0,
      endIndex: 1,
      configHash: 'cfg',
      artifact: artifact('raw-parent', 2, [rawSeq], 20, [[rawSeq, rawSeq + 1]]),
    })).rejects.toBeInstanceOf(FoldConflictError)
    expect(session.seq).toBe(before)
  })

  it('recurses to level 3 and level 4 artifacts while preserving raw provenance', async () => {
    const { session } = createRealSession('higher-lod3')
    for (let turn = 1; turn <= 4; turn += 1) appendTurn(session, turn, 'turn' + String(turn) + ' '.repeat(40))
    const folds = []
    folds.push(await commitLod1Fold({ session, startIndex: 0, endIndex: 1, configHash: 'cfg' }))
    folds.push(await commitLod1Fold({ session, startIndex: 1, endIndex: 2, configHash: 'cfg' }))
    folds.push(await commitLod1Fold({ session, startIndex: 2, endIndex: 3, configHash: 'cfg' }))
    folds.push(await commitLod1Fold({ session, startIndex: 3, endIndex: 4, configHash: 'cfg' }))
    expect(session.surface.nodes).toHaveLength(4)

    const lod2a = artifact(
      'l2-a', 2, [Number(folds[0]!.seq), Number(folds[1]!.seq)], 30,
      union(folds[0]!.source.sourceSpans, folds[1]!.source.sourceSpans),
    )
    const first2 = await commitHigherLodFold({ session, startIndex: 0, endIndex: 1, configHash: 'cfg', artifact: lod2a })
    const lod2b = artifact(
      'l2-b', 2, [Number(folds[2]!.seq), Number(folds[3]!.seq)], 30,
      union(folds[2]!.source.sourceSpans, folds[3]!.source.sourceSpans),
    )
    const second2 = await commitHigherLodFold({ session, startIndex: 1, endIndex: 2, configHash: 'cfg', artifact: lod2b })
    expect(session.surface.nodes.map(Number)).toEqual([Number(first2.seq), Number(second2.seq)])

    const lod3 = artifact(
      'l3', 3, [Number(first2.seq), Number(second2.seq)], 18,
      union(first2.source.sourceSpans, second2.source.sourceSpans),
      'LOD3级归档，id：L3-1\n原始步骤seq范围：0-0\nRECURSIVE SUMMARY',
    )
    const third = await commitHigherLodFold({ session, startIndex: 0, endIndex: 1, configHash: 'cfg', artifact: lod3 })
    expect(third.source).toMatchObject({
      kind: 'ctxlod-lod3',
      parentFoldSeqs: [Number(first2.seq), Number(second2.seq)],
      rawTokens: folds.reduce((sum, fold) => sum + fold.source.rawTokens, 0),
      cardTokens: 18,
      nodeCount: 2,
    })
    expect(session.surface.nodes.map(Number)).toEqual([Number(third.seq)])

    const recalled = await executeRecall(session, { seq: String(folds[0]!.source.coveredMinSeq) })
    expect(recalled.folded).toEqual({ seq: Number(third.seq), level: 'lod3', cardId: 'L3-1' })

    const lod4 = artifact(
      'l4', 4, [Number(third.seq)], 9,
      third.source.sourceSpans,
      'LOD4级归档，id：L4-1\n原始步骤seq范围：0-0\nRECURSIVE SUMMARY 2',
    )
    const fourth = await commitHigherLodFold({ session, startIndex: 0, endIndex: 0, configHash: 'cfg', artifact: lod4 })
    expect(fourth.source.kind).toBe('ctxlod-lod4')
    expect((session.deriveMessages()[0] as any).content).toEqual([{ type: 'text', text: lod4.text }])
    const again = await executeRecall(session, { seq: String(folds[0]!.source.coveredMinSeq) })
    expect(again.folded).toEqual({ seq: Number(fourth.seq), level: 'lod4', cardId: 'L4-1' })
  })

  it('rejects an interim ctxlod-segment parent even when it carries the legacy lod1 stage marker', async () => {
    const { session } = createRealSession('higher-lod-reject-interim-parent')
    appendTurn(session, 1, 'interim source')
    const events = await session.readEvents()
    const plan = planFoldSpan({
      events,
      surfaceNodes: [...session.surface.nodes].map(Number),
    }, 0, session.surface.nodes.length - 1)
    const seg = await commitLod1Fold({
      session, startIndex: 0, endIndex: session.surface.nodes.length - 1, configHash: 'cfg',
      prebuilt: {
        text: 'LOD1级临时段归档，id：S1-1\nINTERIM_BODY',
        rawTokens: 100,
        sourceSpans: plan.sourceSpans,
        segmentId: 'S1-1',
      },
    })
    expect(seg.source.kind).toBe('ctxlod-segment')
    expect(seg.source.stage).toBe('in-turn-segment')
    const artifact = {
      id: 'l2-over-interim',
      level: 2,
      cardId: 'L2-1',
      text: 'LOD2级归档，id：L2-1\nINTERIM_SUMMARY',
      cardTokens: 30,
      sourceSpans: seg.source.sourceSpans,
      parentFoldSeqs: [Number(seg.seq)],
      mediaRefs: [], skills: [], files: [], directives: [], summary: 'INTERIM_SUMMARY',
    }
    await expect(commitHigherLodFold({
      session, startIndex: 0, endIndex: 0, configHash: 'cfg', artifact,
    })).rejects.toThrow(FoldConflictError)
    expect(session.surface.nodes.map(Number)).toEqual([Number(seg.seq)])
  })
})
