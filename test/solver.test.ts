import { describe, expect, it } from 'vitest'
import {
  solve,
  type Lod1Measurement,
  type SolverBlock,
  type SolverInput,
  type SolverRules,
} from '../src/core/solver.js'
import { normalizeSourceSpans, type Span } from '../src/core/spans.js'
import type { LodArtifact } from '../src/types.js'

interface BlockSpec {
  kind: 'raw-turn' | 'artifact' | 'opaque'
  level?: number
  tokens: number
  nodes?: number
  foldSeq?: number
  protected?: boolean
  zoomHeat?: number
  spans?: Span[]
}

function makeBlocks(specs: readonly BlockSpec[]): SolverBlock[] {
  let surfaceIndex = 0
  let sourceSeq = 0
  return specs.map((spec, index) => {
    const nodes = spec.nodes ?? 1
    const startIndex = surfaceIndex
    const endIndex = surfaceIndex + nodes - 1
    surfaceIndex += nodes
    const spans = spec.spans ?? (() => {
      const span: Span = [sourceSeq, sourceSeq + nodes - 1]
      sourceSeq += nodes + 2
      return [span]
    })()
    return {
      id: spec.kind + ':' + String(index),
      startIndex,
      endIndex,
      kind: spec.kind,
      level: spec.level ?? (spec.kind === 'artifact' ? 1 : 0),
      currentTokens: spec.tokens,
      rawTokens: spec.tokens,
      sourceSpans: normalizeSourceSpans(spans),
      protected: spec.protected ?? false,
      zoomHeat: spec.zoomHeat ?? 0,
      ...(spec.foldSeq === undefined ? {} : { foldSeq: spec.foldSeq }),
    }
  })
}

function nodeTokensFor(blocks: readonly SolverBlock[], count?: number): number[] {
  const length = count ?? (blocks[blocks.length - 1]?.endIndex ?? -1) + 1
  const tokens = new Array<number>(length).fill(0)
  for (const block of blocks) tokens[block.startIndex] = block.currentTokens
  return tokens
}

function unionSpans(blocks: readonly SolverBlock[], start: number, end: number): Span[] {
  return normalizeSourceSpans(blocks.slice(start, end + 1).flatMap(block => block.sourceSpans))
}

function artifact(
  id: string,
  level: number,
  parents: readonly number[],
  cardTokens: number,
  spans: readonly Span[],
): LodArtifact {
  return {
    id,
    level,
    text: '<lod' + String(level) + '>' + id + '</lod' + String(level) + '>',
    cardTokens,
    sourceSpans: spans,
    parentFoldSeqs: parents,
  }
}

const RULES: SolverRules = {
  hwmRatio: 0.5,
  breathingTargetRatio: 0.9,
  prebakeRatio: 0.6,
  brickTargetTokens: 100,
}

function run(
  blocks: SolverBlock[],
  overrides: Partial<SolverInput> & { measure?: (start: number, end: number) => Lod1Measurement } = {},
): ReturnType<typeof solve> {
  const { measure, ...rest } = overrides
  return solve({
    sessionId: 'solver-test',
    mode: 'default',
    blocks,
    nodeTokens: nodeTokensFor(blocks),
    baseTokens: 0,
    contextWindow: 1000,
    lastCachedIdx: null,
    availableArtifacts: [],
    measureLod1: measure ?? ((start, end) => ({
      cardTokens: Math.max(1, Math.floor((end - start + 1) * 10)),
      rawTokens: 10,
    })),
    rules: RULES,
    ...rest,
  })
}

describe('recursive MVP solver', () => {
  it('does nothing below HWM even when raw material is foldable', () => {
    const blocks = makeBlocks([{ kind: 'raw-turn', tokens: 400 }])
    let measured = false
    const decision = run(blocks, {
      measure: () => { measured = true; return { cardTokens: 20, rawTokens: 400 } },
    })
    expect(decision.actions).toEqual([])
    expect(decision.action).toBeUndefined()
    expect(measured).toBe(false)
    expect(decision.telemetry.totalTokens).toBe(400)
    expect(decision.telemetry.hwmTokens).toBe(500)
  })

  it('folds the remaining raw run into one LOD1 card at HWM', () => {
    const blocks = makeBlocks([
      { kind: 'raw-turn', tokens: 400 },
      { kind: 'raw-turn', tokens: 400 },
    ])
    const decision = run(blocks, {
      measure: (start, end) => {
        expect([start, end]).toEqual([0, 1])
        return { cardTokens: 50, rawTokens: 800 }
      },
    })
    expect(decision.actions).toHaveLength(1)
    expect(decision.action).toMatchObject({
      kind: 'fold-raw-to-lod1',
      startIndex: 0,
      endIndex: 1,
      targetLevel: 1,
      replacementTokens: 50,
      recomputedHotTokens: 0,
    })
    expect(decision.recomputedHotTokens).toBe(0)
  })

  it('never touches an older frozen LOD1 while folding newly accumulated raw turns', () => {
    const blocks = makeBlocks([
      { kind: 'artifact', level: 1, tokens: 120, foldSeq: 10 },
      { kind: 'raw-turn', tokens: 350 },
      { kind: 'raw-turn', tokens: 330 },
    ])
    const decision = run(blocks, {
      measure: (start, end) => {
        expect([start, end]).toEqual([1, 2])
        return { cardTokens: 80, rawTokens: 680 }
      },
    })
    expect(decision.actions).toHaveLength(1)
    expect(decision.action).toMatchObject({ kind: 'fold-raw-to-lod1', startIndex: 1, endIndex: 2 })
  })

  it('prefers a ready LOD1 promotion over a tiny raw fold but falls back when no brick is ready', () => {
    const specs: BlockSpec[] = [
      { kind: 'artifact', level: 1, tokens: 50, foldSeq: 10 },
      { kind: 'raw-turn', tokens: 550 },
    ]
    let blocks = makeBlocks(specs)
    const noBrick = run(blocks, {
      measure: () => ({ cardTokens: 500, rawTokens: 550 }),
    })
    expect(noBrick.actions).toHaveLength(1)
    expect(noBrick.action).toMatchObject({
      kind: 'fold-raw-to-lod1',
      startIndex: 1,
      endIndex: 1,
      replacementTokens: 500,
    })
    expect(noBrick.prebakeRequests).toEqual([
      expect.objectContaining({
        targetLevel: 2,
        parentFoldSeqs: [10],
        windowTokens: 50,
        reason: 'pressure',
      }),
    ])

    blocks = makeBlocks(specs)
    const withBrick = run(blocks, {
      availableArtifacts: [artifact('brick-10', 2, [10], 20, unionSpans(blocks, 0, 0))],
      measure: () => ({ cardTokens: 500, rawTokens: 550 }),
    })
    expect(withBrick.actions).toHaveLength(1)
    expect(withBrick.action).toMatchObject({
      kind: 'promote-artifact',
      targetLevel: 2,
      startIndex: 0,
      endIndex: 0,
      replacementTokens: 20,
      parentFoldSeqs: [10],
    })
    expect(withBrick.action?.artifact?.id).toBe('brick-10')
  })

  it('does not starve L1->L2 work behind an isolated leftmost LOD2 brick', () => {
    const blocks = makeBlocks([
      { kind: 'artifact', level: 2, tokens: 80, foldSeq: 20 },
      { kind: 'artifact', level: 1, tokens: 300, foldSeq: 21 },
      { kind: 'artifact', level: 1, tokens: 300, foldSeq: 22 },
    ])
    const decision = run(blocks, {
      availableArtifacts: [artifact('l2-queue', 2, [21, 22], 50, unionSpans(blocks, 1, 2))],
    })
    expect(decision.actions).toHaveLength(1)
    expect(decision.action).toMatchObject({
      kind: 'promote-artifact',
      targetLevel: 2,
      startIndex: 1,
      endIndex: 2,
      parentFoldSeqs: [21, 22],
    })
    expect(decision.actions.some(action => action.targetLevel === 3)).toBe(false)
  })

  it('chooses a profitable shorter brick when a larger same-start brick is negative benefit', () => {
    const blocks = makeBlocks([
      { kind: 'artifact', level: 1, tokens: 150, foldSeq: 10 },
      { kind: 'artifact', level: 1, tokens: 150, foldSeq: 11 },
      { kind: 'raw-turn', tokens: 300, protected: true },
    ])
    const decision = run(blocks, {
      baseTokens: 200,
      availableArtifacts: [
        artifact('too-big', 2, [10, 11], 400, unionSpans(blocks, 0, 1)),
        artifact('profitable', 2, [10], 20, unionSpans(blocks, 0, 0)),
      ],
    })
    expect(decision.actions.map(action => action.artifact?.id)).toEqual(['profitable'])
  })

  it('computes pre-bake pressure after planned actions so a fold below threshold avoids partial requests', () => {
    const blocks = makeBlocks([
      { kind: 'artifact', level: 1, tokens: 50, foldSeq: 10 },
      { kind: 'raw-turn', tokens: 550 },
    ])
    const decision = run(blocks, {
      measure: () => ({ cardTokens: 100, rawTokens: 550 }),
    })
    expect(decision.action).toMatchObject({ kind: 'fold-raw-to-lod1', startIndex: 1, endIndex: 1 })
    expect(decision.prebakeRequests).toEqual([])
  })

  it('rejects a negative-benefit LOD1 card', () => {
    const blocks = makeBlocks([{ kind: 'raw-turn', tokens: 300 }])
    const decision = run(blocks, {
      measure: () => ({ cardTokens: 301, rawTokens: 300 }),
    })
    expect(decision.actions).toEqual([])
  })

  it('consumes every ready brick covering the continuous same-level prefix', () => {
    const blocks = makeBlocks([
      { kind: 'artifact', level: 1, tokens: 150, foldSeq: 10 },
      { kind: 'artifact', level: 1, tokens: 150, foldSeq: 11 },
      { kind: 'artifact', level: 1, tokens: 150, foldSeq: 12 },
      { kind: 'artifact', level: 1, tokens: 150, foldSeq: 13, protected: true },
    ])
    const decision = run(blocks, {
      baseTokens: 200,
      availableArtifacts: [
        artifact('a-first', 2, [10], 20, unionSpans(blocks, 0, 0)),
        artifact('a-rest', 2, [11, 12], 30, unionSpans(blocks, 1, 2)),
        artifact('a-protected', 2, [13], 10, unionSpans(blocks, 3, 3)),
      ],
    })
    expect(decision.actions.map(action => action.artifact?.id)).toEqual(['a-first', 'a-rest'])
    expect(decision.actions.map(action => [action.startIndex, action.endIndex])).toEqual([[0, 0], [1, 2]])
    expect(decision.telemetry.readyArtifactIds).toEqual(['a-first', 'a-rest'])
  })

  it('ignores an artifact whose level, parents, or sourceSpans do not exactly match', () => {
    const blocks = makeBlocks([
      { kind: 'artifact', level: 1, tokens: 150, foldSeq: 10 },
      { kind: 'artifact', level: 1, tokens: 150, foldSeq: 11 },
      { kind: 'raw-turn', tokens: 300, protected: true },
    ])
    const spans = unionSpans(blocks, 0, 1)
    const cases: LodArtifact[] = [
      artifact('wrong-level', 3, [10, 11], 20, spans),
      artifact('wrong-parent', 2, [10], 20, spans),
      artifact('wrong-span', 2, [10, 11], 20, [[0, 999]]),
    ]
    const decision = run(blocks, { availableArtifacts: cases })
    expect(decision.actions).toEqual([])
    expect(decision.prebakeRequests.length).toBeGreaterThan(0)
  })

  it('recurses from level 2 artifacts to a ready level 3 brick', () => {
    const blocks = makeBlocks([
      { kind: 'artifact', level: 2, tokens: 250, foldSeq: 20 },
      { kind: 'artifact', level: 2, tokens: 250, foldSeq: 21 },
    ])
    const decision = run(blocks, {
      availableArtifacts: [artifact('l3', 3, [20, 21], 50, unionSpans(blocks, 0, 1))],
    })
    expect(decision.actions).toHaveLength(1)
    expect(decision.action).toMatchObject({
      kind: 'promote-artifact',
      targetLevel: 3,
      startIndex: 0,
      endIndex: 1,
      replacementTokens: 50,
      parentFoldSeqs: [20, 21],
    })
    expect(decision.action?.artifact?.text).toContain('<lod3>')
  })

  it('reports exact next-request recomputation inside the hot region, and zero for a cold tail', () => {
    const hotBlocks = [
      ...makeBlocks([{ kind: 'raw-turn', tokens: 100 }]),
      { id: 'opaque-1', startIndex: 1, endIndex: 1, kind: 'opaque' as const, level: 0, currentTokens: 200, rawTokens: 200, sourceSpans: [[20, 20]] as Span[], protected: true, zoomHeat: 0 },
      { id: 'opaque-2', startIndex: 2, endIndex: 2, kind: 'opaque' as const, level: 0, currentTokens: 200, rawTokens: 200, sourceSpans: [[22, 22]] as Span[], protected: true, zoomHeat: 0 },
    ]
    const hot = run(hotBlocks, {
      lastCachedIdx: 2,
      measure: () => ({ cardTokens: 20, rawTokens: 100 }),
    })
    expect(hot.action).toMatchObject({ startIndex: 0, endIndex: 0, recomputedHotTokens: 420 })
    expect(hot.recomputedHotTokens).toBe(420)

    const coldBlocks = makeBlocks([
      { kind: 'raw-turn', tokens: 100, protected: true },
      { kind: 'raw-turn', tokens: 100, protected: true },
      { kind: 'raw-turn', tokens: 100 },
    ])
    const cold = run(coldBlocks, {
      baseTokens: 200,
      lastCachedIdx: 1,
      measure: () => ({ cardTokens: 20, rawTokens: 100 }),
    })
    expect(cold.action).toMatchObject({ startIndex: 2, endIndex: 2, recomputedHotTokens: 0 })
    expect(cold.recomputedHotTokens).toBe(0)
  })

  it('aggregates hot recomputation when several prefix bricks are consumed together', () => {
    const blocks = makeBlocks([
      { kind: 'artifact', level: 1, tokens: 100, foldSeq: 10 },
      { kind: 'artifact', level: 1, tokens: 100, foldSeq: 11 },
      { kind: 'opaque', tokens: 50, protected: true },
    ])
    const decision = run(blocks, {
      baseTokens: 250,
      lastCachedIdx: 2,
      availableArtifacts: [
        artifact('a0', 2, [10], 20, unionSpans(blocks, 0, 0)),
        artifact('a1', 2, [11], 20, unionSpans(blocks, 1, 1)),
      ],
    })
    expect(decision.actions).toHaveLength(2)
    expect(decision.actions[0]?.recomputedHotTokens).toBe(170)
    expect(decision.actions[1]?.recomputedHotTokens).toBe(70)
    expect(decision.recomputedHotTokens).toBe(90)
    expect(decision.telemetry.recomputedHotTokens).toBe(90)
  })

  it('never folds protected or zoom-heated blocks and treats opaque blocks as barriers', () => {
    const pinned = run(makeBlocks([
      { kind: 'raw-turn', tokens: 300, protected: true },
      { kind: 'raw-turn', tokens: 300, zoomHeat: 2 },
    ]), { measure: () => ({ cardTokens: 10, rawTokens: 300 }) })
    expect(pinned.actions).toEqual([])

    const blocked = makeBlocks([
      { kind: 'raw-turn', tokens: 250 },
      { kind: 'opaque', tokens: 100 },
      { kind: 'raw-turn', tokens: 250 },
    ])
    const decision = run(blocked, {
      measure: (start, end) => {
        expect([start, end]).toEqual([0, 0])
        return { cardTokens: 20, rawTokens: 250 }
      },
    })
    expect(decision.actions).toHaveLength(1)
    expect(decision.action).toMatchObject({ startIndex: 0, endIndex: 0 })
  })

  it('emits fixed-size pre-bake requests, stable keys, and excludes ready coverage', () => {
    const blocks = makeBlocks([
      { kind: 'artifact', level: 1, tokens: 60, foldSeq: 10 },
      { kind: 'artifact', level: 1, tokens: 60, foldSeq: 11 },
      { kind: 'artifact', level: 1, tokens: 30, foldSeq: 12 },
    ])
    const first = run(blocks, { baseTokens: 350 })
    expect(first.actions).toEqual([])
    expect(first.prebakeRequests.map(request => ({
      targetLevel: request.targetLevel,
      parents: request.parentFoldSeqs,
      reason: request.reason,
      window: request.windowTokens,
    }))).toEqual([
      { targetLevel: 2, parents: [10, 11], reason: 'brick-target', window: 120 },
      { targetLevel: 2, parents: [12], reason: 'pressure', window: 30 },
    ])
    expect(first.prebakeRequests[0]?.key).toContain('2|')
    const second = run(blocks, { baseTokens: 350 })
    expect(second.prebakeRequests.map(request => request.key)).toEqual(
      first.prebakeRequests.map(request => request.key),
    )

    const withReady = run(blocks, {
      baseTokens: 350,
      availableArtifacts: [artifact('ready-prefix', 2, [10, 11], 20, unionSpans(blocks, 0, 1))],
    })
    expect(withReady.actions.map(action => action.artifact?.id)).toEqual(['ready-prefix'])
    expect(withReady.prebakeRequests.map(request => request.parentFoldSeqs)).toEqual([[12]])
    expect(withReady.prebakeRequests[0]?.reason).toBe('pressure')
  })

  it('emits level 3 requests recursively for uncovered frozen level 2 bricks', () => {
    const blocks = makeBlocks([
      { kind: 'artifact', level: 2, tokens: 60, foldSeq: 20 },
      { kind: 'artifact', level: 2, tokens: 60, foldSeq: 21 },
    ])
    const decision = run(blocks, { baseTokens: 400 })
    expect(decision.actions).toEqual([])
    expect(decision.prebakeRequests).toEqual([
      expect.objectContaining({ targetLevel: 3, parentFoldSeqs: [20, 21], reason: 'brick-target' }),
    ])
  })

  it('rejects unsupported modes and non-partitioning blocks', () => {
    const blocks = makeBlocks([{ kind: 'raw-turn', tokens: 400 }])
    expect(() => solve({
      sessionId: 'bad',
      mode: 'unknown' as never,
      blocks,
      nodeTokens: [400],
      baseTokens: 0,
      contextWindow: 1000,
      lastCachedIdx: null,
      measureLod1: () => ({ cardTokens: 10, rawTokens: 400 }),
    })).toThrow(RangeError)
    expect(() => solve({
      sessionId: 'bad',
      blocks: [{ ...blocks[0]!, startIndex: 1 }],
      nodeTokens: [400],
      baseTokens: 0,
      contextWindow: 1000,
      lastCachedIdx: null,
      measureLod1: () => ({ cardTokens: 10, rawTokens: 400 }),
    })).toThrow(RangeError)
  })
})
