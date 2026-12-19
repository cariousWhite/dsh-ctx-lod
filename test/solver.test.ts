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
  turnStartSeq?: number
  turnEndSeq?: number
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
      ...(spec.turnStartSeq === undefined ? {} : { turnStartSeq: spec.turnStartSeq }),
      ...(spec.turnEndSeq === undefined ? {} : { turnEndSeq: spec.turnEndSeq }),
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
  lod0PrebakeTokens: 1000,
  lod0ReplaceTokens: 2000,
  lod1PrebakeTokens: 600,
  lod1ReplaceTokens: 1000,
  lod2PlusPrebakeTokens: 300,
  lod2PlusReplaceTokens: 500,
  emergencyCeilingRatio: 0.85,
  turnSummaryThresholdTokens: 50_000,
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
    contextWindow: 1_000_000,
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

describe('SPEC v3 per-layer independent-quota solver', () => {
  it('does nothing below each layer pre-bake line and never scales quotas to a small window', () => {
    const blocks = makeBlocks([
      { kind: 'artifact', level: 1, tokens: 500, foldSeq: 10 },
      { kind: 'raw-turn', tokens: 900, turnStartSeq: 1, turnEndSeq: 5 },
    ])
    let measured = false
    const decision = run(blocks, {
      contextWindow: 1000, // 85% emergency is only 850; still > small-window scaling
      measure: () => { measured = true; return { cardTokens: 20, rawTokens: 900 } },
    })
    // LOD0 P0=1000, M0=2000 are fixed constants even with a 1k model window;
    // only the physical 85% emergency fuse may fire below M0.
    expect(decision.telemetry.layers.find(layer => layer.level === 0)).toMatchObject({
      tokens: 900,
      prebakeTokens: 1000,
      replaceTokens: 2000,
      prebakeReached: false,
      replaceReached: false,
    })
    expect(decision.telemetry.layers.find(layer => layer.level === 1)).toMatchObject({
      tokens: 500,
      prebakeTokens: 600,
      replaceTokens: 1000,
      prebakeReached: false,
      replaceReached: false,
    })
    // 900 total < 850? false? 900 > 850 triggers the emergency ceiling only.
    expect(decision.telemetry.emergencyCeilingReached).toBe(true)
    expect(measured).toBe(true)
    expect(decision.actions).toHaveLength(1)

    const belowCeiling = run(blocks, { contextWindow: 1_000_000, measure: () => { measured = true; return { cardTokens: 20, rawTokens: 900 } } })
    expect(belowCeiling.actions).toEqual([])
    expect(belowCeiling.prebakeRequests).toEqual([])
    expect(belowCeiling.telemetry.emergencyCeilingReached).toBe(false)
  })

  it('keeps a regular turn raw until LOD0 reaches M0=200k, then folds the leftmost prefix to P0', () => {
    const blocks = makeBlocks([
      { kind: 'raw-turn', tokens: 500, turnStartSeq: 1, turnEndSeq: 3 },
      { kind: 'raw-turn', tokens: 500, turnStartSeq: 4, turnEndSeq: 6 },
      { kind: 'raw-turn', tokens: 500, turnStartSeq: 7, turnEndSeq: 9 },
      { kind: 'raw-turn', tokens: 500, turnStartSeq: 10, turnEndSeq: 12 },
      { kind: 'raw-turn', tokens: 500, turnStartSeq: 13, turnEndSeq: 15 },
    ])
    const decision = run(blocks, {
      measure: () => ({ cardTokens: 40, rawTokens: 500 }),
    })
    expect(decision.actions.map(action => [action.startIndex, action.endIndex])).toEqual([[0, 0], [1, 1]])
    expect(decision.actions.every(action => action.targetLevel === 1 && action.replacementTokens === 40)).toBe(true)
    // Three turns = 1500 < M0 never replace even though P0=1000 was crossed.
    const below = run(blocks.slice(0, 3), { measure: () => ({ cardTokens: 40, rawTokens: 500 }) })
    expect(below.actions).toEqual([])
  })

  it('defers a pending heavy-turn brick at M0 and only bypasses it at the 85% emergency ceiling', () => {
    const blocks = makeBlocks([
      { kind: 'raw-turn', tokens: 1000, turnStartSeq: 1, turnEndSeq: 5 },
      { kind: 'raw-turn', tokens: 1000, turnStartSeq: 6, turnEndSeq: 10 },
    ])
    const pendingBrick = {
      turnStartSeq: 1, turnEndSeq: 5, cardTokens: 40, rawTokens: 1000,
      sourceSpans: blocks[0]!.sourceSpans,
      sourceCardTokens: 40, sourceRawTokens: 1000, text: 'mechanical A', hasTurnSummary: false,
      turnSummaryStatus: 'pending' as const,
    }
    const deferred = run(blocks, { availableLod1Bricks: [pendingBrick] })
    expect(deferred.actions).toEqual([])
    expect(deferred.deferredPendingBricks).toBe(1)

    const emergency = run(blocks, {
      contextWindow: 1000, // 850 emergency, total 2000 crosses it
      availableLod1Bricks: [pendingBrick],
    })
    expect(emergency.telemetry.emergencyCeilingReached).toBe(true)
    expect(emergency.actions).toHaveLength(1)
    expect(emergency.actions[0]).toMatchObject({
      kind: 'fold-raw-to-lod1', startIndex: 0, endIndex: 0, targetLevel: 1, lod1Brick: pendingBrick,
    })
  })

  it('never lends a whole-turn LOD1 brick to a raw fragment split off the same closed turn', () => {
    const blocks = makeBlocks([
      { kind: 'raw-turn', tokens: 1000, turnStartSeq: 1, turnEndSeq: 9, spans: [[0, 0]] },
      { kind: 'opaque', tokens: 1, protected: true, spans: [[1, 1]] },
      { kind: 'raw-turn', tokens: 1000, turnStartSeq: 1, turnEndSeq: 9, spans: [[2, 2]] },
    ])
    const wholeTurnBrick = {
      turnStartSeq: 1, turnEndSeq: 9, cardTokens: 40, rawTokens: 2000,
      sourceSpans: normalizeSourceSpans(blocks[0]!.sourceSpans.concat(blocks[2]!.sourceSpans)),
      sourceCardTokens: 40, sourceRawTokens: 2000, text: 'whole split turn',
      hasTurnSummary: false, turnSummaryStatus: 'not-needed' as const,
    }
    const decision = run(blocks, { availableLod1Bricks: [wholeTurnBrick] })
    expect(decision.actions.length).toBeGreaterThan(0)
    expect(decision.actions.every(action => action.lod1Brick === undefined)).toBe(true)
  })

  it('pre-bakes the leftmost contiguous LOD1 cards only after LOD1 P1=75k and promotes only at M1', () => {
    const specs: BlockSpec[] = Array.from({ length: 10 }, (_, index) => ({
      kind: 'artifact' as const, level: 1, tokens: 100, foldSeq: 10 + index,
    }))
    const blocks = makeBlocks(specs)
    const prebake = run(blocks.slice(0, 7)) // 700 >= P1=600, < M1=1000
    expect(prebake.actions).toEqual([])
    expect(prebake.prebakeRequests).toHaveLength(1)
    expect(prebake.prebakeRequests[0]).toMatchObject({
      targetLevel: 2,
      parentFoldSeqs: [10, 11, 12, 13, 14, 15],
      windowTokens: 600,
      reason: 'brick-target',
    })

    const ready = artifact('l2-first-six', 2, [10, 11, 12, 13, 14, 15], 50, unionSpans(blocks, 0, 5))
    const promote = run(blocks, { availableArtifacts: [ready] }) // 1000 reaches M1=1000
    expect(promote.actions).toHaveLength(1)
    expect(promote.actions[0]).toMatchObject({
      kind: 'promote-artifact', startIndex: 0, endIndex: 5, targetLevel: 2,
      replacementTokens: 50, parentFoldSeqs: [10, 11, 12, 13, 14, 15],
    })
    expect(promote.prebakeRequests).toEqual([])
  })

  it('allows a single maximal same-level card only when no second card is available', () => {
    const lone = makeBlocks([{ kind: 'artifact', level: 1, tokens: 650, foldSeq: 10 }])
    const loneDecision = run(lone)
    expect(loneDecision.prebakeRequests).toEqual([
      expect.objectContaining({ targetLevel: 2, parentFoldSeqs: [10] }),
    ])
    const pair = makeBlocks([
      { kind: 'artifact', level: 1, tokens: 650, foldSeq: 10 },
      { kind: 'artifact', level: 1, tokens: 10, foldSeq: 11 },
    ])
    const pairDecision = run(pair)
    expect(pairDecision.prebakeRequests).toEqual([
      expect.objectContaining({ targetLevel: 2, parentFoldSeqs: [10, 11] }),
    ])
  })

  it('bakes a substantial sealed L1 run when a non-L1 barrier splits the layer past P1', () => {
    // Mirrors the real incident: a restart-injected system message and a retry
    // notice split the formal L1 cards. The first run alone is below P1, while
    // the whole formal L1 layer is above it and can never grow across the barrier.
    const sealed = run(makeBlocks([
      { kind: 'artifact', level: 1, tokens: 150, foldSeq: 10 },
      { kind: 'artifact', level: 1, tokens: 150, foldSeq: 11 },
      { kind: 'artifact', level: 1, tokens: 150, foldSeq: 12 },
      { kind: 'opaque', tokens: 200 },
      { kind: 'artifact', level: 1, tokens: 100, foldSeq: 13 },
      { kind: 'artifact', level: 1, tokens: 100, foldSeq: 14 },
      { kind: 'artifact', level: 1, tokens: 100, foldSeq: 15 },
    ]))
    expect(sealed.prebakeRequests).toEqual([
      expect.objectContaining({ targetLevel: 2, parentFoldSeqs: [10, 11, 12], windowTokens: 450 }),
    ])
    // A trivial run below the 70% tolerance floor is not turned into a wasteful L2.
    const tiny = run(makeBlocks([
      { kind: 'artifact', level: 1, tokens: 100, foldSeq: 10 },
      { kind: 'opaque', tokens: 200 },
      { kind: 'artifact', level: 1, tokens: 250, foldSeq: 11 },
      { kind: 'artifact', level: 1, tokens: 250, foldSeq: 12 },
    ]))
    expect(tiny.prebakeRequests).toEqual([])
  })

  it('keeps LOD0/LOD1/LOD2+ quotas independent with zero cross-layer borrowing', () => {
    const blocks = makeBlocks([
      { kind: 'artifact', level: 2, tokens: 60, foldSeq: 20 },
      { kind: 'artifact', level: 2, tokens: 60, foldSeq: 21 },
      { kind: 'artifact', level: 2, tokens: 60, foldSeq: 22 },
      { kind: 'artifact', level: 2, tokens: 60, foldSeq: 23 },
      { kind: 'artifact', level: 2, tokens: 60, foldSeq: 24 },
      { kind: 'artifact', level: 2, tokens: 60, foldSeq: 25 },
      { kind: 'artifact', level: 2, tokens: 60, foldSeq: 26 },
      // LOD1 = 6 * 100 = 600 (only P1 reached)
      { kind: 'artifact', level: 1, tokens: 100, foldSeq: 10 },
      { kind: 'artifact', level: 1, tokens: 100, foldSeq: 11 },
      { kind: 'artifact', level: 1, tokens: 100, foldSeq: 12 },
      { kind: 'artifact', level: 1, tokens: 100, foldSeq: 13 },
      { kind: 'artifact', level: 1, tokens: 100, foldSeq: 14 },
      { kind: 'artifact', level: 1, tokens: 100, foldSeq: 15 },
      // LOD0 = 2500 reaches M0
      { kind: 'raw-turn', tokens: 500, turnStartSeq: 1, turnEndSeq: 3 },
      { kind: 'raw-turn', tokens: 500, turnStartSeq: 4, turnEndSeq: 6 },
      { kind: 'raw-turn', tokens: 500, turnStartSeq: 7, turnEndSeq: 9 },
      { kind: 'raw-turn', tokens: 500, turnStartSeq: 10, turnEndSeq: 12 },
      { kind: 'raw-turn', tokens: 500, turnStartSeq: 13, turnEndSeq: 15 },
    ])
    const decision = run(blocks, { measure: () => ({ cardTokens: 40, rawTokens: 500 }) })
    // LOD0 folds its own leftmost two turns only.
    expect(decision.actions.map(action => [action.kind, action.targetLevel])).toEqual([
      ['fold-raw-to-lod1', 1], ['fold-raw-to-lod1', 1],
    ])
    // LOD1 target 2 and LOD2 target 3 are independent fixed-target requests.
    expect(decision.prebakeRequests.map(request => [request.targetLevel, request.parentFoldSeqs])).toEqual([
      [2, [10, 11, 12, 13, 14, 15]],
      [3, [20, 21, 22, 23, 24]],
    ])
    expect(decision.telemetry.layers).toMatchObject([
      { level: 0, tokens: 2500, prebakeReached: true, replaceReached: true },
      { level: 1, tokens: 600, prebakeReached: true, replaceReached: false },
      { level: 2, tokens: 420, prebakeReached: true, replaceReached: false },
    ])
  })

  it('applies the same 35k/50k per-layer quota recursively to every level k >= 2', () => {
    const blocks = makeBlocks([
      { kind: 'artifact', level: 3, tokens: 110, foldSeq: 31 },
      { kind: 'artifact', level: 3, tokens: 110, foldSeq: 32 },
      { kind: 'artifact', level: 3, tokens: 110, foldSeq: 33 },
      { kind: 'artifact', level: 3, tokens: 110, foldSeq: 34 },
      { kind: 'artifact', level: 3, tokens: 110, foldSeq: 35 },
      // level 2 = 330 reaches P but not M; level 3 = 550 reaches M
      { kind: 'artifact', level: 2, tokens: 110, foldSeq: 20 },
      { kind: 'artifact', level: 2, tokens: 110, foldSeq: 21 },
      { kind: 'artifact', level: 2, tokens: 110, foldSeq: 22 },
    ])
    const readyL4 = artifact('l4-first-three', 4, [31, 32, 33], 40, unionSpans(blocks, 0, 2))
    const decision = run(blocks, { availableArtifacts: [readyL4] })
    // LOD3 is at 550 >= M=500: its leftmost three cards (330 >= P=300) promote.
    expect(decision.actions).toHaveLength(1)
    expect(decision.actions[0]).toMatchObject({
      kind: 'promote-artifact', targetLevel: 4, parentFoldSeqs: [31, 32, 33],
    })
    // LOD2 at 330 only pre-bakes its own first three cards into level 3.
    expect(decision.prebakeRequests).toEqual([
      expect.objectContaining({ targetLevel: 3, parentFoldSeqs: [20, 21, 22] }),
    ])
  })

  it('ignores an artifact whose level, parents, or sourceSpans do not exactly match', () => {
    const blocks = makeBlocks(Array.from({ length: 7 }, (_, index) => ({
      kind: 'artifact' as const, level: 1, tokens: 100, foldSeq: 10 + index,
    })))
    const spans = unionSpans(blocks, 0, 5)
    const cases: LodArtifact[] = [
      artifact('wrong-level', 3, [10, 11, 12, 13, 14, 15], 20, spans),
      artifact('wrong-parent', 2, [10, 11, 12, 13, 14], 20, spans),
      artifact('wrong-span', 2, [10, 11, 12, 13, 14, 15], 20, [[0, 999]]),
      artifact('negative-benefit', 2, [10, 11, 12, 13, 14, 15], 601, spans),
    ]
    const decision = run(blocks, { availableArtifacts: cases })
    expect(decision.actions).toEqual([])
    expect(decision.prebakeRequests).toHaveLength(1)
  })

  it('reports exact next-request recomputation inside the hot region, and zero for a cold tail', () => {
    const hotBlocks = [
      ...makeBlocks([{ kind: 'raw-turn', tokens: 100, turnStartSeq: 1, turnEndSeq: 2 }]),
      { id: 'opaque-1', startIndex: 1, endIndex: 1, kind: 'opaque' as const, level: 0, currentTokens: 200, rawTokens: 200, sourceSpans: [[20, 20]] as Span[], protected: true, zoomHeat: 0 },
      { id: 'opaque-2', startIndex: 2, endIndex: 2, kind: 'opaque' as const, level: 0, currentTokens: 200, rawTokens: 200, sourceSpans: [[22, 22]] as Span[], protected: true, zoomHeat: 0 },
    ]
    const hot = run(hotBlocks, {
      lastCachedIdx: 2,
      rules: { ...RULES, lod0PrebakeTokens: 50, lod0ReplaceTokens: 100 },
      measure: () => ({ cardTokens: 20, rawTokens: 100 }),
    })
    expect(hot.action).toMatchObject({ startIndex: 0, endIndex: 0, recomputedHotTokens: 420 })
    expect(hot.recomputedHotTokens).toBe(420)

    const coldBlocks = [
      { id: 'raw-0', startIndex: 0, endIndex: 0, kind: 'raw-turn' as const, level: 0, currentTokens: 100, rawTokens: 100, sourceSpans: [[0, 0]] as Span[], protected: true, zoomHeat: 0 },
      { id: 'raw-1', startIndex: 1, endIndex: 1, kind: 'raw-turn' as const, level: 0, currentTokens: 100, rawTokens: 100, sourceSpans: [[2, 2]] as Span[], protected: true, zoomHeat: 0 },
      { id: 'raw-2', startIndex: 2, endIndex: 2, kind: 'raw-turn' as const, level: 0, currentTokens: 100, rawTokens: 100, sourceSpans: [[4, 4]] as Span[], protected: false, zoomHeat: 0, turnStartSeq: 1, turnEndSeq: 2 },
    ]
    const cold = run(coldBlocks, {
      baseTokens: 200,
      lastCachedIdx: 1,
      rules: { ...RULES, lod0PrebakeTokens: 50, lod0ReplaceTokens: 100 },
      measure: () => ({ cardTokens: 20, rawTokens: 100 }),
    })
    expect(cold.action).toMatchObject({ startIndex: 2, endIndex: 2, recomputedHotTokens: 0 })
  })

  it('never folds protected or zoom-heated blocks and treats opaque blocks as barriers', () => {
    const pinned = run(makeBlocks([
      { kind: 'raw-turn', tokens: 1000, protected: true },
      { kind: 'raw-turn', tokens: 1000, zoomHeat: 2 },
    ]), { measure: () => ({ cardTokens: 10, rawTokens: 1000 }) })
    expect(pinned.actions).toEqual([])

    const blocked = makeBlocks([
      { kind: 'raw-turn', tokens: 250, turnStartSeq: 1, turnEndSeq: 2 },
      { kind: 'opaque', tokens: 100 },
      { kind: 'raw-turn', tokens: 250, turnStartSeq: 3, turnEndSeq: 4 },
    ])
    const decision = run(blocked, {
      rules: { ...RULES, lod0PrebakeTokens: 100, lod0ReplaceTokens: 200 },
      measure: (start, end) => {
        expect([start, end]).toEqual([0, 0])
        return { cardTokens: 20, rawTokens: 250 }
      },
    })
    expect(decision.actions).toHaveLength(1)
    expect(decision.action).toMatchObject({ startIndex: 0, endIndex: 0 })
  })

  it('emits stable pre-bake keys and excludes an already-ready coverage range', () => {
    const blocks = makeBlocks(Array.from({ length: 6 }, (_, index) => ({
      kind: 'artifact' as const, level: 1, tokens: 100, foldSeq: 10 + index,
    })))
    const first = run(blocks)
    expect(first.actions).toEqual([])
    expect(first.prebakeRequests).toHaveLength(1)
    expect(first.prebakeRequests[0]).toMatchObject({
      targetLevel: 2, parentFoldSeqs: [10, 11, 12, 13, 14, 15], windowTokens: 600, reason: 'brick-target',
    })
    const second = run(blocks)
    expect(second.prebakeRequests.map(request => request.key)).toEqual(
      first.prebakeRequests.map(request => request.key),
    )
    const ready = artifact('ready-prefix', 2, [10, 11, 12, 13, 14, 15], 50, unionSpans(blocks, 0, 5))
    const withReadyBelowM1 = run(blocks, { availableArtifacts: [ready] })
    expect(withReadyBelowM1.actions).toEqual([])
    expect(withReadyBelowM1.prebakeRequests).toEqual([])
    const atM1 = run(blocks.concat(makeBlocks([{ kind: 'raw-turn', tokens: 0 }]).map(block => ({ ...block, startIndex: 6, endIndex: 6 }))),
      { nodeTokens: [100, 100, 100, 100, 100, 100, 0], availableArtifacts: [ready] })
    expect(atM1.actions).toHaveLength(0) // LOD1 is still exactly P1, not M1
    const more = makeBlocks(Array.from({ length: 10 }, (_, index) => ({
      kind: 'artifact' as const, level: 1, tokens: 100, foldSeq: 10 + index,
    })))
    const atM1Ready = run(more, { availableArtifacts: [ready] })
    expect(atM1Ready.actions.map(action => action.artifact?.id)).toEqual(['ready-prefix'])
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

  it('coalesces [User] + interim segment + tail into one logical turn and matches its single whole-turn brick', () => {
    const blocks = makeBlocks([
      { kind: 'raw-turn', tokens: 300, turnStartSeq: 1, turnEndSeq: 9 },
      { kind: 'artifact', level: 1, tokens: 100, foldSeq: 50, turnStartSeq: 1, turnEndSeq: 9 },
      { kind: 'raw-turn', tokens: 400, turnStartSeq: 1, turnEndSeq: 9 },
    ])
    blocks[1] = { ...blocks[1]!, interim: true }
    const brick = {
      turnStartSeq: 1, turnEndSeq: 9, cardTokens: 50, rawTokens: 800,
      sourceSpans: normalizeSourceSpans(blocks.flatMap(block => block.sourceSpans)),
      sourceCardTokens: 50, sourceRawTokens: 800, text: 'whole-turn brick',
      hasTurnSummary: true, turnSummaryStatus: 'ready' as const,
    }
    const decision = run(blocks, {
      rules: { ...RULES, lod0PrebakeTokens: 700, lod0ReplaceTokens: 700 },
      availableLod1Bricks: [brick],
      measure: () => { throw new Error('a whole-turn brick must be used verbatim') },
    })
    expect(decision.actions).toHaveLength(1)
    expect(decision.actions[0]).toMatchObject({
      kind: 'fold-raw-to-lod1',
      startIndex: 0,
      endIndex: 2,
      targetLevel: 1,
      lod1Brick: brick,
    })
    expect(decision.actions[0]!.sourceSpans).toEqual(normalizeSourceSpans(
      blocks.flatMap(block => block.sourceSpans),
    ))
    // The interim segment is not an independent LOD1-layer card slot.
    expect(decision.telemetry.layers.find(layer => layer.level === 0)?.tokens).toBe(800)
    expect(decision.telemetry.layers.find(layer => layer.level === 1)).toBeUndefined()
  })

  it('allows an interim-containing closed turn to complete even when its final card is not smaller', () => {
    const blocks = makeBlocks([
      { kind: 'raw-turn', tokens: 200, turnStartSeq: 1, turnEndSeq: 9 },
      { kind: 'artifact', level: 1, tokens: 100, foldSeq: 50, turnStartSeq: 1, turnEndSeq: 9 },
    ])
    blocks[1] = { ...blocks[1]!, interim: true }
    const brick = {
      turnStartSeq: 1, turnEndSeq: 9, cardTokens: 350, rawTokens: 300,
      sourceSpans: normalizeSourceSpans(blocks.flatMap(block => block.sourceSpans)),
      sourceCardTokens: 350, sourceRawTokens: 300, text: 'expand to finish',
      hasTurnSummary: true, turnSummaryStatus: 'ready' as const,
    }
    const decision = run(blocks, {
      rules: { ...RULES, lod0PrebakeTokens: 100, lod0ReplaceTokens: 300 },
      availableLod1Bricks: [brick],
    })
    expect(decision.actions).toHaveLength(1)
    expect(decision.actions[0]).toMatchObject({ startIndex: 0, endIndex: 1, lod1Brick: brick })
  })

  it('skips an unprofitable single block instead of stopping the whole scan chain', () => {
    const blocks = makeBlocks([
      { kind: 'raw-turn', tokens: 300, turnStartSeq: 1, turnEndSeq: 3 },
      { kind: 'raw-turn', tokens: 300, turnStartSeq: 4, turnEndSeq: 6 },
      { kind: 'raw-turn', tokens: 300, turnStartSeq: 7, turnEndSeq: 9 },
    ])
    const unprofitable = {
      turnStartSeq: 1, turnEndSeq: 3, cardTokens: 400, rawTokens: 300,
      sourceSpans: blocks[0]!.sourceSpans,
      sourceCardTokens: 400, sourceRawTokens: 300, text: 'grows the turn',
      hasTurnSummary: false, turnSummaryStatus: 'ready' as const,
    }
    const profitable = {
      turnStartSeq: 7, turnEndSeq: 9, cardTokens: 40, rawTokens: 300,
      sourceSpans: blocks[2]!.sourceSpans,
      sourceCardTokens: 40, sourceRawTokens: 300, text: 'shrinks the turn',
      hasTurnSummary: false, turnSummaryStatus: 'ready' as const,
    }
    const decision = run(blocks, {
      rules: { ...RULES, lod0PrebakeTokens: 500, lod0ReplaceTokens: 500 },
      availableLod1Bricks: [unprofitable, profitable],
      measure: () => ({ cardTokens: 45, rawTokens: 300 }),
    })
    expect(decision.actions.map(action => action.startIndex)).toEqual([1, 2])
    expect(decision.actions.every(action => action.startIndex !== 0)).toBe(true)
  })

  it('rejects inverted prebake/replace thresholds for every layer', () => {
    const blocks = makeBlocks([{ kind: 'raw-turn', tokens: 100, turnStartSeq: 1, turnEndSeq: 3 }])
    for (const rules of [
      { ...RULES, lod0PrebakeTokens: 2001, lod0ReplaceTokens: 2000 },
      { ...RULES, lod1PrebakeTokens: 1001, lod1ReplaceTokens: 1000 },
      { ...RULES, lod2PlusPrebakeTokens: 501, lod2PlusReplaceTokens: 500 },
    ]) {
      expect(() => run(blocks, { rules })).toThrow(RangeError)
    }
  })

  it('promotes a ready L2 tolerance prefix when interim segment pressure alone passes M1', () => {
    const blocks = makeBlocks([
      { kind: 'artifact', level: 1, tokens: 110, foldSeq: 10 },
      { kind: 'artifact', level: 1, tokens: 110, foldSeq: 11 },
      { kind: 'artifact', level: 1, tokens: 110, foldSeq: 12 },
      { kind: 'artifact', level: 1, tokens: 110, foldSeq: 13 },
      { kind: 'artifact', level: 1, tokens: 600, foldSeq: 99 },
    ])
    blocks[4] = { ...blocks[4]!, interim: true }
    const ready = artifact('l2-ready-tolerance', 2, [10, 11, 12, 13], 50, unionSpans(blocks, 0, 3))
    const decision = run(blocks, { availableArtifacts: [ready] })
    expect(decision.actions).toHaveLength(1)
    expect(decision.actions[0]).toMatchObject({
      kind: 'promote-artifact', startIndex: 0, endIndex: 3, targetLevel: 2,
      parentFoldSeqs: [10, 11, 12, 13],
    })
    expect(decision.prebakeRequests).toEqual([])
  })

  it('does not duplicate a prebake when fragmented-island fallback is already covered by an active request', () => {
    const blocks = makeBlocks([
      { kind: 'artifact', level: 1, tokens: 250, foldSeq: 10 },
      { kind: 'artifact', level: 1, tokens: 250, foldSeq: 11 },
      { kind: 'opaque', tokens: 1 },
      { kind: 'artifact', level: 1, tokens: 250, foldSeq: 20 },
      { kind: 'artifact', level: 1, tokens: 250, foldSeq: 21 },
    ])
    const baseline = run(blocks)
    expect(baseline.prebakeRequests).toHaveLength(1)
    expect(baseline.prebakeRequests[0]).toMatchObject({
      targetLevel: 2, parentFoldSeqs: [10, 11], reason: 'pressure',
    })
    const active = [{ targetLevel: 2, parentFoldSeqs: [10, 11] }]
    expect(run(blocks, { activePrebakes: active }).prebakeRequests).toEqual([])
  })

  it('suppresses duplicate fragmented-island fallback requests even when the active island is below the tolerance floor', () => {
    const blocks = makeBlocks([
      { kind: 'artifact', level: 1, tokens: 130, foldSeq: 10 },
      { kind: 'artifact', level: 1, tokens: 130, foldSeq: 11 },
      { kind: 'opaque', tokens: 1 },
      { kind: 'artifact', level: 1, tokens: 130, foldSeq: 20 },
      { kind: 'artifact', level: 1, tokens: 130, foldSeq: 21 },
      { kind: 'opaque', tokens: 1 },
      { kind: 'artifact', level: 1, tokens: 130, foldSeq: 30 },
      { kind: 'artifact', level: 1, tokens: 130, foldSeq: 31 },
      { kind: 'opaque', tokens: 1 },
      { kind: 'artifact', level: 1, tokens: 130, foldSeq: 40 },
      { kind: 'artifact', level: 1, tokens: 130, foldSeq: 41 },
    ])
    const baseline = run(blocks)
    expect(baseline.prebakeRequests).toHaveLength(1)
    expect(baseline.prebakeRequests[0]).toMatchObject({
      targetLevel: 2, parentFoldSeqs: [10, 11], reason: 'pressure',
    })
    const active = [{ targetLevel: 2, parentFoldSeqs: [10, 11] }]
    expect(run(blocks, { activePrebakes: active }).prebakeRequests).toEqual([])
  })

  it('promotes a ready low-tolerance artifact under interim M1 pressure while still refusing new prebakes below P1', () => {
    const blocks = makeBlocks([
      { kind: 'artifact', level: 1, tokens: 150, foldSeq: 10 },
      { kind: 'artifact', level: 1, tokens: 150, foldSeq: 11 },
      { kind: 'artifact', level: 1, tokens: 800, foldSeq: 99 },
    ])
    blocks[2] = { ...blocks[2]!, interim: true }
    const ready = artifact('l2-ready-low-tolerance', 2, [10, 11], 50, unionSpans(blocks, 0, 1))
    const promoted = run(blocks, { availableArtifacts: [ready] })
    expect(promoted.actions).toHaveLength(1)
    expect(promoted.actions[0]).toMatchObject({
      kind: 'promote-artifact', startIndex: 0, endIndex: 1, targetLevel: 2,
      parentFoldSeqs: [10, 11],
    })
    expect(promoted.prebakeRequests).toEqual([])
    expect(run(blocks).prebakeRequests).toEqual([])
  })

  it('promotes a ready short prefix in the tolerance-to-P1 band under replace pressure', () => {
    const blocks = makeBlocks([
      { kind: 'artifact', level: 1, tokens: 110, foldSeq: 10 },
      { kind: 'artifact', level: 1, tokens: 110, foldSeq: 11 },
      { kind: 'artifact', level: 1, tokens: 115, foldSeq: 12 },
      { kind: 'artifact', level: 1, tokens: 115, foldSeq: 13 },
      { kind: 'artifact', level: 1, tokens: 600, foldSeq: 99 },
    ])
    blocks[4] = { ...blocks[4]!, interim: true }
    // Formal LOD1 is 450: above the 420 tolerance floor but below P1=600.
    // Only the first two ready cards (220 tokens) are covered by the artifact,
    // so the old shared tolerance minimum would skip it and return no action.
    const ready = artifact('l2-ready-mid-band', 2, [10, 11], 50, unionSpans(blocks, 0, 1))
    const decision = run(blocks, { availableArtifacts: [ready] })
    expect(decision.actions).toHaveLength(1)
    expect(decision.actions[0]).toMatchObject({
      kind: 'promote-artifact', startIndex: 0, endIndex: 1, targetLevel: 2,
      parentFoldSeqs: [10, 11],
    })
    expect(decision.prebakeRequests).toEqual([])
  })

  it('consumes a ready shorter fragment when a growing island pushes replace pressure past M1', () => {
    const rules: SolverRules = {
      ...RULES,
      lod1PrebakeTokens: 1000,
      lod1ReplaceTokens: 1300,
    }
    const specs: BlockSpec[] = [
      { kind: 'artifact', level: 1, tokens: 130, foldSeq: 10 },
      { kind: 'artifact', level: 1, tokens: 130, foldSeq: 11 },
      { kind: 'artifact', level: 1, tokens: 130, foldSeq: 12 },
      { kind: 'opaque', tokens: 1 },
      { kind: 'artifact', level: 1, tokens: 130, foldSeq: 20 },
      { kind: 'artifact', level: 1, tokens: 130, foldSeq: 21 },
      { kind: 'artifact', level: 1, tokens: 130, foldSeq: 22 },
      { kind: 'opaque', tokens: 1 },
      { kind: 'artifact', level: 1, tokens: 130, foldSeq: 30 },
      { kind: 'artifact', level: 1, tokens: 130, foldSeq: 31 },
      { kind: 'artifact', level: 1, tokens: 130, foldSeq: 32 },
      { kind: 'artifact', level: 1, tokens: 300, foldSeq: 99 },
    ]
    const blocks = makeBlocks(specs)
    blocks[11] = { ...blocks[11]!, interim: true }
    // Each fragmented island is 390 tokens, just below 40% P1=400. The first
    // island grew from the two cards already covered by the paid artifact.
    // Pressure is 1170 formal + 300 interim = 1470 >= M1, and formal >= P1.
    const ready = artifact('l2-ready-grown-island', 2, [10, 11], 50, unionSpans(blocks, 0, 1))
    const decision = run(blocks, { rules, availableArtifacts: [ready] })
    expect(decision.actions).toHaveLength(1)
    expect(decision.actions[0]).toMatchObject({
      kind: 'promote-artifact', startIndex: 0, endIndex: 1, targetLevel: 2,
      parentFoldSeqs: [10, 11],
    })
    expect(decision.prebakeRequests).toEqual([])
  })
})
