import { describe, expect, it } from 'vitest'
import { solve, type Lod1Measurement, type SolverBlock, type SolverRules } from '../src/core/solver.js'
import type { LodArtifact } from '../src/types.js'
import type { Span } from '../src/core/spans.js'

interface Pattern {
  readonly name: 'encoding' | 'design-discussion'
  /** LOD1 card / raw cost at body shares 5% and 19%, including deterministic anchors. */
  readonly cardFactor: Readonly<Record<number, number>>
}

const PATTERNS: readonly Pattern[] = [
  {
    name: 'encoding',
    // ~5% prose body + mechanical anchors and wrappers.
    cardFactor: { 1: 0.07, 2: 0.03, 3: 0.015, 4: 0.008 },
  },
  {
    name: 'design-discussion',
    // ~19% prose body + mechanical anchors and wrappers.
    cardFactor: { 1: 0.22, 2: 0.08, 3: 0.04, 4: 0.02 },
  },
]

const RAW_TURN_TOKENS = 10_000
const RULES: SolverRules = {
  // Scaled-down but structurally identical v3 per-layer quotas: independent
  // thresholds and the same 85% physical emergency fuse.
  lod0PrebakeTokens: 20_000,
  lod0ReplaceTokens: 30_000,
  lod1PrebakeTokens: 15_000,
  lod1ReplaceTokens: 20_000,
  lod2PlusPrebakeTokens: 5_000,
  lod2PlusReplaceTokens: 8_000,
  emergencyCeilingRatio: 0.85,
  turnSummaryThresholdTokens: 50_000,
}

interface SimulationResult {
  readonly closesByLevel: ReadonlyMap<number, number>
  readonly maxLevel: number
  readonly prebakeByTarget: ReadonlyMap<number, number>
  readonly peakHotRecompute: number
  readonly cacheInvalidationSteps: number
  readonly finalTotalTokens: number
  readonly maxSettledTotalTokens: number
}

interface PendingBrick {
  readonly readyAt: number
  readonly artifact: LodArtifact
}

function overlaps(spans: readonly Span[], ranges: readonly Span[]): boolean {
  return spans.some(([start, end]) => ranges.some(([a, b]) => start <= b && end >= a))
}

function reindex(blocks: SolverBlock[]): SolverBlock[] {
  return blocks.map((block, index) => ({ ...block, startIndex: index, endIndex: index }))
}

function simulate(pattern: Pattern, turns: number): SimulationResult {
  let nextFoldSeq = 100_000
  const blocks: SolverBlock[] = []
  const available: LodArtifact[] = []
  const pending: PendingBrick[] = []
  const requested = new Set<string>()
  const closesByLevel = new Map<number, number>()
  const prebakeByTarget = new Map<number, number>()
  let peakHotRecompute = 0
  let cacheInvalidationSteps = 0
  let maxSettledTotalTokens = 0
  let maxLevel = 0

  for (let turn = 1; turn <= turns; turn += 1) {
    const sourceStart = turn * 100
    blocks.push({
      id: 'turn:' + String(turn),
      startIndex: blocks.length,
      endIndex: blocks.length,
      kind: 'raw-turn',
      level: 0,
      currentTokens: RAW_TURN_TOKENS,
      rawTokens: RAW_TURN_TOKENS,
      sourceSpans: [[sourceStart, sourceStart + 9]],
      protected: false,
      zoomHeat: 0,
      turn,
    })
    // tailTurns/tailMaxTokens were removed: only the still-open current turn
    // is protected; older closed turns are always quota candidates.
    const protectedTurns: Span[] = [[turn * 100, turn * 100 + 9]]
    for (const block of blocks) {
      block.protected = overlaps(block.sourceSpans, protectedTurns)
    }
    reindex(blocks).forEach((block, index) => { blocks[index] = block })

    for (let index = pending.length - 1; index >= 0; index -= 1) {
      const item = pending[index] as PendingBrick
      if (item.readyAt > turn) continue
      pending.splice(index, 1)
      const parentsStillExist = item.artifact.parentFoldSeqs?.every(seq =>
        blocks.some(block => block.kind === 'artifact' && block.foldSeq === seq))
      if (parentsStillExist === true) available.push(item.artifact)
    }

    const nodeTokens = blocks.map(block => block.currentTokens)
    const lastCachedIdx = turn % 4 === 0 ? Math.max(0, blocks.length - 3) : null
    const measureLod1 = (startIndex: number, endIndex: number): Lod1Measurement => {
      const raw = blocks
        .filter(block => block.startIndex >= startIndex && block.endIndex <= endIndex)
        .reduce((sum, block) => sum + block.rawTokens, 0)
      return {
        cardTokens: Math.ceil(raw * (pattern.cardFactor[1] as number)),
        rawTokens: raw,
      }
    }
    const decision = solve({
      sessionId: pattern.name,
      blocks,
      nodeTokens,
      baseTokens: 0,
      contextWindow: 100_000,
      lastCachedIdx,
      availableArtifacts: available,
      measureLod1,
      rules: RULES,
    })
    peakHotRecompute = Math.max(peakHotRecompute, decision.recomputedHotTokens)
    if (decision.recomputedHotTokens > 0) cacheInvalidationSteps += 1

    for (const request of decision.prebakeRequests) {
      if (requested.has(request.key)) continue
      requested.add(request.key)
      prebakeByTarget.set(request.targetLevel, (prebakeByTarget.get(request.targetLevel) ?? 0) + 1)
      const parentBlocks = request.parentFoldSeqs.map(seq =>
        blocks.find(block => block.kind === 'artifact' && block.foldSeq === seq))
      if (parentBlocks.some(block => block === undefined)) continue
      const raw = parentBlocks.reduce((sum, block) => sum + (block as SolverBlock).rawTokens, 0)
      const factor = pattern.cardFactor[request.targetLevel]
      if (factor === undefined) continue
      pending.push({
        readyAt: turn + 2,
        artifact: {
          id: 'mock-' + pattern.name + '-L' + String(request.targetLevel) + '-' + String(nextFoldSeq),
          level: request.targetLevel,
          text: '<lod' + String(request.targetLevel) + '>' + request.key + '</lod' + String(request.targetLevel) + '>',
          cardTokens: Math.max(1, Math.ceil(raw * factor)),
          rawTokens: raw,
          sourceSpans: request.sourceSpans.map(([start, end]) => [start, end] as [number, number]),
          parentFoldSeqs: [...request.parentFoldSeqs],
        },
      })
    }

    if (decision.actions.length > 0) {
      const ordered = [...decision.actions].sort((a, b) => b.startIndex - a.startIndex)
      for (const action of ordered) {
        // Locate by original snapshot indices, then map to current block positions.
        const startBlock = blocks.findIndex(block => block.startIndex === action.startIndex)
        const endBlock = blocks.findIndex(block => block.endIndex === action.endIndex)
        if (startBlock < 0 || endBlock < startBlock) continue
        const removed = blocks.slice(startBlock, endBlock + 1)
        const rawTokens = removed.reduce((sum, block) => sum + block.rawTokens, 0)
        const level = action.targetLevel
        const foldSeq = nextFoldSeq
        nextFoldSeq += 1
        const replacement: SolverBlock = {
          id: 'fold:' + String(foldSeq),
          startIndex: removed[0]!.startIndex,
          endIndex: removed[0]!.startIndex,
          kind: 'artifact',
          level,
          currentTokens: action.replacementTokens,
          rawTokens,
          sourceSpans: action.sourceSpans.map(([start, end]) => [start, end] as [number, number]),
          protected: overlaps(action.sourceSpans, protectedTurns),
          zoomHeat: 0,
          foldSeq,
        }
        blocks.splice(startBlock, endBlock - startBlock + 1, replacement)
        reindex(blocks).forEach((block, index) => { blocks[index] = block })
        closesByLevel.set(level, (closesByLevel.get(level) ?? 0) + 1)
        maxLevel = Math.max(maxLevel, level)
      }
    }
    const endTotal = blocks.reduce((sum, block) => sum + block.currentTokens, 0)
    maxSettledTotalTokens = Math.max(maxSettledTotalTokens, endTotal)
  }
  return {
    closesByLevel,
    maxLevel,
    prebakeByTarget,
    peakHotRecompute,
    cacheInvalidationSteps,
    finalTotalTokens: blocks.reduce((sum, block) => sum + block.currentTokens, 0),
    maxSettledTotalTokens,
  }
}

describe('multi-turn recursive LOD simulation', () => {
  it('diverges for encoding (5% prose) and design discussion (19% prose) while reaching LOD2/LOD3', () => {
    const encoding = simulate(PATTERNS[0]!, 90)
    const design = simulate(PATTERNS[1]!, 90)
    expect(encoding.maxLevel).toBeGreaterThanOrEqual(2)
    expect(design.maxLevel).toBeGreaterThanOrEqual(3)
    expect((encoding.closesByLevel.get(1) ?? 0) + (encoding.closesByLevel.get(2) ?? 0)).toBeGreaterThan(0)
    expect((encoding.closesByLevel.get(2) ?? 0)).toBeGreaterThan(0)
    expect(design.closesByLevel.get(2)).toBeGreaterThan(0)
    expect(design.closesByLevel.get(3)).toBeGreaterThan(0)
    expect(design.maxLevel).toBeGreaterThan(encoding.maxLevel)
    // LOD0->LOD1 folding is deterministic per raw turn and identical for both patterns.
    expect(design.closesByLevel.get(1) ?? 0).toBe(encoding.closesByLevel.get(1) ?? 0)
    expect(design.closesByLevel.get(2) ?? 0).toBeGreaterThan(encoding.closesByLevel.get(2) ?? 0)
    expect(design.peakHotRecompute).toBeGreaterThan(encoding.peakHotRecompute)
    expect(design.cacheInvalidationSteps).toBeGreaterThan(0)
    expect(encoding.prebakeByTarget.get(2)).toBeGreaterThan(0)
    expect(design.prebakeByTarget.get(3)).toBeGreaterThan(0)
    expect(encoding.finalTotalTokens).toBeLessThanOrEqual(100_000)
    expect(design.finalTotalTokens).toBeLessThanOrEqual(100_000)
    expect(encoding.maxSettledTotalTokens).toBeLessThanOrEqual(100_000)
    expect(design.maxSettledTotalTokens).toBeLessThanOrEqual(100_000)
  })
})