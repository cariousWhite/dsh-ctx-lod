/**
 * SPEC v3.0 per-layer independent-quota LOD solver.
 *
 * Each layer k >= 1 is audited independently on the current surface:
 *   LOD0: prebake 150k / replace 200k
 *   LOD1: prebake 75k  / replace 100k
 *   LOD2+: prebake 35k / replace 50k per layer
 *
 * Reaching P_k selects the leftmost contiguous same-level cards until the
 * selection crosses P_k (at least two cards unless a single card alone is
 * large enough) and emits one deterministic pre-bake request. Reaching M_k
 * atomically promotes exactly that pre-baked k+1 brick. No layer may borrow
 * tokens from another layer. The only global fallback is the 85% physical
 * emergency ceiling, which permits mechanical LOD1 folding of raw turns.
 */

import type { LodArtifact, TurnSummaryStatus } from '../types.js'
import { normalizeSourceSpans, type Span } from './spans.js'

export type SolverMode = 'default'

export interface SolverBlock {
  readonly id: string
  readonly startIndex: number
  readonly endIndex: number
  readonly kind: 'raw-turn' | 'artifact' | 'opaque'
  /** 0 for raw, >= 1 for frozen own artifacts. */
  readonly level: number
  readonly currentTokens: number
  readonly rawTokens: number
  readonly sourceSpans: readonly Span[]
  /** Tail turn / fork first turn / [From-Agent] turn protections. */
  readonly protected: boolean
  readonly zoomHeat: number
  /** Own frozen event seq for artifact blocks. */
  readonly foldSeq?: number
  readonly turn?: number
  readonly turnStartSeq?: number
  readonly turnEndSeq?: number
}

export interface Lod1Measurement {
  /** Calibrated cost of the actually rendered LOD1 card (`source.cardTokens`). */
  readonly cardTokens: number
  readonly rawTokens: number
}

export interface SolverRules {
  /** LOD0 original-text background pre-bake line. */
  readonly lod0PrebakeTokens: number
  /** LOD0 original-text front replacement line. */
  readonly lod0ReplaceTokens: number
  /** LOD1 background pre-bake line. */
  readonly lod1PrebakeTokens: number
  /** LOD1 front replacement line. */
  readonly lod1ReplaceTokens: number
  /** Per-layer pre-bake line for every level k >= 2. */
  readonly lod2PlusPrebakeTokens: number
  /** Per-layer replacement line for every level k >= 2. */
  readonly lod2PlusReplaceTokens: number
  /** Global physical emergency ceiling as a fraction of contextWindow. */
  readonly emergencyCeilingRatio: number
  /** Number of newest closed turns eligible for tail protection. */
  readonly tailTurns: number
  /** Maximum cumulative tokens of the protected tail. */
  readonly tailMaxTokens: number
  /** nonBodyTokens threshold that triggers a hot-prefix turn self-summary. */
  readonly turnSummaryThresholdTokens: number
}

export const DEFAULT_TAIL_TURNS = 2
export const DEFAULT_TAIL_MAX_TOKENS = 50_000
export const DEFAULT_TURN_SUMMARY_THRESHOLD_TOKENS = 50_000
export const DEFAULT_EMERGENCY_CEILING_RATIO = 0.85

export const DEFAULT_SOLVER_RULES: SolverRules = {
  lod0PrebakeTokens: 150_000,
  lod0ReplaceTokens: 200_000,
  lod1PrebakeTokens: 75_000,
  lod1ReplaceTokens: 100_000,
  lod2PlusPrebakeTokens: 35_000,
  lod2PlusReplaceTokens: 50_000,
  emergencyCeilingRatio: DEFAULT_EMERGENCY_CEILING_RATIO,
  tailTurns: DEFAULT_TAIL_TURNS,
  tailMaxTokens: DEFAULT_TAIL_MAX_TOKENS,
  turnSummaryThresholdTokens: DEFAULT_TURN_SUMMARY_THRESHOLD_TOKENS,
}

/** Priced view of one per-turn LOD1 factory brick offered to the solver. */
export interface SolverLod1Brick {
  readonly turnStartSeq: number
  readonly turnEndSeq: number
  /** Effective card cost for this decision (includes an attached ready summary). */
  readonly cardTokens: number
  readonly rawTokens: number
  /** Baseline record values used when committing the prebuilt card. */
  readonly sourceCardTokens: number
  readonly sourceRawTokens: number
  readonly text: string
  readonly hasTurnSummary: boolean
  readonly turnSummaryStatus: TurnSummaryStatus
}

export interface SolverInput {
  readonly sessionId: string
  readonly mode?: SolverMode
  readonly blocks: readonly SolverBlock[]
  /** Per current surface node, indexed identically to surface.nodes. */
  readonly nodeTokens: readonly number[]
  readonly baseTokens: number
  readonly contextWindow: number
  readonly lastCachedIdx: number | null
  readonly availableArtifacts?: readonly LodArtifact[]
  readonly availableLod1Bricks?: readonly SolverLod1Brick[]
  readonly measureLod1: (startIndex: number, endIndex: number) => Lod1Measurement
  readonly rules?: Partial<SolverRules>
}

export type SolverActionKind = 'fold-raw-to-lod1' | 'promote-artifact'

export interface SolverAction {
  readonly kind: SolverActionKind
  readonly startIndex: number
  readonly endIndex: number
  readonly targetLevel: number
  readonly replacementTokens: number
  readonly sourceSpans: readonly Span[]
  readonly parentFoldSeqs?: readonly number[]
  readonly artifact?: LodArtifact
  /** Prebuilt per-turn brick for a raw-to-LOD1 fold, when one exists. */
  readonly lod1Brick?: SolverLod1Brick
  readonly rawTokens: number
  /** Next-request recomputation inside the previously hot cache region. */
  readonly recomputedHotTokens: number
}

export interface PrebakeRequest {
  readonly key: string
  readonly sessionId: string
  readonly targetLevel: number
  readonly startIndex: number
  readonly endIndex: number
  readonly sourceSpans: readonly Span[]
  readonly parentFoldSeqs: readonly number[]
  readonly windowTokens: number
  readonly targetTokens: number
  readonly reason: 'brick-target' | 'pressure'
}

export interface SolverLayerTelemetry {
  readonly level: number
  readonly tokens: number
  readonly prebakeTokens: number
  readonly replaceTokens: number
  readonly prebakeReached: boolean
  readonly replaceReached: boolean
}

export interface SolverTelemetry {
  readonly totalTokens: number
  readonly surfaceTokens: number
  readonly baseTokens: number
  readonly contextWindow: number
  readonly emergencyCeilingTokens: number
  readonly emergencyCeilingReached: boolean
  readonly recomputedHotTokens: number
  readonly eligibleRawBlocks: number
  readonly eligibleArtifactBlocks: number
  readonly pinnedBlocks: number
  readonly readyArtifactIds: readonly string[]
  readonly deferredPendingBricks: number
  readonly layers: readonly SolverLayerTelemetry[]
}

export interface SolverDecision {
  /** All disjoint prefix commits selected by this decision. */
  readonly actions: readonly SolverAction[]
  /** Convenience alias for the first action, when one exists. */
  readonly action?: SolverAction
  readonly prebakeRequests: readonly PrebakeRequest[]
  readonly totalTokens: number
  readonly emergencyCeilingTokens: number
  readonly deferredPendingBricks: number
  readonly recomputedHotTokens: number
  readonly telemetry: SolverTelemetry
}

interface ArtifactCandidate {
  readonly artifact: LodArtifact
  readonly startBlock: number
  readonly endBlock: number
  readonly sourceSpans: readonly Span[]
  readonly parentFoldSeqs: readonly number[]
}

interface RawRun {
  readonly startBlock: number
  readonly endBlock: number
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function finiteNonNegative(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0
}

function sortedUnique(values: readonly number[]): number[] {
  return [...new Set(values)].sort((a, b) => a - b)
}

function sameNumbers(a: readonly number[], b: readonly number[]): boolean {
  return a.length === b.length && a.every((value, index) => value === b[index])
}

function spansEqual(a: readonly Span[], b: readonly Span[]): boolean {
  return a.length === b.length && a.every((span, index) => span[0] === b[index]?.[0] && span[1] === b[index]?.[1])
}

function spansText(spans: readonly Span[]): string {
  return spans.map(([start, end]) => String(start) + '-' + String(end)).join(',')
}

function normalizeSpanInput(raw: unknown): Span[] {
  if (!Array.isArray(raw)) return []
  const spans: [number, number][] = []
  for (const item of raw) {
    if (!Array.isArray(item) || item.length < 2) continue
    spans.push([Number(item[0]), Number(item[1])])
  }
  return normalizeSourceSpans(spans)
}

function unionBlockSpans(blocks: readonly SolverBlock[], startBlock: number, endBlock: number): Span[] {
  return normalizeSourceSpans(
    blocks.slice(startBlock, endBlock + 1).flatMap(block => block.sourceSpans),
  )
}

function blockTokens(input: SolverInput, startIndex: number, endIndex: number): number {
  let total = 0
  for (let index = startIndex; index <= endIndex; index += 1) {
    total += input.nodeTokens[index] ?? 0
  }
  return total
}

function singleHotRecompute(
  startIndex: number,
  endIndex: number,
  replacementTokens: number,
  lastCachedIdx: number | null,
  nodeTokens: readonly number[],
): number {
  if (lastCachedIdx === null || lastCachedIdx < 0 || startIndex > lastCachedIdx) return 0
  let total = replacementTokens
  const cachedEnd = Math.min(lastCachedIdx, nodeTokens.length - 1)
  for (let index = endIndex + 1; index <= cachedEnd; index += 1) {
    total += nodeTokens[index] ?? 0
  }
  return total
}

function aggregateHotRecompute(
  actions: readonly SolverAction[],
  lastCachedIdx: number | null,
  nodeTokens: readonly number[],
): number {
  if (lastCachedIdx === null || lastCachedIdx < 0) return 0
  const hotActions = actions.filter(action => action.startIndex <= lastCachedIdx)
  if (hotActions.length === 0) return 0
  const byStart = new Map<number, SolverAction>()
  for (const action of hotActions) byStart.set(action.startIndex, action)
  const earliest = Math.min(...hotActions.map(action => action.startIndex))
  const cachedEnd = Math.min(lastCachedIdx, nodeTokens.length - 1)
  let total = 0
  let index = earliest
  while (index <= cachedEnd) {
    const action = byStart.get(index)
    if (action !== undefined) {
      total += action.replacementTokens
      index = action.endIndex + 1
    } else {
      total += nodeTokens[index] ?? 0
      index += 1
    }
  }
  return total
}

function isPinned(block: SolverBlock): boolean {
  return block.protected || block.zoomHeat >= 2
}

function collectCandidates(input: SolverInput, blocks: readonly SolverBlock[]): ArtifactCandidate[] {
  const byFoldSeq = new Map<number, number>()
  for (let index = 0; index < blocks.length; index += 1) {
    const block = blocks[index] as SolverBlock
    if (block.kind === 'artifact' && block.foldSeq !== undefined) byFoldSeq.set(block.foldSeq, index)
  }
  const candidates: ArtifactCandidate[] = []
  for (const artifact of input.availableArtifacts ?? []) {
    if (!isRecord(artifact)) continue
    if (!Number.isSafeInteger(artifact.level) || artifact.level < 2) continue
    if (typeof artifact.id !== 'string' || artifact.id.length === 0) continue
    if (typeof artifact.text !== 'string' || artifact.text.length === 0 || !finiteNonNegative(artifact.cardTokens)) continue
    if (!Array.isArray(artifact.parentFoldSeqs) || artifact.parentFoldSeqs.length === 0) continue
    const parents = sortedUnique(artifact.parentFoldSeqs)
    if (parents.length !== artifact.parentFoldSeqs.length) continue
    const indices: number[] = []
    let resolved = true
    for (const parent of parents) {
      const hit = byFoldSeq.get(parent)
      if (hit === undefined) { resolved = false; break }
      indices.push(hit)
    }
    if (!resolved) continue
    indices.sort((a, b) => a - b)
    const startBlock = indices[0] as number
    const endBlock = indices[indices.length - 1] as number
    if (indices.some((value, offset) => value !== startBlock + offset)) continue
    if (endBlock - startBlock + 1 !== blocks.slice(startBlock, endBlock + 1).length) continue
    const covered = blocks.slice(startBlock, endBlock + 1)
    if (covered.some(block => block.kind !== 'artifact' || block.level !== artifact.level - 1 || block.foldSeq === undefined)) {
      continue
    }
    const actualParents = sortedUnique(covered.map(block => block.foldSeq as number))
    if (!sameNumbers(actualParents, parents)) continue
    const spans = unionBlockSpans(blocks, startBlock, endBlock)
    if (!spansEqual(spans, normalizeSpanInput(artifact.sourceSpans))) continue
    const startIndex = (blocks[startBlock] as SolverBlock).startIndex
    const endIndex = (blocks[endBlock] as SolverBlock).endIndex
    // A ready brick that would grow its target is not consumable coverage.
    if (artifact.cardTokens >= blockTokens(input, startIndex, endIndex)) continue
    candidates.push({ artifact, startBlock, endBlock, sourceSpans: spans, parentFoldSeqs: parents })
  }
  candidates.sort((a, b) =>
    a.startBlock - b.startBlock
    || b.endBlock - a.endBlock
    || a.artifact.id.localeCompare(b.artifact.id))
  return candidates
}

/** Contiguous runs of foldable raw-turn cards; opaque/protected nodes are barriers. */
function rawRuns(blocks: readonly SolverBlock[]): RawRun[] {
  const runs: RawRun[] = []
  let index = 0
  while (index < blocks.length) {
    const block = blocks[index] as SolverBlock
    if (block.kind !== 'raw-turn' || block.level !== 0 || isPinned(block)) { index += 1; continue }
    const start = index
    index += 1
    while (index < blocks.length) {
      const next = blocks[index] as SolverBlock
      if (next.kind !== 'raw-turn' || next.level !== 0 || isPinned(next)) break
      index += 1
    }
    runs.push({ startBlock: start, endBlock: index - 1 })
  }
  return runs
}

function makePrebakeRequest(
  input: SolverInput,
  blocks: readonly SolverBlock[],
  startBlock: number,
  endBlock: number,
  targetLevel: number,
  windowTokens: number,
  reason: PrebakeRequest['reason'],
  targetTokens: number,
): PrebakeRequest {
  const selected = blocks.slice(startBlock, endBlock + 1)
  const spans = unionBlockSpans(blocks, startBlock, endBlock)
  const parents = selected.map(block => block.foldSeq as number)
  return {
    key: input.sessionId + '|' + String(targetLevel) + '|' + spansText(spans) + '|' + parents.join(','),
    sessionId: input.sessionId,
    targetLevel,
    startIndex: selected[0]?.startIndex ?? 0,
    endIndex: selected[selected.length - 1]?.endIndex ?? 0,
    sourceSpans: spans,
    parentFoldSeqs: parents,
    windowTokens,
    targetTokens,
    reason,
  }
}

function layerThresholds(rules: SolverRules, level: number): { prebake: number; replace: number } {
  if (level === 0) return { prebake: rules.lod0PrebakeTokens, replace: rules.lod0ReplaceTokens }
  if (level === 1) return { prebake: rules.lod1PrebakeTokens, replace: rules.lod1ReplaceTokens }
  return { prebake: rules.lod2PlusPrebakeTokens, replace: rules.lod2PlusReplaceTokens }
}

/**
 * Solve one deterministic projection against an immutable surface snapshot.
 * The caller owns atomic commits and uses indices relative to that snapshot.
 */
export function solve(input: SolverInput): SolverDecision {
  if (input.mode !== undefined && input.mode !== 'default') {
    throw new RangeError('solver: only mode "default" is supported')
  }
  if (!Array.isArray(input.nodeTokens) || input.nodeTokens.some(token => !finiteNonNegative(token))) {
    throw new RangeError('solver: nodeTokens must be finite non-negative numbers')
  }
  if (!finiteNonNegative(input.baseTokens)) throw new RangeError('solver: baseTokens must be finite and non-negative')
  if (!finiteNonNegative(input.contextWindow)) throw new RangeError('solver: contextWindow must be finite and non-negative')
  const rules: SolverRules = { ...DEFAULT_SOLVER_RULES, ...(input.rules ?? {}) }
  if (
    !finiteNonNegative(rules.lod0PrebakeTokens) || rules.lod0PrebakeTokens <= 0
    || !finiteNonNegative(rules.lod0ReplaceTokens) || rules.lod0ReplaceTokens <= 0
    || !finiteNonNegative(rules.lod1PrebakeTokens) || rules.lod1PrebakeTokens <= 0
    || !finiteNonNegative(rules.lod1ReplaceTokens) || rules.lod1ReplaceTokens <= 0
    || !finiteNonNegative(rules.lod2PlusPrebakeTokens) || rules.lod2PlusPrebakeTokens <= 0
    || !finiteNonNegative(rules.lod2PlusReplaceTokens) || rules.lod2PlusReplaceTokens <= 0
    || !finiteNonNegative(rules.emergencyCeilingRatio) || rules.emergencyCeilingRatio <= 0 || rules.emergencyCeilingRatio > 1
    || !Number.isSafeInteger(rules.tailTurns) || rules.tailTurns < 0
    || !finiteNonNegative(rules.tailMaxTokens) || rules.tailMaxTokens <= 0
    || !finiteNonNegative(rules.turnSummaryThresholdTokens)
  ) {
    throw new RangeError('solver: rules must define positive finite per-layer thresholds')
  }

  const blocks = [...input.blocks].sort((a, b) => a.startIndex - b.startIndex)
  let expectedIndex = 0
  for (const block of blocks) {
    if (
      !Number.isInteger(block.startIndex) || !Number.isInteger(block.endIndex)
      || block.startIndex !== expectedIndex || block.endIndex < block.startIndex
      || block.endIndex >= input.nodeTokens.length
    ) {
      throw new RangeError('solver: blocks must partition the surface contiguously')
    }
    expectedIndex = block.endIndex + 1
    if (block.kind === 'artifact') {
      if (!Number.isSafeInteger(block.level) || block.level < 1 || !Number.isSafeInteger(block.foldSeq)) {
        throw new RangeError('solver: artifact blocks require level >= 1 and a foldSeq')
      }
    }
    if (block.kind === 'opaque' && block.level !== 0) {
      throw new RangeError('solver: opaque blocks must have level 0')
    }
  }
  if (expectedIndex !== input.nodeTokens.length) {
    throw new RangeError('solver: blocks must cover every surface node exactly once')
  }

  const lastCachedIdx = input.lastCachedIdx === null || input.lastCachedIdx < 0
    ? null
    : Math.min(Math.floor(input.lastCachedIdx), input.nodeTokens.length - 1)
  const surfaceTokens = input.nodeTokens.reduce((sum, token) => sum + token, 0)
  const totalTokens = input.baseTokens + surfaceTokens
  const emergencyCeilingTokens = input.contextWindow * rules.emergencyCeilingRatio
  const emergencyCeilingReached = input.contextWindow > 0 && totalTokens >= emergencyCeilingTokens
  const layerTokens = new Map<number, number>()
  for (const block of blocks) {
    layerTokens.set(block.level, (layerTokens.get(block.level) ?? 0) + block.currentTokens)
  }
  const candidates = collectCandidates(input, blocks)
  const actions: SolverAction[] = []
  const prebakeRequests: PrebakeRequest[] = []
  let deferredPendingBricks = 0

  const pushRawAction = (
    block: SolverBlock,
    replacementTokens: number,
    rawTokens: number,
    brick: SolverLod1Brick | undefined,
  ): void => {
    actions.push({
      kind: 'fold-raw-to-lod1',
      startIndex: block.startIndex,
      endIndex: block.endIndex,
      targetLevel: 1,
      replacementTokens,
      sourceSpans: block.sourceSpans,
      ...(brick === undefined ? {} : { lod1Brick: brick }),
      rawTokens,
      recomputedHotTokens: singleHotRecompute(
        block.startIndex,
        block.endIndex,
        replacementTokens,
        lastCachedIdx,
        input.nodeTokens,
      ),
    })
  }

  // ---- LOD0 layer: per-turn raw folds -------------------------------------
  const layer0Tokens = layerTokens.get(0) ?? 0
  const layer0Triggered = layer0Tokens >= rules.lod0ReplaceTokens
    || (emergencyCeilingReached && layer0Tokens > 0)
  if (layer0Triggered) {
    const runs = rawRuns(blocks)
    const brickFor = (block: SolverBlock): SolverLod1Brick | undefined => {
      if (input.availableLod1Bricks === undefined) return undefined
      if (block.turnStartSeq === undefined || block.turnEndSeq === undefined) return undefined
      return input.availableLod1Bricks.find(brick =>
        brick.turnStartSeq === block.turnStartSeq && brick.turnEndSeq === block.turnEndSeq)
    }
    const emergencyOnly = emergencyCeilingReached && layer0Tokens < rules.lod0ReplaceTokens
    const neededNetRemoval = totalTokens - emergencyCeilingTokens
    let netRemoved = 0
    let stopAll = false
    for (const run of runs) {
      if (stopAll) break
      let producedInRun = 0
      let accumulated = 0
      for (let index = run.startBlock; index <= run.endBlock; index += 1) {
        const block = blocks[index] as SolverBlock
        const current = block.currentTokens
        if (current <= 0) continue
        const brick = brickFor(block)
        if (brick?.turnSummaryStatus === 'pending' && !emergencyCeilingReached) {
          deferredPendingBricks += 1
          stopAll = true
          break
        }
        let replacementTokens: number
        let rawTokens: number
        if (brick !== undefined) {
          replacementTokens = brick.cardTokens
          rawTokens = brick.rawTokens
        } else {
          const measured = input.measureLod1(block.startIndex, block.endIndex)
          replacementTokens = measured.cardTokens
          rawTokens = measured.rawTokens
        }
        if (
          !finiteNonNegative(replacementTokens) || !finiteNonNegative(rawTokens)
          || replacementTokens >= current
        ) {
          stopAll = true
          break
        }
        pushRawAction(block, replacementTokens, rawTokens, brick)
        producedInRun += 1
        accumulated += current
        netRemoved += current - replacementTokens
        if (emergencyOnly) {
          if (netRemoved >= neededNetRemoval) {
            stopAll = true
            break
          }
        } else if (accumulated >= rules.lod0PrebakeTokens) {
          stopAll = true
          break
        }
      }
      if (producedInRun > 0 && !emergencyOnly) stopAll = true
      if (producedInRun === 0) stopAll = true
    }
  }

  // ---- LOD1, LOD2, LOD3...: independent per-layer quotas -------------------
  const levels = [...new Set(blocks.filter(block => block.level >= 1 && block.kind === 'artifact').map(block => block.level))]
    .sort((a, b) => a - b)
  for (const level of levels) {
    const thresholds = layerThresholds(rules, level)
    const tokens = layerTokens.get(level) ?? 0
    if (tokens < thresholds.prebake) continue
    // Locate the leftmost card of this layer.
    let firstIndex = -1
    for (let index = 0; index < blocks.length; index += 1) {
      const block = blocks[index] as SolverBlock
      if (block.kind === 'artifact' && block.level === level) { firstIndex = index; break }
    }
    if (firstIndex < 0) continue
    const firstBlock = blocks[firstIndex] as SolverBlock
    if (isPinned(firstBlock)) continue
    const selected: SolverBlock[] = []
    let selectedTokens = 0
    let cursor = firstIndex
    while (cursor < blocks.length) {
      const block = blocks[cursor] as SolverBlock
      if (block.kind !== 'artifact' || block.level !== level || isPinned(block)) break
      selected.push(block)
      selectedTokens += block.currentTokens
      cursor += 1
      if (selected.length >= 2 && selectedTokens >= thresholds.prebake) break
    }
    if (selected.length === 0) continue
    if (selectedTokens < thresholds.prebake) {
      // A lone max-size card is allowed only when it alone already crosses Pk;
      // otherwise wait for more same-layer material.
      continue
    }
    const startBlock = firstIndex
    const endBlock = cursor - 1
    const candidate = candidates.find(item =>
      item.startBlock === startBlock
      && item.endBlock === endBlock
      && item.artifact.level === level + 1)
    if (candidate !== undefined) {
      if (tokens >= thresholds.replace) {
        const selectedBlocks = blocks.slice(startBlock, endBlock + 1)
        const startIndex = (selectedBlocks[0] as SolverBlock).startIndex
        const endIndex = (selectedBlocks[selectedBlocks.length - 1] as SolverBlock).endIndex
        actions.push({
          kind: 'promote-artifact',
          startIndex,
          endIndex,
          targetLevel: candidate.artifact.level,
          replacementTokens: candidate.artifact.cardTokens,
          sourceSpans: candidate.sourceSpans,
          parentFoldSeqs: selectedBlocks.map(block => block.foldSeq as number),
          artifact: candidate.artifact,
          rawTokens: selectedBlocks.reduce((sum, block) => sum + block.rawTokens, 0),
          recomputedHotTokens: singleHotRecompute(
            startIndex,
            endIndex,
            candidate.artifact.cardTokens,
            lastCachedIdx,
            input.nodeTokens,
          ),
        })
      }
      continue
    }
    prebakeRequests.push(makePrebakeRequest(
      input,
      blocks,
      startBlock,
      endBlock,
      level + 1,
      selectedTokens,
      tokens >= thresholds.replace ? 'pressure' : 'brick-target',
      thresholds.prebake,
    ))
  }

  const recomputedHotTokens = aggregateHotRecompute(actions, lastCachedIdx, input.nodeTokens)
  const readyArtifactIds = [...new Set(actions.flatMap(action =>
    action.artifact === undefined ? [] : [action.artifact.id]))]
  const layerTelemetry: SolverLayerTelemetry[] = [...layerTokens.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([level, tokens]) => {
      const thresholds = layerThresholds(rules, level)
      return {
        level,
        tokens,
        prebakeTokens: thresholds.prebake,
        replaceTokens: thresholds.replace,
        prebakeReached: tokens >= thresholds.prebake,
        replaceReached: tokens >= thresholds.replace,
      }
    })
  const telemetry: SolverTelemetry = {
    totalTokens,
    surfaceTokens,
    baseTokens: input.baseTokens,
    contextWindow: input.contextWindow,
    emergencyCeilingTokens,
    emergencyCeilingReached,
    recomputedHotTokens,
    eligibleRawBlocks: blocks.filter(block => block.kind === 'raw-turn' && !isPinned(block)).length,
    eligibleArtifactBlocks: blocks.filter(block => block.kind === 'artifact' && !isPinned(block)).length,
    pinnedBlocks: blocks.filter(block => isPinned(block) || block.kind === 'opaque').length,
    readyArtifactIds,
    deferredPendingBricks,
    layers: layerTelemetry,
  }
  const first = actions[0]
  return {
    actions,
    ...(first === undefined ? {} : { action: first }),
    prebakeRequests,
    totalTokens,
    emergencyCeilingTokens,
    deferredPendingBricks,
    recomputedHotTokens,
    telemetry,
  }
}