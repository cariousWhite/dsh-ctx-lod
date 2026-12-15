/**
 * Single-mode recursive LOD solver (Phase 3A MVP).
 *
 * Below HWM it performs no replacement. At/above HWM it first folds remaining
 * raw turns to LOD1 when that creates real breathing room; otherwise it
 * consumes every ready immutable higher-level brick covering the leftmost
 * continuous same-level prefix. Missing higher-level bricks only produce
 * stable pre-bake requests.
 */

import type { LodArtifact } from '../types.js'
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
}

export interface Lod1Measurement {
  /** Calibrated cost of the actually rendered LOD1 card (`source.cardTokens`). */
  readonly cardTokens: number
  readonly rawTokens: number
}

export interface SolverRules {
  readonly hwmRatio: number
  /** Folding a tiny raw remainder must get total at or below this fraction of HWM. */
  readonly breathingTargetRatio: number
  /** Pressure fraction at which partial bricks may be requested before reaching target size. */
  readonly prebakeRatio: number
  /** Fixed higher-level brick target size in tokens. */
  readonly brickTargetTokens: number
}

export const DEFAULT_SOLVER_RULES: SolverRules = {
  hwmRatio: 0.72,
  breathingTargetRatio: 0.9,
  prebakeRatio: 0.6,
  brickTargetTokens: 4096,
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

export interface SolverTelemetry {
  readonly totalTokens: number
  readonly surfaceTokens: number
  readonly baseTokens: number
  readonly hwmTokens: number
  readonly breathingTargetTokens: number
  readonly prebakeThresholdTokens: number
  readonly recomputedHotTokens: number
  readonly eligibleRawBlocks: number
  readonly eligibleArtifactBlocks: number
  readonly pinnedBlocks: number
  readonly readyArtifactIds: readonly string[]
}

export interface SolverDecision {
  /** All contiguous prefix bricks committed by this decision. */
  readonly actions: readonly SolverAction[]
  /** Convenience alias for the first action, when one exists. */
  readonly action?: SolverAction
  readonly prebakeRequests: readonly PrebakeRequest[]
  readonly totalTokens: number
  readonly hwmTokens: number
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

interface PrebakeRun {
  readonly startBlock: number
  readonly endBlock: number
  readonly level: number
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

function rawRuns(blocks: readonly SolverBlock[]): RawRun[] {
  const runs: RawRun[] = []
  let index = 0
  while (index < blocks.length) {
    const block = blocks[index] as SolverBlock
    if (block.kind !== 'raw-turn' || isPinned(block)) { index += 1; continue }
    const start = index
    index += 1
    while (index < blocks.length) {
      const next = blocks[index] as SolverBlock
      if (next.kind !== 'raw-turn' || isPinned(next)) break
      index += 1
    }
    runs.push({ startBlock: start, endBlock: index - 1 })
  }
  return runs
}

function prebakeRuns(blocks: readonly SolverBlock[]): PrebakeRun[] {
  const runs: PrebakeRun[] = []
  let index = 0
  while (index < blocks.length) {
    const block = blocks[index] as SolverBlock
    if (block.kind !== 'artifact' || isPinned(block)) { index += 1; continue }
    const start = index
    const level = block.level
    index += 1
    while (index < blocks.length) {
      const next = blocks[index] as SolverBlock
      if (next.kind !== 'artifact' || isPinned(next) || next.level !== level) break
      index += 1
    }
    runs.push({ startBlock: start, endBlock: index - 1, level })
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

function collectPrebakeRequests(
  input: SolverInput,
  blocks: readonly SolverBlock[],
  candidates: readonly ArtifactCandidate[],
  totalTokens: number,
  hwmTokens: number,
  rules: SolverRules,
): PrebakeRequest[] {
  const requests: PrebakeRequest[] = []
  const pressureReached = totalTokens >= rules.prebakeRatio * hwmTokens
  for (const run of prebakeRuns(blocks)) {
    const length = run.endBlock - run.startBlock + 1
    const covered = new Array<boolean>(length).fill(false)
    for (const candidate of candidates) {
      if (candidate.startBlock < run.startBlock || candidate.endBlock > run.endBlock) continue
      if (candidate.artifact.level !== run.level + 1) continue
      const selected = blocks.slice(candidate.startBlock, candidate.endBlock + 1)
      if (selected.some(isPinned)) continue
      for (let index = candidate.startBlock; index <= candidate.endBlock; index += 1) {
        covered[index - run.startBlock] = true
      }
    }
    let offset = 0
    while (offset < length) {
      if (covered[offset] === true) { offset += 1; continue }
      const firstBlock = run.startBlock + offset
      let endOffset = offset
      let windowTokens = 0
      while (endOffset < length && covered[endOffset] !== true) {
        windowTokens += (blocks[run.startBlock + endOffset] as SolverBlock).currentTokens
        endOffset += 1
        if (windowTokens >= rules.brickTargetTokens) break
      }
      const atTarget = windowTokens >= rules.brickTargetTokens
      if (atTarget || pressureReached) {
        requests.push(makePrebakeRequest(
          input,
          blocks,
          firstBlock,
          run.startBlock + endOffset - 1,
          run.level + 1,
          windowTokens,
          atTarget ? 'brick-target' : 'pressure',
          rules.brickTargetTokens,
        ))
      }
      offset = endOffset
    }
  }
  return requests
}

/**
 * Solve one deterministic projection against an immutable surface snapshot.
 * The caller owns atomic commits and uses indices relative to that snapshot.
 */
export function solve(input: SolverInput): SolverDecision {
  if (input.mode !== undefined && input.mode !== 'default') {
    throw new RangeError('solver: only mode "default" is supported in Phase 3A')
  }
  if (!Array.isArray(input.nodeTokens) || input.nodeTokens.some(token => !finiteNonNegative(token))) {
    throw new RangeError('solver: nodeTokens must be finite non-negative numbers')
  }
  if (!finiteNonNegative(input.baseTokens)) throw new RangeError('solver: baseTokens must be finite and non-negative')
  if (!finiteNonNegative(input.contextWindow)) throw new RangeError('solver: contextWindow must be finite and non-negative')
  const rules: SolverRules = { ...DEFAULT_SOLVER_RULES, ...(input.rules ?? {}) }
  if (
    !finiteNonNegative(rules.hwmRatio) || rules.hwmRatio <= 0
    || !finiteNonNegative(rules.breathingTargetRatio) || rules.breathingTargetRatio <= 0
    || !finiteNonNegative(rules.prebakeRatio) || rules.prebakeRatio <= 0
    || !finiteNonNegative(rules.brickTargetTokens) || rules.brickTargetTokens <= 0
  ) {
    throw new RangeError('solver: rules must define positive finite thresholds')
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
  const hwmTokens = input.contextWindow * rules.hwmRatio
  const breathingTargetTokens = hwmTokens * rules.breathingTargetRatio
  const prebakeThresholdTokens = hwmTokens * rules.prebakeRatio
  const candidates = collectCandidates(input, blocks)
  const anyPinnedWithin = (startBlock: number, endBlock: number): boolean =>
    blocks.slice(startBlock, endBlock + 1).some(isPinned)

  const actions: SolverAction[] = []
  if (hwmTokens > 0 && totalTokens >= hwmTokens) {
    // Step A: only the remaining raw run; never re-render an older LOD1.
    let fallbackRaw: SolverAction | undefined
    for (const run of rawRuns(blocks)) {
      const startIndex = (blocks[run.startBlock] as SolverBlock).startIndex
      const endIndex = (blocks[run.endBlock] as SolverBlock).endIndex
      const current = blockTokens(input, startIndex, endIndex)
      if (current <= 0) continue
      const measured = input.measureLod1(startIndex, endIndex)
      if (
        !finiteNonNegative(measured.cardTokens) || !finiteNonNegative(measured.rawTokens)
        || measured.cardTokens >= current
      ) continue
      const projected = totalTokens - current + measured.cardTokens
      const spans = unionBlockSpans(blocks, run.startBlock, run.endBlock)
      const action: SolverAction = {
        kind: 'fold-raw-to-lod1',
        startIndex,
        endIndex,
        targetLevel: 1,
        replacementTokens: measured.cardTokens,
        sourceSpans: spans,
        rawTokens: measured.rawTokens,
        recomputedHotTokens: singleHotRecompute(
          startIndex,
          endIndex,
          measured.cardTokens,
          lastCachedIdx,
          input.nodeTokens,
        ),
      }
      if (projected <= breathingTargetTokens) {
        actions.push(action)
        break
      }
      // Tiny raw remnants normally defer to Step B. If Step B has no ready
      // brick, fall back to this positive-gain fold instead of deadlocking.
      if (fallbackRaw === undefined) fallbackRaw = action
    }

    // Step B: only when Step A did not act. Consume every ready higher-level
    // brick covering a continuous same-level run. Lower levels go first so
    // L1->L2 work is never starved by an isolated leftmost LOD2+ brick.
    if (actions.length === 0) {
      const runs = [...prebakeRuns(blocks)].sort((a, b) =>
        a.level - b.level || a.startBlock - b.startBlock)
      for (const run of runs) {
        const runActions: SolverAction[] = []
        let cursor = run.startBlock
        while (cursor <= run.endBlock) {
          const candidate = candidates.find(item =>
            item.startBlock === cursor
            && item.endBlock <= run.endBlock
            && !anyPinnedWithin(item.startBlock, item.endBlock))
          if (candidate === undefined) break
          const selected = blocks.slice(candidate.startBlock, candidate.endBlock + 1)
          const startIndex = (selected[0] as SolverBlock).startIndex
          const endIndex = (selected[selected.length - 1] as SolverBlock).endIndex
          runActions.push({
            kind: 'promote-artifact',
            startIndex,
            endIndex,
            targetLevel: candidate.artifact.level,
            replacementTokens: candidate.artifact.cardTokens,
            sourceSpans: candidate.sourceSpans,
            parentFoldSeqs: selected.map(block => block.foldSeq as number),
            artifact: candidate.artifact,
            rawTokens: selected.reduce((sum, block) => sum + block.rawTokens, 0),
            recomputedHotTokens: singleHotRecompute(
              startIndex,
              endIndex,
              candidate.artifact.cardTokens,
              lastCachedIdx,
              input.nodeTokens,
            ),
          })
          cursor = candidate.endBlock + 1
        }
        if (runActions.length > 0) {
          actions.push(...runActions)
          break
        }
      }
      if (actions.length === 0 && fallbackRaw !== undefined) actions.push(fallbackRaw)
    }
  }

  let projectedTotalTokens = totalTokens
  for (const action of actions) {
    const removed = blockTokens(input, action.startIndex, action.endIndex)
    projectedTotalTokens += action.replacementTokens - removed
  }
  const prebakeRequests = hwmTokens > 0
    ? collectPrebakeRequests(input, blocks, candidates, projectedTotalTokens, hwmTokens, rules)
    : []
  const recomputedHotTokens = aggregateHotRecompute(actions, lastCachedIdx, input.nodeTokens)
  const readyArtifactIds = [...new Set(actions.flatMap(action =>
    action.artifact === undefined ? [] : [action.artifact.id]))]
  const telemetry: SolverTelemetry = {
    totalTokens,
    surfaceTokens,
    baseTokens: input.baseTokens,
    hwmTokens,
    breathingTargetTokens,
    prebakeThresholdTokens,
    recomputedHotTokens,
    eligibleRawBlocks: blocks.filter(block => block.kind === 'raw-turn' && !isPinned(block)).length,
    eligibleArtifactBlocks: blocks.filter(block => block.kind === 'artifact' && !isPinned(block)).length,
    pinnedBlocks: blocks.filter(block => isPinned(block) || block.kind === 'opaque').length,
    readyArtifactIds,
  }
  const first = actions[0]
  return {
    actions,
    ...(first === undefined ? {} : { action: first }),
    prebakeRequests,
    totalTokens,
    hwmTokens,
    recomputedHotTokens,
    telemetry,
  }
}
