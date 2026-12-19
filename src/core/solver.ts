/**
 * SPEC v3.0 per-layer independent-quota LOD solver.
 *
 * Each layer k >= 1 is audited independently on the current surface:
 *   LOD0: prebake 150k / replace 200k
 *   LOD1: prebake 75k  / replace 100k
 *   LOD2+: prebake 35k / replace 50k per layer
 *
 * Reaching P_k groups same-level cards across transparent system/retry nodes,
 * selects a leftmost substantial island until the selection crosses P_k (at
 * least two cards unless a single card alone is large enough) and emits one
 * deterministic pre-bake request. Non-system barriers split islands; tiny
 * fragments are skipped for a later substantial island, with a pressure
 * fallback past M_k. Reaching M_k promotes exactly that pre-baked k+1 brick.
 * No layer may borrow
 * tokens from another layer. The only global fallback is the 85% physical
 * emergency ceiling, which permits mechanical LOD1 folding of raw turns.
 */

import type { SessionEvent } from '@deepseek-ai/dsh-session'
import type { LodArtifact, LodFileRef, LodMediaRef, LodSkillRef, TurnSummaryStatus } from '../types.js'
import { addBridgeRawGap, normalizeSourceSpans, type Span } from './spans.js'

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
  /** Stable short card id of this frozen artifact, when known. */
  readonly cardId?: string
  readonly turn?: number
  readonly turnStartSeq?: number
  readonly turnEndSeq?: number
  /** True for a temporary `ctxlod-segment` artifact block (never an L1 card slot). */
  readonly interim?: boolean
  /** True after coalescing a logical turn that contains interim segments. */
  readonly containsInterim?: boolean
  /** An actual `system/message` surface node; transparent to formal layer grouping. */
  readonly systemMessage?: boolean
  /** An empty retry-control user message; transparent and safely swallowed by a fold. */
  readonly retryMarker?: boolean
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
  /** nonBodyTokens threshold that triggers a hot-prefix turn self-summary. */
  readonly turnSummaryThresholdTokens: number
}

export const DEFAULT_TURN_SUMMARY_THRESHOLD_TOKENS = 80_000
export const DEFAULT_EMERGENCY_CEILING_RATIO = 0.85
/** A ready/active legal prefix at least this fraction of P_k is never discarded for k drift. */
export const SOLVER_PREFIX_TOLERANCE_RATIO = 0.70

export const DEFAULT_SOLVER_RULES: SolverRules = {
  lod0PrebakeTokens: 150_000,
  lod0ReplaceTokens: 200_000,
  lod1PrebakeTokens: 75_000,
  lod1ReplaceTokens: 100_000,
  lod2PlusPrebakeTokens: 35_000,
  lod2PlusReplaceTokens: 50_000,
  emergencyCeilingRatio: DEFAULT_EMERGENCY_CEILING_RATIO,
  turnSummaryThresholdTokens: DEFAULT_TURN_SUMMARY_THRESHOLD_TOKENS,
}

/** Priced view of one per-turn LOD1 factory brick offered to the solver. */
export interface SolverLod1Brick {
  readonly turnStartSeq: number
  readonly turnEndSeq: number
  /** Original raw source intervals covered by this complete turn brick. */
  readonly sourceSpans: readonly Span[]
  /** Effective card cost for this decision (includes an attached ready summary). */
  readonly cardTokens: number
  readonly rawTokens: number
  /** Baseline record values used when committing the prebuilt card. */
  readonly sourceCardTokens: number
  readonly sourceRawTokens: number
  readonly text: string
  readonly hasTurnSummary: boolean
  readonly turnSummaryStatus: TurnSummaryStatus
  readonly cardId?: string
  readonly mediaRefs?: readonly LodMediaRef[]
  readonly skills?: readonly LodSkillRef[]
  readonly files?: readonly LodFileRef[]
}

export interface SolverInput {
  readonly sessionId: string
  readonly mode?: SolverMode
  readonly blocks: readonly SolverBlock[]
  /** Full event log, used only to preserve transparent raw gaps while coalescing blocks. */
  readonly events?: readonly SessionEvent[]
  /** Per current surface node, indexed identically to surface.nodes. */
  readonly nodeTokens: readonly number[]
  readonly baseTokens: number
  readonly contextWindow: number
  readonly lastCachedIdx: number | null
  readonly availableArtifacts?: readonly LodArtifact[]
  readonly availableLod1Bricks?: readonly SolverLod1Brick[]
  /** In-flight/waiting background pre-bakes that must not be re-ordered wider. */
  readonly activePrebakes?: readonly ActivePrebake[]
  readonly measureLod1: (startIndex: number, endIndex: number) => Lod1Measurement
  readonly rules?: Partial<SolverRules>
}

/** One already-running legal prefix pre-bake, as seen on the current surface. */
export interface ActivePrebake {
  readonly targetLevel: number
  readonly parentFoldSeqs: readonly number[]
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
  /** System messages crossed by this contiguous higher-LOD replacement range. */
  readonly interveningSystemSeqs?: readonly number[]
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
  /** System messages crossed while selecting this layer prefix. */
  readonly interveningSystemSeqs?: readonly number[]
  /** Parent card ids for diagnostics/status; falls back to seq labels when unknown. */
  readonly parentCardIds?: readonly string[]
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
    blocks.slice(startBlock, endBlock + 1)
      .filter(block => !isTransparentSurfaceBlock(block))
      .flatMap(block => block.sourceSpans),
  )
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

/** System messages and empty retry controls never contribute layer quota or parents. */
function isTransparentSurfaceBlock(block: SolverBlock): boolean {
  return block.kind === 'opaque' && (block.systemMessage === true || block.retryMarker === true)
}

function isFormalLayerCard(block: SolverBlock, level: number): boolean {
  return block.kind === 'artifact' && block.level === level && block.interim !== true
}

function interveningSystemSeqs(blocks: readonly SolverBlock[], startBlock: number, endBlock: number): number[] {
  const seqs: number[] = []
  for (let index = startBlock; index <= endBlock; index += 1) {
    const block = blocks[index]
    if (block?.kind !== 'opaque' || block.systemMessage !== true) continue
    const seq = block.sourceSpans[0]?.[0]
    if (Number.isSafeInteger(seq)) seqs.push(seq as number)
    else {
      const fallback = /^opaque:\d+:(\d+)$/.exec(block.id)
      if (fallback !== null) seqs.push(Number(fallback[1]))
    }
  }
  return seqs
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
    const covered = blocks.slice(startBlock, endBlock + 1)
    if (covered.some(block => !isTransparentSurfaceBlock(block)
      && (block.kind !== 'artifact' || block.level !== artifact.level - 1 || block.foldSeq === undefined))) {
      continue
    }
    const actualParents = sortedUnique(covered
      .filter(block => !isTransparentSurfaceBlock(block))
      .map(block => block.foldSeq as number))
    if (!sameNumbers(actualParents, parents)) continue
    const spans = unionBlockSpans(blocks, startBlock, endBlock)
    if (!spansEqual(spans, normalizeSpanInput(artifact.sourceSpans))) continue
    const startIndex = (blocks[startBlock] as SolverBlock).startIndex
    const endIndex = (blocks[endBlock] as SolverBlock).endIndex
    // System/retry barriers are retained (settled or merged), so they cannot
    // subsidize a brick that is more expensive than the parent cards alone.
    const parentTokens = covered
      .filter(block => !isTransparentSurfaceBlock(block))
      .reduce((sum, block) => sum + block.currentTokens, 0)
    if (artifact.cardTokens >= parentTokens) continue
    candidates.push({ artifact, startBlock, endBlock, sourceSpans: spans, parentFoldSeqs: parents })
  }
  candidates.sort((a, b) =>
    a.startBlock - b.startBlock
    || b.endBlock - a.endBlock
    || a.artifact.id.localeCompare(b.artifact.id))
  return candidates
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
  const cards = selected.filter(block => isFormalLayerCard(block, targetLevel - 1))
  const parents = cards.map(block => block.foldSeq as number)
  const parentCardIds = cards.map(block => block.cardId ?? ('seq:' + String(block.foldSeq)))
  const systems = interveningSystemSeqs(blocks, startBlock, endBlock)
  return {
    key: input.sessionId + '|' + String(targetLevel) + '|' + spansText(spans) + '|' + parents.join(','),
    sessionId: input.sessionId,
    targetLevel,
    startIndex: blocks[startBlock]?.startIndex ?? 0,
    endIndex: blocks[endBlock]?.endIndex ?? 0,
    sourceSpans: spans,
    parentFoldSeqs: parents,
    ...(systems.length === 0 ? {} : { interveningSystemSeqs: systems }),
    parentCardIds,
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

/** A ready artifact may cover a shorter legal left prefix than the normal
 * two-card selection window. Consume it instead of discarding an already-paid
 * bake merely because a new sibling card appeared on its right. */
function findReadyPrefix(
  candidates: readonly ArtifactCandidate[],
  blocks: readonly SolverBlock[],
  firstIndex: number,
  targetLevel: number,
  eligible: (block: SolverBlock) => boolean,
  minimumTokens: number,
): ArtifactCandidate | undefined {
  const found = candidates.filter(candidate => {
    if (candidate.startBlock !== firstIndex || candidate.artifact.level !== targetLevel) return false
    if (candidate.endBlock < firstIndex) return false
    let total = 0
    for (let index = firstIndex; index <= candidate.endBlock; index += 1) {
      const block = blocks[index]
      if (block === undefined) return false
      if (isTransparentSurfaceBlock(block)) continue
      if (!eligible(block)) return false
      total += block.currentTokens
    }
    if (blocks[candidate.endBlock] === undefined || !eligible(blocks[candidate.endBlock] as SolverBlock)) return false
    return total >= minimumTokens && candidate.artifact.cardTokens < total
  })
  found.sort((a, b) => a.endBlock - b.endBlock || a.artifact.id.localeCompare(b.artifact.id))
  return found[0]
}

/**
 * True when an active background task already covers the legal leftmost
 * contiguous formal prefix of this layer with at least the tolerance floor.
 * Such a task must be allowed to finish instead of being superseded wider.
 */
function hasActiveLeftmostPrebake(
  blocks: readonly SolverBlock[],
  firstIndex: number,
  targetLevel: number,
  minimumTokens: number,
  active: readonly ActivePrebake[] | undefined,
): boolean {
  if (active === undefined || active.length === 0) return false
  const parentLevel = targetLevel - 1
  for (const task of active) {
    if (task.targetLevel !== targetLevel || task.parentFoldSeqs.length === 0) continue
    let total = 0
    let valid = true
    const seen = new Set<number>()
    let cursor = firstIndex
    for (let offset = 0; offset < task.parentFoldSeqs.length; offset += 1) {
      const seq = task.parentFoldSeqs[offset] as number
      while (cursor < blocks.length && isTransparentSurfaceBlock(blocks[cursor] as SolverBlock)) cursor += 1
      const block = blocks[cursor]
      if (
        block === undefined
        || block.kind !== 'artifact'
        || block.level !== parentLevel
        || block.interim === true
        || isPinned(block)
        || block.foldSeq !== seq
        || seen.has(seq)
      ) {
        valid = false
        break
      }
      seen.add(seq)
      total += block.currentTokens
      cursor += 1
    }
    if (valid && total >= minimumTokens) return true
  }
  return false
}

function pushPromotion(prepared: PreparedSolve, candidate: ArtifactCandidate, actions: SolverAction[]): void {
  const { input, blocks, lastCachedIdx } = prepared
  const selectedBlocks = blocks.slice(candidate.startBlock, candidate.endBlock + 1)
  const cards = selectedBlocks.filter(block => !isTransparentSurfaceBlock(block))
  const startIndex = (blocks[candidate.startBlock] as SolverBlock).startIndex
  const endIndex = (blocks[candidate.endBlock] as SolverBlock).endIndex
  const systems = interveningSystemSeqs(blocks, candidate.startBlock, candidate.endBlock)
  actions.push({
    kind: 'promote-artifact',
    startIndex,
    endIndex,
    targetLevel: candidate.artifact.level,
    replacementTokens: candidate.artifact.cardTokens,
    sourceSpans: candidate.sourceSpans,
    parentFoldSeqs: cards.map(block => block.foldSeq as number),
    ...(systems.length === 0 ? {} : { interveningSystemSeqs: systems }),
    artifact: candidate.artifact,
    rawTokens: cards.reduce((sum, block) => sum + block.rawTokens, 0),
    recomputedHotTokens: singleHotRecompute(
      startIndex, endIndex, candidate.artifact.cardTokens, lastCachedIdx, input.nodeTokens,
    ),
  })
}

function logicalTurnKey(block: SolverBlock): string | undefined {
  const isRaw = block.kind === 'raw-turn' && block.level === 0
  const isInterim = block.interim === true || (block.kind === 'artifact' && block.level === 1)
  if (block.turnStartSeq !== undefined && block.turnEndSeq !== undefined && (isRaw || isInterim)) {
    return 'span:' + String(block.turnStartSeq) + ':' + String(block.turnEndSeq)
  }
  if (block.turn !== undefined && (isRaw || block.interim === true)) {
    return 'turn:' + String(block.turn)
  }
  return undefined
}

/**
 * Merge `[User] + ctxlod-segment... + remaining raw` surface blocks of one
 * logical turn into a single block. The merged block is measured as a whole
 * (currentTokens includes interim card text) and compared with the one
 * complete per-turn LOD1 brick. Interim blocks therefore never masquerade as
 * independent LOD1-layer cards and an isolated [User] fragment can never be
 * paired against the full-turn brick.
 */
export function coalesceLogicalTurnBlocks(
  blocks: readonly SolverBlock[],
  events?: readonly SessionEvent[],
): SolverBlock[] {
  const result: SolverBlock[] = []
  let index = 0
  while (index < blocks.length) {
    const first = blocks[index] as SolverBlock
    const key = logicalTurnKey(first)
    if (key === undefined) { result.push(first); index += 1; continue }
    let end = index + 1
    let containsInterim = first.interim === true || first.containsInterim === true
      || (first.kind === 'artifact' && first.level === 1)
    while (end < blocks.length) {
      const next = blocks[end] as SolverBlock
      if (logicalTurnKey(next) !== key) break
      if (next.interim === true || next.containsInterim === true
        || (next.kind === 'artifact' && next.level === 1)) containsInterim = true
      end += 1
    }
    if (!containsInterim || end === index + 1) { result.push(first); index += 1; continue }
    const selected = blocks.slice(index, end)
    if (selected.some(block => !(block.kind === 'raw-turn' && block.level === 0)
      && block.interim !== true
      && !(block.kind === 'artifact' && block.level === 1))) {
      result.push(first); index += 1; continue
    }
    let currentTokens = 0
    let rawTokens = 0
    const sourceSpans: Span[] = []
    let turn: number | undefined
    let turnStartSeq: number | undefined
    let turnEndSeq: number | undefined
    let previousRawSeq: number | undefined
    for (const block of selected) {
      currentTokens += block.currentTokens
      rawTokens += block.rawTokens
      const blockSpans = normalizeSourceSpans(block.sourceSpans)
      if (events !== undefined && block.kind === 'raw-turn' && block.level === 0) {
        const first = blockSpans[0]?.[0]
        if (first !== undefined && previousRawSeq !== undefined && first > previousRawSeq + 1) {
          addBridgeRawGap(sourceSpans, events, previousRawSeq + 1, first - 1)
        }
      }
      sourceSpans.push(...blockSpans)
      const last = blockSpans[blockSpans.length - 1]?.[1]
      if (events !== undefined && last !== undefined) previousRawSeq = last
      if (turn === undefined) turn = block.turn
      if (turnStartSeq === undefined) turnStartSeq = block.turnStartSeq
      if (turnEndSeq === undefined) turnEndSeq = block.turnEndSeq
    }
    result.push({
      id: 'logical-turn:' + String(first.startIndex),
      startIndex: first.startIndex,
      endIndex: (selected[selected.length - 1] as SolverBlock).endIndex,
      kind: 'raw-turn',
      level: 0,
      currentTokens,
      rawTokens,
      sourceSpans: normalizeSourceSpans(sourceSpans),
      protected: selected.some(block => block.protected),
      zoomHeat: Math.max(...selected.map(block => block.zoomHeat)),
      containsInterim: true,
      ...(turn === undefined ? {} : { turn }),
      ...(turnStartSeq === undefined ? {} : { turnStartSeq }),
      ...(turnEndSeq === undefined ? {} : { turnEndSeq }),
    })
    index = end
  }
  return result
}

/**
 * Solve one deterministic projection against an immutable surface snapshot.
 * The caller owns atomic commits and uses indices relative to that snapshot.
 */
interface PreparedSolve {
  readonly input: SolverInput
  readonly rules: SolverRules
  readonly blocks: readonly SolverBlock[]
  readonly lastCachedIdx: number | null
  readonly surfaceTokens: number
  readonly totalTokens: number
  readonly emergencyCeilingTokens: number
  readonly emergencyCeilingReached: boolean
  readonly layerTokens: ReadonlyMap<number, number>
  /** Interim ctxlod-segment tokens currently on the surface (LOD1 pressure only). */
  readonly lod1SegmentTokens: number
  readonly candidates: readonly ArtifactCandidate[]
}

function prepareSolve(input: SolverInput): PreparedSolve {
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
    || !finiteNonNegative(rules.turnSummaryThresholdTokens)
  ) {
    throw new RangeError('solver: rules must define positive finite per-layer thresholds')
  }
  if (
    rules.lod0PrebakeTokens > rules.lod0ReplaceTokens
    || rules.lod1PrebakeTokens > rules.lod1ReplaceTokens
    || rules.lod2PlusPrebakeTokens > rules.lod2PlusReplaceTokens
  ) {
    throw new RangeError('solver: per-layer prebake thresholds must not exceed replace thresholds')
  }

  const inputBlocks = [...input.blocks].sort((a, b) => a.startIndex - b.startIndex)
  let expectedIndex = 0
  for (const block of inputBlocks) {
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
  const blocks = coalesceLogicalTurnBlocks(inputBlocks, input.events)

  const lastCachedIdx = input.lastCachedIdx === null || input.lastCachedIdx < 0
    ? null
    : Math.min(Math.floor(input.lastCachedIdx), input.nodeTokens.length - 1)
  const surfaceTokens = input.nodeTokens.reduce((sum, token) => sum + token, 0)
  const totalTokens = input.baseTokens + surfaceTokens
  const emergencyCeilingTokens = input.contextWindow * rules.emergencyCeilingRatio
  const emergencyCeilingReached = input.contextWindow > 0 && totalTokens >= emergencyCeilingTokens
  // Interim ctxlod-segment cards are unfinished logical-turn material. They
  // add their tokens to LOD1 *replace pressure* only, never to the formal
  // LOD1 bucket used for pre-bake parent selection or to LOD2+ audits.
  let lod1SegmentTokens = 0
  for (const block of inputBlocks) {
    if (block.interim === true) lod1SegmentTokens += block.currentTokens
  }
  const layerTokens = new Map<number, number>()
  for (const block of blocks) {
    if (block.kind === 'artifact' && block.interim === true) continue
    // Protected system/tool context is real request cost but is not foldable
    // LOD0 material. It still contributes to totalTokens/emergency accounting;
    // it must not lower the replacement bar for raw conversation turns.
    if (block.kind === 'opaque' && block.level === 0) continue
    layerTokens.set(block.level, (layerTokens.get(block.level) ?? 0) + block.currentTokens)
  }
  const candidates = collectCandidates(input, blocks)
  return {
    input,
    rules,
    blocks,
    lastCachedIdx,
    surfaceTokens,
    totalTokens,
    emergencyCeilingTokens,
    emergencyCeilingReached,
    layerTokens,
    lod1SegmentTokens,
    candidates,
  }
}

function evaluateLevel0(
  prepared: PreparedSolve,
  actions: SolverAction[],
  state: { deferredPendingBricks: number },
): void {
  const {
    input, blocks, rules, lastCachedIdx, totalTokens,
    emergencyCeilingTokens, emergencyCeilingReached, layerTokens,
  } = prepared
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
  if (!layer0Triggered) return
  const brickFor = (block: SolverBlock): SolverLod1Brick | undefined => {
    if (input.availableLod1Bricks === undefined) return undefined
    if (block.turnStartSeq === undefined || block.turnEndSeq === undefined) return undefined
    const blockSpans = normalizeSourceSpans(block.sourceSpans)
    return input.availableLod1Bricks.find(brick =>
      brick.turnStartSeq === block.turnStartSeq
      && brick.turnEndSeq === block.turnEndSeq
      && Array.isArray(brick.sourceSpans)
      && spansEqual(normalizeSourceSpans(brick.sourceSpans), blockSpans))
  }
  const emergencyOnly = emergencyCeilingReached && layer0Tokens < rules.lod0ReplaceTokens
  const neededNetRemoval = totalTokens - emergencyCeilingTokens
  let netRemoved = 0
  let accumulated = 0
  for (let index = 0; index < blocks.length; index += 1) {
    const block = blocks[index] as SolverBlock
    if (block.kind !== 'raw-turn' || block.level !== 0 || isPinned(block)) continue
    const current = block.currentTokens
    if (current <= 0) continue
    const brick = brickFor(block)
    if (brick?.turnSummaryStatus === 'pending' && !emergencyCeilingReached) {
      // Preserve leftmost order: an in-flight summary intentionally defers
      // later turns, but is not a stall (the caller suppresses that warning).
      state.deferredPendingBricks += 1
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
    const completesSegmentedTurn = block.containsInterim === true
    if (
      !finiteNonNegative(replacementTokens) || !finiteNonNegative(rawTokens)
      || (replacementTokens >= current && !completesSegmentedTurn)
    ) {
      // A genuinely unprofitable single block is skipped, never allowed to
      // stop the scan for every later eligible turn.
      continue
    }
    pushRawAction(block, replacementTokens, rawTokens, brick)
    accumulated += current
    netRemoved += current - replacementTokens
    if (emergencyOnly) {
      if (netRemoved >= neededNetRemoval) break
    } else if (accumulated >= rules.lod0PrebakeTokens) {
      break
    }
  }
}

interface LayerIsland {
  readonly startBlock: number
  readonly endBlock: number
  readonly cards: readonly SolverBlock[]
  readonly tokens: number
  readonly sealed: boolean
}

/** Group same-level cards into islands separated only by hard, non-system barriers. */
function collectLayerIslands(blocks: readonly SolverBlock[], level: number): LayerIsland[] {
  const islands: LayerIsland[] = []
  let startBlock = -1
  let lastBlock = -1
  let cards: SolverBlock[] = []
  let tokens = 0
  const close = (sealed: boolean): void => {
    if (startBlock < 0) return
    islands.push({ startBlock, endBlock: lastBlock, cards, tokens, sealed })
    startBlock = -1
    lastBlock = -1
    cards = []
    tokens = 0
  }
  for (let index = 0; index < blocks.length; index += 1) {
    const block = blocks[index] as SolverBlock
    if (isTransparentSurfaceBlock(block)) continue
    if (isFormalLayerCard(block, level) && !isPinned(block)) {
      if (startBlock < 0) startBlock = index
      cards.push(block)
      lastBlock = index
      tokens += block.currentTokens
      continue
    }
    close(true)
  }
  close(false)
  return islands
}

interface IslandSelection {
  readonly startBlock: number
  readonly endBlock: number
  readonly tokens: number
}

function selectIslandPrefix(
  blocks: readonly SolverBlock[],
  island: LayerIsland,
  prebakeTokens: number,
): IslandSelection {
  let tokens = 0
  let count = 0
  for (let index = island.startBlock; index <= island.endBlock; index += 1) {
    const block = blocks[index] as SolverBlock
    if (isTransparentSurfaceBlock(block)) continue
    tokens += block.currentTokens
    count += 1
    if (count >= 2 && tokens >= prebakeTokens) return { startBlock: island.startBlock, endBlock: index, tokens }
  }
  return { startBlock: island.startBlock, endBlock: island.endBlock, tokens: island.tokens }
}

/**
 * Shared formal-layer evaluator (L1→L2 and L2+→higher). System messages and
 * empty retry controls are transparent to grouping; all other non-card nodes
 * split hard islands. Tiny islands (<40% Pk) are skipped while searching for
 * a substantial island; if every island is fragmented and the whole layer has
 * crossed Mk, the leftmost multi-card island is compacted as a bounded fallback.
 */
function evaluateFormalLayer(
  prepared: PreparedSolve,
  level: number,
  actions: SolverAction[],
  prebakeRequests: PrebakeRequest[],
): void {
  const { input, blocks, rules, layerTokens, lod1SegmentTokens, candidates } = prepared
  const thresholds = layerThresholds(rules, level)
  const formalTokens = layerTokens.get(level) ?? 0
  const replacePressure = formalTokens + (level === 1 ? lod1SegmentTokens : 0)
  const toleranceFloor = thresholds.prebake * SOLVER_PREFIX_TOLERANCE_RATIO
  const tinyFloor = thresholds.prebake * 0.40
  // At LOD1, interim segments may push replace pressure past M1 while the
  // formal LOD1 bucket is still below P1. Likewise, a fragmented left prefix
  // can be shorter than the tolerance floor even though the whole formal
  // layer (or pressure including interim segments) has reached replace.
  // Consume any already-paid, net-profitable ready prefix in that state;
  // creating new bakes below P1 remains gated below.
  const replaceRelief = replacePressure >= thresholds.replace
  if (formalTokens < toleranceFloor && !replaceRelief) return
  const readyMinimum = replaceRelief ? 0 : toleranceFloor
  const islands = collectLayerIslands(blocks, level)
  if (islands.length === 0) return
  const isAvailablePrefix = (block: SolverBlock): boolean => isFormalLayerCard(block, level) && !isPinned(block)
  const promoteOrRequest = (selection: IslandSelection, pressureReason: boolean): void => {
    const candidate = candidates.find(item =>
      item.startBlock === selection.startBlock
      && item.endBlock === selection.endBlock
      && item.artifact.level === level + 1)
    if (candidate !== undefined) {
      if (replacePressure >= thresholds.replace) pushPromotion(prepared, candidate, actions)
      return
    }
    prebakeRequests.push(makePrebakeRequest(
      input,
      blocks,
      selection.startBlock,
      selection.endBlock,
      level + 1,
      selection.tokens,
      pressureReason || replacePressure >= thresholds.replace ? 'pressure' : 'brick-target',
      thresholds.prebake,
    ))
  }
  for (const island of islands) {
    const readyPrefix = findReadyPrefix(candidates, blocks, island.startBlock, level + 1, isAvailablePrefix, readyMinimum)
    if (readyPrefix !== undefined) {
      if (replacePressure >= thresholds.replace) pushPromotion(prepared, readyPrefix, actions)
      return
    }
  }
  // New bakes (including sealed/fragment fallbacks) still require the whole
  // formal layer to cross Pk. The tolerance floor only preserves already-paid
  // ready/active prefixes across calibration drift.
  if (formalTokens < thresholds.prebake) return
  for (const island of islands) {
    if (island.tokens < tinyFloor) continue
    if (hasActiveLeftmostPrebake(blocks, island.startBlock, level + 1, toleranceFloor, input.activePrebakes)) return
    const selection = selectIslandPrefix(blocks, island, thresholds.prebake)
    if (selection.tokens < thresholds.prebake
      && !(island.sealed && island.tokens >= toleranceFloor)) continue
    promoteOrRequest(selection, false)
    return
  }
  if (replacePressure < thresholds.replace) return
  const fallback = islands.find(island => island.cards.length >= 2)
  if (fallback === undefined) return
  if (hasActiveLeftmostPrebake(blocks, fallback.startBlock, level + 1, 0, input.activePrebakes)) return
  promoteOrRequest({ startBlock: fallback.startBlock, endBlock: fallback.endBlock, tokens: fallback.tokens }, true)
}

function evaluateLevel1(
  prepared: PreparedSolve,
  actions: SolverAction[],
  prebakeRequests: PrebakeRequest[],
): void {
  evaluateFormalLayer(prepared, 1, actions, prebakeRequests)
}

function evaluateHigherLevel(
  prepared: PreparedSolve,
  level: number,
  actions: SolverAction[],
  prebakeRequests: PrebakeRequest[],
): void {
  evaluateFormalLayer(prepared, level, actions, prebakeRequests)
}

function finalizeDecision(
  prepared: PreparedSolve,
  actions: readonly SolverAction[],
  prebakeRequests: readonly PrebakeRequest[],
  deferredPendingBricks: number,
): SolverDecision {
  const {
    input, rules, blocks, lastCachedIdx, surfaceTokens, totalTokens,
    emergencyCeilingTokens, emergencyCeilingReached, layerTokens, lod1SegmentTokens,
  } = prepared
  const recomputedHotTokens = aggregateHotRecompute(actions, lastCachedIdx, input.nodeTokens)
  const readyArtifactIds = [...new Set(actions.flatMap(action =>
    action.artifact === undefined ? [] : [action.artifact.id]))]
  const layerTelemetry: SolverLayerTelemetry[] = [...layerTokens.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([level, tokens]) => {
      const thresholds = layerThresholds(rules, level)
      const pressure = level === 1 ? tokens + lod1SegmentTokens : tokens
      return {
        level,
        tokens,
        prebakeTokens: thresholds.prebake,
        replaceTokens: thresholds.replace,
        prebakeReached: tokens >= thresholds.prebake,
        replaceReached: pressure >= thresholds.replace,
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

/**
 * Evaluate one layer against an immutable surface snapshot. The caller owns
 * settlement order and commits: level 0 evaluates closed raw-turn folds
 * (LOD0->LOD1); level 1 evaluates the leftmost *formal* LOD1 prefix while
 * counting interim ctxlod-segment tokens only toward replace pressure;
 * level >= 2 audits only formal LODk cards.
 */
export function solveLevel(input: SolverInput, level: number): SolverDecision {
  if (!Number.isSafeInteger(level) || level < 0) {
    throw new RangeError('solver: level must be a non-negative safe integer')
  }
  const prepared = prepareSolve(input)
  const actions: SolverAction[] = []
  const prebakeRequests: PrebakeRequest[] = []
  const state = { deferredPendingBricks: 0 }
  if (level === 0) evaluateLevel0(prepared, actions, state)
  else if (level === 1) evaluateLevel1(prepared, actions, prebakeRequests)
  else evaluateHigherLevel(prepared, level, actions, prebakeRequests)
  return finalizeDecision(prepared, actions, prebakeRequests, state.deferredPendingBricks)
}

/**
 * Solve a deterministic projection against an immutable surface snapshot.
 * The caller owns atomic commits and uses indices relative to that snapshot.
 * Kept for backward compatibility: evaluates every layer on this one snapshot.
 */
export function solve(input: SolverInput): SolverDecision {
  const prepared = prepareSolve(input)
  const actions: SolverAction[] = []
  const prebakeRequests: PrebakeRequest[] = []
  const state = { deferredPendingBricks: 0 }
  evaluateLevel0(prepared, actions, state)
  const levels = new Set(prepared.blocks
    .filter(block => block.kind === 'artifact' && block.level >= 1 && block.interim !== true)
    .map(block => block.level))
  if ((prepared.layerTokens.get(1) ?? 0) > 0 || prepared.lod1SegmentTokens > 0) levels.add(1)
  for (const level of [...levels].sort((a, b) => a - b)) {
    if (level === 1) evaluateLevel1(prepared, actions, prebakeRequests)
    else evaluateHigherLevel(prepared, level, actions, prebakeRequests)
  }
  return finalizeDecision(prepared, actions, prebakeRequests, state.deferredPendingBricks)
}
