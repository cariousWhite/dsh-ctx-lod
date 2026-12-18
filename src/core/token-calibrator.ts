/**
 * Route-local token calibration: character-class weighting plus a sliding
 * median of provider usage ratios, with disjoint cache telemetry.
 */

import type { TokenUsage } from '@deepseek-ai/dsh-llm'
import { weightedTokens } from './tokens.js'

export const DEFAULT_CALIBRATION_WINDOW = 7
export const DEFAULT_IMAGE_TOKEN_ESTIMATE = 256
export const DEFAULT_K_MIN = 0.5
export const DEFAULT_K_MAX = 2.0
export const DEFAULT_MIN_WEIGHTED_UNITS = 32

export interface TokenCalibratorOptions {
  readonly windowSize?: number
  readonly imageTokens?: number
  readonly kMin?: number
  readonly kMax?: number
  readonly minWeightedUnits?: number
}

export interface CalibrationObservation {
  /** Unrounded character-class units for the complete model-visible request. */
  readonly weightedUnits: number
  /** Image occurrences in that request, excluded before calibration. */
  readonly imageCount: number
  /** Real provider accounting; the three input buckets are disjoint. */
  readonly usage: TokenUsage
}

export interface CalibratorTelemetry {
  readonly k: number
  readonly windowSize: number
  readonly validSamples: number
  readonly cacheHitRate: number
  readonly billedCacheRatio: number
  readonly recallRate: number
  readonly recallCalls: number
  readonly recalledRequests: number
  readonly observedRequests: number
  readonly lastUsage?: TokenUsage
}

function finiteNonNegative(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0
}

function ratio(numerator: number, denominator: number): number {
  return denominator > 0 ? numerator / denominator : 0
}

function validateUsage(value: TokenUsage): {
  input: number
  output: number
  cacheRead: number
  cacheWrite: number
} {
  if (!finiteNonNegative(value.inputTokens) || !finiteNonNegative(value.outputTokens)) {
    throw new RangeError('token-calibrator: inputTokens and outputTokens must be finite non-negative numbers')
  }
  const cacheRead = value.cacheReadTokens ?? 0
  const cacheWrite = value.cacheWriteTokens ?? 0
  if (!finiteNonNegative(cacheRead) || !finiteNonNegative(cacheWrite)) {
    throw new RangeError('token-calibrator: cacheReadTokens and cacheWriteTokens must be finite non-negative numbers')
  }
  return { input: value.inputTokens, output: value.outputTokens, cacheRead, cacheWrite }
}

function median(values: readonly number[]): number {
  const sorted = [...values].sort((a, b) => a - b)
  const middle = Math.floor(sorted.length / 2)
  if (sorted.length % 2 === 1) return sorted[middle] as number
  return ((sorted[middle - 1] as number) + (sorted[middle] as number)) / 2
}

/**
 * One calibrator per managed session. It never throws on ordinary zero/short
 * requests: those simply do not enter the ratio window.
 */
export class TokenCalibrator {
  readonly windowSize: number
  readonly imageTokens: number
  readonly kMin: number
  readonly kMax: number
  readonly minWeightedUnits: number

  private readonly ratios: number[] = []
  private factor = 1
  private cacheHit = 0
  private billedCache = 0
  private lastUsage: TokenUsage | undefined
  private recallCalls = 0
  private recalledRequests = 0
  private observedRequests = 0
  private pendingRecall = false

  constructor(options: TokenCalibratorOptions = {}) {
    const windowSize = options.windowSize ?? DEFAULT_CALIBRATION_WINDOW
    if (!Number.isInteger(windowSize) || windowSize < 5 || windowSize > 7) {
      throw new RangeError('token-calibrator: windowSize must be an integer from 5 through 7')
    }
    const imageTokens = options.imageTokens ?? DEFAULT_IMAGE_TOKEN_ESTIMATE
    const kMin = options.kMin ?? DEFAULT_K_MIN
    const kMax = options.kMax ?? DEFAULT_K_MAX
    const minWeightedUnits = options.minWeightedUnits ?? DEFAULT_MIN_WEIGHTED_UNITS
    if (!finiteNonNegative(imageTokens)) throw new RangeError('token-calibrator: imageTokens must be finite and non-negative')
    if (!finiteNonNegative(kMin) || !finiteNonNegative(kMax) || kMin <= 0 || kMax < kMin) {
      throw new RangeError('token-calibrator: kMin/kMax must be positive with kMin <= kMax')
    }
    if (!finiteNonNegative(minWeightedUnits) || minWeightedUnits <= 0) {
      throw new RangeError('token-calibrator: minWeightedUnits must be positive')
    }
    this.windowSize = windowSize
    this.imageTokens = imageTokens
    this.kMin = kMin
    this.kMax = kMax
    this.minWeightedUnits = minWeightedUnits
  }

  /** Current route ratio, median-clamped to [kMin, kMax]. */
  get k(): number {
    return this.factor
  }

  /**
   * Restore a previously persisted stable route ratio after restart. The
   * value is clamped to the configured bounds like any observed median; an
   * invalid persisted value is ignored so a corrupt sidecar's calibration
   * field can never poison pricing.
   */
  restoreFactor(value: unknown): boolean {
    if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) return false
    this.factor = Math.min(this.kMax, Math.max(this.kMin, value))
    return true
  }

  /** Unrounded three-class character weight for arbitrary text. */
  weigh(text: string): number {
    return weightedTokens(text)
  }

  /** Price unrounded weighted units with the current calibrated ratio. */
  priceUnits(units: number): number {
    if (!Number.isFinite(units) || units <= 0) return 0
    return Math.ceil(units * this.factor)
  }

  /** Price text using the three classes and current route ratio. */
  priceText(text: string): number {
    return this.priceUnits(weightedTokens(text))
  }

  /**
   * Price a previously measured heuristic card/base token count. Useful for
   * frozen LOD1 `source.cardTokens`, whose character weights were already
   * rounded once at render time.
   */
  priceMeasured(baseTokens: number): number {
    return this.priceUnits(baseTokens)
  }

  /**
   * Record one completed main-loop request. Usage always refreshes cache
   * telemetry; only sufficiently large text residuals enter the k window.
   */
  observe(observation: CalibrationObservation): boolean {
    const usage = validateUsage(observation.usage)
    this.observedRequests += 1
    if (this.pendingRecall) {
      this.recalledRequests += 1
      this.pendingRecall = false
    }

    const billed = usage.input + usage.cacheRead + usage.cacheWrite
    this.cacheHit = ratio(usage.cacheRead, usage.input + usage.cacheRead)
    this.billedCache = ratio(usage.cacheRead, billed)
    this.lastUsage = { ...observation.usage }

    const weighted = observation.weightedUnits
    const imageCount = observation.imageCount
    if (!Number.isFinite(weighted) || weighted < this.minWeightedUnits) return false
    if (!Number.isInteger(imageCount) || imageCount < 0) {
      throw new RangeError('token-calibrator: imageCount must be a non-negative integer')
    }
    const residual = billed - imageCount * this.imageTokens
    if (residual <= 0) return false
    const sample = residual / weighted
    if (!Number.isFinite(sample) || sample <= 0) return false
    this.ratios.push(sample)
    while (this.ratios.length > this.windowSize) this.ratios.shift()
    const clamped = Math.min(this.kMax, Math.max(this.kMin, median(this.ratios)))
    this.factor = clamped
    return true
  }

  /** Mark one successfully executed ctx_recall call. */
  noteRecall(): void {
    this.recallCalls += 1
    this.pendingRecall = true
  }

  /** Current rates and calibration state. */
  telemetry(): CalibratorTelemetry {
    return {
      k: this.factor,
      windowSize: this.windowSize,
      validSamples: this.ratios.length,
      cacheHitRate: this.cacheHit,
      billedCacheRatio: this.billedCache,
      recallRate: ratio(this.recalledRequests, this.observedRequests),
      recallCalls: this.recallCalls,
      recalledRequests: this.recalledRequests,
      observedRequests: this.observedRequests,
      ...(this.lastUsage === undefined ? {} : { lastUsage: { ...this.lastUsage } }),
    }
  }
}
