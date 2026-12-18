import { describe, expect, it } from 'vitest'
import {
  DEFAULT_CALIBRATION_WINDOW,
  TokenCalibrator,
} from '../src/core/token-calibrator.js'
import type { TokenUsage } from '@deepseek-ai/dsh-llm'

function usage(
  inputTokens: number,
  cacheReadTokens = 0,
  cacheWriteTokens = 0,
  outputTokens = 0,
): TokenUsage {
  return { inputTokens, cacheReadTokens, cacheWriteTokens, outputTokens }
}

describe('TokenCalibrator', () => {
  it('uses three-class character weights and the calibrated ratio', () => {
    const calibrator = new TokenCalibrator({ minWeightedUnits: 1, windowSize: 7 })
    // 'abc' => 0.84, '中' => 0.65, '12' => 0.90; ceil(2.39) = 3.
    expect(calibrator.weigh('abc中12')).toBeCloseTo(2.39, 8)
    expect(calibrator.priceText('abc中12')).toBe(3)
    calibrator.observe({ weightedUnits: 100, imageCount: 0, usage: usage(200) })
    expect(calibrator.k).toBe(2)
    expect(calibrator.priceText('abc中12')).toBe(Math.ceil(2.39 * 2))
    expect(calibrator.priceMeasured(10)).toBe(20)
  })

  it('uses a sliding window median so one outlier cannot move k', () => {
    const calibrator = new TokenCalibrator({ windowSize: 5, minWeightedUnits: 1 })
    for (const ratio of [1, 1, 1, 100]) {
      calibrator.observe({ weightedUnits: 100, imageCount: 0, usage: usage(100 * ratio) })
    }
    expect(calibrator.k).toBe(1)
    calibrator.observe({ weightedUnits: 100, imageCount: 0, usage: usage(100 * 100) })
    expect(calibrator.k).toBe(1)
    for (let index = 0; index < 3; index += 1) {
      calibrator.observe({ weightedUnits: 100, imageCount: 0, usage: usage(300) })
    }
    expect(calibrator.k).toBe(3 <= 2 ? 3 : 2)
    expect(calibrator.telemetry().validSamples).toBe(5)
  })

  it('clamps k to the configured safe range', () => {
    const low = new TokenCalibrator({ minWeightedUnits: 1, windowSize: 7, kMin: 0.5, kMax: 2 })
    low.observe({ weightedUnits: 100, imageCount: 0, usage: usage(1) })
    expect(low.k).toBe(0.5)
    const high = new TokenCalibrator({ minWeightedUnits: 1, windowSize: 7, kMin: 0.5, kMax: 2 })
    high.observe({ weightedUnits: 100, imageCount: 0, usage: usage(100000) })
    expect(high.k).toBe(2)
  })

  it('subtracts image estimates before measuring the text ratio', () => {
    const calibrator = new TokenCalibrator({
      windowSize: 7,
      minWeightedUnits: 1,
      imageTokens: 100,
      kMin: 0.5,
      kMax: 3,
    })
    calibrator.observe({ weightedUnits: 400, imageCount: 2, usage: usage(1000) })
    // residual = 1000 - 200 = 800; ratio = 2.
    expect(calibrator.k).toBe(2)
  })

  it('ignores short, zero-residual, or invalid-weight samples without throwing', () => {
    const calibrator = new TokenCalibrator({ windowSize: 7 })
    expect(calibrator.observe({ weightedUnits: 3, imageCount: 0, usage: usage(100) })).toBe(false)
    expect(calibrator.telemetry().validSamples).toBe(0)
    expect(calibrator.k).toBe(1)
    expect(calibrator.observe({ weightedUnits: 100, imageCount: 2, usage: usage(100) })).toBe(false)
    expect(calibrator.telemetry().validSamples).toBe(0)
    expect(calibrator.observe({ weightedUnits: 100, imageCount: 0, usage: usage(0) })).toBe(false)
    expect(calibrator.telemetry().validSamples).toBe(0)
    expect(calibrator.observe({ weightedUnits: 100, imageCount: 0, usage: usage(150) })).toBe(true)
    expect(calibrator.telemetry().validSamples).toBe(1)
    expect(calibrator.k).toBeGreaterThan(1)
  })

  it('reports disjoint cache telemetry and recall health independently', () => {
    const calibrator = new TokenCalibrator({ windowSize: 7, minWeightedUnits: 1 })
    calibrator.noteRecall()
    calibrator.observe({
      weightedUnits: 100,
      imageCount: 0,
      usage: usage(100, 300, 100, 50),
    })
    let telemetry = calibrator.telemetry()
    expect(telemetry.cacheHitRate).toBeCloseTo(0.75, 10)
    expect(telemetry.billedCacheRatio).toBeCloseTo(0.6, 10)
    expect(telemetry.recallCalls).toBe(1)
    expect(telemetry.recalledRequests).toBe(1)
    expect(telemetry.observedRequests).toBe(1)
    expect(telemetry.recallRate).toBe(1)
    expect(telemetry.lastUsage).toEqual(usage(100, 300, 100, 50))

    calibrator.observe({
      weightedUnits: 100,
      imageCount: 0,
      usage: usage(50, 0, 50, 5),
    })
    telemetry = calibrator.telemetry()
    expect(telemetry.cacheHitRate).toBe(0)
    expect(telemetry.billedCacheRatio).toBe(0)
    expect(telemetry.recallRate).toBe(0.5)
  })

  it('returns zero rates instead of NaN for empty denominators', () => {
    const calibrator = new TokenCalibrator()
    expect(calibrator.telemetry()).toMatchObject({
      k: 1,
      cacheHitRate: 0,
      billedCacheRatio: 0,
      recallRate: 0,
      observedRequests: 0,
    })
    calibrator.observe({ weightedUnits: 100, imageCount: 0, usage: usage(0, 0, 0, 0) })
    expect(calibrator.telemetry().cacheHitRate).toBe(0)
    expect(calibrator.telemetry().billedCacheRatio).toBe(0)
  })

  it('validates window size and safe ratio settings', () => {
    expect(() => new TokenCalibrator({ windowSize: 4 })).toThrow(RangeError)
    expect(() => new TokenCalibrator({ windowSize: 8 })).toThrow(RangeError)
    expect(() => new TokenCalibrator({ kMin: 3, kMax: 2 })).toThrow(RangeError)
    expect(() => new TokenCalibrator({ kMin: 0 })).toThrow(RangeError)
    expect(DEFAULT_CALIBRATION_WINDOW).toBe(7)
  })
})
