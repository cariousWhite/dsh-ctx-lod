import { describe, expect, it } from 'vitest'
import { formatFoldNotice, formatNoticeTokens } from '../src/core/fold-notice.js'

describe('fold notice display receipts', () => {
  it('formats the LOD1 formal archive receipt with coverage, compression and summary state', () => {
    expect(formatFoldNotice({
      level: 1,
      id: 'L1-3',
      sourceSpans: [[0, 9]],
      rawTokens: 185_000,
      cardTokens: 6_200,
      hasTurnSummary: true,
      gravityMerged: false,
    })).toBe('L1-3 · 覆盖 seq 0-9 · 18.5 万 tokens → 6.2 千 tokens，压缩 96.6% · 含趁热自总结 · 重力合并：无')
  })

  it('formats an interim segment receipt independently from formal L1 ids', () => {
    expect(formatFoldNotice({
      level: 1,
      id: 'S5-1',
      sourceSpans: [[20, 24]],
      rawTokens: 5_000,
      cardTokens: 1_500,
      hasTurnSummary: false,
      gravityMerged: true,
    })).toContain('S5-1 · 覆盖 seq 20-24 · 5.0 千 tokens → 1.5 千 tokens，压缩 70.0%')
    expect(formatFoldNotice({
      level: 1, id: 'S5-1', sourceSpans: [[20, 24]], rawTokens: 5_000, cardTokens: 1_500,
      hasTurnSummary: false, gravityMerged: true,
    })).toContain('重力合并：已消重')
  })

  it('formats a LOD2+ artifact receipt with its child-card range', () => {
    expect(formatFoldNotice({
      level: 2,
      id: 'L2-1',
      sourceSpans: [[0, 19], [30, 39]],
      rawTokens: 1_000_000,
      cardTokens: 12_345,
      gravityMerged: true,
      childCardIds: ['L1-1', 'L1-2', 'L1-9'],
    })).toBe('L2-1 · 覆盖 L1-1~L1-9（seq 0-39） · 100.0 万 tokens → 1.2 万 tokens，压缩 98.8% · 无趁热自总结 · 重力合并：已消重')
  })

  it('uses compact Chinese units without losing small token counts', () => {
    expect(formatNoticeTokens(0)).toBe('0 tokens')
    expect(formatNoticeTokens(999)).toBe('999 tokens')
    expect(formatNoticeTokens(1_250)).toBe('1.3 千 tokens')
    expect(formatNoticeTokens(15_000)).toBe('1.5 万 tokens')
  })
})
