/**
 * Deterministic one-line receipts persisted beside a formal fold. The Client
 * conversation projection renders them as a user-visible receipt card; they
 * are not part of the model-visible Markdown body.
 */

export interface FoldNoticeInput {
  readonly level: number
  /** Official card id for formal folds, or segmentId for interim segments. */
  readonly id: string
  readonly sourceSpans: readonly (readonly [number, number])[]
  readonly rawTokens: number
  readonly cardTokens: number
  readonly hasTurnSummary?: boolean
  /** True when this commit merged/retired intervening system messages. */
  readonly gravityMerged?: boolean
  /** Direct child card ids, when this is a higher-LOD fold. */
  readonly childCardIds?: readonly string[]
}

/** Compact token count in Chinese units (e.g. 18.5 万, 6.2 千). */
export function formatNoticeTokens(tokens: number): string {
  const value = Number.isFinite(tokens) && tokens > 0 ? tokens : 0
  if (value >= 100_000_000) return (value / 100_000_000).toFixed(1) + ' 亿 tokens'
  if (value >= 10_000) return (value / 10_000).toFixed(1) + ' 万 tokens'
  if (value >= 1_000) return (value / 1_000).toFixed(1) + ' 千 tokens'
  return String(Math.round(value)) + ' tokens'
}

/** Minimum/maximum over normalized raw spans. */
export function noticeSeqRange(spans: readonly (readonly [number, number])[]): string | undefined {
  let min = Number.POSITIVE_INFINITY
  let max = Number.NEGATIVE_INFINITY
  for (const span of spans) {
    const start = span[0]
    const end = span[1]
    if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end < start) continue
    min = Math.min(min, start)
    max = Math.max(max, end)
  }
  return Number.isFinite(min) && Number.isFinite(max) ? String(min) + '-' + String(max) : undefined
}

/**
 * Build the DSH `notice` form's collapsed summary. The full native Markdown
 * card remains in `message.content`; this metadata only explains the receipt.
 */
export function formatFoldNotice(input: FoldNoticeInput): string {
  const id = input.id.trim() || ('L' + String(input.level))
  const seqRange = noticeSeqRange(input.sourceSpans)
  const parts: string[] = [id]
  const children = (input.childCardIds ?? []).filter(child => typeof child === 'string' && child.length > 0)
  if (children.length > 0) {
    const first = children[0] as string
    const last = children[children.length - 1] as string
    parts.push('覆盖 ' + (first === last ? first : first + '~' + last)
      + (seqRange === undefined ? '' : '（seq ' + seqRange + '）'))
  } else if (seqRange !== undefined) {
    parts.push('覆盖 seq ' + seqRange)
  }
  const raw = Number.isFinite(input.rawTokens) && input.rawTokens > 0 ? input.rawTokens : 0
  const card = Number.isFinite(input.cardTokens) && input.cardTokens > 0 ? input.cardTokens : 0
  const ratio = raw > 0 ? Math.max(0, Math.min(100, (1 - card / raw) * 100)) : 0
  parts.push(formatNoticeTokens(raw) + ' → ' + formatNoticeTokens(card)
    + '，压缩 ' + ratio.toFixed(1) + '%')
  if (input.level === 1) parts.push(input.hasTurnSummary === true ? '含趁热自总结' : '无趁热自总结')
  parts.push(input.gravityMerged === true ? '重力合并：已消重' : '重力合并：无')
  return parts.join(' · ')
}
