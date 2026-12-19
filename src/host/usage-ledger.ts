/**
 * In-memory per-session accounting for background summary LLM calls.
 *
 * Nothing here is written to the session log: the ledger is intentionally
 * ephemeral and is surfaced only by `ctx_recall({ list: true })`.
 */
import type { TokenUsage } from '@deepseek-ai/dsh-llm'
import type { RecallUsageBucket, RecallUsageLedger } from '../types.js'

export type RecallUsageCategory = 'turn-summary' | 'segment-summary' | 'lod2-plus'
export type { RecallUsageBucket, RecallUsageLedger } from '../types.js'

export interface UsageRecordOptions {
  readonly hotPrefix?: boolean
  readonly coldFallback?: boolean
}

function emptyBucket(): RecallUsageBucket {
  return {
    calls: 0,
    succeeded: 0,
    failed: 0,
    inputTokens: 0,
    cacheReadTokens: 0,
    cacheWriteTokens: 0,
    outputTokens: 0,
    hotPrefixHits: 0,
    coldFallbacks: 0,
  }
}

export function emptyRecallUsageLedger(): RecallUsageLedger {
  return {
    turnSummary: emptyBucket(),
    segmentSummary: emptyBucket(),
    lod2Plus: emptyBucket(),
    total: emptyBucket(),
  }
}

function finite(value: number | undefined): number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : 0
}

function addUsage(
  bucket: RecallUsageBucket,
  usage: TokenUsage | undefined,
  success: boolean,
  options: UsageRecordOptions,
): void {
  bucket.calls += 1
  if (success) bucket.succeeded += 1
  else bucket.failed += 1
  bucket.inputTokens += finite(usage?.inputTokens)
  bucket.cacheReadTokens += finite(usage?.cacheReadTokens)
  bucket.cacheWriteTokens += finite(usage?.cacheWriteTokens)
  bucket.outputTokens += finite(usage?.outputTokens)
  if (options.hotPrefix === true && success) bucket.hotPrefixHits += 1
  if (options.coldFallback === true) bucket.coldFallbacks += 1
}

/** Mutable per-instance accumulator owned by a baker or summarizer. */
export class UsageLedger {
  private readonly sessions = new Map<string, RecallUsageLedger>()

  record(
    sessionId: string,
    category: RecallUsageCategory,
    usage: TokenUsage | undefined,
    success: boolean,
    options: UsageRecordOptions = {},
  ): void {
    let ledger = this.sessions.get(sessionId)
    if (ledger === undefined) {
      ledger = emptyRecallUsageLedger()
      this.sessions.set(sessionId, ledger)
    }
    const key = category === 'turn-summary' ? 'turnSummary'
      : category === 'segment-summary' ? 'segmentSummary' : 'lod2Plus'
    addUsage(ledger[key], usage, success, options)
    addUsage(ledger.total, usage, success, options)
  }

  snapshot(sessionId: string): RecallUsageLedger {
    const ledger = this.sessions.get(sessionId)
    return ledger === undefined ? emptyRecallUsageLedger() : cloneLedger(ledger)
  }

  clear(sessionId: string): void {
    this.sessions.delete(sessionId)
  }
}

function cloneBucket(bucket: RecallUsageBucket): RecallUsageBucket {
  return { ...bucket }
}

export function cloneLedger(ledger: RecallUsageLedger): RecallUsageLedger {
  return {
    turnSummary: cloneBucket(ledger.turnSummary),
    segmentSummary: cloneBucket(ledger.segmentSummary),
    lod2Plus: cloneBucket(ledger.lod2Plus),
    total: cloneBucket(ledger.total),
  }
}

/** Add two independent service snapshots into one recall ledger. */
export function mergeRecallUsageLedgers(...ledgers: readonly RecallUsageLedger[]): RecallUsageLedger {
  const result = emptyRecallUsageLedger()
  const add = (target: RecallUsageBucket, source: RecallUsageBucket): void => {
    target.calls += source.calls
    target.succeeded += source.succeeded
    target.failed += source.failed
    target.inputTokens += source.inputTokens
    target.cacheReadTokens += source.cacheReadTokens
    target.cacheWriteTokens += source.cacheWriteTokens
    target.outputTokens += source.outputTokens
    target.hotPrefixHits += source.hotPrefixHits
    target.coldFallbacks += source.coldFallbacks
  }
  for (const ledger of ledgers) {
    add(result.turnSummary, ledger.turnSummary)
    add(result.segmentSummary, ledger.segmentSummary)
    add(result.lod2Plus, ledger.lod2Plus)
    add(result.total, ledger.total)
  }
  return result
}
