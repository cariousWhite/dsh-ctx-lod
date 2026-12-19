/** Cordis host entry for dsh-ctx-lod (Phase 1). */

import type { Context } from '@deepseek-ai/cordis'
import type {} from '@deepseek-ai/dsh-agent'
import type {} from '@deepseek-ai/dsh-compaction'
import type {} from '@deepseek-ai/dsh-llm'
import type {} from '@deepseek-ai/dsh-session'
import type {} from '@deepseek-ai/dsh-tools'
import {
  SessionGuard,
  assertCompactionAutoDisabled,
  computeConfigHash,
  createOverflowBridge,
} from './guard.js'
import { createRecallTool } from './recall.js'
import { Orchestrator } from './orchestrator.js'
import { Lod2Baker } from './baker.js'
import { createExpTurnSummaryTool } from './exp-turn-summary.js'
import { DEFAULT_SOLVER_RULES, type SolverRules } from '../core/solver.js'
import { TurnSummarizer } from './turn-summarizer.js'
import type { ForkLookup, ForkPersistenceLike } from './fork-inheritance.js'
import { Config as ConfigSchema, liveConfig } from '../config.js'
import { mergeRecallUsageLedgers } from './usage-ledger.js'
import {
  contextLedgerProjectionDefinition,
  CONTEXT_LEDGER_PROJECTION_KEY,
} from './context-ledger.js'

export const name = 'ctxlod'
export const inject = ['tools', 'sessions', 'agents', 'llm'] as const
/** Native Schemastery config schema surfaced by DSH settings and plugin pages. */
export const Config = ConfigSchema

/** Phase 3B keeps the single default recursive mode and adds an optional paired summary route. */
export interface Config {
  readonly mode?: 'default'
  /** Optional explicit summary provider; must be paired with summaryModel. */
  readonly summaryProvider?: string
  /** Optional explicit summary model; must be paired with summaryProvider. */
  readonly summaryModel?: string
  /** Opt-in read-only experiment tool. Off by default; never changes fold policy. */
  readonly enableExpTools?: boolean
  /** LOD0 original-text background pre-bake line (default 150_000). */
  readonly lod0PrebakeTokens?: number
  /** LOD0 original-text front replacement line (default 200_000). */
  readonly lod0ReplaceTokens?: number
  /** LOD1 background pre-bake line (default 75_000). */
  readonly lod1PrebakeTokens?: number
  /** LOD1 front replacement line (default 100_000). */
  readonly lod1ReplaceTokens?: number
  /** Per-layer pre-bake line for LOD2 and above (default 35_000). */
  readonly lod2PlusPrebakeTokens?: number
  /** Per-layer replacement line for LOD2 and above (default 50_000). */
  readonly lod2PlusReplaceTokens?: number
  /** nonBodyTokens threshold for hot-prefix per-turn self-summary (default 80_000). */
  readonly turnSummaryThresholdTokens?: number
  /** Window fraction accepted as the physical emergency ceiling (default 0.85). */
  readonly emergencyCeilingRatio?: number
  /** Right-hand LOD meter track height in pixels (integer 8-48, default 16). */
  readonly lodMeterHeightPx?: number
}

interface NormalizedConfig {
  readonly mode: 'default'
  readonly summaryProvider?: string
  readonly summaryModel?: string
  readonly enableExpTools?: true
  readonly rules: SolverRules
  readonly lodMeterHeightPx: number
}

const CONFIG_KEYS: ReadonlySet<string> = new Set([
  'mode', 'summaryProvider', 'summaryModel', 'enableExpTools',
  'lod0PrebakeTokens', 'lod0ReplaceTokens',
  'lod1PrebakeTokens', 'lod1ReplaceTokens',
  'lod2PlusPrebakeTokens', 'lod2PlusReplaceTokens',
  'turnSummaryThresholdTokens', 'emergencyCeilingRatio',
  'lodMeterHeightPx',
])

function normalizedConfig(config: Config): NormalizedConfig {
  if (typeof config !== 'object' || config === null || Array.isArray(config)) {
    throw new RangeError('dsh-ctx-lod: config must be an object')
  }
  for (const key of Object.keys(config)) {
    if (!CONFIG_KEYS.has(key)) {
      throw new RangeError('dsh-ctx-lod: unsupported config key "' + key + '"')
    }
  }
  const mode = config.mode ?? 'default'
  if (mode !== 'default') throw new RangeError('dsh-ctx-lod: supports only mode "default"')
  const hasProvider = config.summaryProvider !== undefined
  const hasModel = config.summaryModel !== undefined
  if (hasProvider !== hasModel) {
    throw new RangeError('dsh-ctx-lod: summaryProvider and summaryModel must be configured together')
  }
  if (hasProvider && (typeof config.summaryProvider !== 'string' || config.summaryProvider.trim().length === 0
    || typeof config.summaryModel !== 'string' || config.summaryModel.trim().length === 0)) {
    throw new RangeError('dsh-ctx-lod: summaryProvider and summaryModel must be non-empty strings')
  }
  if (config.enableExpTools !== undefined && typeof config.enableExpTools !== 'boolean') {
    throw new RangeError('dsh-ctx-lod: enableExpTools must be a boolean')
  }
  const ratio = (name: string, value: unknown, fallback: number): number => {
    if (value === undefined) return fallback
    if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0 || value > 1) {
      throw new RangeError('dsh-ctx-lod: ' + name + ' must be a finite number in (0, 1]')
    }
    return value
  }
  const positive = (name: string, value: unknown, fallback: number): number => {
    if (value === undefined) return fallback
    if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
      throw new RangeError('dsh-ctx-lod: ' + name + ' must be a positive finite number')
    }
    return value
  }
  const meterHeight = (value: unknown): number => {
    if (value === undefined) return 16
    if (typeof value !== 'number' || !Number.isInteger(value) || value < 8 || value > 48) {
      throw new RangeError('dsh-ctx-lod: lodMeterHeightPx must be an integer in [8, 48]')
    }
    return value
  }
  if (config.turnSummaryThresholdTokens !== undefined
    && (typeof config.turnSummaryThresholdTokens !== 'number' || !Number.isFinite(config.turnSummaryThresholdTokens)
      || config.turnSummaryThresholdTokens < 0)) {
    throw new RangeError('dsh-ctx-lod: turnSummaryThresholdTokens must be a finite non-negative number')
  }
  const rules: SolverRules = {
    ...DEFAULT_SOLVER_RULES,
    lod0PrebakeTokens: positive('lod0PrebakeTokens', config.lod0PrebakeTokens, DEFAULT_SOLVER_RULES.lod0PrebakeTokens),
    lod0ReplaceTokens: positive('lod0ReplaceTokens', config.lod0ReplaceTokens, DEFAULT_SOLVER_RULES.lod0ReplaceTokens),
    lod1PrebakeTokens: positive('lod1PrebakeTokens', config.lod1PrebakeTokens, DEFAULT_SOLVER_RULES.lod1PrebakeTokens),
    lod1ReplaceTokens: positive('lod1ReplaceTokens', config.lod1ReplaceTokens, DEFAULT_SOLVER_RULES.lod1ReplaceTokens),
    lod2PlusPrebakeTokens: positive(
      'lod2PlusPrebakeTokens', config.lod2PlusPrebakeTokens, DEFAULT_SOLVER_RULES.lod2PlusPrebakeTokens,
    ),
    lod2PlusReplaceTokens: positive(
      'lod2PlusReplaceTokens', config.lod2PlusReplaceTokens, DEFAULT_SOLVER_RULES.lod2PlusReplaceTokens,
    ),
    turnSummaryThresholdTokens: config.turnSummaryThresholdTokens ?? DEFAULT_SOLVER_RULES.turnSummaryThresholdTokens,
    emergencyCeilingRatio: ratio(
      'emergencyCeilingRatio', config.emergencyCeilingRatio, DEFAULT_SOLVER_RULES.emergencyCeilingRatio,
    ),
  }
  for (const layer of ['lod0', 'lod1', 'lod2Plus'] as const) {
    const prebakeKey = (layer + 'PrebakeTokens') as
      | 'lod0PrebakeTokens' | 'lod1PrebakeTokens' | 'lod2PlusPrebakeTokens'
    const replaceKey = (layer + 'ReplaceTokens') as
      | 'lod0ReplaceTokens' | 'lod1ReplaceTokens' | 'lod2PlusReplaceTokens'
    if (rules[prebakeKey] > rules[replaceKey]) {
      throw new RangeError(
        'dsh-ctx-lod: ' + prebakeKey + ' must not exceed ' + replaceKey,
      )
    }
  }
  return {
    mode,
    ...(hasProvider
      ? {
          summaryProvider: (config.summaryProvider as string).trim(),
          summaryModel: (config.summaryModel as string).trim(),
        }
      : {}),
    ...(config.enableExpTools === true ? { enableExpTools: true as const } : {}),
    rules,
    // Display-only: deliberately excluded from computeConfigHash so tuning the
    // user meter height never invalidates an already managed session.
    lodMeterHeightPx: meterHeight(config.lodMeterHeightPx),
  }
}

export function apply(ctx: Context, rawConfig: Config = {}): void {
  // Fail closed before exposing any capability if an auto-enabled compactor is
  // already mounted. The bundle patch configures basic compaction with auto:false.
  assertCompactionAutoDisabled(ctx.get('compaction'))

  const resolvedConfig = normalizedConfig(liveConfig(rawConfig))
  // Experimental tool visibility is not a folding policy. Keeping it out of the
  // config hash avoids changing managed-session markers merely by switching it on.
  const configHash = computeConfigHash({
    mode: resolvedConfig.mode,
    rules: resolvedConfig.rules,
    ...(resolvedConfig.summaryProvider === undefined || resolvedConfig.summaryModel === undefined
      ? {}
      : {
          summaryProvider: resolvedConfig.summaryProvider,
          summaryModel: resolvedConfig.summaryModel,
        }),
  })
  const guard = new SessionGuard({
    configHash,
    logger: ctx.logger,
    appendRecord: undefined,
  })
  const forkLookup: ForkLookup = {
    resolveSession: sessionId => ctx.sessions.get(sessionId as Parameters<typeof ctx.sessions.get>[0]),
    listSessions: () => ctx.sessions.list(),
    getPersistence: () => {
      try {
        const getter = (ctx as unknown as { get?: (name: string) => unknown }).get
        const service = typeof getter === 'function'
          ? getter.call(ctx, 'sessionPersistence')
          : (ctx as unknown as { sessionPersistence?: unknown }).sessionPersistence
        return service as ForkPersistenceLike | undefined
      } catch {
        return undefined
      }
    },
  }
  const baker = new Lod2Baker(ctx, {
    guard,
    logger: ctx.logger,
    getProjections: () => ctx.sessions.messageProjections,
    resolveSession: sessionId => ctx.sessions.get(sessionId as Parameters<typeof ctx.sessions.get>[0]),
    forkLookup,
    ...(resolvedConfig.summaryProvider !== undefined && resolvedConfig.summaryModel !== undefined
      ? { route: { provider: resolvedConfig.summaryProvider, model: resolvedConfig.summaryModel } }
      : {}),
  })
  let orchestrator: Orchestrator | undefined
  const turnSummarizer = new TurnSummarizer(ctx, {
    guard,
    configHash,
    logger: ctx.logger,
    getProjections: () => ctx.sessions.messageProjections,
    getCalibrator: session => orchestrator?.calibratorOf(session),
    thresholdTokens: resolvedConfig.rules.turnSummaryThresholdTokens,
    lod0PrebakeTokens: resolvedConfig.rules.lod0PrebakeTokens,
    forkLookup,
  })
  orchestrator = new Orchestrator(ctx, {
    configHash,
    guard,
    logger: ctx.logger,
    artifactSource: baker,
    brickSource: turnSummarizer,
    solverRules: resolvedConfig.rules,
    onPrebakeRequest: (request, trigger) => {
      return baker.submit(request, trigger).admission
    },
  })
  let tornDown = false
  const disposers: (() => void)[] = []

  disposers.push(ctx.effect(() => ctx.tools.register(createRecallTool({
    onRecalled: ({ session, returnedSeqs, result }) => {
      const cardSpans = result.events.flatMap(event =>
        event.card === undefined ? [] : [event.card.sourceSpans])
      orchestrator.recordRecall(session, returnedSeqs, cardSpans)
    },
    backgroundTasks: session => [
      ...baker.listTasks(String(session.id)),
      ...turnSummarizer.listTasks(String(session.id)),
    ],
    diagnostics: session => orchestrator.diagnostics(String(session.id)),
    usageLedger: session => mergeRecallUsageLedgers(
      turnSummarizer.usageLedgerSnapshot(String(session.id)),
      baker.usageLedgerSnapshot(String(session.id)),
    ),
  })), 'ctxlod.ctx_recall'))
  if (resolvedConfig.enableExpTools === true) {
    disposers.push(ctx.effect(() => ctx.tools.register(createExpTurnSummaryTool({
      llm: ctx.llm,
      getMessageProjections: () => ctx.sessions.messageProjections,
    })), 'ctxlod.ctx_exp_turn_summary'))
  }
  guard.attach(ctx)
  orchestrator.attach(ctx)
  turnSummarizer.attach(ctx)
  baker.attach(ctx)
  disposers.push(() => baker.dispose())
  disposers.push(() => orchestrator.dispose())
  disposers.push(() => turnSummarizer.dispose())
  disposers.push(() => guard.dispose())

  ctx.effect(() => () => {
    tornDown = true
    for (const dispose of disposers.splice(0)) {
      try { dispose() } catch { /* teardown is best-effort */ }
    }
  }, 'ctxlod.lifecycle')

  // Existing live agents predate agent/created for this plugin; classify them now.
  for (const agent of ctx.agents.list()) void guard.registerAgent(agent)

  // Optional service: profiles without a compaction backend still run ctx_recall.
  // If basic compaction appears later, enforce auto:false again and install the
  // single provider-confirmed overflow bridge only when auto is truly disabled.
  ctx.inject(['compaction'], (compactionCtx) => {
    if (tornDown) return
    const compaction = compactionCtx.compaction
    try {
      assertCompactionAutoDisabled(compaction)
    } catch (error: unknown) {
      tornDown = true
      for (const dispose of disposers.splice(0)) {
        try { dispose() } catch { /* rollback is best-effort */ }
      }
      throw error
    }
    compactionCtx.on('agent/request-error', createOverflowBridge(compaction, ctx.logger))
  })

  // Optional rc4 Host integration: publish a read-only view of the current
  // surface by ctxlod level. Older profiles without sessionProjections keep
  // all existing behavior and the Client panels simply render nothing.
  ctx.inject(['sessionProjections'], (projectionCtx) => {
    if (tornDown) return
    const registrar = (projectionCtx as unknown as {
      sessionProjections?: {
        register(definition: typeof contextLedgerProjectionDefinition): Promise<unknown>
      }
    }).sessionProjections
    if (registrar === undefined || typeof registrar.register !== 'function') return
    let active = true
    let disposeHandle: (() => void) | undefined
    const release = (): void => {
      active = false
      const dispose = disposeHandle
      disposeHandle = undefined
      if (dispose !== undefined) dispose()
    }
    // The service can be reloaded independently of this plugin. Bind the
    // handle to the injected child scope rather than the plugin-wide
    // disposer list so that a projection is never left registered with an
    // already-disposed service context.
    if (typeof projectionCtx.effect === 'function') {
      projectionCtx.effect(() => release, 'ctxlod: ctxlodLayers')
    } else {
      disposers.push(release)
    }
    void (async () => {
      try {
        const registered = await registrar.register(contextLedgerProjectionDefinition) as {
          dispose?: () => Promise<void>
        }
        const dispose = typeof registered?.dispose === 'function'
          ? () => { void Promise.resolve(registered.dispose!()).catch(() => {}) }
          : undefined
        if (dispose === undefined) return
        if (!active || tornDown) {
          dispose()
          return
        }
        disposeHandle = dispose
      } catch (error: unknown) {
        ctx.logger.warn(
          'dsh-ctx-lod: could not register ' + CONTEXT_LEDGER_PROJECTION_KEY
          + ': ' + (error instanceof Error ? error.message : String(error)),
        )
      }
    })()
  })
}

export * from './guard.js'
export * from './recall.js'
export * from './commit.js'
export * from './orchestrator.js'
export * from './baker.js'
export * from './exp-turn-summary.js'
export * from './hot-prefix.js'
export * from './turn-summarizer.js'
export * from './task-registry.js'
export * from './context-ledger.js'
export * from '../core/solver.js'
export * from '../core/token-calibrator.js'
export * from '../core/lod1.js'
export * from '../core/lod2.js'
export * from '../core/spans.js'
export * from '../core/tokens.js'
export * from '../core/tools-anchor.js'
export * from '../core/transcript.js'
export * from '../core/turn-summary.js'
export * from '../types.js'
export { liveConfig } from '../config.js'
