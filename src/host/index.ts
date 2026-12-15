/** Cordis host entry for dsh-ctx-lod (Phase 1). */

import type { Context } from '@deepseek-ai/cordis'
import type {} from '@deepseek-ai/dsh-agent'
import type {} from '@deepseek-ai/dsh-compaction'
import type {} from '@deepseek-ai/dsh-session'
import type {} from '@deepseek-ai/dsh-system-prompt'
import type {} from '@deepseek-ai/dsh-tools'
import {
  SessionGuard,
  assertCompactionAutoDisabled,
  computeConfigHash,
  createOverflowBridge,
} from './guard.js'
import { registerRecallPrompt } from './prompt.js'
import { createRecallTool } from './recall.js'

export const name = 'ctxlod'
export const inject = ['tools', 'systemPrompt', 'sessions', 'agents'] as const

/** Phase 1 takes no tunable config; config is hashed into the session marker. */
export type Config = Record<string, never>

export function apply(ctx: Context, config: Config = {}): void {
  // Fail closed before exposing any capability if an auto-enabled compactor is
  // already mounted. The bundle patch configures basic compaction with auto:false.
  assertCompactionAutoDisabled(ctx.get('compaction'))

  const guard = new SessionGuard({
    configHash: computeConfigHash(config),
    logger: ctx.logger,
    appendRecord: undefined,
  })
  let tornDown = false
  const disposers: (() => void)[] = []

  disposers.push(ctx.effect(() => ctx.tools.register(createRecallTool()), 'ctxlod.ctx_recall'))
  disposers.push(registerRecallPrompt(ctx, session => guard.isManaged(session)))
  guard.attach(ctx)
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
}

export * from './guard.js'
export * from './prompt.js'
export * from './recall.js'
export * from './commit.js'
export * from '../core/lod1.js'
export * from '../core/spans.js'
export * from '../core/tokens.js'
export * from '../core/tools-anchor.js'
export * from '../core/transcript.js'
export * from '../types.js'
