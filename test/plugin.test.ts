import { describe, expect, it, vi } from 'vitest'
import { readFileSync } from 'node:fs'
import { CompactionConflictError } from '../src/host/guard.js'
import { Orchestrator, apply, inject, name } from '../src/host/index.js'
import { FakeSession, fakeAgent, userEvent } from './fixtures.js'

function createPluginContext(compaction?: unknown, liveAgents: any[] = []): any {
  const tools: any[] = []
  const sections: any[] = []
  const listeners = new Map<string, Function[]>()
  const compListeners = new Map<string, Function[]>()
  const cleanups: (() => void)[] = []
  let active = true

  const effect = (callback: () => any) => {
    const cleanup = callback()
    let done = false
    const dispose = () => {
      if (done) return
      done = true
      if (typeof cleanup === 'function') cleanup()
    }
    if (typeof cleanup === 'function') cleanups.push(dispose)
    return () => {
      if (!done && cleanup === undefined) done = true
      dispose()
    }
  }

  const ctx: any = {
    logger: { warn() {} },
    tools: {
      register(tool: any) {
        tools.push(tool)
        return () => { const index = tools.indexOf(tool); if (index >= 0) tools.splice(index, 1) }
      },
    },
    systemPrompt: {
      section(section: any) {
        sections.push(section)
        return () => { const index = sections.indexOf(section); if (index >= 0) sections.splice(index, 1) }
      },
    },
    agents: { list: () => liveAgents },
    get(service: string) { return service === 'compaction' ? compaction : undefined },
    effect,
    on(event: string, listener: Function) {
      const list = listeners.get(event) ?? []
      list.push(listener)
      listeners.set(event, list)
      return () => { const i = list.indexOf(listener); if (i >= 0) list.splice(i, 1) }
    },
    inject(deps: string[], callback: (child: any) => void) {
      if (compaction !== undefined && deps.includes('compaction')) {
        callback({
          compaction,
          on(event: string, listener: Function) {
            const list = compListeners.get(event) ?? []
            list.push(listener)
            compListeners.set(event, list)
            return () => {}
          },
        })
      }
    },
    async emit(event: string, ...args: any[]) {
      for (const listener of [...(listeners.get(event) ?? [])]) await listener(...args)
    },
    dispose() {
      active = false
      for (const cleanup of cleanups.splice(0)) cleanup()
    },
    get active() { return active },
  }
  return { ctx, tools, sections, listeners, compListeners }
}

describe('Cordis host entry', () => {
  it('declares the DSH engine range and a bundle patch that disables native auto compaction', () => {
    const pkg = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8'))
    expect(pkg.engines.dsh).toBe('^0.3.0-rc.2')
    expect(pkg.dsh.bundle.patch).toBe('./cordis.patch.yml')
    expect(pkg.files).toContain('templates')
    const patch = readFileSync(new URL('../cordis.patch.yml', import.meta.url), 'utf8')
    expect(patch).toContain('- id: ctxlod')
    expect(patch).toContain("name: 'dsh-ctx-lod'")
    expect(patch).toContain('- id: compaction-basic')
    expect(patch).toContain('auto: false')
  })

  it('declares the expected plugin name and required services', () => {
    expect(name).toBe('ctxlod')
    expect(inject).toEqual(['tools', 'sessions', 'agents', 'llm'])
  })

  it('accepts the default recursive mode and rejects unsupported modes', () => {
    const { ctx } = createPluginContext()
    expect(() => apply(ctx, { mode: 'default' })).not.toThrow()
    ctx.dispose()
    const rejected = createPluginContext()
    expect(() => apply(rejected.ctx, { mode: 'precision-first' as never })).toThrow(RangeError)
    expect(rejected.tools).toEqual([])
  })

  it('accepts only a complete non-empty paired summary route', () => {
    const accepted = createPluginContext()
    expect(() => apply(accepted.ctx, {
      summaryProvider: 'summary-provider',
      summaryModel: 'summary-model',
    })).not.toThrow()
    accepted.ctx.dispose()

    for (const config of [
      { summaryProvider: 'summary-provider' },
      { summaryModel: 'summary-model' },
      { summaryProvider: '', summaryModel: 'summary-model' },
      { summaryProvider: 'summary-provider', summaryModel: '' },
      { unknown: true },
    ]) {
      const rejected = createPluginContext()
      expect(() => apply(rejected.ctx, config as never)).toThrow(RangeError)
      expect(rejected.tools).toEqual([])
      expect(rejected.sections).toEqual([])
    }
  })

  it('accepts SPEC v3 explicit per-layer thresholds and rejects legacy small-window scaling keys', () => {
    const accepted = createPluginContext()
    expect(() => apply(accepted.ctx, {
      lod0PrebakeTokens: 150_000,
      lod0ReplaceTokens: 200_000,
      lod1PrebakeTokens: 75_000,
      lod1ReplaceTokens: 100_000,
      lod2PlusPrebakeTokens: 35_000,
      lod2PlusReplaceTokens: 50_000,
      turnSummaryThresholdTokens: 50_000,
      emergencyCeilingRatio: 0.85,
    })).not.toThrow()
    accepted.ctx.dispose()
    for (const config of [
      { hwmRatio: 0.5 },
      { absoluteHwmTokens: 250_000 },
      { prebakeRatio: 0.6 },
      { breathingTargetRatio: 0.9 },
      { brickTargetTokens: 4_096 },
      { lod0PrebakeTokens: 0 },
      { lod1ReplaceTokens: -1 },
      { lod2PlusPrebakeTokens: Number.NaN },
      { lod0PrebakeTokens: 200_001, lod0ReplaceTokens: 200_000 },
      { lod1PrebakeTokens: 100_001, lod1ReplaceTokens: 100_000 },
      { lod2PlusPrebakeTokens: 50_001, lod2PlusReplaceTokens: 50_000 },
      { emergencyCeilingRatio: 1.2 },
      { tailMaxTokens: 50_000 },
      { tailTurns: 2 },
    ]) {
      const rejected = createPluginContext()
      expect(() => apply(rejected.ctx, config as never)).toThrow(RangeError)
      expect(rejected.tools).toEqual([])
      expect(rejected.sections).toEqual([])
    }
  })

  it('registers the read-only experiment tool only when enableExpTools is true', () => {
    const off = createPluginContext()
    apply(off.ctx, {})
    expect(off.tools.map(tool => tool.name)).toEqual(['ctx_recall'])
    off.ctx.dispose()

    const on = createPluginContext()
    expect(() => apply(on.ctx, { enableExpTools: true })).not.toThrow()
    expect(on.tools.map(tool => tool.name)).toEqual(['ctx_recall', 'ctx_exp_turn_summary'])
    expect(on.sections).toHaveLength(0)
    on.ctx.dispose()
    expect(on.tools).toEqual([])
    expect(on.sections).toEqual([])

    const rejected = createPluginContext()
    expect(() => apply(rejected.ctx, { enableExpTools: 'yes' } as never)).toThrow(RangeError)
    expect(rejected.tools).toEqual([])
  })

  it('registers only ctx_recall and injects zero global System Prompt sections', () => {
    const { ctx, tools, sections } = createPluginContext()
    apply(ctx, {})
    expect(tools.map(tool => tool.name)).toEqual(['ctx_recall'])
    expect(tools[0].description).toContain('仅当上下文中出现')
    expect(tools[0].description).toContain('ctx_recall(id="L3-1")')
    expect(sections).toHaveLength(0)
    ctx.dispose()
    expect(tools).toEqual([])
    expect(sections).toEqual([])
  })

  it('forwards historical card sourceSpans from ctx_recall to the orchestrator heat callback', async () => {
    const { ctx, tools } = createPluginContext()
    const recordRecall = vi.spyOn(Orchestrator.prototype, 'recordRecall').mockImplementation(() => {})
    apply(ctx, {})
    try {
      const session = new FakeSession('plugin-card-heat', [
        userEvent(0, 'raw'),
        userEvent(1, '<lod2>card</lod2>', {
          source: {
            kind: 'ctxlod-lod2',
            form: 'notice',
            summary: 'ctxlod frozen history',
            schemaVersion: 1,
            configHash: 'test-config',
            coveredMinSeq: 0,
            coveredMaxSeq: 0,
            sourceSpans: [[0, 0]],
            parentFoldSeqs: [],
            rawTokens: 100,
            cardTokens: 20,
            nodeCount: 1,
          },
        }),
      ])
      session.setSurface([1], 1)
      const tool = tools.find(item => item.name === 'ctx_recall')
      await tool.execute(
        { seq: '1' },
        { agent: { session }, signal: new AbortController().signal },
      )
      expect(recordRecall).toHaveBeenCalledTimes(1)
      expect(recordRecall.mock.calls[0]?.[0]).toBe(session)
      expect(recordRecall.mock.calls[0]?.[1]).toEqual([1])
      expect(recordRecall.mock.calls[0]?.[2]).toEqual([[[0, 0]]])
    } finally {
      recordRecall.mockRestore()
      ctx.dispose()
    }
  })

  it('fails closed WITHOUT registering capabilities when compaction auto is true', () => {
    const { ctx, tools, sections } = createPluginContext({ config: { auto: true } })
    expect(() => apply(ctx, {})).toThrow(CompactionConflictError)
    expect(tools).toEqual([])
    expect(sections).toEqual([])
  })

  it('keeps ctx_exp_turn_summary globally registered while restricting only ctx_recall for a legacy live agent', async () => {
    const legacySession = new FakeSession('legacy-at-enable', [userEvent(0, 'old conversation')])
    const legacyAgent = fakeAgent(legacySession as any)
    const { ctx, tools } = createPluginContext(undefined, [legacyAgent])
    apply(ctx, { enableExpTools: true })
    expect(tools.map(tool => tool.name)).toEqual(['ctx_recall', 'ctx_exp_turn_summary'])
    await vi.waitFor(() => {
      expect(legacyAgent.restrictions).toEqual([{ deny: ['ctx_recall'] }])
    })
    // The legacy restriction names only ctx_recall: the experiment tool stays in the registry.
    expect(tools.map(tool => tool.name)).toContain('ctx_exp_turn_summary')
    ctx.dispose()
    expect(tools).toEqual([])
  })

  it('accepts auto:false and installs the single overflow listener', () => {
    const { ctx, tools, compListeners } = createPluginContext({ config: { auto: false } })
    apply(ctx, {})
    expect(tools.map(tool => tool.name)).toEqual(['ctx_recall'])
    expect(compListeners.get('agent/request-error')).toHaveLength(1)
    ctx.dispose()
  })
})
