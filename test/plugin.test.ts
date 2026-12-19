import { describe, expect, it, vi } from 'vitest'
import { readFileSync } from 'node:fs'
import { CompactionConflictError } from '../src/host/guard.js'
import {
  Config,
  Orchestrator,
  apply,
  contextLedgerProjectionDefinition,
  inject,
  name,
} from '../src/host/index.js'
import { FakeSession, fakeAgent, userEvent } from './fixtures.js'

function createPluginContext(
  compaction?: unknown,
  liveAgents: any[] = [],
  sessionProjections?: unknown,
): any {
  const tools: any[] = []
  const sections: any[] = []
  const warnings: string[] = []
  const listeners = new Map<string, Function[]>()
  const compListeners = new Map<string, Function[]>()
  const cleanups: (() => void)[] = []
  const scopedCleanups: (() => void)[] = []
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
    logger: { warn(message: unknown) { warnings.push(String(message)) } },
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
      if (sessionProjections !== undefined && deps.includes('sessionProjections')) {
        callback({
          sessionProjections,
          effect(effectCallback: () => any) {
            const cleanup = effectCallback()
            let done = false
            const dispose = () => {
              if (done) return
              done = true
              if (typeof cleanup === 'function') cleanup()
            }
            if (typeof cleanup === 'function') {
              cleanups.push(dispose)
              scopedCleanups.push(dispose)
            }
            return dispose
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
  return { ctx, tools, sections, listeners, compListeners, warnings, scopedCleanups }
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
      lodMeterHeightPx: 28,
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
      { lodMeterHeightPx: 7 },
      { lodMeterHeightPx: 49 },
      { lodMeterHeightPx: 16.5 },
      { lodMeterHeightPx: '16' },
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

  it('publishes the read-only ctxlodLayers projection on rc4 and disposes its handle with the plugin', async () => {
    let finish!: (handle: any) => void
    const register = vi.fn(() => new Promise(resolve => { finish = resolve }))
    const host = createPluginContext(undefined, [], { register })
    apply(host.ctx, {})
    await Promise.resolve()
    expect(register).toHaveBeenCalledTimes(1)
    expect(register).toHaveBeenCalledWith(contextLedgerProjectionDefinition)

    let disposed = 0
    finish({ dispose: async () => { disposed += 1 } })
    await new Promise(resolve => setTimeout(resolve, 0))
    expect(disposed).toBe(0)
    host.ctx.dispose()
    await Promise.resolve()
    expect(disposed).toBe(1)
  })

  it('disposes the projection handle with the injected service scope even before plugin teardown', async () => {
    let finish!: (handle: any) => void
    const register = vi.fn(() => new Promise(resolve => { finish = resolve }))
    const host = createPluginContext(undefined, [], { register })
    apply(host.ctx, {})
    await Promise.resolve()
    let disposed = 0
    finish({ dispose: async () => { disposed += 1 } })
    await new Promise(resolve => setTimeout(resolve, 0))
    expect(disposed).toBe(0)
    expect(host.scopedCleanups).toHaveLength(1)

    // The optional service can reload independently. Its child-scope cleanup
    // releases the handle while the rest of the plugin remains alive.
    host.scopedCleanups[0]!()
    expect(disposed).toBe(1)
    host.ctx.dispose()
    expect(disposed).toBe(1)
  })

  it('releases a registration that becomes ready after teardown and treats the service as optional', async () => {
    let finish!: (handle: any) => void
    const late = createPluginContext(undefined, [], {
      register: () => new Promise(resolve => { finish = resolve }),
    })
    apply(late.ctx, {})
    await Promise.resolve()
    late.ctx.dispose()
    let disposed = 0
    finish({ dispose: async () => { disposed += 1 } })
    await new Promise(resolve => setTimeout(resolve, 0))
    expect(disposed).toBe(1)

    const legacy = createPluginContext()
    expect(() => apply(legacy.ctx, {})).not.toThrow()
    legacy.ctx.dispose()

    const failed = createPluginContext(undefined, [], {
      register: vi.fn(async () => { throw new Error('projection duplicate') }),
    })
    expect(() => apply(failed.ctx, {})).not.toThrow()
    await new Promise(resolve => setTimeout(resolve, 0))
    expect(failed.warnings.some(message => message.includes('ctxlodLayers') && message.includes('projection duplicate'))).toBe(true)
    failed.ctx.dispose()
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

  it('publishes the Chinese plugin title/description through DSH locale exports', () => {
    const pkg = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8'))
    expect(pkg.name).toBe('dsh-ctx-lod')
    expect(pkg.exports['./locale/*.json']).toBe('./locale/*.json')
    expect(pkg.files).toContain('locale/*.json')
    expect(pkg.dsh.client).toEqual({ platform: 'web', immediately: true })
    const zh = JSON.parse(readFileSync(new URL('../locale/zh.json', import.meta.url), 'utf8'))
    const en = JSON.parse(readFileSync(new URL('../locale/en.json', import.meta.url), 'utf8'))
    expect(zh.meta).toEqual({
      title: '分层上下文（LOD）',
      description: '借鉴 UE5 LOD 理念的无损分层上下文管理与召回插件',
    })
    expect(en.meta.title).toBe('Layered Context (LOD)')
    expect(en.meta.description.length).toBeGreaterThan(20)
  })

  it('exports a native Schemastery schema covering all thirteen public options with live metadata', () => {
    const schema = Config as any
    expect(schema[Symbol.for('schemastery')]).toBe(true)
    expect(schema.type).toBe('object')
    expect(schema.meta).toBeTypeOf('object')
    const json = schema.toJSON() as any
    const root = json.refs[String(json.uid)]
    const keys = Object.keys(root.dict).sort()
    expect(keys).toEqual([
      'emergencyCeilingRatio', 'enableExpTools', 'lod0PrebakeTokens', 'lod0ReplaceTokens',
      'lod1PrebakeTokens', 'lod1ReplaceTokens', 'lod2PlusPrebakeTokens', 'lod2PlusReplaceTokens',
      'lodMeterHeightPx', 'mode', 'summaryModel', 'summaryProvider', 'turnSummaryThresholdTokens',
    ])
    for (const key of keys) {
      const node = json.refs[String(root.dict[key])]
      expect(node.meta.volatile, key).toBe(true)
      expect(String(node.meta.description).length, key).toBeGreaterThan(4)
    }
    const parsed = schema({})
    expect(parsed).toMatchObject({
      mode: 'default', enableExpTools: false,
      lod0PrebakeTokens: 150_000, lod0ReplaceTokens: 200_000,
      lod1PrebakeTokens: 75_000, lod1ReplaceTokens: 100_000,
      lod2PlusPrebakeTokens: 35_000, lod2PlusReplaceTokens: 50_000,
      turnSummaryThresholdTokens: 80_000, emergencyCeilingRatio: 0.85,
      lodMeterHeightPx: 16,
    })
    expect(parsed.lod0PrebakeTokens).toBeTypeOf('number')
    const ratio = json.refs[String(root.dict.emergencyCeilingRatio)].meta
    expect(ratio).toMatchObject({ min: 0, max: 1, default: 0.85 })
    expect(json.refs[String(root.dict.lod1PrebakeTokens)].meta.min).toBe(1)
    expect(json.refs[String(root.dict.lodMeterHeightPx)].meta).toMatchObject({
      min: 8, max: 48, default: 16, step: 1,
    })
  })

  it('ships a grouped visual config page wired to the supported configForms service', () => {
    const client = readFileSync(new URL('../client.js', import.meta.url), 'utf8')
    expect(client).toContain("id: 'dsh-ctx-lod'")
    expect(client).toContain("ctx.inject(['configForms']")
    expect(client).toContain("scope.get('configForms')")
    expect(client).toContain("ctx.slots.inject('plugins.bundle.config'")
    expect(client).toContain("const NS = 'ctxlod'")
    expect(client).toContain('核心配额与模型组')
    expect(client).toContain('高级与实验开关组')
    for (const key of [
      'mode', 'summaryProvider', 'summaryModel', 'enableExpTools',
      'lod0PrebakeTokens', 'lod0ReplaceTokens', 'lod1PrebakeTokens', 'lod1ReplaceTokens',
      'lod2PlusPrebakeTokens', 'lod2PlusReplaceTokens', 'turnSummaryThresholdTokens', 'emergencyCeilingRatio',
      'lodMeterHeightPx',
    ]) expect(client, key).toContain("'" + key + "'")
    expect(client).toContain('摘要 Provider 与摘要 Model 必须成对填写或成对留空')
    expect(client).toContain('不得大于')
  })
})
