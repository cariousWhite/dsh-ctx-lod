import { readFileSync } from 'node:fs'
import { runInNewContext } from 'node:vm'
import { describe, expect, it } from 'vitest'

const source = readFileSync(new URL('../client.js', import.meta.url), 'utf8')

interface RenderedElement {
  type: any
  props: any
}

/** Run the real browser client entry against the small surface it uses. */
function createClient(configValue?: Record<string, unknown>) {
  let loaded: any
  const effects: unknown[] = []
  const slots = new Map<string, any>()
  let definition: any
  let disposed = false
  let configuredValue = configValue
  const configListeners = new Set<() => void>()
  const configForm = {
    subscribe(listener: () => void) {
      configListeners.add(listener)
      return () => configListeners.delete(listener)
    },
    getSnapshot: () => ({ value: configuredValue ?? {}, writable: true, revision: 1 }),
    mutate: async () => true,
  }
  let hookCursor = 0
  let hookStates: unknown[] = []
  const React = {
    createElement(type: any, props: any, ...children: any[]): RenderedElement {
      return {
        type,
        props: { ...(props ?? {}), children: children.length === 1 ? children[0] : children },
      }
    },
    useState(initial: any) {
      const index = hookCursor++
      if (!(index in hookStates)) {
        hookStates[index] = typeof initial === 'function' ? initial() : initial
      }
      const setState = (next: any) => {
        hookStates[index] = typeof next === 'function' ? next(hookStates[index]) : next
      }
      return [hookStates[index], setState]
    },
    useRef(initial: any) { return { current: initial } },
    useEffect() {},
    useCallback(fn: any) { return fn },
    useSyncExternalStore(_subscribe: any, getSnapshot: any) { return getSnapshot() },
  }
  runInNewContext(source, {
    window: { __ModuleLoader__: { load(value: unknown) { loaded = value } } },
  })
  const plugin = loaded.factory((name: string) => {
    if (name === 'react') return React
    throw new Error('unexpected browser module: ' + name)
  })
  plugin.apply({
    get: (name: string) => name === 'configForms' && configuredValue !== undefined
      ? { get: () => configForm }
      : null,
    uiConversation: {
      events: {
        register(value: any) {
          definition = value
          return () => { disposed = true }
        },
      },
    },
    effect(fn: () => unknown) {
      effects.push(fn())
    },
    slots: {
      inject: (_name: string, fn: () => void) => fn(),
      register(config: any, component: any) {
        expect(config?.name).toBeTypeOf('string')
        slots.set(config.name, { ...config, component })
        return () => {}
      },
    },
  })

  function walk(node: any, out: any[]): void {
    if (Array.isArray(node)) {
      for (const item of node) walk(item, out)
      return
    }
    if (node === null || node === undefined || typeof node !== 'object') {
      if (typeof node === 'string') out.push(node)
      return
    }
    if (typeof node.type === 'function') {
      walk(node.type(node.props), out)
      return
    }
    out.push(node)
    walk(node.props?.children, out)
  }

  function render(component: any, props: any): any[] {
    hookCursor = 0
    const out: any[] = []
    walk(React.createElement(component, props), out)
    return out
  }

  return {
    plugin, effects, definition, slots, React, walk, render,
    resetHooks() { hookCursor = 0; hookStates = [] },
    isDisposed: () => disposed,
    setConfigValue(value: Record<string, unknown>) {
      configuredValue = value
      for (const listener of configListeners) listener()
    },
  }
}

function replacement(overrides: Record<string, unknown> = {}): any {
  const source = {
    kind: 'ctxlod-lod2',
    level: 2,
    cardId: 'L2-1',
    summary: 'L2-1 · 覆盖 L1-1~L1-9（seq 0-91） · 18.5 万 tokens → 6.2 千 tokens，压缩 96.6% · 重力合并：已消重',
    rawTokens: 185_000,
    cardTokens: 6_200,
  }
  return {
    type: 'user/message',
    seq: 92,
    time: 1_700_000_000_000,
    surfaceOp: { op: 'replace', startSeq: 0, endSeq: 91 },
    sourceEventSeqs: [0, 91],
    data: {
      role: 'user',
      content: 'MODEL-VISIBLE-CARD-BODY-MUST-NOT-BE-USED-AS-THE-RECEIPT',
      source,
      ...overrides,
    },
  }
}

describe('formal fold receipt conversation projection', () => {
  it('registers the read-only Chat receipt and right Session-panel section, but no composer dock entry', () => {
    const client = createClient()
    expect(client.plugin.inject).toEqual(['slots', 'uiConversation'])
    expect(client.definition.kind).toBe('ctxlod-fold-receipt')
    expect(client.definition.target).toBe('chat')
    expect(client.slots.get('conversation.chat.node')?.key).toBe('ctxlod-fold-receipt')
    expect(client.slots.has('conversation.composer.dock')).toBe(false)
    expect(client.slots.get('conversation.session.panel.section')).toMatchObject({
      name: 'conversation.session.panel.section',
      id: 'ctxlod-context',
      order: 10,
      label: 'LOD 上下文',
    })
    expect(client.slots.get('conversation.session.panel.section')?.component).toBeTypeOf('function')
    expect(client.effects).toHaveLength(2)
    expect(typeof client.effects[1]).toBe('function')
    ;(client.effects[1] as () => void)()
    expect(client.isDisposed()).toBe(true)
  })

  it('matches only formal ctxlod replacements, including interim segments and higher LODs', () => {
    const { definition } = createClient()
    for (const [event, id] of [
      [replacement(), '92'],
      [replacement({ source: { kind: 'ctxlod-segment', segmentId: 'S5-1', level: 1, summary: 'S5-1 · 覆盖 seq 40-59 · 2.0 万 tokens → 2.0 千 tokens，压缩 90.0% · 无趁热自总结 · 重力合并：无' } }), '92'],
      [replacement({ source: { kind: 'ctxlod-lod3', level: 3, cardId: 'L3-1', summary: 'L3-1 · 覆盖 L2-1~L2-2' } }), '92'],
    ] as const) {
      expect(definition.match(event)).toEqual({ id, role: 'start' })
    }

    expect(definition.match({ ...replacement(), type: 'plugin:ctxlod/lod2-artifact' })).toBeNull()
    expect(definition.match({ ...replacement(), surfaceOp: 'append' })).toBeNull()
    expect(definition.match({ ...replacement(), surfaceOp: undefined })).toBeNull()
    expect(definition.match(replacement({ source: { kind: 'user', summary: 'L2-1 · 18.5 万 tokens' } }))).toBeNull()
    expect(definition.match({ ...replacement(), type: 'system/message' })).toBeNull()
    expect(definition.match(replacement({ source: { kind: 'ctxlod-lod0', summary: 'not a formal LOD' } }))).toBeNull()
  })

  it('materializes a visible Chat node with an explicit LOD level archive title, never from model card text', () => {
    const { definition, slots, React, walk } = createClient()
    const event = replacement()
    const location = { kind: 'session' }
    const match = { event, role: 'start', location }
    const state = definition.start({}, match, {})
    expect(state).toEqual({
      id: 'L2-1',
      level: 2,
      summary: event.data.source.summary,
      seq: 92,
      anchorSeq: 92,
    })
    expect(definition.update({ state }, match)).toBe(state)
    const node = definition.buildViewNode({
      key: '10:ctxlod-fold-receipt92',
      kind: definition.kind,
      id: '92',
      matches: [match],
      start: match,
      state,
      current: new Map(),
    })
    expect(node).toMatchObject({
      kind: 'ctxlod-fold-receipt',
      target: 'chat',
      anchorSeq: 92,
      visibility: 'visible',
      groupTree: 'turn',
      location,
      data: state,
    })

    const out: any[] = []
    walk(React.createElement(slots.get('conversation.chat.node')!.component, { node }), out)
    const root = out.find(item => item?.props?.['data-ctxlod-receipt'] === 'L2-1')
    expect(root).toBeDefined()
    expect(root.type).toBe('div')
    expect(root.props.role).toBe('note')
    expect(root.props.style.borderLeft).toContain('--dsw-alias-brand-primary')
    expect(root.props['aria-label']).toContain('上下文归档统计')
    expect(root.props['aria-label']).toContain(event.data.source.summary)
    const text = out.filter(item => typeof item === 'string')
    expect(text).toContain('LOD 2 上下文归档')
    expect(text).not.toContain('上下文已折叠')
    expect(text).not.toContain('LOD 上下文已折叠')
    expect(text).toContain('仅界面提示 · 不进入模型上下文')
    expect(text).toContain(event.data.source.summary)
    expect(JSON.stringify(node)).not.toContain('MODEL-VISIBLE-CARD-BODY')
    expect(out.some(item => item?.type === 'details')).toBe(false)
  })

  it('keeps legacy or partially missing receipts readable with the archive-level title', () => {
    const { definition, slots, React, walk } = createClient()
    const legacy = replacement({
      source: { kind: 'ctxlod-segment', segmentId: 'S1-1', summary: '   ' },
    })
    Object.freeze(legacy.data)
    Object.freeze(legacy.data.source)
    Object.freeze(legacy)
    const before = JSON.stringify(legacy)
    expect(definition.match(legacy)).toEqual({ id: '92', role: 'start' })
    const state = definition.start({}, { event: legacy, role: 'start', location: { kind: 'session' } }, {})
    expect(state.id).toBe('S1-1')
    expect(state.level).toBe(1)
    expect(state.summary).toBe('S1-1 · 上下文已归档')
    expect(JSON.stringify(legacy)).toBe(before)
    const node = definition.buildViewNode({
      key: 'legacy', kind: definition.kind, id: '92', matches: [], start: {}, state, current: new Map(),
    })
    const out: any[] = []
    walk(React.createElement(slots.get('conversation.chat.node')!.component, { node }), out)
    expect(out.filter(item => typeof item === 'string')).toContain('LOD 1 上下文归档')

    const oldNarrative = '第一段很长的历史摘要 '.repeat(100)
    const old = replacement({ source: { kind: 'ctxlod-lod2', cardId: 'L2-2', summary: oldNarrative } })
    const oldState = definition.start({}, { event: old, role: 'start', location: { kind: 'session' } }, {})
    expect(oldState.summary).toHaveLength(320)
    expect(oldState.summary.endsWith('…')).toBe(true)
  })

  it('orders delayed fold receipts by their covered turn span instead of asynchronous commit seq', () => {
    const { definition } = createClient()
    const make = (seq: number, id: string, coveredMinSeq: number, coveredMaxSeq: number) => ({
      ...replacement({
        source: {
          kind: 'ctxlod-lod1',
          level: 1,
          cardId: id,
          summary: id + ' · 覆盖 seq ' + coveredMinSeq + '-' + coveredMaxSeq,
          coveredMinSeq,
          coveredMaxSeq,
          sourceSpans: [[coveredMinSeq, coveredMaxSeq]],
        },
      }),
      seq,
    })
    const events = [
      make(8707, 'L1-16', 8298, 8699),
      make(8708, 'L1-15', 7531, 8285),
      make(9724, 'L1-17', 8710, 9380),
    ]
    const before = JSON.stringify(events)
    const states = events.map(event => definition.start({}, { event, role: 'start', location: { kind: 'session' } }, {}))
    expect(states.map(state => [state.id, state.seq, state.anchorSeq])).toEqual([
      ['L1-16', 8707, 8699],
      ['L1-15', 8708, 8285],
      ['L1-17', 9724, 9380],
    ])
    expect([...states].sort((left, right) => left.anchorSeq - right.anchorSeq).map(state => state.id))
      .toEqual(['L1-15', 'L1-16', 'L1-17'])

    const parentEvent = {
      ...replacement({
        source: {
          kind: 'ctxlod-lod2',
          level: 2,
          cardId: 'L2-8',
          summary: 'L2-8 · 覆盖 L1-15~L1-16',
          coveredMinSeq: 7531,
          coveredMaxSeq: 8699,
          sourceSpans: [[7531, 8285], [8298, 8699]],
        },
      }),
      seq: 9800,
    }
    const parent = definition.start({}, { event: parentEvent, role: 'start', location: { kind: 'session' } }, {})
    expect(parent.anchorSeq).toBe(8699)
    expect(JSON.stringify(events)).toBe(before)
    const state = states[1]!
    const node = definition.buildViewNode({
      key: '8708:ctxlod-fold-receipt8708',
      kind: definition.kind,
      id: '8708',
      matches: [],
      start: { event: events[1], role: 'start', location: { kind: 'session' } },
      state,
      current: new Map(),
    })
    expect(node.anchorSeq).toBe(8285)
    expect(node.data.seq).toBe(8708)
  })
})

function ledgerFixture(overrides: Record<string, unknown> = {}): any {
  return {
    version: 1,
    estimated: true,
    totalTokens: 220_000,
    contextWindow: 1_000_000,
    systemTokens: 18_000,
    developerTokens: 2_000,
    toolsTokens: 7_000,
    meterSegments: [
      { key: 'node:0', meter: 'prompt', layer: 0, tokens: 67_000, count: 4, interimCount: 0 },
      { key: 'card:8', meter: 'lod', layer: 1, tokens: 70_000, count: 1, interimCount: 0, firstId: 'L1-2', lastId: 'L1-2' },
      { key: 'node:9', meter: 'raw', layer: 0, tokens: 60_000, count: 1, interimCount: 0 },
      { key: 'card:11', meter: 'lod', layer: 1, tokens: 10_000, count: 1, interimCount: 1, firstId: 'S2-1', lastId: 'S2-1' },
      { key: 'card:6', meter: 'lod', layer: 2, tokens: 13_000, count: 1, interimCount: 0, firstId: 'L2-1', lastId: 'L2-1' },
    ],
    layers: [
      {
        level: 2, tokens: 13_000, count: 1, interimCount: 0, rawTokens: 300_000,
        cards: [{ id: 'L2-1', seq: 6, tokens: 13_000, rawTokens: 300_000 }],
      },
      {
        level: 1, tokens: 80_000, count: 2, interimCount: 1, rawTokens: 1_000_000,
        cards: [
          { id: 'L1-2', seq: 8, tokens: 70_000, rawTokens: 900_000 },
          { id: 'S2-1', seq: 11, tokens: 10_000, rawTokens: 100_000, interim: true },
        ],
      },
      { level: 0, tokens: 60_000, count: 1, interimCount: 0, rawTokens: 0, cards: [] },
    ],
    archivedRawTokens: 1_300_000,
    surfaceCardTokens: 93_000,
    savedTokens: 1_207_000,
    savedPercent: 92.8,
    ...overrides,
  }
}

function panelProps(raw: any, extras: Record<string, unknown> = {}) {
  return {
    useProjection: (key: string) => key === 'ctxlodLayers' ? raw : extras[key],
  }
}

function segmentOf(out: any[], key: string): any {
  return out.find(item => item?.props?.['data-ctxlod-meter-seg'] === key)
}

function chipOf(out: any[], key: string): any {
  return out.find(item => item?.props?.['data-ctxlod-legend-chip'] === key)
}

describe('user-visible LOD context meter', () => {
  it('anchors the headline and layer weights to rc4 contextPressure like dsh-context', () => {
    const client = createClient()
    const panel = client.slots.get('conversation.session.panel.section')!.component
    const raw = ledgerFixture({
      totalTokens: 160_000,
      meterSegments: [
        { key: 'node:0', meter: 'prompt', layer: 0, tokens: 20_000, count: 2, interimCount: 0 },
        { key: 'card:1', meter: 'lod', layer: 1, tokens: 100_000, count: 10, interimCount: 0 },
        { key: 'node:2', meter: 'raw', layer: 0, tokens: 40_000, count: 3, interimCount: 0 },
      ],
    })
    const props = panelProps(raw, {
      contextPressure: { projectedTokens: 220_000, pressureTokens: 210_000, contextWindow: 1_000_000 },
      contextBreakdown: { systemTokens: 6_600, toolsTokens: 13_900, messageTokens: 170_000 },
    })
    const out = client.render(panel, props)
    const text = out.filter(item => typeof item === 'string').join('')
    expect(text).toContain('22万')
    expect(text).toContain('/ 1m tokens')
    expect(text).toContain('22%')
    const tokens = (key: string) => parseFloat(segmentOf(out, key).props.style.width)
    expect(tokens('node:0')).toBeGreaterThan(10)
    expect(tokens('node:0')).toBeLessThan(11.5)
    expect(tokens('card:1')).toBeGreaterThan(63)
    expect(tokens('card:1')).toBeLessThan(65)
    expect(tokens('node:2')).toBeGreaterThan(25)
    expect(tokens('node:2')).toBeLessThan(27)
    expect(tokens('node:0') + tokens('card:1') + tokens('node:2')).toBeCloseTo(100, 8)
    expect(chipOf(out, 'prompt')?.props['aria-label']).toContain('约 2.4万 tokens')
    // The host values fall back to pressureTokens and then the local ledger;
    // they never mutate the read-only projection fixture.
    const fallback = client.render(panel, panelProps(raw, {
      contextPressure: { projectedTokens: 0, pressureTokens: 180_000, contextWindow: 500_000 },
      contextBreakdown: { systemTokens: 6_600, toolsTokens: 13_900, messageTokens: 150_000 },
    }))
    const fallbackText = fallback.filter(item => typeof item === 'string').join('')
    expect(fallbackText).toContain('18万')
    expect(fallbackText).toContain('/ 50万 tokens')
    expect(fallbackText).toContain('36%')
    expect(raw.totalTokens).toBe(160_000)
    expect(raw.contextWindow).toBe(1_000_000)
    expect(raw.meterSegments[1].tokens).toBe(100_000)
  })

  it('fills the whole bar from used context, uses Chinese units and the vivid dsh-context palette', () => {
    const client = createClient()
    const panel = client.slots.get('conversation.session.panel.section')!.component
    const raw = ledgerFixture()
    const props = panelProps(raw)
    let out = client.render(panel, props)
    const root = out.find(item => item?.props?.['data-ctxlod-panel'] !== undefined)
    expect(root).toBeDefined()
    const text = out.filter(item => typeof item === 'string').join('')
    expect(text).toContain('22万')
    expect(text).toContain('/ 1m tokens')
    expect(text).toContain('22%')
    expect(text).toContain('上下文已用')
    expect(text).not.toContain('节省')
    expect(text).not.toContain('等效成本')
    expect(text).not.toContain('已折叠原始')
    expect(text).not.toContain('L2-1')
    expect(text).not.toContain('L1-2')
    expect(text).not.toContain('S2-1')
    expect(text).not.toContain('张归档卡')
    expect(JSON.stringify(root)).not.toContain('MODEL-VISIBLE-CARD-BODY')
    expect(out.some(item => item?.props?.['data-ctxlod-dialog'] !== undefined)).toBe(false)
    expect(out.some(item => item?.props?.['data-ctxlod-dock'] !== undefined)).toBe(false)

    const meter = out.find(item => item?.props?.['data-ctxlod-meter'] !== undefined)
    expect(meter).toBeDefined()
    expect(meter.props.role).toBe('group')
    expect(meter.props['aria-label']).toContain('系统提示词 约 6.7万 tokens，占已用上下文 30%，占窗口 6.7%')
    expect(meter.props['aria-label']).toContain('LOD1 · L1-2 约 7万 tokens，占已用上下文 32%，占窗口 7%')
    expect(meter.props['aria-label']).toContain('原文 约 6万 tokens，占已用上下文 27%，占窗口 6%')

    const expected = [
      ['node:0', 0, 30.454545],
      ['card:8', 30.454545, 31.818182],
      ['node:9', 62.272727, 27.272727],
      ['card:11', 89.545454, 4.545455],
      ['card:6', 94.090909, 5.909091],
    ] as const
    expect(out
      .filter(item => item?.props?.['data-ctxlod-meter-seg'] !== undefined)
      .map(item => item.props['data-ctxlod-meter-seg'])).toEqual(expected.map(([key]) => key))
    let widthSum = 0
    for (const [key, left, width] of expected) {
      const segment = segmentOf(out, key)
      expect(segment, key).toBeDefined()
      expect(parseFloat(segment.props.style.left)).toBeCloseTo(left, 4)
      expect(parseFloat(segment.props.style.width)).toBeCloseTo(width, 4)
      expect(segment.props.tabIndex).toBe(0)
      widthSum += parseFloat(segment.props.style.width)
    }
    expect(widthSum).toBeCloseTo(100, 5)
    expect(segmentOf(out, 'node:0').props.style.background).toBe('var(--color-indigo-500)')
    expect(segmentOf(out, 'node:9').props.style.background).toBe('var(--color-green-500)')
    expect(segmentOf(out, 'card:8').props.style.background).toBe('var(--color-blue-500)')
    expect(segmentOf(out, 'card:6').props.style.background).toBe('var(--color-orange-500)')

    expect(chipOf(out, 'prompt')?.props['aria-label']).toContain('系统提示词 约 6.7万 tokens，占已用上下文 30%')
    expect(chipOf(out, 'lod:1')?.props['aria-label']).toContain('LOD1 约 8万 tokens，占已用上下文 36%')
    expect(chipOf(out, 'raw')?.props['aria-label']).toContain('原文 约 6万 tokens，占已用上下文 27%')
    expect(chipOf(out, 'lod:2')?.props['aria-label']).toContain('LOD2 约 1.3万 tokens，占已用上下文 6%')
    expect(out.some(item => item?.props?.['data-ctxlod-meter-tip'] !== undefined)).toBe(false)

    segmentOf(out, 'card:8').props.onMouseEnter()
    out = client.render(panel, props)
    const tip = out.find(item => item?.props?.['data-ctxlod-meter-tip'] !== undefined)
    expect(tip).toBeDefined()
    expect(tip.props.role).toBe('tooltip')
    expect(tip.props['data-ctxlod-meter-tip']).toBe('card:8')
    const tipText = out.filter(item => typeof item === 'string').join('')
    expect(tipText).toContain('LOD1 · L1-2')
    expect(tipText).toContain('≈7万 tokens')
    expect(tipText).toContain('32% 占已用上下文 · 占窗口 7%')
    expect(tip.props.style.left).toContain('clamp(96px,')
    expect(segmentOf(out, 'card:8').props.style.opacity).toBe(1)
    expect(segmentOf(out, 'card:8').props.style.filter).toBe('brightness(1.18)')
    expect(segmentOf(out, 'card:6').props.style.opacity).toBe(0.35)

    segmentOf(out, 'card:8').props.onMouseLeave()
    out = client.render(panel, props)
    expect(out.some(item => item?.props?.['data-ctxlod-meter-tip'] !== undefined)).toBe(false)

    // Hovering a legend chip highlights every model-ordered run of that group.
    chipOf(out, 'lod:1').props.onMouseEnter()
    out = client.render(panel, props)
    expect(segmentOf(out, 'card:8').props.style.opacity).toBe(1)
    expect(segmentOf(out, 'card:11').props.style.opacity).toBe(1)
    expect(segmentOf(out, 'card:6').props.style.opacity).toBe(0.35)
    expect(chipOf(out, 'lod:1').props.style.background).toBe('var(--dsw-alias-interactive-bg-hover)')
    chipOf(out, 'lod:1').props.onMouseLeave()
    out = client.render(panel, props)

    segmentOf(out, 'node:0').props.onFocus()
    out = client.render(panel, props)
    const focusedTip = out.find(item => item?.props?.['data-ctxlod-meter-tip'] !== undefined)
    expect(focusedTip.props['data-ctxlod-meter-tip']).toBe('node:0')
    const focusedText = out.filter(item => typeof item === 'string').join('')
    expect(focusedText).toContain('系统提示词')
    expect(focusedText).toContain('≈6.7万 tokens')
    expect(focusedText).toContain('30% 占已用上下文 · 占窗口 6.7%')
    segmentOf(out, 'node:0').props.onBlur()
    out = client.render(panel, props)
    expect(out.some(item => item?.props?.['data-ctxlod-meter-tip'] !== undefined)).toBe(false)
  })

  it('keeps the used-context bar full while showing unknown window explicitly', () => {
    const client = createClient()
    const panel = client.slots.get('conversation.session.panel.section')!.component
    const raw = ledgerFixture({ contextWindow: undefined })
    const props = panelProps(raw)
    let out = client.render(panel, props)
    const text = out.filter(item => typeof item === 'string').join('')
    expect(text).toContain('22万 tokens · 窗口未知')
    expect(text).not.toContain('/ 1m')
    expect(text).toContain('—')
    let sum = 0
    for (const key of ['node:0', 'card:8', 'node:9', 'card:11', 'card:6']) {
      sum += parseFloat(segmentOf(out, key).props.style.width)
    }
    expect(sum).toBeCloseTo(100, 5)

    segmentOf(out, 'card:8').props.onMouseEnter()
    out = client.render(panel, props)
    const tip = out.find(item => item?.props?.['data-ctxlod-meter-tip'] !== undefined)
    expect(tip).toBeDefined()
    const tipText = out.filter(item => typeof item === 'string').join('')
    expect(tipText).toContain('LOD1 · L1-2')
    expect(tipText).toContain('≈7万 tokens')
    expect(tipText).toContain('32% 占已用上下文')
    expect(tipText).not.toContain('占窗口')
    expect(segmentOf(out, 'card:8').props['aria-label']).not.toContain('占窗口')
  })

  it('labels a contiguous same-level run by count without rendering its cards', () => {
    const client = createClient()
    const panel = client.slots.get('conversation.session.panel.section')!.component
    const raw = ledgerFixture({
      totalTokens: 186_800,
      meterSegments: [
        { key: 'node:0', meter: 'prompt', layer: 0, tokens: 16_800, count: 3, interimCount: 0 },
        {
          key: 'card:4', meter: 'lod', layer: 1, tokens: 100_000, count: 3, interimCount: 1,
          firstId: 'L1-1', lastId: 'L1-3',
        },
        { key: 'node:7', meter: 'raw', layer: 0, tokens: 70_000, count: 1, interimCount: 0 },
      ],
    })
    const props = panelProps(raw)
    let out = client.render(panel, props)
    const text = out.filter(item => typeof item === 'string').join('')
    expect(text).not.toContain('L1-1')
    expect(text).not.toContain('L1-3')
    const run = segmentOf(out, 'card:4')
    expect(run.props['aria-label']).toContain('LOD1 · 3 张归档卡（含 1 张阶段卡） 约 10万 tokens')
    expect(run.props['aria-label']).toContain('占已用上下文 54%，占窗口 10%')
    run.props.onMouseEnter()
    out = client.render(panel, props)
    expect(out.some(item => item?.props?.['data-ctxlod-meter-tip'] === 'card:4')).toBe(true)
    const tipText = out.filter(item => typeof item === 'string').join('')
    expect(tipText).toContain('LOD1 · 3 张归档卡（含 1 张阶段卡）')
    expect(tipText).toContain('≈10万 tokens')
    expect(tipText).toContain('54% 占已用上下文 · 占窗口 10%')
  })

  it('normalizes over-window usage into a 100% used bar and never renders a card list', () => {
    const client = createClient()
    const panel = client.slots.get('conversation.session.panel.section')!.component
    const cards = Array.from({ length: 15 }, (_, index) => ({
      id: 'L1-' + String(index + 1), seq: index, tokens: 1000, rawTokens: 5000,
    }))
    const raw = ledgerFixture({
      layers: [{ level: 1, tokens: 180_000, count: 15, interimCount: 0, rawTokens: 900_000, cards }],
      totalTokens: 205_000,
      contextWindow: 200_000,
      meterSegments: [
        { key: 'card:1', meter: 'lod', layer: 1, tokens: 180_000, count: 1, interimCount: 0, firstId: 'L1-1', lastId: 'L1-1' },
        { key: 'node:2', meter: 'raw', layer: 0, tokens: 25_000, count: 2, interimCount: 0 },
      ],
    })
    const out = client.render(panel, panelProps(raw))
    const cardWidth = parseFloat(segmentOf(out, 'card:1').props.style.width)
    const rawWidth = parseFloat(segmentOf(out, 'node:2').props.style.width)
    expect(cardWidth).toBeCloseTo(180_000 / 205_000 * 100, 5)
    expect(rawWidth).toBeCloseTo(25_000 / 205_000 * 100, 5)
    expect(cardWidth + rawWidth).toBeCloseTo(100, 5)
    const text = out.filter(item => typeof item === 'string').join('')
    expect(text).not.toContain('L1-12')
    expect(text).not.toContain('+3 张')
    expect(text).not.toContain('15 张归档卡')
  })

  it('automatically gives LOD3 a purple slot and applies the configured track height', () => {
    const client = createClient({ lodMeterHeightPx: 30 })
    const panel = client.slots.get('conversation.session.panel.section')!.component
    const raw = ledgerFixture({
      totalTokens: 150_000,
      contextWindow: undefined,
      meterSegments: [
        { key: 'card:1', meter: 'lod', layer: 1, tokens: 20_000, count: 1, interimCount: 0, firstId: 'L1-1' },
        { key: 'card:2', meter: 'lod', layer: 2, tokens: 20_000, count: 1, interimCount: 0, firstId: 'L2-1' },
        { key: 'card:3', meter: 'lod', layer: 3, tokens: 40_000, count: 1, interimCount: 0, firstId: 'L3-1' },
        { key: 'card:4', meter: 'lod', layer: 4, tokens: 40_000, count: 1, interimCount: 0, firstId: 'L4-1' },
        { key: 'card:5', meter: 'lod', layer: 5, tokens: 30_000, count: 1, interimCount: 0, firstId: 'L5-1' },
      ],
    })
    let out = client.render(panel, panelProps(raw))
    const meter = out.find(item => item?.props?.['data-ctxlod-meter'] !== undefined)
    expect(meter.props.style.height).toBe('30px')
    expect(segmentOf(out, 'card:1').props.style.background).toBe('var(--color-blue-500)')
    expect(segmentOf(out, 'card:2').props.style.background).toBe('var(--color-orange-500)')
    expect(segmentOf(out, 'card:3').props.style.background).toBe('var(--color-purple-500)')
    expect(segmentOf(out, 'card:4').props.style.background).toBe('var(--color-teal-500)')
    expect(segmentOf(out, 'card:5').props.style.background).toBe('var(--color-amber-500)')
    expect(chipOf(out, 'lod:3')?.props['aria-label']).toContain('LOD3')

    client.setConfigValue({ lodMeterHeightPx: 12 })
    out = client.render(panel, panelProps(raw))
    expect(out.find(item => item?.props?.['data-ctxlod-meter'] !== undefined).props.style.height).toBe('12px')
  })

  it('stays absent until the Host projection exists and defensively ignores malformed values', () => {
    const client = createClient()
    const panel = client.slots.get('conversation.session.panel.section')!.component
    for (const raw of [
      undefined,
      null,
      {},
      { version: 1, layers: 'bad' },
      { version: 1, totalTokens: -1, layers: [] },
      {
        ...ledgerFixture(),
        meterSegments: [{ key: 'legacy', layer: 0, tokens: 10, count: 1, interimCount: 0 }],
      },
      ledgerFixture({ totalTokens: 0, meterSegments: [], layers: [] }),
    ]) {
      const out = client.render(panel, panelProps(raw))
      expect(out).toEqual([])
    }
    expect(client.render(panel, {})).toEqual([])
    expect(client.slots.has('conversation.composer.dock')).toBe(false)
  })
})
