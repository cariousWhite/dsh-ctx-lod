import { readFileSync } from 'node:fs'
import { runInNewContext } from 'node:vm'
import { describe, expect, it } from 'vitest'

const source = readFileSync(new URL('../client.js', import.meta.url), 'utf8')

interface RenderedElement {
  type: any
  props: any
}

/** Run the real browser client entry against the small surface it uses. */
function createClient() {
  let loaded: any
  const effects: unknown[] = []
  const slots = new Map<string, any>()
  let definition: any
  let disposed = false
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
    get: () => null,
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

    // Background/prebake records are not user/message replacements.
    expect(definition.match({ ...replacement(), type: 'plugin:ctxlod/lod2-artifact' })).toBeNull()
    // Appended cards never imply a fold transition.
    expect(definition.match({ ...replacement(), surfaceOp: 'append' })).toBeNull()
    expect(definition.match({ ...replacement(), surfaceOp: undefined })).toBeNull()
    // Replacement of some other plugin's context is not ours.
    expect(definition.match(replacement({ source: { kind: 'user', summary: 'L2-1 · 18.5 万 tokens' } }))).toBeNull()
    // System messages are not visible user receipts.
    expect(definition.match({ ...replacement(), type: 'system/message' })).toBeNull()
    expect(definition.match(replacement({ source: { kind: 'ctxlod-lod0', summary: 'not a formal LOD' } }))).toBeNull()
  })

  it('materializes a visible Chat node from the durable source receipt, never from model card text', () => {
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
    expect(root.props['aria-label']).toContain(event.data.source.summary)
    const text = out.filter(item => typeof item === 'string')
    expect(text).toContain('上下文已折叠')
    expect(text).toContain('仅界面提示 · 不进入模型上下文')
    expect(text).toContain(event.data.source.summary)
    // The model card body is not copied into the visible receipt payload.
    expect(JSON.stringify(node)).not.toContain('MODEL-VISIBLE-CARD-BODY')
    // It is an always-visible section, not a collapsed disclosure.
    expect(out.some(item => item?.type === 'details')).toBe(false)
  })

  it('keeps legacy or partially missing receipts readable without changing their durable event', () => {
    const { definition } = createClient()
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
    expect(state.summary).toBe('S1-1 · 上下文已折叠')
    expect(JSON.stringify(legacy)).toBe(before)

    const oldNarrative = '第一段很长的历史摘要 '.repeat(100)
    const old = replacement({ source: { kind: 'ctxlod-lod2', cardId: 'L2-2', summary: oldNarrative } })
    const oldState = definition.start({}, { event: old, role: 'start', location: { kind: 'session' } }, {})
    expect(oldState.summary).toHaveLength(320)
    expect(oldState.summary.endsWith('…')).toBe(true)
  })

  it('orders delayed fold receipts by their covered turn span instead of asynchronous commit seq', () => {
    const { definition } = createClient()
    // Real observed order: L1-16 committed first at seq 8707, then L1-15 at
    // 8708. Their covered turn spans end at 8699 and 8285 respectively.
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

    // A higher-level fold follows the last turn it covers, regardless of the
    // later log seq at which its asynchronous summary happened to commit.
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

    // Deriving the display anchor is read-only: durable events stay untouched.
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
      { key: 'node:0', layer: 0, tokens: 67_000, count: 4, interimCount: 0 },
      { key: 'card:8', layer: 1, tokens: 70_000, count: 1, interimCount: 0, firstId: 'L1-2', lastId: 'L1-2' },
      { key: 'node:9', layer: 0, tokens: 60_000, count: 1, interimCount: 0 },
      { key: 'card:11', layer: 1, tokens: 10_000, count: 1, interimCount: 1, firstId: 'S2-1', lastId: 'S2-1' },
      { key: 'card:6', layer: 2, tokens: 13_000, count: 1, interimCount: 0, firstId: 'L2-1', lastId: 'L2-1' },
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
      { level: 0, tokens: 100_000, count: 3, interimCount: 0, rawTokens: 0, cards: [] },
    ],
    archivedRawTokens: 1_300_000,
    surfaceCardTokens: 93_000,
    savedTokens: 1_207_000,
    savedPercent: 92.8,
    ...overrides,
  }
}

function panelProps(raw: any) {
  return { useProjection: (key: string) => key === 'ctxlodLayers' ? raw : undefined }
}

function segmentOf(out: any[], key: string): any {
  return out.find(item => item?.props?.['data-ctxlod-meter-seg'] === key)
}

describe('user-visible LOD context meter', () => {
  it('sizes model-ordered layer slices against the context window and exposes hover/focus details', () => {
    const client = createClient()
    const panel = client.slots.get('conversation.session.panel.section')!.component
    const raw = ledgerFixture()
    const props = panelProps(raw)
    let out = client.render(panel, props)
    const root = out.find(item => item?.props?.['data-ctxlod-panel'] !== undefined)
    expect(root).toBeDefined()
    const text = out.filter(item => typeof item === 'string').join('')
    expect(text).toContain('220K tokens')
    expect(text).toContain('/ 1M')
    expect(text).toContain('22%')
    expect(text).toContain('节省 1.21M tokens')
    expect(text).toContain('等效成本估算 ↓ 92.8%')
    expect(text).toContain('已折叠原始 1.3M → 在屏卡片 93K')
    expect(text).not.toContain('L2-1')
    expect(text).not.toContain('L1-2')
    expect(text).not.toContain('S2-1')
    expect(text).not.toContain('张归档卡')
    expect(text).not.toContain('未折叠原文')
    expect(JSON.stringify(root)).not.toContain('MODEL-VISIBLE-CARD-BODY')
    expect(out.some(item => item?.props?.['data-ctxlod-dialog'] !== undefined)).toBe(false)
    expect(out.some(item => item?.props?.['data-ctxlod-dock'] !== undefined)).toBe(false)

    const meter = out.find(item => item?.props?.['data-ctxlod-meter'] !== undefined)
    expect(meter).toBeDefined()
    expect(meter.props.role).toBe('group')
    expect(meter.props['aria-label']).toContain('LOD0 · 未压缩上下文 约 67K tokens，占已用上下文 30%，占窗口 6.7%')
    expect(meter.props['aria-label']).toContain('LOD1 · L1-2 约 70K tokens，占已用上下文 32%，占窗口 7%')
    expect(meter.props['aria-label']).not.toContain('系统提示')
    expect(meter.props['aria-label']).not.toContain('工具定义')

    const expected = [
      ['node:0', 0, 6.7],
      ['card:8', 6.7, 7],
      ['node:9', 13.7, 6],
      ['card:11', 19.7, 1],
      ['card:6', 20.7, 1.3],
    ] as const
    expect(out
      .filter(item => item?.props?.['data-ctxlod-meter-seg'] !== undefined)
      .map(item => item.props['data-ctxlod-meter-seg'])).toEqual(expected.map(([key]) => key))
    let widthSum = 0
    for (const [key, left, width] of expected) {
      const segment = segmentOf(out, key)
      expect(segment, key).toBeDefined()
      expect(parseFloat(segment.props.style.left)).toBeCloseTo(left, 5)
      expect(parseFloat(segment.props.style.width)).toBeCloseTo(width, 5)
      expect(segment.props.tabIndex).toBe(0)
      widthSum += parseFloat(segment.props.style.width)
    }
    // Contiguous uncompressed pieces form one LOD0 run in their real model
    // order; only folded cards take LOD colors, never content-type colors.
    for (const key of ['node:0', 'node:9']) {
      expect(segmentOf(out, key).props.style.background).toBe('var(--dsw-alias-label-tertiary)')
    }
    expect(segmentOf(out, 'card:8').props.style.background).not.toBe('var(--dsw-alias-label-tertiary)')
    expect(segmentOf(out, 'card:6').props.style.background)
      .not.toBe(segmentOf(out, 'card:8').props.style.background)
    // Colored fill equals the 22% window occupancy; the rest is the host track.
    expect(widthSum).toBeCloseTo(22, 5)
    expect(out.some(item => item?.props?.['data-ctxlod-meter-tip'] !== undefined)).toBe(false)

    // Pointer hover: only the hovered segment is bright, the others dim.
    segmentOf(out, 'card:8').props.onMouseEnter()
    out = client.render(panel, props)
    const tip = out.find(item => item?.props?.['data-ctxlod-meter-tip'] !== undefined)
    expect(tip).toBeDefined()
    expect(tip.props.role).toBe('tooltip')
    expect(tip.props['data-ctxlod-meter-tip']).toBe('card:8')
    const tipText = out.filter(item => typeof item === 'string').join('')
    expect(tipText).toContain('LOD1 · L1-2≈70K tokens · 32% 占已用上下文占窗口 7%')
    expect(tip.props.style.left).toContain('clamp(96px,')
    expect(segmentOf(out, 'card:8').props.style.opacity).toBe(1)
    expect(segmentOf(out, 'card:8').props.style.filter).toBe('brightness(1.18)')
    expect(segmentOf(out, 'card:6').props.style.opacity).toBe(0.35)

    segmentOf(out, 'card:8').props.onMouseLeave()
    out = client.render(panel, props)
    expect(out.some(item => item?.props?.['data-ctxlod-meter-tip'] !== undefined)).toBe(false)

    // Keyboard focus works on an uncompressed run and exposes both denominators.
    segmentOf(out, 'node:0').props.onFocus()
    out = client.render(panel, props)
    const focusedTip = out.find(item => item?.props?.['data-ctxlod-meter-tip'] !== undefined)
    expect(focusedTip.props['data-ctxlod-meter-tip']).toBe('node:0')
    const focusedText = out.filter(item => typeof item === 'string').join('')
    expect(focusedText).toContain('LOD0 · 未压缩上下文≈67K tokens · 30% 占已用上下文占窗口 6.7%')
    segmentOf(out, 'node:0').props.onBlur()
    out = client.render(panel, props)
    expect(out.some(item => item?.props?.['data-ctxlod-meter-tip'] !== undefined)).toBe(false)
  })

  it('uses used tokens as an explicit fallback when the context window is unknown', () => {
    const client = createClient()
    const panel = client.slots.get('conversation.session.panel.section')!.component
    const raw = ledgerFixture({ contextWindow: undefined })
    const props = panelProps(raw)
    let out = client.render(panel, props)
    const text = out.filter(item => typeof item === 'string').join('')
    expect(text).toContain('窗口未知')
    expect(text).not.toContain('/ 1M')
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
    expect(tipText).toContain('LOD1 · L1-2≈70K tokens · 32% 占已用上下文')
    expect(tipText).not.toContain('占窗口')
    expect(segmentOf(out, 'card:8').props['aria-label']).not.toContain('占窗口')
  })

  it('labels a contiguous same-level card run by count without rendering its cards', () => {
    const client = createClient()
    const panel = client.slots.get('conversation.session.panel.section')!.component
    const raw = ledgerFixture({
      meterSegments: [
        { key: 'node:0', layer: 0, tokens: 50_000, count: 3, interimCount: 0 },
        {
          key: 'card:4', layer: 1, tokens: 100_000, count: 3, interimCount: 1,
          firstId: 'L1-1', lastId: 'L1-3',
        },
        { key: 'node:7', layer: 0, tokens: 70_000, count: 1, interimCount: 0 },
      ],
    })
    const props = panelProps(raw)
    let out = client.render(panel, props)
    const text = out.filter(item => typeof item === 'string').join('')
    expect(text).not.toContain('L1-1')
    expect(text).not.toContain('L1-3')
    const run = segmentOf(out, 'card:4')
    expect(run.props['aria-label']).toContain('LOD1 · 3 张归档卡（含 1 张阶段卡） 约 100K tokens')
    expect(run.props['aria-label']).toContain('45% 占已用上下文 · 占窗口 10%')
    run.props.onMouseEnter()
    out = client.render(panel, props)
    expect(out.some(item => item?.props?.['data-ctxlod-meter-tip'] === 'card:4')).toBe(true)
    expect(out.filter(item => typeof item === 'string').join(''))
      .toContain('LOD1 · 3 张归档卡（含 1 张阶段卡）≈100K tokens · 45% 占已用上下文占窗口 10%')
  })

  it('clips overflowing usage to the window track and never renders a card list', () => {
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
        { key: 'card:1', layer: 1, tokens: 180_000, count: 1, interimCount: 0, firstId: 'L1-1', lastId: 'L1-1' },
        { key: 'node:2', layer: 0, tokens: 25_000, count: 2, interimCount: 0 },
      ],
    })
    const out = client.render(panel, panelProps(raw))
    let widthSum = 0
    for (const key of ['card:1', 'node:2']) {
      const segment = segmentOf(out, key)
      const width = parseFloat(segment.props.style.width)
      expect(width).toBeGreaterThanOrEqual(0)
      widthSum += width
    }
    expect(widthSum).toBeCloseTo(100, 5)
    const text = out.filter(item => typeof item === 'string').join('')
    expect(text).not.toContain('L1-12')
    expect(text).not.toContain('+3 张')
    expect(text).not.toContain('15 张归档卡')
  })

  it('stays absent until the Host projection exists and defensively ignores malformed values', () => {
    const client = createClient()
    const panel = client.slots.get('conversation.session.panel.section')!.component
    for (const raw of [undefined, null, {}, { version: 1, layers: 'bad' }, { version: 1, totalTokens: -1, layers: [] }]) {
      const out = client.render(panel, panelProps(raw))
      expect(out).toEqual([])
    }
    expect(client.render(panel, {})).toEqual([])
    expect(client.slots.has('conversation.composer.dock')).toBe(false)
  })
})
