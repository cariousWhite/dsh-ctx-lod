import { readFileSync } from 'node:fs'
import { runInNewContext } from 'node:vm'
import { describe, expect, it } from 'vitest'

const source = readFileSync(new URL('../client.js', import.meta.url), 'utf8')

interface RenderedElement {
  type: any
  props: any
}

/** Run the real browser client entry against the small surface it uses. */
function createClient(options: { openInitial?: boolean } = {}) {
  let loaded: any
  const effects: unknown[] = []
  const slots = new Map<string, any>()
  let definition: any
  let disposed = false
  const React = {
    createElement(type: any, props: any, ...children: any[]): RenderedElement {
      return {
        type,
        props: { ...(props ?? {}), children: children.length === 1 ? children[0] : children },
      }
    },
    useState(initial: any) { return [options.openInitial === true ? true : initial, () => {}] },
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

  return { plugin, effects, definition, slots, React, walk, isDisposed: () => disposed }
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
  it('registers a read-only Chat node definition and renderer beside the config page', () => {
    const client = createClient()
    expect(client.plugin.inject).toEqual(['slots', 'uiConversation'])
    expect(client.definition.kind).toBe('ctxlod-fold-receipt')
    expect(client.definition.target).toBe('chat')
    expect(client.slots.get('conversation.chat.node')?.key).toBe('ctxlod-fold-receipt')
    expect(client.effects).toHaveLength(2)
    expect(typeof client.effects[1]).toBe('function')
    ;(client.effects[1] as () => void)()
    expect(client.isDisposed()).toBe(true)
  })

  it('registers a fresh composer-dock stat and a right Session-panel section on rc4', () => {
    const client = createClient()
    expect(client.slots.get('conversation.composer.dock')).toMatchObject({
      name: 'conversation.composer.dock',
      id: 'ctxlod',
      order: 2,
    })
    expect(client.slots.get('conversation.session.panel.section')).toMatchObject({
      name: 'conversation.session.panel.section',
      id: 'ctxlod-context',
      order: 10,
      label: 'LOD 上下文',
    })
    expect(client.slots.get('conversation.composer.dock')?.component).toBeTypeOf('function')
    expect(client.slots.get('conversation.session.panel.section')?.component).toBeTypeOf('function')
    // Existing registration shape is untouched: one config page and one Chat node.
    expect(client.slots.get('conversation.chat.node')?.key).toBe('ctxlod-fold-receipt')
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

  it('orders delayed fold receipts by their covered range end instead of by commit seq', () => {
    const { definition } = createClient()
    // Real observed order: L1-16 committed first at seq 8707, then L1-15 at
    // 8708. Their covered range ends are 8699 and 8285 respectively.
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

describe('user-visible LOD accounting UI', () => {
  it('renders the right Session-panel section with totals, savings, layers, cards and fixed overhead', () => {
    const client = createClient()
    const component = client.slots.get('conversation.session.panel.section')!.component
    const out: any[] = []
    client.walk(client.React.createElement(component, {
      useProjection: (key: string) => key === 'ctxlodLayers' ? ledgerFixture() : undefined,
    }), out)
    const root = out.find(item => item?.props?.['data-ctxlod-panel'] !== undefined)
    expect(root).toBeDefined()
    const text = out.filter(item => typeof item === 'string').join('')
    expect(text).toContain('220K tokens')
    expect(text).toContain('/ 1M')
    expect(text).toContain('22%')
    expect(text).toContain('节省 1.21M tokens')
    expect(text).toContain('等效成本估算 ↓ 92.8%')
    expect(text).toContain('已折叠原始 1.3M → 在屏卡片 93K')
    expect(text).toContain('LOD2')
    expect(text).toContain('1 张归档卡')
    expect(text).toContain('LOD1')
    expect(text).toContain('1 张正式 · 1 张阶段')
    expect(text).toContain('LOD0')
    expect(text).toContain('3 项未折叠原文')
    expect(text).toContain('L2-1 · 13K')
    expect(text).toContain('L1-2 · 70K')
    expect(text).toContain('S2-1 · 10K 阶段')
    expect(text).toContain('系统提示')
    expect(text).toContain('工具定义')
    expect(text).toContain('Developer 指令')
    expect(text).toContain('只读估算 · 仅当前在屏上下文')
    expect(JSON.stringify(root)).not.toContain('MODEL-VISIBLE-CARD-BODY')
    const meter = out.find(item => item?.props?.role === 'img')
    expect(meter.props['aria-label']).toContain('LOD2 约 13K tokens')
    expect(meter.props['aria-label']).toContain('工具定义 约 7K tokens')
    expect(out.some(item => item?.props?.['data-ctxlod-fixed-row'] === 'system')).toBe(true)
  })

  it('renders the fourth composer-dock capsule and its portaled detail dialog only when opened', () => {
    const closed = createClient()
    const dock = closed.slots.get('conversation.composer.dock')!.component
    const projection = (key: string) => key === 'ctxlodLayers' ? ledgerFixture() : undefined
    const closedOut: any[] = []
    closed.walk(closed.React.createElement(dock, { useProjection: projection }), closedOut)
    const pill = closedOut.find(item => item?.type === 'button')
    expect(pill).toBeDefined()
    expect(pill.props['aria-haspopup']).toBe('dialog')
    expect(pill.props['aria-expanded']).toBe(false)
    expect(pill.props['aria-label']).toContain('LOD 累计节省约 1.21M tokens')
    expect(pill.props['aria-label']).toContain('等效输入成本估算降低 92.8%')
    const closedText = closedOut.filter(item => typeof item === 'string').join('')
    expect(closedText).toContain('LOD 省 ')
    expect(closedText).toContain('1.21M')
    expect(closedText).toContain('成本估算↓ 92.8%')
    expect(closedOut.some(item => item?.props?.['data-ctxlod-dialog'] !== undefined)).toBe(false)

    const opened = createClient({ openInitial: true })
    const openedDock = opened.slots.get('conversation.composer.dock')!.component
    const Portal = (props: any) => opened.React.createElement('div', { 'data-test-portal': '' }, props.children)
    const openedOut: any[] = []
    opened.walk(opened.React.createElement(openedDock, {
      useProjection: projection,
      useDocumentPortal: () => Portal,
    }), openedOut)
    expect(openedOut.some(item => item?.props?.['data-test-portal'] !== undefined)).toBe(true)
    const dialog = openedOut.find(item => item?.props?.['data-ctxlod-dialog'] !== undefined)
    expect(dialog).toBeDefined()
    expect(dialog.props.role).toBe('dialog')
    expect(dialog.props['aria-label']).toBe('LOD 上下文分层统计')
    const openedText = openedOut.filter(item => typeof item === 'string').join('')
    expect(openedText).toContain('LOD 上下文分层')
    expect(openedText).toContain('仅当前在屏 · 只读估算')
    expect(openedText).toContain('节省 1.21M tokens')
    expect(openedText).toContain('等效成本估算 ↓ 92.8%')
    expect(openedText).toContain('L1-2 · 70K')
    expect(openedText).toContain('系统提示')
    expect(openedText).toContain('不代表账单金额')
    expect(openedText).toContain('不含缓存折扣与模型单价')
    expect(JSON.stringify(dialog)).not.toContain('MODEL-VISIBLE-CARD-BODY')
  })

  it('stays absent until the Host projection exists and defensively ignores malformed values', () => {
    const client = createClient()
    const panel = client.slots.get('conversation.session.panel.section')!.component
    const dock = client.slots.get('conversation.composer.dock')!.component
    for (const raw of [undefined, null, {}, { version: 1, layers: 'bad' }, { version: 1, totalTokens: -1, layers: [] }]) {
      const panelOut: any[] = []
      client.walk(client.React.createElement(panel, { useProjection: () => raw }), panelOut)
      expect(panelOut).toEqual([])
      const dockOut: any[] = []
      client.walk(client.React.createElement(dock, { useProjection: () => raw }), dockOut)
      expect(dockOut).toEqual([])
    }
    const missingOut: any[] = []
    client.walk(client.React.createElement(panel, {}), missingOut)
    expect(missingOut).toEqual([])
    client.walk(client.React.createElement(dock, {}), missingOut)
    expect(missingOut).toEqual([])
  })

  it('caps long card lists without dropping layer totals or fixed-overhead accounting', () => {
    const client = createClient()
    const panel = client.slots.get('conversation.session.panel.section')!.component
    const cards = Array.from({ length: 15 }, (_, index) => ({
      id: 'L1-' + String(index + 1),
      seq: index,
      tokens: 1000,
      rawTokens: 5000,
    }))
    const raw = ledgerFixture({
      layers: [{ level: 1, tokens: 15_000, count: 15, interimCount: 0, rawTokens: 75_000, cards }],
      archivedRawTokens: 75_000,
      surfaceCardTokens: 15_000,
      savedTokens: 60_000,
      savedPercent: 80,
      totalTokens: 42_000,
    })
    const out: any[] = []
    client.walk(client.React.createElement(panel, { useProjection: () => raw }), out)
    const text = out.filter(item => typeof item === 'string').join('')
    expect(text).toContain('L1-12 · 1K')
    expect(text).not.toContain('L1-13 · 1K')
    expect(text).toContain('+3 张')
    expect(text).toContain('15 张归档卡')
  })
})
