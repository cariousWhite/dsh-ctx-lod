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
  const slots = new Map<string, { key: string; component: any }>()
  let definition: any
  let disposed = false
  const React = {
    createElement(type: any, props: any, ...children: any[]): RenderedElement {
      return {
        type,
        props: { ...(props ?? {}), children: children.length === 1 ? children[0] : children },
      }
    },
    useState(initial: any) { return [initial, () => {}] },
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
        if (config.name === 'conversation.chat.node') {
          slots.set(config.name, { key: config.key, component })
        }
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
})
