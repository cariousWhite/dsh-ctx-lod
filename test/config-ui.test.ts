import { readFileSync } from 'node:fs'
import { runInNewContext } from 'node:vm'
import { describe, expect, it } from 'vitest'

const source = readFileSync(new URL('../client.js', import.meta.url), 'utf8')

interface FakeNode {
  type: any
  props: any
}

const DEFAULTS = {
  mode: 'default',
  enableExpTools: false,
  lod0PrebakeTokens: 150_000,
  lod0ReplaceTokens: 200_000,
  lod1PrebakeTokens: 75_000,
  lod1ReplaceTokens: 100_000,
  lod2PlusPrebakeTokens: 35_000,
  lod2PlusReplaceTokens: 50_000,
  turnSummaryThresholdTokens: 80_000,
  emergencyCeilingRatio: 0.85,
  lodMeterHeightPx: 16,
}

/** Execute the real browser client with a tiny synchronous React/hook runtime. */
function createConfigUi(initialValue: Record<string, unknown>) {
  let registered: any
  let definition: any
  let cursor = 0
  const states: unknown[] = []
  const mutations: any[] = []
  const form = {
    subscribe: () => () => {},
    getSnapshot: () => ({ value: initialValue, writable: true, revision: 1 }),
    mutate: async (ops: unknown, revision: number) => {
      mutations.push({ ops, revision })
      return true
    },
  }
  const React = {
    createElement(type: any, props: any, ...children: any[]): FakeNode {
      return {
        type,
        props: {
          ...(props ?? {}),
          children: children.length === 1 ? children[0] : children,
        },
      }
    },
    useState(initial: any) {
      const index = cursor++
      if (!(index in states)) states[index] = typeof initial === 'function' ? initial() : initial
      return [states[index], (next: any) => {
        states[index] = typeof next === 'function' ? next(states[index]) : next
      }]
    },
    useCallback(fn: any) { return fn },
    useSyncExternalStore(_subscribe: any, getSnapshot: any) { return getSnapshot() },
  }
  runInNewContext(source, {
    window: { __ModuleLoader__: { load(value: unknown) { definition = value } } },
  })
  const plugin = definition.factory((name: string) => {
    if (name === 'react') return React
    throw new Error('unexpected browser module: ' + name)
  })
  const service = { get: () => form }
  const conversation = { events: { register: () => () => {} } }
  plugin.apply({
    get: (name: string) => name === 'configForms' ? service : undefined,
    uiConversation: conversation,
    effect: (fn: () => unknown) => fn(),
    slots: {
      inject: (_name: string, fn: () => void) => fn(),
      register: (config: any, component: any) => {
        if (config?.name === 'plugins.bundle.config') registered = component
        return () => {}
      },
    },
  })

  function walk(node: any, out: FakeNode[]): void {
    if (Array.isArray(node)) {
      for (const item of node) walk(item, out)
      return
    }
    if (node === null || node === undefined || typeof node !== 'object') return
    if (typeof node.type === 'function') {
      walk(node.type(node.props), out)
      return
    }
    out.push(node)
    walk(node.props?.children, out)
  }

  function render(): FakeNode[] {
    cursor = 0
    const out: FakeNode[] = []
    walk(React.createElement(registered, {}), out)
    return out
  }

  function controls(): FakeNode[] {
    return render().filter(node => node.type === 'input' || node.type === 'select' || node.type === 'button')
  }

  function change(name: string, value: string): void {
    const control = controls().find(node => node.type !== 'button' && node.props.name === name)
    expect(control, name).toBeDefined()
    control!.props.onChange({ target: { value } })
  }

  function saveButton(): FakeNode {
    const button = controls().find(node => node.type === 'button' && node.props.children === '保存')
    expect(button).toBeDefined()
    return button!
  }

  return {
    change,
    saveButton,
    text: () => render().map(node => typeof node.props.children === 'string' ? node.props.children : '').join('\n'),
    async save() {
      const button = saveButton()
      expect(button.props.disabled).toBe(false)
      await button.props.onClick()
      return mutations.at(-1)
    },
  }
}

describe('v1.1 visual config form validation', () => {
  it('accepts turnSummaryThresholdTokens=0 while other numeric fields remain strictly positive', async () => {
    const ui = createConfigUi({ ...DEFAULTS })
    ui.change('turnSummaryThresholdTokens', '0')
    const button = ui.saveButton()
    expect(button.props.disabled).toBe(false)
    expect(ui.text()).not.toContain('必须大于 0')
    const mutation = await ui.save()
    expect(mutation.ops).toContainEqual({ op: 'set', path: ['turnSummaryThresholdTokens'], value: 0 })
  })

  it('compares a single-sided threshold edit against the schema default of the omitted side', async () => {
    const { lod0ReplaceTokens: _omitted, ...withoutReplace } = DEFAULTS
    const ui = createConfigUi({ ...withoutReplace })
    ui.change('lod0PrebakeTokens', '250000')
    expect(ui.saveButton().props.disabled).toBe(true)
    expect(ui.text()).toContain('lod0PrebakeTokens 不得大于 lod0ReplaceTokens')

    ui.change('lod0ReplaceTokens', '300000')
    expect(ui.saveButton().props.disabled).toBe(false)
    const mutation = await ui.save()
    expect(mutation.ops).toEqual(expect.arrayContaining([
      { op: 'set', path: ['lod0PrebakeTokens'], value: 250000 },
      { op: 'set', path: ['lod0ReplaceTokens'], value: 300000 },
    ]))
  })

  it('trims text fields and emits unset for whitespace-only provider/model values', async () => {
    const blank = createConfigUi({ ...DEFAULTS })
    blank.change('summaryProvider', '   ')
    blank.change('summaryModel', ' \t ')
    expect(blank.saveButton().props.disabled).toBe(false)
    const blankMutation = await blank.save()
    expect(blankMutation.ops).toEqual([
      { op: 'unset', path: ['summaryProvider'] },
      { op: 'unset', path: ['summaryModel'] },
    ])

    const padded = createConfigUi({ ...DEFAULTS })
    padded.change('summaryProvider', '  summary-provider  ')
    padded.change('summaryModel', ' summary-model ')
    const trimmedMutation = await padded.save()
    expect(trimmedMutation.ops).toEqual([
      { op: 'set', path: ['summaryProvider'], value: 'summary-provider' },
      { op: 'set', path: ['summaryModel'], value: 'summary-model' },
    ])
  })

  it('accepts an integer LOD meter height from 8 to 48 and rejects fractions or out-of-range values', async () => {
    const ui = createConfigUi({ ...DEFAULTS })
    ui.change('lodMeterHeightPx', '28')
    expect(ui.saveButton().props.disabled).toBe(false)
    expect((await ui.save()).ops).toContainEqual({
      op: 'set', path: ['lodMeterHeightPx'], value: 28,
    })

    for (const invalid of ['7', '49', '16.5']) {
      const rejected = createConfigUi({ ...DEFAULTS })
      rejected.change('lodMeterHeightPx', invalid)
      expect(rejected.saveButton().props.disabled, invalid).toBe(true)
      expect(rejected.text()).toMatch(/LOD 计量条高度（px）：(?:必须不小于 8|必须不大于 48|必须是整数)/)
    }
  })
})
