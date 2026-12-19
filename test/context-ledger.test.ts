import { describe, expect, it } from 'vitest'
import type { SessionEvent } from '@deepseek-ai/dsh-session'
import {
  CONTEXT_LEDGER_PROJECTION_KEY,
  CONTEXT_LEDGER_STATE_VERSION,
  applyContextLedgerEvent,
  contextLedgerNodeOf,
  contextLedgerProjectionDefinition,
  contextLedgerView,
  parseContextLedgerView,
  type ContextLedgerState,
} from '../src/host/context-ledger.js'

const NO_SURFACE = Symbol('no-surface')
const APPEND_TYPES = new Set([
  'system/message',
  'developer/message',
  'user/message',
  'assistant/message',
  'tool/result',
])

function event(
  seq: number,
  type: string,
  data: unknown = {},
  surfaceOp: unknown = NO_SURFACE,
): SessionEvent {
  const value: Record<string, unknown> = { seq, time: 1_700_000_000_000 + seq, type, data }
  if (surfaceOp !== NO_SURFACE) value.surfaceOp = surfaceOp
  else if (APPEND_TYPES.has(type)) value.surfaceOp = 'append'
  return value as unknown as SessionEvent
}

function textMessage(text: string): unknown {
  return { message: { role: 'user', content: [{ type: 'text', text }] }, content: [{ type: 'text', text }] }
}

function cardSource(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    kind: 'ctxlod-lod1',
    form: 'notice',
    summary: 'L1-1 · 覆盖 seq 0-2 · 原始 → 卡片',
    schemaVersion: 1,
    configHash: 'test',
    coveredMinSeq: 0,
    coveredMaxSeq: 2,
    sourceSpans: [[0, 2]],
    rawTokens: 1000,
    cardTokens: 100,
    nodeCount: 3,
    level: 1,
    cardId: 'L1-1',
    ...overrides,
  }
}

function card(
  seq: number,
  startSeq: number,
  endSeq: number,
  source: Record<string, unknown>,
): SessionEvent {
  const kind = source.kind
  return event(seq, 'user/message', {
    role: 'user',
    content: [{ type: 'text', text: 'MODEL-VISIBLE-CARD-BODY' }],
    source: {
      ...(kind === 'ctxlod-segment' ? { kind } : {}),
      ...source,
    },
  }, { op: 'replace', startSeq, endSeq })
}

function init(): ContextLedgerState {
  return contextLedgerProjectionDefinition.init()
}

function applyAll(events: readonly SessionEvent[], state = init()): ContextLedgerState {
  return events.reduce(applyContextLedgerEvent, state)
}

describe('ctxlod context ledger projection', () => {
  it('publishes a versioned JSON-safe view using the live calibration factor and fixed overhead', () => {
    const tools = [{ name: 'read_file', description: 'Read one file', inputSchema: { type: 'object' } }, { name: 'bash' }]
    const events = [
      event(0, 'system/message', { message: { content: [{ type: 'text', text: 'SYSTEM PROMPT 系统提示' }] } }),
      event(1, 'developer/message', { message: { content: [{ type: 'text', text: 'developer instructions' }] } }),
      event(2, 'user/message', { content: [{ type: 'text', text: '你好，检查当前上下文的分层占用' }] }),
      event(3, 'assistant/message', textMessage('我会读取项目配置并检查测试。')),
      event(4, 'request/header', { header: { tools } }),
      event(5, 'request/context', { contextWindow: 1_000_000 }),
      event(6, 'plugin:ctxlod/state', { schemaVersion: 1, managed: true, calibrationK: 1.5 }),
    ]
    const state = applyAll(events)
    const view = contextLedgerView(state)
    expect(state.k).toBe(1.5)
    expect(view.version).toBe(1)
    expect(view.estimated).toBe(true)
    expect(view.contextWindow).toBe(1_000_000)
    expect(view.layers).toHaveLength(1)
    expect(view.layers[0]).toMatchObject({ level: 0, count: 2, interimCount: 0, cards: [] })
    const expectedTools = Math.ceil((Math.ceil(JSON.stringify(tools).length / 4) + 4) * 1.5)
    expect(view.toolsTokens).toBe(expectedTools)
    expect(view.systemTokens).toBeGreaterThan(0)
    expect(view.developerTokens).toBeGreaterThan(0)
    expect(view.layers[0]!.tokens).toBeGreaterThan(0)
    expect(view.totalTokens).toBe(view.systemTokens + view.developerTokens + view.toolsTokens + view.layers[0]!.tokens)
    expect(view.meterSegments).toEqual([{
      key: 'node:0',
      layer: 0,
      tokens: view.totalTokens,
      count: 5,
      interimCount: 0,
    }])
    expect(view.meterSegments.reduce((sum, segment) => sum + segment.tokens, 0)).toBe(view.totalTokens)
    expect(parseContextLedgerView(JSON.parse(JSON.stringify(view)))).toEqual(view)
    expect(contextLedgerProjectionDefinition.wire.viewSchema.parse(view)).toEqual(view)
    expect(contextLedgerProjectionDefinition.stateSchema.parse(JSON.parse(JSON.stringify(state)))).toEqual(state)
  })

  it('replaces the old surface contribution exactly and never double-counts an L2 summary', () => {
    const raw = [
      event(0, 'user/message', { content: [{ type: 'text', text: '原始用户输入'.repeat(20) }] }),
      event(1, 'assistant/message', textMessage('原始助手回答'.repeat(20))),
      event(2, 'tool/result', { message: { content: [{ type: 'text', text: '原始工具输出'.repeat(20) }] } }),
    ]
    const withContext = [
      ...raw,
      event(3, 'request/context', { contextWindow: 10_000 }),
      card(4, 0, 2, cardSource()),
    ]
    const l1 = applyAll(withContext)
    const l1View = contextLedgerView(l1)
    expect(l1.nodes).toHaveLength(1)
    expect(l1.nodes[0]).toMatchObject({ kind: 'card', layer: 1, seq: 4, id: 'L1-1', units: 100, rawUnits: 1000 })
    expect(l1View.totalTokens).toBe(100)
    expect(l1View.archivedRawTokens).toBe(1000)
    expect(l1View.surfaceCardTokens).toBe(100)
    expect(l1View.savedTokens).toBe(900)
    expect(l1View.savedPercent).toBe(90)
    expect(l1View.layers).toEqual([{
      level: 1,
      tokens: 100,
      count: 1,
      interimCount: 0,
      rawTokens: 1000,
      cards: [{ id: 'L1-1', seq: 4, tokens: 100, rawTokens: 1000 }],
    }])

    // L2 replaces the whole L1 contribution and records the full original raw
    // amount once; it does not inherit the L1 card-to-raw gap as fresh savings.
    const l2Event = card(5, 4, 4, cardSource({
      kind: 'ctxlod-lod2',
      cardId: 'L2-1',
      level: 2,
      cardTokens: 20,
      rawTokens: 1000,
      sourceSpans: [[0, 2]],
      coveredMinSeq: 0,
      coveredMaxSeq: 2,
      childCardIds: ['L1-1'],
    }))
    const l2 = applyContextLedgerEvent(l1, l2Event)
    expect(l1.nodes).toHaveLength(1)
    expect(l2.nodes).toHaveLength(1)
    const l2View = contextLedgerView(l2)
    expect(l2View.totalTokens).toBe(20)
    expect(l2View.archivedRawTokens).toBe(1000)
    expect(l2View.surfaceCardTokens).toBe(20)
    expect(l2View.savedTokens).toBe(980)
    expect(l2View.savedPercent).toBe(98)
    expect(l2View.layers.map(layer => layer.level)).toEqual([2])
    expect(l2View.layers[0]!.cards[0]).toMatchObject({ id: 'L2-1', tokens: 20, rawTokens: 1000 })
    expect(JSON.stringify(l2View)).not.toContain('MODEL-VISIBLE-CARD-BODY')
    expect(l2View.contextWindow).toBe(10_000)
  })

  it('keeps layer accounting grouped while publishing meter slices in model-visible order', () => {
    const state = applyAll([
      event(0, 'system/message', { message: { content: [{ type: 'text', text: '系统提示约束' }] } }),
      event(1, 'developer/message', { message: { content: [{ type: 'text', text: 'developer guidance' }] } }),
      event(2, 'request/header', { header: { tools: [{ name: 'read', description: 'read a file' }] } }),
      event(3, 'request/context', { contextWindow: 1_000_000 }),
      event(4, 'user/message', { content: [{ type: 'text', text: '早期原文'.repeat(40) }] }),
      event(5, 'assistant/message', textMessage('早期回答'.repeat(40))),
      card(6, 4, 5, cardSource({
        kind: 'ctxlod-lod2',
        cardId: 'L2-1',
        level: 2,
        cardTokens: 20,
        rawTokens: 5000,
        sourceSpans: [[4, 5]],
        coveredMinSeq: 4,
        coveredMaxSeq: 5,
      })),
      event(7, 'user/message', { content: [{ type: 'text', text: '新问题原始文本'.repeat(30) }] }),
      card(8, 7, 7, cardSource({
        cardId: 'L1-2',
        cardTokens: 40,
        rawTokens: 1200,
        sourceSpans: [[7, 7]],
        coveredMinSeq: 7,
        coveredMaxSeq: 7,
      })),
      event(9, 'user/message', { content: [{ type: 'text', text: '仍在原文层的消息'.repeat(20) }] }),
      event(10, 'user/message', { content: [{ type: 'text', text: '本轮的临时阶段内容'.repeat(30) }] }),
      card(11, 10, 10, {
        kind: 'ctxlod-segment',
        form: 'notice',
        summary: 'S2-1 · 阶段卡',
        schemaVersion: 1,
        configHash: 'test',
        coveredMinSeq: 10,
        coveredMaxSeq: 10,
        sourceSpans: [[10, 10]],
        rawTokens: 300,
        cardTokens: 30,
        nodeCount: 1,
        stage: 'in-turn-segment',
        segmentId: 'S2-1',
        level: 1,
      }),
    ])
    const view = contextLedgerView(state)
    expect(view.layers.map(layer => layer.level)).toEqual([2, 1, 0])
    const l2 = view.layers.find(layer => layer.level === 2)!
    const l1 = view.layers.find(layer => layer.level === 1)!
    const l0 = view.layers.find(layer => layer.level === 0)!
    expect(l2).toMatchObject({ tokens: 20, count: 1, interimCount: 0, rawTokens: 5000 })
    expect(l2.cards).toEqual([{ id: 'L2-1', seq: 6, tokens: 20, rawTokens: 5000 }])
    expect(l1).toMatchObject({ tokens: 70, count: 2, interimCount: 1, rawTokens: 1500 })
    expect(l1.cards).toEqual([
      { id: 'L1-2', seq: 8, tokens: 40, rawTokens: 1200 },
      { id: 'S2-1', seq: 11, tokens: 30, rawTokens: 300, interim: true },
    ])
    expect(l0.count).toBe(1)
    expect(l0.tokens).toBeGreaterThan(0)
    expect(l0.cards).toEqual([])
    expect(view.systemTokens).toBeGreaterThan(0)
    expect(view.developerTokens).toBeGreaterThan(0)
    expect(view.toolsTokens).toBeGreaterThan(0)
    expect(view.totalTokens).toBe(view.systemTokens + view.developerTokens + view.toolsTokens + l2.tokens + l1.tokens + l0.tokens)
    expect(view.archivedRawTokens).toBe(5000 + 1200 + 300)
    expect(view.surfaceCardTokens).toBe(20 + 40 + 30)
    expect(view.savedTokens).toBe(4980 + 1160 + 270)
    expect(view.savedPercent).toBe(Math.round(view.savedTokens / view.archivedRawTokens * 1000) / 10)
    expect(view.meterSegments.map(segment => [
      segment.key,
      segment.layer,
      segment.count,
      segment.interimCount,
      segment.firstId ?? null,
      segment.lastId ?? null,
    ])).toEqual([
      ['node:0', 0, 3, 0, null, null],
      ['card:6', 2, 1, 0, 'L2-1', 'L2-1'],
      ['card:8', 1, 1, 0, 'L1-2', 'L1-2'],
      ['node:9', 0, 1, 0, null, null],
      ['card:11', 1, 1, 1, 'S2-1', 'S2-1'],
    ])
    // Leading system/tools/developer pieces coalesce into one LOD0 run at the
    // start, a later raw node stays at its real in-between position, and cards
    // form contiguous runs by level only (never by content type).
    expect(view.meterSegments.map(segment => segment.tokens)).toEqual([
      view.systemTokens + view.developerTokens + view.toolsTokens,
      20,
      40,
      l0.tokens,
      30,
    ])
    expect(view.meterSegments.reduce((sum, segment) => sum + segment.tokens, 0)).toBe(view.totalTokens)
    expect(parseContextLedgerView(view)).toEqual(view)
  })

  it('classifies unknown replacements as raw, ignores unmatched or unrelated events, and never mutates input', () => {
    const state = applyAll([
      event(0, 'user/message', { content: [{ type: 'text', text: 'raw A' }] }),
      event(1, 'plugin:ctxlod/lod1-brick', { text: 'sidecar only' }, null),
    ])
    // A sidecar plugin record is not a surface append even when a caller leaves
    // its surfaceOp absent; no raw slot is created for it.
    expect(state.nodes).toHaveLength(1)
    const frozen = JSON.stringify(state)
    const unrelated = applyContextLedgerEvent(state, event(9, 'turn/end', { turn: 1 }))
    expect(unrelated).toBe(state)
    const unmatchedReplace = applyContextLedgerEvent(state, event(10, 'user/message', {
      content: [{ type: 'text', text: 'foreign compacted card' }],
    }, { op: 'replace', startSeq: 4, endSeq: 8 }))
    expect(unmatchedReplace).toBe(state)
    const badRange = applyContextLedgerEvent(state, event(11, 'user/message', {
      content: [{ type: 'text', text: 'bad range' }],
    }, { op: 'replace', startSeq: 0, endSeq: -1 }))
    expect(badRange).toBe(state)
    expect(JSON.stringify(state)).toBe(frozen)
    expect(contextLedgerNodeOf(event(12, 'system/message', { message: { content: [{ type: 'text', text: 's' }] } }))).toMatchObject({ kind: 'system', layer: 0 })
    expect(contextLedgerNodeOf(event(13, 'developer/message', { message: { content: [{ type: 'text', text: 'd' }] } }))).toMatchObject({ kind: 'developer', layer: 0 })
  })

  it('publishes the rc4 projection key/version and falls back cleanly on absent or invalid wire values', () => {
    expect(CONTEXT_LEDGER_PROJECTION_KEY).toBe('ctxlodLayers')
    expect(CONTEXT_LEDGER_STATE_VERSION).toBe(1)
    expect(contextLedgerProjectionDefinition.key).toBe(CONTEXT_LEDGER_PROJECTION_KEY)
    expect(contextLedgerProjectionDefinition.stateVersion).toBe(CONTEXT_LEDGER_STATE_VERSION)
    const empty = contextLedgerView(init())
    expect(empty).toMatchObject({
      version: 1,
      estimated: true,
      totalTokens: 0,
      systemTokens: 0,
      developerTokens: 0,
      toolsTokens: 0,
      meterSegments: [],
      layers: [],
      archivedRawTokens: 0,
      surfaceCardTokens: 0,
      savedTokens: 0,
      savedPercent: 0,
    })
    expect(parseContextLedgerView(empty)).toEqual(empty)
    expect(() => parseContextLedgerView({ ...empty, totalTokens: -1 })).toThrow()
  })
})
