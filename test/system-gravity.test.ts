import { createHash } from 'node:crypto'
import { describe, expect, it } from 'vitest'
import type { SystemMessage } from '@deepseek-ai/dsh-llm'
import type { Session } from '@deepseek-ai/dsh-session'
import { mergeSystemMessages } from '../src/core/system-merge.js'
import { normalizeSourceSpans } from '../src/core/spans.js'
import { solveLevel, type SolverBlock, type SolverInput, type SolverRules } from '../src/core/solver.js'
import { commitHigherLodFold } from '../src/host/commit.js'
import { executeRecall } from '../src/host/recall.js'
import { sectionAdmissionsDefinition } from '../node_modules/@deepseek-ai/dsh-system-prompt/src/projection.ts'
import { assembleSystemAdmission } from '../node_modules/@deepseek-ai/dsh-system-prompt/src/admission.ts'
import { createRealSession, foldSource, restoreRealSession, type AnyRecord } from './fixtures.js'

interface SectionSpec { readonly name: string; readonly order: number; readonly text: string; readonly notice?: string }

function systemMessage(id: string, sections: readonly SectionSpec[]): SystemMessage {
  const content: { type: 'text'; text: string }[] = []
  const sourceSections: AnyRecord[] = []
  for (const section of sections) {
    let noticeIndex: number[] | undefined
    if (section.notice !== undefined) {
      noticeIndex = [content.length]
      content.push({ type: 'text', text: section.notice })
    }
    const contentIndex = content.length
    content.push({ type: 'text', text: section.text })
    sourceSections.push({
      name: section.name,
      order: section.order,
      state: 'active',
      contentIndex,
      ...(noticeIndex === undefined ? {} : { noticeIndex }),
    })
  }
  return {
    id: id as SystemMessage['id'],
    role: 'system',
    content,
    source: { kind: 'system-prompt', sections: sourceSections as any },
  }
}

function retiredSystemMessage(
  id: string,
  name: string,
  notices: readonly string[],
): SystemMessage {
  return {
    id,
    role: 'system',
    content: notices.map(text => ({ type: 'text' as const, text })),
    source: {
      kind: 'system-prompt',
      sections: [{
        name,
        state: 'retired',
        ...(notices.length === 0 ? {} : { noticeIndex: notices.map((_, index) => index) }),
      }],
    },
  } as unknown as SystemMessage
}

function appendSystem(session: Session, message: SystemMessage): AnyRecord {
  return session.append('system/message', { turn: 1, step: 1, message } as any, { surfaceOp: 'append' }) as AnyRecord
}

function appendCard(session: Session, level: 1 | 2 | 3, cardId: string, sourceStart: number): AnyRecord {
  const source = foldSource(level === 1 ? 'ctxlod-lod1' : 'ctxlod-lod2', [[sourceStart, sourceStart]], cardId)
  if (level >= 3) {
    source.kind = 'ctxlod-lod3'
    source.level = level
  }
  const event = session.append('user/message', {
    id: 'msg-' + cardId,
    role: 'user',
    content: [{ type: 'text', text: 'LOD' + String(level) + '级归档，id：' + cardId + '\n原始步骤seq范围：' + String(sourceStart) + '-' + String(sourceStart) + '\ncard ' + cardId }],
    source,
  } as any, { surfaceOp: 'append' }) as AnyRecord
  return event
}

function readyArtifact(id: string, level: number, cardId: string, parentEvents: readonly AnyRecord[], cardTokens: number): AnyRecord {
  return {
    id,
    level,
    cardId,
    text: 'LOD' + String(level) + '级归档，id：' + cardId + '\n原始步骤seq范围：0-0\nsummary ' + id,
    cardTokens,
    sourceSpans: normalizeSourceSpans(parentEvents.flatMap(event =>
      (event.data.source.sourceSpans as [number, number][]).map(([start, end]) => [start, end] as [number, number]))),
    parentFoldSeqs: parentEvents.map(event => Number(event.seq)),
  }
}

function blocksOf(events: readonly AnyRecord[], surface: readonly number[]): SolverBlock[] {
  return surface.map((seq, index) => {
    const event = events[seq] as AnyRecord
    const source = event.data?.source
    if (event.type === 'system/message') {
      const length = event.data.message.content.reduce((sum: number, block: AnyRecord) => sum + String(block.text ?? '').length, 0)
      return {
        id: 'system:' + String(seq), startIndex: index, endIndex: index,
        kind: 'opaque', level: 0, currentTokens: Math.max(1, Math.ceil(length / 4)), rawTokens: 0,
        sourceSpans: [[seq, seq]], protected: true, zoomHeat: 0, systemMessage: true,
      }
    }
    if (event.type === 'user/message' && (source?.kind === 'ctxlod-lod1' || source?.kind === 'ctxlod-lod2')) {
      const level = source.kind === 'ctxlod-lod1' ? 1 : 2
      return {
        id: 'card:' + String(seq), startIndex: index, endIndex: index,
        kind: 'artifact', level, currentTokens: Number(source.cardTokens ?? 20), rawTokens: Number(source.rawTokens ?? 0),
        sourceSpans: normalizeSourceSpans(source.sourceSpans), protected: false, zoomHeat: 0,
        foldSeq: seq, cardId: source.cardId,
      }
    }
    if (event.type === 'user/message' && source?.kind === 'retry' && Array.isArray(event.data.content) && event.data.content.length === 0) {
      return {
        id: 'retry:' + String(seq), startIndex: index, endIndex: index,
        kind: 'opaque', level: 0, currentTokens: 1, rawTokens: 0,
        sourceSpans: [[seq, seq]], protected: true, zoomHeat: 0, retryMarker: true,
      }
    }
    throw new Error('unexpected gravity fixture event ' + String(event.type))
  })
}

function solveInput(events: readonly AnyRecord[], surface: readonly number[], rules: Partial<SolverRules>, artifacts: readonly AnyRecord[]): SolverInput {
  const blocks = blocksOf(events, surface)
  const nodeTokens = blocks.map(block => block.currentTokens)
  return {
    sessionId: 'gravity-test',
    blocks,
    nodeTokens,
    baseTokens: 0,
    contextWindow: 1_000_000,
    lastCachedIdx: null,
    availableArtifacts: artifacts as any,
    measureLod1: () => ({ cardTokens: 1, rawTokens: 1 }),
    rules,
  }
}

function sha256Json(value: unknown): string {
  return createHash('sha256').update(JSON.stringify(value), 'utf8').digest('hex')
}

function admissionState(events: readonly AnyRecord[]): AnyRecord {
  let state = sectionAdmissionsDefinition.init() as AnyRecord
  for (const event of events) state = sectionAdmissionsDefinition.apply(state, event as any) as AnyRecord
  return state
}

describe('Tetris system-message gravity compaction', () => {
  it('scenario 1: sinks a newer tools:sdk update into the head, deduplicates content, and keeps admission silent', async () => {
    const { session } = createRealSession('gravity-scenario-1')
    const oldTools = 'OLD_TOOLS_' + 'o'.repeat(600)
    const newTools = 'NEW_TOOLS_' + 'n'.repeat(600)
    const initial = appendSystem(session, systemMessage('sys-15', [
      { name: 'identity', order: -1000, text: 'IDENTITY' },
      { name: 'tools:sdk', order: 5000, text: oldTools },
    ]))
    const cards: AnyRecord[] = []
    for (let index = 1; index <= 9; index += 1) cards.push(appendCard(session, 1, 'L1-' + String(index), 100 + index))
    const incoming = appendSystem(session, systemMessage('sys-2414', [
      {
        name: 'tools:sdk', order: 5000, text: newTools,
        notice: 'The following replaces the earlier instructions from tools:sdk.',
      },
      { name: 'extra:fresh', order: 5100, text: 'FRESH_SECTION' },
    ]))
    cards.push(appendCard(session, 1, 'L1-10', 110))
    const events = await session.readEvents()
    const surface = session.surface.nodes.map(Number)
    const artifact = readyArtifact('l2-ready', 2, 'L2-1', cards, 20)
    const decision = solveLevel(solveInput(events as AnyRecord[], surface, {
      lod1PrebakeTokens: 50, lod1ReplaceTokens: 100, lod2PlusPrebakeTokens: 10_000, lod2PlusReplaceTokens: 20_000,
    }, [artifact]), 1)
    expect(decision.actions).toHaveLength(1)
    expect(decision.actions[0]).toMatchObject({
      kind: 'promote-artifact', startIndex: 1, endIndex: surface.length - 1,
      parentFoldSeqs: cards.map(card => Number(card.seq)),
    })
    expect(decision.actions[0]?.interveningSystemSeqs).toEqual([Number(incoming.seq)])
    const beforeChars = events.reduce((sum: number, event: AnyRecord) =>
      sum + (event.type === 'system/message' ? event.data.message.content.reduce((n: number, block: AnyRecord) => n + block.text.length, 0) : 0), 0)
    const appendInputs: unknown[] = []
    const originalAppend = session.append.bind(session)
    ;(session as any).append = (...args: any[]) => {
      appendInputs.push(args[0])
      return (originalAppend as any)(...args)
    }
    const committed = await commitHigherLodFold({
      session, startIndex: decision.actions[0]!.startIndex, endIndex: decision.actions[0]!.endIndex, configHash: 'cfg', artifact: artifact as any,
    })
    // H2/M1: gravity is one host-native atomic batch and its coverage excludes
    // transparent system/retry records between parent cards.
    expect(appendInputs).toHaveLength(1)
    expect(Array.isArray(appendInputs[0])).toBe(true)
    expect(appendInputs[0] as unknown[]).toHaveLength(2)
    expect(committed.source.coveredMinSeq).toBe(101)
    expect(committed.source.coveredMaxSeq).toBe(110)
    expect(committed.source.sourceSpans).toEqual([[101, 110]])
    expect(committed.source.summary).toContain('重力合并：已消重')
    const afterEvents = await session.readEvents() as AnyRecord[]
    const nodes = session.surface.nodes.map(Number)
    expect(nodes).toHaveLength(2)
    expect(nodes[0]).toBe(Number(committed.gravity?.mergedSystemSeq))
    expect(nodes[1]).toBe(Number(committed.seq))
    const merged = afterEvents[nodes[0]!].data.message as SystemMessage
    const mergedText = merged.content.map(block => block.type === 'text' ? block.text : '').join('\n')
    expect(mergedText).toContain('IDENTITY')
    expect(mergedText).toContain(newTools)
    expect(mergedText).toContain('FRESH_SECTION')
    expect(mergedText).not.toContain(oldTools)
    expect(mergedText).not.toContain('The following replaces')
    expect((merged.source as any).sections).toHaveLength(3)
    const afterChars = mergedText.length
    expect(afterChars).toBeLessThan(beforeChars)
    const rendered = [
      { kind: 'active' as const, name: 'identity', order: -1000, text: 'IDENTITY', replacement: undefined, complete: false },
      { kind: 'active' as const, name: 'tools:sdk', order: 5000, text: newTools, replacement: undefined, complete: false },
      { kind: 'active' as const, name: 'extra:fresh', order: 5100, text: 'FRESH_SECTION', replacement: undefined, complete: false },
    ]
    const admission = assembleSystemAdmission(admissionState(afterEvents) as any, rendered as any)
    expect(admission).toEqual({ kind: 'append', messages: [] })
    const beforeRestart = sha256Json(session.deriveMessages())
    const restored = restoreRealSession('gravity-scenario-1', afterEvents)
    expect(sha256Json(restored.session.deriveMessages())).toBe(beforeRestart)
    const recalled = await executeRecall(session, { id: 'L2-1', limit: 20 })
    expect(recalled.events.map(event => event.seq)).toEqual(cards.map(card => Number(card.seq)))
    expect(recalled.text).toContain('LOD1级归档，id：L1-1')
    expect(recalled.text).toContain('LOD1级归档，id：L1-10')
  })

  it('scenarios 2 and 3: settles on a frozen L2 floor, then sinks into the head when L2 promotes to L3', async () => {
    const { session } = createRealSession('gravity-scenario-2-3')
    const oldTools = 'OLD_TOOLS_' + 'o'.repeat(300)
    const head = appendSystem(session, systemMessage('sys-15', [
      { name: 'identity', order: -1000, text: 'IDENTITY' },
      { name: 'tools:sdk', order: 5000, text: oldTools },
    ]))
    const frozenL2 = appendCard(session, 2, 'L2-1', 50)
    const headMessageBefore = JSON.stringify((await session.readEvents() as AnyRecord[])[Number(head.seq)].data)
    const l1Cards: AnyRecord[] = []
    for (let index = 11; index <= 15; index += 1) l1Cards.push(appendCard(session, 1, 'L1-' + String(index), 200 + index))
    appendSystem(session, systemMessage('sys-4000', [
      { name: 'tools:sdk', order: 5000, text: 'TOOLS_4000' },
      { name: 'extra:a', order: 6000, text: 'A_ONLY' },
    ]))
    appendSystem(session, systemMessage('sys-5000', [
      { name: 'tools:sdk', order: 5000, text: 'TOOLS_5000' },
      { name: 'extra:b', order: 7000, text: 'B_ONLY' },
    ]))
    for (let index = 16; index <= 18; index += 1) l1Cards.push(appendCard(session, 1, 'L1-' + String(index), 200 + index))
    let events = await session.readEvents() as AnyRecord[]
    let surface = session.surface.nodes.map(Number)
    const l2Ready = readyArtifact('l2-second', 2, 'L2-2', l1Cards, 20)
    const l1Decision = solveLevel(solveInput(events, surface, {
      lod1PrebakeTokens: 40, lod1ReplaceTokens: 80, lod2PlusPrebakeTokens: 10_000, lod2PlusReplaceTokens: 20_000,
    }, [l2Ready]), 1)
    expect(l1Decision.actions).toHaveLength(1)
    const l1Action = l1Decision.actions[0]!
    expect(l1Action).toMatchObject({ startIndex: 2, endIndex: surface.length - 1 })
    const firstCommit = await commitHigherLodFold({
      session, startIndex: l1Action.startIndex, endIndex: l1Action.endIndex, configHash: 'cfg', artifact: l2Ready as any,
    })
    expect(firstCommit.changedStartIndex).toBe(2)
    events = await session.readEvents() as AnyRecord[]
    surface = session.surface.nodes.map(Number)
    expect(surface).toHaveLength(4)
    expect(surface[0]).toBe(Number(head.seq))
    expect(surface[1]).toBe(Number(frozenL2.seq))
    expect(surface[2]).toBe(Number(firstCommit.gravity?.settledSystemSeq))
    expect(surface[3]).toBe(Number(firstCommit.seq))
    expect(JSON.stringify(events[Number(head.seq)].data)).toBe(headMessageBefore)
    const settled = events[surface[2]!].data.message as SystemMessage
    const settledText = settled.content.map(block => block.type === 'text' ? block.text : '').join('\n')
    expect(settledText).toContain('TOOLS_5000')
    expect(settledText).toContain('A_ONLY')
    expect(settledText).toContain('B_ONLY')
    expect(settledText).not.toContain('TOOLS_4000')
    expect(settledText).not.toContain('IDENTITY')
    // Scenario 3: consume both L2 cards and the settled system message between them.
    const firstL2 = events[surface[1]!] as AnyRecord
    const secondL2 = events[surface[3]!] as AnyRecord
    const l3Ready = readyArtifact('l3-first', 3, 'L3-1', [firstL2, secondL2], 10)
    const l2Decision = solveLevel(solveInput(events, surface, {
      lod1PrebakeTokens: 10_000, lod1ReplaceTokens: 20_000, lod2PlusPrebakeTokens: 20, lod2PlusReplaceTokens: 40,
    }, [l3Ready]), 2)
    expect(l2Decision.actions).toHaveLength(1)
    expect(l2Decision.actions[0]?.interveningSystemSeqs).toEqual([surface[2]])
    const secondCommit = await commitHigherLodFold({
      session, startIndex: l2Decision.actions[0]!.startIndex, endIndex: l2Decision.actions[0]!.endIndex, configHash: 'cfg', artifact: l3Ready as any,
    })
    events = await session.readEvents() as AnyRecord[]
    surface = session.surface.nodes.map(Number)
    expect(surface).toHaveLength(2)
    expect(surface[0]).toBe(Number(secondCommit.gravity?.mergedSystemSeq))
    expect(surface[1]).toBe(Number(secondCommit.seq))
    const finalHead = events[surface[0]!].data.message as SystemMessage
    const finalText = finalHead.content.map(block => block.type === 'text' ? block.text : '').join('\n')
    expect(finalText).toContain('IDENTITY')
    expect(finalText).toContain('TOOLS_5000')
    expect(finalText).toContain('A_ONLY')
    expect(finalText).toContain('B_ONLY')
    expect(finalText).not.toContain('TOOLS_4000')
    expect(finalText).not.toContain(oldTools)
    const rendered = [
      { kind: 'active' as const, name: 'identity', order: -1000, text: 'IDENTITY', replacement: undefined, complete: false },
      { kind: 'active' as const, name: 'tools:sdk', order: 5000, text: 'TOOLS_5000', replacement: undefined, complete: false },
      { kind: 'active' as const, name: 'extra:a', order: 6000, text: 'A_ONLY', replacement: undefined, complete: false },
      { kind: 'active' as const, name: 'extra:b', order: 7000, text: 'B_ONLY', replacement: undefined, complete: false },
    ]
    expect(assembleSystemAdmission(admissionState(events) as any, rendered as any)).toEqual({ kind: 'append', messages: [] })
  })

  it('scenario 4: preserves distinct sections and safely concatenates opaque legacy inputs', () => {
    const oldMessage = systemMessage('old', [
      { name: 'identity', order: -1000, text: 'IDENTITY' },
      { name: 'alpha', order: 200, text: 'ALPHA_OLD' },
    ])
    const newMessage = systemMessage('new', [
      { name: 'alpha', order: 200, text: 'ALPHA_NEW', notice: 'The following replaces the earlier instructions from alpha.' },
      { name: 'beta', order: 300, text: 'BETA' },
    ])
    const merged = mergeSystemMessages([oldMessage, newMessage])
    const text = merged.content.map(block => block.type === 'text' ? block.text : '').join('\n')
    expect(text).toContain('IDENTITY')
    expect(text).toContain('ALPHA_NEW')
    expect(text).toContain('BETA')
    expect(text).not.toContain('ALPHA_OLD')
    expect(text).not.toContain('The following replaces')
    expect((merged.source as any).sections.map((section: AnyRecord) => section.name)).toEqual(['identity', 'alpha', 'beta'])
    expect((merged.source as any).sections.map((section: AnyRecord) => section.contentIndex)).toEqual([0, 1, 2])
    const legacyA = { id: 'legacy-a', role: 'system', content: [{ type: 'text', text: 'LEGACY_A' }], source: { kind: 'system-prompt' } } as SystemMessage
    const legacyB = systemMessage('legacy-b', [{ name: 'x', order: 1, text: 'LEGACY_B' }])
    const safe = mergeSystemMessages([legacyA, legacyB])
    expect(safe.content.map(block => block.type === 'text' ? block.text : '')).toEqual(['LEGACY_A', 'LEGACY_B'])
    expect((safe.source as any).sections).toEqual([])
  })

  it('retains out-of-group retirement notices and refuses to roll back sections updated by later system messages', async () => {
    const { session } = createRealSession('gravity-retire-and-supersede')
    const initial = systemMessage('head', [
      { name: 'identity', order: -1000, text: 'IDENTITY_KEEP' },
      { name: 'alpha', order: 200, text: 'ALPHA_OLD' },
      { name: 'beta', order: 300, text: 'BETA_KEEP' },
    ])
    appendSystem(session, initial)
    const retirement = {
      id: 'retire-alpha',
      role: 'system',
      content: [{ type: 'text', text: 'ALPHA_RETIRED_NOTICE' }],
      source: {
        kind: 'system-prompt',
        sections: [{ name: 'alpha', state: 'retired', noticeIndex: [0] }],
      },
    } as unknown as SystemMessage
    const mergedRetirement = mergeSystemMessages([retirement])
    expect(mergedRetirement.content.map(block => block.type === 'text' ? block.text : '')).toEqual(['ALPHA_RETIRED_NOTICE'])
    expect((mergedRetirement.source as any).sections).toEqual([
      { name: 'alpha', state: 'retired', noticeIndex: [0] },
    ])
    appendSystem(session, mergedRetirement)
    let state = admissionState(await session.readEvents() as AnyRecord[])
    expect((state.sections as AnyRecord[]).map(section => section.name)).toEqual(['identity', 'beta'])

    const later = systemMessage('later', [
      { name: 'alpha', order: 200, text: 'ALPHA_RELATER' },
      { name: 'gamma', order: 400, text: 'GAMMA_NEW' },
    ])
    appendSystem(session, later)
    // Merge as if computed from the older group, then append into the newer log.
    const stale = mergeSystemMessages([initial], { laterMessages: [later] })
    expect(stale.content.map(block => block.type === 'text' ? block.text : '')).toEqual(['IDENTITY_KEEP', 'BETA_KEEP'])
    appendSystem(session, stale)
    state = admissionState(await session.readEvents() as AnyRecord[])
    const projected = new Map((state.sections as AnyRecord[]).map(section => [section.name, section.text]))
    expect(projected.get('alpha')).toBe('ALPHA_RELATER')
    expect(projected.get('gamma')).toBe('GAMMA_NEW')
    expect(projected.get('beta')).toBe('BETA_KEEP')
    expect(projected.get('identity')).toBe('IDENTITY_KEEP')
    expect(projected.has('ALPHA_OLD')).toBe(false)

    const resetLater = {
      ...later,
      id: 'later-reset',
      source: { kind: 'system-prompt', reset: true, sections: [] },
    } as unknown as SystemMessage
    const empty = mergeSystemMessages([initial], { laterMessages: [resetLater] })
    expect(empty.content.map(block => block.type === 'text' ? block.text : ''))
      .toEqual(['IDENTITY_KEEP', 'ALPHA_OLD', 'BETA_KEEP'])
    expect((empty.source as any).sections).toEqual([])
  })

  it('never wipes merged content for opaque/reset/complete later writes while suppressing host section rollback', () => {
    const initial = systemMessage('head-content-safety', [
      { name: 'identity', order: -1000, text: 'IDENTITY_KEEP' },
      { name: 'alpha', order: 200, text: 'ALPHA_OLD' },
    ])
    const completeLater = {
      ...systemMessage('complete-later', [{ name: 'beta', order: 300, text: 'BETA_COMPLETE' }]),
      source: {
        kind: 'system-prompt',
        complete: true,
        sections: [{ name: 'beta', order: 300, state: 'active', contentIndex: 0 }],
      },
    } as unknown as SystemMessage
    const opaqueLater = {
      id: 'custom-later',
      role: 'system',
      content: [{ type: 'text', text: 'CUSTOM_SYSTEM_LATER' }],
      source: { kind: 'custom-provider', sections: [] },
    } as unknown as SystemMessage
    const resetLater = {
      ...systemMessage('reset-later', []),
      source: { kind: 'system-prompt', reset: true, sections: [] },
    } as unknown as SystemMessage
    for (const later of [completeLater, opaqueLater, resetLater]) {
      const merged = mergeSystemMessages([initial], { laterMessages: [later] })
      expect(merged.content.map(block => block.type === 'text' ? block.text : ''))
        .toEqual(['IDENTITY_KEEP', 'ALPHA_OLD'])
      expect((merged.source as any).sections).toEqual([])
      const before = admissionState([
        { seq: 0, type: 'system/message', data: { message: initial } },
        { seq: 1, type: 'system/message', data: { message: later } },
      ] as AnyRecord[])
      const after = admissionState([
        { seq: 0, type: 'system/message', data: { message: initial } },
        { seq: 1, type: 'system/message', data: { message: later } },
        { seq: 2, type: 'system/message', data: { message: merged } },
        { seq: 3, type: 'system/message', data: { message: merged } },
      ] as AnyRecord[])
      expect(after).toEqual(before)
    }
  })

  it('drops a right-side retired section from merged content so repeated gravity merges stay canonical and deduplicated', () => {
    const head = systemMessage('tail-retired-head', [
      { name: 'identity', order: -1000, text: 'IDENTITY_CANONICAL' },
      { name: 'beta', order: 300, text: 'BETA_OLD_CONTENT' },
    ])
    const alphaOne = systemMessage('tail-retired-alpha-one', [
      { name: 'alpha', order: 200, text: 'ALPHA_ONE' },
    ])
    const retiredTail = retiredSystemMessage('tail-retired-beta', 'beta', ['BETA_RETIRED_NOTICE'])
    const first = mergeSystemMessages([head, alphaOne], { laterMessages: [retiredTail] })
    expect(first.content.map(block => block.type === 'text' ? block.text : ''))
      .toEqual(['IDENTITY_CANONICAL', 'ALPHA_ONE'])
    expect((first.source as any).sections.map((section: AnyRecord) => section.name))
      .toEqual(['identity', 'alpha'])
    expect(first.content.every((_, index) =>
      (first.source as any).sections.some((section: AnyRecord) => section.contentIndex === index))).toBe(true)

    const alphaTwo = systemMessage('tail-retired-alpha-two', [
      { name: 'alpha', order: 200, text: 'ALPHA_TWO' },
      { name: 'gamma', order: 400, text: 'GAMMA_TWO' },
    ])
    const second = mergeSystemMessages([first, alphaTwo])
    expect(second.content.map(block => block.type === 'text' ? block.text : ''))
      .toEqual(['IDENTITY_CANONICAL', 'ALPHA_TWO', 'GAMMA_TWO'])
    expect((second.source as any).sections.map((section: AnyRecord) => section.name))
      .toEqual(['identity', 'alpha', 'gamma'])
    expect(JSON.stringify(second.content)).not.toContain('ALPHA_ONE')
    expect(JSON.stringify(second.content)).not.toContain('BETA_OLD_CONTENT')

    // Merge 3 is an independent frozen group later in the surface. Historical
    // records from Merge 1/2, a prior no-op, and an early reset must not turn
    // this unrelated merge into an uncoupled `sections: []` fallback.
    const floorDelta = systemMessage('tail-retired-floor-delta', [
      { name: 'delta', order: 100, text: 'DELTA_AFTER_HISTORY' },
    ])
    const floorEpsilon = systemMessage('tail-retired-floor-epsilon', [
      { name: 'epsilon', order: 200, text: 'EPSILON_AFTER_HISTORY' },
    ])
    const earlyReset = {
      id: 'tail-retired-early-reset',
      role: 'system',
      content: [{ type: 'text', text: 'EARLY_RESET_BODY' }],
      source: { kind: 'system-prompt', reset: true },
    } as unknown as SystemMessage
    const historicalNoop = {
      id: 'tail-retired-history-noop',
      role: 'system',
      content: [{ type: 'text', text: 'HISTORICAL_NOOP_BODY' }],
      source: { kind: 'system-prompt', sections: [] },
    } as unknown as SystemMessage
    const third = mergeSystemMessages([floorDelta, floorEpsilon], {
      sourceSeqs: [1200, 1100],
      externalMessages: [
        { seq: 1, message: earlyReset },
        { seq: 500, message: head },
        { seq: 600, message: first },
        { seq: 700, message: second },
        { seq: 800, message: retiredTail },
        { seq: 850, message: historicalNoop },
      ],
    })
    expect(third.content.map(block => block.type === 'text' ? block.text : ''))
      .toEqual(['DELTA_AFTER_HISTORY', 'EPSILON_AFTER_HISTORY'])
    expect((third.source as any).sections.map((section: AnyRecord) => section.name))
      .toEqual(['delta', 'epsilon'])
  })

  it('ignores historical reset/no-op system records outside the merge group while keeping newer unsafe writes guarded', () => {
    const head = systemMessage('scope-head', [
      { name: 'identity', order: -1000, text: 'IDENTITY_SCOPE' },
      { name: 'beta', order: 300, text: 'BETA_SCOPE' },
    ])
    const alpha = systemMessage('scope-alpha', [
      { name: 'alpha', order: 200, text: 'ALPHA_SCOPE' },
    ])
    const historicalReset = {
      id: 'scope-historical-reset',
      role: 'system',
      content: [{ type: 'text', text: 'ANCIENT_RESET_BODY' }],
      source: { kind: 'system-prompt', reset: true },
    } as unknown as SystemMessage
    const historicalNoop = {
      id: 'scope-historical-noop',
      role: 'system',
      content: [{ type: 'text', text: 'HISTORICAL_WHOLE_PROMPT_NOOP' }],
      source: { kind: 'system-prompt', sections: [] },
    } as unknown as SystemMessage
    const merged = mergeSystemMessages([head, alpha], {
      sourceSeqs: [900, 800],
      externalMessages: [
        { seq: 1, message: historicalReset },
        { seq: 850, message: historicalNoop },
      ],
    })
    expect(merged.content.map(block => block.type === 'text' ? block.text : ''))
      .toEqual(['IDENTITY_SCOPE', 'ALPHA_SCOPE', 'BETA_SCOPE'])
    expect((merged.source as any).sections.map((section: AnyRecord) => section.name))
      .toEqual(['identity', 'alpha', 'beta'])

    const stillGuarded = mergeSystemMessages([head, alpha], {
      sourceSeqs: [900, 800],
      externalMessages: [{ seq: 950, message: historicalReset }],
    })
    expect(stillGuarded.content.map(block => block.type === 'text' ? block.text : ''))
      .toEqual(['IDENTITY_SCOPE', 'ALPHA_SCOPE', 'BETA_SCOPE'])
    expect((stillGuarded.source as any).sections).toEqual([])
  })

  it('suppresses a stale GRAVITY section even when its group source seq is older than an external write at a lower log seq than the merged head', () => {
    const staleHead = systemMessage('merged-head-no-beta', [
      { name: 'identity', order: -1000, text: 'IDENTITY_KEEP' },
    ])
    const olderGroupMember = systemMessage('mid-old-beta', [
      { name: 'beta', order: 300, text: 'BETA_ONE' },
    ])
    const externalTail = systemMessage('tail-new-beta', [
      { name: 'beta', order: 300, text: 'BETA_TWO' },
      { name: 'gamma', order: 400, text: 'GAMMA_NEW' },
    ])
    const merged = mergeSystemMessages([staleHead, olderGroupMember], {
      sourceSeqs: [500, 200],
      externalMessages: [{ seq: 300, message: externalTail }],
      laterMessages: [externalTail],
    })
    const mergedText = merged.content.map(block => block.type === 'text' ? block.text : '').join('\n')
    expect(mergedText).toContain('IDENTITY_KEEP')
    expect(mergedText).not.toContain('BETA_ONE')
    expect((merged.source as any).sections.map((section: AnyRecord) => section.name)).toEqual(['identity'])
    const before = admissionState([
      { seq: 0, type: 'system/message', data: { message: olderGroupMember } },
      { seq: 1, type: 'system/message', data: { message: externalTail } },
      { seq: 2, type: 'system/message', data: { message: staleHead } },
    ] as AnyRecord[])
    const after = admissionState([
      { seq: 0, type: 'system/message', data: { message: olderGroupMember } },
      { seq: 1, type: 'system/message', data: { message: externalTail } },
      { seq: 2, type: 'system/message', data: { message: staleHead } },
      { seq: 3, type: 'system/message', data: { message: merged } },
    ] as AnyRecord[])
    const projected = new Map((after.sections as AnyRecord[]).map(section => [section.name, section.text]))
    expect(projected.get('beta')).toBe('BETA_TWO')
    expect(projected.get('gamma')).toBe('GAMMA_NEW')
    expect(after).toEqual(before)
  })

  it('keeps an in-group active-then-retired notice after a frozen floor when an earlier live section exists', async () => {
    const { session } = createRealSession('gravity-floor-retired-notice')
    appendSystem(session, systemMessage('head-alpha', [
      { name: 'alpha', order: 200, text: 'ALPHA_HEAD_LIVE' },
    ]))
    appendCard(session, 2, 'L2-1', 50)
    const first = appendCard(session, 1, 'L1-1', 101)
    appendSystem(session, systemMessage('mid-alpha-two', [
      { name: 'alpha', order: 200, text: 'ALPHA_TWO' },
    ]))
    appendSystem(session, retiredSystemMessage('mid-alpha-retired', 'alpha', ['ALPHA_RETIRED_NOTICE']))
    const second = appendCard(session, 1, 'L1-2', 102)
    const artifact = readyArtifact('floor-sink', 2, 'L2-2', [first, second], 20)
    const committed = await commitHigherLodFold({
      session,
      startIndex: session.surface.nodes.map(Number).indexOf(Number(first.seq)),
      endIndex: session.surface.nodes.map(Number).indexOf(Number(second.seq)),
      configHash: 'cfg',
      artifact: artifact as any,
    })
    const events = await session.readEvents() as AnyRecord[]
    expect(committed.gravity?.settledSystemSeq).toBeDefined()
    const settled = events[Number(committed.gravity?.settledSystemSeq)]!.data.message as SystemMessage
    const settledText = settled.content.map(block => block.type === 'text' ? block.text : '').join('\n')
    expect(settledText).toContain('ALPHA_RETIRED_NOTICE')
    expect((settled.source as any).sections).toEqual([
      { name: 'alpha', state: 'retired', noticeIndex: [0] },
    ])
    const state = admissionState(events)
    expect((state.sections as AnyRecord[]).some(section => section.name === 'alpha')).toBe(false)
    expect(assembleSystemAdmission(state as any, [] as any)).toEqual({ kind: 'append', messages: [] })
  })

  it('second gravity merge cannot roll back an external SYS_tail that is older in seq than the merged head', async () => {
    const { session } = createRealSession('gravity-second-merge-tail')
    appendSystem(session, systemMessage('head-old', [
      { name: 'identity', order: -1000, text: 'IDENTITY' },
      { name: 'beta', order: 300, text: 'BETA_ONE' },
    ]))
    const c1 = appendCard(session, 1, 'L1-1', 101)
    appendSystem(session, systemMessage('mid-one', [
      { name: 'alpha', order: 200, text: 'ALPHA_ONLY' },
    ]))
    const c2 = appendCard(session, 1, 'L1-2', 102)
    appendSystem(session, systemMessage('mid-beta', [
      { name: 'beta', order: 300, text: 'BETA_ONE' },
    ]))
    const c3 = appendCard(session, 1, 'L1-3', 103)
    const c4 = appendCard(session, 1, 'L1-4', 104)
    appendSystem(session, systemMessage('tail-beta-two', [
      { name: 'beta', order: 300, text: 'BETA_TWO' },
      { name: 'gamma', order: 400, text: 'GAMMA_TAIL' },
    ]))
    let surface = session.surface.nodes.map(Number)
    const l2a = readyArtifact('second-head-l2a', 2, 'L2-1', [c1, c2], 20)
    await commitHigherLodFold({
      session,
      startIndex: surface.indexOf(Number(c1.seq)),
      endIndex: surface.indexOf(Number(c2.seq)),
      configHash: 'cfg',
      artifact: l2a as any,
    })
    surface = session.surface.nodes.map(Number)
    const l2b = readyArtifact('second-head-l2b', 2, 'L2-2', [c3, c4], 20)
    await commitHigherLodFold({
      session,
      startIndex: surface.indexOf(Number(c3.seq)),
      endIndex: surface.indexOf(Number(c4.seq)),
      configHash: 'cfg',
      artifact: l2b as any,
    })
    const eventsBefore = await session.readEvents() as AnyRecord[]
    surface = session.surface.nodes.map(Number)
    const mergedL2 = surface
      .map(seq => eventsBefore[seq])
      .filter((event): event is AnyRecord => event !== undefined && event.data?.source?.kind === 'ctxlod-lod2')
    expect(mergedL2).toHaveLength(2)
    const l3 = readyArtifact('second-head-l3', 3, 'L3-1', mergedL2, 10)
    const committed = await commitHigherLodFold({
      session,
      startIndex: surface.indexOf(Number(mergedL2[0]!.seq)),
      endIndex: surface.indexOf(Number(mergedL2[1]!.seq)),
      configHash: 'cfg',
      artifact: l3 as any,
    })
    const events = await session.readEvents() as AnyRecord[]
    const mergedSystem = events[Number(committed.gravity?.mergedSystemSeq)]!.data.message as SystemMessage
    expect((mergedSystem.source as any).sections.some((section: AnyRecord) => section.name === 'beta')).toBe(false)
    const projected = new Map((admissionState(events).sections as AnyRecord[]).map(section => [section.name, section.text]))
    expect(projected.get('beta')).toBe('BETA_TWO')
    expect(projected.get('gamma')).toBe('GAMMA_TAIL')
    expect(projected.get('identity')).toBe('IDENTITY')
  })

  it('scenario 5: skips tiny non-system islands for a later big one and falls back only past the replace line', () => {
    const rules: Partial<SolverRules> = {
      lod1PrebakeTokens: 75_000, lod1ReplaceTokens: 100_000,
      lod2PlusPrebakeTokens: 1_000_000, lod2PlusReplaceTokens: 1_000_000,
    }
    const l1 = (startIndex: number, tokens: number, foldSeq: number): SolverBlock => ({
      id: 'L1:' + String(foldSeq), startIndex, endIndex: startIndex, kind: 'artifact', level: 1,
      currentTokens: tokens, rawTokens: tokens, sourceSpans: [[foldSeq, foldSeq]], protected: false, zoomHeat: 0, foldSeq,
    })
    const barrier = (startIndex: number, suffix: string): SolverBlock => ({
      id: 'foreign:' + suffix, startIndex, endIndex: startIndex, kind: 'opaque', level: 0,
      currentTokens: 500, rawTokens: 500, sourceSpans: [[900 + startIndex, 900 + startIndex]], protected: true, zoomHeat: 0,
    })
    const input = (blocks: SolverBlock[]): SolverInput => ({
      sessionId: 'islands', blocks, nodeTokens: blocks.map(block => block.currentTokens),
      baseTokens: 0, contextWindow: 1_000_000, lastCachedIdx: null, availableArtifacts: [], measureLod1: () => ({ cardTokens: 1, rawTokens: 1 }), rules,
    })
    const big = solveLevel(input([
      l1(0, 10_000, 10), l1(1, 10_000, 11), barrier(2, 'b'), l1(3, 40_000, 12), l1(4, 40_000, 13),
    ]), 1)
    expect(big.prebakeRequests).toHaveLength(1)
    expect(big.prebakeRequests[0]).toMatchObject({ parentFoldSeqs: [12, 13], windowTokens: 80_000 })
    const tiny = [
      l1(0, 14_000, 20), l1(1, 14_000, 21), barrier(2, 'a'),
      l1(3, 14_000, 22), l1(4, 14_000, 23), barrier(5, 'b'),
      l1(6, 14_000, 24), l1(7, 14_000, 25), barrier(8, 'c'),
      l1(9, 14_000, 26), l1(10, 14_000, 27),
    ]
    const fallback = solveLevel(input(tiny), 1)
    expect(fallback.prebakeRequests).toHaveLength(1)
    expect(fallback.prebakeRequests[0]).toMatchObject({
      parentFoldSeqs: [20, 21], windowTokens: 28_000, reason: 'pressure',
    })
  })

  it('scenario 6: retry-only barriers are transparent and do not become L2 parents', async () => {
    const { session } = createRealSession('gravity-retry-marker')
    appendSystem(session, systemMessage('sys-retry-test', [{ name: 'identity', order: -1000, text: 'I' }]))
    const first = appendCard(session, 1, 'L1-1', 301)
    const retry = session.append('user/message', {
      id: 'retry-control', role: 'user', content: [], source: { kind: 'retry', rpcId: 'rpc-1' },
    } as any, { surfaceOp: 'append' }) as AnyRecord
    const second = appendCard(session, 1, 'L1-2', 302)
    const events = await session.readEvents() as AnyRecord[]
    const surface = session.surface.nodes.map(Number)
    const artifact = readyArtifact('l2-after-retry', 2, 'L2-1', [first, second], 1)
    const decision = solveLevel(solveInput(events, surface, {
      lod1PrebakeTokens: 20, lod1ReplaceTokens: 40, lod2PlusPrebakeTokens: 10_000, lod2PlusReplaceTokens: 20_000,
    }, [artifact]), 1)
    expect(decision.actions).toHaveLength(1)
    expect(decision.actions[0]).toMatchObject({
      startIndex: 1, endIndex: 3, parentFoldSeqs: [Number(first.seq), Number(second.seq)],
    })
    expect(decision.actions[0]?.interveningSystemSeqs).toBeUndefined()
    const committed = await commitHigherLodFold({
      session, startIndex: 1, endIndex: 3, configHash: 'cfg', artifact: artifact as any,
    })
    expect(committed.gravity?.consumedRetrySeqs).toEqual([Number(retry.seq)])
    expect(session.surface.nodes.map(Number)).toHaveLength(2)
    expect(session.surface.nodes.map(Number)[1]).toBe(Number(committed.seq))
  })

  it('never lets retained system nodes subsidize an unprofitable higher artifact', () => {
    const blocks: SolverBlock[] = [
      {
        id: 'card:1', startIndex: 0, endIndex: 0, kind: 'artifact', level: 1,
        currentTokens: 20, rawTokens: 20, sourceSpans: [[10, 10]], protected: false, zoomHeat: 0, foldSeq: 1,
      },
      {
        id: 'system:2', startIndex: 1, endIndex: 1, kind: 'opaque', level: 0,
        currentTokens: 1000, rawTokens: 0, sourceSpans: [[2, 2]], protected: true, zoomHeat: 0, systemMessage: true,
      },
      {
        id: 'card:3', startIndex: 2, endIndex: 2, kind: 'artifact', level: 1,
        currentTokens: 20, rawTokens: 20, sourceSpans: [[11, 11]], protected: false, zoomHeat: 0, foldSeq: 3,
      },
    ]
    const expensive = {
      id: 'tempting-to-cheat', level: 2, cardId: 'L2-1',
      text: 'LOD2级归档，id：L2-1\nsummary', cardTokens: 50,
      sourceSpans: [[10, 11]], parentFoldSeqs: [1, 3],
    }
    const decision = solveLevel({
      sessionId: 'profitability', blocks,
      nodeTokens: [20, 1000, 20], baseTokens: 0, contextWindow: 1_000_000, lastCachedIdx: null,
      availableArtifacts: [expensive as any], measureLod1: () => ({ cardTokens: 1, rawTokens: 1 }),
      rules: { lod1PrebakeTokens: 20, lod1ReplaceTokens: 40, lod2PlusPrebakeTokens: 10_000, lod2PlusReplaceTokens: 20_000 },
    }, 1)
    expect(decision.actions).toEqual([])
    expect(decision.prebakeRequests).toEqual([
      expect.objectContaining({ parentFoldSeqs: [1, 3], windowTokens: 40 }),
    ])
  })
})
