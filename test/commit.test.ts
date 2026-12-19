import { createHash } from 'node:crypto'
import { describe, expect, it } from 'vitest'
import { executeRecall } from '../src/host/recall.js'
import {
  FoldConflictError,
  commitLod1Fold,
  withActiveFoldLock,
} from '../src/host/commit.js'
import {
  appendAssistantMessage,
  appendToolCall,
  appendToolResult,
  appendUserMessage,
  createRealSession,
  imageBlock,
  reasoningBlock,
  restoreRealSession,
  textBlock,
} from './fixtures.js'

function sha256(value: unknown): string {
  return createHash('sha256').update(JSON.stringify(value), 'utf8').digest('hex')
}

async function buildFoldableRealSession(id: string) {
  const { session, data } = createRealSession(id)
  appendUserMessage(session, 'Please investigate the failure.')
  appendAssistantMessage(session, [
    reasoningBlock('HIDDEN REASONING '.repeat(100)),
    textBlock('I will inspect and run the test.'),
    imageBlock('shot-1', 'shot.png'),
    { type: 'tool-call', id: 'call-1', name: 'pwsh', arguments: JSON.stringify({ description: 'run tests', command: 'npm test' }) } as any,
  ])
  appendToolCall(session, 'pwsh', { description: 'run tests', command: 'npm test' }, 'call-1')
  appendToolResult(session, 'call-1', 'TEST OUTPUT ' + 'T'.repeat(18000))
  appendAssistantMessage(session, 'Final conclusion.')
  return { session, data }
}

describe('commitLod1Fold (real DSH Session)', () => {
  it('uses the causally expanded surface slice for the host replace interval', async () => {
    const { session } = createRealSession('commit-expanded')
    appendUserMessage(session, 'task')
    appendAssistantMessage(session, [{ type: 'tool-call', id: 'call-x', name: 'pwsh', arguments: '{}' } as any])
    appendToolCall(session, 'pwsh', { description: 'verify', command: 'echo ok' }, 'call-x')
    appendToolResult(session, 'call-x', 'ok')
    appendAssistantMessage(session, 'final')
    expect(session.surface.nodes.map(Number)).toEqual([0, 1, 3, 4])

    const committed = await commitLod1Fold({ session, startIndex: 2, endIndex: 2, configHash: 'cfg' })
    expect(committed.plan.startIndex).toBe(1)
    expect(committed.plan.endIndex).toBe(2)
    // Only seq 0, the new fold, and seq 4 remain; the call/result pair moved together.
    expect(session.surface.nodes.map(Number)).toEqual([0, Number(committed.seq), 4])
    const foldEvent: any = (await session.readEvents())[Number(committed.seq)]
    expect(foldEvent.surfaceOp).toEqual({ op: 'replace', startSeq: 1, endSeq: 3 })
    expect(foldEvent.sourceEventSeqs).toEqual([1, 3])
  })

  it('atomically replaces the range, freezes metadata, survives restore byte-identically, and remains recallable', async () => {
    const { session, data } = await buildFoldableRealSession('commit-real')
    const baselineNodes = [...session.surface.nodes].map(Number)
    expect(baselineNodes).toEqual([0, 1, 3, 4])
    const beforeEvents = await session.readEvents()

    const committed = await commitLod1Fold({ session, startIndex: 0, endIndex: 3, configHash: 'cfg-real' })
    expect(committed.plan.sourceEventSeqs).toEqual(baselineNodes)
    expect(committed.plan.sourceSpans).toEqual([[0, 4]])
    expect(committed.source.kind).toBe('ctxlod-lod1')
    expect(committed.source.form).toBe('notice')
    expect(committed.source.summary).toMatch(/^L1-1 · 覆盖 seq 0-4 · .*压缩 .* · 无趁热自总结 · 重力合并：无$/)
    expect(committed.source.cardId).toBe('L1-1')
    expect(committed.source.level).toBe(1)
    expect(committed.source.mediaRefs).toEqual([{ mediaId: 'M-1', seq: 1, attachmentId: 'sha256:shot-1', mime: 'image/png' }])
    expect(committed.text.startsWith('LOD1级归档，id：L1-1\n原始步骤seq范围：0-4\n')).toBe(true)
    expect(committed.source.configHash).toBe('cfg-real')
    expect(committed.source.sourceSpans).toEqual([[0, 4]])
    expect(committed.source.rawTokens).toBeGreaterThan(committed.source.cardTokens)
    expect(session.surface.nodes.map(Number)).toEqual([Number(committed.seq)])

    const derived = session.deriveMessages()
    expect(derived).toHaveLength(1)
    expect(derived[0]?.role).toBe('user')
    expect((derived[0] as any).content).toEqual([{ type: 'text', text: committed.text }])
    expect((derived[0] as any).source.kind).toBe('ctxlod-lod1')
    expect((derived[0] as any).source.summary).toBe(committed.source.summary)

    const afterEvents = await session.readEvents()
    // Raw history remains append-only and lossless.
    expect(afterEvents.slice(0, beforeEvents.length).map(e => e.seq)).toEqual(beforeEvents.map(e => e.seq))
    expect(afterEvents.length).toBe(beforeEvents.length + 1)
    const foldEvent: any = afterEvents[Number(committed.seq)]
    expect(foldEvent.type).toBe('user/message')
    expect(foldEvent.surfaceOp).toEqual({ op: 'replace', startSeq: baselineNodes[0], endSeq: baselineNodes[baselineNodes.length - 1] })
    expect(foldEvent.sourceEventSeqs).toEqual(baselineNodes)
    expect(foldEvent.data.source).toMatchObject(committed.source)

    const hashBeforeRestart = sha256(session.deriveMessages())
    const restored = restoreRealSession('commit-real', data.events)
    const hashAfterRestart = sha256(restored.session.deriveMessages())
    expect(hashAfterRestart).toBe(hashBeforeRestart)
    expect(restored.session.surface.nodes.map(Number)).toEqual([Number(committed.seq)])

    const recalled = await executeRecall(restored.session, { seq: '1' })
    expect(recalled.status).toBe('folded')
    expect(recalled.folded).toEqual({ seq: Number(committed.seq), level: 'lod1', cardId: 'L1-1' })
    expect(recalled.text).toContain('I will inspect and run the test.')
    expect(recalled.text).toContain('HIDDEN REASONING')
    expect(recalled.images.map(image => image.attachmentId)).toEqual(['sha256:shot-1'])
    expect(recalled.text).toContain('ctx_recall page')

    const toolResultRecall = await executeRecall(restored.session, { seq: '3' })
    expect(toolResultRecall.status).toBe('folded')
    expect(toolResultRecall.text).toContain('TEST OUTPUT ' + 'T'.repeat(1000))
    expect(toolResultRecall.truncated).toBe(true)

    // Already-frozen LOD1 is never re-rendered or folded again.
    await expect(commitLod1Fold({ session: restored.session, startIndex: 0, endIndex: 0, configHash: 'cfg-real' }))
      .rejects.toBeInstanceOf(FoldConflictError)
  })

  it('fails closed without appending when the surface changes while the snapshot is being prepared', async () => {
    const { session } = createRealSession('commit-race')
    appendUserMessage(session, 'one')
    appendUserMessage(session, 'two')
    appendUserMessage(session, 'three')
    let raced = false
    const racingSession: any = {
      id: session.id,
      get surface() { return session.surface },
      get seq() { return session.seq },
      async readEvents() {
        const snapshot = await session.readEvents()
        if (!raced) {
          raced = true
          appendUserMessage(session, 'four (concurrent)')
        }
        return snapshot
      },
      append: session.append.bind(session),
    }
    await expect(commitLod1Fold({ session: racingSession, startIndex: 0, endIndex: 1, configHash: 'cfg' }))
      .rejects.toBeInstanceOf(FoldConflictError)
    const events = await session.readEvents()
    expect(events).toHaveLength(4)
    expect(session.surface.nodes).toHaveLength(4)
    expect(events.some((e: any) => e.data?.source?.kind === 'ctxlod-lod1')).toBe(false)
  })

  it('commits across a host-rewritten tool/result without resurrecting its old seq or losing its call', async () => {
    const { session } = createRealSession('commit-rewritten-result')
    appendUserMessage(session, 'task')
    appendAssistantMessage(session, [{ type: 'tool-call', id: 'c-rewrite', name: 'pwsh', arguments: '{"command":"echo hi"}' } as any])
    appendToolCall(session, 'pwsh', { command: 'echo hi' }, 'c-rewrite')
    const oldResult: any = appendToolResult(session, 'c-rewrite', 'old output')
    appendAssistantMessage(session, 'final')
    const rewritten: any = session.append('tool/result', {
      turn: 1, step: 1,
      message: {
        ...oldResult.data.message,
        content: [{ type: 'text', text: 'REWRITTEN OUTPUT' }],
      },
    } as any, { surfaceOp: { op: 'replace', startSeq: 3 as any, endSeq: 3 as any }, sourceEventSeqs: [3 as any] })
    expect(session.surface.nodes.map(Number)).toEqual([0, 1, Number(rewritten.seq), 4])

    const committed = await commitLod1Fold({ session, startIndex: 1, endIndex: 2, configHash: 'cfg-rewrite' })
    expect(committed.plan.sourceEventSeqs).toEqual([1, Number(rewritten.seq)])
    expect(committed.plan.sourceSpans.some(([start, end]) => start <= 3 && 3 <= end)).toBe(false)
    expect(committed.text).toContain('- 动作：pwsh: echo (ok)')
    expect(committed.text).toContain('(ok)')
    expect(committed.text).not.toContain('(pending)')
    expect(session.surface.nodes.map(Number)).toEqual([0, Number(committed.seq), 4])
    const recalled = await executeRecall(session, { seq: String(rewritten.seq) })
    expect(recalled.status).toBe('folded')
    expect(recalled.text).toContain('REWRITTEN OUTPUT')
  })

  it('fails closed when only a log-only event is appended while the snapshot is pending', async () => {
    const { session } = createRealSession('commit-log-race')
    appendUserMessage(session, 'one')
    appendUserMessage(session, 'two')
    let raced = false
    const racingSession: any = {
      id: session.id,
      get surface() { return session.surface },
      get seq() { return session.seq },
      async readEvents() {
        const snapshot = await session.readEvents()
        if (!raced) {
          raced = true
          session.append('turn/start', { turn: 99 })
        }
        return snapshot
      },
      append: session.append.bind(session),
    }
    await expect(commitLod1Fold({ session: racingSession, startIndex: 0, endIndex: 1, configHash: 'cfg' }))
      .rejects.toBeInstanceOf(FoldConflictError)
    const events = await session.readEvents()
    expect(events).toHaveLength(3)
    expect(session.surface.nodes).toHaveLength(2)
    expect(events.some((e: any) => e.data?.source?.kind === 'ctxlod-lod1')).toBe(false)
  })

  it('rejects invalid indices and system/message nodes before rendering', async () => {
    const { session } = createRealSession('commit-system')
    session.append('system/message', {
      turn: 0, step: 0,
      message: { id: 'sys-1', role: 'system', content: [{ type: 'text', text: 'system' }], source: { kind: 'system-prompt' } },
    } as any, { surfaceOp: 'append' })
    appendUserMessage(session, 'hello')
    await expect(commitLod1Fold({ session, startIndex: 0, endIndex: 1, configHash: 'cfg' })).rejects.toBeInstanceOf(FoldConflictError)
    await expect(commitLod1Fold({ session, startIndex: 5, endIndex: 6, configHash: 'cfg' })).rejects.toBeInstanceOf(FoldConflictError)
    expect(session.surface.nodes).toHaveLength(2)
  })
})

describe('activeFolds mutex', () => {
  it('serializes fold entry points per session', async () => {
    const seen: string[] = []
    let release!: () => void
    const gate = new Promise<void>(resolve => { release = resolve })
    const session = { id: 'lock-test-session' }
    const first = withActiveFoldLock(session, async () => {
      seen.push('a-start')
      await gate
      seen.push('a-end')
      return 'a'
    })
    const second = withActiveFoldLock(session, async () => {
      seen.push('b-start')
      seen.push('b-end')
      return 'b'
    })
    await new Promise(resolve => setTimeout(resolve, 0))
    expect(seen).toEqual(['a-start'])
    release()
    expect(await Promise.all([first, second])).toEqual(['a', 'b'])
    expect(seen).toEqual(['a-start', 'a-end', 'b-start', 'b-end'])
  })
})
