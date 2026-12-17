import type { ContentBlock, ImageBlock } from '@deepseek-ai/dsh-llm'
import { Session } from '@deepseek-ai/dsh-session-store'

export type AnyRecord = Record<string, any>

let messageCounter = 0
function nextId(prefix: string): string {
  messageCounter += 1
  return prefix + '-' + String(messageCounter)
}

export class FakeSession {
  readonly id: string
  events: AnyRecord[]
  seq: number
  surface: {
    nodes: number[]
    systemNodes: unknown[]
    replaceGeneration: number
    contentGeneration: number
  }
  readCalls: [number, number][] = []

  constructor(id = 'session-test', events: AnyRecord[] = []) {
    this.id = id
    this.events = events
    this.seq = events.length
    this.surface = {
      nodes: events.map(event => Number(event.seq)),
      systemNodes: [],
      replaceGeneration: 0,
      contentGeneration: 0,
    }
  }

  setSurface(nodes: number[], replaceGeneration = 1): void {
    this.surface.nodes = [...nodes]
    this.surface.replaceGeneration = replaceGeneration
  }

  resetReads(): void {
    this.readCalls = []
  }

  async readEvents(fromSeq = 0, toSeqExclusive = this.events.length): Promise<AnyRecord[]> {
    const from = Number(fromSeq)
    const to = Number(toSeqExclusive)
    this.readCalls.push([from, to])
    return this.events.slice(from, to)
  }

  appendFake(record: { type: string; data: unknown; ignorable?: true }): number {
    const seq = this.events.length
    const event: AnyRecord = {
      seq,
      time: 0,
      type: record.type,
      data: record.data,
      ...(record.ignorable === true ? { ignorable: true } : {}),
    }
    this.events.push(event)
    this.seq = this.events.length
    return seq
  }
}

export function event(seq: number, type: string, data: unknown, extra: AnyRecord = {}): AnyRecord {
  return { seq, time: 0, type, data, ...extra }
}

export function userEvent(
  seq: number,
  content: string | ContentBlock[],
  options: { source?: AnyRecord; extra?: AnyRecord } = {},
): AnyRecord {
  const blocks: ContentBlock[] = typeof content === 'string'
    ? [{ type: 'text', text: content }]
    : content
  return event(seq, 'user/message', {
    id: nextId('user'),
    role: 'user',
    content: blocks,
    source: options.source ?? { kind: 'user' },
  }, options.extra ?? {})
}

export function assistantEvent(
  seq: number,
  content: string | ContentBlock[],
  extra: AnyRecord = {},
): AnyRecord {
  const blocks: ContentBlock[] = typeof content === 'string'
    ? [{ type: 'text', text: content }]
    : content
  return event(seq, 'assistant/message', {
    turn: 1,
    step: 1,
    message: {
      id: nextId('assistant'),
      role: 'assistant',
      content: blocks,
      source: { kind: 'model', provider: 'test', model: 'test-model' },
    },
    stream: [],
  }, extra)
}

export function toolCallEvent(seq: number, name: string, args: unknown, callId: string): AnyRecord {
  return event(seq, 'tool/call', {
    turn: 1,
    step: 1,
    callId,
    name,
    arguments: typeof args === 'string' ? args : JSON.stringify(args),
  })
}

export function toolResultEvent(
  seq: number,
  callId: string,
  content: string | ContentBlock[],
  options: { isError?: boolean; useSourceFallback?: boolean } = {},
): AnyRecord {
  const blocks: ContentBlock[] = typeof content === 'string'
    ? [{ type: 'text', text: content }]
    : content
  const source: AnyRecord = { kind: 'tool' }
  if (options.useSourceFallback === true) source.callId = callId
  return event(seq, 'tool/result', {
    turn: 1,
    step: 1,
    message: {
      id: nextId('tool-result'),
      role: 'tool',
      content: blocks,
      source,
      ...(options.useSourceFallback === true ? {} : { toolCallId: callId }),
      ...(options.isError === true ? { isError: true } : {}),
    },
  })
}

export function textBlock(text: string): ContentBlock {
  return { type: 'text', text }
}

export function reasoningBlock(text: string): ContentBlock {
  return { type: 'reasoning', text }
}

export function imageBlock(id: string, name?: string): ImageBlock {
  return {
    type: 'image',
    attachment: {
      attachmentId: 'sha256:' + id,
      mediaType: 'image/png',
      bytes: 128,
      width: 64,
      height: 48,
      ...(name !== undefined ? { name } : {}),
    },
  } as unknown as ImageBlock
}

export function foldSource(kind: 'ctxlod-lod1' | 'ctxlod-lod2', spans: [number, number][], cardId?: string): AnyRecord {
  const level = kind === 'ctxlod-lod1' ? 1 : 2
  return {
    kind,
    form: 'notice',
    summary: 'ctxlod frozen history',
    schemaVersion: 1,
    configHash: 'test-config',
    coveredMinSeq: Math.min(...spans.map(span => span[0])),
    coveredMaxSeq: Math.max(...spans.map(span => span[1])),
    sourceSpans: spans,
    rawTokens: 100,
    cardTokens: 20,
    nodeCount: spans.length,
    cardId: cardId ?? ('L' + String(level) + '-1'),
    level,
    childCardIds: [],
    descendantRanges: [],
    mediaRefs: [],
    skills: [],
    files: [],
    ...(level >= 2 ? { directives: [] } : {}),
  }
}

export function foldEvent(
  seq: number,
  kind: 'ctxlod-lod1' | 'ctxlod-lod2',
  spans: [number, number][],
  text?: string,
  cardId?: string,
): AnyRecord {
  const level = kind === 'ctxlod-lod1' ? 1 : 2
  const id = cardId ?? ('L' + String(level) + '-' + String(Math.max(1, seq)))
  const range = spans.length === 0 ? '0-0' : String(Math.min(...spans.map(span => span[0]))) + '-' + String(Math.max(...spans.map(span => span[1])))
  const body = text ?? ('LOD' + String(level) + '级归档，id：' + id + '\n原始步骤seq范围：' + range)
  return userEvent(seq, body, { source: foldSource(kind, spans, id) })
}

export interface FakeRestrictionAgent {
  session: AnyRecord
  restrictions: AnyRecord[]
  lifts: number
  ctx: {
    tools: { restrict: (filter: AnyRecord) => () => void }
    effect: (callback: () => (() => void) | void, label?: string) => () => void
  }
}

export function fakeAgent(session: AnyRecord): FakeRestrictionAgent {
  const agent: FakeRestrictionAgent = {
    session,
    restrictions: [],
    lifts: 0,
    ctx: {
      tools: {
        restrict(filter: AnyRecord) {
          agent.restrictions.push(filter)
          let lifted = false
          return () => {
            if (lifted) return
            lifted = true
            agent.lifts += 1
          }
        },
      },
      effect(callback: () => (() => void) | void) {
        const cleanup = callback()
        let disposed = false
        return () => {
          if (disposed) return
          disposed = true
          cleanup?.()
        }
      },
    },
  }
  return agent
}

/** Minimal SessionData adapter: enough for real Session.fromData create/restore replay. */
export class MemorySessionData {
  readonly header: AnyRecord
  readonly inheritedEventCount: number
  events: AnyRecord[]

  constructor(id = 'real-session', events: AnyRecord[] = [], isSeeded = false, inheritedEventCount = 0) {
    this.header = { version: 4, id, createdAt: 0, isSeeded }
    this.inheritedEventCount = inheritedEventCount
    this.events = [...events]
  }

  get seq(): number { return this.events.length }
  get isEmpty(): boolean { return this.events.length === 0 }
  getState(): undefined { return undefined }
  snapshotEvents(from = 0, to = this.events.length): AnyRecord[] { return this.events.slice(from, to) }
  async readEvents(from = 0, to = this.events.length): Promise<AnyRecord[]> { return this.events.slice(from, to) }
  append(events: AnyRecord[]): void { this.events.push(...events) }
  async flush(): Promise<void> {}
  async close(): Promise<void> {}
}

export function createRealSession(id = 'real-session'): { session: Session; data: MemorySessionData } {
  const data = new MemorySessionData(id)
  const session = Session.fromData(data as any, { mode: 'create' })
  return { session, data }
}

export function restoreRealSession(id: string, events: AnyRecord[], isSeeded = false, inheritedEventCount = 0): { session: Session; data: MemorySessionData } {
  const data = new MemorySessionData(id, events, isSeeded, inheritedEventCount)
  const session = Session.fromData(data as any, { mode: 'restore' })
  return { session, data }
}

export function appendUserMessage(session: Session, text: string | ContentBlock[], source: AnyRecord = { kind: 'user' }): AnyRecord {
  const blocks: ContentBlock[] = typeof text === 'string' ? [{ type: 'text', text }] : text
  return session.append('user/message', {
    id: nextId('real-user'), role: 'user', content: blocks, source,
  } as any, { surfaceOp: 'append' }) as AnyRecord
}

export function appendAssistantMessage(session: Session, content: string | ContentBlock[]): AnyRecord {
  const blocks: ContentBlock[] = typeof content === 'string' ? [{ type: 'text', text: content }] : content
  return session.append('assistant/message', {
    turn: 1,
    step: 1,
    message: {
      id: nextId('real-assistant'),
      role: 'assistant',
      content: blocks,
      source: { kind: 'model', provider: 'test', model: 'test-model' },
    },
    stream: [],
  } as any, { surfaceOp: 'append' }) as AnyRecord
}

export function appendToolCall(session: Session, name: string, args: unknown, callId: string): AnyRecord {
  return session.append('tool/call', {
    turn: 1, step: 1, callId, name, arguments: typeof args === 'string' ? args : JSON.stringify(args),
  } as any) as AnyRecord
}

export function appendToolResult(session: Session, callId: string, content: string | ContentBlock[], isError = false): AnyRecord {
  const blocks: ContentBlock[] = typeof content === 'string' ? [{ type: 'text', text: content }] : content
  return session.append('tool/result', {
    turn: 1,
    step: 1,
    message: {
      id: nextId('real-result'),
      role: 'tool',
      content: blocks,
      source: { kind: 'tool', callId },
      toolCallId: callId,
      ...(isError ? { isError: true } : {}),
    },
  } as any, { surfaceOp: 'append' }) as AnyRecord
}
