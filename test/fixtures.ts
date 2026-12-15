import type { ContentBlock, ImageBlock } from '@deepseek-ai/dsh-llm'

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

export function foldSource(kind: 'ctxlod-lod1' | 'ctxlod-lod2', spans: [number, number][]): AnyRecord {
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
  }
}

export function foldEvent(
  seq: number,
  kind: 'ctxlod-lod1' | 'ctxlod-lod2',
  spans: [number, number][],
  text = '<lod1>frozen card</lod1>',
): AnyRecord {
  return userEvent(seq, text, { source: foldSource(kind, spans) })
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
