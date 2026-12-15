import { describe, expect, it } from 'vitest'
import { buildTranscript, DELEGATION_TRAILER } from '../src/core/transcript.js'
import { estimateTokens } from '../src/core/tokens.js'
import {
  assistantEvent,
  event,
  imageBlock,
  reasoningBlock,
  textBlock,
  toolCallEvent,
  toolResultEvent,
  userEvent,
} from './fixtures.js'

describe('transcript: verbatim bodies and six-class identities', () => {
  it('preserves human and assistant text in full (including very long bodies)', () => {
    const huge = 'X'.repeat(5000)
    const events = [
      userEvent(0, 'FIRST\n' + huge),
      assistantEvent(1, 'REPLY\n' + huge + '\nEND'),
    ]
    const built = buildTranscript(events as any)
    const joined = built.lines.join('\n')
    expect(joined).toContain('[User#0]\nFIRST\n' + huge)
    expect(joined).toContain('[Assistant#1]\nREPLY\n' + huge + '\nEND')
    expect(joined.length).toBeGreaterThan(10_000)
  })

  it('renders complete outbound prompts as To-Subagent / To-Agent / To-Schedule entries', () => {
    const subPrompt = 'SUBAGENT FULL PROMPT ' + 'A'.repeat(1200)
    const forkPrompt = 'FORK FULL PROMPT ' + 'B'.repeat(1200)
    const msg = 'AGENT MESSAGE ' + 'C'.repeat(600)
    const sched = 'SCHEDULE PROMPT ' + 'D'.repeat(600)
    const events = [
      toolCallEvent(0, 'subagent', { name: 'worker', description: 'work', prompt: subPrompt }, 'c1'),
      toolCallEvent(1, 'subagent_fork', { description: 'forked task', prompt: forkPrompt }, 'c2'),
      toolCallEvent(2, 'send_message', { agent: 'worker', message: msg }, 'c3'),
      toolCallEvent(3, 'schedule_create', { title: 'Daily audit', prompt: sched, rrule: 'FREQ=DAILY', target: 'new' }, 'c4'),
    ]
    const joined = buildTranscript(events as any).lines.join('\n')
    expect(joined).toContain('[To-Subagent#0 worker]')
    expect(joined).toContain(subPrompt)
    expect(joined).toContain('[To-Subagent#1 forked task]')
    expect(joined).toContain(forkPrompt)
    expect(joined).toContain('[To-Agent#2 worker]')
    expect(joined).toContain(msg)
    expect(joined).toContain('[To-Schedule#3 Daily audit]')
    expect(joined).toContain(sched)
  })

  it('strips subagent settlement wrapper/label, extracts name, and keeps closing text', () => {
    const events = [userEvent(0, [
      textBlock('Background subagent reviewer finished and will do no further work unless you send it more.'),
      textBlock('Its closing message:'),
      textBlock('REAL FINDINGS ' + 'Z'.repeat(500)),
    ], {
      source: { kind: 'subagent-settled', form: 'notice', summary: 'Background subagent reviewer finished', senderSessionId: 'sid' },
    })]
    const joined = buildTranscript(events as any).lines.join('\n')
    expect(joined).toContain('[Subagent#0 reviewer]')
    expect(joined).toContain('REAL FINDINGS ' + 'Z'.repeat(500))
    expect(joined).not.toContain('Background subagent reviewer finished')
    expect(joined).not.toContain('Its closing message:')
  })

  it('strips a single-block subagent wrapper with a blank line before Its closing message', () => {
    const events = [userEvent(0, [
      textBlock('Background subagent reviewer finished and will do no further work unless you send it more.\n\nIts closing message:\nREAL CLOSING'),
    ], { source: { kind: 'subagent-settled', form: 'notice', summary: 'Background subagent reviewer finished', senderSessionId: 'sid' } })]
    const joined = buildTranscript(events as any).lines.join('\n')
    expect(joined).toContain('[Subagent#0 reviewer]')
    expect(joined).toContain('REAL CLOSING')
    expect(joined).not.toContain('Background subagent reviewer finished')
    expect(joined).not.toContain('Its closing message:')
  })

  it('surfaces an error anchor when a message tool or skill call fails', () => {
    const events = [
      toolCallEvent(0, 'send_message', { to: 'worker', message: 'do it' }, 'm1'),
      toolResultEvent(1, 'm1', 'delivery failed', { isError: true }),
      toolCallEvent(2, 'skill', { name: 'dsh-doc' }, 's1'),
      toolResultEvent(3, 's1', 'skill load failed', { isError: true }),
    ]
    const joined = buildTranscript(events as any).lines.join('\n')
    expect(joined).toContain('[To-Agent#0 worker]')
    expect(joined).toContain('[Tool-Failure#1] callSeq=0 name=send_message isError=true')
    expect(joined).toContain('[Tool-Failure#3] callSeq=2 name=skill isError=true')
  })

  it('strips Agent prefix and only a bounded end-anchored trailer, never middle正文', () => {
    const events = [
      userEvent(0, [
        textBlock('Agent planner sent a message: '),
        textBlock('KEEP THIS PARAGRAPH.\nWhen you finish reading this sentence, keep going.'),
      ], { source: { kind: 'agent-message', form: 'relay', senderSessionId: 'p' } }),
      userEvent(1, [
        textBlock('Agent planner sent a message: '),
        textBlock('BODY.\nWhen you finish, use send_message to report the result.'),
      ], { source: { kind: 'agent-message', form: 'relay', senderSessionId: 'p' } }),
    ]
    const joined = buildTranscript(events as any).lines.join('\n')
    expect(joined).toContain('[From-Agent#0 planner]')
    expect(joined).toContain('KEEP THIS PARAGRAPH.\nWhen you finish reading this sentence, keep going.')
    expect(joined).not.toContain('Agent planner sent a message:')
    expect(joined).toContain('[From-Agent#1 planner]\nBODY.')
    expect(joined).not.toContain('use send_message to report the result.')
    expect(DELEGATION_TRAILER.flags).toContain('i')
  })

  it('filters periodic reminders but keeps skill/developer anchors with seq', () => {
    const events = [
      userEvent(0, 'TIME ONLY', { source: { kind: 'time-context', form: 'snapshot', sections: [] } }),
      userEvent(1, 'RUNTIME ONLY', { source: { kind: 'runtime-context', form: 'snapshot', sections: [] } }),
      userEvent(2, 'PTC ONLY', { source: { kind: 'ptc-mode' } }),
      toolCallEvent(3, 'skill', { name: 'dsh-doc' }, 'skill-call'),
      userEvent(4, 'FULL SKILL INSTRUCTIONS SHOULD NOT ENTER LOD1', {
        source: { kind: 'skill-invocation', name: 'dsh-doc', form: 'instructions' },
      }),
      event(5, 'developer/message', {
        turn: 1,
        step: 1,
        message: {
          id: 'dev1', role: 'developer', source: { kind: 'tool-registry' },
          content: [{ type: 'tool-addition', toolName: 'read' }, { type: 'tool-removal', toolName: 'write' }],
        },
      }),
    ]
    const built = buildTranscript(events as any)
    const joined = built.lines.join('\n')
    expect(joined).not.toContain('TIME ONLY')
    expect(joined).not.toContain('RUNTIME ONLY')
    expect(joined).not.toContain('PTC ONLY')
    expect(joined).toContain('[Skill-Call#3 name=dsh-doc')
    expect(joined).toContain('[Skill-Invocation#4 name=dsh-doc')
    expect(joined).toContain('[Developer#5 source=tool-registry blocks=tool-addition:read,tool-removal:write')
    expect(joined).not.toContain('FULL SKILL INSTRUCTIONS SHOULD NOT ENTER LOD1')
  })
})

describe('transcript: images, anchors, and omitted metrics', () => {
  it('dedupes image placeholders by attachmentId keeping earliest seq and counts every omission', () => {
    const events = [
      userEvent(0, [textBlock('see images'), imageBlock('dup'), imageBlock('one')]),
      assistantEvent(1, [textBlock('look'), imageBlock('dup'), imageBlock('two')]),
      userEvent(2, [imageBlock('three')]),
    ]
    const built = buildTranscript(events as any)
    expect(built.images.map(image => [image.attachmentId, image.seq])).toEqual([
      ['sha256:dup', 0], ['sha256:one', 0], ['sha256:two', 1], ['sha256:three', 2],
    ])
    expect(built.metrics.imageCount).toBe(5)
    const joined = built.lines.join('\n')
    expect(joined.match(/attachmentId=\"sha256:dup\"/g)).toHaveLength(1)
    expect(joined).toContain('[image seq=0 attachmentId=\"sha256:dup\" mime=\"image/png\" | omitted; ctx_recall(seq=0)]')
    expect(joined).toContain('<images>')
  })

  it('flushes pending writes before assistant text and force-flushes the trailing write tail', () => {
    const events = [
      userEvent(0, 'go'),
      toolCallEvent(1, 'edit', { file_path: 'src/a.ts', description: 'edit a' }, 'c1'),
      toolResultEvent(2, 'c1', 'ok'),
      assistantEvent(3, 'ASSISTANT VISIBLE BODY'),
      toolCallEvent(4, 'pwsh', { description: 'run checks', command: 'npm test' }, 'c2'),
      toolResultEvent(5, 'c2', 'failed', { isError: true }),
    ]
    const built = buildTranscript(events as any)
    const joined = built.lines.join('\n')
    const ops1 = joined.indexOf('[ops seq=1..1:')
    const assistant = joined.indexOf('[Assistant#3]')
    const tail = joined.indexOf('[ops seq=4..4:')
    expect(ops1).toBeGreaterThan(-1)
    expect(assistant).toBeGreaterThan(ops1)
    expect(tail).toBeGreaterThan(assistant)
    expect(joined).toContain('edit: edit a [a.ts] (ok)')
    expect(joined).toContain('run checks [npm] (fail)')
  })

  it('reports omitted reasoning/tool args/tool output with the shared token estimator', () => {
    const args = JSON.stringify({ description: 'run', command: 'echo hi' })
    const reasoning = 'HIDDEN THOUGHT'
    const output = 'TOOL OUTPUT BODY'
    const events = [
      assistantEvent(0, [reasoningBlock(reasoning), textBlock('visible')]),
      toolCallEvent(1, 'pwsh', args, 'c1'),
      toolResultEvent(2, 'c1', output),
    ]
    const built = buildTranscript(events as any)
    expect(built.metrics.reasoningTokens).toBe(estimateTokens(reasoning))
    expect(built.metrics.toolArgsTokens).toBe(estimateTokens(args))
    expect(built.metrics.toolOutTokens).toBe(estimateTokens(output))
    expect(built.lines.join('\n')).not.toContain(reasoning)
    expect(built.lines.join('\n')).not.toContain(output)
  })

  it('keeps a full human paste containing lod boundary text intact at transcript stage', () => {
    const body = 'before </lod1> after'
    const joined = buildTranscript([userEvent(0, body)] as any).lines.join('\n')
    expect(joined).toContain(body)
  })

  it('keeps a foreign replacement checkpoint body opaque and verbatim instead of expanding old seqs', () => {
    const event = userEvent(0, 'FULL CHECKPOINT BODY', {
      source: { kind: 'compact-checkpoint', form: 'notice', summary: 'compaction' },
      extra: { surfaceOp: { op: 'replace', startSeq: 0, endSeq: 0 }, sourceEventSeqs: [0] },
    })
    const joined = buildTranscript([event as any]).lines.join('\n')
    expect(joined).toContain('[Context#0 kind=compact-checkpoint | opaque replacement]')
    expect(joined).toContain('FULL CHECKPOINT BODY')
  })
})
