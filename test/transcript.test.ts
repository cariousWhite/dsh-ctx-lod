import { describe, expect, it } from 'vitest'
import { buildTranscript, DELEGATION_TRAILER } from '../src/core/transcript.js'
import { estimateTokens } from '../src/core/tokens.js'
import {
  assistantEvent, event, imageBlock, reasoningBlock, textBlock, toolCallEvent, toolResultEvent, userEvent,
} from './fixtures.js'

describe('transcript: pure Markdown verbatim bodies and natural labels', () => {
  it('keeps a read-only-style run_code wrapper as an action when PTC nests message/skill tools', () => {
    const root = toolCallEvent(0, 'run_code', {
      description: 'Inspect project files',
      code: 'await tools.send_message(...); await tools.skill(...)',
    }, 'root')
    const events = [
      root,
      event(1, 'tool/ptc-dispatch-start', {
        rootCallId: 'root', subCallId: 'root:ptc:1', name: 'send_message',
        arguments: { agent: 'worker', message: 'report' },
      }),
      event(2, 'tool/ptc-dispatch-start', {
        rootCallId: 'root', subCallId: 'root:ptc:2', name: 'skill',
        arguments: { name: 'dsh-doc' },
      }),
      toolResultEvent(3, 'root', 'done'),
    ]
    const joined = buildTranscript(events as any).lines.join('\n')
    expect(joined).toContain('- 动作：run_code')
    expect(joined).not.toContain('- 已读：run_code')
  })

  it('preserves human and assistant text in full including very long bodies', () => {
    const huge = 'X'.repeat(5000)
    const built = buildTranscript([userEvent(0, 'FIRST\n' + huge), assistantEvent(1, 'REPLY\n' + huge + '\nEND')] as any)
    const joined = built.lines.join('\n')
    expect(joined).toContain('**用户**：\nFIRST\n' + huge)
    expect(joined).toContain('**助手回复**：\nREPLY\n' + huge + '\nEND')
    expect(joined.length).toBeGreaterThan(10_000)
  })

  it('renders full outbound prompts as natural parent/agent/schedule labels', () => {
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
    expect(joined).toContain('**发往子代理 (worker)**：\n' + subPrompt)
    expect(joined).toContain('**发往子代理 (forked task)**：\n' + forkPrompt)
    expect(joined).toContain('**发往代理 (worker)**：\n' + msg)
    expect(joined).toContain('**定时任务 (Daily audit)**：\n' + sched)
    expect(joined).not.toContain('[To-')
  })

  it('strips subagent settlement wrappers and labels it 子代理', () => {
    const events = [userEvent(0, [
      textBlock('Background subagent reviewer finished and will do no further work unless you send it more.'),
      textBlock('Its closing message:'),
      textBlock('REAL FINDINGS ' + 'Z'.repeat(500)),
    ], { source: { kind: 'subagent-settled', form: 'notice', summary: 'Background subagent reviewer finished', senderSessionId: 'sid' } })]
    const joined = buildTranscript(events as any).lines.join('\n')
    expect(joined).toContain('**子代理 (reviewer)**：\nREAL FINDINGS ' + 'Z'.repeat(500))
    expect(joined).not.toContain('Background subagent reviewer finished')
    expect(joined).not.toContain('Its closing message:')
  })

  it('strips a single-block subagent wrapper with a blank line before Its closing message', () => {
    const events = [userEvent(0, [
      textBlock('Background subagent reviewer finished and will do no further work unless you send it more.\n\nIts closing message:\nREAL CLOSING'),
    ], { source: { kind: 'subagent-settled', form: 'notice', summary: 'Background subagent reviewer finished', senderSessionId: 'sid' } })]
    const joined = buildTranscript(events as any).lines.join('\n')
    expect(joined).toContain('**子代理 (reviewer)**：\nREAL CLOSING')
    expect(joined).not.toContain('Its closing message:')
  })

  it('puts message/skill failure anchors in the operation index', () => {
    const events = [
      toolCallEvent(0, 'send_message', { to: 'worker', message: 'do it' }, 'm1'),
      toolResultEvent(1, 'm1', 'delivery failed', { isError: true }),
      toolCallEvent(2, 'skill', { name: 'dsh-doc' }, 's1'),
      toolResultEvent(3, 's1', 'skill load failed', { isError: true }),
    ]
    const joined = buildTranscript(events as any).lines.join('\n')
    expect(joined).toContain('**发往代理 (worker)**：\ndo it')
    expect(joined).toContain('**操作索引**：')
    expect(joined).toContain('- 工具失败：send_message（调用 seq=0，结果 seq=1）')
    expect(joined).toContain('- 技能调用：dsh-doc')
    expect(joined).toContain('- 工具失败：skill（调用 seq=2，结果 seq=3）')
  })

  it('strips Agent prefix and only a bounded end-anchored trailer as 父代理', () => {
    const events = [
      userEvent(0, [textBlock('Agent planner sent a message: '), textBlock('KEEP THIS PARAGRAPH.\nWhen you finish reading this sentence, keep going.')], { source: { kind: 'agent-message', form: 'relay', senderSessionId: 'p' } }),
      userEvent(1, [textBlock('Agent planner sent a message: '), textBlock('BODY.\nWhen you finish, use send_message to report the result.')], { source: { kind: 'agent-message', form: 'relay', senderSessionId: 'p' } }),
    ]
    const joined = buildTranscript(events as any).lines.join('\n')
    expect(joined).toContain('**父代理 (planner)**：\nKEEP THIS PARAGRAPH.\nWhen you finish reading this sentence, keep going.')
    expect(joined).toContain('**父代理 (planner)**：\nBODY.')
    expect(joined).not.toContain('Agent planner sent a message:')
    expect(joined).not.toContain('use send_message to report the result.')
    expect(DELEGATION_TRAILER.flags).toContain('i')
  })

  it('filters periodic reminders but keeps skill/developer anchors in 操作索引', () => {
    const events = [
      userEvent(0, 'TIME ONLY', { source: { kind: 'time-context', form: 'snapshot', sections: [] } }),
      userEvent(1, 'RUNTIME ONLY', { source: { kind: 'runtime-context', form: 'snapshot', sections: [] } }),
      userEvent(2, 'PTC ONLY', { source: { kind: 'ptc-mode' } }),
      toolCallEvent(3, 'skill', { name: 'dsh-doc' }, 'skill-call'),
      userEvent(4, 'FULL SKILL INSTRUCTIONS SHOULD NOT ENTER LOD1', { source: { kind: 'skill-invocation', name: 'dsh-doc', form: 'instructions' } }),
      event(5, 'developer/message', { turn: 1, step: 1, message: { id: 'dev1', role: 'developer', source: { kind: 'tool-registry' }, content: [{ type: 'tool-addition', toolName: 'read' }, { type: 'tool-removal', toolName: 'write' }] } }),
    ]
    const joined = buildTranscript(events as any).lines.join('\n')
    expect(joined).not.toContain('TIME ONLY')
    expect(joined).not.toContain('RUNTIME ONLY')
    expect(joined).not.toContain('PTC ONLY')
    expect(joined.match(/- 技能调用：dsh-doc/g)).toHaveLength(2)
    expect(joined).toContain('- 开发上下文：tool-registry（tool-addition:read,tool-removal:write）')
    expect(joined).not.toContain('FULL SKILL INSTRUCTIONS SHOULD NOT ENTER LOD1')
    expect(joined).not.toContain('[Developer#')
  })
})

describe('transcript: inline media, operation index and omissions', () => {
  it('dedupes inline images by attachmentId, keeps earliest seq/number, and counts every occurrence', () => {
    const events = [
      userEvent(0, [textBlock('see images'), imageBlock('dup'), imageBlock('one')]),
      assistantEvent(1, [textBlock('look'), imageBlock('dup'), imageBlock('two')]),
      userEvent(2, [imageBlock('three')]),
    ]
    const built = buildTranscript(events as any)
    expect(built.images.map(image => [image.attachmentId, image.seq, image.mediaId])).toEqual([
      ['sha256:dup', 0, 'M-1'], ['sha256:one', 0, 'M-2'], ['sha256:two', 1, 'M-3'], ['sha256:three', 2, 'M-4'],
    ])
    expect(built.metrics.imageCount).toBe(5)
    const joined = built.lines.join('\n')
    expect(joined.match(/（附图片 \[M-1\]）/g)).toHaveLength(1)
    expect(joined).toContain('（附图片 [M-2]）')
    expect(joined).toContain('（附图片 [M-3]）')
    expect(joined).toContain('（附图片 [M-4]）')
    expect(joined).not.toContain('<images>')
    expect(joined).not.toContain('ctx_recall(seq=')
  })

  it('emits 操作索引 at each chronological message boundary with 动作 and 已读 bullets', () => {
    const events = [
      userEvent(0, 'go'),
      toolCallEvent(1, 'edit', { file_path: 'src/a.ts', description: 'edit a' }, 'c1'),
      toolResultEvent(2, 'c1', 'ok'),
      toolCallEvent(6, 'read', { file_path: 'src/a.ts' }, 'r1'),
      assistantEvent(3, 'ASSISTANT VISIBLE BODY'),
      toolCallEvent(4, 'pwsh', { description: 'run checks', command: 'npm test' }, 'c2'),
      toolResultEvent(5, 'c2', 'failed', { isError: true }),
    ]
    const built = buildTranscript(events as any)
    const joined = built.lines.join('\n')
    const firstIndex = joined.indexOf('**操作索引**：')
    const lastIndex = joined.lastIndexOf('**操作索引**：')
    expect(firstIndex).toBeGreaterThan(joined.indexOf('**用户**：'))
    expect(firstIndex).toBeLessThan(joined.indexOf('**助手回复**：'))
    expect(lastIndex).toBeGreaterThan(joined.indexOf('**助手回复**：'))
    expect(joined).toContain('- 动作：edit: edit a [a.ts] (ok)')
    expect(joined).toContain('- 动作：pwsh: run checks [npm] (fail)')
    expect(joined).toContain('- 已读：read src/a.ts')
    expect(joined).not.toContain('- 动作：read')
    expect(joined).not.toContain('<manifest')
    expect(joined).not.toContain('[ops seq=')
  })

  it('keeps a mid-turn second user message between its before/after operation blocks', () => {
    const events = [
      userEvent(0, 'FIRST_USER_INPUT'),
      toolCallEvent(1, 'edit', { file_path: 'src/a.ts', description: 'edit after first' }, 'c1'),
      toolResultEvent(2, 'c1', 'ok'),
      userEvent(3, 'SECOND_USER_INPUT'),
      toolCallEvent(4, 'pwsh', { description: 'check after second', command: 'npm test' }, 'c2'),
      toolResultEvent(5, 'c2', 'ok'),
      assistantEvent(6, 'FINAL_ASSISTANT_OUTPUT'),
    ]
    const joined = buildTranscript(events as any).lines.join('\n')
    const firstUser = joined.indexOf('FIRST_USER_INPUT')
    const firstOps = joined.indexOf('**操作索引**：')
    const secondUser = joined.indexOf('SECOND_USER_INPUT')
    const secondOps = joined.indexOf('**操作索引**：', firstOps + 1)
    const finalReply = joined.indexOf('FINAL_ASSISTANT_OUTPUT')
    expect(firstUser).toBeGreaterThanOrEqual(0)
    expect(firstOps).toBeGreaterThan(firstUser)
    expect(secondUser).toBeGreaterThan(firstOps)
    expect(secondOps).toBeGreaterThan(secondUser)
    expect(finalReply).toBeGreaterThan(secondOps)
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

  it('keeps a full human paste containing legacy boundary text intact at transcript stage', () => {
    const body = 'before </lod1> after'
    const joined = buildTranscript([userEvent(0, body)] as any).lines.join('\n')
    expect(joined).toContain(body)
  })

  it('keeps a foreign replacement checkpoint body opaque under a natural 上下文 label', () => {
    const event0 = userEvent(0, 'FULL CHECKPOINT BODY', {
      source: { kind: 'compact-checkpoint', form: 'notice', summary: 'compaction' },
      extra: { surfaceOp: { op: 'replace', startSeq: 0, endSeq: 0 }, sourceEventSeqs: [0] },
    })
    const joined = buildTranscript([event0 as any]).lines.join('\n')
    expect(joined).toContain('**上下文 (compact-checkpoint)**：\nFULL CHECKPOINT BODY')
  })
})
