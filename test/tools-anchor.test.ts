import { describe, expect, it } from 'vitest'
import { MAX_ACTION_LINES_PER_TURN, ToolAnchorBuilder, signatureOf } from '../src/core/tools-anchor.js'

describe('signatureOf', () => {
  it('never returns undefined and prioritizes description plus target/command hint', () => {
    expect(signatureOf('pwsh', { description: 'run tests', command: 'pnpm test' })).toContain('run tests')
    expect(signatureOf('pwsh', { description: 'run tests', command: 'pnpm test' })).toContain('[pnpm')
    expect(signatureOf('edit', { purpose: 'tighten parse', file_path: 'src/core/a.ts' })).toContain('tighten parse')
    expect(signatureOf('x', undefined)).toBe('x')
    expect(signatureOf('x', '')).toBe('x')
    expect(signatureOf('x', '{}')).toBe('x: {}')
    expect(signatureOf('team_task_create', { subject: 'review phase 2', description: 'review' })).toContain('review')
  })
  it('uses the first path/core string parameter when no description-like key exists', () => {
    expect(signatureOf('edit', { file_path: 'src\\core\\a.ts' })).toBe('edit: src\\core\\a.ts')
    expect(signatureOf('read', { file_path: 'a.txt', offset: 2 })).toBe('read: a.txt')
  })
  it('uses bounded shell heredoc parsing with JS comment filtering as fallback', () => {
    const command = "node <<'EOF'\n// a JS comment\n/* block */\nconst value = compute()\nEOF\n"
    expect(signatureOf('pwsh', { command })).toBe('pwsh: const value = compute()')
    expect(signatureOf('pwsh', { command: 'npm test -- --run' })).toBe('pwsh: npm')
  })
  it('falls back to argument keys/values instead of returning undefined', () => {
    expect(signatureOf('mystery', { alpha: 1, beta: 2, gamma: 3, delta: 4 })).toContain('alpha,beta,gamma')
    expect(signatureOf('mystery', { alpha: 7 })).toContain('alpha')
    expect(signatureOf('mystery', '{broken json')).toContain('broken json')
  })
})

describe('ToolAnchorBuilder', () => {
  it('flushes consecutive same-file edits as one 动作 bullet with the LAST outcome', () => {
    const b = new ToolAnchorBuilder()
    const a = { file_path: 'src/a.ts' }
    b.observeCall({ seq: 10, callId: 'a1', name: 'edit', arguments: JSON.stringify({ ...a, description: 'first' }) })
    b.observeResult({ seq: 11, callId: 'a1', isError: false })
    b.observeCall({ seq: 12, callId: 'a2', name: 'edit', arguments: JSON.stringify({ ...a, description: 'second' }) })
    b.observeResult({ seq: 13, callId: 'a2', isError: true })
    b.observeCall({ seq: 14, callId: 'a3', name: 'edit', arguments: JSON.stringify({ ...a, description: 'third' }) })
    b.observeResult({ seq: 15, callId: 'a3', isError: false })
    const lines = b.flushOps()
    expect(lines).toEqual(['- 动作：edit a.ts (×3；失败 1 次) (ok)'])
    expect(lines[0]).not.toContain('first')
    expect(b.flushOps()).toEqual([])
  })

  it('takes the final failure outcome and force-flushes pending tail at finish', () => {
    const b = new ToolAnchorBuilder()
    b.observeCall({ seq: 1, callId: 'c1', name: 'edit', arguments: JSON.stringify({ file_path: 'a.ts' }) })
    b.observeResult({ seq: 2, callId: 'c1', isError: false })
    b.observeCall({ seq: 3, callId: 'c2', name: 'edit', arguments: JSON.stringify({ file_path: 'a.ts' }) })
    b.observeResult({ seq: 4, callId: 'c2', isError: true })
    const finished = b.finish()
    expect(finished.lines).toEqual(['- 动作：edit a.ts (×2；失败 1 次) (fail)'])
    expect(finished.lines[0]!.length).toBeLessThanOrEqual(240)
  })

  it('does not merge across an assistant-text flush boundary', () => {
    const b = new ToolAnchorBuilder()
    b.observeCall({ seq: 1, callId: 'a', name: 'edit', arguments: JSON.stringify({ file_path: 'a.ts' }) })
    b.observeResult({ seq: 2, callId: 'a', isError: false })
    expect(b.flushOps()).toHaveLength(1)
    b.observeCall({ seq: 3, callId: 'b', name: 'edit', arguments: JSON.stringify({ file_path: 'a.ts' }) })
    b.observeResult({ seq: 4, callId: 'b', isError: false })
    const line = b.flushOps()[0]!
    expect(line).toBe('- 动作：edit: a.ts (ok)')
    expect(line).not.toContain('×2')
  })

  it('dedupes reads as 已读 bullets, supersedes reads on writes, and keeps reads out of 动作', () => {
    const b = new ToolAnchorBuilder()
    b.observeCall({ seq: 1, name: 'read', arguments: JSON.stringify({ file_path: 'a.txt' }) })
    b.observeCall({ seq: 2, name: 'read', arguments: JSON.stringify({ file_path: 'a.txt' }) })
    b.observeCall({ seq: 3, name: 'read', arguments: JSON.stringify({ file_path: 'b.txt' }) })
    b.observeCall({ seq: 4, name: 'edit', arguments: JSON.stringify({ file_path: 'a.txt', description: 'edit a' }) })
    b.observeCall({ seq: 5, name: 'read', arguments: JSON.stringify({ file_path: 'a.txt' }) })
    const finished = b.finish()
    expect(finished.rawReads).toBe(4)
    expect(finished.retainedReads).toBe(2)
    expect(finished.lines).toContain('- 已读：read b.txt')
    expect(finished.lines).toContain('- 已读：read a.txt')
    const actions = finished.lines.filter(line => line.startsWith('- 动作：'))
    expect(actions).toHaveLength(1)
    expect(actions[0]).toContain('edit a')
    expect(actions[0]).toContain('[a.txt] (pending)')
    expect(finished.lines.some(line => line.includes('read a.txt') && line.startsWith('- 动作：'))).toBe(false)
    expect(finished.lines.some(line => line.includes('[seq='))).toBe(false)
  })

  it('recognizes apply_patch paths for superseding reads', () => {
    const b = new ToolAnchorBuilder()
    b.observeCall({ seq: 1, name: 'read', arguments: JSON.stringify({ file_path: 'src/x.ts' }) })
    b.observeCall({ seq: 2, name: 'apply_patch', arguments: JSON.stringify({ input: '*** Begin Patch\n*** Update File: src/x.ts\n@@\n+1\n*** End Patch' }) })
    const finished = b.finish()
    expect(finished.rawReads).toBe(1)
    expect(finished.retainedReads).toBe(0)
    expect(finished.lines.filter(line => line.startsWith('- 已读：'))).toEqual([])
    expect(finished.lines.some(line => line.startsWith('- 动作：'))).toBe(true)
  })

  it('folds a read-only run_code wrapper and all read-only nested dispatches into one 已读 summary', () => {
    const b = new ToolAnchorBuilder()
    b.observeCall({
      seq: 1, callId: 'root', name: 'run_code',
      arguments: JSON.stringify({ description: 'Inspect project files', code: '...' }),
    })
    b.observeCall({ seq: 2, callId: 'root:ptc:1', rootCallId: 'root', name: 'read', arguments: JSON.stringify({ file_path: 'src/a.ts' }) })
    b.observeCall({ seq: 3, callId: 'root:ptc:2', rootCallId: 'root', name: 'grep', arguments: JSON.stringify({ pattern: 'needle', path: 'src' }) })
    b.observeCall({ seq: 4, callId: 'root:ptc:3', rootCallId: 'root', name: 'ctx_recall', arguments: JSON.stringify({ query: 'needle' }) })
    b.observeResult({ seq: 5, callId: 'root', isError: false })
    const finished = b.finish()
    expect(finished.lines).toEqual(['- 已读：run_code: Inspect project files（3 次只读子调用）'])
    expect(finished.lines.some(line => line.startsWith('- 动作：'))).toBe(false)
    expect(finished.rawReads).toBe(4)
  })

  it('does not hide a wrapper when any nested dispatch is a write', () => {
    const b = new ToolAnchorBuilder()
    b.observeCall({ seq: 1, callId: 'root', name: 'run_code', arguments: JSON.stringify({ description: 'Check and update', code: '...' }) })
    b.observeCall({ seq: 2, callId: 'root:ptc:1', rootCallId: 'root', name: 'read', arguments: JSON.stringify({ file_path: 'src/a.ts' }) })
    b.observeCall({ seq: 3, callId: 'root:ptc:2', rootCallId: 'root', name: 'edit', arguments: JSON.stringify({ file_path: 'src/a.ts', description: 'change a' }) })
    const finished = b.finish()
    expect(finished.lines.some(line => line.startsWith('- 动作：run_code'))).toBe(true)
    expect(finished.lines.some(line => line.startsWith('- 动作：edit'))).toBe(true)
  })

  it('does not collapse a run_code wrapper when a nested message tool makes it non-read-only', () => {
    const b = new ToolAnchorBuilder()
    b.observeCall({ seq: 1, callId: 'root', name: 'run_code', arguments: JSON.stringify({ description: 'Search teammates', code: '...' }) })
    b.observeCall({ seq: 2, callId: 'root:ptc:1', rootCallId: 'root', name: 'send_message', arguments: JSON.stringify({ agent: 'worker', message: 'go' }) })
    const finished = b.finish()
    expect(finished.lines.some(line => line.startsWith('- 动作：run_code'))).toBe(true)
    expect(finished.lines.some(line => line.startsWith('- 已读：run_code'))).toBe(false)
  })

  it('treats team_task_* as write/unknown 动作 bullets, never 已读 entries', () => {
    const b = new ToolAnchorBuilder()
    b.observeCall({ seq: 7, name: 'team_task_update', arguments: JSON.stringify({ task_id: 't1', action: 'claim', description: 'claim review' }) })
    const finished = b.finish()
    expect(finished.rawReads).toBe(0)
    expect(finished.lines[0]).toContain('- 动作：team_task_update')
    expect(finished.lines.some(line => line.startsWith('- 已读：'))).toBe(false)
  })

  it('caps distinct action bullets per turn and reports the omitted remainder', () => {
    const b = new ToolAnchorBuilder()
    for (let seq = 1; seq <= 40; seq += 1) {
      b.observeCall({ seq, name: 'edit', arguments: JSON.stringify({ file_path: 'src/file-' + String(seq) + '.ts', description: 'a fairly long description for line capping' }) })
    }
    const lines = b.finish().lines
    expect(lines.length).toBe(MAX_ACTION_LINES_PER_TURN + 1)
    expect(lines.at(-1)).toBe('- 其余 20 条常规查询已省略')
    for (const line of lines.slice(0, -1)) {
      expect(line.length).toBeLessThanOrEqual(240)
      expect(line.startsWith('- 动作：')).toBe(true)
    }
    const joined = lines.join('\n')
    expect(joined).not.toContain(' more')
    for (let seq = 1; seq <= MAX_ACTION_LINES_PER_TURN; seq += 1) expect(joined).toContain('[file-' + String(seq) + '.ts]')
  })

  it('omits message-preserved tools and skill from the mechanical index', () => {
    const b = new ToolAnchorBuilder()
    b.observeCall({ seq: 1, name: 'subagent', arguments: JSON.stringify({ prompt: 'do work', name: 'worker' }) })
    b.observeCall({ seq: 2, name: 'send_message', arguments: JSON.stringify({ agent: 'worker', message: 'go' }) })
    b.observeCall({ seq: 3, name: 'skill', arguments: JSON.stringify({ name: 'dsh-doc' }) })
    expect(b.finish().lines).toEqual([])
  })
})
