import { describe, expect, it } from 'vitest'
import {
  ToolAnchorBuilder,
  signatureOf,
} from '../src/core/tools-anchor.js'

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
  it('flushes consecutive same-file edits as one op with the LAST outcome', () => {
    const b = new ToolAnchorBuilder()
    const a = { file_path: 'src/a.ts' }
    b.observeCall({ seq: 10, callId: 'a1', name: 'edit', arguments: JSON.stringify({ ...a, description: 'first' }) })
    b.observeResult({ seq: 11, callId: 'a1', isError: false })
    b.observeCall({ seq: 12, callId: 'a2', name: 'edit', arguments: JSON.stringify({ ...a, description: 'second' }) })
    b.observeResult({ seq: 13, callId: 'a2', isError: true })
    b.observeCall({ seq: 14, callId: 'a3', name: 'edit', arguments: JSON.stringify({ ...a, description: 'third' }) })
    b.observeResult({ seq: 15, callId: 'a3', isError: false })
    const lines = b.flushOps()
    expect(lines).toHaveLength(1)
    expect(lines[0]).toContain('[ops seq=10..14:')
    expect(lines[0]).toContain('edit a.ts (×3) (ok)')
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
    expect(finished.lines).toHaveLength(1)
    expect(finished.lines[0]).toContain('edit a.ts (×2) (fail)')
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
    expect(line).toContain('[ops seq=3..3:')
    expect(line).not.toContain('×2')
  })

  it('dedupes reads, supersedes earlier reads on later writes, and reports raw->retained', () => {
    const b = new ToolAnchorBuilder()
    b.observeCall({ seq: 1, name: 'read', arguments: JSON.stringify({ file_path: 'a.txt' }) })
    b.observeCall({ seq: 2, name: 'read', arguments: JSON.stringify({ file_path: 'a.txt' }) })
    b.observeCall({ seq: 3, name: 'read', arguments: JSON.stringify({ file_path: 'b.txt' }) })
    b.observeCall({ seq: 4, name: 'edit', arguments: JSON.stringify({ file_path: 'a.txt', description: 'edit a' }) })
    b.observeCall({ seq: 5, name: 'read', arguments: JSON.stringify({ file_path: 'a.txt' }) })
    const finished = b.finish()
    expect(finished.rawReads).toBe(4)
    expect(finished.retainedReads).toBe(2)
    expect(finished.lines).toContain('<manifest reads=\"4->2\">')
    expect(finished.lines).toContain('read b.txt [seq=3]')
    expect(finished.lines).toContain('read a.txt [seq=5]')
    expect(finished.lines.some(line => line.startsWith('read read '))).toBe(false)
    expect(finished.lines.some(line => line.includes('[seq=1]') || line.includes('[seq=2]'))).toBe(false)
    expect(finished.lines.some(line => line.startsWith('[ops'))).toBe(true)
  })

  it('recognizes apply_patch file paths for superseding reads', () => {
    const b = new ToolAnchorBuilder()
    b.observeCall({ seq: 1, name: 'read', arguments: JSON.stringify({ file_path: 'src/x.ts' }) })
    b.observeCall({ seq: 2, name: 'apply_patch', arguments: JSON.stringify({ input: '*** Begin Patch\n*** Update File: src/x.ts\n@@\n+1\n*** End Patch' }) })
    const finished = b.finish()
    expect(finished.lines).toContain('<manifest reads=\"1->0\">')
    expect(finished.lines.some(line => line.includes('read src/x.ts'))).toBe(false)
    expect(finished.lines.some(line => line.startsWith('[ops seq=2..2:'))).toBe(true)
  })

  it('treats team_task_* as write/unknown ops, never read manifest entries', () => {
    const b = new ToolAnchorBuilder()
    b.observeCall({ seq: 7, name: 'team_task_update', arguments: JSON.stringify({ task_id: 't1', action: 'claim', description: 'claim review' }) })
    const finished = b.finish()
    expect(finished.rawReads).toBe(0)
    expect(finished.lines[0]).toContain('[ops seq=7..7:')
    expect(finished.lines[0]).toContain('team_task_update')
    expect(finished.lines.some(line => line.includes('<manifest'))).toBe(false)
  })

  it('splits a large flush into multiple <=240-char [ops] lines without losing operations', () => {
    const b = new ToolAnchorBuilder()
    for (let seq = 1; seq <= 40; seq += 1) {
      b.observeCall({ seq, name: 'edit', arguments: JSON.stringify({ file_path: 'src/file-' + String(seq) + '.ts', description: 'a fairly long description for line capping' }) })
    }
    const lines = b.flushOps()
    expect(lines.length).toBeGreaterThan(1)
    for (const line of lines) {
      expect(line.length).toBeLessThanOrEqual(240)
      expect(line.startsWith('[ops seq=')).toBe(true)
      expect(line.endsWith(']')).toBe(true)
    }
    const joined = lines.join('\n')
    expect(joined).not.toContain(' more')
    for (let seq = 1; seq <= 40; seq += 1) expect(joined).toContain('[file-' + String(seq) + '.ts]')
    expect(joined.match(/\[ops seq=/g)).toHaveLength(lines.length)
  })

  it('ignores message-preserved tools and skill in the mechanical ops manifest', () => {
    const b = new ToolAnchorBuilder()
    b.observeCall({ seq: 1, name: 'subagent', arguments: JSON.stringify({ prompt: 'do work', name: 'worker' }) })
    b.observeCall({ seq: 2, name: 'send_message', arguments: JSON.stringify({ agent: 'worker', message: 'go' }) })
    b.observeCall({ seq: 3, name: 'skill', arguments: JSON.stringify({ name: 'dsh-doc' }) })
    const finished = b.finish()
    expect(finished.lines).toEqual([])
  })
})
