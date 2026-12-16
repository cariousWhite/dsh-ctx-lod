import { describe, expect, it } from 'vitest'
import {
  SEGMENT_SUMMARY_PROMPT,
  TURN_SUMMARY_PROMPT,
  buildIncrementalTurnSummaryPrompt,
} from '../src/core/turn-summary.js'
import { readTemplate, renderTemplate, templateFilePath } from '../src/core/text-templates.js'
import { renderLod1Card } from '../src/core/lod1.js'
import { renderLod2Artifact } from '../src/core/lod2.js'
import { planFoldSpan } from '../src/core/spans.js'
import { textBlock, userEvent } from './fixtures.js'

describe('persistent text templates', () => {
  it('loads the finalized 1A and 1B prompts from UTF-8 template files', () => {
    expect(TURN_SUMMARY_PROMPT).toBe(readTemplate('prompts/turn-summary.md'))
    expect(SEGMENT_SUMMARY_PROMPT).toBe(readTemplate('prompts/segment-summary.md'))
    expect(TURN_SUMMARY_PROMPT).toContain('供后续上下文压缩后你依然完整掌握本轮全部前因后果')
    expect(TURN_SUMMARY_PROMPT).toContain('若某项结论或操作指南已在最终回复中详述，只需一句话点名')
    expect(TURN_SUMMARY_PROMPT).toContain('不要凭空编造未出现在上下文中的 seq 编号')
    expect(TURN_SUMMARY_PROMPT).toContain('不限字数')
    expect(TURN_SUMMARY_PROMPT).toContain('不要写“无”')
    expect(SEGMENT_SUMMARY_PROMPT).toContain('当前这一轮工作尚未结束')
    expect(SEGMENT_SUMMARY_PROMPT).toContain('## 一、前半段工作总览与阶段划分')
    expect(SEGMENT_SUMMARY_PROMPT).toContain('## 三、其他必须保留的极重要信息与断点状态')
    expect(SEGMENT_SUMMARY_PROMPT).toContain('**当前断点状态（必写）**')
    expect(SEGMENT_SUMMARY_PROMPT).not.toBe(TURN_SUMMARY_PROMPT)
  })

  it('renders incremental tail prompts and rejects missing placeholders or path escape', () => {
    const suffix = readTemplate('prompts/incremental-tail-suffix.md')
    expect(suffix).toContain('{{segmentEndSeq}}')
    expect(suffix).toContain('{{turnEndSeq}}')
    const prompt = buildIncrementalTurnSummaryPrompt(1234, 5678)
    expect(prompt.startsWith(TURN_SUMMARY_PROMPT + '\n\n')).toBe(true)
    expect(prompt).toContain('seq > 1234 且 <= 5678')
    expect(prompt).not.toContain('{{')
    expect(() => renderTemplate('x {{missing}}', {})).toThrow(/missing a value/)
    expect(renderTemplate('{{a}}-{{b}}', { a: 'A', b: 'B' })).toBe('A-B')
    // Values are single-pass: a replacement is never interpreted as a placeholder.
    expect(renderTemplate('{{a}}', { a: '{{b}}', b: 'nope' })).toBe('{{b}}')
    expect(() => templateFilePath('../outside.txt')).toThrow(/invalid template path/)
  })

  it('renders LOD1 and LOD2+ cards without unresolved placeholders from editable format files', () => {
    const events: any[] = [
      userEvent(0, 'template test body ' + 'detail '.repeat(400)),
    ]
    const plan = planFoldSpan({ events, surfaceNodes: [0] }, 0, 0)
    const lod1Template = readTemplate('formats/lod1-card.txt')
    expect(lod1Template).toContain('{{range}}')
    const lod1 = renderLod1Card({ events, plan, configHash: 'cfg' })
    expect(lod1.text).toContain('<lod1 seq="0..0" nodes="1" spans="0">')
    expect(lod1.text).toContain('omitted="reasoning:0, tool_args:0, tool_out:0, images:0"')
    expect(lod1.text).not.toContain('{{')
    expect(lod1.text.endsWith('</lod1>')).toBe(true)

    const parent = {
      seq: 20, level: 1, text: lod1.text, sourceSpans: [[0, 0]] as [number, number][], rawTokens: 10,
    }
    const lod2 = renderLod2Artifact({
      level: 2,
      parents: [parent],
      parsed: { directives: [{ seq: 0, rule: 'Keep threshold 0.85.' }], summary: 'Template rendered LOD2 summary. '.repeat(20) },
    })
    expect(lod2.artifact.text).toContain('<lod2 seq="0..0" nodes="1" spans="0" recall="ctx_recall(seq)">')
    expect(lod2.artifact.text).toContain('<directives>')
    expect(lod2.artifact.text).toContain('<summary>')
    expect(lod2.artifact.text).toContain('<coverage>')
    expect(lod2.artifact.text).toContain('parent_cards (LOD1): seq=20[0..0]')
    expect(lod2.artifact.text).not.toContain('{{')
  })
})