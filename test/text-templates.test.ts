import { describe, expect, it } from 'vitest'
import { readdirSync, readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { TextDecoder } from 'node:util'
import {
  SEGMENT_SUMMARY_PROMPT,
  TURN_SUMMARY_PROMPT,
  buildPreviousSegmentAnchor,
  buildSelfSummaryPrompt,
  describeLastSegmentAction,
  extractPreviousSummaryAnchor,
} from '../src/core/turn-summary.js'
import { readTemplate, renderTemplate, templateFilePath } from '../src/core/text-templates.js'
import { renderLod1Card } from '../src/core/lod1.js'
import { renderLod2Artifact } from '../src/core/lod2.js'
import { planFoldSpan } from '../src/core/spans.js'
import { textBlock, userEvent } from './fixtures.js'

const ANCHOR = {
  lastSegmentOps: 'write src/feature.ts (ok)',
  lastSegmentSummaryAnchor: '已覆盖章节：工作总览 / 新增步骤 / 断点\n- **当前断点状态**：已写到第 3 步，下一步跑回归。',
}

describe('persistent unified self-summary template', () => {
  it('ships every template as UTF-8 without BOM and keeps the thematic/directive prompt discipline', () => {
    const root = new URL('../templates/', import.meta.url)
    const files: string[] = []
    const walk = (directory: URL): void => {
      for (const entry of readdirSync(directory, { withFileTypes: true })) {
        const child = new URL(entry.name + (entry.isDirectory() ? '/' : ''), directory)
        if (entry.isDirectory()) walk(child)
        else files.push(fileURLToPath(child))
      }
    }
    walk(root)
    expect(files.length).toBeGreaterThan(10)
    const decoder = new TextDecoder('utf-8', { fatal: true })
    for (const file of files) {
      const bytes = readFileSync(file)
      expect(Array.from(bytes.subarray(0, 3)), file).not.toEqual([0xEF, 0xBB, 0xBF])
      expect(() => decoder.decode(bytes), file).not.toThrow()
    }
    const prompt = readTemplate('prompts/lod2-summary.md')
    expect(prompt).toContain('#### 阶段 X：<主题名称>')
    expect(prompt).toContain('跨轮主题聚合')
    expect(prompt).toContain('不设硬性字数上限')
    expect(prompt).toContain('严禁把已完成的一次性任务指令')
    expect(prompt).toContain('glob 扫到 node_modules')
    expect(prompt).toContain('已完成的一次性整改要求')
    const recursiveDirective = readTemplate('prompts/lod2-slots/recursive-directive-recursive.txt')
    expect(recursiveDirective).toContain('### 阶段约定与约束（截至 ...；如后续归档有更新，以后续为准）')
    expect(recursiveDirective).toContain('### 刚性约定与约束')
    expect(recursiveDirective).toContain('剔除已完成的一次性任务指令')
  })

  it('builds all four switch combinations from one main template', () => {
    const noneEnded = buildSelfSummaryPrompt({ hasPrev: false, isTurnEnd: true })
    const noneOpen = buildSelfSummaryPrompt({ hasPrev: false, isTurnEnd: false })
    const prevOpen = buildSelfSummaryPrompt({ hasPrev: true, isTurnEnd: false, previousAnchor: ANCHOR })
    const prevEnded = buildSelfSummaryPrompt({ hasPrev: true, isTurnEnd: true, previousAnchor: ANCHOR })

    expect(TURN_SUMMARY_PROMPT).toBe(noneEnded)
    expect(SEGMENT_SUMMARY_PROMPT).toBe(noneOpen)
    for (const prompt of [noneEnded, noneOpen, prevOpen, prevEnded]) {
      expect(prompt).not.toContain('{{')
      expect(prompt).toContain('严格纪律：')
      expect(prompt).toContain('1. 严禁调用任何工具，严禁继续修改代码或执行命令，只输出这份 Markdown 复盘文档。')
      expect(prompt).toContain('3. 去重原则：同一条事实、路径、配置、报错或结论全文只写一次，禁止跨章节重复罗列。')
      expect(prompt).toContain('5. 不设硬性字数上限，但必须按阶段与结果聚合')
      expect(prompt).toContain('- **阶段目标与结果**：这一阶段要达成什么，最终得到什么可验证结果。')
    }
    expect(noneEnded).toContain('请立即对你刚刚完成的这一轮工作')
    expect(noneEnded).toContain('## 工作总览与阶段划分')
    expect(noneEnded).toContain('## 分步骤详细经过')
    expect(noneEnded).toContain('## 其他必须保留的极重要信息')
    expect(noneEnded).not.toContain('当前断点状态')
    expect(noneEnded).not.toContain('前段复盘截止锚点')
    expect(noneEnded).not.toContain('前段断点')

    expect(noneOpen).toContain('当前这一轮工作尚未结束，但已执行了大量步骤')
    expect(noneOpen).toContain('## 工作总览与阶段划分')
    expect(noneOpen).toContain('## 其他必须保留的极重要信息与断点状态')
    expect(noneOpen).toContain('**当前断点状态**')
    expect(noneOpen).not.toContain('前段复盘截止锚点')

    for (const prompt of [prevOpen, prevEnded]) {
      expect(prompt).toContain('前段复盘截止锚点（严禁重复复盘此锚点及之前的内容）')
      expect(prompt).toContain('- 前段最后执行的动作：write src/feature.ts (ok)')
      expect(prompt).toContain('已覆盖章节：工作总览 / 新增步骤 / 断点')
      expect(prompt).toContain('## 新增步骤详细经过')
      expect(prompt).not.toContain('## 工作总览与阶段划分')
      expect(prompt).toContain('严禁重复前段已写过的步骤、发现、报错或规则')
    }
    expect(prevOpen).toContain('当前这一轮工作尚未结束，且前段步骤已经过复盘并冻结')
    expect(prevOpen).toContain('当前处于什么验证或排查状态')
    expect(prevOpen).not.toContain('不要复述最终回复正文里的内容')
    expect(prevEnded).toContain('本轮工作现已结束，前段步骤已经过复盘并冻结')
    expect(prevEnded).toContain('不要复述最终回复正文里的内容')
    expect(prevEnded).toContain('## 其他必须保留的极重要信息')
    expect(prevEnded).not.toContain('## 其他必须保留的极重要信息与断点状态')
    expect(prevEnded).toContain('对前段断点的最终解决情况')

    expect(() => buildSelfSummaryPrompt({ hasPrev: true, isTurnEnd: false })).toThrow(/requires previousAnchor/)
  })

  it('extracts a deterministic previous anchor and last action without model help', () => {
    const summary = [
      '## 一、工作总览与阶段划分',
      '- 完成 A。',
      '## 二、新增步骤详细经过',
      '- 细节。',
      '## 三、其他必须保留的极重要信息与断点状态',
      '- **当前断点状态**：已完成步骤 A，下一步执行 B。',
      '- 其他规则：保留 0.85。',
    ].join('\n')
    const anchor = extractPreviousSummaryAnchor(summary)
    expect(anchor).toContain('已覆盖章节：一、工作总览与阶段划分 / 二、新增步骤详细经过 / 三、其他必须保留的极重要信息与断点状态')
    expect(anchor).toContain('**当前断点状态**：已完成步骤 A，下一步执行 B。')
    expect(anchor).not.toContain('完成 A。')
    expect(extractPreviousSummaryAnchor(undefined)).toContain('前段摘要文本不可用')

    const events: any[] = []
    events[10] = userEvent(10, 'task')
    events[11] = {
      seq: 11, time: 0, type: 'tool/call',
      data: { turn: 1, step: 1, callId: 'c1', name: 'write', arguments: JSON.stringify({ description: 'update feature', file_path: 'src/feature.ts' }) },
    }
    events[12] = {
      seq: 12, time: 0, type: 'assistant/message',
      data: { message: { role: 'assistant', content: [textBlock('progress: next verify')], source: { kind: 'model', provider: 'p', model: 'm' } } },
    }
    expect(describeLastSegmentAction(events, { coveredMinSeq: 10, coveredMaxSeq: 12 })).toContain('assistant 输出：progress: next verify')
    expect(describeLastSegmentAction(events, { coveredMinSeq: 10, coveredMaxSeq: 11 })).toContain('write')
    const full = buildPreviousSegmentAnchor(events, { coveredMinSeq: 10, coveredMaxSeq: 12, summaryMarkdown: summary })
    expect(full.lastSegmentOps).toContain('progress: next verify')
    expect(full.lastSegmentSummaryAnchor).toContain('当前断点状态')
  })

  it('rejects missing placeholders or template path escape and renders LOD formats without unresolved slots', () => {
    expect(() => renderTemplate('x {{missing}}', {})).toThrow(/missing a value/)
    expect(renderTemplate('{{a}}-{{b}}', { a: 'A', b: 'B' })).toBe('A-B')
    expect(renderTemplate('{{a}}', { a: '{{b}}', b: 'nope' })).toBe('{{b}}')
    expect(() => templateFilePath('../outside.txt')).toThrow(/invalid template path/)
    expect(readTemplate('prompts/self-summary.md')).toContain('{{scopeOpening}}')

    const events: any[] = [
      userEvent(0, 'template test body ' + 'detail '.repeat(400)),
    ]
    const plan = planFoldSpan({ events, surfaceNodes: [0] }, 0, 0)
    const lod1Template = readTemplate('formats/lod1-card.txt')
    expect(lod1Template).toContain('{{cardId}}')
    expect(lod1Template).toContain('{{seqRange}}')
    expect(lod1Template).toContain('{{body}}')
    const lod1 = renderLod1Card({ events, plan, configHash: 'cfg' })
    expect(lod1.text.startsWith('LOD1级归档，id：L1-1\n原始步骤seq范围：0-0\n')).toBe(true)
    expect(lod1.text).toContain('**用户**：')
    expect(lod1.text).not.toContain('{{')
    expect(lod1.text.endsWith('\n---')).toBe(true)
    expect(lod1.text).not.toMatch(/<\/?lod/i)

    const parent = {
      seq: 20, level: 1, cardId: 'L1-1', text: lod1.text, sourceSpans: [[0, 0]] as [number, number][], rawTokens: 10,
    }
    const lod2 = renderLod2Artifact({
      level: 2,
      parents: [parent],
      parsed: { directives: [{ seq: 0, rule: 'Keep threshold 0.85.' }], summary: '### 阶段总览与用户诉求\nTemplate rendered LOD2 summary. '.repeat(20) },
      cardId: 'L2-1',
    })
    expect(lod2.artifact.text.startsWith('LOD2级归档，id：L2-1\n下级LOD1范围：L1-1，原始步骤seq范围：0-0\n')).toBe(true)
    expect(lod2.artifact.text).toContain('### 阶段约定与约束（截至 L1-1；如后续归档有更新，以后续为准）\n- [seq=0] Keep threshold 0.85.')
    expect(lod2.artifact.text).toContain('### 阶段总览与用户诉求')
    expect(lod2.artifact.text.endsWith('\n---')).toBe(true)
    expect(lod2.artifact.text).not.toMatch(/<\/?lod|coverage/i)
    expect(lod2.artifact.text).not.toContain('{{')
  })
})
