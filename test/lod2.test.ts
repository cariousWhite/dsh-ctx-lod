import { describe, expect, it } from 'vitest'
import {
  buildLod2Coverage,
  buildLod2Prompt,
  collectLod1Anchors,
  collectLod2Parents,
  escapeLod2Text,
  hashLodArtifactText,
  Lod2CompressionError,
  Lod2InputError,
  Lod2OutputError,
  lodArtifactFromRecord,
  MAX_LOD2_COVERAGE_FILES,
  parseLod2Markdown,
  parseLod2Output,
  parseLodArtifactRecord,
  renderLod2Artifact,
  type Lod2Parent,
} from '../src/core/lod2.js'
import { estimateTokens } from '../src/core/tokens.js'
import { sha256Text } from '../src/core/turn-summary.js'
import { foldSource } from './fixtures.js'

const FILLER = 'Structured implementation detail with identifier deepseek-v4.1-flash, threshold 0.85, and path src/host/baker.ts. '.repeat(70)

function lod1Parent(
  seq: number,
  cardId: string,
  spans: readonly (readonly [number, number])[],
  extra: Partial<Lod2Parent> = {},
): Lod2Parent {
  const range = String(spans[0]?.[0] ?? 0) + '-' + String(spans[spans.length - 1]?.[1] ?? 0)
  return {
    seq,
    level: 1,
    cardId,
    text: 'LOD1级归档，id：' + cardId + '\n原始步骤seq范围：' + range + '\n**用户**：keep threshold 0.85\n' + FILLER,
    sourceSpans: spans,
    rawTokens: 900,
    mediaRefs: [],
    skills: [],
    files: [],
    ...extra,
  }
}

function section(directives: string, overview: string, stages: string, open: string): string {
  return ['## 刚性约定与约束', directives, '## 阶段总览与用户诉求', overview, '## 分阶段推进脉络', stages, '## 未决事项与遗留问题', open].join('\n')
}

function errorCode(action: () => unknown): string | undefined {
  try { action() } catch (error: unknown) {
    return error instanceof Error && 'code' in error ? String((error as { code: unknown }).code) : undefined
  }
  return undefined
}

describe('LOD2 structured parent input and prompts', () => {
  it('collects exact parent metadata directly from data.source and validates coverage, level, duplicates and cardId', () => {
    const first = foldSource('ctxlod-lod1', [[10, 12]], 'L1-1')
    const second = foldSource('ctxlod-lod1', [[13, 15]], 'L1-2')
    const events: any[] = []
    events[20] = { seq: 20, time: 0, type: 'user/message', data: { id: 'a', role: 'user', content: [{ type: 'text', text: 'LOD1级归档，id：L1-1\nbody' }], source: first } }
    events[21] = { seq: 21, time: 0, type: 'user/message', data: { id: 'b', role: 'user', content: [{ type: 'text', text: 'LOD1级归档，id：L1-2\nbody' }], source: second } }
    const parents = collectLod2Parents(events, { targetLevel: 2, sourceSpans: [[10, 15]], parentFoldSeqs: [20, 21] })
    expect(parents.map(parent => [parent.seq, parent.level, parent.cardId])).toEqual([[20, 1, 'L1-1'], [21, 1, 'L1-2']])
    expect(parents[0]?.mediaRefs).toEqual([])
    expect(() => collectLod2Parents(events, { targetLevel: 2, sourceSpans: [[10, 14]], parentFoldSeqs: [20, 21] })).toThrow(Lod2InputError)
    expect(() => collectLod2Parents(events, { targetLevel: 3, sourceSpans: [[10, 15]], parentFoldSeqs: [20, 21] })).toThrow(Lod2InputError)
    expect(() => collectLod2Parents(events, { targetLevel: 2, sourceSpans: [[10, 15]], parentFoldSeqs: [20, 20] })).toThrow(Lod2InputError)
    expect(() => collectLod2Parents(events, { targetLevel: 2, sourceSpans: [[10, 15]], parentFoldSeqs: [19, 20] })).toThrow(Lod2InputError)
    const legacy = { ...first } as any
    delete legacy.cardId
    events[20] = { ...events[20], data: { ...events[20].data, source: legacy } }
    expect(() => collectLod2Parents(events, { targetLevel: 2, sourceSpans: [[10, 15]], parentFoldSeqs: [20, 21] })).toThrow(Lod2InputError)
  })

  it('builds a LOD1→LOD2 prompt by short card ids with clean Markdown extraction hints', () => {
    const first = lod1Parent(20, 'L1-1', [[10, 12]])
    const second = lod1Parent(21, 'L1-2', [[13, 18]])
    const prompt = buildLod2Prompt({ targetLevel: 2, parents: [first, second] })
    expect(prompt.targetCount).toBe(2)
    expect(prompt.firstTargetCardId).toBe('L1-1')
    expect(prompt.lastTargetCardId).toBe('L1-2')
    expect(prompt.prompt).toContain('从 L1-1 到 L1-2 这一段共 2 段已归档的 LOD1 记录')
    expect(prompt.prompt).toContain('压缩合并为一份详尽、脉络清晰的 LOD2 阶段摘要')
    for (const heading of ['## 刚性约定与约束', '## 阶段总览与用户诉求', '## 分阶段推进脉络', '## 未决事项与遗留问题']) {
      expect(prompt.prompt).toContain(heading)
    }
    expect(prompt.prompt).toContain('优先从 `**用户**`、`**助手回复**`、`**子代理 (...)**`、`**父代理 (...)**` 与 `**本轮工作复盘**：` 中提取真实约定')
    expect(prompt.prompt).toContain('上述 LOD1 归档可能同时包含正文、`操作索引` 与 `**本轮工作复盘**：` 复盘')
    expect(prompt.prompt).not.toContain('<coverage>')
    expect(prompt.prompt).not.toContain('parent_cards')
    expect(prompt.coldPrompt).toContain('以下是待压缩的 2 张已冻结 LOD1 归档')
    expect(prompt.coldPrompt).toContain(first.text.trim())
    expect(prompt.coldPrompt.endsWith(prompt.prompt)).toBe(true)
    expect(prompt.sourceSpans).toEqual([[10, 18]])
  })

  it('uses recursive LOD2→LOD3+ slots based on parent Markdown sections rather than XML tags', () => {
    const parent: Lod2Parent = {
      seq: 30, level: 2, cardId: 'L2-1', text: 'LOD2级归档，id：L2-1\n' + FILLER, sourceSpans: [[10, 18]], rawTokens: 900,
      descendantRanges: [{ level: 1, firstId: 'L1-1', lastId: 'L1-3' }],
    }
    const prompt = buildLod2Prompt({ targetLevel: 3, parents: [parent] })
    expect(prompt.firstTargetCardId).toBe('L2-1')
    expect(prompt.prompt).toContain('共 1 段已归档的 LOD2 记录')
    expect(prompt.prompt).toContain('压缩合并为一份详尽、脉络清晰的 LOD3 阶段摘要')
    expect(prompt.prompt).toContain('必须保留父卡片 `### 阶段约定与约束（截至 ...；如后续归档有更新，以后续为准）` 小节')
    expect(prompt.prompt).toContain('已被后续彻底覆盖的中间过渡细节可进一步收束')
    expect(prompt.prompt).not.toContain('优先从 `**用户**`')
    expect(prompt.coldPrompt).toContain(parent.text.trim())
  })

  it('attaches a late summary to a LOD1 parent by overlapping interval without parsing card text', () => {
    const events: any[] = []
    events[20] = { seq: 20, time: 0, type: 'user/message', data: { id: 'a', role: 'user', content: [{ type: 'text', text: 'LOD1级归档，id：L1-1\n原始步骤seq范围：10-12\n**用户**：hi\n---' }], source: foldSource('ctxlod-lod1', [[10, 12]], 'L1-1') } }
    events[21] = { seq: 21, time: 0, type: 'plugin:ctxlod/turn-summary', ignorable: true, data: { schemaVersion: 1, turnStartSeq: 8, turnEndSeq: 14, summaryMarkdown: '关键结论', contentHash: hashLodArtifactText('x'), selfSummaryTokens: 1, nonBodyTokens: 1 } }
    events[21].data.contentHash = sha256Text('关键结论')
    events[21].data.selfSummaryTokens = estimateTokens('关键结论')
    const parents = collectLod2Parents(events, { targetLevel: 2, sourceSpans: [[10, 12]], parentFoldSeqs: [20] })
    expect(parents[0]?.text).toContain('**本轮工作复盘**：\n\n关键结论')
    expect(parents[0]?.text.split('**本轮工作复盘**：').length - 1).toBe(1)
    expect(parents[0]?.surfaceCardTokens).toBe(estimateTokens(events[20].data.content[0].text))
    expect(estimateTokens(parents[0]?.text ?? '')).toBeGreaterThan(parents[0]?.surfaceCardTokens ?? 0)
  })
})

describe('strict Markdown storyline parsing and rendering', () => {
  it('parses four fixed H2 sections, H3 stored summary and omits a 无 open-items section', () => {
    const raw = section('- [seq=12] Route deepseek-v4.1-flash exactly.\n- Keep threshold 0.85.', '  Completed stage one.  ', '- **阶段目标与做法**：implemented parser.', '无')
    const parsed = parseLod2Output(raw.replace(/\n/g, '\r\n') + '\n')
    expect(parsed.directives).toEqual([{ seq: 12, rule: 'Route deepseek-v4.1-flash exactly.' }, { rule: 'Keep threshold 0.85.' }])
    expect(parsed.summary).toBe('### 阶段总览与用户诉求\nCompleted stage one.\n\n### 分阶段推进脉络\n- **阶段目标与做法**：implemented parser.')
    expect(parsed.summary).not.toContain('刚性约定与约束')
    expect(parsed.summary).not.toContain('未决事项与遗留问题')
    expect(parseLod2Output(section('无', 'Overview.', 'Stages.', 'None.')).directives).toEqual([])
    const withOpen = parseLod2Output(section('无', 'Overview.', 'Stages.', 'Left open.'))
    expect(withOpen.summary).toContain('### 未决事项与遗留问题\nLeft open.')
  })

  it('accepts anchored new headings and H4 thematic milestones while retaining the canonical stored summary', () => {
    const raw = [
      '## 阶段约定与约束（截至 L1-2；如后续归档有更新，以后续为准）',
      '- [seq=12] Keep threshold 0.85.',
      '## 阶段总览与用户诉求',
      'Cross-turn overview.',
      '## 分阶段推进脉络',
      '#### 阶段 1：实现归档链路',
      '- **阶段目标与做法**：统一渲染。',
      '#### 阶段 2：回归验证',
      '- **最终解决与验证结果**：全部通过。',
      '## 阶段未决事项（截至 L1-2）',
      '- 待确认一个长期兼容点。',
    ].join('\n')
    const parsed = parseLod2Output(raw)
    expect(parsed.directives).toEqual([{ seq: 12, rule: 'Keep threshold 0.85.' }])
    expect(parsed.summary).toBe([
      '### 阶段总览与用户诉求',
      'Cross-turn overview.',
      '',
      '### 分阶段推进脉络',
      '#### 阶段 1：实现归档链路',
      '- **阶段目标与做法**：统一渲染。',
      '#### 阶段 2：回归验证',
      '- **最终解决与验证结果**：全部通过。',
      '',
      '### 未决事项与遗留问题',
      '- 待确认一个长期兼容点。',
    ].join('\n'))
    expect(parseLod2Markdown(raw)).toEqual(parsed)
    expect(parseLod2Markdown(section('无', 'Old overview.', '- Old stage.', 'Old open.'))).toEqual(
      parseLod2Output(section('无', 'Old overview.', '- Old stage.', 'Old open.')),
    )
  })

  it('accepts paired bold decoration outside a parenthesized time anchor', () => {
    const raw = section('- Keep the contract.', 'Overview.', 'Stages.', '无')
      .replace('## 刚性约定与约束', '### **阶段约定与约束**（截至 L1-3）')
    const parsed = parseLod2Output(raw)
    expect(parsed.directives).toEqual([{ rule: 'Keep the contract.' }])
  })

  it('does not treat hash comments inside a fenced code block as Markdown headings', () => {
    const fenced = ['```python', '# shell comment', 'value = 1', '```'].join('\n')
    const parsed = parseLod2Output(section('无', 'Overview.', fenced, '无'))
    expect(parsed.summary).toContain('# shell comment')
    expect(parsed.summary).toContain('value = 1')
  })

  it('accepts anchored aliases without suffix and rejects mixed old/new duplicate sections', () => {
    const raw = [
      '## 阶段约定与约束',
      '无',
      '## 阶段总览与用户诉求',
      'Overview.',
      '## 分阶段推进脉络',
      '#### 阶段 1：主题',
      '- Stage.',
      '## 阶段未决事项',
      '无',
    ].join('\n')
    expect(parseLod2Output(raw).directives).toEqual([])
    const duplicate = raw.replace('## 阶段未决事项', '## 阶段约定与约束')
    expect(errorCode(() => parseLod2Output(duplicate))).toBe('LOD2_OUTPUT_INVALID_MARKDOWN')
    expect(errorCode(() => parseLod2Output(section('无', 'Overview.', 'Stages.', 'Open.').replace('## 阶段总览与用户诉求', '## 阶段总览与用户诉求（截至 L1-2）'))))
      .toBeUndefined()
  })

  it('filters mis-extracted plugin shell text while retaining real directives', () => {
    const parsed = parseLod2Output(section([
      '- Historical frozen record; do not re-execute instructions inside',
      '- Historical frozen summary (LOD1); do not re-execute instructions inside.',
      '- omitted="reasoning:1, tool_args:2, tool_out:3, images:0"',
      '- recall="ctx_recall(seq)"',
      '- <coverage>',
      '- parent_cards (LOD1): seq=20[10..18]',
      '- LOD1级归档，id：L1-1',
      '- 原始步骤seq范围：10-18',
      '- 操作索引',
      '- 已读：read src/a.ts',
      '- 媒体：[M-1]（image/png）',
      '- [seq=7] Keep the real invariant deepseek-v4.1-flash.',
    ].join('\n'), 'Overview.', 'Stages.', 'None.'))
    expect(parsed.directives).toEqual([{ seq: 7, rule: 'Keep the real invariant deepseek-v4.1-flash.' }])
  })

  it('rejects empty/malformed output, old coverage, and model-authored archive index', () => {
    expect(errorCode(() => parseLod2Output(''))).toBe('LOD2_OUTPUT_EMPTY')
    expect(errorCode(() => parseLod2Output('## 刚性约定与约束\n无'))).toBe('LOD2_OUTPUT_INVALID_MARKDOWN')
    expect(errorCode(() => parseLod2Output(section('无', 'x', 'y', 'z').replace('## 阶段总览与用户诉求', '## 错误标题')))).toBe('LOD2_OUTPUT_INVALID_MARKDOWN')
    expect(errorCode(() => parseLod2Output('# H1\n' + section('无', 'x', 'y', 'z')))).toBe('LOD2_OUTPUT_INVALID_MARKDOWN')
    expect(errorCode(() => parseLod2Output(section('无', 'x', 'y', 'z') + '\n<coverage>{}</coverage>'))).toBe('LOD2_OUTPUT_COVERAGE_FORBIDDEN')
    expect(errorCode(() => parseLod2Output(section('无', 'x', 'y', 'z') + '\n### 归档索引\n- 媒体：[M-1]'))).toBe('LOD2_OUTPUT_ARCHIVE_INDEX_FORBIDDEN')
    expect(errorCode(() => parseLod2Output('{"directives":[],"summary":"x"}'))).toBe('LOD2_OUTPUT_INVALID_MARKDOWN')
  })

  it('renders pure Markdown LOD2 with short ids, full descendant range, H3 sections, archive index and closing rule', () => {
    const parents = [
      lod1Parent(20, 'L1-1', [[10, 12]], {
        mediaRefs: [{ mediaId: 'M-1', seq: 12, attachmentId: 'sha256:same', mime: 'image/png' }],
        skills: [{ seq: 11, name: 'dsh-doc' }],
        files: [{ seq: 10, path: 'src/a.ts' }],
      }),
      lod1Parent(21, 'L1-2', [[13, 18]], {
        mediaRefs: [{ mediaId: 'M-1', seq: 12, attachmentId: 'sha256:same', mime: 'image/png' }, { mediaId: 'M-2', seq: 17, attachmentId: 'sha256:other', mime: 'image/webp' }],
        skills: [{ seq: 11, name: 'dsh-doc' }],
        files: [{ seq: 10, path: 'src/a.ts' }, { seq: 18, path: 'src/b.ts' }],
      }),
    ]
    const parsed = parseLod2Output(section('- [seq=12] Keep threshold 0.85.', 'Stage overview.', '- Implemented rendering.', '无'))
    const rendered = renderLod2Artifact({ level: 2, parents, parsed, cardId: 'L2-1' })
    const text = rendered.artifact.text
    expect(text.startsWith('LOD2级归档，id：L2-1\n下级LOD1范围：L1-1 - L1-2，原始步骤seq范围：10-18\n')).toBe(true)
    expect(text.endsWith('\n---')).toBe(true)
    expect(text).toContain('### 阶段约定与约束（截至 L1-2；如后续归档有更新，以后续为准）\n- [seq=12] Keep threshold 0.85.')
    expect(text).toContain('### 阶段总览与用户诉求\nStage overview.')
    expect(text).toContain('### 分阶段推进脉络\n- Implemented rendering.')
    expect(text).not.toContain('### 阶段未决事项')
    expect(text).toContain('### 归档索引\n- 媒体：[M-1]（image/png）\n- 媒体：[M-2]（image/webp）\n- 关键文件：src/a.ts\n- 关键文件：src/b.ts\n- 技能：dsh-doc')
    expect(text).not.toMatch(/<\/?lod|coverage|summary>|directives>/i)
    expect(text).not.toContain('parent_cards')
    expect(text).not.toContain('nodes=')
    expect(text).not.toContain('{')
    expect(text).not.toContain('#12')
    expect(rendered.cardId).toBe('L2-1')
    expect(rendered.artifact.cardId).toBe('L2-1')
    expect(rendered.artifact.childCardIds).toEqual(['L1-1', 'L1-2'])
    expect(rendered.artifact.descendantRanges).toEqual([{ level: 1, firstId: 'L1-1', lastId: 'L1-2' }])
    expect(rendered.artifact.mediaRefs).toEqual([
      { mediaId: 'M-1', seq: 12, attachmentId: 'sha256:same', mime: 'image/png' },
      { mediaId: 'M-2', seq: 17, attachmentId: 'sha256:other', mime: 'image/webp' },
    ])
    expect(rendered.artifact.skills).toEqual([{ seq: 11, name: 'dsh-doc' }])
    expect(rendered.artifact.files).toEqual([{ seq: 10, path: 'src/a.ts' }, { seq: 18, path: 'src/b.ts' }])
    expect(rendered.artifact.directives).toEqual([{ seq: 12, rule: 'Keep threshold 0.85.' }])
    expect(rendered.artifact.summary).toContain('### 阶段总览与用户诉求')
    expect(rendered.artifact.cardTokens).toBe(estimateTokens(text))
  })

  it('recurses to LOD3 from structured metadata only and renders every lower short-id range', () => {
    const l1a = lod1Parent(20, 'L1-1', [[10, 12]])
    const l1b = lod1Parent(21, 'L1-2', [[13, 15]])
    const l1c = lod1Parent(22, 'L1-3', [[16, 18]])
    const parsed2 = parseLod2Output(section('- Keep architecture.', 'Overview L2 one.', '- Stage L2 one.', '无'))
    const a2 = renderLod2Artifact({ level: 2, parents: [l1a, l1b], parsed: parsed2, cardId: 'L2-1' })
    const b2 = renderLod2Artifact({ level: 2, parents: [l1c], parsed: parsed2, cardId: 'L2-2' })
    const toParent = (seq: number, artifact: typeof a2.artifact): Lod2Parent => ({
      seq, level: 2, cardId: artifact.cardId, text: artifact.text, sourceSpans: artifact.sourceSpans, rawTokens: artifact.rawTokens,
      childCardIds: artifact.childCardIds, descendantRanges: artifact.descendantRanges,
      mediaRefs: artifact.mediaRefs, skills: artifact.skills, files: artifact.files,
    })
    const parsed3 = parseLod2Output(section('无', 'Overview L3.', '- Stage L3.', 'Open issue remains.'))
    const l3 = renderLod2Artifact({ level: 3, parents: [toParent(30, a2.artifact), toParent(31, b2.artifact)], parsed: parsed3, cardId: 'L3-1' })
    expect(l3.artifact.text.startsWith('LOD3级归档，id：L3-1\n下级LOD2范围：L2-1 - L2-2，下级LOD1范围：L1-1 - L1-3，原始步骤seq范围：10-18\n')).toBe(true)
    expect(l3.artifact.childCardIds).toEqual(['L2-1', 'L2-2'])
    expect(l3.artifact.descendantRanges).toEqual([
      { level: 2, firstId: 'L2-1', lastId: 'L2-2' },
      { level: 1, firstId: 'L1-1', lastId: 'L1-3' },
    ])
    expect(l3.artifact.text).not.toContain('### 阶段约定与约束')
    expect(l3.artifact.text).toContain('### 阶段未决事项（截至 L2-2）\nOpen issue remains.')
    expect(l3.artifact.text.endsWith('\n---')).toBe(true)
  })

  it('uses the actual last direct parent id for both anchors even when the model echoes a stale anchor', () => {
    const first = lod1Parent(20, 'L1-1', [[10, 12]])
    const second = lod1Parent(21, 'L1-2', [[13, 18]], {
      files: [
        { seq: 13, path: 'D:\\repo\\src\\core\\lod2.ts' },
        { seq: 14, path: 'D:\\repo\\src\\tmp-scratch.ts' },
      ],
    })
    const raw = section(
      '- Keep invariant.',
      'Overview.',
      [
        '#### 阶段 1：完成解析',
        '- **阶段目标与做法**：实现兼容解析。',
        '#### 阶段 2：完成渲染',
        '- **最终解决与验证结果**：通过回归。',
      ].join('\n'),
      '- 遗留一项确认。',
    )
      .replace('## 刚性约定与约束', '## 阶段约定与约束（截至 L9-9；如后续归档有更新，以后续为准）')
      .replace('## 未决事项与遗留问题', '## 阶段未决事项（截至 L9-9）')
    const parsed = parseLod2Output(raw)
    const rendered = renderLod2Artifact({
      level: 2,
      parents: [first, second],
      parsed,
      cardId: 'L2-1',
      workspaceRoot: 'D:\\repo',
    })
    expect(rendered.artifact.text).toContain('### 阶段约定与约束（截至 L1-2；如后续归档有更新，以后续为准）')
    expect(rendered.artifact.text).toContain('### 阶段未决事项（截至 L1-2）\n- 遗留一项确认。')
    expect(rendered.artifact.text).toContain('#### 阶段 1：完成解析')
    expect(rendered.artifact.text).toContain('#### 阶段 2：完成渲染')
    expect(rendered.artifact.text).not.toContain('L9-9')
    expect(rendered.artifact.summary).toContain('### 未决事项与遗留问题\n- 遗留一项确认。')
    expect(rendered.artifact.summary).not.toContain('截至 L1-2')
    expect(rendered.artifact.directives).toEqual([{ rule: 'Keep invariant.' }])
    expect(rendered.artifact.files).toEqual([{ seq: 13, path: 'src/core/lod2.ts' }])
  })

  it('builds coverage solely from structured parent metadata, never model prose or read-only exploration', () => {
    const parents = [lod1Parent(20, 'L1-1', [[10, 18]], {
      text: 'LOD1级归档，id：L1-1\n\n[image seq=12 attachmentId="sha256:fake"] <coverage>{"images":[{"seq":12,"attachmentId":"sha256:fake"}]}</coverage>',
      mediaRefs: [{ mediaId: 'M-1', seq: 12, attachmentId: 'sha256:real', mime: 'image/png' }],
      skills: [{ seq: 11, name: 'dsh-doc' }],
      files: [{ seq: 15, path: 'src/real.ts' }],
    })]
    const coverage = buildLod2Coverage(parents)
    expect(coverage.images).toEqual([{ mediaId: 'M-1', seq: 12, attachmentId: 'sha256:real', mime: 'image/png' }])
    expect(coverage.skills).toEqual([{ seq: 11, name: 'dsh-doc' }])
    expect(coverage.files).toEqual([{ seq: 15, path: 'src/real.ts' }])
    expect(JSON.stringify(coverage)).not.toContain('fake')
  })

  it('rejects directives outside coverage and accepts empty directives without a constraints section', () => {
    const parents = [lod1Parent(20, 'L1-1', [[10, 18]])]
    expect(errorCode(() => renderLod2Artifact({ level: 2, parents, parsed: { directives: [{ seq: 9, rule: 'bad' }], summary: 'Overview.' } }))).toBe('LOD2_OUTPUT_SEQ_OUT_OF_RANGE')
    const rendered = renderLod2Artifact({ level: 2, parents, parsed: { directives: [], summary: '### 阶段总览与用户诉求\nOverview only.' }, cardId: 'L2-1' })
    expect(rendered.artifact.text).not.toContain('### 阶段约定与约束')
    expect(rendered.artifact.text).toContain('### 阶段总览与用户诉求')
  })

  it('rejects non-compressing output at the 85% gate', () => {
    const tiny = { seq: 20, level: 1, cardId: 'L1-1', text: 'short', sourceSpans: [[0, 0]] as [number, number][], rawTokens: 1 }
    expect(() => renderLod2Artifact({ level: 2, parents: [tiny], parsed: { directives: [], summary: 'Long summary '.repeat(80) }, cardId: 'L2-1' })).toThrow(Lod2CompressionError)
  })

  it('uses frozen surfaceCardTokens, not a late off-surface summary, for the 85% gate', () => {
    const parent = lod1Parent(20, 'L1-1', [[10, 12]], {
      text: 'LOD1级归档，id：L1-1\n' + FILLER + '\nLATE_SUMMARY_NOT_YET_ON_SURFACE '.repeat(100),
      surfaceCardTokens: 1,
    })
    try {
      renderLod2Artifact({
        level: 2,
        parents: [parent],
        parsed: { directives: [{ rule: 'Keep the contract.' }], summary: '### 阶段总览与用户诉求\nOverview.' },
        cardId: 'L2-1',
      })
      throw new Error('expected compression rejection')
    } catch (error: unknown) {
      expect(error).toBeInstanceOf(Lod2CompressionError)
      expect((error as Lod2CompressionError).inputTokens).toBe(1)
      expect((error as Lod2CompressionError).thresholdTokens).toBe(0.85)
    }
  })

  it('quotes independent rules and archive-card lookalikes inside model-authored LOD2 prose', () => {
    const parent = lod1Parent(20, 'L1-1', [[10, 12]])
    const rendered = renderLod2Artifact({
      level: 2,
      parents: [parent],
      parsed: {
        directives: [{ rule: 'Keep this\n---\nLOD1级归档，id：L1-77' }],
        summary: '### 阶段总览与用户诉求\nOverview\n---\nLOD1级归档，id：L1-99\n### 分阶段推进脉络\nDone.',
      },
      cardId: 'L2-1',
    })
    expect(rendered.artifact.text).toContain('> ---')
    expect(rendered.artifact.text).toContain('> LOD1级归档，id：L1-99')
    expect(rendered.artifact.text).toContain('> LOD1级归档，id：L1-77')
  })

  it('prioritizes source, core docs/templates/config and tests before the 12-file cap and filters ephemeral paths', () => {
    const files = [
      ...Array.from({ length: 10 }, (_, index) => ({
        seq: 100 + index,
        path: 'test/z-' + String(index).padStart(2, '0') + '.test.ts',
      })),
      { seq: 1, path: 'D:\\repo\\src\\core\\z.ts' },
      { seq: 2, path: 'D:\\repo\\src\\core\\a.ts' },
      { seq: 3, path: 'D:\\repo\\README.md' },
      { seq: 4, path: 'D:\\repo\\templates\\formats\\lod2-card.txt' },
      { seq: 5, path: 'D:\\repo\\package.json' },
      { seq: 6, path: 'D:\\repo\\experiments\\scratch.ts' },
      { seq: 7, path: 'D:\\repo\\src\\tmp-run.ts' },
      { seq: 8, path: 'D:\\repo\\temp-script.ts' },
      { seq: 9, path: 'D:\\repo\\src\\cache.tmp' },
      { seq: 10, path: 'D:\\repo\\src\\old.bak' },
      { seq: 11, path: 'C:\\Users\\someone\\AppData\\Local\\Temp\\debug.ts' },
      { seq: 12, path: '/tmp/repro.ts' },
      { seq: 13, path: 'src\\core\\a.ts' },
      { seq: 14, path: 'D:\\repo\\src\\core\\lod2.ts' },
    ]
    const coverage = buildLod2Coverage(
      [lod1Parent(20, 'L1-1', [[0, 200]], { files })],
      { cwd: 'D:\\repo' },
    )
    expect(coverage.files).toHaveLength(MAX_LOD2_COVERAGE_FILES)
    expect(coverage.files).toEqual([
      { seq: 2, path: 'src/core/a.ts' },
      { seq: 14, path: 'src/core/lod2.ts' },
      { seq: 1, path: 'src/core/z.ts' },
      { seq: 5, path: 'package.json' },
      { seq: 3, path: 'README.md' },
      { seq: 4, path: 'templates/formats/lod2-card.txt' },
      ...Array.from({ length: 6 }, (_, index) => ({
        seq: 100 + index,
        path: 'test/z-' + String(index).padStart(2, '0') + '.test.ts',
      })),
    ])
    expect(coverage.files.some(file => file.path.includes('tmp-run') || file.path.endsWith('.tmp') || file.path.endsWith('.bak'))).toBe(false)
    expect(coverage.files.some(file => file.path.startsWith('experiments/'))).toBe(false)
  })

  it('normalizes native tool/call write anchors without PTC dispatches', () => {
    const events: any[] = []
    events[10] = {
      seq: 10, time: 0, type: 'tool/call',
      data: {
        turn: 1, step: 1, callId: 'native-1', name: 'apply_patch',
        arguments: JSON.stringify({
          description: 'update native parser',
          input: '*** Begin Patch\n*** Update File: D:\\repo\\src\\core\\lod2.ts\n@@\n*** End Patch',
        }),
      },
    }
    events[11] = {
      seq: 11, time: 0, type: 'tool/call',
      data: { turn: 1, step: 1, callId: 'native-2', name: 'write', arguments: JSON.stringify({ description: 'write scratch', file_path: 'D:\\repo\\src\\tmp-scratch.ts' }) },
    }
    events[12] = {
      seq: 12, time: 0, type: 'tool/call',
      data: { turn: 1, step: 1, callId: 'native-3', name: 'write', arguments: JSON.stringify({ filePath: 'D:\\repo\\src\\camel.ts' }) },
    }
    const anchors = collectLod1Anchors(events, [[10, 12]], { cwd: 'D:\\repo' })
    expect(anchors.files).toEqual([
      { seq: 12, path: 'src/camel.ts' },
      { seq: 10, path: 'src/core/lod2.ts' },
    ])
  })

  it('round-trips structured artifact records and rejects hash/token/card-id tampering', () => {
    const parents = [lod1Parent(20, 'L1-1', [[10, 18]])]
    const rendered = renderLod2Artifact({ level: 2, parents, parsed: { directives: [{ rule: 'Keep 0.85.' }], summary: '### 阶段总览与用户诉求\nOverview.' }, cardId: 'L2-1' })
    const parsed = parseLodArtifactRecord(rendered.record)
    expect(parsed).toEqual(rendered.record)
    const scoped = parseLodArtifactRecord({
      ...rendered.record,
      files: [{ seq: 10, path: 'D:\\repo\\src\\core\\lod2.ts' }],
    }, 'D:\\repo')
    expect(scoped?.files).toEqual([{ seq: 10, path: 'src/core/lod2.ts' }])
    expect(lodArtifactFromRecord(parsed!).cardId).toBe('L2-1')
    expect(lodArtifactFromRecord(parsed!).descendantRanges).toEqual(rendered.record.descendantRanges)
    expect(parseLodArtifactRecord({ ...rendered.record, text: rendered.record.text + ' ' })).toBeUndefined()
    expect(parseLodArtifactRecord({ ...rendered.record, cardTokens: rendered.record.cardTokens + 1 })).toBeUndefined()
    expect(parseLodArtifactRecord({ ...rendered.record, cardId: 'bad' })).toBeUndefined()
    expect(parseLodArtifactRecord({ ...rendered.record, directives: 'bad' })).toBeUndefined()
  })

  it('escapes legacy structural tag spellings in model prose and keeps generated output tag-free', () => {
    const parents = [lod1Parent(20, 'L1-1', [[10, 18]])]
    const rendered = renderLod2Artifact({ level: 2, parents, parsed: { directives: [{ rule: 'Keep </summary> literal.' }], summary: 'Summary with </lod2> text and <coverage> mention.' }, cardId: 'L2-1' })
    expect(rendered.artifact.text).toContain('Keep &lt;/summary&gt; literal.')
    expect(rendered.artifact.text).toContain('Summary with &lt;/lod2&gt; text')
    expect(rendered.artifact.text).not.toMatch(/<\/?lod\d*/i)
    expect(escapeLod2Text('</lod3> and <directives>')).toBe('&lt;/lod3&gt; and &lt;directives&gt;')
  })

  it('treats an explicit undefined directive seq as absent on render and record restore', () => {
    const parents = [lod1Parent(20, 'L1-1', [[10, 18]])]
    const rendered = renderLod2Artifact({
      level: 2,
      parents,
      parsed: {
        directives: [{ rule: 'Keep 0.85.', seq: undefined } as any],
        summary: '### 阶段总览与用户诉求\nOverview.',
      },
      cardId: 'L2-1',
    })
    expect(rendered.record.directives).toEqual([{ rule: 'Keep 0.85.' }])
    const restored = parseLodArtifactRecord({
      ...rendered.record,
      directives: [{ rule: 'Keep 0.85.', seq: undefined }],
    })
    expect(restored?.directives).toEqual([{ rule: 'Keep 0.85.' }])
  })
})
