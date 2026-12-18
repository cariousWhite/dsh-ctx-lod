# dsh-ctx-lod text templates

These UTF-8 (no BOM) text files are the editable, persistent prompt/format templates used by the plugin. Edit them directly; restart DSH to reload (no rebuild needed). Do not rename files or placeholders unless the accompanying code is updated.

## prompts/

- `self-summary.md`: ONE unified self-summary main template for all four cases
  (no previous segment | has previous segment) × (turn still open | turn ended).
  Placeholders: `{{scopeOpening}}`, `{{previousAnchorBlock}}`, `{{noRepeatRule}}`,
  `{{overviewSection}}`, `{{stepsHeading}}`, `{{closingHeading}}`, `{{closingInstructions}}`.
- `self-summary-anchor.md`: previous-segment anchor block used when `hasPrev` is true.
  Placeholders: `{{lastSegmentOps}}`, `{{lastSegmentSummaryAnchor}}`.
- `self-summary-slots/`: short mechanical slot fragments selected by the two booleans
  (`scope-none-ended.md`, `scope-none-open.md`, `scope-prev-open.md`, `scope-prev-ended.md`,
  `no-repeat-*.md`, `overview-none.md`, `steps-none.txt`, `steps-prev.txt`,
  `closing-heading-*.txt`, `closing-open.md`, `closing-ended-single.md`, `closing-ended-tail.md`).
- `lod2-summary.md`: unified four-section Markdown LOD2+ storyline prompt targeting short ids.
  Placeholders: `{{firstTargetCardId}}`, `{{lastTargetCardId}}`, `{{targetCount}}`, `{{parentLevel}}`, `{{targetLevel}}`, `{{recursiveDirectiveRule}}`, `{{sourceSynthesisHint}}`.
  Discipline #3 now filters the generated Markdown headers / `操作索引` / `**本轮工作复盘**：` / `### 归档索引`, never old XML tags.
  `## 刚性约定与约束` accepts only durable cross-turn rules (project conventions, architecture
  invariants, environment hard limits, stable thresholds/routes) and explicitly excludes completed
  one-off task instructions and temporary round-only details. `## 分阶段推进脉络` requires
  cross-turn thematic milestones as H4 `#### 阶段 X：<主题>` (merge adjacent cards around one goal,
  typically 1–2 milestones) and drops low-value micro-debugging trivia; it has no hard character cap.
- `lod2-slots/`: dynamic Markdown slot fragments + minimal cold-start data wrapper:
  - `recursive-directive-lod2.txt`, `recursive-directive-recursive.txt` (extract from natural Markdown labels; preserve durable rules from `### 阶段约定与约束（截至 ...；如后续归档有更新，以后续为准）` and legacy `### 刚性约定与约束`, excluding one-off/temporary directives)
  - `source-synthesis-lod2.txt`, `source-synthesis-recursive.txt` (dedupe across sources, aggregate thematic milestones, omit micro-debugging noise)
  - `cold-data.md`: minimal wrapper around target archive cards. Placeholders: `{{targetCount}}`, `{{parentLevel}}`, `{{cards}}`.
- `exp-turn-summary.md`: read-only experiment tool prompt.

## formats/

- `lod1-card.txt`: pure-Markdown LOD1 turn archive. Placeholders: `{{cardId}}`, `{{seqRange}}`, `{{body}}`.
  Generated head: `LOD1级归档，id：{{cardId}}` / `原始步骤seq范围：{{seqRange}}`; ends with `---`.
- `lod1-segment-card.txt`: pure-Markdown LOD1 intra-turn segment archive. Placeholders: `{{cardId}}`, `{{seqRange}}`, `{{body}}`.
  Head: `LOD1级阶段归档，id：{{cardId}}（不含开头用户提问）` / `原始步骤seq范围：{{seqRange}}`; ends with `---`.
- `lod2-card.txt`: pure-Markdown LOD2/LOD3+ archive. Placeholders: `{{levelNumber}}`, `{{cardId}}`, `{{descendantLine}}`, `{{seqRange}}`, `{{lastParentId}}`, `{{directivesBody}}`, `{{summaryBody}}`, `{{archiveIndexBody}}`; optional blocks `{{#if directives}}...{{/if}}` and `{{#if archiveIndex}}...{{/if}}` are removed when empty.
  Head: `LOD{{levelNumber}}级归档，id：{{cardId}}` / `{{descendantLine}}，原始步骤seq范围：{{seqRange}}`.
  The optional directives block renders literal `### 阶段约定与约束（截至 {{lastParentId}}；如后续归档有更新，以后续为准）`; narrative H3 summary rewrites its open-items heading to `### 阶段未决事项（截至 <lastParentId>）` (ordinary H4 `#### 阶段 X：...` milestones stay untouched); the optional archive-index block renders `### 归档索引` with source-first normalized `关键文件` paths. Ends with `---`.

All machine-readable provenance (cardId, level, stage, sourceSpans, coveredMinSeq/MaxSeq, parentFoldSeqs, childCardIds, descendantRanges, mediaRefs, skills, files, directives, summary) lives in `event.data.source`, never in card Markdown parsing.
The internal stored `summary` keeps its canonical H3 form (`### 未决事项与遗留问题`), while the rendered card carries the per-card time anchor. The parser accepts both legacy headings and new `阶段约定与约束` / `阶段未决事项` headings with or without an echoed `（截至 ...）` suffix, and permits H4 stage subheadings.
`files` metadata is normalized to `/` workspace-relative paths (session cwd stripped), drops `tmp-*`/`temp-*` names, `.tmp`/`.bak` files and OS temp-directory paths, and is ordered before the 12-file cap by production `src/` → core docs/templates/config → `test/` → other.

Templates are loaded once at plugin startup from this directory relative to the module. There are no XML/JSON structural tags or old `<turn-summary>` wrapper files; `templates/formats/turn-summary.txt` was removed.
