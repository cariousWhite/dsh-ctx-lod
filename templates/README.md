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
- `lod2-slots/`: dynamic Markdown slot fragments + minimal cold-start data wrapper:
  - `recursive-directive-lod2.txt`, `recursive-directive-recursive.txt` (extract from natural Markdown labels; preserve parent `### 刚性约定与约束`)
  - `source-synthesis-lod2.txt`, `source-synthesis-recursive.txt`
  - `cold-data.md`: minimal wrapper around target archive cards. Placeholders: `{{targetCount}}`, `{{parentLevel}}`, `{{cards}}`.
- `exp-turn-summary.md`: read-only experiment tool prompt.

## formats/

- `lod1-card.txt`: pure-Markdown LOD1 turn archive. Placeholders: `{{cardId}}`, `{{seqRange}}`, `{{body}}`.
  Generated head: `LOD1级归档，id：{{cardId}}` / `原始步骤seq范围：{{seqRange}}`; ends with `---`.
- `lod1-segment-card.txt`: pure-Markdown LOD1 intra-turn segment archive. Placeholders: `{{cardId}}`, `{{seqRange}}`, `{{body}}`.
  Head: `LOD1级阶段归档，id：{{cardId}}（不含开头用户提问）` / `原始步骤seq范围：{{seqRange}}`; ends with `---`.
- `lod2-card.txt`: pure-Markdown LOD2/LOD3+ archive. Placeholders: `{{levelNumber}}`, `{{cardId}}`, `{{descendantLine}}`, `{{seqRange}}`, `{{body}}`.
  Head: `LOD{{levelNumber}}级归档，id：{{cardId}}` / `{{descendantLine}}，原始步骤seq范围：{{seqRange}}`; `body` holds optional `### 刚性约定与约束`, narrative H3 sections, optional `### 归档索引`; ends with `---`.

All machine-readable provenance (cardId, level, stage, sourceSpans, coveredMinSeq/MaxSeq, parentFoldSeqs, childCardIds, descendantRanges, mediaRefs, skills, files, directives, summary) lives in `event.data.source`, never in card Markdown parsing.

Templates are loaded once at plugin startup from this directory relative to the module. There are no XML/JSON structural tags or old `<turn-summary>` wrapper files; `templates/formats/turn-summary.txt` was removed.
