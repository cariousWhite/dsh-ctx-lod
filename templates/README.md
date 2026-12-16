# dsh-ctx-lod text templates

These UTF-8 text files are the editable, persistent prompt/format templates used by the plugin.
Edit them directly; restart DSH to reload the templates (no rebuild is needed).
Do not rename files or structural tags unless the accompanying code is updated.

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
  `closing-heading-*.txt`, `closing-open.md`, `closing-ended.md`).
  The long shared discipline/structure body exists only once in `self-summary.md`.
- `lod2-system.md`: LOD2+ compression system prompt. Placeholders: `{{targetLevel}}`, `{{scopeRule}}`.
- `lod2-scope-lod2.md`: scope text inserted for LOD1 -> LOD2.
- `lod2-scope-recursive.md`: scope text inserted for LOD2 -> LOD3+. Placeholder: `{{parentLevel}}`.
- `lod2-user.md`: LOD2+ user wrapper. Placeholders: `{{targetLevel}}`, `{{itemsJson}}`.
- `exp-turn-summary.md`: read-only experiment tool prompt (legacy experiment text).

## formats/
- `lod1-card.txt`: mechanical LOD1 card template. Placeholders: `{{range}}`, `{{nodeCount}}`, `{{spans}}`, `{{reasoningTokens}}`, `{{toolArgsTokens}}`, `{{toolOutTokens}}`, `{{imageCount}}`, `{{body}}`.
- `turn-summary.txt`: optional deterministic LOD1 summary attachment. Placeholders: `{{startSeq}}`, `{{endSeq}}`, `{{markdown}}`.
- `lod2-card.txt`: LOD2+ card template. Placeholders: `{{levelName}}`, `{{levelNumber}}`, `{{range}}`, `{{parentCount}}`, `{{spans}}`, `{{directives}}`, `{{summary}}`, `{{parentCardsLine}}`, `{{coverageJson}}`.

Templates are loaded once at plugin startup from this directory relative to the module; keep the required structural tags (`<lod1>`, `</lod1>`, `<turn-summary>`, `<directives>`, `<summary>`, `<coverage>`, `<lodN>`) so recall/provenance parsing continues to work.
