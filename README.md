# dsh-ctx-lod

Clean-room LOD context management plugin for DeepSeek Harness (`0.3.0-rc.2`).

## Phase 1–3B status

- `ctx_recall(seq)` lossless recall parachute with 20-event / 16KB / 4-image caps.
- Historical `ctxlod-lodN` cards are labeled with level, seq, `sourceSpans`, `parentFoldSeqs`, and current ownership. Card text supports the same 16KB paging and literal grep as raw events; card recall heat is attributed to its frozen source spans.
- Session-gated static system-prompt contract for managed sessions only.
- Host compaction guard (`compaction-basic.auto: false`) with a single-flight provider-overflow bridge.
- New/legacy session isolation with an `ignorable: true` plugin record marker.
- `spans.ts`: non-monotonic surface slicing, own-fold sourceSpan expansion, foreign replace opacity, callId-based causal boundary alignment.
- `transcript.ts` + `tools-anchor.ts`: lossless User/Assistant/Subagent/From-Agent/To-* prompts, bounded wrapper stripping, image dedupe, `[ops]` tail flush/merge/last-outcome, deduped read manifest with supersede.
- `lod1.ts`: deterministic frozen card text, boundary-tag escaping, unified raw/card token stats.
- `commit.ts`: atomic `surfaceOp: replace` commit with complete `sourceEventSeqs`, `form:notice` summary, optimistic surface snapshot and per-session active-fold mutex.
- `token-calibrator.ts`: three-class weights, image subtraction, sliding median window (`W=7`), clamped route factor `k`, cache/recall telemetry.
- `solver.ts`: SPEC v3 per-layer independent quotas (`LOD0 150k/200k`, `LOD1 75k/100k`, `LOD2+ 35k/50k` per layer) with leftmost same-level prefix selection, zero cross-layer borrowing and the global 85% emergency ceiling.
- `commit.ts` higher-LOD extension: commits an immutable `LodArtifact` verbatim over exact lower-level own folds with parent provenance; supports `ctxlod-lod2`, `ctxlod-lod3`, and later recursive levels.
- `orchestrator.ts`: lazy per-session `agent/pre-step` projection, open/fork/[From-Agent]/zoom-heat protection (tail turn/token pins removed), old-fold immutability, config-hash resync, `lastCachedNodeSeq` anchoring, `llm/stream` typing observation, `assistant/message.usage` calibration, and `ctx_recall` heat updates.
- `lod2.ts`: pure LOD1→LOD2 and recursive LOD2→LOD3+ Markdown storyline prompt construction; strict four-section Chinese Markdown parsing (with plugin-shell guard filtering and illegal `<coverage>` rejection); deterministic code-generated coverage (spans, `parent_cards` coordinates, image pointers deduped by earliest seq, skill/file index); boundary-tag escaping; frozen semantic header; 85% compression gate.
- `baker.ts`: silent `ctx.llm.prepareCall` → `prepared.stream` → `BlockAssembler` auxiliary calls with declared `ctxlod-lod2` purpose; default same-model route reuses the exact hot prefix truncated at the last cached target card (original system/tools/ToolHistory, no `sessionId`, rejects tool calls), explicit summary route or missing replayable header falls back to an independent cold call (no tools), canonical single-flight, one-active-call-per-session FIFO, abort on dispose, bounded retry with provider retry-after and key cooling, and in-memory fallback when sidecar persistence fails.
- `plugin:ctxlod/artifact`: validated, content-hashed `ignorable: true` sidecar records persisted after the bake gate. Restart/fork projection restores them into `availableArtifacts` and filters any artifact whose parent folds have already been consumed.
- `templates/`: persistent UTF-8 text files for the single unified 4-case self-summary template and its slots, LOD2+ prompts and LOD1/LOD2+ card formats; edit and restart DSH, no rebuild needed. See `templates/README.md`.

## Progressive LOD drill-down

LOD2+ cards carry a code-generated `<coverage>` line such as `parent_cards (LOD1): seq=420[10..150], seq=890[151..320]`; a LOD3 card names its LOD2 parents the same way. The managed static prompt tells the model to follow those coordinates instead of scanning raw history. `ctx_recall(seq="<cardSeq>")` returns a clearly labeled historical card (not human speech), its coverage/parent provenance, and its current `folded-into` owner. This makes the intended path LOD3 → LOD2 → LOD1 → original `seq` explicit and resumable across 16KB pages.

## Experimental read-only tool

`ctx_exp_turn_summary` is registered only when `enableExpTools: true` (default `false`). The flag is deliberately excluded from the folding config hash and does not change `SessionGuard` or `Orchestrator`: legacy sessions still get zero automatic folds and zero writes, while the globally registered experiment tool remains callable from a forked legacy branch. `ctx_recall` remains hidden from legacy agents as before.

- `turnIndex` (optional): 1-based ordinal among paired ended turns in the log; omit for the latest ended turn.
- `startSeq` + `endSeq` (optional): inclusive explicit range; mutually exclusive with `turnIndex`.
- `runLlm` (optional, default `true`): `false` runs only Experiment A (0 model calls).

Experiment A is local and deterministic: it reports three-class token estimates for user text, assistant text, subagent round-trips, reasoning, `tool/call`, `tool/result`, other text, the `nonBodyTokens > 50,000` check, generic intent/target field coverage with up to 10 real samples, and the existing mechanical LOD1 card volume. Experiment B replays the surface at the selected boundary with `foldSurface`, reconstructs the boundary header/tools/tool history, preserves the exact message prefix through the final assistant message, appends the fixed Markdown reflection prompt, and makes one silent `prepareCall → stream → BlockAssembler` call. It returns elapsed seconds, usage/cache-hit fields, compression stats, and the complete Markdown summary without truncation.

The tool never appends to the Session, never writes `plugin:` records, never replaces a surface node, and never executes a returned tool call. DSH `0.3.0-rc.2` has no `toolChoice` field on `LlmCallConfig`/`GenerateOptions` (and the DeepSeek adapter serializes no `tool_choice`), so the original `tools` array is kept for the hot prefix and any model-returned tool-call block is rejected as an invalid summary instead of being dispatched.

### Enabling for a fork test

The tool is opt-in. Install the local bundle in the profile you use for the test, then add the following to that profile's `cordis.patch.yml` (or pass the repository's `experiments/enable-exp-tools.patch.yml` as a launcher `--patch` overlay):

```yaml
- id: ctxlod
  config:
    enableExpTools: true
```

Reload or restart, then confirm `ctx_exp_turn_summary` is exposed. Existing conversational sessions remain legacy with zero automatic folds or state-marker writes; the globally registered experiment tool is usable from their fork. In the fork, call with `{"runLlm": false}` first and record `target.turnIndex`. A completed dry-run turn becomes the latest ended turn, so pass that explicit `turnIndex` (or its `startSeq`/`endSeq`) to the real call rather than `{}`.

## Deferred, non-blocking

- Late-mounted compaction conflict self-disposal currently tears down capabilities but does not force-dispose the parent Cordis fiber; a reload/recompose is the recovery path.
- `ctx_recall` reproduces the real image attachment but does not currently carry the optional `originalDimensions` presentation metadata.

## Development

```sh
pnpm install
pnpm check
```