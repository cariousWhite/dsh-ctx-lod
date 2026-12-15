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
- `solver.ts`: single default recursive LOD mode. Below HWM it is a no-op; at HWM it folds the remaining raw run to one LOD1 card only when that reaches the breathing target, otherwise it consumes every ready higher-level brick covering the leftmost continuous prefix and emits stable pre-bake requests for uncovered bricks.
- `commit.ts` higher-LOD extension: commits an immutable `LodArtifact` verbatim over exact lower-level own folds with parent provenance; supports `ctxlod-lod2`, `ctxlod-lod3`, and later recursive levels.
- `orchestrator.ts`: lazy per-session `agent/pre-step` projection, tail/open/fork/[From-Agent]/zoom-heat protection, old-fold immutability, config-hash resync, `lastCachedNodeSeq` anchoring, `llm/stream` typing observation, `assistant/message.usage` calibration, and `ctx_recall` heat updates.
- `lod2.ts`: pure LOD1→LOD2 and recursive LOD2→LOD3+ input construction; strict directives/summary JSON parsing with fence/truncation handling; deterministic code-generated coverage (spans, `parent_cards` coordinates, image pointers deduped by earliest seq, skill/file index); boundary-tag escaping; frozen semantic header; 85% compression gate.
- `baker.ts`: silent `ctx.llm.prepareCall` → `prepared.stream` → `BlockAssembler` auxiliary calls with declared `ctxlod-lod2` purpose (no `sessionId`, no `tools`), adapter-whitelisted lowest reasoning effort, canonical single-flight, one-active-call-per-session FIFO, abort on session disposal/plugin unload, bounded exponential retry with provider retry-after and key cooling, and in-memory fallback when sidecar persistence fails.
- `plugin:ctxlod/artifact`: validated, content-hashed `ignorable: true` sidecar records persisted after the bake gate. Restart/fork projection restores them into `availableArtifacts` and filters any artifact whose parent folds have already been consumed.

## Progressive LOD drill-down

LOD2+ cards carry a code-generated `<coverage>` line such as `parent_cards (LOD1): seq=420[10..150], seq=890[151..320]`; a LOD3 card names its LOD2 parents the same way. The managed static prompt tells the model to follow those coordinates instead of scanning raw history. `ctx_recall(seq="<cardSeq>")` returns a clearly labeled historical card (not human speech), its coverage/parent provenance, and its current `folded-into` owner. This makes the intended path LOD3 → LOD2 → LOD1 → original `seq` explicit and resumable across 16KB pages.

## Experimental read-only tool

`ctx_exp_turn_summary` is registered only when `enableExpTools: true` (default `false`). The flag is deliberately excluded from the folding config hash and does not change `SessionGuard` or `Orchestrator`: legacy sessions still get zero automatic folds and zero writes, while the globally registered experiment tool remains callable from a forked legacy branch. `ctx_recall` remains hidden from legacy agents as before.

- `turnIndex` (optional): 1-based ordinal among paired ended turns in the log; omit for the latest ended turn.
- `startSeq` + `endSeq` (optional): inclusive explicit range; mutually exclusive with `turnIndex`.
- `runLlm` (optional, default `true`): `false` runs only Experiment A (0 model calls).

Experiment A is local and deterministic: it reports three-class token estimates for user text, assistant text, subagent round-trips, reasoning, `tool/call`, `tool/result`, other text, the `nonBodyTokens > 50,000` check, generic intent/target field coverage with up to 10 real samples, and the existing mechanical LOD1 card volume. Experiment B replays the surface at the selected boundary with `foldSurface`, reconstructs the boundary header/tools/tool history, preserves the exact message prefix through the final assistant message, appends the fixed Markdown reflection prompt, and makes one silent `prepareCall → stream → BlockAssembler` call. It returns elapsed seconds, usage/cache-hit fields, compression stats, and the complete Markdown summary without truncation.

The tool never appends to the Session, never writes `plugin:` records, never replaces a surface node, and never executes a returned tool call. DSH `0.3.0-rc.2` has no `toolChoice` field on `LlmCallConfig`/`GenerateOptions` (and the DeepSeek adapter serializes no `tool_choice`), so the original `tools` array is kept for the hot prefix and any model-returned tool-call block is rejected as an invalid summary instead of being dispatched.

### Safe test-profile loading

1. Build the local bundle with `npm run build`; do not install it into the real `desktop` profile.
2. Use a disposable test profile and, for maximum isolation, a copied test `DSH_HOME`/session store containing a **fork** of the target session. Install the local directory as a plugin in that test profile only.
3. Add the opt-in overlay only to that test profile (or pass it as a launcher overlay):

   ```yaml
   - id: ctxlod
     config:
       enableExpTools: true
   ```

   The repository carries the same overlay at `experiments/enable-exp-tools.patch.yml`, intended to be passed with the DSH launcher's `--patch` flag (or copied only into the test profile's own patch layer).
4. Restart/reload the test profile, confirm the model has `ctx_exp_turn_summary`, then fork the target conversation and call it there. Start with `{"runLlm": false}` to confirm the selected boundary and statistics; rerun with defaults to make the single self-summary call. Never expose this setting to the real desktop profile or its real sessions.

## Deferred, non-blocking

- Late-mounted compaction conflict self-disposal currently tears down capabilities but does not force-dispose the parent Cordis fiber; a reload/recompose is the recovery path.
- `ctx_recall` reproduces the real image attachment but does not currently carry the optional `originalDimensions` presentation metadata.

## Development

```sh
pnpm install
pnpm check
```
