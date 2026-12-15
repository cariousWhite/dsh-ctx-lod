# dsh-ctx-lod

Clean-room LOD context management plugin for DeepSeek Harness (`0.3.0-rc.2`).

## Phase 1–3A status

- `ctx_recall(seq)` lossless recall parachute with 20-event / 16KB / 4-image caps.
- Real image blocks, `tool/call` ↔ `tool/result` pairing with local-window reads, live/folded ownership metadata.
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
- `orchestrator.ts`: lazy per-session `agent/pre-step` projection, tail/open/fork/[From-Agent]/zoom-heat protection, old-fold immutability, config-hash resync, `lastCachedNodeSeq` anchoring, `llm/stream` typing observation, `assistant/message.usage` calibration, and `ctx_recall` heat updates. No background model calls or global batch in 3A.

Phase 3B adds the real asynchronous background LOD2+ baker consuming `onPrebakeRequest` and supplying immutable `LodArtifact`s through `ArtifactSource`.

## Deferred, non-blocking

- Late-mounted compaction conflict self-disposal currently tears down capabilities but does not force-dispose the parent Cordis fiber; a reload/recompose is the recovery path.
- `ctx_recall` reproduces the real image attachment but does not currently carry the optional `originalDimensions` presentation metadata.

## Development

```sh
pnpm install
pnpm check
```
