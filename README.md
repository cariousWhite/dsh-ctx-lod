# dsh-ctx-lod

Clean-room LOD context management plugin for DeepSeek Harness (`0.3.0-rc.2`).

## Phase 1 + Phase 2 status

- `ctx_recall(seq)` lossless recall parachute with 20-event / 16KB / 4-image caps.
- Real image blocks, `tool/call` ↔ `tool/result` pairing with local-window reads, live/folded ownership metadata.
- Session-gated static system-prompt contract for managed sessions only.
- Host compaction guard (`compaction-basic.auto: false`) with a single-flight provider-overflow bridge.
- New/legacy session isolation with an `ignorable: true` plugin record marker.
- `spans.ts`: non-monotonic surface slicing, own-fold sourceSpan expansion, foreign replace opacity, callId-based causal boundary alignment.
- `transcript.ts` + `tools-anchor.ts`: lossless User/Assistant/Subagent/From-Agent/To-* prompts, bounded wrapper stripping, image dedupe, `[ops]` tail flush/merge/last-outcome, deduped read manifest with supersede.
- `lod1.ts`: deterministic frozen card text, boundary-tag escaping, unified raw/card token stats.
- `commit.ts`: atomic `surfaceOp: replace` commit with complete `sourceEventSeqs`, `form:notice` summary, optimistic surface snapshot and per-session active-fold mutex.

Phase 3 (calibrated LOD2 + solver) follows the checks in `SPEC.md`.

## Deferred, non-blocking

- Late-mounted compaction conflict self-disposal currently tears down capabilities but does not force-dispose the parent Cordis fiber; a reload/recompose is the recovery path.
- `ctx_recall` reproduces the real image attachment but does not currently carry the optional `originalDimensions` presentation metadata.

## Development

```sh
pnpm install
pnpm check
```
