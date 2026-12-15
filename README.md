# dsh-ctx-lod

Clean-room LOD context management plugin for DeepSeek Harness (`0.3.0-rc.2`).

## Phase 1 status

- `ctx_recall(seq)` lossless recall parachute with 20-event / 16KB / 4-image caps.
- Real image blocks, `tool/call` ↔ `tool/result` pairing with local-window reads, live/folded ownership metadata.
- Session-gated static system-prompt contract for managed sessions only.
- Host compaction guard (`compaction-basic.auto: false`) with a single-flight provider-overflow bridge.
- New/legacy session isolation with an `ignorable: true` plugin record marker.

Phase 2 (deterministic LOD1 folding + atomic `surfaceOp: replace` commit) and Phase 3 (calibrated LOD2 + solver) follow the checks in `SPEC.md`.

## Development

```sh
pnpm install
pnpm check
```
