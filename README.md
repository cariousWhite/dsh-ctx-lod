# dsh-ctx-lod

Clean-room LOD context management plugin for DeepSeek Harness (`0.3.0-rc.2`).

## Current status

- Pure native Markdown LOD1 / LOD1 stage / LOD2+ archive cards: zero XML/JSON wrappers, no `nodes` counters or `#seq` noise, closed by `---`.
- Zero global System Prompt injection: the plugin registers no `ctx.systemPrompt` section; concise, neutral usage guidance lives only in the `ctx_recall` tool description.
- Stable short ids persisted in `event.data.source`: archive `cardId` (`L1-1`, `L2-1`, `L3-1`…), media `mediaId` (`M-1`, `M-2`…), `level`, `stage?`, `childCardIds`, `descendantRanges`, `mediaRefs`, `skills`, `files`, plus structured `directives` / `summary` for LOD2+. All recursive code reads metadata, never card Markdown prose.
- `ctx_recall` supports these on-demand modes under hard caps (20 events / 16KB / 4 real images):
  - archive drill-down by `id` (`L3-1` → LOD2 children, `L2-1` → LOD1 children, `L1-3` → covered raw events);
  - keyword search by `query` (session log, excluding system/tool-description and recall-echo noise) or `id + query` (one archive's raw span), with `seq` / type / owning archive / local context hits, and `offset` / `nextOffset` paging. System/tool-description noise and the whole historical `ctx_recall` call tree are excluded; hits are deduped to one best excerpt per seq and ranked with user prose, assistant prose, formal archives and useful tool output ahead of raw tool-call echoes;
  - background inventory with `list: true`: committed archives plus uncommitted bricks in stable `brick:<turnStartSeq>-<turnEndSeq>` form (never a reserved `L1-N`), including turn, coverage, on-screen flag, and **real-time** `summaryStatus` derived from the newest summary record. `id="brick:..."`, `id="turn:N"`, or `turn: N` returns the full effective LOD1 (ready summary attached, pending mechanical brick clearly marked). Valid-but-missing ids return structured `not_found`; an uncommitted target returns `not_committed` with its background key. The restrained description still says not to call while no archive is present;
  - media direct access `id="M-1"` returning a real image attachment block;
  - exact raw lookup by `seq` (single, inclusive range or list) with pairing, real images, `offset` and single-seq `grep`.
- Background per-turn LOD1 bricks and intra-turn `turn-segment` sidecars carry coverage metadata without reserving a formal `L1-N`; ids are stamped in surface order at the atomic LOD1 commit. Legacy numbered bricks remain readable. Seeded Forks inherit only pre-cut completed sidecars and share matching in-flight parent jobs without a second LLM call. A fork regression covers inherited + new bricks committing together as `L1-1 → L1-2 → L1-3` at the 200k line with stable background keys and byte-identical restart projection.
- A turn requests its hot-prefix self-summary only when model-visible non-body tokens are **strictly greater than 80,000**. The estimate counts reasoning, outer `tool/call` arguments and outer `tool/result` payloads (plus subagent round-trips); `tool/ptc-dispatch*` are log-only and are not charged again. The self-summary template demands stage/result aggregation rather than a step-by-step tool diary (no hard character truncation).
- LOD1 rendering never lets user/assistant prose forge a top-level archive header or standalone rule: boundary-looking lines are prefixed as quotes, and an exact long (>=800 chars) paste of an older own brick/summary is replaced by a tiny `ctx_recall` reference. Ordinary prose and foreign documents remain verbatim. Mechanical operation-index bullets are de-noised and capped per turn, with the omitted count stated explicitly.
- LOD2/LOD3+ bake via hot-prefix truncation or cold fallback; structured directives + summary are persisted and validated, with the 85% compression gate.

## Session classification (managed vs legacy)

A session is managed only when the guard saw `session/created` while the plugin was active and the log had no conversation yet; the guard then appends the durable `plugin:ctxlod/state` record (`ignorable: true`, seq 3 on a stock Desktop create). With that record the session stays managed across restarts and its forks.

Anything else is legacy: sessions with history from before the plugin was active, and sessions created while the plugin or bundle was disabled. Legacy sessions get zero folds and zero writes; only `ctx_recall` is denied through `tools.restrict`. The globally registered read-only `ctx_exp_turn_summary` is unaffected, so "experiment tool visible, `ctx_recall` absent" is the expected signature of a legacy session, not a binding failure.

Forks inherit the parent's decision: a fork whose inherited prefix carries the state record is managed; a seeded fork of an unmarked legacy session stays legacy (`header.isSeeded === true`). Enabling or reinstalling the plugin never adopts existing unmarked sessions. After toggling the plugin on, verify in a brand-new session (not a fork or a resumed old session): look for `plugin:ctxlod/state` in its first events, and in `run_code` check `typeof tools.ctx_recall === 'function'` (or call `await tools.ctx_recall({ seq: '0' })`).

## Fork inheritance and fold protection

On first projection of a managed seeded Fork, the plugin copies only ancestor LOD sidecars whose complete original coverage is strictly before `inheritedEventCount` (completed bricks, turn summaries, interim segments, higher-LOD artifacts). Missing sidecars written after the cut in the parent are copied without calling the LLM; identical in-flight parent summary/segment/bake jobs are joined by Promise and mirrored into the child after success. Records reaching the cut are never inherited. Ordinary desktop human Forks (`delegationDepth === 0`) no longer pin their first own turn; only delegated subagents (`delegationDepth > 0`) retain that Fork protection, while `[From-Agent]` turns remain protected.

## Module map

- `src/core/card-meta.ts`: `L1-n` / `M-n` parsing, monotonic `nextCardId` allocation and deterministic session-wide media registry.
- `src/core/lod1.ts` + `src/core/transcript.ts` + `src/core/tools-anchor.ts`: pure-Markdown LOD1 rendering, natural role labels, inline `（附图片 [M-n]）`, chronological `**操作索引**：` blocks between user/assistant boundaries, read-only executor aggregation, and a per-turn action cap with an explicit omission count.
- `src/core/turn-summary.ts`: optional self-summary attachment as `**本轮工作复盘**：` between user prompt and assistant reply (or replacing mechanical stage body), plus interval-based late-summary matching.
- `src/core/lod2.ts`: structured parent collection, short-id LOD2+ prompt, strict Markdown parser, deterministic coverage from metadata and pure-Markdown archive rendering.
- `src/host/commit.ts`: atomic frozen replacement carrying full structured `data.source`.
- `src/host/turn-summarizer.ts`, `src/host/orchestrator.ts`, `src/host/baker.ts`: unnumbered brick/segment factories, ascending surface-order L1 allocation at commit, solver projection and higher-LOD pre-bake.
- `src/host/fork-inheritance.ts`: read-only ancestor discovery, strict pre-cut sidecar copying and shared in-flight job plumbing.
- `src/host/recall.ts`: `ctx_recall` modes (`seq` / `id` / `query` / `turn` / `list`) plus background brick lookup, real-time summary status and tool description.
- `src/host/index.ts`: registers tools only (no static prompt section).
- `templates/`: persistent UTF-8 no-BOM text templates; see `templates/README.md`.

## Progressive drill-down

LOD2+ cards open with short-id headers such as `LOD3级归档，id：L3-1` and `下级LOD2范围：L2-1 - L2-3，下级LOD1范围：L1-1 - L1-10，原始步骤seq范围：100-300`. Call `ctx_recall(id="L3-1")` for direct LOD2 children, then `id="L2-1"` for direct LOD1 children, then `id="L1-3"` for covered raw events. `id="M-1"` opens the original image block. `ctx_recall(query="keyword")` or `ctx_recall(id="L2-1", query="keyword")` finds hit seqs for a follow-up `ctx_recall(seq="...")`.

## Experimental read-only tool

`ctx_exp_turn_summary` is registered only when `enableExpTools: true` (default `false`); the flag is excluded from the folding config hash. See `SPEC.md` for details.

### Cache troubleshooting clue

Each main-loop request also emits a debug-only `ctxlod:request-prefix` log line from the orchestrator's `llm/stream` observation path (`fullHash` / `prefixHash` / `systemHash`, with no request or Session side effects). If one step unexpectedly drops to a 0% cache hit, take two adjacent `ctxlod:request-prefix` log lines and compare the previous request's `fullHash` with the next request's `prefixHash`:

- hashes identical → the bytes sent upstream are unchanged, so the cache miss is on the WorkBuddy/upstream side;
- hashes differ → the prefix was changed locally before the request left the plugin/host.

## Deferred, non-blocking

- `ctx_recall` reproduces the real image attachment but does not currently carry optional `originalDimensions` presentation metadata.

## Development

```sh
npm.cmd run typecheck
npm.cmd test
npm.cmd run build
```

Templates are plain UTF-8 (no BOM) files; edit and restart DSH to reload them (no rebuild needed).
