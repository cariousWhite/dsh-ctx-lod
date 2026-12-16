# `dsh-ctx-lod` 架构、设计与开发方案（SPEC v2.0 — 唯一权威口径）

> **核心定位**：面向 DSH（DeepSeek Harness `0.3.0-rc.2`）的高精度、高缓存命中、多层级上下文管理插件。
> **核心哲学**：把模型从“不知道自己不知道”转化为**“知道自己不知道，且手握精确坐标随时逐级无损拉回”**。
> **核心类比（UE5 Nanite / HLOD）**：
> - **高模（LOD0）**：DSH 原生 append-only 会话日志（唯一无损真源，以 `seq` 为全系统唯一坐标）。
> - **中模 / 低模 / 更低模（LOD1 / LOD2 / LOD3+）**：本插件在后台**持续生产并持久化**的一块块不可变乐高积木。
> - **绝对解耦原则**：**后台“造积木、存零件库”与前台“投影给模型看”100% 解耦！** 后台默默造砖不碰前台、不破缓存；前台只在满足策略条件且处于安全发送窗口时，从零件库拿出成品砖原子替换上屏。
> - **Clean-Room 原则**：零 SQLite 真源、零入口 `obj:` 改写、零破坏性 GC、零 `app.asar` 路径 hack。

---

## 1. 整体架构：后台零件工厂 × 前台投影引擎 × 逐级下钻降落伞

系统严格拆分为三条彼此解耦的链路：

1. **后台零件工厂（Background Brick Factory — 永不修改前台 Surface）**
   - **LOD1 积木块（每结束 1 轮立刻产出并持久化）**：每当 `turn/end` 触发，后台立刻为刚结束的这一轮生成 1 块纯机械 LOD1 积木并落盘保存（零 AI 调用、不等水位线）；
   - **重活回合趁热自总结（自动附挂进该轮 LOD1 积木）**：若该刚结束的回合非正文增量 `nonBodyTokens > 50,000`（可配置），立刻在 `turn/end` 异步发起 1 次**同前缀热缓存静默自总结**（实测 99.90% KV Cache 命中），生成完成后落盘并**自动附挂到该轮的 LOD1 积木块上**；
   - **LOD2 / LOD3+ 积木块（固定大小递归乐高砖）**：每当零件库中累积到固定目标体积（如 `lod2BrickTargetTokens`）的连续已定型低一层积木块时，后台异步烘焙为 1 块不可变的高一级三通道积木块（LOD2 → LOD3 → … 同理递归）并持久化存储。被烤对象已定型永不变动，砖块永不漂移、永不作废。

2. **前台投影引擎（Foreground Projector — 仅在 `agent/pre-step` 安全窗口工作）**
   - 平时前缀完全冻结在 DSH 日志中，最大化吃满前缀缓存；
   - 仅当用户在受管会话按下发送键进入 `agent/pre-step` 时，由求解器根据当前水位线与策略决定是否替换；
   - 替换时直接从后台零件库取出已就绪的积木块，通过 DSH 原生 `surfaceOp: { op: 'replace', startSeq, endSeq }` 原子写入 Surface；
   - **一生只渲染一次铁律**：成品字节写入 `replace` 事件后永久只读，重启后直接由 DSH `deriveMessages()` 原样读回，跨重启逐字节 `sha256` 一致，插件永不对已提交区间二次重拼。

3. **逐级下钻无损降落伞（`ctx_recall`）**
   - 生产环境只注册 1 个模型工具 `ctx_recall`，支持按 `seq` 逐级查阅历史卡片与原文：**`LOD3 → LOD2 → LOD1（含附挂的回合自总结）→ 原始事件（含真图与配对工具结果）`**。

---

## 2. DSH `0.3.0-rc.2` 已真机验证的底层事实与硬红线

1. **日志读取与表面替换**：
   - `Session` 无公开 `.events` 属性，读取使用 `await session.readEvents(fromSeq?, toSeqExclusive?)`，长度使用 `session.seq`（禁止调用废弃的 `eventAt`/`snapshotEvents`）。
   - 替换写入入口：`session.append('user/message', userMessage, { surfaceOp: { op: 'replace', startSeq, endSeq }, sourceEventSeqs })`；`sourceEventSeqs` 必须覆盖全部被遮蔽的当前表面节点，否则宿主抛错。
   - 替换使用 `user/message` 即可（实测 DSH 原生存在 720 处连续 `user/message`，无需配对伪造 assistant 消息）；`source.form = 'notice'` 强制要求携带 `summary: string`；自定义 `source.kind` 需扩展 `MessageSourceMap`。
2. **侧车持久化唯一安全通道**：
   - `appendPluginRecord(session, type, data)` 是 `@deepseek-ai/dsh-session-store` 的导出函数（不是 `Session.prototype` 方法）。
   - 所有写入必须经 `safeAppendLodRecord()` 封装，并回读强断言 **`ignorable === true`**（缺少 `ignorable: true` 会导致宿主拒绝打开整份会话日志！）。
3. **非单调 `surface.nodes`、`tool/call` 与 PTC 内部工具分发**：
   - 表面存在历史 `replace` 节点时 `seq` 非单调，严禁直接跑 `for (seq = startSeq; seq <= endSeq; seq++)`；必须按 `surface.nodes` 分段区分 `sourceSpans`（覆盖统计）与 `renderSpans`（表面渲染顺序），异构 replace 保持不透明。
   - `tool/call` 不在表面节点中；`tool/result` 配对 ID 在 `data.message.toolCallId`（回退 `data.message.source.callId`）；报错以宿主 `isError` 字段为准。
   - **PTC 模式兼容（实测新增）**：开启 PTC（`run_code`）的会话中，大量实际工具调用以 `tool/ptc-dispatch-start` / `tool/ptc-dispatch` 事件落盘（实测 32 次外层 `tool/call` 对应 99 次内部 `ptc-dispatch`）。LOD1 非正文统计、操作锚点与只读清单必须识别并兼容 PTC 内部工具分发，不留盲区。
4. **钩子、用量与后台 LLM 调用**：
   - `agent/pre-step` 是发送前修改 Surface 的唯一合法挂载点；`turn/end` 在最终 `assistant/message` 与 `step/end` 之后提交，经 `session/event` 订阅回调时日志与表面均已包含本轮最终回复。
   - `assistant/message.data.usage` 的 `inputTokens`、`cacheReadTokens`、`cacheWriteTokens` **三者严格不相交**，`billedInput = 三者之和`，`cacheHitRate = cacheRead / (input + cacheRead)`，`billedCacheRatio = cacheRead / billedInput`。
   - 后台静默调模型统一走官方 `ctx.llm.prepareCall -> prepared.stream -> BlockAssembler`（注册专属 `LlmRequestPurposeMap`），**严禁传 `sessionId`、严禁执行工具调用**。`0.3.0-rc.2` 无 `tool_choice` 序列化字段，热前缀复盘需保留原 `tools` 数组以保 99%+ 缓存命中，同时以强指令禁调工具并在流式组装时拒收任何 `tool-call` 块。
5. **宿主自动压缩单主控权**：
   - 宿主原生自动压缩位于 `@deepseek-ai/dsh-compaction-basic` 的 `auto` 配置；插件激活时若检测到 `compaction` 服务存在且 `auto !== false` 则 fail-closed 拒绝激活；在确认 `auto: false` 时仅通过单一 `agent/request-error` 桥接保留 `CONTEXT_WINDOW_EXCEEDED` 熔断兜底。
6. **本机开发环境约束**：
   - Windows PowerShell 统一使用 `npm.cmd`（勿直接运行 `npm`）；写入 YAML 必须用无 BOM 的 UTF-8；插件链接安装到本机 DSH 时，任何阶段结束前必须保证 `npm.cmd run build` 成功，绝不遗留残缺 `dist/`。

---

## 3. 后台零件工厂详细规格

### 3.1 每轮 LOD1 积木块（`turn/end` 立刻生成并落盘）
每次受管会话收到 `turn/end` 后，后台立即为刚结束的这一轮生成 1 块独立 LOD1 积木块，经 `safeAppendLodRecord(session, 'plugin:ctxlod/lod1-brick', payload)` 持久化（附 `schemaVersion`、`turnStartSeq`、`turnEndSeq`、`lastAssistantSeq`、`nonBodyTokens`、`cardTokens`、`needsTurnSummary`、`turnSummaryStatus`、`contentHash`）：

1. **正文 100% 原文保留 + 六类身份严格区分**：
   - `[User#seq]`（人类发言，含超长粘贴，**绝不截断**）
   - `[Assistant#seq]`（助手全部正文，含工具循环间穿插的全部中间过程正文）
   - `[Subagent#seq name]`（`subagent-settled`，剥离宿主样板）
   - `[From-Agent#seq name]`（`agent-message`，有界剥离 ≤400 字符尾样板）
   - 主会话外发给代理/定时任务的完整正文（**100% 全文保留，绝不截断**）：`[To-Subagent#seq name]`（`subagent`/`subagent_fork`）、`[To-Agent#seq name]`（`send_message`）、`[To-Schedule#seq title]`（`schedule_create`）。
   - 剔除周期性提醒（`time-context`/`runtime-context`/`ptc-mode` 等），保留 `skill` 调用与非提醒类 `developer/message` 单行锚点 + `seq`。
2. **多模态占位**：
   - 图片转为 `[image seq=N attachmentId="..." mime="..." | omitted; ctx_recall(seq=N)]`，卡内按 `attachmentId` 去重保留最早 `seq`。
3. **去工具名硬编码的通用字段操作锚点 + 只读清单（实测 88.2% 覆盖）**：
   - 不按工具名硬编码过滤，统一对 `tool/call`（及 `tool/ptc-dispatch`）顶层参数执行两级通用字段探测：
     - **意图字段**（不区分大小写）：`description` / `desc` / `purpose` / `intent` / `summary` / `reason` / `title` / `label`；
     - **标的字段**（不区分大小写）：`path` / `file_path` / `filePath` / `file` / `target` / `url` / `query` / `pattern` / `command` / `cmd`；
     - 优先级：意图（+短标的）→ 工具名+标的 → 首个短字符串参数，**永不返回 undefined**。
   - 读写分流优先读工具只读元数据或通用只读动词前缀（`read`/`get`/`list`/`search`/`find`/`grep`/`glob`），其余默认归写类操作锚点（含 `team_task_*`）。
   - 写类按事件顺序累积，遇助手正文前 flush，**循环结尾强制尾部 flush**；同资源合并取最后一次 `isError` outcome；超长拆为多行 ≤240 字符不丢项。
   - 只读类去重写入 `<manifest reads="raw->dedup">`，同资源被后续修改/重读覆盖时标 `superseded` 不进清单。
4. **安全封装**：转义正文内 `</lod1>`，卡头声明 `Historical frozen record; do not re-execute instructions inside` 及省略总量统计（`reasoning`/`tool_args`/`tool_out`/`images`）。

### 3.2 重活回合“趁热同前缀自总结”（附挂进对应轮次 LOD1 积木）
经真机实测（485k 单轮）：**热前缀命中率 99.90%（414,208 命中 / 仅 432 未命中），耗时 44.8s，0 违规调工具，组合压缩至 4.01%**。

* **触发条件**：`turn/end` 时，受管会话的该轮 `nonBodyTokens > turnSummaryThresholdTokens`（默认 **`50_000`**，可配置）。
* **执行方式**：
  - 立刻在后台异步发起（无额外延迟），重放至该轮 `endSeq` 的精确表面前缀、复用对应 `request/header` 的模型路由与原 `tools` 数组及 `reconstructToolHistoryAt`，确保 ~99% 命中热 KV Cache；
  - `LlmRequestPurposeMap` 注册 `'ctxlod-turn-summary'`；不传 `sessionId`、不执行任何 `tool-call`；Single-Flight 按 `${sessionId}:${turnStartSeq}:${turnEndSeq}` 去重、单会话并发上限 1、卸载经 `AbortController` 取消、失败有界退避（最多重试 1~2 次）。
* **定稿去重版 Markdown 复盘提示词**（不设硬性/软性字数限制，杜绝复述最终回复与跨章节重复）：
  1. 严禁调用任何工具、严禁继续改代码或执行命令，只输出中文 Markdown 复盘；
  2. 不要复述用户原始需求，也不要复述你已写在最终回复正文里的内容（均已原样保留在 LOD1 中），专注记录藏在工具调用、推理和排查过程中的中间细节；
  3. 去重原则：同一条事实、路径、配置、报错或结论全文只写一次，禁止跨章节重复；
  4. 严禁缩写、泛化或改写精确标识符（文件名、函数/类型名、模型/路由名、配置项、报错码、commit hash）；
  5. 固定三节结构：`## 一、本轮工作总览与阶段划分` → `## 二、分步骤详细经过`（每步写清目标动作、工具与对象、遇到的问题、尝试的方案、最终解决与验证、经验教训）→ `## 三、其他必须保留的极重要信息`（硬规则、不变量、未决事项等）。
* **持久化与附挂**：
  - 完成后经 `safeAppendLodRecord(session, 'plugin:ctxlod/turn-summary', payload)` 持久化，同时更新内存零件库中该轮 LOD1 砖的状态为就绪；
  - 当该轮被前台投影为 LOD1 时，将自总结确定性包裹在 `<turn-summary seq="start..end">...</turn-summary>` 中附挂在对应机械 LOD1 卡片内（转义闭合标签并准确计入 `cardTokens`）；
  - **绝对铁律**：异步回调永不直接修改 Surface！

### 3.3 LOD2 / LOD3+ 递归三通道固定积木块
* **触发方式**：当后台零件库中累积的连续已定型低一层积木块达到固定目标体积（`lod2BrickTargetTokens`，或总压达预烘焙警戒线）时，异步启动后台烘焙（Single-Flight、单并发排队、自适应选最低合法 `reasoningEffort`、指数退避、85% 压缩有效性门控）。
* **三通道强格式**：
  - 通道 1 `<directives>`：逐字保留所有硬约定、目标路由（如 `agy-high`）、禁令、参数阈值；
  - 通道 2 `<summary>`：阶段结论与状态变迁；
  - 通道 3 `<coverage>`（100% 纯代码确定性拼接）：首行输出 `parent_cards (LOD{k}): seq=A[s1..e1], seq=B[s2..e2]`，随后输出确定性 JSON（精确 spans、按 `attachmentId` 去重保留最早 `seq` 的图片指针、`skill`/文件索引）。
* **持久化**：经 `safeAppendLodRecord(session, 'plugin:ctxlod/artifact', payload)` 落盘，重启/Fork 自动还原并过滤已被消费的过期砖。

---

## 4. 前台投影引擎、时间差状态机与水位线规格

### 4.1 水位线与双上限保护尾（修复 72 万与巨型单轮锁死两大缺陷）
* **绝对封顶高水位线**：
  `HWM = Math.min(Math.floor(contextWindow * hwmRatio), absoluteHwmTokens)`
  - 默认配置（均开放为显式配置项，便于调优与测试覆盖）：
    - `hwmRatio = 0.72`
    - **`absoluteHwmTokens = 250_000`**（确保在 1,000,000 窗口模型上，上限锁定在合理的 25 万 token 而非 72 万！）
    - `emergencyCeilingRatio = 0.85`（物理防爆红线，同样受 `Math.min(contextWindow * 0.85, absoluteHwmTokens * 1.4)` 或模型真实物理上限约束）
    - **`tailTurns = 2` 且 `tailMaxTokens = 20_000`（保护尾双上限取严！）**
    - `turnSummaryThresholdTokens = 50_000`
* **保护尾双上限规则（防止单轮直接超上限导致死锁！）**：
  - 从最近已闭合回合往前逐轮累加：仅当同时满足 **“回合数 ≤ `tailTurns`（2 轮）”且“累计 token ≤ `tailMaxTokens`（20,000 token）”** 时纳入保护尾，超出即截断停止；
  - 若最近一轮本身就是超过 20,000 token 的巨型回合，它**不会被强行死锁进保护尾**，允许在下一轮发送前直接折为含自总结的 LOD1！
* **其他无条件保护屏障（绝不自动降模，且作为连续替换断点）**：
  - 当前正在进行中的开放回合 + Fork 子代理首轮 `[From-Agent]` 简报 + `zoomHeat >= 2` 高频回放块 + 异构/宿主 `replace` 节点。
* **抗噪 Token 校准**：三类字符权重（ASCII `0.28` / CJK `0.65` / 符号 `0.45`）+ 扣减图片后的滑动窗口中位数校准（$W=7$，`k ∈ [0.5, 2.0]`），同步输出 `cacheHitRate`、`billedCacheRatio`、`recallRate` 三项遥测。

### 4.2 MVP 默认投影策略（递归逐级升阶，未来无缝扩展多模式公式）
平时 `< HWM` 零动作，前台前缀 100% 冻结吃缓存。仅在 `agent/pre-step` 估算总压 `>= HWM` 时，扫描保护尾之前的非屏障可动作前缀：
1. **Step A（补齐 LOD1，左冻结吃缓存）**：
   - 若存在未折叠的原文回合，直接从后台零件库取出对应**已就绪的 LOD1 积木块**（重活回合自动附挂其 `turn-summary`），将**剩余未折叠的原文段**一次性原子替换为 LOD1（**不动左边已冻结的老 LOD1**，保左前缀缓存！）；
   - **重活回合时间差处理（零竞态）**：
     - 某重活回合自总结**仍在后台生成中** → **暂缓替换该回合，继续正常会话**（不阻塞、绝不在第 2 轮中途插队改 Surface；若中途烤好，静默入库，于第 3 轮 `agent/pre-step` 自然消费）；
     - 仅当总上下文逼近物理防爆红线（`>= 85%` 窗口）且摘要仍未返回时，允许绕过等待先用纯机械 LOD1 应急减压（迟到的自总结仍落盘保留给 `ctx_recall` 与后续 LOD2，绝不二次重拼已冻结卡片）。
   - **防空转直通**：若剩余原文太少，折完后仍无法压回安全线（如 `> 0.90 * HWM`），且已有现成高阶砖可升格，则直接转入 Step B。
2. **Step B（全员同级后批量升阶：`LOD1 → LOD2 → LOD3+`）**：
   - 从最左端连续可升格的 `level = k` 块起步，消费零件库中所有覆盖其合法连续前缀的现成 `level = k + 1` 积木块，经 `commitHigherLodFold` 一次性原子上屏（有多少现成砖就换多少，绝不阻塞等待未烤完的末尾砖）。
3. **未来演进预留**：在 `solver.ts` 保持清晰策略接口，待真实长程会话攒够遥测数据后，再基于精确公式扩展 **缓存命中优先 / 上下文精度优先 / 模型性能优先** 三种预设模式，底层零件库与投影协议零改动。

### 4.3 原子落盘与多会话规则
* 每次 `surfaceOp: replace` 的元数据原子写入 `event.data.source`（`kind: 'ctxlod-lod1' | 'ctxlod-lod2' | ...`、`form: 'notice'`、`summary`、`schemaVersion`、`configHash`、`coveredMinSeq`、`coveredMaxSeq`、`sourceSpans`、`parentFoldSeqs`、`rawTokens`、`cardTokens`、`nodeCount`、`hasTurnSummary?`），提交前走 `nodeCount` 乐观锁与 `activeFolds` 互斥锁。
* **多会话惰性生效**：切换配置不弹窗、不批量扫闲置会话，仅在当前会话下次发送消息进入 `agent/pre-step` 时比对 `configHash` 生效；存量老会话（装插件前已有历史且无本插件标记）永久隔离放行、零写入、隐藏 `ctx_recall`（仅 `enableExpTools: true` 时保留只读实验工具可用）。

---

## 5. 逐级下钻无损降落伞：`ctx_recall`

* 唯一生产工具 `ctx_recall`（入参：`seq` 必填，`offset?`/`limit?`/`grep?`/`include?`）。
* **三重硬钳制**：`MAX_SEQ_EVENTS = 20`（默认 10）、`MAX_PAGE_CHARS = 16_384`、单次 `MAX_IMAGES = 4`，超限准确返回 `truncated: true` 与续读游标（`nextSeq` / `nextOffset`），严禁静默截断；多 seq 首条即超 16KB 时直接返回首条首页。
* **配对与真图**：`tool/call` 窗口化局部配对 `tool/result`（不扫全表），真图经 `attachmentId` 返回真实多模态图像块（`OUTPUT_SCHEMA` 合法声明 `images`）。
* **逐级下钻**：查询历史 `ctxlod-lodN` 卡片 `seq` 时，清晰输出 `[ctxlod-card | level=... | ownership=...]` 头部、保留 grep 头部、递归追踪 `parentFoldSeqs` 归属、正确触发 `onRecalled` 热度归因；同时支持读取关联的侧车 `plugin:ctxlod/turn-summary`（防迟到摘要不可见）。
* **静态 System Prompt 头部**：固定字面量（零动态字段、永久前缀缓存），明确要求涉及精确标识符/约定/视觉细节若当前无逐字依据严禁猜测，优先沿 `<coverage>` 的 `parent_cards` 逐级下钻（`LOD2 → LOD1 → 原文 seq`）。

---

## 6. 干净目录结构

    dsh-ctx-lod/
    ├── SPEC.md                     # 本文档（v2.0 唯一权威口径）
    ├── src/
    │   ├── types.ts                # 统一事件/Span/Brick/Artifact/Source/Config 类型
    │   ├── core/
    │   │   ├── tokens.ts           # 三类字符加权估算
    │   │   ├── spans.ts            # 非单调 surface.nodes 分段 sourceSpans/renderSpans & 因果边界
    │   │   ├── transcript.ts       # 六类全量正文、样板有界剥离、图片去重、skill/developer 锚点
    │   │   ├── tools-anchor.ts     # 去工具名通用字段探测 + PTC 分发支持 + 尾部 flush + supersede
    │   │   ├── lod1.ts             # 确定性 LOD1 积木渲染（支持附挂 turn-summary、转义闭合标签）
    │   │   ├── turn-summary.ts     # 重活回合去重 Markdown 复盘 Prompt、校验与非正文统计
    │   │   ├── lod2.ts             # 递归三通道 LOD2/LOD3+（<directives>/<summary>/<coverage> 含 parent_cards）
    │   │   ├── token-calibrator.ts # 扣图滑动中位数校准 & 三项遥测
    │   │   └── solver.ts           # 绝对封顶 HWM + 双上限保护尾 + 递归升阶求解器 + 时间差门控
    │   └── host/
    │       ├── guard.ts            # compaction-basic auto:false 校验、溢出桥接、老会话隔离、safeAppendLodRecord
    │       ├── prompt.ts           # 静态逐级下钻提示词
    │       ├── recall.ts           # ctx_recall（三重钳制、窗口配对、真图回放、历史卡片与自总结下钻）
    │       ├── commit.ts           # 原子 surfaceOp: replace（LOD1 与高阶 LOD2/3+）
    │       ├── hot-prefix.ts       # 共享边界热前缀重放、request/header 复用、ToolHistory 重建
    │       ├── turn-summarizer.ts  # turn/end 后台零件工厂（每轮 LOD1 落盘 + >50k 趁热自总结异步附挂）
    │       ├── baker.ts            # 固定乐高砖 LOD2/LOD3+ 后台异步烘焙与侧车持久化
    │       ├── orchestrator.ts     # agent/pre-step 前台投影调度、零件库还原、热度与 usage 闭环
    │       ├── exp-turn-summary.ts # 可选只读实验工具（enableExpTools 默认 false）
    │       └── index.ts            # Cordis 插件入口与公开配置注册
    └── test/                       # 纯单测 + 真实 Session 重启/Fork/PTC/时间差全链路测试

---

## 7. 当前代码（`3c53a74`）向 SPEC v2.0 对齐的 5 项精准改造清单

现有仓库 `3c53a74` 已高质量完成 `ctx_recall` 逐级下钻、宿主守卫、核心 LOD1 渲染、递归 LOD2/LOD3+ 烘焙与原子 `commit`（192/192 测试全绿）。对齐本 v2.0 规格**无需推翻重写**，仅需按顺序完成以下 5 项精准改造：

1. **修复绝对高水位封顶 + 双上限保护尾**：
   - 在 `solver.ts` 与配置项中引入 `absoluteHwmTokens`（默认 `250_000`）、`tailTurns`（默认 `2`）、`tailMaxTokens`（默认 `20_000`，双上限取严，防巨型单轮死锁保护尾）、`turnSummaryThresholdTokens`（默认 `50_000`），令 `HWM = min(floor(contextWindow * hwmRatio), absoluteHwmTokens)`。
2. **补齐通用字段筛选与 PTC 工具兼容**：
   - 升级 `tools-anchor.ts` 为两级通用字段白名单探测（零工具名硬编码）；
   - 在非正文 token 统计、操作锚点与只读清单中识别 `tool/ptc-dispatch-start` / `tool/ptc-dispatch`，确保 PTC 模式下工具流完整纳管。
3. **建立真正的后台每轮零件工厂（实现存储与展示彻底解耦）**：
   - 从 `exp-turn-summary.ts` 抽离共享热前缀重放模块 `hot-prefix.ts`；
   - 新增 `turn-summary.ts` 与 `turn-summarizer.ts`：受管会话每次 `turn/end` 立刻生成并经 `safeAppendLodRecord` 落盘 1 块独立 `plugin:ctxlod/lod1-brick`；当该轮 `nonBodyTokens > 50_000` 时立刻发起后台趁热同前缀自总结（定稿去重版 Markdown 提示词），完成后落盘 `plugin:ctxlod/turn-summary` 并附挂到该轮 LOD1 砖；
   - 重启/Fork 时从侧车还原未消费的 LOD1 砖与 `turn-summary`。
4. **打通前台零件库消费与时间差状态机**：
   - `lod1.ts` 支持将就绪的 `turn-summary` 确定性附挂到对应回合的 LOD1 卡片内；
   - `orchestrator.ts` + `solver.ts` 消费后台现成 LOD1 砖与 LOD2/3+ 砖，落实四态时间差规则（就绪即随 LOD1 原子换上 / 在途暂缓替换 / 第 2 轮中途完成静默入库于第 3 轮换上 / `>= 85%` 物理红线机械应急兜底），并支持 `ctx_recall` 查看侧车保存的迟到 `turn-summary`。
5. **全量自检、测试与构建保护**：
   - 补齐每轮落盘、PTC 分发、25 万封顶触发、2 轮/2 万 token 双上限保护尾、去重 Prompt、时间差四分支、重启/Fork 还原与 `deriveMessages()` `sha256` 逐字节一致测试；
   - 严谨自审全部改动（**不调 `agy`/`neon-reviewer`**），确保 `npm.cmd run typecheck`、`npm.cmd run build`、`npm.cmd test` 全部绿灯后提交。