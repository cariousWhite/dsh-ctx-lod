# `dsh-ctx-lod` 终版架构、设计与开发方案（SPEC v3.0 — 唯一权威口径）

> **核心定位**：面向 DSH（DeepSeek Harness `0.3.0-rc.2`）的高精度、高缓存命中、分层独立配额上下文管理插件。
> **核心哲学**：把模型从“不知道自己不知道”转化为**“知道自己不知道，且手握精确坐标随时逐级无损拉回”**。
> **核心类比（UE5 Nanite / HLOD）**：
> - **高模（LOD0）**：DSH 原生 append-only 会话日志（唯一无损真源，以 `seq` 为全系统唯一坐标）。
> - **中模 / 低模 / 更低模（LOD1 / LOD2 / LOD3…）**：插件在后台持续生产并持久化的不可变乐高积木金字塔。
> - **绝对解耦原则**：**后台“造积木、存零件库”与前台“投影给模型看”100% 解耦！** 后台默默造砖不碰前台、不破缓存；前台只在满足该层替换线且处于 `agent/pre-step` 安全静止间隙时，从零件库拿出成品砖原子替换上屏。
> - **100% Append-Only 原则**：历史卡片永远留在 DSH 日志中，永不原地修改或覆盖，支持全链路逐级下钻无损回放。
> - **Clean-Room 原则**：零 SQLite 真源、零入口 `obj:` 改写、零破坏性 GC、零 `app.asar` 路径 hack。

---

## 1. 分层独立配额模型（1/2 衰减 + 5 万封底，不做小窗口缩放）

系统按层级**独立审计每层自身在当前 Surface 中占用的 token 量**（不做混合总上下文审计，不引入小窗口自动缩放逻辑，所有数值均作为显式固定配置项）：

| 层级 | 后台预烤线 $P_k$ | 前台替换线 $M_k$ | 跑道 / 热尾留量 | 数学与缓存特性 |
| :--- | :---: | :---: | :---: | :--- |
| **LOD0（原文层）** | **150,000** | **200,000** | 50,000 | 每消耗 ~15 万原文预烤 1 次；撞 20 万替换后天然留下最近 ~5 万新鲜原文，左边所有 LOD1/LOD2+ 缓存 100% 不受影响 |
| **LOD1（中模层）** | **75,000** | **100,000** | 25,000 | 稳装 6~10 块 LOD1；每聊 ~120 万原文才触发 1 次（频率比 LOD0 慢 ~8 倍） |
| **LOD2（低模层）** | **35,000** | **50,000** | 15,000 | 稳装 4~6 块 LOD2；每聊 ~420 万原文才触发 1 次（频率比 LOD0 慢 ~28 倍） |
| **LOD3、4…（任意 `k ≥ 2`）** | **每层独立 35,000** | **每层独立 50,000** | 15,000 | 完全同构递归，零跨层抢占；聊满 420 万峰值 ≤35 万，聊满 1 亿峰值 ≤45 万 |

* **全局唯一应急底线**：保留 `emergencyCeilingRatio = 0.85`（即 `85% × contextWindow`）作为防爆物理窗口的最后安全熔断（仅在极端突增撞及物理上限且摘要未返回时启用纯机械应急减压）。
* **Surface 队形不变量**：前台视图从左到右永远保持严格单调递减金字塔：`[LODk...] [LOD2...] [LOD1...] [LOD0...]`，每层严格连续、零交错、零抢占。
* **同级最左截断规则（零歧义、零复印机失真）**：
  - 任何 `k ≥ 1` 层（LOD1、LOD2、LOD3…），一旦本层在 Surface 上的累计 token 达到 $P_k$：后台选取**本层最左端（最早）连续同级卡片**，从左向右累加至跨过 $P_k$（且至少包含 2 张卡片，除非单卡极大且别无选择）停刀，烘焙为 1 块全新的不可变 `level = k + 1` 砖存盘；
  - 一旦本层在 Surface 上的累计 token 达到 $M_k$：前台在 `agent/pre-step` 将这批最左端卡片原子替换为已烤好的 `k + 1` 砖，右边自然留下最近 `M_k - P_k` 的热卡片，且更左侧所有 `> k` 层 100% 冻结吃缓存。

---

## 2. 以“轮”为主骨架的时间线完整性 + 单轮中途 `15万 / 20万` 机制

为了**同时**解决“多轮常规对话零成本保原文”与“单轮狂跑几十万 token 中途撑爆”，同时绝不破坏时间线（绝不让 `[模型输出1]` 和 `[用户输入2]` 与砖块位置打架），LOD0 层严格遵循以下两态闭环：

### 2.1 时间线不变量
每一轮对话在逻辑上永远维持严格时序：`[用户输入 T] → [本轮过程区] → [模型输出 T]`，**绝不跨轮吞并正文，绝不与下一轮位置打架**。

### 2.2 常规轮次（单轮运行过程中，LOD0 总量未跨过 $P_0 = 150,000$）
* `turn/end` 结束时，后台立刻为该轮生成并持久化 1 块独立机械 LOD1 积木（`plugin:ctxlod/lod1-brick`）；
* 若该轮自身 `nonBodyTokens > 50,000`（可配置 `turnSummaryThresholdTokens`），立刻在 `turn/end` 后台异步发起 1 次**同前缀趁热自总结**（吃满 99.9% KV Cache），完成后落盘 `plugin:ctxlod/turn-summary` 并附挂进该轮 LOD1 砖；
* 前台此时**不替换**；直到后续多轮累积使 Surface 上 `LOD0` 总量跨过 $M_0 = 200,000$ 时，在 `agent/pre-step` 把最左端累积至 `~150,000` 的**完整闭合轮次**一次性原子替换成它们对应的 LOD1 砖，天然保留右侧最近 ~5 万新鲜原文轮次！

### 2.3 超级单轮（当前回合尚未结束，但在某次 `step/end` 时 Surface 上 `LOD0` 总量已跨过 $P_0 = 150,000$！）
1. **到达 $P_0 = 150,000$（回合中途后台预烤）**：
   * 后台立刻用包含当前 `[用户输入 T]` 在内的完整热前缀（确保 **99.9% 命中热缓存** 且保留任务目标）发起 1 次异步趁热自总结，生成一块**段砖 `Segment_A`** 存盘；
   * **关键区间不变量**：`Segment_A` 的替换范围 `[startSeq .. endSeq]` **必须跳过当前活跃回合的 `[用户输入 T]`**（即 `startSeq` 为 `[用户输入 T]` 之后的第一条步骤节点，`endSeq` 为当前已闭合的 `step/end` 边界），确保替换后 `[用户输入 T]` 永远原样置顶不动！
2. **分支 A：涨到 $M_0 = 200,000$ 时，本轮仍未结束！**
   * 在 **`agent/pre-step`（两步工具之间的官方静止安全间隙，绝不在流式吐字中途）**，直接将 `[startSeq .. seq@15w]` 原子替换为早已烤好的 `Segment_A`；
   * 替换后结构变为：`[用户输入 T] → [Segment_A] → [15万~20万近期步骤]`，`LOD0` 瞬间从 20 万跌回 ~6 万，时间线 100% 干净顺畅；
   * *(若同一轮极长、此后又再次涨到 15 万/20 万，同理在 `Segment_A` 之后生成并替换 `Segment_B`，结构为 `[用户输入 T] → [Segment_A] → [Segment_B] → [新步骤]`，依然 100% 时间线干净！)*
3. **分支 B：在 15 万 ~ 20 万之间（例如 18 万）本轮就结束了（`turn/end`）！**
   * 为了保住**轮的完整性**、绝不把剩余尾段 `[seq@15w + 1 .. 最终回复前]` 遗留到下一轮导致位置打架，在 `turn/end` 立刻收口该尾段：
     - 若剩余尾段 `nonBodyTokens > 50,000`：后台发起一次**增量趁热自总结**（仅复盘 `seq@15w` 之后的新增步骤，不重复前段），拼在 `Segment_A` 之后；
     - 若剩余尾段 `nonBodyTokens <= 50,000`：**0 成本直接用纯机械 LOD1 收口**该尾段，拼在 `Segment_A` 之后；
   * 合成该轮完整的封口 LOD1 砖：`[用户输入 T] → [Segment_A + 尾段收口] → [模型输出 T]`，存入后台零件库；
   * **前台此时依然不替换**（保护刚结束这轮的尾部精度与 99% 缓存，即使在用户发下一句前烤完也不提前换），直到后续对话使 `LOD0` 总量真正撞上 $M_0 = 200,000$ 时，再整轮干净替换上屏！

### 2.4 时间差安全状态机（零竞态、绝不阻塞）
* **铁律**：所有后台异步总结/烘焙回调**只落盘入库（侧车 + 内存零件库），绝不在异步回调里直接修改 Surface**！
* **前台替换唯一入口**：`agent/pre-step`。
  - 撞 $M_k$ 时若目标砖**已就绪** → 毫秒级原子提交 `surfaceOp: replace`；
  - 撞 $M_k$ 时若目标砖**仍在后台烘焙中** → **暂缓替换该段，继续正常会话**（绝不阻塞用户，也不在模型输出中途插队）；等后台烤完入库后，于下一次 `agent/pre-step` 自然替换上屏；
  - 仅当总上下文逼近全局物理防爆红线（`>= 85% contextWindow`）且摘要仍未返回时，才允许用纯机械 LOD1 应急减压（迟到摘要仍落盘保留给 `ctx_recall` 与后续 LOD2，绝不二次重拼已冻结卡片）。

---

## 3. DSH `0.3.0-rc.2` 已验证的底层事实与硬红线

1. **表面替换与读取**：
   * 读取日志：`await session.readEvents(fromSeq?, toSeqExclusive?)`，长度用 `session.seq`（无公开 `.events` 属性，禁用已废弃的 `eventAt`/`snapshotEvents`）。
   * 原子替换：`session.append('user/message', userMessage, { surfaceOp: { op: 'replace', startSeq, endSeq }, sourceEventSeqs })`；`sourceEventSeqs` 必须覆盖全部被遮蔽的当前表面节点。
   * 替换角色沿用 `user/message`（实测 DSH 原生已有 720 处连续 `user/message`）；`source.form = 'notice'` 强制携带 `summary: string`；自定义 `source.kind` 经 TS 声明合并扩展 `MessageSourceMap`。
   * **一生只渲染一次铁律**：成品字节写进 `replace` 事件后永久只读，重启直接由 DSH `deriveMessages()` 原样读回，跨重启逐字节 `sha256` 必须完全一致。
2. **侧车持久化安全通道**：
   * 唯一写入函数：`appendPluginRecord(session, type, data)`（`@deepseek-ai/dsh-session-store` 导出函数，非 `Session.prototype` 方法），统一走 `safeAppendLodRecord()` 封装并强断言 **`ignorable === true`**。
3. **非单调表面、工具配对与 PTC 兼容**：
   * 严禁对跨 `replace` 的表面区间直接跑 `for (seq = startSeq..endSeq)`，必须按 `surface.nodes` 分离 `sourceSpans`（覆盖统计）与 `renderSpans`（渲染顺序），异构 replace 保持不透明。
   * `tool/call` 不在表面节点中；`tool/result` 配对 ID 在 `data.message.toolCallId`（回退 `data.message.source.callId`）；报错以宿主 `isError` 为准。
   * **PTC 内部工具分发**：真实事件结构为 `tool/ptc-dispatch-start`（`rootCallId / parentCallId / subCallId / name / arguments`）与 `tool/ptc-dispatch`（外加 `isError`、`content`），已纳入非正文统计、正文提取（内层 `send_message` 等）与操作锚点。
4. **钩子、用量与静默后台 LLM 调用**：
   * `agent/pre-step` 为唯一合法表面修改点；`turn/end` 与 `step/end` 经 `session/event` 订阅（回调时日志与表面均已提交）。
   * `assistant/message.data.usage` 中 `inputTokens`、`cacheReadTokens`、`cacheWriteTokens` **三者严格不相交**，`billedInput = 三者之和`，`cacheHitRate = cacheRead / (input + cacheRead)`，`billedCacheRatio = cacheRead / billedInput`。
   * 后台静默调用统一走 `ctx.llm.prepareCall -> prepared.stream -> BlockAssembler`（声明 `LlmRequestPurposeMap`），**严禁传 `sessionId`、严禁执行工具调用**；`0.3.0-rc.2` 无 `tool_choice` 序列化字段，热前缀复盘保留原 `tools` 数组与重建的 `ToolHistory` 保 ~99.9% 缓存命中，并在流式组装时拒收任何 `tool-call` 块。
5. **宿主冲突守卫与本机开发红线**：
   * 检测到宿主 `@deepseek-ai/dsh-compaction-basic` 且 `auto !== false` 时 fail-closed 拒绝激活；仅在确认 `auto: false` 时注册单一 `agent/request-error` 溢出兜底桥接。
   * 存量老会话（装插件前已有历史且无本插件标记）永久放行、零写入、隐藏 `ctx_recall`；新会话（非 `resume` 且无已有对话消息）纳管；`enableExpTools` 默认 `false` 且不进入 `configHash`。
   * Windows PowerShell 统一使用 `npm.cmd`；写 YAML 须无 BOM UTF-8；因插件已链接安装到本机 DSH，任何结束或提交前**必须确保 `npm.cmd run build` 成功**，绝不留下残缺 `dist/`。

---

## 4. 各层内容与外壳规格（分层指针化，绝不膨胀）

### 4.1 LOD 1 内容规格（详账层：100% 原文 + 通用字段锚点 + 可选趁热自总结）
* **全量正文与六类身份（绝不截断超长粘贴与外发代理提示词）**：`[User#seq]`、`[Assistant#seq]`（含工具间全部中间过程正文）、`[Subagent#seq name]`、`[From-Agent#seq name]`（有界剥离 ≤400 字符尾样板）、`[To-Subagent#seq name]`、`[To-Agent#seq name]`、`[To-Schedule#seq title]`；剔除周期性提醒，保留 `skill` 与非提醒类 `developer/message` 单行锚点。
* **多模态占位**：`[image seq=N attachmentId="..." mime="..." | omitted; ctx_recall(seq=N)]`，单卡按 `attachmentId` 去重保留最早 `seq`。
* **去工具名硬编码通用字段筛选（实测 88.2% 覆盖）**：大小写不敏感两级探测（意图：`description/desc/purpose/intent/summary/reason/title/label`；标的：`path/file_path/filePath/file/target/url/query/pattern/command/cmd`），永不返回 `undefined`；读写分类优先通用只读动词前缀，其余归写类；顺序累积 + 强制尾部 flush + 同资源合并取最后 `isError` outcome + 多行 ≤240 字符折行不丢项 + 只读去重与 `superseded`。
* **趁热同前缀自总结附挂（定稿去重版 Markdown 提示词，不设字数上限）**：
  - 实测 485k 单轮达成 **99.90% 缓存命中、44.8s、0 违规调工具**；
  - 严格纪律：① 严禁调工具/改代码，只输出中文 Markdown；② 不复述用户原话，也**不复述最终回复正文已详述的内容**，专注藏在工具与推理中的中间细节；③ **去重原则**：同一事实/路径/报错/结论全文只写一次，禁止跨章节重复；④ 严禁缩写或改写精确标识符；
  - 三节结构：`## 一、本轮工作总览与阶段划分` → `## 二、分步骤详细经过`（目标动作、工具对象、遇到的问题、尝试的方案、最终方案与验证、经验教训）→ `## 三、其他必须保留的极重要信息`；
  - 若为分支 B 增量尾段补烤，使用统一主模板的 `hasPrev=true / isTurnEnd=true` 场景，仅复盘前段截止锚点之后的新增步骤，绝不重复前段；
  - 所有自总结共用唯一主模板 `templates/prompts/self-summary.md`，按 `hasPrev` / `isTurnEnd` 两个布尔开关机械拼接四种场景（普通整轮、`Segment_A`、`Segment_B/C…` 中间过渡段、`Tail` 尾段）；
  - `Segment_B/C…` 与 `Tail` 通过确定性锚点块引用前段最后动作与前段摘要断点，且 `plugin:ctxlod/turn-segment` 以稠密日志区间 `[segmentStartSeq..segmentEndSeq]` 记录，后段 `segmentStartSeq = 前段 segmentEndSeq + 1`（`Segment_A` 为 `userSeq + 1`），零空洞、零重叠；
  - 提示词与 LOD1/LOD2+ 卡片格式全部持久化为 `templates/` 下的 UTF-8 文本模板，修改后重启生效，无需重新构建；
  - 确定性包裹在 `<turn-summary seq="start..end">...</turn-summary>` 附挂进对应 LOD1 卡片（转义内部 `</lod1>` 与 `</turn-summary>`，准确计入 `cardTokens`）。

### 4.2 LOD 2 / LOD 3+ 内容规格（三通道 + 常数级轻量指针外壳 ~200~400 token）
* **通道 1 `<directives>`**：逐字保留所有未推翻的硬约定、目标路由（如 `agy-high`）、禁令与参数阈值。
* **通道 2 `<summary>`**：高密度阶段结论与状态变迁（不设硬字数上限，仅保留 85% 压缩有效性安全门防止模型抽风膨胀）。
* **通道 3 `<coverage>`（纯代码确定性拼接，严禁堆积底层数百步机械详账！）**：
  - 体积严格保持 **$O(\text{父卡片数})$ 常数级（~200~400 token）**，绝不把底下 300 个 step 的 `[ops]` 或几十个临时读文件抄进 LOD2+；
  - 仅保留三项极简指针：① 首行 `parent_cards (LOD{k}): seq=A[s1..e1], seq=B[s2..e2]`；② 按 `attachmentId` 去重保留最早 `seq` 的唯一图片列表；③ 精简后的最终核心产出文件 / skill 索引（JSON 同时保留结构化 `parentCards`）。

* **LOD2+ 摘要提示词与烘焙**：统一为中文 Markdown 四节（刚性约定与约束 / 阶段总览与用户诉求 / 分阶段推进脉络 / 未决事项与遗留问题），不再要求 JSON；默认同模型路由复用主会话精确热前缀并截断至最后一张目标卡片（要求目标卡片已进入缓存，原 system/tools/ToolHistory 全保留，严禁传 sessionId 或执行 tool-call），显式独立 summaryProvider/summaryModel 或无 request/header 可重放时自动回退冷启动独立调用。

### 4.3 逐级下钻无损降落伞（`ctx_recall`）
* 唯一生产工具 `ctx_recall`（`seq` + `offset`/`limit`/`grep`/`include`），三重硬钳制（20 事件 / 16KB / 4 真图，绝不静默截断）、窗口化 `tool/call ↔ tool/result` 自动配对、真图 `attachmentId` 回放。
* **逐级下钻**：支持 `LODk → ... → LOD2 → LOD1 → 原始 seq`，历史卡片清晰输出 `[ctxlod-card | level=... | ownership=...]` 头部（grep 模式下同步保留）、递归解析 `parentFoldSeqs` 归属与 `onRecalled` 热度归因（`zoomHeat >= 2` 自动 Pin）。
* **迟到自总结区间包含匹配（修复 `turnKey` 精确匹配缺口）**：在 `recall.ts` 与 `lod2.ts` 中关联侧车 `plugin:ctxlod/turn-summary` 时，按 **“summary 区间覆盖或相交卡片 `coveredMinSeq..coveredMaxSeq` / `sourceSpans`”** 匹配，绝不要求 `turnStartSeq..turnEndSeq` 与 `coveredMinSeq..coveredMaxSeq` 数值完全相等！
* **静态 System Prompt 头部**：固定字面量（零动态字段、永久前缀缓存），引导模型严禁凭记忆猜精确标识符，优先沿 `<coverage>` 的 `parent_cards` 逐级下钻查阅。

---

## 5. 关键默认配置项汇总

    lod0PrebakeTokens: 150_000          # LOD0 原文后台预烤线
    lod0ReplaceTokens: 200_000          # LOD0 原文前台替换线
    lod1PrebakeTokens: 75_000           # LOD1 中模后台预烤线
    lod1ReplaceTokens: 100_000          # LOD1 中模前台替换线
    lod2PlusPrebakeTokens: 35_000       # LOD2 及以上每层独立预烤线（k >= 2 统一）
    lod2PlusReplaceTokens: 50_000       # LOD2 及以上每层独立替换线（k >= 2 统一）
    turnSummaryThresholdTokens: 50_000  # 常规轮次（及分支B尾段）触发趁热自总结的非正文阈值
    emergencyCeilingRatio: 0.85         # 全局物理防爆应急底线（不做小窗口配额缩放）
    enableExpTools: false               # 实验工具默认关闭且不进 configHash

`tailTurns` / `tailMaxTokens` 已废弃并移出配置；最近闭合轮不再额外 Pin，5 万热尾完全由 `M0 - P0` 与前缀截断自然产生。开放轮、Fork 首轮、`[From-Agent]` 轮与 `zoomHeat >= 2` 的保护仍保留。

*(后续如需扩展“缓存命中优先 / 精度优先 / 性能优先”三模式滑块，只需在配置层为上述各层阈值提供预设组，底层工厂、侧车与投影引擎零改动。)*

---

## 6. 当前工作区（`HEAD = 57281e9` + 未提交 v2 改动）收口对齐计划

1. **先修通当前工作区的 6 个失败测试与 `turnKey` 匹配缺口**：
   * 定位 `test/turn-summary.test.ts` 中 4 个 `TurnSummarizer` 超时根因（排查 `hot-prefix.replayBoundary` 与后台 worker 启动路径）；
   * 修复 2 处测试断言错误（PTC 样例 2 条 `ptc-dispatch-start`；`surfaceOp: replace` 使用真实表面节点 seq）；
   * 将 `lod2.ts` 与 `recall.ts` 关联迟到 `turn-summary` 的精确 `turnKey` 匹配改为**区间包含/相交匹配**；清理 `exp-turn-summary.ts` 残留无用导入。
2. **对齐 SPEC v3.0 的分层独立配额与单轮中途 `15万 / 20万` 机制**：
   * `solver.ts` 升级为 **3 组独立层级配额**（`LOD0: 150k/200k`、`LOD1: 75k/100k`、`LOD2+ 每层独立: 35k/50k`，移除小窗口自动缩放，保留 `85%` 全局防爆底线）+ 同级最左凑满 $P_k$ 截断规则（零跨层抢占）；
   * `turn-summarizer.ts` / `orchestrator.ts` 补齐 **单轮中途 `step/end` 跨过 15 万跳过 `[用户输入]` 预烤段砖** → 冲过 20 万在 `agent/pre-step` 替换中段（`[用户输入] → [段砖] → [近期步骤]`） → 15 万~20 万间结束则按尾段非正文是否 `> 50k` 分别以增量自总结或纯机械收口在 `[模型输出]` 前的完整闭环；
   * 核查 `lod2.ts` 的 `<coverage>` 外壳，确保只保留常数级指针（`parent_cards` + 去重图片 + 核心产出文件，绝不堆积底层步骤详账）。
3. **全量验证、安全构建与提交**：
   * 补齐上述全部新规则的单元测试与真实 `Session` 集成测试（含重启/Fork 还原、`deriveMessages()` 逐字节 `sha256` 一致）；
   * 严谨自我代码审查（**不调 `agy` / `neon-reviewer`**）；
   * 跑绿 `npm.cmd run typecheck`、`npm.cmd run build`、`npm.cmd test`（确保链接到桌面端的 `dist/` 完好无损），将 `SPEC.md` 与全部代码一并干净提交。