# `dsh-ctx-lod` 终版架构、设计与开发方案（SPEC v3.0 — 唯一权威口径）

> **核心定位**：面向 DSH（DeepSeek Harness `0.3.0-rc.2` 及后续 `rc4`）的高精度、高缓存命中、分层独立配额上下文管理插件。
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
* **LOD0 原文门槛只量可折原文**：`layerTokens[0]` 只累计 level-0 的 raw-turn（含合成逻辑轮次），排除不可折叠的 `opaque`（系统消息/工具上下文等）。`opaque` 仍计入 `totalTokens` 与应急红线，因此系统提示变长不会提前触发 L0→L1 替换。
* **Surface 队形与透明膜不变量**：正式归档卡仍按层保持从左到右的折叠顺序、零跨层抢占；但可沉降的 `system/message` 与空 `retry` 控制消息可以作为透明膜夹在同层正式卡之间参与合批。它们不计入任何层配额、不成为 `parentFoldSeqs`，真正替换时按下方“俄罗斯方块重力沉降”处理，绝不被当作对话内容交进摘要。
* **同级最左截断规则（零歧义、零复印机失真）**：
  - 任何 `k ≥ 1` 层（LOD1、LOD2、LOD3…），一旦本层在 Surface 上的累计 token 达到 $P_k$：后台按“岛”选取**最左端可合批的同级正式卡**，从左向右累加纯卡片 token 至跨过 $P_k$（至少 2 张，除非单卡极大且别无选择）停刀，烘焙为 1 块全新的不可变 `level = k + 1` 砖存盘。`system/message` 与空 `retry` 控制消息是透明膜，不切断同一岛；真正的非同级/非系统块才是硬路障；
  - 一旦本层在 Surface 上的累计 token 达到 $M_k$：前台在 `agent/pre-step` 将选中岛的最左前缀（含夹在区间内的系统消息，不含硬路障）原子替换为已烤好的 `k + 1` 砖，右边自然留下最近 `M_k - P_k` 的热卡片，且更左侧所有 `> k` 层 100% 冻结吃缓存。
- **优先消费合法已就绪左前缀**：达到 $M_k$ 时，若可用 artifact 精确覆盖某个岛从最左正式卡开始的合法前缀（可跨透明系统/重试膜，父项只含正式卡），且该前缀卡片 token 已达 `0.70 × P_k`（净节省且结构合法），即使它只含 1 张超大卡、右侧后来又新增同级卡，也直接晋升它，绝不因校准系数 $k$ 小幅下漂把已付过费的 L2+ 作废重烤；尚未到 $M_k$ 但有这种 ready 前缀时同样保留它、不发更宽冲突预烤。`0.70` 容差同时锁定已排入/在途/等待缓存的合法最左前缀；仅“新发起”预烤仍必须全层正式 token 跨过完整 $P_k$，不得借容差提前烧模型。
- **硬路障多岛与防死锁兜底**：不能被透明膜吸收的非同级块/外来 `replace` 把正式卡切成多岛。从左向右找岛时跳过自身 `< 0.40 × P_k` 的小碎岛，继续寻找后面能达 $P_k$ 的大岛；被硬路障封死且自身达 `0.70 × P_k` 的大岛也可预烤。若所有岛都不够格、但整层替换压力已达 $M_k$，兜底压最左的至少 2 张卡的小岛并标 `reason: pressure`，确保坏队形不会永久饿死。新预烤永远要求全层正式 token 已达 $P_k$。$k ≥ 2$ 各层同构。
- **俄罗斯方块重力沉降与同类段消消乐**：高阶替换区间若包含透明系统消息，提交分两步且范围始终连续：① 若首张父卡紧邻左侧是 `system/message`，先只替换该左侧系统节点，把左侧旧段与区间内所有系统段按 section 合批（较新同名覆盖旧版、删除替换声明、其余 section 保留并按 order 输出），再原子替换整个父卡区间为高阶卡；② 若左侧是冻结的高阶卡地板，绝不越过它破坏缓存，而是先把区间内系统段合成一条 `SYS_settled`，占用首张父卡槽位插在地板右侧，再把剩余父卡区间替换为高阶卡，形成 `[冻结地板] [SYS_settled] [新卡]`。之后若更高层递归撤掉该地板，`SYS_settled` 自然成为下一替换区间的中间系统膜并继续向左消消乐。空 `retry` 控制消息无正文，可直接作为区间内透明膜被吞并清除。只有结构化增量 `system-prompt`（无 reset/complete）做 section 合并；legacy、reset/complete、非结构化输入安全按顺序拼接原文，替换消息写空 section delta（不 reset），绝不让 DSH 再次注入重复系统提示。缓存回退以最早实际改动位置 `changedStartIndex` 为准：合并头会从头部失效，系统插在地板右侧只从该位置失效、地板及此前前缀保持热缓存。
  - **LOD1 的 `ctxlod-segment` 边界**：`level = 1` 的替换触发压力单独定义为 `正式 ctxlod-lod1 总 token + 当前 Surface 的 ctxlod-segment 总 token`（达到 $M_1$ 即可触发替换已预烤的正式 L1 前缀）；但 $P_1$ 预烤预算、LOD2 候选和 `parentFoldSeqs` **只累计正式 `ctxlod-lod1`**（可跨透明系统/重试膜，按上述岛规则），绝不吸收临时段。`level ≥ 2` 的预烤与替换同样只审计同级正式 `ctxlod-lod{level}`，不使用临时段。

---

## 2. 以“轮”为主骨架的时间线完整性 + 「一轮严格唯一 LOD1」不变量

> **持久不变量（v3.1）**：一轮完整问答无论多大（45 万、100 万 token），最终永远只有且仅有 **1 块正式 LOD1**（`kind: 'ctxlod-lod1'`，按会话严格单调 `L1-1`、`L1-2`、`L1-3`…）。
> 单轮运行中途因超过 15 万/20 万而临时替换上屏的，只是**中途过程减压段 `ctxlod-segment`**：不消耗 `L1-N` 编号（内部标号 `S1-1`、`S1-2`…），也不是独立的 LOD1 层卡片（LOD0 预算审计中与轮内 raw 合成整轮计压；其 token 仅额外计入 LOD1 替换压力，不参与 L1 预烤预算或 L2 父卡片选择）。轮末 `turn/end` 收口后归档时，把该轮 `[User] + 所有 ctxlod-segment + 剩余 raw + [Assistant]` 一次性原子收束为唯一那块正式 `L1-N`（正文按时间顺序：`用户提问 → **本轮工作复盘 · 阶段 1**： → **本轮工作复盘 · 阶段 2**： → **尾段收口**： → 按消息边界交错的 **操作索引** 块 → 助手最终回复`）。

为了**同时**解决“多轮常规对话零成本保原文”与“单轮狂跑几十万 token 中途撑爆”，同时绝不破坏时间线（绝不让 `[模型输出1]` 和 `[用户输入2]` 与砖块位置打架），LOD0 层严格遵循以下两态闭环：

### 2.1 时间线不变量
每一轮对话在逻辑上永远维持严格时序：`[用户输入 T] → [本轮过程区] → [模型输出 T]`，**绝不跨轮吞并正文，绝不与下一轮位置打架**。

### 2.2 常规轮次（轮自身未跨过中转阈值，永不产生中途段）
* `turn/end` 结束时，后台立刻为该轮生成并持久化 1 块独立机械 LOD1 积木（`plugin:ctxlod/lod1-brick`）；
* 若该轮自身 `nonBodyTokens > 80,000`（可配置 `turnSummaryThresholdTokens`），立刻在 `turn/end` 后台异步发起 1 次**同前缀趁热自总结**（吃满 99.9% KV Cache），完成后落盘 `plugin:ctxlod/turn-summary` 并附挂进该轮 LOD1 砖；
* 前台此时**不替换**；直到后续多轮累积使 Surface 上 `LOD0` 总量跨过 $M_0 = 200,000$ 时，在 `agent/pre-step` 把最左端累积至 `~150,000` 的**完整闭合轮次**一次性原子替换成它们对应的 LOD1 砖，天然保留右侧最近 ~5 万新鲜原文轮次！

### 2.3 超级单轮：临时 `ctxlod-segment` 与唯一正式 `LOD1` 最终合一

**A. 只对已闭合历史轮次做整轮正式归档（Rule A）**
* 当**全会话 `LOD0`**（含尚未归档为正式 `LOD1` 的原文与临时段）`>= M0 = 200,000` 时，solver 只在**已经闭合的历史轮次**中做整轮 `L1-N` 替换。
* **逻辑轮次归组**：若某闭合轮次在表面上为 `[User] + [ctxlod-segment…] + [剩余 raw]`，solver 先把它们合成为**一个**逻辑轮次块：`currentTokens` 是整轮 surface 之和，与“该轮唯一完整 LOD1 砖”整体比较；绝不把 `[User]` 拆成孤立碎片去错配整轮砖。
* 已含临时段的闭合轮次，即使整轮砖不能立刻省 token（极小尾段），也允许一次性合并定型为唯一 `L1-N`（完成收束，不遗留散装 segment）。
* 单个确实不可收益（`replacementTokens >= current` 且非临时段轮次）的块只跳过、继续向后评估，**绝不** `stopAll` 截停整条扫描链。
* `commitLod1Fold()` 允许并原子吸收**同一已闭合轮次内部**的 `[User] + ctxlod-segment* + 剩余 raw + [Assistant]`：`sourceEventSeqs` 覆盖该轮当前表面所有节点（含 `[User]` 与所有临时段），`sourceSpans` 精确并集其甲层原始区间；仍严格禁止覆盖/吸收其他已完成轮次的正式 `ctxlod-lod1` / `ctxlod-lod2+`。

**B. 当前开放回合独立核算（Rule B）**
* 必须单独核算**当前开放回合自身、尚未被已上屏 `ctxlod-segment` 覆盖的未折原始区间体积** `openTurnUnfoldedRawTokens`（只统计该轮 `turn/start` 之后、当前 surface 上仍为 raw 的节点；老回合体量绝不借给新轮）。
* 第 1 档（`step/end` 中途预烤）：仅当 `openTurnUnfoldedRawTokens >= P0 (150,000)` **且**待切新段自身原始 token `>= minSegmentRawTokens`（默认 `50,000`）时，才预烤一个新的 `ctxlod-segment`；范围跳过 `[User]`，并以上一段 `segmentEndSeq + 1` 为稠密边界。
* 第 2 档（`agent/pre-step` 上屏）：仅当 `openTurnUnfoldedRawTokens >= M0 (200,000)`（或触及全局 `85% × contextWindow` 物理防爆红线）时，才提交已就绪的 `ctxlod-segment` 上屏减压。
* 效果：自身未超 15 万/20 万的普通轮次（哪怕整个会话因未归档老轮次早已 >20 万）**物理上绝不会被切出微小中途段**。

**C. `turn/end` 收口与唯一正式 LOD1 合成**
* 收口最后一个段之后的剩余尾段：尾段 `nonBodyTokens > turnSummaryThresholdTokens (80,000)` → 增量趁热自总结；`<= 80,000` → 0 成本纯机械收口（随完整机械正文保留）。
* 将本轮所有 `ctxlod-segment` 摘要按时间顺序拼入该轮唯一一份完整 LOD1 砖：`[用户提问] → **本轮工作复盘 · 阶段 1**： → **本轮工作复盘 · 阶段 2**： → **尾段收口**（若有）： → 按时间边界交错的 **操作索引** 块 → [助手最终回复]`。砖记录本身即最终文本（`summaryEmbedded`），`L1-N` 由该轮在会话中的自然 `turn/start` 序（1-based）在诞生时绑定，绝不依赖提交瞬间的最大号。
* 前台此时依然不替换，直到后续 `agent/pre-step` 的全局 LOD0 撞上 M0，才由 `commitLod1Fold()` 把该闭合轮次整轮原子替换为唯一 `L1-N`（`sourceEventSeqs` 含 `[User]` 与全部 `ctxlod-segment` 节点，`sourceSpans` 记录全部甲层原始区间）。
* 旧版 `ctxlod-lod1` + `stage: 'in-turn-segment'` 仅作为旧日志兼容按临时段识别；新产生的临时段一律为 `kind: 'ctxlod-segment'`，无 `cardId`，不消耗 `L1-N` 编号。

### 2.4 时间差安全状态机（零竞态、绝不阻塞）
* **铁律**：所有后台异步总结/烘焙回调**只落盘入库（侧车 + 内存零件库），绝不在异步回调里直接修改 Surface**！
* **前台替换唯一入口**：`agent/pre-step`。
  - **自底向上层间递归结算**：每次 `agent/pre-step` 从 `settleFromLevel(0)` 启动，**初始只捕获 1 次完整快照**（live `session.surface.nodes`、事件、可用 artifact 与实时 `lastCachedNodeSeq`）。本层达到 $P_k$ 即派发 `level → level+1` 预烤（仍走 `<= lastCachedNodeSeq` 热前缀门控），达到 $M_k$ 且目标砖就绪即原子提交本层替换（必要时带两步重力沉降）并按最早改动位置 `changedStartIndex` 准确向左回退缓存边界；**仅当本层确实成功提交了至少 1 次 replace 后才重新捕获快照**并传给下一层；本层无动作则复用同一快照并继续更高层。递归基是 `level > snapshot.maxLevel`，在求解前即返回，绝不为越界层额外抓快照；没有 `MAX_CASCADE_ROUNDS` 补丁，低层无动作也会继续检查更高层。
  - 某层提交异常或快照冲突时保留此前已提交的低层结果，记录告警并安全终止本次递归，绝不阻塞主对话。
  - 撞 $M_k$ 时若目标砖**已就绪** → 毫秒级原子提交 `surfaceOp: replace`；
  - 撞 $M_k$ 时若目标砖**仍在后台烘焙中** → **暂缓替换该段，继续正常会话**（绝不阻塞用户，也不在模型输出中途插队）；等后台烤完入库后，于下一次 `agent/pre-step` 自然替换上屏；
  - 仅当总上下文逼近全局物理防爆红线（`>= 85% contextWindow`）且摘要仍未返回时，才允许用纯机械 LOD1 应急减压（迟到摘要仍落盘保留给 `ctx_recall` 与后续 LOD2，绝不二次重拼已冻结卡片）。
- **重启校准恢复与门控**：稳定的路由校准系数随 `plugin:ctxlod/state` 可选 `calibrationK` 持久化（旧记录缺省字段保持兼容），新进程恢复该系数；在首次收到本进程主请求 `usage`、完成 `observe` 并建立 `lastCachedNodeSeq` 热边界之前，若日志已有历史主请求活动，仅延迟“新发起 L2+ 预烤”的调度，不用默认 `k=1.0` 生成漂移目标；首条 usage 到达后立即唤醒等待缓存边界的既有 baker 任务，下一次 pre-step 用已校准状态正常排程。
- **水平触发的预烤对账（不再靠易漂移的已发集合）**：每个 `agent/pre-step` 的求解结果都重新核对真实状态：有覆盖该前缀的 ready artifact 或 `queued / waiting-cache / baking / cooling-down` 活任务则跳过；否则调用 baker 的同步结构化受理接口。`baker.submit()` 返回 `{accepted,status,key,reason}`；任何未建出可运行任务的拒绝（未受管、参数无效、冷却中等）都必须进入该会话的纯内存任务表为 `status: rejected` 并带精确 `lastError`，后续 pre-step 因真实状态仍缺失会重新对账，绝不会被旧的 `emittedPrebake` 永久拉黑。真实失败仍由既有 `failed` 状态及进程内冷却表达，重启清零。Orchestrator 的 `ArtifactSource` 必须同时暴露 `listBakeTasks`，否则求解器的在途前缀锁会失明。
* **轻量不变量告警（防静默死锁）**：整条 `settleFromLevel(0)` 递归返回**最后一份已提交后的快照**，直接复用它只判定一次，不再额外抓取；若 `lod0Tokens`（只含 raw-turn）`>= M0` 且求解器 `actions.length === 0`，且无在途 pending 摘要/烘焙阻塞（`deferredPendingBricks === 0`、无 pending brick、无新 prebake request），记录结构化 warning `ctxlod:stall-detected`（含 `lod0Tokens`、各块 `range`/`sourceSpans` 与跳过 `reason`）。不得在递归中间层用旧快照提前告警。
* **快照次数硬约束**：无提交动作的普通 `pre-step` 只能读取 1 次完整快照（`captureSettlementSnapshot` / `session.readEvents` 各 1 次）；启动后的纯机械补漏若复用初始 `events` 且无追加，也不得另读日志。

### 2.5 断电 / 强杀自愈铁律
* **隐式闭合法**：同一会话中看到更新的 `turn/start` 时，前一个尚无 `turn/end` 的轮次就算已闭合（`implicitly-closed`），结束边界固定为下一条 `turn/start` 的前一事件 seq。统一的 `indexTurns()` 供自然编号、开放判断和回忆覆盖使用，不依赖循环字段 `data.turn`。
* **发消息前机械补漏**：受管会话在每个 `agent/pre-step` 的 `settleFromLevel(0)` 之前扫描所有已闭合轮；未被正式 `ctxlod-lod*` 覆盖且尚无 `lod1-brick` 的，立刻直接用整轮原文生成并落盘正式编号 `L1-N` 的 mechanical brick（`needsTurnSummary:false`、`not-needed`，零模型调用）。覆盖正常完成漏砖、报错中止轮、断电隐式闭合轮和 Fork 缺砖轮，保证不跳号、不露空。
* **只认同进程活任务**：恢复后的磁盘 `pending` 只是旧进程遗物；开放超级轮的孤儿 `pending` 段直接作废清理，后续 `step/end` 可重建。正常 `completed` 轮的孤儿 `pending` 摘要可重新入队（仍受热缓存门控）；断电/报错残轮不重跑摘要，由机械 L1 兜底。
* **失败自动放行与重启重试**：摘要重试耗尽后内存与落盘状态都为 `failed`，solver 立即消费纯机械 L1，不等待失败任务；新进程启动时，正常 completed 轮的持久 `failed` 摘要获得一次新的重试预算（冷却/退避均只在内存，重启清零）。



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
   * **PTC 内部工具分发**：真实事件结构为 `tool/ptc-dispatch-start`（`rootCallId / parentCallId / subCallId / name / arguments`）与 `tool/ptc-dispatch`（外加 `isError`、`content`）。它们是日志级执行轨迹，不进入 `deriveMessages()`；其输出已包含在外层 `run_code` 的 `tool/result` 中，故仍用于正文提取（内层 `send_message` 等）与操作锚点，但**不再计入 `nonBodyTokens`**。该指标只统计模型可见的 `reasoning` + 外层 `tool/call` + 外层 `tool/result`（另含子代理往返），避免双重计费。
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

### 4.1 LOD 1 归档（纯原生 Markdown，100% 原文 + 内联媒体 + 操作索引）
* **外壳零 XML/零 JSON**：不再输出 `<lod1>`、`<turn-summary>`、`<images>`、`<manifest>`、`<ops>`、`nodes` 计数、满屏 `#seq` 或重复“勿重复执行”文案；卡片为干净 Markdown，以 `---` 收尾。
  - 常规回合头两行固定为 `LOD1级归档，id：L1-n` 与 `原始步骤seq范围：a-b`；
  - 单轮中途临时段 `ctxlod-segment` 第一行为 `LOD1级阶段归档，id：S1-1（不含开头用户提问）`，第二行同上；其 `source.kind` 为 `ctxlod-segment`，无 `cardId`，`segmentId` 仅作内部标号，不消耗 `L1-N`。
* **全量正文与自然角色标签（绝不截断超长粘贴与外发代理提示词）**：使用 `**用户**：`、`**助手回复**：`、`**子代理 (name)**：`、`**父代理 (name)**：`、`**发往子代理 (name)**：`、`**发往代理 (name)**：`、`**定时任务 (title)**：`、`**上下文 (kind)**：`；周期提醒剔除，非提醒类上下文保留锚点。
* **可选趁热自总结**：常规回合标题固定 `**本轮工作复盘**：`，直接展开 Markdown，放在本轮用户提问与助手回复之间。自总结模板要求按阶段和结果聚合、显著压缩：只保留关键目标、实质改动、踩坑/失败、最终结论、未决项与精确标识符，禁止把零碎只读查询、重复探测和常规文件读取逐条写成流水账；不设硬字符截断帽。中途临时段就绪后用阶段复盘正文替换机械正文；`turn/end` 最终合一时，把该轮所有阶段摘要按序写成 `**本轮工作复盘 · 阶段 1**：`、`**本轮工作复盘 · 阶段 2**：`…（尾段 `**尾段收口**：`），置于第一个按时间位置输出的操作索引块之前。
* **媒体短编号与内联**：会话内按首次出现顺序分配 `M-1`、`M-2`…（`attachmentId` 去重保留最早 `seq` 与编号）；正文中的图片内联写为 `（附图片 [M-1]）`，工具有结果图片在索引中以 `- 媒体：[M-1]（image/png）` 标注。
* **操作索引**：不再是全文末尾唯一块；`buildTranscript` 在每次遇到新的人类/助手顶层标签前，把当前累计的锚点作为独立 `**操作索引**：` 块接到时间线中，因此“用户1 → 操作 → 用户2 → 操作 → 最终回复”的顺序可直接读出。`- 动作：` 保留通用字段筛选（意图：`description/desc/purpose/intent/summary/reason/title/label`；标的：`path/file_path/filePath/file/target/url/query/pattern/command/cmd`），同资源合并取最后 outcome 并累计失败次数，单行 ≤240 字符；同一 flush 段内相同签名可跨空档聚合。`- 已读：` 仅列只读去重；只读 `read`、`grep`、`ctx_recall` 等绝不进入 `动作`。描述以 List/Inspect/Check/Scan/Filter/Find/Read/View/Search（或中文 检查/查看/列出/扫描/统计）开头的 `run_code`，仅当其所有嵌套 PTC 子调用均为只读时，合并为一条带“N 次只读子调用”的 `已读`。每轮最多 20 条不同动作原文，超出以 `- 其余 N 条常规查询已省略` 明示。`skill`/非提醒类 `developer` 锚点及工具失败仍保留。
* **递归引用安全**：渲染正文前，以本回合首个源事件为界，只用严格更早的既有 `lod1-brick`、正式 `ctxlod-lod*` 与 `turn-summary` 构筑精确匹配库；长度 ≥800 字符的逐字粘贴整段替换为极简引用占位（包含范围与 `ctx_recall` 定位）。不做模糊相似替换，普通正文与外部文档原文保留。任何消息正文中形如 `LOD\d+级(阶段)?归档，id：` 或独立 `---` 的行在行首加 `> ` 引用前缀，保证顶层归档卡头唯一；`<lodN>` 标签仍按原规则转义。

### 4.2 LOD 2 / LOD 3+ 归档（纯 Markdown 分节 + 结构化元数据）
* **纯原生 Markdown 外壳**：第一行 `LOD{k}级归档，id：L{k}-n`；第二行动态列出直接下级直到 LOD1 的短编号范围与原始步骤范围（例如 `下级LOD2范围：L2-1 - L2-3，下级LOD1范围：L1-1 - L1-10，原始步骤seq范围：100-300`）；正文以本卡最后一张直接父卡的 cardId 为时间锚点，呈现 `### 阶段约定与约束（截至 <lastParentId>；如后续归档有更新，以后续为准）`（无持久约定时省略）、`### 阶段总览与用户诉求`、`### 分阶段推进脉络`（阶段用主题里程碑 `#### 阶段 X：<主题名称>`）、`### 阶段未决事项（截至 <lastParentId>）`（仅“无”时省略该节）；仅当有媒体/文件/技能时追加 `### 归档索引`（`- 媒体：[M-1]（image/png）`、`- 关键文件：...`、`- 技能：...`）；以 `---` 收尾。不再输出 `<directives>/<summary>/<coverage>`、`parent_cards` 或 JSON 覆盖块。解析器同时容忍 `##` / `###` 标题、新旧约定/未决节别名及其 `（截至 ...）` 后缀、H4 阶段子标题、无害 Markdown 加粗与编号前缀、全半角标点差异，允许整个省略未决节；三个核心叙事/约定节仍必须存在且非空，`<coverage>` 与模型自写归档索引仍严格禁止，插件壳噪声过滤与 85% 压缩门控不变。结构化 `data.source.summary` 继续保存不含时间锚点的规范 H3 正文，供 LOD2→LOD3+ 递归与旧卡读取兼容。`关键文件` 元数据统一为 `/` 分隔的工作区相对路径，过滤 `tmp-`/`temp-`、`.tmp`/`.bak` 与临时目录文件，并在 12 条上限前按 `src/` 生产源码 → 核心文档/模板/配置 → `test/` → 其他分桶稳定排序。
* **结构化数据全沉入 `event.data.source`**：正式卡用 `ctxlod-lodN` + `cardId`；临时段用 `ctxlod-segment` + `segmentId`（无 `cardId`，不占 LOD1 配额层级）。两者都带 `level`、`sourceSpans`、`coveredMinSeq/MaxSeq`、`mediaRefs`、`skills`、`files`；LOD2+ 额外持久化 `parentFoldSeqs`、`childCardIds`、`descendantRanges`、`directives` 与 `summary`。代码递归、覆盖合并和预热截断全部直接读取这些字段，绝不正则解析卡片 Markdown 正文。
* **全层级正式编号诞生即定**：`L1-N` 的 N 是会话追加日志中第 N 个 `turn/start` 的 1-based 自然序号，与 `data.turn` 标签无关。普通轮、超级轮、报错轮、隐式闭合轮和 Fork 缺砖轮的 `lod1-brick` 在创建时就把 `cardId: L1-N` 与正文首行写成正式号，不再写 `id：未分配`；提交 `commitLod1Fold` 时若首行已正确则原样冻结，不重写正文、不按提交顺序重排。旧日志中无号或带历史提交序号的砖，读取/召回/提交时按所属自然轮次派生 `L1-N` 兼容（已冻结旧正式卡不改写）。同批按降序提交时，即使右侧先成功、左侧失败，重试仍按自然轮次号落位，不可能把左卡跳号或倒序。**迁移撞号防线**：分配器收集所有正式 `ctxlod-lod1` 卡（按 `sourceSpans` 归属轮次）与已有 `lod1-brick` 侧车（含刚追加的补漏记录，按 `turnStartSeq` 归属）的占用号；新轮自然号未被其他轮占用时保持自然号，同轮已有持久化合法 id 时优先复用，若自然号已被其他轮占用则复用本轮无冲突 id 或顺延为 `max(其他轮占用) + 1`，保证同一 ID 不跨轮重复且重复解析稳定。历史日志若已存在双 `L1-N`，`ctx_recall(id)` 优先返回当前正式上屏那张（而不是碰巧日志顺序在前的一张）；`list=true` 按集合处理历史重复项，不因键覆盖崩溃或丢失可发现性。
* **LOD2/LOD3+ 预烤即定号**：`Lod2Baker` 接受 artifact 时以“已提交/上屏同层正式卡 + 已恢复 artifact 侧车 + 内存 artifact”的并集最大号 + 1 分配 `L{k}`，同一时刻同层只排一块前缀预烤；render 出的正文首行、记录和 `artifact.cardId` 一致，提交只消费冻结文本。`mediaId` 仍由追加日志确定性排序。
* **LOD2+ 摘要提示词与烘焙**：统一中文 Markdown 四节，严格输出纪律改为屏蔽新旧 Markdown 头/`操作索引`/`**本轮工作复盘**：`/`### 归档索引`；约定只保留跨轮长期约束，明确排除已完成的一次性任务指令和临时信息；阶段脉络按跨轮主题聚合为 1～2 个 H4 里程碑并省略无长期复用价值的微观调试细节，不设硬性字数上限。热前缀截断精确引用 `firstTargetCardId`…`lastTargetCardId`，原四节结构与 85% 压缩有效性门保持不变。

### 4.3 短编号下钻 / 媒体直达 / 关键词搜索（`ctx_recall`）
* **零全局 System Prompt 注入**：`index.ts` 不再注册任何 `ctx.systemPrompt.section()`；未折叠会话与原生 DSH 完全一致，零干扰、零降智。全部查阅指南仅保留在 `ctx_recall` 的中性 `description`（仅当上下文出现归档且确需核对时按需使用）。
* **参数与互斥**：`id` / `query` / `seq` / `turn` / `list: true` 按说明组合，不能与互斥选择器混用；支持同级递增的归档区间轻量预览（`id: "L1-1..L1-3"` 或 `"L2-1..L2-3"`，最多 10 张，字符 `offset` 分页）；`id` 大小写不敏感（`L1-3`、`L2-1`、`L3-1`、`M-1`；旧 `brick:<turnStartSeq>-<turnEndSeq>`、`turn:<n>` 仅作别名兼容）；`query` 为大小写不敏感字面子串（≤64 字符）；`seq` 保留单点/区间/列表；`offset`/`limit`/`grep`/`include` 及三重硬钳制（20 事件 / 16KB / 4 真图，绝不静默截断）。
* **结构化筛选**：可选 `file`（路径子串，归一化 `\\`、重复 `/` 并大小写不敏感）、`tool`（顶层工具名与 PTC 嵌套 `tool/ptc-dispatch*`）与 `errorsOnly`（宿主 `isError: true` 或明确非零退出/异常记录）可单独、互相组合或与 `query`/`id` 范围组合；`list`、`seq`、`turn` 与这些筛选互斥。筛选复用统一的事件检索/去回声规则与分页硬钳制。
* **主题速览、压缩收益与成本账单**：`list: true` 的每条归档/后台砖附约 60 字符确定性 `topic` 与最多 3 个 `topFiles`；顶层 `compression` 仅按同一口径统计当前表面仍在屏的正式归档（`committed && onScreen`）：`archivedRawTokens` 为其原始 token 合计，`surfaceCardTokens` 为其冻结卡 token 合计，二者计算压缩比；已被高阶卡吸收的历史父卡与未上屏后台砖不重复计入。`usageLedger` 以纯内存快照汇总 `turn-summary` / `segment-summary` / `lod2+` 的调用成功失败、输入/缓存读/缓存写/输出 token 及热前缀命中/冷回退次数（仅热前缀不可用时的冷路径计为冷回退，显式独立摘要路由不计）。结构化 `archives` 仅返回当前字符预算页，零额外会话日志写盘。
* **后台任务实时状态透视**：`ctx_recall({ list: true })` 的输出末尾与可选 `bakeTasks` 字段展示纯内存实时后台任务快照，覆盖 L2+ 烘焙（`kind: lod2`）与重活 `turn-summary` / `turn-segment`；每项包含目标 `parentCardIds`、`status`（`queued` / `waiting-cache` / `baking` / `cooling-down` / `failed` / `rejected`）、`elapsedMs`、`attempts` 与可选 `lastError`。状态由 worker 生命周期直接维护，成功/销毁清理失败态，最终失败与拒绝保留可查；只读快照零额外日志写入，受 16KB 页上限约束，`RECALL_OUTPUT_SCHEMA` 同步可选 `bakeTasks` 数组。另附可选纯内存 `diagnostics`：`calibrated`、`calibrationK`、`lastCachedNodeSeq`、`restartGateActive`/原因、各层校准 `layerTokens`（数组）与最近一次 `lastPrebakeDispatch`（triggerSeq、key、accepted/rejected/skipped、admission、原因）。这些字段只用于可观测性，不写会话日志；工具描述保留“上下文未出现归档时无需调用”的克制约束。
* **统一正式 ID 盘点与取回**：`ctx_recall({ list: true })` 同时列出已上屏归档、未提交的 `L1-N` 后台砖与尚未上屏的 `L2-N`/`L3-N+` 预烤 artifact，统一用正式编号（`committed` / `onScreen` 标出状态，附覆盖范围、所属回合与实时 `summaryStatus`）；后台砖的真实状态用最新 `turn-summary` 的 `buildLod1BrickView` 推导，不得照读 brick 创建时固化的 `pending`。已被正式卡覆盖或已不留在表面的 artifact 不再列后台。`ctx_recall({ id: "L1-4" })`：已上屏走原 raw 下钻；只有后台砖时直接返回其完整有效 LOD1（ready 摘要合并，pending 返回机械砖并标注）。`ctx_recall({ id: "L2-1" })`：已上屏走原下级下钻；只有后台 artifact 时返回它的冻结全文；`offset` 字符分页。`turn:N` / `brick:...` 仍可静默定位后台 L1，但列表主编号必须是正式号。语法合法但三处都查无此卡返回结构化 `code: not_found`。`ctx_recall` 描述首句的克制约束——“上下文未出现归档时无需调用”——必须保留。
* **LOD1 操作交错显示**：正式/后台砖的正文中，操作索引出现在每次用户/助手顶层消息边界之前，而非统一堆在末尾；中途第二个用户提问的呈现为 `用户1 → 操作块 → 用户2 → 操作块 → 助手最终回复`。
* **归档逐级下钻**：`id="L3-1"` 按 `parentFoldSeqs` 直接读取并返回所有直接下级 LOD2 卡片；`id="L2-1"` 同理返回直接下级 LOD1 卡片（16KB 分页，支持 `offset`/`limit`）；`id="L1-3"` 读取其 `sourceSpans` 覆盖的原始日志事件（工具配对、真图、20 条/16KB/4 图分页与 `nextSeq` 续读），关联迟到 `turn-summary` 时附带提示。所有模式向 `onRecalled` 上报 `sourceSpans` 更新 `zoomHeat`。
* **媒体直达**：`id="M-1"` 从历史事件与卡片 `mediaRefs` 定位最早来源 `seq`/`attachmentId`，直接返回真实多模态 `{ type: 'image', attachment }` 块与简要来源头。
* **关键词检索**：仅 `query` 扫描会话日志（默认正文/工具调用/结果/图片占位，不含 reasoning，除非显式 `include`）；默认排除 `system/message`（工具表说明）、`request/header`、整个历史 `ctx_recall` 调用树（含外层 `run_code` 的调用与结果回声）；`id + query` 只扫描指定正式归档或后台砖的 `sourceSpans` 覆盖范围。同一 `seq` 只保留最优 1 条命中；排序优先级为 用户正文 → 正式归档 → 助手正文 → 有效工具结果 → `developer` → `tool/call`。每条命中给出 `seq`、事件类型、所属归档 `cardId`（若已折叠）与约 300 字符上下文窗口；受 `limit` 最多 20 条与 16KB 页上限，`offset` 为排序去重后命中数、`nextOffset` 续页。
* **精确原文回读**：`seq` 模式保留区间/列表、单 `seq` `grep`/`offset`、窗口化 `tool/call ↔ tool/result` 配对、真图水合、历史卡片识别（同时兼容旧格式与缺少 `cardId` 的旧 `data.source`）与迟到自总结区间包含/相交匹配。`readFoldCoverage` 与 `ctx_recall` 同样识别 `ctxlod-segment`（`level: 'lod1'`、`stage: 'in-turn-segment'`）：其 `sourceSpans` 覆盖的原始事件仍标记为该临时段折叠，超级单轮中途查阅原文不失灵。
* **折叠上屏展示（用户可见）**：LOD1、interim `ctxlod-segment` 与 LOD2+ 仅在正式 `surfaceOp: replace` 写入时生成 `form: 'notice'` 的中文 `source.summary` 一行收据：正式编号、覆盖范围、压缩前后 token 与压缩比、是否含趁热自总结、重力合并状态。DSH `0.3.0-rc.2` 把替换副本保留为仅模型可见的 surface，不将其渲染成普通注入的 `notice` 行；因此 `client.js` 另经公开的 `uiConversation.events.register` 注册只读 `ctxlod-fold-receipt` conversation definition，并只在 `conversation.chat.node` 的该 keyed 槽位渲染一条始终可见的用户收据卡。卡片标题固定为 `LOD N 上下文归档`（阶层次号来自持久来源，是 LOD2+ 即写 `LOD 2 上下文归档`），正文保留收据摘要，并附“仅界面提示 · 不进入模型上下文”说明。投影只匹配 `user/message`、`surfaceOp.op === 'replace'` 且来源为 `ctxlod-lodN` 或 `ctxlod-segment` 的持久事件，固定置于可折叠流程之外；后台预烤侧车、append 消息和其他插件的替换均不匹配。UI 不改写事件、不追加日志、不发请求，也不改原生 Markdown 卡片正文、`deriveMessages()` 或前缀缓存边界；其状态全部从已有替换事件的只读元数据确定性派生，故重启可重建。LOD2+ 原模型摘要另存可选 `modelSummary`。用户收据另注册无 target 的 `ctxlod-fold-turn-index` 状态投影，累计 `turn/start` / `turn/end` 的真实边界。每个边界都以 `role: 'start'` 注册，使长会话分页窗口首条是 `turn/end` 时也能从该边界启动索引；后续同 id 的 start-role 匹配由 DSH 作为更新处理，向上 `prepend` 出更早边界时则从最早边界重放并校正 `startSeq`。用户收据 `start` 通过公开 `ConversationContextReader.previous(kind)` 查覆盖轮，已闭合且在提交前已结束时锚到 `turn/end + 0.2`（排在 DSH `turn-tail` 的 `+0.1` 之后、下一轮之前），开放轮或轮内阶段卡回退到覆盖范围末端。依赖 revision 会在轮闭合时触发重算，收据统一采用 `location: { kind: 'session' }`，不会因延迟提交被归为后续轮的成员或导航锚点。收据 Context 的 id 用 16 位定宽提交 seq 编码，使同一 `anchorSeq` 的父卡按提交先后稳定排在子卡之后，避免 DSH 末级 key 字典序在跨位数时反转；持久事件自身的 `seq`、payload 与模型投影位置不变。
* **右侧 LOD 占用（rc4 用户可见账本）**：Host 向 `sessionProjections` 注册只读展示投影 `ctxlodLayers`（`stateVersion: 2`，`wire.view` 经 Zod 校验，`wire.summary: false` 避免会话列表摘要批量携带卡片/分段数组），纯同步折叠当前表面。显示估算只在这份只读投影内对齐 `dsh-context` 的官方口径：`system/message` 使用共享头部的去空白字符估算（空/纯空白系统消息为 0），`user/message` / `assistant/message` / `developer/message` / `tool/result` 使用逐内容块（文本、reasoning、tool-call、图片网格）估算，`request/header.tools` 使用工具定义 JSON 估算；求解器、预烤、摘要与 `plugin:ctxlod/state` 校准系数逻辑保持不变，不因此改写任何决策 token。投影按上下文真实顺序维护节点，`append` / `replace` 精确更新当前表面（replace 端点按当前表面索引定位，允许延迟提交产生 `startSeq > endSeq` 的合法非单调区间），不统计后台侧车、artifact 或已下屏历史。视图保留 `layers`、`systemTokens` / `developerTokens` / `toolsTokens` 及节省汇总字段，同时发布带 `meter: 'prompt' | 'raw' | 'lod'` 的 `meterSegments`：相邻系统提示与工具定义合并为 `prompt`，相邻未压缩对话/开发者内容合并为 `raw`，相邻同层归档卡合并为对应 `lod` 层块；内容保持在真实模型位置，不按用户/助手/工具等内容类型重排。不同层的蓝 / 橙 / 紫 / 青 / 琥珀色板自动按层级取色，LOD3 无需改代码即使用紫色；LOD1–LOD5 之后按同一色板循环。Client 仅在 rc4 的 `conversation.session.panel.section` 注册 `ctxlod-context` / `LOD 上下文` 右侧分区；底部 `conversation.composer.dock` 不增项。Client 读取标准 `contextPressure` 作为标题总量与窗口锚点（优先 `projectedTokens`，其次 `pressureTokens`，缺失时退回本地账本），只按 `ctxlodLayers.meterSegments` 自身权重等比例缩放并以最大余数法补齐到锚点；**不再使用 `contextBreakdown` 的 system/tools/messages 桶重新配权**，因为宿主对没有原生 compaction shadow-price claim 的插件 replace 按零增量折叠，其 message 桶会在长会话持续累计，若借它会令系统提示占比坍塌。不会改写宿主投影或我们的求解器校准值。面板顶部采用 `万 / 千` 中文单位（上下文窗口恰为百万级时简写 `1m`），右侧显示相对窗口的估算占用率；下方整条计量条代表**已用上下文**并始终占满，段宽 = 该段调和后 token / 已用总量，颜色采用 `dsh-context` 同系的高饱和主题色（系统提示 indigo、原文 green、LOD1 blue、LOD2 orange、更高层循环）。条下以紧凑图例按上下文顺序汇总 `系统提示词 / 原文 / LOD1 / LOD2…` 的约 token 与占已用比例；悬停或键盘聚焦色段/图例时高亮对应组、其余变淡，浮动提示显示段名、约 token、占已用上下文比例及（有窗口时）占窗口比例，系统提示提示补充“含工具定义与 Developer 指令”。公开配置 `lodMeterHeightPx`（8–48 的整数，默认 16）仅在 `client.js` 的配置页控制轨道高度，经现有 `configForms` 快照即时作用于右侧面板且不进入 `computeConfigHash`；`configForms` 通过可选 `ctx.inject(['configForms'], ...)` 响应延迟到达/离开，快照读取无副作用、卸载先清真实服务不再回填，其余阈值与路由仍按既有约定在插件重新加载后生效。不再列每层卡片清单，不再展示节省/等效成本长文案，也不提供底部弹层。所有数字均为展示估算，不代表账单金额或校准后的求解器配额；该账本只读内存、不写会话日志，也不改模型卡片正文、`surface.summary`、`deriveMessages()` 或前缀缓存边界；旧版没有 `sessionProjections` 时静默不发布，旧投影缺 `meter` 或数据非法（含 `meter: 'lod'` 且 `layer < 1`）时 Client 安全隐藏。

---

## 5. 关键默认配置项汇总

    lod0PrebakeTokens: 150_000          # LOD0 原文后台预烤线
    lod0ReplaceTokens: 200_000          # LOD0 原文前台替换线
    lod1PrebakeTokens: 75_000           # LOD1 中模后台预烤线（仅正式 ctxlod-lod1）
    lod1ReplaceTokens: 100_000          # LOD1 中模前台替换线（正式 L1 + 当前表面 ctxlod-segment 计压）
    lod2PlusPrebakeTokens: 35_000       # LOD2 及以上每层独立预烤线（k >= 2 统一）
    lod2PlusReplaceTokens: 50_000       # LOD2 及以上每层独立替换线（k >= 2 统一）
    turnSummaryThresholdTokens: 80_000  # 常规轮次（及超级轮尾段）触发趁热自总结的非正文阈值（严格大于）
    minSegmentRawTokens: 50_000          # TurnSummarizerOptions：待切新临时段原始 token 下限（默认 50k）
    emergencyCeilingRatio: 0.85         # 全局物理防爆应急底线（不做小窗口配额缩放）
    enableExpTools: false               # 实验工具默认关闭且不进 configHash
    lodMeterHeightPx: 16                # 右侧 LOD 计量条高度（8–48 的整数；仅展示，不进 configHash）

`tailTurns` / `tailMaxTokens` 已废弃并移出配置；最近闭合轮不再额外 Pin，5 万热尾完全由 `M0 - P0` 与前缀截断自然产生。开放轮、`[From-Agent]` 轮与 `zoomHeat >= 2` 的保护仍保留。Fork 首轮的永久保护仅限 `delegationDepth > 0` 的真正委托子代理；普通桌面人类 Fork（`isSeeded: true` 且 `delegationDepth === 0`）的首个自有轮正常参与折页。

插件中文展示元数据由 `package.json` 的 `exports`/`files` 暴露的 `locale/zh.json` 与 `locale/en.json` 提供；`src/config.ts` 导出覆盖全部 13 个公开配置项的原生 Schemastery `Config`，`client.js` 在受支持的 `plugins.bundle.config` 槽位注册分组可视化表单（核心配额与模型组、高级与实验开关组），保存前执行与宿主入口一致的 `prebake <= replace`、成对摘要路由及数值范围校验。配置保存不改变插件包标识、既有字段兼容性与 `computeConfigHash` 语义。

`src/host/context-ledger.ts` 另提供 rc4 的 `ctxlodLayers` 只读会话投影；Host 在可选 `sessionProjections` 服务出现时等待注册，并把返回句柄的释放绑定到该注入子作用域，服务单独重载时不会遗留旧注册；旧宿主无该服务时不影响既有能力。`client.js` 仅在 `conversation.session.panel.section` 注册的右侧 `LOD 上下文` 分区消费这一投影；不复用或替换第三方 `dsh-context`，也不在底部追加状态胶囊。投影缺失、非法或零数据时安全隐藏。

### 5.1 Fork 零重烤侧车继承与在途共享

* seeded Fork 准备时只读发现祖先（优先 `header.parentSession`，普通 Fork 缺省时按继承前缀字节匹配 live peers，必要时经官方持久化只读 handle 回退）；只复制覆盖终点严格 `< inheritedEventCount` 的合法 `lod1-brick` / `turn-summary` / `turn-segment` / `artifact` 侧车，绝不复制触及或越过切点的未来记录。复制走 `safeAppendLodRecord`（`ignorable: true`）写入子日志，重复 prepare 幂等。
* 切点前已完成的砖和摘要毫秒级继承，零 LLM；仍在途的父级单轮摘要/阶段段摘要/更高层烘焙由进程内 Single-Flight 表按父任务键订阅同一 Promise，完成后把摘要或不可变 artifact 侧车镜像写入子会话，不发起第二次调用。父任务失败/取消时清理等待标记，子侧按既有失败语义降级。

*(后续如需扩展“缓存命中优先 / 精度优先 / 性能优先”三模式滑块，只需在配置层为上述各层阈值提供预设组，底层工厂、侧车与投影引擎零改动。)*

---

## 6. 当前架构状态摘要

* **分层折叠与配额**：LOD0（按闭合轮）、LOD1（正式卡前缀）与各层 LOD2+ 使用独立配额；`prebake <= replace` 由配置入口与 solver 双重校验。正式层以同级最左连续前缀为候选，保留已付成本 artifact 的容差晋升，并避免已有 active 预烤被重复派单；interim 段砖仅计入 LOD1 替换压力，不充当高阶父卡。
* **单轮与超级轮**：`TurnSummarizer` 为每个受管轮次落盘确定性 LOD1 机械砖；真实人类提问识别与 Orchestrator 的校准计价器贯穿 `P0` 路由。超级轮在事件链内只同步落盘并排队，尾段等待/摘要作为可取消、可重试、可在 `listTasks()` 观察的后台任务运行；关闭完成后合并为唯一正式 `L1-N` 砖与摘要侧车。
* **原子性与投影安全**：LOD1/高阶替换使用宿主快照校验与原子批提交；重力系统合并保留组外 `retired` 退场语义，并拒绝以旧 section 覆盖日志中更晚的投影状态，模型可见内容与宿主 section 投影抑制解耦。热前缀 L2 烘焙按最新完整日志快照重放（含左侧更晚替换与最新 request/header）、再按当前表面最右目标父卡截断，缓存等待使用表面顺序而非日志 seq 大小；每次折叠提交后都会唤醒缓存等待者以清理已失效父卡任务。
* **来源与持久化**：LOD1、高阶 artifact、摘要和段砖均为可重放侧车；来源跨度、冻结表面卡 token 与覆盖上界分别校验，半轮切片不会误用整轮砖。路径规范保留 UNC、磁盘根与 `/` 根，侧车恢复透传会话 cwd，Windows 路径大小写不敏感去重。
* **Fork 与召回**：Fork 继承以完整覆盖终点严格早于切点为条件，过滤未来父卡引用；在途任务通过 live parent job 共享，历史发现先做首尾锚点抽检。`ctx_recall` 统一使用正式归档 id、按当前表面计算 `onScreen`，并支持准确分页、截断标记与可恢复原文；v1.1 增补 `file`/`tool`/`errorsOnly` 筛选、列表主题/关键文件速览、纯内存压缩收益与后台成本账单及同级 ID 区间批量预览。
* **用户可见统计**：正式折叠收据在聊天流中常驻显示，标题写明 `LOD N 上下文归档`，按覆盖轮次的上下文位置排序，不按异步完成先后；rc4 右侧 `LOD 上下文` 分区以“已用上下文占满”的模型顺序交互计量条展示 `系统提示词 / 原文 / LOD1 / LOD2…`，悬停/聚焦显示段身份与双分母占比，顶部使用中文数量单位和窗口占用率；底部不再新增胶囊，面板不再展示卡片清单或节省长文案。显示估算只读对齐 `dsh-context` 口径，核心校准与求解逻辑不变；账本独立于宿主原生 `contextBreakdown`，也不修改第三方 `dsh-context` 包。
* **质量状态**：初轮 P0/P1/P2 共 33 项、第二轮复审检出的 4 High / 3 Medium / 5 Low 次生与残余项及第三轮尾项均已修复并配有对抗性回归；v1.1 增补中文插件元数据、原生配置表单、正式折叠收据与召回筛选/账单/批量预览测试；用户可见收据卡由 Client 只读会话投影呈现，并有匹配、payload、可见性、层级标题与卸载回归；rc4 增补 Host `ctxlodLayers` 官方口径估算/纯折叠替换/临时段/模型顺序计量段与投影注册/卸载测试，以及 Client 单入口右侧面板、占满已用分布、中文单位、配色/图例、悬停聚焦、无窗口退化、超窗归一、异常投影降级与收据按轮次乱序回归。`typecheck`、全量 `vitest` 与 `tsc` 构建是最终合并门禁。
