# dsh-ctx-lod

面向 DeepSeek Harness（DSH `0.3.0-rc.2`）的分层上下文管理（LOD, Level of Detail）插件，为长周期、重工具调用的 Agent 会话提供**无损原文召回**、**分层冻结归档**与**缓存友好的后台预烘焙**。

---

## 使用这个插件可以获得什么

- **超长任务稳步推进，不易遗忘关键约束**：随着对话和工具调用不断拉长，历史上下文按 `LOD0（原始记录）→ LOD1（逐轮归档）→ LOD2（阶段归档）→ LOD3+（更高阶归档）` 逐级压缩；长期规则与未决事项会随高阶归档持续沉淀，同时始终保留近期完整原文。
- **真正无损，随时按需回溯原文与原图**：所有归档都不会删除底层追加式会话日志。当模型需要核对被折叠的代码片段、工具输出、错误堆栈或历史图片时，可通过 `ctx_recall` 按归档 ID、关键词、事件 `seq` 或图片 ID（`M-1`）精准取回原始记录和真实图片块。
- **尽量保住主模型前缀缓存（KV Cache），减少重复计费**：高阶总结与重型轮自总结默认复用主请求已命中的热前缀在后台静默预烘焙，等产物就绪且触及替换阈值时再做一次性原子替换，避免每轮反复抖动前缀或打断交互。
- **扛住超重单轮（Super-Turn）而不爆窗**：单轮内连续几十次工具调用、推理与大体积返回（如大规模代码检索或长链调试）超过阈值时，会在轮内自动生成阶段归档释放压力；该轮结束后后台收口为唯一的正式 `L1-N` 归档，不阻塞正常对话。
- **Fork 分支零重烤，崩溃重启安全续接**：从已有受管会话分叉时，自动继承切点之前已完成的归档侧车，并直接共享父会话正在进行的后台总结任务，避免重复调用模型；进程异常退出重启后，未覆盖的已闭合轮次会自动做纯机械补齐（零 LLM 调用）。
- **零侵入旧会话，不污染全局 System Prompt**：插件不注入全局静态 System Prompt（工具使用说明仅收敛在 `ctx_recall` 工具描述中），绝不接管启用前的历史会话，并在宿主同时开启原生自动压缩时 fail-closed 拒绝启动，避免双压缩冲突。

---

## 适用场景与兼容范围

- **典型场景**：长周期研发/调试、多文件重构、深度调研、高频工具执行与多轮迭代协作。
- **运行环境**：Node.js `>=22`，DeepSeek Harness `^0.3.0-rc.2`。
- **工具调用形态**：完整兼容 DSH 原生工具调用与 PTC（`run_code`）代码执行模式；自动区分只读检索与写操作/变更命令，且不会将日志专用的 `tool/ptc-dispatch*` 事件重复计入模型上下文成本。

---

## 核心工作方式

### 1. 分层独立配额（先预烤，后替换）

插件基于校准后的真实 token 计价，对每一层独立巡检与治理（各层不互相借用配额）：

| 层级 | 内容形态 | 默认后台预烤线（Prebake） | 默认前台替换线（Replace） |
| :--- | :--- | ---: | ---: |
| **LOD0** | 已闭合的原始对话轮次 | `150,000` tokens | `200,000` tokens |
| **LOD1** | 逐轮冻结归档卡（`L1-1`, `L1-2`…） | `75,000` tokens | `100,000` tokens |
| **LOD2+** | 跨轮阶段归档卡（`L2-1`, `L3-1`…，每层独立） | `35,000` tokens | `50,000` tokens |

- **逐轮 LOD1 归档**：每个受管轮次闭合后自动产出确定性的纯 Markdown 机械归档（保留用户提问、助手回复、时间序 `**操作索引**：`、图片引用 `M-n` 与去噪后的关键文件列表）。当单轮非正文内容（推理、工具参数与工具结果等）严格大于 `80,000` tokens 时，会在后台自动触发一次热前缀自总结，将精炼的 `**本轮工作复盘**：` 并入该轮归档。
- **高阶 LOD2+ 归档**：当某层正式归档超过预烤线时，后台将最左连续卡片前缀烘焙为更高一级纯 Markdown 归档（含带时间锚点的 `### 阶段约定与约束`、`## 分阶段推进脉络`、`### 阶段未决事项` 与 `### 归档索引`），并通过 85% 压缩净收益门禁校验；触及替换线时原子替换上屏。
- **物理紧急红线**：当上下文总量达到窗口上限的 `emergencyCeilingRatio`（默认 `0.85`）时，允许立即对未受保护的已闭合原始轮次执行机械 LOD1 折叠以防溢出。
- **系统消息重力合并**：`system/message` 节点不会把同层归档强行切碎成无法合并的孤岛。高阶替换提交时，夹在父卡之间的系统增量会以单次原子批提交向左汇入相邻系统头（同名 section 按最右优先去重并保持与 DSH 宿主 `systemSections` 投影一致），或停靠在冻结高阶底板右侧。

### 2. 出生即定号的稳定 ID 体系

- **LOD1 编号（`L1-N`）**：按会话日志中 `turn/start` 的自然 1-based 序号在生成时永久绑定，不随提交顺序漂移；轮内临时阶段卡使用独立的 `ctxlod-segment`（`S{n}-{m}`），绝不占用正式 `L1-N` 编号。
- **LOD2+ 编号（`L2-N`, `L3-N`…）**：在后台烘焙验收通过时分配该层下一个未用编号，上屏提交时冻结原文不改写。
- **图片媒体编号（`M-1`, `M-2`…）**：按会话内首次出现顺序确定性编号，跨层归档持续透传引用。
- **全结构化溯源**：所有层级、跨度、父子卡片、媒体、技能与文件清单均持久化在 `event.data.source` 元数据中；所有递归与召回逻辑只读取元数据，不依赖解析归档正文，且正文渲染会自动转义伪归档标头并对长段重复粘贴的旧归档做去重省略。

---

## 安装、启用与配置

### 1. 挂载插件（Bundle Patch）

仓库根目录自带 [cordis.patch.yml](./cordis.patch.yml)（并在 `package.json` 的 `dsh.bundle.patch` 字段声明），用于同时完成两件事：

1. 挂载本插件（id 为 `ctxlod`，包名 `dsh-ctx-lod`）；
2. 将 DSH 原生基础压缩器 `compaction-basic` 设为 `auto: false`（仅保留手动压缩与溢出桥接）。

```yaml
- insert:
    - id: ctxlod
      name: 'dsh-ctx-lod'
      config: {}
- id: compaction-basic
  config:
    auto: false
```

> **防双压缩护栏（Fail-Closed）**：插件在启动及延迟注入 `compaction` 服务时都会检查 `compaction.auto`；如果其他配置覆盖把原生自动压缩重新打开，插件会直接报错并回滚卸载，防止两套压缩器同时改写同一会话表面。如果宿主完全未启用 `compaction` 服务，本插件仍可正常运行。

### 2. 验证是否已生效（受管会话 vs 旧会话）

- **受管会话（Managed）**：仅当插件在会话创建（`session/created`）且尚无对话内容时处于激活状态，插件才会写入一条持久化的 `plugin:ctxlod/state` 记录，并将该会话纳入管理（重启与 Fork 均继承此状态）。
- **旧会话（Legacy）**：插件启用前已存在历史的会话、或禁用期间创建的会话均视为旧会话——插件对其**零折叠、零写入**，并通过 `tools.restrict` 隐藏 `ctx_recall`。
- **快速验证方法**：启用插件后请**新建一个全新会话**（不要在旧会话或旧会话的 Fork 中测试）：
  - 在会话最初几条事件中应能看到 `plugin:ctxlod/state`；
  - 在 PTC `run_code` 中检查 `typeof tools.ctx_recall === 'function'`，或调用 `await tools.ctx_recall({ seq: '0' })`。

### 3. 配置项参考

所有配置键均经过严格校验（传入未知键、非法数值或 `prebake > replace` 会在启动时抛出 `RangeError`）：

| 配置键 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `mode` | `'default'` | `'default'` | 运行模式，目前仅支持 `'default'`。 |
| `summaryProvider` | `string` | 跟随主模型 | 可选，高阶 LOD2+ 烘焙使用的独立 provider，**必须与 `summaryModel` 成对配置**。 |
| `summaryModel` | `string` | 跟随主模型 | 可选，高阶 LOD2+ 烘焙使用的独立模型，**必须与 `summaryProvider` 成对配置**。配置独立路由时会走冷启动烘焙；留空则优先走主模型热前缀缓存烘焙。 |
| `lod0PrebakeTokens` | `number` | `150000` | LOD0 原始轮次后台预烤 / 超级轮段归档触发线（正数，不得大于 `lod0ReplaceTokens`）。 |
| `lod0ReplaceTokens` | `number` | `200000` | LOD0 原始轮次前台替换线（正数）。 |
| `lod1PrebakeTokens` | `number` | `75000` | LOD1 正式归档后台预烤线（正数，不得大于 `lod1ReplaceTokens`）。 |
| `lod1ReplaceTokens` | `number` | `100000` | LOD1 正式归档前台替换线（正数）。 |
| `lod2PlusPrebakeTokens` | `number` | `35000` | LOD2 及以上每层独立的后台预烤线（正数，不得大于 `lod2PlusReplaceTokens`）。 |
| `lod2PlusReplaceTokens` | `number` | `50000` | LOD2 及以上每层独立的前台替换线（正数）。 |
| `turnSummaryThresholdTokens` | `number` | `80000` | 单轮非正文 token 严格超过此值时触发热前缀自总结（非负数）。 |
| `emergencyCeilingRatio` | `number` | `0.85` | 相对上下文窗口的物理紧急红线比例，范围 `(0, 1]`。 |
| `enableExpTools` | `boolean` | `false` | 是否注册只读实验工具 `ctx_exp_turn_summary`；该开关不参与配置哈希，切换不会改变受管会话标记。 |

配置示例（在 `cordis.patch.yml` 的 `ctxlod` 条目中覆盖）：

```yaml
- insert:
    - id: ctxlod
      name: 'dsh-ctx-lod'
      config:
        lod0PrebakeTokens: 120000
        lod0ReplaceTokens: 160000
        turnSummaryThresholdTokens: 60000
```

---

## 使用方式与工具接口

### 1. 无损召回工具：`ctx_recall`

正常对话中归档与替换完全自动进行。当上下文出现 `LOD1级归档`、`LOD2级归档`、`LOD3级归档` 等卡片且需要查证细节时，模型（或用户指令引导模型）可调用 `ctx_recall`。单次返回受严格硬上限保护（最多 `20` 条事件 / `16,384` 字符 / `4` 张真实图片块），超出自动分页并给出 `nextOffset`。

**五种常用模式**：

1. **按归档 ID 逐级下钻**：
   - `ctx_recall({ id: "L3-1" })` → 查看直接包含的 LOD2 子卡；
   - `ctx_recall({ id: "L2-1" })` → 查看直接包含的 LOD1 子卡；
   - `ctx_recall({ id: "L1-3" })` → 查看该轮覆盖的原始事件；
   - 对尚未上屏的正式编号后台记录（如 `L1-8` 或预烤好的 `L2-2`），同样可直接按正式 ID 取回其完整有效内容（已就绪的自总结会自动合并展示）。
2. **关键词检索（全文或单卡范围）**：
   - `ctx_recall({ query: "DatabasePool" })` → 搜索全会话原始日志（自动剔除系统提示、工具定义与历史 `ctx_recall` 回声，每个 `seq` 取最佳片段，正文与有效工具输出优先）；
   - `ctx_recall({ id: "L2-1", query: "migration" })` → 仅在 `L2-1` 覆盖的原始事件范围内检索。
3. **原始图片直达**：
   - `ctx_recall({ id: "M-1" })` → 直接返回对应的真实图片附件块。
4. **按事件 `seq` 精确查原文**：
   - `ctx_recall({ seq: "42" })` / `ctx_recall({ seq: "40..45" })` / `ctx_recall({ seq: "12,18" })` → 自动补全工具调用与结果配对及图片；单 `seq` 模式支持 `grep`（最大 64 字符的字面子串行过滤）与字符级 `offset` 翻页。
5. **归档盘点与后台状态查看**：
   - `ctx_recall({ list: true })` → 统一列出已上屏归档、后台 LOD1 砖（含实时 `summaryStatus`：`not-needed` / `pending` / `ready` / `failed`）与预烤 LOD2+ 产物，并在末尾附带后台烘焙任务队列快照和纯内存诊断信息。

**参数一览**：

| 参数 | 类型 | 说明 |
| :--- | :--- | :--- |
| `id` | `string` | 归档 ID（如 `L1-3`、`L2-1`、`L3-1`）或媒体 ID（`M-1`），大小写不敏感。兼容旧别名 `brick:<start>-<end>` 与 `turn:<n>`。 |
| `query` | `string` | 大小写不敏感的字面子串（最多 64 字符）；可单独使用或与 `id` / `turn` 组合限定范围。 |
| `seq` | `string` | 精确原始事件查询（单号、闭区间 `a..b` 或逗号列表，单次最多展开 1000 个唯一 `seq`）；与 `id` / `query` / `turn` / `list` 互斥。 |
| `offset` | `integer` | 非负翻页偏移量（字符偏移或命中条数偏移），续页时填入上一次返回的 `nextOffset`。 |
| `limit` | `integer` | 本页最大事件数或命中数，`1..20`，默认 `10`。 |
| `grep` | `string` | 仅单 `seq` 模式可用；对单条事件做大小写不敏感字面子串筛选（最多 64 字符，不附带图片块）。 |
| `include` | `string[]` | 内容类别过滤，可选 `'text' \| 'reasoning' \| 'tool_call' \| 'tool_result' \| 'image'`。单 `seq` 默认全含；多 `seq` 与 `query` 默认省略 `reasoning`。 |
| `list` | `boolean` | 为 `true` 时返回统一归档清单、后台任务快照与诊断信息。 |
| `turn` | `integer` | 1-based 正整数轮次号，直接读取该轮后台 LOD1 砖（可配合 `query`）。 |

### 2. 可选只读实验工具：`ctx_exp_turn_summary`

仅当配置 `enableExpTools: true` 时注册。该工具严格只读（不写会话、不替换节点、不执行工具），用于测量指定已闭合轮次的 token 构成，并在传入 `runLlm: true` 时执行一次静默热前缀自总结试跑，便于离线评估提示词和压缩效果。

### 3. 可编辑文本模板（`templates/`）

提示词与卡片排版均以 UTF-8（无 BOM）纯文本存放在 [templates/](./templates) 目录中（详见 [templates/README.md](./templates/README.md)）：

- `templates/prompts/`：自总结模板（`self-summary.md`、`self-summary-anchor.md`、`self-summary-slots/`）与 LOD2+ 叙事总结模板（`lod2-summary.md`、`lod2-slots/`）。
- `templates/formats/`：LOD1 卡片、LOD1 阶段卡片与 LOD2+ 卡片的纯 Markdown 渲染格式。

直接修改模板文件后重启 DSH 即可生效，无需重新编译（请勿随意重命名文件名或占位符）。

---

## 可靠性、持久化与 Fork 行为

- **纯追加侧车持久化**：LOD1 砖（`plugin:ctxlod/lod1-brick`）、单轮自总结（`plugin:ctxlod/turn-summary`）、超级轮段砖（`plugin:ctxlod/turn-segment`）、高阶烘焙产物（`plugin:ctxlod/lod-artifact`）均作为 `ignorable: true` 的插件侧车事件写入会话日志，不破坏原生会话格式。
- **崩溃与重启恢复**：
  - 后续新的 `turn/start` 会隐式闭合之前缺失 `turn/end` 的异常中断轮次；
  - 每次 `agent/pre-step` 结算前，自动为所有未覆盖的已闭合轮次执行零 LLM 的机械 LOD1 补齐；
  - 重启后，磁盘上残留的 `pending` 段锁会被安全失效，已完成轮次的 `pending` 自总结可重新入队，持久化为 `failed` 的已完成轮次获得一次新进程重试预算；
  - 启动重启门控在首次校准完成前避免误触发大规模折叠。
- **零重烤 Fork 继承与保护规则**：
  - 受管会话分叉后的首次投影会自动复制所有**完整覆盖终点严格早于切点（`inheritedEventCount`）**的祖先侧车，过滤切点之后的未来引用；
  - 若父会话存在相同跨度的在途自总结、段总结或高阶烘焙任务，子会话直接订阅其 Promise 并在完成后镜像落盘，不重复消耗 LLM 调用；
  - 尾部活跃轮次、`[From-Agent]` 轮次、被 `ctx_recall` 召回加热的近期块，以及委派子 Agent（`delegationDepth > 0`）的首个自有轮次受保护不会被立即折叠（普通人工桌面 Fork `delegationDepth === 0` 不锁定首个自有轮次）。

---

## 已知限制与边界

- **仅作用于受管新会话**：启用插件后不会接管历史上未标记 `plugin:ctxlod/state` 的旧会话及其 Fork。
- **热前缀缓存与罕见工具增删折叠对**：在极罕见情况下，若同一工具在某目标父卡左侧先通过 `developer/message` 动态加入后又移除，且这两条 `developer/message` 均已被折叠进同一张 LOD1 归档卡中，后台热前缀的 `ToolHistory` 重构与主请求 `dsh-llm` 的回退分支可能出现一次性缓存未命中（仅影响该次预烤的缓存复用率，不影响主请求正确性或数据完整性）。
- **召回图片元数据**：`ctx_recall` 会完整还原真实图片附件块（`attachmentId`、`mediaType`、`bytes`、`width`、`height`、`name`），暂不附带可选的 `originalDimensions` 展示字段。
- **禁止与原生自动压缩并存**：若宿主配置强制开启 `compaction-basic` 的 `auto: true`，插件将主动 fail-closed 退出。

---

## 可观测性与排障

1. **实时状态与停滞排查**：调用 `ctx_recall({ list: true })` 可直接查看：
   - 后台任务列表（`waiting-cache` / `baking` / `cooling-down` / `failed` / `rejected`、目标 `parentCardIds`、已耗时、尝试次数与 `lastError`）；
   - 内存诊断（是否已完成 token 校准 `calibrated`、校准系数 `calibrationK`、`lastCachedNodeSeq`、重启门控状态 `restartGateActive`、各层 `layerTokens` 以及最近一次 `lastPrebakeDispatch`）。
2. **定位缓存命中率骤降**：开启 debug 日志后，每次主循环请求都会输出 `ctxlod:request-prefix` 摘要（含 `fullHash`、`prefixHash`、`systemHash`，无任何请求或会话副作用）。对比相邻两条日志中上一请求的 `fullHash` 与下一请求的 `prefixHash`：
   - 两者一致 → 发往上游的字节流未变，缓存未命中位于上游/服务端侧；
   - 两者不同 → 前缀在发出前已在本地被修改（如发生高阶替换、系统提示变更或工具变更）。
3. **折叠停滞告警**：当 LOD0 达到替换线但因受保护/未盈利/异常状态无法产生任何折叠动作且无阻塞中后台任务时，插件会输出去重后的 `ctxlod:stall-detected` 警告日志，列出每个块的阻滞原因以便排查。

---

## 开发与测试

```powershell
# 静态类型检查
npm.cmd run typecheck

# 运行全量单元测试与集成回归（Vitest）
npm.cmd test

# 编译输出到 dist/
npm.cmd run build

# 一键执行 typecheck + build + test
npm.cmd run check
```

### 目录结构概览

- `src/core/`：纯函数核心引擎（独立配额求解器 `solver.ts`、Token 校准 `token-calibrator.ts`、LOD1/LOD2+ 渲染与解析、跨度归一化、工具操作锚点、自然轮次编号与系统消息合并）。
- `src/host/`：DSH 宿主集成（Cordis 入口 `index.ts`、会话护栏 `guard.ts`、编排器 `orchestrator.ts`、逐轮/超级轮总结器 `turn-summarizer.ts`、热前缀烘焙器 `baker.ts` 与 `hot-prefix.ts`、原子提交 `commit.ts`、Fork 继承 `fork-inheritance.ts`、召回工具 `recall.ts`）。
- `templates/`：热加载提示词与纯 Markdown 卡片模板。
- `test/`：覆盖核心算法、真实 DSH `Session` / `dsh-system-prompt` 投影、热前缀、重力合并、Fork 继承、超级轮与崩溃恢复的自动化测试套件。
- [SPEC.md](./SPEC.md)：完整架构规格与不变量参考。
