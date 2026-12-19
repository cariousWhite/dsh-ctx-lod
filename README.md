# dsh-ctx-lod · 分层上下文（LOD）

[![npm version](https://img.shields.io/npm/v/dsh-ctx-lod?logo=npm&label=npm)](https://www.npmjs.com/package/dsh-ctx-lod)
[![CI / Publish](https://img.shields.io/github/actions/workflow/status/cariousWhite/dsh-ctx-lod/publish.yml?logo=githubactions&label=CI%20%2F%20Publish)](https://github.com/cariousWhite/dsh-ctx-lod/actions/workflows/publish.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](./LICENSE)
[![Node.js](https://img.shields.io/badge/node-%3E%3D22-brightgreen?logo=node.js)](./package.json)
[![DSH](https://img.shields.io/badge/DSH-%5E0.3.0--rc.2-6c5ce7)](./package.json)

面向 DeepSeek Harness（DSH `0.3.0-rc.2`）的无损分层上下文管理与召回插件——借鉴虚幻引擎 5（UE5）LOD 层次细节思想，为长周期、重工具调用的 Agent 会话提供**无损原文/原图召回**、**分层冻结归档**、**热前缀 KV Cache 友好预烘焙**与**开箱即用的可视化配置体验**。

---

## 使用这个插件可以获得什么

- **超长任务稳步推进，不易遗忘关键约束**：随着对话与工具调用拉长，历史记录按 `LOD0（原始记录）→ LOD1（逐轮归档）→ LOD2（阶段归档）→ LOD3+（更高阶归档）` 逐级压缩；长期约束与未决事项随高阶归档持续沉淀，近期对话始终保持完整原文。
- **真正无损，随时按需拉近还原原文与原图**：归档从不删改底层追加式会话日志。当模型需要核对被折叠的代码片段、报错堆栈、工具输出或历史图片时，可通过 `ctx_recall` 按归档编号（`L1-N` / `L2-N`）、文件路径、工具名、失败记录、关键词、事件 `seq` 或图片编号（`M-1`）精准还原原始记录与真实图片块。
- **尽量保住主模型前缀缓存（KV Cache），省钱又提速**：重型轮自总结与高阶 LOD2+ 总结默认复用主请求已命中的热前缀在后台静默预烘焙，待产物就绪且达到替换阈值后再一次性原子上屏，避免每轮抖动前缀或打断交互。
- **扛住超重单轮（Super-Turn）不爆窗**：单轮内连续执行几十次工具调用、推理与大体积返回时，轮内自动切出阶段归档释放压力，本轮结束后在后台收口为唯一的正式 `L1-N` 归档，全程不阻塞正常对话。
- **配置可视化、折叠看得见、成本有账单**：在 DSH Desktop 插件管理页中以 **`分层上下文（LOD）`** 呈现，内置可视化配置页（按核心配额与高级开关分组校验）；每次折叠上屏都会给出直观的中文折叠收据（编号、范围、压缩前后 token 与压缩比）；随时可通过 `ctx_recall({ list: true })` 查看全会话压缩收益与后台 LLM 成本账单。
- **Fork 零重烤、崩溃安全续接、零污染旧会话**：分叉受管会话时自动继承切点前的归档侧车并共享父会话在途任务；进程崩溃重启后零 LLM 自动补齐未覆盖的闭合轮；不注入全局 System Prompt，不接管启用前的历史旧会话，并与原生自动压缩 fail-closed 互斥。

---

## 设计理念：借鉴虚幻 5（UE5）LOD 的上下文管理

在长周期 Agent 任务中，传统上下文管理往往陷入两难：

- **暴力截断或“一锅端”滚动摘要**：旧信息一旦被摘要覆盖就永久丢失细节，更糟的是模型会陷入**“不知道自己不知道”**——看着一段模糊概括，却误以为自己记得全部代码和报错，进而自信编造；
- **全量原文硬塞**：上下文迅速膨胀到数十万 tokens，注意力分散引发上下文腐化，缓存成本与首字延迟直线飙升。

**虚幻引擎 5（UE5）的 LOD / Nanite 渲染哲学给出了优雅解法**：磁盘上的原始高模资产永远 100% 完整保留；渲染时根据摄像机距离动态切换高模、中模、低模以把显存与算力用在刀刃上；一旦镜头拉近，画面瞬间无缝还原微米级高清细节。

`dsh-ctx-lod` 将这套理念完整映射到了 LLM 上下文工程中：

```text
  [ 远处历史 · 低模 ]               [ 中距回顾 · 中模 ]         [ 近处活跃 · 高模 ]
 ┌───────────────────┐  ┌──────────────────────────┐  ┌───────────────────────────┐
 │ LOD3+ / LOD2 归档 │─▶│      LOD1 逐轮归档       │─▶│     LOD0 完整原始轮次     │
 │  L3-1, L2-1 ...   │  │  L1-6, L1-7, L1-8 ...    │  │  当前与近期完整对话/工具  │
 │ 阶段脉络·约束·索引 │  │ 提问·复盘·回复·操作索引   │  │   高保真原文 + 原始图片   │
 └─────────┬─────────┘  └────────────┬─────────────┘  └─────────────┬─────────────┘
           │   ◀── 系统消息俄罗斯方块向左沉降合并（同名去重，零额外缓存损耗）──┤
           │                         │                              │
           │  按需拉近镜头（ctx_recall：编号下钻 / 文件·工具·报错筛选 / 关键词 / seq / M-n）
           ▼                         ▼                              ▼
 ╔════════════════════════════════════════════════════════════════════════════════╗
 ║         高模永驻：DSH 原生 Append-Only 会话日志（100% 原始事件 + 原始图片）        ║
 ║                  只追加、永不删改；所有归档与自总结均为可重放侧车                  ║
 ╚════════════════════════════════════════════════════════════════════════════════╝
```

四大核心映射机制：

1. **高模永驻（LOD0 原生日志）**：DSH 底层 append-only 会话日志永远完整留存每一条消息、工具参数、工具结果与原始图片，绝不破坏性删改。
2. **由近及远逐级降模（LOD0 → LOD1 → LOD2 → LOD3+）**：近期保持高保真原文，远处按各层独立配额自动后台预烤并原子替换为冻结归档，最大程度稳住左侧热前缀 KV Cache。
3. **知道自己不知道，按需拉近高清（`ctx_recall`）**：归档卡采用极简纯 Markdown 排版与短编号坐标（`L1-N` / `L2-N` / `M-N`），明确告知模型“这里省略了哪些步骤与文件”；需要核对时随时精准拉近，无损还原原文与原图。
4. **系统消息俄罗斯方块沉降**：动态注入的 `system/message` 不会把同层归档切碎成孤岛；高阶替换提交时，夹在父卡之间的系统增量自动向左沉降合并（同名 section 最右优先去重，并与宿主 `systemSections` 投影保持严格一致），零额外缓存损耗。

---

## 核心工作方式

### 1. 分层独立配额（先预烤，后替换）

插件结合运行时校准的真实 token 计价器，对每一层独立巡检与治理（各层不互相借用配额）：

| 层级 | 内容形态 | 默认后台预烤线（Prebake） | 默认前台替换线（Replace） |
| :--- | :--- | ---: | ---: |
| **LOD0** | 已闭合的原始对话轮次 | `150,000` tokens | `200,000` tokens |
| **LOD1** | 逐轮冻结归档卡（`L1-1`, `L1-2`…） | `75,000` tokens | `100,000` tokens |
| **LOD2+** | 跨轮阶段归档卡（`L2-1`, `L3-1`…，每层独立） | `35,000` tokens | `50,000` tokens |

- **逐轮 LOD1 归档与趁热自总结**：每个受管轮次闭合后，立即落盘确定性的纯 Markdown 机械归档（保留用户提问、助手回复、时间序 `**操作索引**：`、图片引用 `M-n` 与去噪排序后的关键文件清单）。当单轮非正文内容（推理、外层工具参数与结果等）严格超过 `80,000` tokens 时，后台自动基于热前缀触发一次趁热自总结，将精炼的 `**本轮工作复盘**：` 并入该轮归档。
- **高阶 LOD2+ 归档**：当某层正式归档跨过预烤线时，后台按最新完整日志快照重放并按表面顺序截断至最右目标父卡，复用主模型热前缀（或可选独立路由冷启动）烘焙高阶纯 Markdown 归档（含带时间锚点的 `### 阶段约定与约束`、`## 分阶段推进脉络`、`### 阶段未决事项` 与 `### 归档索引`），通过 85% 压缩净收益门禁后缓存；触及替换线时以原子批提交替换上屏。
- **物理紧急红线**：当上下文总量达到模型窗口的 `emergencyCeilingRatio`（默认 `0.85`）时，允许立即对未受保护的已闭合原始轮次执行机械 LOD1 折叠以防溢出。

### 2. 出生即定号的稳定 ID 体系

- **LOD1 编号（`L1-N`）**：按会话日志中 `turn/start` 的自然 1-based 序号在生成时永久绑定，不随提交顺序漂移；轮内临时阶段归档使用独立的 `ctxlod-segment`（`S{n}-{m}`），绝不占用正式 `L1-N` 序号。
- **LOD2+ 编号（`L2-N`, `L3-N`…）**：在后台烘焙验收通过时分配该层下一个未用编号，上屏提交时直接冻结原文不改写。
- **图片媒体编号（`M-1`, `M-2`…）**：按会话内首次出现顺序确定性分配，跨层归档持续透传引用。
- **全结构化溯源与防注入**：所有层级、跨度、父子卡片、媒体、技能与文件清单均持久化在 `event.data.source` 元数据中，递归与召回逻辑不依赖解析正文；正文渲染会自动转义伪归档标头，并对重复粘贴的长段旧归档做去重省略。

---

## 安装、启用与配置

> **重要提醒：启用前请关闭 DSH 原生的自动上下文压缩。**
> 请确认原生基础压缩器 `compaction-basic` 的自动压缩处于关闭状态（本包自带的 Bundle Patch 默认会将其设为 `auto: false`）。如果插件管理页、其他 Bundle 或自定义 profile 又将原生自动压缩重新开启，请先在插件管理页关闭，或把对应覆盖改为 `auto: false` / `disabled: true`，再启用本插件。两套自动压缩器同时工作会争抢同一会话；本插件对此采用 fail-closed 保护——检测到冲突时会拒绝启动，避免静默破坏上下文。原生手动压缩及溢出桥接可按需保留。修改后请重新加载或重启 DSH，并新建会话使配置生效。

### 1. 30 秒快速安装

**环境要求**：Node.js `>=22`，DeepSeek Harness `^0.3.0-rc.2`。

#### 方式一：DSH Desktop 插件管理页（推荐）

1. 打开 DSH Desktop 的 **插件管理** 页面，搜索或添加 npm 包 **`dsh-ctx-lod`**；
2. 安装并启用后，插件列表中会显示为 **`分层上下文（LOD）`**（英文环境显示为 `Layered Context (LOD)`）；
3. 重载或启动后，**新建一个会话**即可自动生效（旧会话不会被接管）。

#### 方式二：DSH CLI 一键安装

```sh
dsh plugin add dsh-ctx-lod
```

> 安装包自带 `cordis.patch.yml` Bundle Patch，会自动挂载插件并将 DSH 原生基础压缩器 `compaction-basic` 切换为 `auto: false`（仅保留手动压缩与溢出桥接），无需手工改配置即可防双压缩冲突。

### 2. 可视化配置页与折叠上屏展示

#### 可视化配置页（DSH Desktop）

在插件管理页打开 **`分层上下文（LOD）`** 的配置页，可直接可视化编辑全部 **13 个公开配置项**，界面分为两组：

- **核心配额与模型组**：运行模式（`mode`）、独立摘要路由（`summaryProvider` / `summaryModel`），以及 LOD0 / LOD1 / LOD2+ 的预烤线与替换线；
- **高级与实验开关组**：单轮趁热自总结阈值（`turnSummaryThresholdTokens`）、物理紧急红线比例（`emergencyCeilingRatio`）、只读实验工具开关（`enableExpTools`）与右侧 LOD 计量条高度（`lodMeterHeightPx`）。

表单内置即时校验（例如 `summaryProvider` 与 `summaryModel` 必须成对填写或成对留空、各层预烤线不得高于替换线、`lodMeterHeightPx` 为 `8–48` 整数），通过宿主配置管道持久化。**注意**：`lodMeterHeightPx` 为纯展示项，保存后**即时生效**且不参与 `configHash`；其余运行中实例的阈值、路由与 `configHash` 在插件 `apply` 时固化以保持受管会话标记稳定，保存后界面会明确提示**其余配置将在插件重新加载后生效**。

<!-- 截图占位 1：请将 DSH Desktop 插件可视化配置页截图拖入 docs/images/config-ui.png 后取消下方注释 -->
<!-- ![可视化配置页](docs/images/config-ui.png) -->

#### 折叠与摘要上屏展示

每次 LOD1 正式归档、轮内阶段归档或 LOD2+ 高阶归档替换上屏时，插件的客户端聊天投影会显示一条始终可见的中文折叠收据，例如：

```text
L1-3 · 覆盖 seq 48-95 · 18.5 万 tokens → 6.2 千 tokens，压缩 96.6% · 含趁热自总结 · 重力合并：无
L2-1 · 覆盖 L1-1~L1-6（seq 4-312） · 8.4 万 tokens → 1.1 万 tokens，压缩 86.9% · 重力合并：已消重
```

该收据只给用户看：它由持久化的替换事件元数据在界面中投影出来，不追加会话日志，也不进入模型上下文，固定显示在可折叠流程之外，并以被覆盖轮次范围的末端作为展示锚点。发往模型的仍是完整纯 Markdown 归档卡片正文，不改变缓存前缀边界或重启重放一致性。

#### 右侧「LOD 上下文」分层计量条（DSH `0.3.0-rc.4`+）

在支持 `sessionProjections` 与 `conversation.session.panel.section` 的 DSH `0.3.0-rc.4` 及后续版本中，插件会在右侧会话面板新增只读的 **`LOD 上下文`** 分区：

- 按模型实际可见顺序分段展示系统提示词、原文及各阶归档（`LOD1` / `LOD2` / `LOD3+`）在当前已用上下文中的占比，顶部显示中文单位总量与窗口占用率；
- 悬停或键盘聚焦色段可查看段身份、估算 token 与双分母占比（占已用上下文 / 占窗口），悬停底部图例可联动高亮同组全部区段；
- 可在插件配置页通过 `lodMeterHeightPx`（`8–48` px）即时调节计量条高度；在不支持该槽位的旧版 DSH 宿主中自动静默隐藏，不影响折叠与召回功能。

<!-- 截图占位 2：请将 DSH Desktop 对话流中的中文折叠收据上屏截图拖入 docs/images/fold-notice.png 后取消下方注释 -->
<!-- ![折叠上屏展示](docs/images/fold-notice.png) -->

### 3. 完整配置项参考

所有配置键均由原生 Schemastery Schema 与宿主校验双重守护（未知键、非法数值或 `prebake > replace` 会被拒绝）：

| 分组 | 配置键 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| 核心配额与模型组 | `mode` | `'default'` | `'default'` | 运行模式，当前仅支持 `'default'`。 |
| 核心配额与模型组 | `summaryProvider` | `string` | 留空（跟随主模型） | 可选独立摘要 provider；**须与 `summaryModel` 成对填写或成对留空**。 |
| 核心配额与模型组 | `summaryModel` | `string` | 留空（跟随主模型） | 可选独立摘要模型；**须与 `summaryProvider` 成对填写或成对留空**。填写独立路由走冷启动烘焙，留空优先走主模型热前缀缓存烘焙。 |
| 核心配额与模型组 | `lod0PrebakeTokens` | `number` | `150000` | LOD0 预烤 / 超级轮阶段归档触发线（正数，`<= lod0ReplaceTokens`）。 |
| 核心配额与模型组 | `lod0ReplaceTokens` | `number` | `200000` | LOD0 前台替换触发线（正数）。 |
| 核心配额与模型组 | `lod1PrebakeTokens` | `number` | `75000` | LOD1 正式归档后台预烤线（正数，`<= lod1ReplaceTokens`）。 |
| 核心配额与模型组 | `lod1ReplaceTokens` | `number` | `100000` | LOD1 正式归档前台替换线（正数）。 |
| 核心配额与模型组 | `lod2PlusPrebakeTokens` | `number` | `35000` | LOD2 及以上每层独立预烤线（正数，`<= lod2PlusReplaceTokens`）。 |
| 核心配额与模型组 | `lod2PlusReplaceTokens` | `number` | `50000` | LOD2 及以上每层独立替换线（正数）。 |
| 高级与实验开关组 | `turnSummaryThresholdTokens` | `number` | `80000` | 单轮非正文 token 严格超过此值时触发趁热自总结（非负数）。 |
| 高级与实验开关组 | `emergencyCeilingRatio` | `number` | `0.85` | 相对模型窗口的物理紧急红线比例，范围 `(0, 1]`。 |
| 高级与实验开关组 | `enableExpTools` | `boolean` | `false` | 是否注册只读实验工具 `ctx_exp_turn_summary`；不参与配置哈希，切换不影响受管会话标记。 |
| 高级与实验开关组 | `lodMeterHeightPx` | `integer` | `16` | 右侧 LOD 上下文计量条高度（px），范围 `8–48` 的整数；纯展示项，不参与配置哈希，保存后即时生效。 |

### 4. 进阶手动配置（`cordis.patch.yml`）与生效验证

若在自定义 profile 中手动挂载，可参考仓库自带的 [cordis.patch.yml](./cordis.patch.yml)：

```yaml
- insert:
    - id: ctxlod
      name: 'dsh-ctx-lod'
      config:
        lod0PrebakeTokens: 120000
        lod0ReplaceTokens: 160000
        turnSummaryThresholdTokens: 60000
- id: compaction-basic
  config:
    auto: false
```

- **防双压缩护栏（Fail-Closed）**：插件在启动及延迟注入 `compaction` 服务时都会校验 `compaction.auto`；如果其他 profile 覆盖将原生自动压缩重新开启，插件会直接报错并回滚卸载，防止两套压缩器同时改写同一会话。若宿主未挂载 `compaction` 服务，插件仍可正常运行。
- **验证受管会话是否生效**：仅当插件在会话创建（`session/created`）且尚无对话历史时处于激活状态，才会写入持久化的 `plugin:ctxlod/state` 记录并将该会话纳入管理（启用前的旧会话与旧会话 Fork 均保持零折叠、零写入，且隐藏 `ctx_recall`）。验证时请**新建一个全新会话**：
  - 在最初几条事件中可以看到 `plugin:ctxlod/state`；
  - 在 PTC `run_code` 中检查 `typeof tools.ctx_recall === 'function'`，或调用 `await tools.ctx_recall({ seq: '0' })`。

---

## 使用方式与工具接口

### 1. 无损召回工具：`ctx_recall`

归档与替换全自动运行；模型仅在上下文已出现归档且确需核对细节或原图时按需调用 `ctx_recall`（工具描述中明确约束“上下文未出现归档时无需调用”）。所有返回均受严格硬上限保护（单页最多 `20` 条事件 / `16,384` 字符 / `4` 张真实图片块），超出自动分页并返回 `nextOffset`。

**常用召回模式一览**：

1. **按归档 ID 逐级下钻**：
   - `ctx_recall({ id: "L3-1" })` → 展开直接包含的 LOD2 子卡；
   - `ctx_recall({ id: "L2-1" })` → 展开直接包含的 LOD1 子卡；
   - `ctx_recall({ id: "L1-3" })` → 读取该轮覆盖的原始事件；
   - 尚未上屏的正式编号后台记录（如 `L1-8` 或预烤好的 `L2-2`）同样可直接按正式 ID 取回其完整有效内容（已就绪的自总结会自动合并）。
2. **同级 ID 区间批量轻量预览**：
   - `ctx_recall({ id: "L1-1..L1-3" })` 或 `ctx_recall({ id: "L2-1..L2-3" })` → 按序返回最多 **10 张**同级归档卡的主题、覆盖范围、关键文件与压缩比，不展开全文，方便快速定位目标阶段；支持 `offset` / `nextOffset` 字符分页。
3. **关键词检索（全文或单卡范围）**：
   - `ctx_recall({ query: "DatabasePool" })` → 搜索全会话原始日志（自动剔除系统提示、工具定义与历史 `ctx_recall` 回声，每条 `seq` 取最佳片段且正文与有效工具输出优先）；
   - `ctx_recall({ id: "L2-1", query: "migration" })` → 仅在 `L2-1` 覆盖的原始范围内检索。
4. **结构化精准筛选（`file` / `tool` / `errorsOnly`）**：
   - `ctx_recall({ file: "src/auth.ts", errorsOnly: true })` → 精准查涉及指定文件的报错记录；
   - `ctx_recall({ tool: "bash", errorsOnly: true })` → 精准查失败的命令执行（同时匹配顶层工具与 PTC 嵌套调用）；
   - `ctx_recall({ id: "L2-1", file: "schema.sql", query: "index" })` → 在指定归档范围内组合文件与关键词筛选。
5. **原始图片直达**：
   - `ctx_recall({ id: "M-1" })` → 直接返回对应的真实图片附件块。
6. **按事件 `seq` 精确查原文**：
   - `ctx_recall({ seq: "42" })` / `ctx_recall({ seq: "40..45" })` / `ctx_recall({ seq: "12,18" })` → 自动补全工具调用/结果配对与图片；单 `seq` 支持 `grep`（≤64 字符字面行筛选）与字符级 `offset` 翻页。
7. **统一归档盘点、主题速览与成本账单**：
   - `ctx_recall({ list: true })` → 一次获取：
     - 已上屏归档 + 未上屏正式编号后台记录（`L1-N` 实时 `summaryStatus` 与预烤 `L2-N` 等 artifact），每条附约 60 字符的确定性**一行主题速览（`topic`）**与最多 3 个**关键文件（`topFiles`）**；
     - **会话压缩收益（`compression`）**：仅统计当前表面仍在屏的正式归档，给出其原始 token 合计（`archivedRawTokens`）、冻结卡 token 合计（`surfaceCardTokens`）与同口径压缩比（`compressionRatio`）；已被高阶卡吸收的历史父卡与未上屏后台砖不重复计入；
     - **纯内存后台成本账单（`usageLedger`）**：按 `turn-summary`、`segment-summary`、`lod2+` 与 `total` 汇总调用次数、成功/失败数、输入/缓存读/缓存写/输出 token，以及热前缀命中与冷回退次数（仅热前缀不可用时的冷路径计为冷回退，显式独立摘要路由不计）；
     - **实时后台任务快照（`bakeTasks`）与编排诊断（`diagnostics`）**。

**完整参数表**：

| 参数 | 类型 | 说明 |
| :--- | :--- | :--- |
| `id` | `string` | 归档 ID（`L1-3`、`L2-1`、`L3-1`）、同级递增区间（`L1-1..L1-3`、`L2-1..L2-3`，最多 10 张）或媒体 ID（`M-1`），大小写不敏感。兼容旧别名 `brick:<start>-<end>` 与 `turn:<n>`。 |
| `query` | `string` | 大小写不敏感的字面子串（≤64 字符）；可单独检索全会话，或与 `id` / `file` / `tool` / `errorsOnly` 组合。 |
| `file` | `string` | 文件路径或路径子串（1..512 字符，自动归一化 `\\` 与重复 `/` 且大小写不敏感），匹配工具参数、工具输出与归档文件引用；可单独使用或与 `query` / `id` / `tool` / `errorsOnly` 组合（与 `list` / `seq` / `turn` 互斥）。 |
| `tool` | `string` | 工具名（1..128 字符，大小写不敏感），匹配顶层工具调用/结果及 PTC 嵌套 `tool/ptc-dispatch*`；可与 `query` / `id` / `file` / `errorsOnly` 组合（与 `list` / `seq` / `turn` 互斥）。 |
| `errorsOnly` | `boolean` | 为 `true` 时仅保留明确失败的工具调用/报错结果（宿主 `isError: true`、非零退出码或明确异常记录）；可与 `query` / `id` / `file` / `tool` 组合（与 `list` / `seq` / `turn` 互斥）。 |
| `seq` | `string` | 精确原始事件查询（单号、闭区间 `a..b` 或逗号列表，单次最多展开 1000 个唯一 `seq`）；与 `id` / `query` / `file` / `tool` / `errorsOnly` / `turn` / `list` 互斥。 |
| `offset` | `integer` | 非负翻页偏移量（字符偏移或命中条数偏移），续页时填入上一次返回的 `nextOffset`。 |
| `limit` | `integer` | 本页最大事件数或命中数，`1..20`，默认 `10`。 |
| `grep` | `string` | 仅单 `seq` 模式可用；对单条事件做大小写不敏感字面子串行筛选（≤64 字符，不附带图片块）。 |
| `include` | `string[]` | 内容类别过滤，可选 `'text' \| 'reasoning' \| 'tool_call' \| 'tool_result' \| 'image'`。单 `seq` 默认全含；多 `seq` 与检索模式默认省略 `reasoning`。 |
| `list` | `boolean` | 为 `true` 时返回统一归档盘点、主题速览、压缩收益、后台成本账单、任务快照与诊断信息。 |
| `turn` | `integer` | 1-based 正整数轮次号，直接读取该轮后台 LOD1 砖（可配合 `query`）。 |

### 2. 可选只读实验工具：`ctx_exp_turn_summary`

仅当 `enableExpTools: true` 时注册。该工具严格只读（不写会话、不替换节点、不执行工具），用于测量指定闭合轮次的 token 构成，并在传入 `runLlm: true` 时执行一次静默热前缀自总结试跑，便于评估提示词与压缩效果。

### 3. 可编辑文本模板（`templates/`）

所有提示词与纯 Markdown 卡片排版均以 UTF-8（无 BOM）文本存放在 [templates/](./templates) 目录（详见 [templates/README.md](./templates/README.md)）：

- `templates/prompts/`：趁热自总结模板与 LOD2+ 阶段叙事模板；
- `templates/formats/`：LOD1 归档卡、LOD1 阶段卡与 LOD2+ 归档卡排版模板。

直接修改文本后重启 DSH 即可热加载生效，无需重新编译（请勿随意重命名文件名或占位符）。

---

## 可靠性、持久化与 Fork 行为

- **纯追加侧车持久化**：LOD1 砖（`plugin:ctxlod/lod1-brick`）、单轮自总结（`plugin:ctxlod/turn-summary`）、超级轮段砖（`plugin:ctxlod/turn-segment`）、高阶烘焙产物（`plugin:ctxlod/lod-artifact`）均以 `ignorable: true` 侧车事件持久化，不破坏原生日志格式。
- **崩溃与重启恢复**：
  - 后续新的 `turn/start` 自动隐式闭合之前缺失 `turn/end` 的异常中断轮；
  - 每次 `agent/pre-step` 结算前，自动为所有未覆盖的已闭合轮执行零 LLM 的机械 LOD1 补齐；
  - 重启后磁盘残留的 `pending` 段锁自动失效；已完成轮的 `pending` 自总结可重新入队，持久化为 `failed` 的已完成轮获得一次新进程重试预算；启动校准门控避免首次校准完成前误触发大规模折叠。
- **零重烤 Fork 继承与保护规则**：
  - 受管会话分叉后的首次投影会自动复制所有**完整覆盖终点严格早于切点（`inheritedEventCount`）**的祖先侧车，过滤未来引用；
  - 若父会话存在相同跨度的在途自总结、段总结或高阶烘焙任务，子会话直接订阅其 Promise 并在完成后镜像落盘，零重复 LLM 调用；
  - 尾部活跃轮、`[From-Agent]` 轮、近期被 `ctx_recall` 召回加热的块以及委派子 Agent（`delegationDepth > 0`）的首个自有轮受保护不被立即折叠（普通桌面人工 Fork `delegationDepth === 0` 不锁定首个自有轮）。

---

## 兼容性、已知限制与排障

### 兼容性与边界

- **标准模式与 PTC 均兼容**：原生工具调用与 PTC `run_code` 模式全面支持，日志专用的 `tool/ptc-dispatch*` 不会重复计费；`ctx_recall({ tool })` 可同时匹配顶层工具与 PTC 嵌套调用。
- **配置页生效时机**：通过可视化配置页保存的配置会立即持久化；其中 `lodMeterHeightPx` 保存后**即时生效**，其余配置需**重新加载插件后生效**，以保证运行中受管会话的 `configHash` 语义一致。
- **仅作用于受管新会话**：不会接管启用前创建的旧会话及其 Fork。
- **热前缀与罕见工具增删折叠对**：极罕见情况下，若同一工具在目标父卡左侧先通过 `developer/message` 动态加入后又移除，且这两条消息均已被折叠进同一张 LOD1 归档卡，单次后台热前缀重构与主请求 `dsh-llm` 回退分支可能出现一次性缓存未命中（仅影响该次预烤的缓存复用，不影响主请求正确性与数据完整性）。
- **召回图片元数据**：`ctx_recall` 完整还原真实图片附件块（`attachmentId`、`mediaType`、`bytes`、`width`、`height`、`name`），暂不附带可选的 `originalDimensions` 展示字段。

### 可观测性与排障

1. **实时状态、压缩收益与成本排查**：调用 `ctx_recall({ list: true })` 查看归档主题速览、压缩比、后台 LLM 成本账单（含热前缀命中 vs 冷回退）、后台任务队列状态与校准诊断。
2. **定位缓存命中率骤降**：开启 debug 日志后，每次主循环请求输出一条 `ctxlod:request-prefix` 摘要（含 `fullHash`、`prefixHash`、`systemHash`，无任何请求或会话副作用）。对比上一请求的 `fullHash` 与下一请求的 `prefixHash`：
   - 两者一致 → 发往上游的字节流未变，缓存未命中位于上游/服务端侧；
   - 两者不同 → 前缀在发出前已在本地被修改（如发生高阶替换、系统提示变更或工具变更）。
3. **折叠停滞告警**：当 LOD0 达到替换线却因受保护/未盈利/异常状态无法产生任何折叠动作且无阻塞中后台任务时，插件会输出去重后的 `ctxlod:stall-detected` 警告日志并逐块列出阻滞原因。

---

## 版本更新

### `v0.3.0`（相对已发布 `v0.2.0` 的变更）

> 以下内容汇总 `v0.2.0`（`5a758fb`）之后的最新功能、兼容性调整与修复。

#### 新增功能

- **DSH `0.3.0-rc.4` 右侧「LOD 上下文」只读分层仪表**：
  - 宿主侧通过可选的 `sessionProjections` 注册只读投影 `ctxlodLayers`（`wire.summary: false`，不进入侧边栏会话列表摘要；纯同步折叠当前表面，按表面位置定位替换端点以兼容延迟折叠产生的 `startSeq > endSeq` 非单调区间，空/纯空白系统消息计为 `0`，句柄随注入子作用域自动释放，不写日志、不修改模型上下文）；
  - 客户端在右侧会话面板的 `conversation.session.panel.section` 槽位渲染「LOD 上下文」分区，按模型可见顺序分段展示系统提示词（Tooltip 注明含工具定义与 Developer 指令）、原文及各阶 `LOD1` / `LOD2` / `LOD3+` 占比（已用上下文铺满横条，顶部显示中文单位总量与窗口占用率），支持悬停/键盘聚焦防裁剪提示、图例分组联动高亮，以及无窗口/超窗/异常投影数据的安全降级；
  - 标题总量与窗口优先锚定宿主 `contextPressure`，各段占比仅按 `ctxlodLayers` 自身当前表面权重以最大余数法等比例缩放（不借用 `contextBreakdown` 重配权，避免长会话系统提示占比漂移）；不修改核心求解器校准逻辑与第三方 `dsh-context` 插件；在未提供该能力的旧版 DSH 宿主上自动静默隐藏。
- **LOD 计量条高度可配置（`lodMeterHeightPx`）**：
  - 在原生 Schemastery Schema、宿主校验与可视化配置页「高级与实验开关组」中新增 `lodMeterHeightPx`（`8–48` 的整数，默认 `16`）；
  - 客户端通过纯快照与可选 `ctx.inject(['configForms'])` 监听配置变化与卸载清理，该配置项仅影响右侧计量条显示，排除在 `configHash` 之外，保存后即时生效，兼容未设置该键的旧配置文件。

#### 改进与修复

- **聊天流常驻用户可见折叠收据**：通过客户端公开的 `uiConversation.events.register` 与 `conversation.chat.node` 槽位，为每次正式 `ctxlod-lodN` / `ctxlod-segment` 替换渲染始终可见的独立中文收据卡（标题标明 `LOD N 上下文归档` 并附“仅界面提示 · 不进入模型上下文”），置于可折叠流程之外，后台静默预烤与无关替换不触发展示。
- **延迟折叠收据按覆盖轮次位置与提交序稳定排序**：收据节点统一使用 `location: { kind: 'session' }`（不归属后续提交轮），节点 ID 采用 16 位定宽提交 `seq` 编码（避免同末端跨位数 `seq` 字典序反转），并对已闭合轮次定位到页脚之后、开放轮/轮内阶段卡回退到覆盖范围末端，不改动持久化事件的原始 `seq` 或正文；只读轮次索引同时兼容长会话分页或向上 `prepend` 从 `turn/end` 中途开始的窗口，随后补出真正的 `turn/start` 时会重放并校正范围。

#### 兼容性与依赖说明

- 核心折叠求解、热前缀烘焙、系统消息重力合并、Fork 继承与 `ctx_recall` 行为均未改变。
- 新增运行依赖 `zod@4.6.6` 用于 `ctxlodLayers` 投影状态与线上传输视图的 Schema 校验。

---

## 开发、测试与架构深读

```powershell
# 静态类型检查
npm.cmd run typecheck

# 运行全量测试套件（Vitest，33 个测试文件 / 407 项测试）
npm.cmd test

# 编译输出到 dist/
npm.cmd run build

# 一键执行 typecheck + build + test
npm.cmd run check
```

### 目录结构概览

- `src/core/`：纯函数核心引擎（独立配额求解器 `solver.ts`、Token 校准 `token-calibrator.ts`、LOD1/LOD2+ 渲染与解析、折叠收据 `fold-notice.ts`、系统消息合并 `system-merge.ts`、跨度与工具锚点）。
- `src/host/`：DSH 宿主集成（Cordis 入口 `index.ts`、会话护栏 `guard.ts`、编排器 `orchestrator.ts`、总结器 `turn-summarizer.ts`、热前缀烘焙器 `baker.ts` / `hot-prefix.ts`、原子提交 `commit.ts`、Fork 继承 `fork-inheritance.ts`、只读分层上下文投影 `context-ledger.ts`、成本账单 `usage-ledger.ts`、无损召回 `recall.ts`）。
- `src/config.ts`、`client.js`、`locale/`：原生 Schemastery 配置 Schema、DSH Desktop 可视化配置页与中英文插件元数据。
- `templates/`：可热加载的提示词与纯 Markdown 卡片模板。
- `test/`：覆盖核心算法、真实 DSH `Session` / `dsh-system-prompt` 投影、热前缀、重力合并、Fork 继承、超级轮、崩溃恢复与配置/收据/召回筛选的自动化测试套件。

> **架构深读传送门**：如需深入查阅各层数学配额不变量、热前缀协议、系统消息重力合并形式化语义、侧车持久化格式与恢复状态机，请参阅完整设计规格书 👉 **[SPEC.md](./SPEC.md)**。
