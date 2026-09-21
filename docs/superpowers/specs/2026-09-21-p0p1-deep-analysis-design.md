# P0/P1 PR 深度分析功能设计(distributed-upstream-watch stage 6.5)

**日期**: 2026-09-21
**作者**: brainstorming 会话
**状态**: 设计(待用户审阅)

## 1. 目标

为 distributed-upstream-watch 新增 P0/P1 PR 深度分析能力:对定级为 P0/P1 的上游 PR,产出单 PR 深度分析文档,回答四个问题——

1. 该 PR 的实现与功能是什么(语义级,非 diff 复述);
2. 如何在 torch-npu 上适配;
3. 是否需要修改 PTA 源码(torch_npu),改哪里;
4. 是否需要新增测试用例函数,新增哪些。

现状:周报 §27 的 Deep dive 标签对 P0/P1 只有紧凑摘要(变化、exists-in-baseline、受影响组件、前置检查),不到文件/函数级;pr_notes/ 只存富化笔记。开发者拿到周报后仍需自行重读上游 PR、定位 torch_npu 代码。

## 2. 约束(来自 brainstorming)

- **输出载体**:独立文件 `.pta_upstream_watch/deep_analysis/<PR>.md`;周报 Deep dive 标签保留紧凑摘要并新增链接行。报告不膨胀。
- **事实依据**:必须读本地 torch_npu 源码(Ascend/torch_npu checkout);适配方案必须引用实际源码位置与现有实现;**禁止凭模型记忆推断 torch_npu 内部实现**。源码不可得时不产出文件级结论(严格模式,不降级为方向性猜测)。
- **交付深度**:文件/函数级清单——适配方案落到具体 torch_npu 文件、函数、修改点描述;测试建议给出函数名清单 + 每个函数验证什么 + 放哪个文件 + world_size + 验证层。**不含代码草稿**(代码留给 pta-adapt-agent/开发者)。
- **触发时机**:周扫自动(本周新出现的 P0/P1)+ 按需补做(watchlist 触发条件激活的旧 PR、PARTIAL 重做、人工指定历史 PR)。
- **下游衔接**:深度分析文件用与周报一致的双语锚点标题做机器解析锚点,为 pta-adapt-agent 未来直接消费预留;**本期不改 pta-adapt-agent**(它继续只读周报)。
- **语言规则**:skill 规则文件英文;deep_analysis/ 运行数据中文正文 + 英文锚点(同周报规范)。

## 3. 选型

**采纳方案 A**:新增子技能 `skills/deep-analysis.md` 作为 stage 6.5(定级之后、报告之前)。

否决的备选:

- **方案 B(扩展现有文件)**:深度分析程序塞进 stage 4 impact-analysis.md 不可行——stage 4 在定级之前运行,此时还不知道谁是 P0/P1;§27 已是最大节。
- **方案 C(模板入 reference/)**:深度分析的核心是**程序**(如何用 torch_npu 源码佐证结论),不是查表;reference/ 惯例是查找表(path-to-module、action-enum)。模板与证据规则分离易失配。

## 4. 设计

### 4.1 触发面与执行位置

执行流程变为 `1 → 2 → 3 → 4 → 5(按需) → 6 → 6.5 → 7`。stage 6.5 定名 **Deep Analysis (P0/P1)**。

触发面两种:

1. **周扫自动**:本周窗口内首次进入 `seen_prs` 且定级 P0/P1 的 PR。已有深度分析且无实质变化的旧 P0/P1 不重做,周报只引用旧文件;**实质变化**沿用 §25 re-report 条件清单(代码/测试实质变化、优先级变化、依赖合入、release 目标变化、PTA action 变化、main 语义演进),满足任一条则重做并记 `supersedes:` 行。
2. **按需补做**:`/distributed-upstream-watch deep-analyze <PR-number>`。覆盖:watchlist 中触发条件激活的旧 PR(基线升级、依赖合入)、上次 PARTIAL 的重做、人工指定的任意历史 PR。补做走同一子技能与模板;覆写前先对比旧版结论,文件头记 `supersedes:` 行。

### 4.2 必需输入与源码落地

- **torch_npu 源码 checkout**:`PTA_TORCH_NPU_DIR` 环境变量(与 pta-adapt-agent 同名变量),指向 Ascend/torch_npu checkout。未设置时按 §29 部署契约尝试一次性浅克隆 `git clone --depth 1`(master)到默认位置 `.pta_upstream_watch/checkouts/torch_npu/`,路径写回 `state.json`;克隆失败按 §4.6 SOURCE_ACCESS_BLOCKED 处理。
- **PR 完整 diff**:GitHub API patch 通道复用(§31);基线源码对照复用 `git show <baseline_commit>:<file>` 通道。
- **既有产物**:`pr_notes/<PR>.md`、stage 4-6 的 PTA impact / priority / action 结论——深度分析在其上加深,不重复。

### 4.3 证据规则(子技能核心质量约束)

- 每条"torch_npu 需要改文件 X 的函数 Y"结论必须引用实读源码位置(路径 + 函数名 + 现状一句话)。
- 每条"需要新增测试函数"结论必须说明验证的上游语义、现有测试为何不覆盖(读完 diff 中全部新增/变更测试函数后才能下结论)。
- 文件头 `DEEP_ANALYSIS_STATUS` + `ANALYSIS_DEPTH` 标记供机器与人核查,二者配对:`SUCCESS`↔`ANALYSIS_DEPTH: FULL`,`PARTIAL`↔`ANALYSIS_DEPTH: LIMITED`;`SOURCE_ACCESS_BLOCKED` 时只产出存根文件(元信息 + 阻断原因 + Watch next 延期记录),不产出 Adaptation Plan 节。

### 4.4 输出模板

`.pta_upstream_watch/deep_analysis/<PR>.md`,中文正文 + 英文锚点(与周报同规范):

```markdown
# 深度分析 #<PR>: <PR 标题> (Deep Analysis)

> DEEP_ANALYSIS_STATUS: SUCCESS | PARTIAL(缺项列表) | SOURCE_ACCESS_BLOCKED
> ANALYSIS_DEPTH: FULL | LIMITED
> analyzed_at: YYYY-MM-DD | supersedes: (按需补做时,旧版结论一句话 + 差异)

## 元信息 (Meta)
priority / pta_action(承 stage 6)/ first_seen / torch_baseline_tag / 上游引入版本

## 实现与功能解读 (Implementation Analysis)
- 动机:解决什么问题,谁需要它
- 旧行为 → 新行为:语义级对照
- 实现机制:关键改动如何工作——分发路径/契约变化/调用链
  (PR 涉及 torch.distributed API 时,含 analyze-distributed-api 的算子拆解结论)
- 关键文件与函数:| 文件 | 函数/类 | 改动作用 |(从 diff 提取,非 PR 描述)
- 引入版本与依赖:stack 关系、依赖 PR 清单

## torch_npu 适配方案 (Adaptation Plan)
- PTA 源码是否需要修改: YES / NO / PARTIAL   ← 显式判定行,机器可解析
  - 依据:torch_npu 现状(引用实读源码位置)
- 修改清单(YES/PARTIAL 时):
  | torch_npu 文件 | 函数/类 | 修改内容 | 理由 | 源码依据 |
- 依赖的 HCCL/CANN 能力:算子/版本要求,当前 CANN 是否具备
- 前置条件:基线升级 / 依赖 PR / 后端注册等
- 不适配的后果:什么会坏、什么会静默 skip
- 兼容性风险:BC break / 序列化 / checkpoint 兼容

## 测试用例分析 (Test Analysis)
- 是否需要新增测试用例函数: YES / NO       ← 显式判定行,机器可解析
- 上游测试变更:| 测试文件 | 新增/变更函数 | 验证什么 |
- PTA master 测试文件缺口:承 Stage 2.5 的 PTA_MASTER_TEST_GAP 状态
- 新增测试函数清单(YES 时):
  | 测试函数名 | 验证的上游语义 | 放入哪个文件 | world_size | 验证层 |
- impl↔test 依赖:哪个实现必须先落地哪个测试才能跑

## 结论与验证 (Conclusion and Validation)
- recommended action(枚举值,同 reference/pta-action-enum.md)
- Validation:Layer 1-4 清单(周报同格式,agent 可直接消费)
- 遗留问题与假设
```

与周报 Deep dive 标签的分工:周报 Deep dive 保留现有紧凑摘要,新增一行 `Deep analysis: deep_analysis/<PR>.md` 链接;完整论证只进深度分析文件,不重复。

### 4.5 文件改动清单

| 文件 | 改动 |
|---|---|
| `distributed-upstream-watch/skills/deep-analysis.md` | **新建**,承载 §35-§39:§35 触发面;§36 必需输入与源码落地规则;§37 分析程序(实现→适配→测试,含证据规则);§38 输出模板;§39 失败处理与质量线 |
| `distributed-upstream-watch/SKILL.md` | §3 流程表插入 6.5 行;§4 横切约定加 deep_analysis/ 输出目录;§6 加载顺序更新;frontmatter description 增加 deep-analysis 触发词 |
| `distributed-upstream-watch/skills/validation-output-state.md` | §25 状态树加 `deep_analysis/` 目录 + per-PR 字段 `deep_analysis: {status, analyzed_at, depth}`;§27 Deep dive 标签规则加 `Deep analysis:` 链接行;§32 状态更新规则加保留 deep_analysis 文件;§34 质量线加深度分析三问 |
| `distributed-upstream-watch/skills/priority-and-action.md` | §18 末尾交叉引用:P0/P1 定级后进入 stage 6.5 |
| `.pta_upstream_watch/state.json`(运行数据) | 首次 6.5 运行时为新分析 PR 写入 `deep_analysis` 字段;旧 PR 按需补做时补写 |
| `distributed-upstream-watch/README.md` | 执行流程表加 6.5 行、输出文件表加 deep_analysis/、新增"P0/P1 深度分析"关键概念小节、按需调用方式 |
| `distributed-upstream-watch/SECTION_INVENTORY.md` | 追加 §35-§39 行(标注 new,非迁移) |

**明确不做**:pta-adapt-agent 本身不改;不含代码草稿;不新增流水线脚本(skill 维持规则书形态,AI 是主分析者)。

### 4.6 失败处理(§39,均不阻断周扫)

- torch_npu 源码不可得 → `DEEP_ANALYSIS_STATUS=SOURCE_ACCESS_BLOCKED`,不产出任何文件级适配结论;该 PR 进 Watch next,触发条件"torch_npu checkout 可用"。
- 部分证据缺失(HCCL 版本未知等)→ `PARTIAL(缺项名)`,受影响结论标 UNKNOWN,不得冒充完整。
- 基线未知 → 沿用现有 BASELINE_UNKNOWN 规则,适配-基线对照省略并标注。
- 按需重做 → 覆写前 diff 旧版结论,文件头记 `supersedes:` 行。

### 4.7 质量线(§34 追加三问)

```text
PTA 开发者能否不重读上游 PR、只凭此文件开工(改哪个文件、哪个函数、怎么改)?
每条 torch_npu 结论是否都有实读源码佐证?
每个建议的测试函数是否都说清了验证什么、为何现有测试不覆盖?
```

## 5. 验收标准

1. 下次周扫描对新出现的 P0/P1 自动生成 `.pta_upstream_watch/deep_analysis/<PR>.md`,四节锚点齐全,两个显式判定行存在。
2. 周报对应 PR 的 Deep dive 摘要下出现 `Deep analysis:` 链接行。
3. `deep-analyze <PR>` 按需补做可运行,重做时带 `supersedes:` 行。
4. 无 torch_npu checkout 的环境下,周扫仍端到端完成,深度分析标 SOURCE_ACCESS_BLOCKED 并进 Watch next。
5. state.json 对已分析 PR 带 `deep_analysis` 字段。
