# pta-distributed-upstream-watch

每周扫描合入 `main` 的 PyTorch distributed PR;划分 P0–P3 优先级、决定 PTA action、产出周报。规则书型 skill(无流水线脚本)——AI 是主分析者。

## 目录结构

```
distributed-upstream-watch/
├── SKILL.md                              # 主入口:使命、版本模型、执行流程、子技能索引
├── README.md                             # 本文件
├── skills/
│   ├── scope-and-discovery.md            # 阶段 1:监控范围、上游信号、候选 PR 发现(§1-5)
│   ├── enrichment-and-dependency.md      # 阶段 2:PR 富化、实现↔测试依赖 Steps A-F、PTA master 测试文件缺失检测(§6-7,含 §6.5)
│   ├── testcase-and-drift.md             # 阶段 3:测试用例分类(8 类)+ 基线漂移(§8-9)
│   ├── impact-analysis.md                # 阶段 4:PTA 影响、PrivateUse1/OOT、能力矩阵(§10-12)
│   ├── topic-special-rules.md            # 阶段 5(按需):PP / DTensor / FSDP / c10d / 堆叠 PR(§13-17)
│   ├── priority-and-action.md            # 阶段 6:P0-P3 优先级、Impact Score、action、回植(§18-22)
│   ├── deep-analysis.md                  # 阶段 6.5:P0/P1 深度分析——实现解读、适配方案、测试函数清单(§35-39)
│   └── validation-output-state.md        # 阶段 7:验证、输出、状态、去重、报告格式、部署、质量线(§23-34)
└── reference/
    ├── path-to-module.md                 # 路径前缀 → 模块映射(§17 PR 变更分类使用)
    ├── search-queries.md                 # GitHub 搜索查询模板(自 §5 抽出)
    └── pta-action-enum.md                # PTA action 允许值(自 §20 抽出)
```

旧单文件 skill `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md` 保留为 `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.legacy.md`,保留一个周扫周期后删除。

## 与部门 `pytorch-pr-analysis` skill 的差异

| 维度 | 本 skill | 部门 `pytorch-pr-analysis` |
|------|----------|---------------------------|
| 范围 | 仅 distributed PR | 全量 PyTorch PR |
| 形态 | 规则书(AI 驱动) | 流水线(脚本门控,Step 0→6) |
| 输出 | Markdown 周报 + 持久化状态 | Excel + 飞书文档 |
| 优先级模型 | P0 / P1 / P2 / P3 + Impact Score | impact_tag L0-L4 + H/M/L |
| 脚本 | 无 | `fetch_prs.py`、`merge_analysis.py`、`generate_excel.py` 等 |
| 频率 | 每周 | 可配置(支持每日) |

本 skill 聚焦 distributed 专属契约分析(ProcessGroup、c10d、FSDP、DTensor、PP)以及部门 skill 不提供的 P0–P3 优先级模型。

## 快速开始

### 1. 安装 Skill

将本目录放到 Claude Code 可发现的位置,或直接引用:

```
distributed-upstream-watch/SKILL.md
```

### 2. 配置 GitHub 访问

周扫描需要 `GITHUB_TOKEN` 环境变量(或 `.claude/settings.local.json` 权限规则)来经 GitHub API 拉取 PR 与文件。查询模板见 `reference/search-queries.md`。

### 3. 运行周扫描

在仓库根目录打开 Claude Code,带扫描窗口调用:

```
/distributed-upstream-watch for the week of 2026-08-06 ~ 2026-08-14
```

Claude 加载 `SKILL.md`,按序走完 8 个阶段子技能。产出入在 `.pta_upstream_watch/` 下。

按需对历史 P0/P1 补做/重做深度分析:

```
/distributed-upstream-watch deep-analyze 196651
```

## 执行流程

| 步骤 | 子技能 | 输出 |
|------|--------|------|
| 1 | `skills/scope-and-discovery.md` | 候选 PR 全集 |
| 2 | `skills/enrichment-and-dependency.md` | 富化记录 + 实现/测试配对(含 §6.5 缺失检测) |
| 3 | `skills/testcase-and-drift.md` | 测试用例分类 + 漂移清单 |
| 4 | `skills/impact-analysis.md` | PTA 影响 + PU1 影响 + 能力矩阵 |
| 5 | `skills/topic-special-rules.md`(按主题按需) | 主题专属判定 |
| 6 | `skills/priority-and-action.md` | P0-P3 + action + 回植 |
| 6.5 | `skills/deep-analysis.md` | P0/P1 深度分析文件(`deep_analysis/<PR>.md`) |
| 7 | `skills/validation-output-state.md` | 周报 + 持久化状态 |

步骤 5 **按需加载**——仅当 PR 触及 PP / DTensor / FSDP / c10d / 堆叠 PR 领地时,且只加载该文件的相关小节。

步骤 6.5 仅对本周窗口内新出现(或触发重做)的 P0/P1 运行;历史 P0/P1 可用 `/distributed-upstream-watch deep-analyze <PR号>` 按需补做,重做会覆写旧文件并记 `supersedes:` 行。

## 输出文件

所有运行时数据在 `.pta_upstream_watch/` 下(不在 skill 目录内——那边是 skill 内容,这边是数据)。

| 文件 | 说明 |
|------|------|
| `.pta_upstream_watch/state.json` | 持久化状态:`seen_prs`、`watchlist`、基线信息、`test_file_gap` 缺失字段、`torch_npu_checkout` 路径、已分析 PR 的 `deep_analysis` 状态(status / analyzed_at / depth) |
| `.pta_upstream_watch/pr_notes/{pr_number}.md` | 单 PR 富化笔记(文件清单、正文摘录、设计笔记) |
| `.pta_upstream_watch/deep_analysis/{pr_number}.md` | P0/P1 深度分析:实现与功能解读、torch_npu 适配方案(含"PTA 源码是否需要修改"判定行)、测试用例分析(含"是否需要新增测试函数"判定行) |
| `.pta_upstream_watch/checkouts/torch_npu/` | 深度分析用的 torch_npu 浅克隆(`PTA_TORCH_NPU_DIR` 未设置且无历史 checkout 时一次性创建) |
| `.pta_upstream_watch/report_{YYYY-MM-DD}.md` | 周报(中文) |

## 关键概念

### P0–P3 优先级模型

| 优先级 | 含义 | 动作 |
|--------|------|------|
| **P0** | 破坏 PTA 构建/导入/运行时、变更 ProcessGroup 契约、变更分布式正确性、发布阻塞项 | 本周内定 owner + 适配决策 |
| **P1** | 新 PP/FSDP2/DTensor 特性、显著测试扩展、设备无关测试基础设施 | 纳入当前版本规划 |
| **P2** | 性能优化、NCCL 专属特性、诊断、边角正确性 | 选择性回植 / 评估 |
| **P3** | 格式化、非功能性清理、CUDA/NCCL 专属优化、原型 | 观察 |

完整条件清单与可选 Impact Score 公式见 `skills/priority-and-action.md`。

### 范围排除(§3.0.1)

通过路径门(§3.0 成员资格)后,以下三类 PR 仍被剔除——不分析、不入 `state.json` / `pr_notes` / 报告正文,只出现在报告漏斗计数与 Misc 上下文列表:

| 类别 | 判定方式 | 边界 |
|------|----------|------|
| E1 测试类 | 纯路径:全部改动文件在 `test/` 或 `torch/testing/_internal/` 下 | 实现+测试成对的 PR 不受影响;纯测试 PR 全剔除 |
| E2 其他后端 | 路径模式 + 标签 + 内容判断:ROCm/HIP、XPU、MPS、MTIA、HPU 专属改动 | CUDA/NCCL/NVSHMEM、openreg/OOT、Gloo/MPI/UCC 保留;含通用契约改动即保留 |
| E3 文档类 | 纯路径:全部文件在 `docs/` 下或以 `.md` / `.rst` 结尾 | `.py` docstring-only 改动不算文档类 |

组合规则:只要有任何一个文件不属于 E1∪E2∪E3(通用路径、CUDA 路径等),PR 保留。剔除在 Stage C 执行(位于合入验证之前,被剔 PR 的合入状态未知)。规则自 2026-10-10 起从下一次扫描生效,历史报告与 `state.json` 不追溯。

### NCCL-only 四问检查

看起来 NCCL-only 的 PR,升级到 P2 以上之前先过四问:

1. 通用 ProcessGroup 契约变了吗?
2. 通用测试变了吗?
3. Python API 变了吗?
4. 后端能力预期变了吗?

四问全"否" → 仅观察。任一"是" → HCCL 可能需要跟随。规则在 `skills/topic-special-rules.md` c10d 小节。

### PTA master 测试文件缺失检测(Stage 2.5,周报 Test File Gaps 节)

对周报列出的每个 PR,扫描检查其测试域改动文件(`test/`、`torch/testing/_internal/`)在对应参照树中是否存在——**双参照**(Ascend/pytorch master 为 TorchNPU 适配器仓库,不含 `torch/` 源码):`test/` 路径查 **Ascend/pytorch master**(PTA 自身测试树);`torch/testing/_internal/` 路径查**上游 pytorch baseline commit**(基线源码,patch 落点)。文件缺失即给该 PR 标记 `PTA_MASTER_TEST_GAP`(周报 Test File Gaps 节 + 行级标记):该 PR 需开发者人工 review,且周报导入 pta-adapt-agent 前须再次人工 review——agent 会把这类任务挡在执行队列外,直到人工在计划评审时放行(pta-adapt-agent/skills/task-planning.md §2.6)。检查失败按 fail-safe 处理:视同测试文件缺失。

### PR 变更分类(周报 PR Change Classification 节)

周报中点名的每个 PR 都在变更分类表占一行,按"改了什么"(原生代码 / 测试用例 / 二者兼有 / 仅文档)与所属模块分类。分类标记的是**改动内容**,不是 PTA 相关性——标为"原生代码"的 CUDA/NCCL 实现文件仍需过四问检查才能定 HCCL 是否跟随。使用 `reference/path-to-module.md`。

### P0/P1 深度分析(Stage 6.5)

对每周新出现的 P0/P1,在定级(stage 6)之后、周报(stage 7)之前,逐 PR 产出深度分析文件 `.pta_upstream_watch/deep_analysis/<PR>.md`,回答四个问题:

1. 该 PR 的实现与功能(语义级解读 + 关键文件/函数表,含 torch.distributed API 的通信原语拆解);
2. torch_npu 适配方案(修改清单:文件 / 函数 / 修改内容 / 理由 / 源码依据);
3. **PTA 源码是否需要修改**(显式判定行 `PTA source modification required: YES / NO / PARTIAL`);
4. **是否需要新增测试用例函数**(显式判定行 `New test functions required: YES / NO`;YES 时给出函数名 / 验证语义 / 目标文件 / world_size / 验证层清单)。

硬约束:适配结论必须引用**实读**的 torch_npu 源码(解析顺序:`PTA_TORCH_NPU_DIR` 环境变量 → `state.json` 记录的历史路径 → 一次性浅克隆到 `.pta_upstream_watch/checkouts/torch_npu/`);禁止凭记忆推断 torch_npu 内部实现。源码不可得时标 `SOURCE_ACCESS_BLOCKED`,只产出存根文件,该 PR 进周报 Watch next。周报对应结论保留紧凑 Deep dive 摘要并新增 `Deep analysis:` 链接行,完整论证只在深度分析文件,不重复。规则见 `skills/deep-analysis.md`(§35-39)。

## 横切约定

- **NCCL-only 四问检查**:在 `skills/topic-special-rules.md` c10d 小节;被 `skills/priority-and-action.md` 与 `skills/validation-output-state.md` 交叉引用。
- **PR 变更分类**:在 `skills/validation-output-state.md` 周报格式中;使用 `reference/path-to-module.md`。
- **PTA action 枚举**:在 `reference/pta-action-enum.md`;由 `skills/priority-and-action.md` 消费。
- **语言规则**:skill 规则文件(`SKILL.md`、`skills/`、`reference/`)全英文(agent 契约文本);`README.md` 为中文(面向开发者);`.pta_upstream_watch/` 周报保持中文。

## 迁移历史

2026-08-17 从 1998 行单文件 skill(`pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.md`,34 节)重构为当前多文件形态。设计 spec:`docs/superpowers/specs/2026-08-17-pta-skill-restructure-design.md`。实现计划:`docs/superpowers/plans/2026-08-17-pta-skill-restructure.md`。

旧单文件保留为 `pta/PTA_PyTorch_Distributed_Upstream_Watch_SKILL.legacy.md`,待下一次周扫描确认重构后 skill 产出等价报告后删除。
