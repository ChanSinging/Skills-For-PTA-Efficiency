# PTA 自主适配 Agent

每周自主将 PyTorch distributed 上游变更适配到 NPU(Ascend)。本 skill 消费
[distributed-upstream-watch](../distributed-upstream-watch/SKILL.md) 的周报,把 PTA action 规划成任务,
升级基线、backport/适配 PR、启用测试、对齐构建与依赖版本——全部在 NPU 机器上执行。PR 按处理方案分流:
只更新测试用例、或新增非测试代码但 NPU 原生适配(无需在 `torch_npu/csrc/distributed` 新增功能、无需在
`torch_npu/distributed` 新增/修改用例)的,只运行一遍对应用例并输出结论,不建分支、不提交代码;确实
需要 NPU 适配(打 patch、新增代码/用例)的才建分支。每周交付物是一组本地 `adapt/*` 分支(适配类任务)
加每周一个报告目录(周报 + 每个执行任务的转测文档),在唯一的人工审批点交给人(agent 永不 push、永不创建 PR)。

## 快速开始

前置条件:

- **Claude Code**,skill 目录可用(以 `/pta-adapt-agent` 调用)。
- **NPU 机器**:已安装 CANN 且 `npu-smi info` 可见 NPU 卡;`env_check.py` 必须通过卡数/版本检查。
- **会话启动时导出 `PTA_AGENT_ROOT`** —— 运行时根目录(本仓库的 `.pta_adapt_agent/` 目录)的绝对路径,例如 `export PTA_AGENT_ROOT="$(pwd)/.pta_adapt_agent"`。所有运行时产物都在它之下,每个阶段都以绝对路径传给工具(SKILL.md §1)——S3/S4 在 fork clone 内执行,相对路径会解析到错误目录。
- **pytorch fork + torch_npu checkout** —— 每周工作的运行仓库(路径在首次构建 pilot 时持久化到 `$PTA_AGENT_ROOT/build_cmd.sh`;见 `skills/baseline-and-build.md` §4.2)。
- **`PTA_BUILD_CMD` 配方** —— `tools/build.sh` 从 `PTA_BUILD_CMD` 环境变量读取构建命令,未设置时以 `ERROR: PTA_BUILD_CMD not set` 退出(exit 1);可用的配方按机器持久化在 `$PTA_AGENT_ROOT/build_cmd.sh`(见 `skills/baseline-and-build.md` §4)。

调用每周运行:

```
"/pta-adapt-agent for week 2026-08-16"
```

周标签即报告日期戳——agent 消费 `.pta_upstream_watch/report_2026-08-16.md`,状态写入
`$PTA_AGENT_ROOT/state.json`,产出 `$PTA_AGENT_ROOT/plan_2026-08-16.md` 和
`$PTA_AGENT_ROOT/reports/2026-08-16/` 报告目录(周报 `report_2026-08-16.md` + 每个执行任务一份
转测文档 `report_2026-08-16_<pr>.md`)。

## 首次运行(Dry Run)

首次运行必须是 `--dry-run` 方式:agent 只完成 S1-S2 并打印任务计划——不构建、不测试
(SKILL.md §4)。人工确认计划后,才运行完整循环(S3-S6):基线升级/构建、逐 PR 适配、验证、转测文档生成。

## 服务器部署与实施

pta-adapt-agent 不是常驻服务——它是 Claude Code skill(规则 + 一组 python/bash 工具),以交互会话运行在
NPU 机器上。"自主"指 agent 在会话内自主决策与执行;每轮保留两处人工把关:① dry-run 计划评审
(逐条放行 "Held for human review" 区的 gap PR),② 报告目录(周报 + 转测文档集)+ `adapt/*` 分支 diff 终审。
agent 永不 push、永不创建 PR,推送与合入由人完成。

### 1. 前置条件

- Linux NPU 机器:CANN 已装,`npu-smi info` 可见卡;python3(工具单元测试需 pytest)
- Claude Code:按官方方式安装并登录(需能访问 Anthropic API;服务器无外网则不可行)
- 网络:能拉取 pytorch fork / 上游代码

### 2. 安装(目录拷贝,非软链)

skill 全部文件已入库,服务器直接 clone 本仓库即可,无需手工传输:

```bash
git clone https://gitcode.com/chansinging/Skills-For-PTA-Efficiency.git
mkdir -p ~/.claude/skills
cp -r Skills-For-PTA-Efficiency/pta-adapt-agent/           ~/.claude/skills/pta-adapt-agent/
cp -r Skills-For-PTA-Efficiency/distributed-upstream-watch/ ~/.claude/skills/distributed-upstream-watch/
```

- 本仓库是 source of truth,skill 更新后重新拷贝覆盖。
- `distributed-upstream-watch` 一并安装——agent 按它的周报格式解析。
- clone 自带 `.pta_upstream_watch/` 周报与 `.pta_adapt_agent/` 干跑种子(plan/state 已 git 跟踪),无需额外导入。

### 3. 首次上线前:核对代码仓前提

Ascend/pytorch master 实为 TorchNPU 适配器仓库——不含 `torch/` 源树,torch 是 pip 依赖,
`test/` 是裁剪后的 NPU 测试树。S4 的 backport/adapt 落点与测试树与之强相关,**首次运行前须与 agent
确认 `$PTA_TORCH_FORK_DIR` 指向的目标树形态**,再进入首次构建。

### 4. 会话启动(每次运行前)

```bash
cd <本仓库 clone 根目录>
source <CANN 环境脚本>              # 如 /usr/local/Ascend/ascend-toolkit/set_env.sh
export PTA_AGENT_ROOT="$(pwd)/.pta_adapt_agent"   # 绝对路径,必须(见 SKILL.md §1)
npu-smi info
python pta-adapt-agent/tools/env_check.py   # 必须通过卡数/版本检查
git -C "$PTA_TORCH_FORK_DIR" config user.email   # 必须非空:adapt 分支的提交依赖 git 身份
```

### 5. 首次运行:dry-run → S3 构建 pilot → 例行周运行

1. **dry-run**:`"/pta-adapt-agent for week <日期>"`——agent 只走 S1-S2,打印任务计划,不构建不测试。
   人工评审 `plan_<week>.md`:Execution queue 区确认顺序与每条的处理方式(branch 列 `—` = 仅验证,
   分支名 = 需适配;表下方 legend 给出逐条判据),"Held for human review" 区的
   PTA master 测试文件缺失 PR 逐条放行或搁置(agent 不会自行放行)。
2. **S3 首次构建是 pilot**(人工协助步骤):与 agent 协作把可用构建命令写入
   `$PTA_AGENT_ROOT/build_cmd.sh`(`PTA_TORCH_FORK_DIR` / `PTA_TORCH_NPU_DIR` /
   `PTA_BUILD_CMD_TORCH_FORK` / `PTA_BUILD_CMD_TORCH_NPU`)并本地 commit;之后每周
   `source` 该文件,不再重探。注意 state.json 的 `baseline.tag` 是引导值,首次部署**必须强制跑
   pilot 构建**,不要被 tag 相等判断跳过。
3. **例行周运行**:全量 `"/pta-adapt-agent for week <日期>"`(S3-S6)。S4 先做处理分流:PR 只更新
   测试用例、或新增非测试代码但 NPU 原生适配时走 **verify**——只运行一遍对应用例、输出结论,
   不建分支、不提交代码;确实需要 NPU 适配时走 **adapt**——`adapt_pr.sh` 建分支、打 patch、
   提交代码 → 构建 → `run_tests.py`(等卡、写 result.json)。S6 产出
   `$PTA_AGENT_ROOT/reports/<week>/` 报告目录(周报 `report_<week>.md` + 每个执行任务一份
   转测文档 `report_<week>_<pr>.md`)+ `adapt/*` 分支清单。终审后由人推送/建 PR。

### 6. 周报与状态同步

- 周报在 dev 机由 distributed-upstream-watch 生成后 **commit + push**,服务器 `git pull` 即同步;
  REPORT_PATH 默认取最新 `report_*.md`——会话在仓库根目录启动即自动命中,无需额外导入。
- **state 只在服务器跑**:`$PTA_AGENT_ROOT/state.json` 记录已执行任务与基线 tag,dev 机与服务器
  各跑一份会导致状态分叉;dev 机的 `.pta_adapt_agent/` 仅作参考。

## 目录结构

| 路径 | 用途 |
|------|------|
| `SKILL.md` | 编排器入口——使命、6 阶段流程、交叉引用、调用方式、安全边界 |
| `README.md` | 本文件——快速开始与结构说明 |
| `skills/task-planning.md` | S1-S2:解析周报 → 任务、对 state 去重、排序、产出 `plan_<week>.md` |
| `skills/baseline-and-build.md` | S3:基线判定(`BASELINE_READY`/`BASELINE_FAILED`)、环境预检、构建、DEP_CHECK |
| `skills/per-pr-iteration.md` | S4:逐 PR 工作单元循环(adapt_pr.sh)、失败分类、尝试计数、验证分层 |
| `skills/output-and-report.md` | S5-S6:逐任务收尾、state 合并、周报与转测文档生成(每周一份周报 + 每执行任务一份转测文档)、分支清单、人工交接 |
| `skills/failure-and-gate.md` | 共享失败处理表 + 安全硬规则 + 尝试上限(全阶段) |
| `reference/action-task-mapping.md` | PTA action → 任务类型映射(S1 权威) |
| `tools/env_check.py` | 环境自检(CANN/NPU/版本) |
| `tools/build.sh` | 基线构建入口(分支 checkout、日志、错误摘要;`PTA_BUILD_CMD`) |
| `tools/adapt_pr.sh` | 单 PR 工作单元:adapt(分支 → apply+提交 → 构建 → 测试)/ verify(临时套用测试补丁 → 跑一遍 → 还原;无分支、无提交)→ result.json |
| `tools/run_tests.py` | NPU pytest 运行器(JUnit XML + 结果 JSON、等卡) |
| `tools/report_gen.py` | 周报 + 转测文档生成器(每周一个报告目录:周报全自动渲染;每执行任务一份转测文档,机器字段自动填 + S6 槽位) |
| `tools/tests/` | 工具单元测试 + fixture |

## 与 distributed-upstream-watch 的关系

本 skill **消费** [distributed-upstream-watch](../distributed-upstream-watch/SKILL.md) 的周报——
`.pta_upstream_watch/report_<date>.md` 是 S1-S2 的主输入,也是 S3-S6 的基线/验证权威。
它**不**替代该 skill:distributed-upstream-watch 仍负责每周上游扫描与 PTA action 分类;
适配 agent 在 NPU 机器上执行这些动作。

测试文件在 PTA fork master 缺失的 PR 会在周报中被标记 `PTA_MASTER_TEST_GAP`;S1-S2 将其挡在执行队列之外
(plan 的 "Held for human review" 区),直到人工在计划评审时放行。
