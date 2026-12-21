# Skills-For-PTA-Efficiency

PTA（PyTorch Ascend Adapter）方向的研究与实践文档仓库，内容包括：

- **PTA 框架研究**：torch_npu / torch_npu.distributed 源码导读、版本发布流程与 TorchComms HCCL 通信适配研究；
- **上游版本适配**：PyTorch 2.14 / 2.15 分布式特性更新对 PTA 的影响分析与适配方案；
- **TorchTitan 昇腾实践**：大模型训练框架在 Ascend NPU 上的测试验证、调试记录与问题分析。

> 分布式上游跟踪与适配 agent（distributed-upstream-watch、pta-adapt-agent）已于 2026-10-19 迁出至独立仓库 [distributed-agent-loop](https://gitcode.com/chansinging/distributed-agent-loop)，本仓库不再包含 skill 代码。

## 目录结构

```text
Skills-For-PTA-Efficiency/
├── pta/                  # PTA 框架与分布式特性研究文档
│   ├── 版本适配/          # 2.14 分布式上游 PR 适配串讲
│   ├── 2.15_release/     # 2.15 迁移差距分析、PR 清单与汇报 PPT
│   ├── dtensor/          # DTensor / FSDP2 随机数卡死问题分析
│   ├── pp/               # 流水线并行代码导读
│   ├── torchcomms/       # TorchComms HCCL 后端讲解与 RFC
│   └── release/          # PTA 发布指南与 Runbook
└── torchtitan/           # TorchTitan 昇腾 NPU 训练实践
    ├── docs/             # 训练 Infra 调研、测试指南与问题分析
    ├── k3_train/         # Kimi K3 NPU 1F1B 调试
    ├── llama3/           # Llama3-8B NPU 测试报告
    └── scripts/          # NPU workaround 与测试脚本
```

## pta/ — PTA 框架与分布式研究

| 文档 | 内容 |
|------|------|
| `版本适配/PTA_2.14_distributed_PR_walkthrough.md` | PTA 2.14 分布式上游 PR 适配串讲：entrypoints 后端发现注册、PG 创建透传 backend 等 4 个 PR 的需求分析与适配结论 |
| `2.15_release/PyTorch_2.15_NPU迁移分析.md` | PyTorch 2.14 → 2.15 RC4 更新与 Ascend NPU 迁移差距分析（数据/张量/流水/上下文/专家并行、通信、内存生命周期等风险与行动项） |
| `2.15_release/PyTorch_2.15_NPU_PR_gather.md` | 2.15 核心并行更新逐项对应的上游 PR 清单与版本/性质说明 |
| `2.15_release/*.pptx` | 2.15 并行与通信更新、torch_npu 支持度汇报材料 |
| `dtensor/qwen3_train_dtensor.md`、`dtensor/PR说明.md` | Qwen3-30B-A3B 训练卡死根因分析：FSDP2 CPU Offload 下 DTensor RNG 状态不推进，`trunc_normal_` 拒绝采样死循环；含规避方案与上游跟进 |
| `fsdp2_code_guide.md` | FSDP2 代码导读：上游 `_fully_shard` 实现分析 + PTA NPU patch 对比 |
| `pp/pipelining_code_guide.md` | `torch.distributed.pipelining` 流水线并行代码导读 |
| `torch_npu_distributed_api_reference.md` | PTA v2.12 `torch_npu/distributed/` API 参考 |
| `torchcomms/TorchWorkHCCL讲解.md` | TorchComms HCCL 异步 Work 句柄与 WorkQueue 回收机制源码讲解 |
| `torchcomms/TorchWorkHCCL_WorkQueue_RFC需求分析报告.md` | 基于 TorchComms 通信库适配 HCCL 后端的 Work / Work Queue RFC（Draft） |
| `matmul_dispatch_root_cause_report.md` | torch 2.7.1 vs 2.9.0 的 aclnnMm / aclnnMatmul 分发差异调查（已关账，含 workaround 验证） |
| `release/pta_release_guide.md` | PTA 版本发布指南：Nightly → RC → Release 全流程操作手册 |
| `release/pta_release_runbook.md` | 面向 Claude Code 的可执行发布 Runbook |
| `pta框架工程.md` | Ascend NPU kernel 接入 PyTorch 的五条通路（设备后端注册等） |
| `任务.md` | 上游 distributed PR 扫描与周报生成的规格要求（2.11/2.12/2.13/main 多版本比较模型） |

## torchtitan/ — TorchTitan 昇腾 NPU 实践

| 文档 | 内容 |
|------|------|
| `docs/Kimi_K3_training_infra_research.md` | Kimi K3 训练 Infra 深度研究：并行栈、算子、框架及向 TorchTitan / Ascend 的迁移路线 |
| `docs/DeepSeek_V4_training_infra_research.md` | DeepSeek V4 训练 Infra 深度研究：mHC、CSA/HCA、DualPipe 与 Ascend 复现路线 |
| `docs/ascend_deepseek_v3_fsdp_ep_test_guide.md` | 910B 上 DeepSeek V3 FSDP+EP 测试完整流程：数据准备、运行、性能指标与精度验证 |
| `docs/npu_p2p_memory_leak_analysis.md` | Pipeline P2P 显存泄漏分析：HCCL `dist.irecv` buffer 引用导致逐步泄漏 |
| `k3_train/DEBUG_REPORT_kimi_k3_npu_1f1b*.md` | Kimi K3 1F1B 在 8×910B2 上的调试记录：修复 14 个问题后训练完整跑通 |
| `k3_train/Kimi_K3_8Node_64Rank_NPU_Bringup_20261115.md` | 八机 64 卡（dp_shard 32 × PP 2，EP 4）迁移与跑通报告：triton-ascend 宿主机依赖、64 卡 HCCL 与 PP 卡死根因、干净重启检查单、日志路径与 10 步正式任务的可行性评估 |
| `k3_train/Kimi_K3_GraphPP_Comparison_20261221.md` | Kimi K3 7B GraphPP 对比实验报告：Eager PP vs GraphPP 50 步验收（+11.6% MFU、-13.0% 显存），以及同 8 卡严格对照 Graph FSDP8+EP8+GA4 vs GraphPP（36.42% vs 32.23% MFU、纯 PP2 省 -40.8% 活跃显存）与 4 卡弱扩展五组 Profiling 拆解 |
| `llama3/llama3_npu_test_report.md` | Llama3-8B 训练测试用例报告：A2 / A5 平台 5 种并行配置，定位 13 项缺陷 |
| `scripts/_npu_workarounds.py` | NPU 适配补丁集合（A2 平台 6 项 patch，含加载自检标记） |
| `scripts/run_qwen3_reshard_test.sh` | Qwen3 reshard 测试脚本 |

## 相关仓库

| 仓库 | 说明 |
|------|------|
| [distributed-agent-loop](https://gitcode.com/chansinging/distributed-agent-loop) | PyTorch distributed 上游跟踪与 PTA 适配 agent（自本仓库迁出） |

## 说明

- 仓库内容为研究 / 分析文档，版本基线与固定提交 SHA 以各文档内标注为准。
- 文档随研究进展持续更新。
