---
name: topic-special-rules
description: On-demand stage 5 — special rules for PP / DTensor / FSDP / c10d / stacked PRs; load only the relevant section per PR
---

# Topic Special Rules

Part of the PTA Distributed Upstream Watch skill. **Loaded on demand** — when a PR touches one of the topics below, load only that topic's section, not the whole file. See [../SKILL.md](../SKILL.md) for the overall flow.

## Sections covered

- §13 Pipeline Parallel Special Rule
- §14 DTensor / DeviceMesh Special Rule
- §15 FSDP/FSDP2 Special Rule
- §16 c10d / ProcessGroup Special Rule (contains the NCCL-only four-question check, cross-referenced by skills/priority-and-action.md)
- §17 Stacked PR Rule

---

# 13. Pipeline Parallel Special Rule

For PP PRs inspect at minimum:

```text
torch/distributed/pipelining/
test/distributed/pipelining/
```

Focus on:

```text
schedule classes
_batch_p2p
stage metadata inference
shape inference
P2P ordering
send/recv ordering
batch vs individual dispatch
loss/backward scheduling
microbatch semantics
process groups
zero bubble
deadlock-sensitive paths
```

Reconstruct the full path:

```text
Schedule
   ↓
P2P decision
   ↓
P2POp construction
   ↓
_batch_p2p
   ↓
individual send/recv OR batch_isend_irecv
   ↓
ProcessGroup
   ↓
ProcessGroupHCCL
   ↓
HCCL
```

Always identify the first layer where PTA differs from upstream.

---

# 14. DTensor / DeviceMesh Special Rule

For DTensor PRs inspect:

```text
placement semantics
Shard
Replicate
Partial
redistribute
DeviceMesh
uneven shard
multi-dimensional mesh
autograd
collective lowering
graph planner
```

For testcase changes, classify each as:

```text
metadata-only
local tensor
collective
uneven collective
multi-rank
multi-dimensional mesh
backend-specific
```

Do not treat the DTensor test suite as one black box.

---

# 15. FSDP/FSDP2 Special Rule

Monitor:

```text
fully_shard
reshard
gradient communication
mixed precision
DTensor integration
state_dict
memory
overlap
compile
checkpointing
```

Special attention to:

```text
common_fsdp.py
torch.accelerator migration
PrivateUse1 instantiation
backend lookup
skip_if_lt_x_gpu
```

Ask which tests will newly execute on NPU.

---

# 16. c10d / ProcessGroup Special Rule

Always elevate PRs involving:

```text
ProcessGroup API
new virtual methods
Work semantics
timeout
abort
destroy
reconfigure
split
communicator lifecycle
backend registration
error propagation
flight recorder/debugging
```

For NCCL-only PRs, ask:

```text
Did the generic ProcessGroup contract change?
Did generic tests change?
Did Python API change?
Did backend capability expectations change?
```

Only then decide whether HCCL must follow.

---

# 17. Stacked PR Rule

PyTorch distributed work frequently lands as PR stacks.

If a PR references parent/child PRs:

```text
PR A
 ↓
PR B
 ↓
PR C
```

reconstruct the stack.

Identify:

```text
API PR
implementation PR
backend PR
test PR
cleanup PR
```

Do not recommend cherry-picking a middle PR alone.

Analyze only stacks whose members are merged into main. When a stack is partially merged, track only the merged members; unmerged members are open PRs and are not analyzed.

Output:

```text
minimal coherent backport set
dependency order
test dependency
```

---
