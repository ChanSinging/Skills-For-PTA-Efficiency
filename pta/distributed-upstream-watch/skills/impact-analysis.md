---
name: impact-analysis
description: Weekly scan stage 4 — PTA impact analysis, PrivateUse1/OOT backend rule, capability matrix
---

# Impact Analysis

Part of the PTA Distributed Upstream Watch skill. Loaded in execution-flow order; see [../SKILL.md](../SKILL.md) for the overall flow.

## Sections covered

- §10 PTA Impact Analysis (semantic / backend-adaptation / test-exposure / compatibility)
- §11 PrivateUse1 / OOT Backend Special Rule
- §12 Capability Matrix

---

# 10. PTA Impact Analysis

Evaluate every important PR across four dimensions.

## 10.1 Semantic impact

Does it change:

```text
public Python API
ProcessGroup contract
collective behavior
P2P behavior
Work/Future semantics
async behavior
timeout/error behavior
destroy semantics
DeviceMesh
DTensor placement
PP schedule
FSDP communication
autograd semantics
distributed compile correctness
```

## 10.2 Backend adaptation impact

Does PTA/ProcessGroupHCCL require:

```text
new virtual method
new ProcessGroup option
new op registration
new collective
new P2P path
new backend dispatch
PrivateUse1 registration
stream/event integration
groupStart/groupEnd adaptation
error-code mapping
memory/layout support
uneven collective support
new capability declaration
```

## 10.3 Test exposure impact

Ask:

```text
Did the PR add tests?
Did it remove skips?
Did it instantiate PrivateUse1?
Did CUDA-only helpers become accelerator-generic?
Did world_size/topology change?
Did timeout assumptions change?
Did a multiprocess test become active?
Did capability gating change?
```

Primary question:

> Which tests will start running on PTA after this PR?

## 10.4 Compatibility impact

Check:

```text
BC break
serialization compatibility
checkpoint compatibility
API removal
version-specific semantic differences
CANN/HCCL minimum version
CUDA/NCCL behavior accidentally treated as generic
```

---

# 11. PrivateUse1 / OOT Backend Special Rule

Any PR involving:

```text
PrivateUse1
out-of-tree accelerator
torch.accelerator
device-agnostic
hardware-agnostic
Capability
requires_capabilities
```

must be reviewed for PTA.

Ask:

```text
Which tests were previously skipped?
Which tests will now run on NPU?
Does torch_npu implement the required API?
Does ProcessGroupHCCL implement the required behavior?
Does common_distributed/common_fsdp need adaptation?
Is this exposing a latent PTA gap or introducing a new requirement?
```

Test enablement PRs may have higher PTA priority than feature PRs.

---

# 12. Capability Matrix

Maintain a PTA distributed capability matrix.

At minimum track:

```text
backend availability
all_reduce
reduce
broadcast
all_gather
all_gather_into_tensor
reduce_scatter
reduce_scatter_tensor
all_to_all
all_to_all_single
scatter
gather
send
recv
isend
irecv
batch_isend_irecv
uneven collectives
Work.result
Work.get_future
timeout
abort
destroy_process_group
reconfigure
split_group
stream/event behavior
DTensor
FSDP/FSDP2
PP
distributed checkpoint
symmetric memory
```

Allowed states:

```text
SUPPORTED
PARTIAL
UNSUPPORTED
UNKNOWN
CANN_DEPENDENT
HCCL_DEPENDENT
TEST_ONLY
```

Never fake a capability merely to make an upstream testcase run.

If unsupported, capability-based tests should skip correctly.

---
