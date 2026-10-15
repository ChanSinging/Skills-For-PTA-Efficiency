# Fork state record — 2026-10-15 run (S4 precondition)

Repo: /home/cxy/pta/fork/pytorch_cxy (torch_npu work-unit repo; PTA_TORCH_NPU_DIR)
Run: week 2026-10-15, human-named-scope verify run (T-056..T-059), base ref 5973106ffc90abb20d62c0538540ce60743a9435.

## Pre-run state (recorded before mutation)
- HEAD: branch verify_2.14_version @ 8fb3c5aa11
- Modified tracked: setup.py, torch_npu/_init/registry/distributed.py, deleted gitlinks third_party/acl_src/{ge,graph-autofusion,runtime}
- Submodule dirty content (does NOT affect `git diff --quiet`; left in place):
  - third_party/Tensorpipe: 6 untracked .so under third_party/acl/libs/
  - third_party/dvm/dvm: 3 untracked build files (g_vkernel_c220_bin, g_vkernel_c310_bin, vm.cc)
  - third_party/op-plugin: 15 unsupported_ops_info.yaml edits (pre-existing, .gitmodules ignore=dirty)
- Untracked (540 files): torch_npu codegen outputs (csrc/aten/**, utils/custom_ops.py, testing/...), test/test_hccl.py, test/distributed/test_hccl_group_generality.py, third_party/acl/inc/acl/ — zero collision with base-ref tracked files (verified).

## Mutations performed (all reversible; restore recipe below)
1. stash@{0} = 982480c8493af0a9f3d08fac8e597068c9a96592
   "pta-adapt 2026-10-15 pre-run: verify_2.14_version WIP (setup.py, registry/distributed.py, acl_src gitlinks)" — 5 files.
2. Submodule sync to base-ref gitlinks (required so `git diff --quiet` passes at the base ref for consecutive verify runs; W40-run precedent):
   - dvm: 1876ba959917528fc986016e80b676154ef92526 -> 2b3f462f116e491574ccc49cda1ae1a01e58cfe6
   - op-plugin: 0019424a188096f645c7ba7bc13bdac19e00d6b3 -> b80a2fdfce8b32da11ec3647e3946417ee39c463 (15 yaml edits carried over)
   - torchair: 3f01078797a89fdb8fb891907ff79159ff4fcca5 -> d8cfe60b93cc57c01a86894e7f208cd1c927c07e
3. Manual checkout to BASE_REF 5973106ffc (detached) — clean check rc=0/rc=0.

## Restore recipe (handoff, in this order)
```
cd /home/cxy/pta/fork/pytorch_cxy
git checkout verify_2.14_version
git -C third_party/dvm/dvm checkout 1876ba959917528fc986016e80b676154ef92526
git -C third_party/op-plugin checkout 0019424a188096f645c7ba7bc13bdac19e00d6b3
git -C third_party/torchair/torchair checkout 3f01078797a89fdb8fb891907ff79159ff4fcca5
git stash pop    # restores setup.py + registry/distributed.py + the 3 acl_src gitlink deletions
```
After restore, expected: branch verify_2.14_version, the same modified/untracked set as "Pre-run state" above; op-plugin stash@{0} (2026-09-27 informational) remains the only older stash.
