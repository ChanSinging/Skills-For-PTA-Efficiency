# Environment mutations to restore at handoff — week 2026-09-27 (T-052 build repair)

Date: 2026-10-14. Performed by the adapt agent during S4 of the 2026-09-27 week,
inside the work-unit repo `/home/cxy/pta/fork/pytorch_cxy`.

## Why

The week's baseline-ref is `5973106ffc90abb20d62c0538540ce60743a9435` — a commit
from the upstream mirror lineage (`/home/cxy/pta/master` sits at exactly this
commit and produced the human-provisioned baseline wheel). The fork's submodule
worktrees were still at the `verify_2.14_version`-era gitlinks, so T-052 attempt 1
compiled base-era torch_npu sources (and codegen output, e.g. `to_padded_tensor`
references from `op_plugin_functions.yaml`) against older submodule headers:
`'op_api::to_padded_tensor' is not a member of 'op_api'`,
`dvm::TorchKernelPy::GatherLoad ... marked 'override', but does not override`,
`'GatherMode' does not name a type`.

A build in the fork must run with submodule worktrees == the checked-out
baseline-ref's gitlinks. `/home/cxy/pta/master` at `5973106ffc` carries exactly
those submodule commits, which is why the baseline build there succeeded.

## Mutations (all submodule repos have the needed commits locally; no network used)

| submodule | original HEAD (verify_2.14_version era) | synced to (baseline 5973106ffc gitlink) |
|---|---|---|
| `third_party/dvm/dvm` | `1876ba959917528fc986016e80b676154ef92526` ("[feat] Add Ascend910_9362 and Ascend910_9363 SoC support") | `2b3f462f116e491574ccc49cda1ae1a01e58cfe6` ("[build] Update r2.11 prebuild with CANN 9.1.1") |
| `third_party/op-plugin` | `0019424a188096f645c7ba7bc13bdac19e00d6b3` ("fix slig a5 docs") | `b80a2fdfce8b32da11ec3647e3946417ee39c463` ("docs: empty_virt_addr_cache 调用示例…") |
| `third_party/torchair/torchair` | `3f01078797a89fdb8fb891907ff79159ff4fcca5` ("update a5 case") | `d8cfe60b93cc57c01a86894e7f208cd1c927c07e` ("fix(torchair): 同步 npu_grouped_matmul_swiglu_quant_v2 …") |

`third_party/Tensorpipe` was NOT changed (`29233737f69…` matches both branches'
gitlinks). Untracked files inside submodules (dvm: `vm.cc`, `g_vkernel_*_bin`;
op-plugin generated `op_plugin/OpInterface*.cpp` etc.) were left in place —
`git checkout` does not touch untracked files.

`third_party/op-plugin` local tracked edits (15 × `test/test_v2r*_ops/unsupported_ops_info.yaml`,
including the one (`test_v2r16_ops`) that differs across the two commits) were
stashed **inside the op-plugin repo** to allow the checkout:

```
git -C third_party/op-plugin stash list
stash@{0}: On (no branch): ptaa-adapt 2026-09-27: pre-submodule-sync stash of local op-plugin edits (restore after S6)
```

## Restore at handoff (S6, after the work units complete)

```bash
cd /home/cxy/pta/fork/pytorch_cxy
git checkout verify_2.14_version
git -C third_party/dvm/dvm checkout 1876ba959917528fc986016e80b676154ef92526
git -C third_party/op-plugin checkout 0019424a188096f645c7ba7bc13bdac19e00d6b3
git -C third_party/torchair/torchair checkout 3f01078797a89fdb8fb891907ff79159ff4fcca5
git -C third_party/op-plugin stash pop
git stash pop   # the main-tree stash of the human's WIP (setup.py + torch_npu/_init/registry/distributed.py)
```

After the three submodule checkouts, `git submodule status` for
`dvm/dvm`/`op-plugin`/`torchair/torchair` must again show the original SHAs
(and the superproject may show ` ?` for untracked content inside them — that was
the pre-existing state).

This note is referenced by `state.json` (T-052 notes) and must be repeated in
the S6 handoff section of `reports/report_2026-09-27.md`.

## Restore executed (2026-10-14, S6 wrap-up)

All recipe steps above ran, with ONE extra step required: the op-plugin checkout
back to `0019424a1` was first refused — the adapt-run builds had codegen-modified
ALL 16 `test/test_v2r*_ops/unsupported_ops_info.yaml` files (including
`test_v2r16_ops`, whose committed content also differs between the two submodule
commits; it was clean pre-sync because it was empty at `0019424a1`, hence absent
from the 15-file stash). Those build-generated modifications were preserved in a
NEW stash inside op-plugin before restoring, so nothing was discarded:

```
git -C third_party/op-plugin stash list
stash@{0}: On (no branch): pta-adapt 2026-09-27 restore: build-generated v2r1..v2r16 unsupported_ops_info mods from adapt-run builds (preserved before SHA restore; informational)
```

Then `git checkout 0019424a1…` + `git stash pop stash@{1}` (the original 15-file
stash) applied cleanly; the original stash is consumed, the informational one
remains in the op-plugin stash list.

Final verified state (2026-10-14):
- submodules back at the original SHAs: dvm `1876ba959917528fc986016e80b676154ef92526`,
  op-plugin `0019424a188096f645c7ba7bc13bdac19e00d6b3` (+15-file pre-run edits restored),
  torchair `3f01078797a89fdb8fb891907ff79159ff4fcca5`; `git submodule status` in sync.
- superproject back on `verify_2.14_version` (`8fb3c5aa11`), with `setup.py` +
  `torch_npu/_init/registry/distributed.py` WIP restored (main-tree stash consumed).
- pre-existing untracked files (generated codegen outputs in op-plugin and the
  superproject) left in place, as throughout the sync.

