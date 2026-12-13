# Ideogram 4.6 is deferred from 0.4.4 — blockers

Date: 2026-12-14. Branch `sarthakrawool/ideogram4mlx-integration` at `ef770d2` (21 commits,
129 files, +18,632) was deliberately **not** merged into `shuttrr-0.4.4-prep`, and nothing on it
was changed: no history rewrite, no `git lfs install`, no rebase, no squash, no revert.

`ideogram-snaptoon-stills` is **not** separate work: it is the same commit `ef770d2` plus one
untracked folder, `.looktest-pass1-2026-12-08/` (6.6 MB of throwaway look-test stills). Nothing on
that branch needs releasing, and that folder must never be committed.

## Blocker 1 — six committed golden arrays are over GitHub's 100 MB hard limit

`tests/ideogram4mlx/goldens/ref2_704x1280_seed1234/arrays/`:

| File | Bytes |
|---|---|
| `block_00_in.npy` | 122,019,968 |
| `block_00_out.npy` | 122,019,968 |
| `block_16_in.npy` | 122,019,968 |
| `block_16_out.npy` | 122,019,968 |
| `block_33_in.npy` | 122,019,968 |
| `block_33_out.npy` | 122,019,968 |

- 6 files × 122,019,968 B = **732 MB**; the whole `tests/ideogram4mlx/goldens/` tree is
  **74 files / 881,188,946 B (~841 MiB)**.
- GitHub refuses any single file over **100 MiB** and warns from 50 MiB, so a push of this branch
  fails on the first of those six blobs. This is a hard server-side limit, not a client setting.
- **They cannot be moved to LFS locally**: neither `git-lfs` nor `git-filter-repo` is installed on
  this Mac (`which git-lfs git-filter-repo` → both "not found"), and installing either is a
  dependency install, which is out of scope here. There is also no `.gitattributes` in the branch.
- Because the blobs are already **committed** (in `ef770d2`'s ancestry), dropping them means
  rewriting that branch's history — explicitly not done.
- Options for the owner, when they choose to take this up:
  1. install `git-lfs`, add `tests/ideogram4mlx/goldens/** filter=lfs`, rewrite the branch's
     commits with `git filter-repo --to-subdirectory-filter`/`--path` and push the LFS objects;
  2. keep the branch local and publish the goldens as an external archive (release asset or HF
     dataset) that a test fetches on demand;
  3. drop the arrays from the repo and regenerate them on demand from the reference implementation
     (the branch already has the generate/sweep tooling).
  Each of these is a history change plus a decision, so none was taken here.

## Blocker 2 — root `THIRD_PARTY_NOTICES.md` is not updated

The branch ships two notices of its own —

- `shutter/families/ideogram4mlx/NOTICE.md` (the Ideogram Non-Commercial Model Agreement and the
  MLX family's provenance), and
- `shutter/families/ideogram/vendor/IDEOGRAM4-LICENSE.md` (Apache-2.0 for the vendored code),

— but it **never edits the root `THIRD_PARTY_NOTICES.md`**: `grep -i ideogram THIRD_PARTY_NOTICES.md`
returns nothing on `ef770d2`. Every other port in this repo (LTX-2.5, Qwen-Image-2.1, FastH3, …)
adds its rows there, so shipping Ideogram 4.6 as-is would leave the release's third-party summary
incomplete for both the torch vendor tree and the MLX family. That edit was not made here because
it belongs with the branch that is not being released.

## Blocker 3 — the model licence caps commercial use at US$1M revenue

`shutter/families/ideogram4mlx/NOTICE.md:11`: commercial use is allowed only for the licensee and
its affiliates together **under US$1M annual revenue**, and the weights are not redistributable.
That is a materially stricter term than the other models in 0.4.4 (LTX-2.x Community License:
paid licence only above US$10M; Qwen and FastH3 terms as already documented), so it needs its own
licence copy in the release notes and its own decision about what "shipped" means when the weights
are gated and not redistributed.

Secondary scope question that also has to be answered before that branch ships: it contains **two**
implementations — a torch/MPS adapter (`shutter/adapters/ideogram.py`, `families/ideogram/**`, needs
an external Python with torch) and a pure-MLX family (`families/ideogram4mlx/**`). Picking one is a
product decision, not a merge resolution.

## What a future 0.4.5 (or later) needs, in order

1. Decide the scope: MLX family only, or both implementations.
2. Install `git-lfs`, add `.gitattributes`, move the six >100 MB arrays (and preferably all 74
   goldens) to LFS or an external archive, then rewrite that branch's history.
3. Add the Ideogram rows to the root `THIRD_PARTY_NOTICES.md`.
4. Add `--reference` / `--no-magic-prompt` to `docs/API.md` and the CLI docs.
5. Then merge it **last**, after LTX-2.5, because it is the largest diff and it collides with
   LTX-2.5 in `shutter/core/request_options.py` (adapter tuple, `sizes` ternary, `styles` line).
