# Ideogram 4.6 MLX goldens removed from git (0.4.5)

The torch reference capture `tests/ideogram4mlx/goldens/ref2_704x1280_seed1234/` records 73
data files (881,165,581 B) in its `manifest.json`. Six full DiT block dumps are 122,019,968 B
each — over GitHub's 100 MiB per-file limit — so they were removed from git tracking before
the 0.4.5 merge commit, with no LFS in use. The files stay in the working tree on the machine
where the capture was made (the directory is now in `.gitignore`).

Each removed file is `(1, 6620, 4608)` float32:

| File under `tests/ideogram4mlx/goldens/ref2_704x1280_seed1234/arrays/` | Bytes | SHA-256 |
|---|---:|---|
| `block_00_in.npy` | 122,019,968 | `b11d9d919b67d2ea0d43a8b6b1e14b70f880ae8c8a7254123d07df6b0e0d8b8a` |
| `block_00_out.npy` | 122,019,968 | `2e089e51807145580d67b8ba80c43a305da9641f2e9dc17aeeb3b5240a154c17` |
| `block_16_in.npy` | 122,019,968 | `c250d05add75f893281ca4b553608394b05c6cb983c8b3dd1ea703a1e81847ec` |
| `block_16_out.npy` | 122,019,968 | `f84ba97e5629f1ef877a92deee76405da1e9eebb797881f31a8d0f6deaae5ff6` |
| `block_33_in.npy` | 122,019,968 | `30e46644dbe3f945798ecff1446849d5c161be0c40769d8f35fe214dd0b61624` |
| `block_33_out.npy` | 122,019,968 | `6149e94b449d912dca28cf1930cf5a63aa33e52f18c0df4c515b135abdb4ee5a` |

Total removed: **732,119,808 B** (~698 MiB). The other 67 data files remain tracked
(149,045,773 B, ~142 MiB), together with `manifest.json` (23,365 B): 68 tracked files,
149,069,138 B. `manifest.json` retains the original 73-file listing, including the six
entries above with their shape, dtype, bytes and SHA-256.

## Restoring

The six arrays are published in the Hugging Face build repo
<https://huggingface.co/SarthakRawool/Ideogram-4.6-MLX-8bit> (separate upload; see
`docs/IDEOGRAM4MLX.md` §9.1 for the download command and verification). After restoring them
under `arrays/`, check the SHA-256 values above; `tests/ideogram4mlx/test_model.py`'s
`test_block_zero_matches_torch_golden` un-skips automatically. Without `block_00_out.npy`
that test skips with a clear reason; the other golden tests use the tracked files.
