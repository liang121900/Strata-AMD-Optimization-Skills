# Strata on AMD — specifics, engine builds, and measured cards

Everything GPU/ROCm-specific: which engine each card needs, how we built the missing ones, the
knobs that matter per architecture, and the measured numbers. General Strata lessons live in
`strata-general-optimization.md`.

## Cards on this box and the engine each needs

| DRM | Card | Arch | Strata `--gpu` | Engine | Drafter (chosen) |
|---|---|---|---|---|---|
| card0 | RX 9060 XT | gfx1200 (RDNA4) | 1 | custom `0.1.84 rx9060` | DFlash2 |
| card1 | RX 7800 XT | gfx1101 (RDNA3) | 0 | shipped `0.1.83 rx7900` | MTP |
| card2 | RX 7900 XT | gfx1100 (RDNA3) | 2 | shipped `0.1.83 rx7900` | DFlash2 |

One shipped build (`rx7900`, archs gfx1100/1101/1102) covers **both** RDNA3 cards — no separate
7800 XT engine needed. gfx1200 needs its own build.

## Measured (Qwen4-35B-A3B, 15.68k-token prefill, fresh prompts, 1 warmup + 3 measured)

| Config | Prefill tok/s | Decode tok/s | Notes |
|---|---:|---:|---|
| RX 7900 XT, `--prefill 4096` | 2383 | 103 | shipped preset |
| **RX 7900 XT, `--prefill 16384`** | **3097** | 103 | +30%, the big win |
| RX 9060 XT, 4096 / 16384 | 2276 / **2688** | 68 / 69 | custom engine |
| RX 7800 XT, 4096 / 16384 | 1762 / **2326** | 79 / 86 | shipped engine |
| Dual 7900+9060, custom dual engine | 1119 | 56 | layer split → ~2× slower, not useful |

Soak (7900 XT, 12×12.7k prefills): steady 2140–2170 tok/s, zero MCEs. Final preset numbers:
7900 XT DFlash2 3148/107, 7800 XT MTP 2320/84, 9060 XT DFlash2 2714/71 — all 0 MCEs.

## Custom engine builds (no system ROCm, no sudo after one apt install)

The docs claim "two ROCm families need a system ROCm 7" — worked around by pip-installing the
family wheels and merging their kernel-library dirs:

```bash
~/src/venv/bin/python -m pip install --index-url https://rocm.nightlies.amd.com/v2/gfx120X-all/ "rocm[libraries,devel]==7.10.0a20251120"
~/src/venv/bin/python -m pip install --no-deps --index-url https://rocm.nightlies.amd.com/v2/gfx110X-all/ "rocm-sdk-libraries-gfx110X-all==7.10.0a20251104"  # ==7.10.0a20251120 does not exist
```

Build (scripts `~/src/build-9060.sh`, `~/src/package-9060.py`, `~/src/package-dual.py`):

```bash
R=~/src/venv/lib/python3.14/site-packages/_rocm_sdk_devel
export PATH="$R/bin:$R/llvm/bin:$HOME/src/venv/bin:$PATH" HIP_PLATFORM=amd HIP_COMPILER=clang HIP_RUNTIME=rocclr ROCM_PATH=$R HIP_PATH=$R
cmake -S engine -B build-q4-dual -G Ninja \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_GEOMETRY=q4_lite \
  -DCMAKE_HIP_ARCHITECTURES='gfx1100;gfx1200' \
  -DCMAKE_HIP_COMPILER=$R/llvm/bin/clang++ -DCMAKE_HIP_COMPILER_ROCM_ROOT=$R \
  -DCMAKE_HIP_FLAGS="-isystem $R/include --rocm-path=$R --rocm-device-lib-path=$R/lib/llvm/amdgcn/bitcode"
ninja -C build-q4-dual strata
```

Packaging rules learned the hard way:

- Write `BUILD.json` + `engine-component.json` (`local: true`, `signature: null`) into
  `~/.local/share/strata/components/shapes/q4_lite/engine/<ver>-linux-x86_64-hip-<variant>/`.
- Point `lib_dirs` at **whole wheel lib folders** (or a merged folder) — never hand-pick `.so`
  files: `libamd_comgr.so.3` needs `libLLVM.so.22.0git` from `_rocm_sdk_core/lib/llvm/lib` and
  `librocblas` needs `$ORIGIN/../_rocm_sdk_core/lib`; hand-picked sets fail with
  `implib-gen: libamd_comgr.so.3: failed to load library`.
- For a mixed-arch build, merge the two wheels' hipBLASLt/rocBLAS `.co` dirs (95 gfx1100 + 287
  gfx1200) into one tree (`~/src/rocm-mixed/lib`) and symlink it as the package's `rocm/`.

Installed variants: `0.1.83 rx7900` (shipped), `0.1.84 rx9060` (gfx1200), `0.1.85 rx7900-9060`
(mixed, kept for reference). Switch with `strata components use <folder>` or by pinning
`engine.pinned` in the shape's `.updates/state.json`. With two ROCm GPUs present the resolver can
prefer an older package unless pinned; hide one by renaming its folder `.disabled-<name>`.

## Architecture notes and knobs

- **gfx11 (RDNA3)**: WMMA prefill attention, packed Q8/Q6, expert kernels on by default — don't
  set `STRATA_GFX11_DEFAULTS=0`. Untested wins: `STRATA_SCORES_THREAD=1` (10–22% at 131–240k
  tokens, bitwise equal), `STRATA_GDN_CHUNKED=1` (~1.5–2% prefill, tiny drift).
- **gfx12 (RDNA4)**: no WMMA prefill-attention path yet — that's why the 9060 XT's prefill trails
  the 7900 XT beyond raw hardware. Decode defaults were measured on gfx1201 and apply to gfx1200.
- **DFlash2 window caps**: gfx12 = 6, gfx11 = 5, gfx103 = 6 (`QWEN4_HIP_DF2_CLASSES`).
- **Mixed gfx1100+gfx1101 dual**: fatal `no kernel image` in prefill kernels (`gdn_gates`,
  `swiglu_interleaved`); engine warns "more than one architecture (#3204)". Don't ship that combo.
- **Dual in general** = layer split, ~2× slower than one card for this model (see general doc §7).

## Launch script

`~/Desktop/launch-qwen4.sh 7900|7800|9060|stop [--tui]` — pins the right engine per card (the pin
is global per shape and the interactive launcher won't change it), stops any running Qwen4 preset,
launches the matching preset (`q4-7900xt` / `q4-7800xt` / `q4-9060xt`, all `--prefill 16384`,
200K ctx, LAN, no key). Monitor: `strata monitor --url http://127.0.0.1:8080`.

