# Project Maya on AMD GPUs - DeepSeek-V4.1-Flash-1214 Maya-S

Date: 2026-12-17. Host: dual Xeon E5-2695 v4 (72 threads), 247 GiB RAM, Ubuntu, kernel 7.0.0.
Maya v1.2.21 at `~/src/project-maya`, model pack at `~/src/Maya-data/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/`.

## Cards and support

| Card | arch | VRAM | Maya HIP support |
|---|---|---|---|
| RX 7900 XT | gfx1100 | 20 GB | **yes** (used) |
| RX 7800 XT | gfx1101 | 16 GB | **no** - not in Maya's supported list |
| RX 9060 XT | gfx1200 | 16 GB | experimental (tested, slower - see below) |

Model: DeepSeek-V4.1-Flash-1214 "Maya-S" - 40 layers x 384 routed experts (~2.06 bpw, 140 GB of
routed experts), DSpark drafter. Dense trunk 7.8 GB. Total weights ~149 GB >> 36 GB VRAM, so most
experts stream from RAM; the GPU holds dense + drafter + a VRAM expert pool.

## Toolchain build (no system ROCm - TheRock wheels)

No ROCm 7 in apt on Ubuntu 26.04; built a tree at `~/src/rocm-maya` from pip wheels in
`~/src/venv/lib/python3.14/site-packages`:

- `_rocm_sdk_devel` -> `bin/`, `include/`, `share/` (symlinks)
- `_rocm_sdk_core` -> `lib/*.so*` (symlinks)
- `rocm_sdk_libraries_gfx110X_all` + `rocm_sdk_libraries_gfx120X-all` -> per-file `lib/` symlinks;
  hipBLASLt/rocBLAS kernel dirs **merged** into `lib/hipblaslt/library` and `lib/rocblas/library`
  (888 files) so one engine covers gfx1100/1101/1200/1201
- rocWMMA headers: clone https://github.com/ROCm/rocWMMA, copy `library/include/rocwmma/` into
  the devel include dir (the wheel ships none; `glm_batch.cu` needs `rocwmma/rocwmma.hpp`)

Env for every build/run:

```bash
export ROCM_PATH=$HOME/src/rocm-maya HIP_PATH=$HOME/src/rocm-maya
export HIP_DEVICE_LIB_PATH=$HOME/src/rocm-maya/lib/llvm/amdgcn/bitcode   # clang++ needs this
export LD_LIBRARY_PATH=$HOME/src/rocm-maya/lib PATH=$HOME/src/rocm-maya/bin:$PATH
```

Known pitfalls: the wheel `hipcc` is broken ("Can't find declaration for hipLaunchKernel") - use
`clang++ -D__HIP_PLATFORM_AMD__= -isystem <devel>/include -include hip/hip_runtime.h`;
`HIP_DEVICE_LIB_PATH` must be set or the build dies with "cannot find ROCm device library".

Build: `./maya.sh --backend hip --setup --model deepseek-1214-maya-s --gpu 2 --download-model --yes --plain --no-start`
(engine ~5 min for gfx1100; ~16 min for gfx1100+gfx1200).

## Tuning results (maya.sh --bench --bench-rounds 2, 200K context, DSpark on)

| config | decode tok/s | prompt 2K | prompt 8K |
|---|---|---|---|
| baseline, reserve 3072 MiB | 28.6 (25.8-29.2) | 116 | 254 |
| + `DS4_FLOW_COPY_DMA=1` | 26.3 | 122 | 260 |
| + reserve 1024 MiB | 30.8 | 211 | 432 |
| + reserve 512 MiB (kept) | **32.2 (28.8-32.6)** | **213** | **523** |
| reserve 0 | 32.1 | 212 | 524 (same as 512; 512 kept for vision headroom) |
| dual 7900 XT + 9060 XT, reserve 512 | engine died on first prompt (VRAM too tight) | | |
| dual, reserve 2048 | 28.6 (27.5-35.3) | 156 | 434 - **worse than single** |

Key findings:

1. **The VRAM reserve is the big knob.** Lowering `--reserve-mib` / `MAYA_VRAM_RESERVE_SETUP_MB`
   from 3072 to 512 let the engine keep ~2x more experts in VRAM: prefill +80-105%, decode +13%.
   512 MiB is the floor that survives prompt staging + vision tower; 0 gives no further gain.
2. `DS4_FLOW_COPY_DMA=1` (DMA from pinned RAM copies instead of staging memcpy) gave only ~5% here -
   the docs' 42-49% was for a much larger CPU-lane expert set; kept on anyway (no downside).
3. **Dual GPU loses.** Splitting layers across 7900 XT + 9060 XT halves per-card VRAM for the
   expert pool and adds a host-memory hop per layer boundary; decode 28.6 vs 32.2, 8K prompt 434
   vs 523. Single 7900 XT (most VRAM, first in list) wins - the experts are RAM-bound either way.
4. 7800 XT (gfx1101) cannot be used: not in Maya's HIP supported list; only the merged-kernel
   engine build supports it, not the supported-arch check.
5. DSpark drafter calibrated by setup: +20% decode (25.2 vs 21.0 tok/s), 84-88% drafts accepted.

### Dual-GPU tuning attempts (all worse than single; each a full --bench, 2 rounds)

| dual variant | decode | prompt 2K / 8K |
|---|---|---|
| plain split, reserve 512 | engine died on first prompt (VRAM too tight) | |
| plain split, reserve 2048 | 28.6 | 156 / 434 |
| + `DS4_CHUNK_AUTO=1`, `DS4_CHUNK_GFX11=0`, `DS4_YOCO_FLOW=1`, `MAYA_DS4_DSPARK_CUM=0.35` | 28.1 | 146 / 337 (worse) |
| same minus YOCO, GFX11 chunk 4096 | 28.6 | 145 / 337 |
| minus `DS4_CHUNK_AUTO` (DMA + CUM only) | 28.1 | 156 / 434 (back to plain) |

`DS4_CHUNK_AUTO=1` actively hurt (chunks too small for the relay); `DS4_CHUNK_GFX11=0` and
`DS4_YOCO_FLOW=1` no help; `MAYA_DS4_DSPARK_CUM=0.35` neutral. The dual is VRAM-bandwidth-bound:
splitting halves each card's expert pool and adds a host hop per boundary, and no chunk/drafter
knob recovers that. Single 7900 XT stands.

## Final config (`maya-deepseek-1214-maya-s-hip.json`)

- gpu `[2]` (7900 XT), `--max-context 204800`, `--reserve-mib 512`, `--dspark on`, `--tp 1`,
  `--threads on`, env: `DS4_FLOW_COPY_DMA=1`, `MAYA_VRAM_RESERVE_SETUP_MB=512`
- start: `cd ~/src/project-maya && ROCM_PATH=... HIP_PATH=... LD_LIBRARY_PATH=... ./maya.sh --plain`
  (or `run-maya-deepseek-1214-maya-s-hip.sh` with the same env exported)
- API: `http://127.0.0.1:8080/v1/chat/completions`, model `deepseek-v4.1-flash-1214`, 200K ctx, vision ready
- logs: `~/src/maya-run.log`, `~/src/project-maya/maya-deepseek-1214-maya-s-hip.log`; benches in
  `~/src/maya-bench*.log`, summary in `maya-bench.txt`

## Disk

Model download 310.6 GB; root at 88% (54 GB free) after pack. Watch before adding more packs.