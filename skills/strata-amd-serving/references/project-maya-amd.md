# Project Maya on AMD GPUs — full setup, tuning & rebuild guide

Host: dual Xeon E5-2695 v4 (72 threads, 2 NUMA), 247 GiB DDR4, Ubuntu 26.04, kernel 7.0.0.
Maya v1.2.22 at `~/src/project-maya` (upgraded from 1.2.21; see §8).
Model: DeepSeek-V4.1-Flash-1214 **Maya-S** (IQ2_XXS, 6×~47.5 GB GGUF ≈ 310 GB downloaded,
~149 GB packed weights: 40 layers × 384 routed experts @ ~2.06 bpw + DSpark drafter).
Pack: `~/src/Maya-data/models/DeepSeek-V4.1-Flash-1214-Maya-GGUF/Maya-S/maya-ds4`.

## 1. Cards

| Card | arch | VRAM | Maya HIP |
|---|---|---|---|
| RX 7900 XT (GPU 2) | gfx1100 | 20 GB | **supported — used** |
| RX 7800 XT (GPU 0) | gfx1101 | 16 GB | **not supported** by Maya's check |
| RX 9060 XT (GPU 1) | gfx1200 | 16 GB | experimental (tested, slower) |

Weights (149 GB) far exceed VRAM, so routed experts stream from RAM (all 137–150 GB of CPU-lane
experts get copied into RAM at load, ~145 s); the GPU holds dense trunk + drafter + a VRAM expert pool.

## 2. ROCm toolchain without system ROCm (TheRock wheels)

No ROCm 7 in Ubuntu 26.04 apt. A merged tree lives at `~/src/rocm-maya`, built from pip wheels in
`~/src/venv/lib/python3.14/site-packages` (`_rocm_sdk_devel`, `_rocm_sdk_core`,
`rocm_sdk_libraries_gfx110X_all`, `rocm_sdk_libraries_gfx120X-all`; ROCm 7.10.0a20251120):

```text
~/src/rocm-maya/
├── bin, include, share   -> symlinks into _rocm_sdk_devel
├── lib/*.so*             -> symlinks into _rocm_sdk_core
├── lib/                  -> per-file symlinks of both library wheels
├── lib/hipblaslt/library -> MERGED gfx110x + gfx120x kernel .co dirs
├── lib/rocblas/library   -> MERGED (888 files total)
└── include/rocwmma/      -> copied from a source clone (wheel ships none)
```

Rebuild steps (if the tree is lost):

```bash
cd ~/src && python3 -m venv --without-pip venv2 && ./venv2/bin/python get-pip.py   # pip bootstrap
# pip install the four wheels above into a venv, then:
mkdir -p rocm-maya/lib/hipblaslt/library rocm-maya/lib/rocblas/library
ln -s <devel>/bin rocm-maya/bin; ln -s <devel>/include rocm-maya/include; ln -s <devel>/share rocm-maya/share
# symlink every *.so* from _rocm_sdk_core and every file from the two library wheels' lib dirs
cp -r <gfx110x-wheel>/lib/hipblaslt/library/* rocm-maya/lib/hipblaslt/library/
cp -r <gfx120x-wheel>/lib/hipblaslt/library/* rocm-maya/lib/hipblaslt/library/   # same for rocblas
git clone --depth 1 https://github.com/ROCm/rocWMMA /tmp/rocwmma-src
cp -r /tmp/rocwmma-src/library/include/rocwmma ~/src/rocm-maya/include/
```

**Required env for every build and every run** (put in a shell rc or export before each command):

```bash
export ROCM_PATH=$HOME/src/rocm-maya
export HIP_PATH=$HOME/src/rocm-maya
export HIP_DEVICE_LIB_PATH=$HOME/src/rocm-maya/lib/llvm/amdgcn/bitcode
export LD_LIBRARY_PATH=$HOME/src/rocm-maya/lib
export PATH=$HOME/src/rocm-maya/bin:$PATH
```

Pitfalls (each cost a failed build to find):
- Wheel `hipcc` is broken ("Can't find declaration for hipLaunchKernel"). Use
  `clang++ -D__HIP_PLATFORM_AMD__= -isystem <devel>/include -include hip/hip_runtime.h` (maya.sh does this).
- Without `HIP_DEVICE_LIB_PATH`: `clang++: error: cannot find ROCm device library`.
- Without rocWMMA headers: `glm_batch.cu: fatal error: 'rocwmma/rocwmma.hpp' file not found`.
- hipBLASLt/rocBLAS kernel dirs must be **merged**, not overwritten — one engine then covers
  gfx1100/1101/1200/1201.

## 3. Rebuilding the engine

Single GPU (gfx1100, ~5 min compile):

```bash
cd ~/src/project-maya
# export the env block from §2 first
./maya.sh --backend hip --setup --model deepseek-1214-maya-s --gpu 2 \
  --download-model --yes --plain --no-start --port 8080
```

Dual (gfx1100+gfx1200, ~16 min compile) — same command with `--gpus 2,1`. Setup overwrites the
config (context back to 262144, GPUs to [2,1]) and keeps the old one as `*.json.bak-<ts>`; re-apply
your tuning (§5) afterwards.

Binary lands at `build-hip/maya-ds4`. Everything else (pack, vision, drafter) is skipped on rerun.

## 4. Benchmarking

```bash
cd ~/src/project-maya   # env block exported; server must be STOPPED
./maya.sh --backend hip --bench --bench-rounds 2      # ~10 min; log: maya-bench.log
```

Uses fresh prompts internally. Summary appended to `maya-bench.txt` / `maya-bench-results.txt`.
For server-side checks, hit `http://127.0.0.1:8080/v1/chat/completions` with unique prompts
(conversation cache inflates repeats).

## 5. Tuning that mattered (single 7900 XT, 200K ctx, DSpark on)

| Change | Decode tok/s | Prompt 2K / 8K |
|---|---|---|
| Baseline (reserve 3072 MiB) | 28.6 (25.8–29.2) | 116 / 254 |
| + `DS4_FLOW_COPY_DMA=1` | 26.3 | 122 / 260 (~+5%, kept) |
| + `--reserve-mib 1024` | 30.8 | 211 / 432 |
| + `--reserve-mib 512` ← **kept** | **32.2 (28.8–32.6)** | **213 / 523** |
| `--reserve-mib 0` | 32.1 | 212 / 524 (no further gain) |

1. **VRAM reserve is the big knob.** `--reserve-mib` / `MAYA_VRAM_RESERVE_SETUP_MB` 3072→512 lets the
   engine keep ~2× more experts in VRAM: prefill +80–105%, decode +13%. 512 MiB is the floor that
   survives prompt staging + vision tower; 0 gains nothing more.
2. `DS4_FLOW_COPY_DMA=1` (DMA from pinned RAM copies instead of staging memcpy): small win on this
   box (~5%; docs claim 42–49% on other configs). No downside — keep.
3. DSpark drafter: setup-calibrated +20% decode, 84–88% acceptance. Keep on.
4. Context 200K→128K would NOT help throughput: KV is fp4 and only ~0.24 GB at 200K; the expert
   pool, not context, is the bottleneck. Indexer slabs size by prompt keys (`DS4_AI_RUN`), not ctx.

## 6. Dual GPU (7900 XT + 9060 XT): tried and capped

| Variant | Decode | Prompt 2K / 8K |
|---|---|---|
| Plain split, reserve 512 | engine died on first prompt (VRAM too tight) | |
| Plain split, reserve 2048 | 28.6 | 156 / 434 |
| + `DS4_CHUNK_AUTO=1`, `DS4_CHUNK_GFX11=0`, `DS4_YOCO_FLOW=1`, `MAYA_DS4_DSPARK_CUM=0.35` | 28.1 | 146 / 337 ❌ |
| Same minus YOCO, gfx11 chunk 4096 | 28.6 | 145 / 337 |
| Minus `DS4_CHUNK_AUTO` (DMA + CUM only) | 28.1 | 156 / 434 |

- `DS4_CHUNK_AUTO=1` actively hurt (small chunks starve the relay); YOCO/GFX11=0 no help; CUM neutral.
- Root cause: splitting halves each card's expert pool (1553+1095 vs single's fuller pool) and adds a
  host-memory hop per layer boundary. Single 7900 XT wins: **32.2 vs 28.6 decode, 523 vs 434 @8K**.
- 7800 XT (gfx1101) can't join: unsupported by Maya's arch check.

## 7. Final config & operations

`~/src/project-maya/maya-deepseek-1214-maya-s-hip.json`:
`gpu [2]`, `--max-context 204800`, `--reserve-mib 512`, `--dspark on`, `--tp 1`, `--threads on`,
env `{"MAYA_VRAM_RESERVE_SETUP_MB": "512", "DS4_FLOW_COPY_DMA": "1"}`.

```bash
# start (env block §2 exported):
cd ~/src/project-maya && ./maya.sh --plain          # or run-maya-deepseek-1214-maya-s-hip.sh
# stop:
kill $(pgrep -f 'server[.]py --engine') $(pgrep -f 'maya[.]py --plain')
# API: http://127.0.0.1:8080/v1/chat/completions, model "deepseek-v4.1-flash-1214", 200K ctx, vision ready
# logs: ~/src/maya-run.log, maya-deepseek-1214-maya-s-hip.log; benches: ~/src/maya-bench*.log
```

Disk: root at 88% (54 GB free) after the 310 GB download + pack — watch before adding packs.

## 8. Upgraded to v1.2.22 (2026-12-17)

`git checkout v1.2.22` + single-GPU setup re-run (~7 min compile) + tuning re-applied (ctx 204800,
reserve 512, DMA). Bench (2 rounds): **decode 31.4 (26.4–31.5), prompt 215 / 529** — no regression
vs 1.2.21's 32.2 / 213 / 523 (within noise). Dual re-tested on 1.2.22: decode 28.7, prompt 157 / 435
— still worse than single. **7800 XT (gfx1101) is still unsupported** in 1.2.22 (setup reports it
explicitly; only gfx1100/gfx1201/gfx1151 supported, gfx1200/gfx1030/gfx1031 experimental).

Note: the engine binary is the dual build (gfx1100+gfx1200); it runs the single-GPU config fine.

To upgrade again the same way:

```bash
cd ~/src/project-maya && git checkout <tag>   # tags already fetched
# §2 env exported, then re-run the §3 single-GPU setup command (recompiles engine ~5 min)
# re-apply §5 tuning to the new config (setup resets ctx to 262144)
# re-bench (§4) to confirm no regression vs 31.4 / 215 / 529
```