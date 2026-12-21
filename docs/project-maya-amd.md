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

## 9. gfx1101 enabled + GLM-5.3-Flash dual run (2026-12-18)

**gfx1101 (7800 XT) patch:** Maya detects GPUs via kernel KFD topology (`setup.py:amd_gpus` reads
`gfx_target_version`), so `HSA_OVERRIDE_GFX_VERSION=11.0.0` cannot fool it. One-line local patch in
`maya.py:114`: `HIP_ARCHS = ("gfx1100", "gfx1101", "gfx1201", "gfx1151")` — gfx1101 is ISA-compatible
with gfx1100. `./maya.sh --backend hip --check --gpu 0` then passes for all three cards.

**GLM-5.3-Flash Maya-M-Derisked on dual (7800 XT + 9060 XT, gfx1101+gfx1200):**
`./maya.sh --backend hip --setup --model glm-maya-m-derisked --gpus 0,1 --yes --plain --no-start
--port 8080 --download-model` (116 GB, ~30 min at 66 MB/s; engine compile ~15 min).
Config `maya-maya-m-derisked-hip.json`: gpu [0,1], ctx 32768 (setup's choice for 16 GB cards),
`--expert-cache auto`, `--kv-streaming on`, MTP drafter (setup-calibrated), expert profile on.

| Variant (bench, 2 rounds) | Decode | Prompt 2K / 8K |
|---|---|---|
| Baseline (reserve 3072) | 17.0 (15.3–18.8) | 190 / 298 |
| reserve 512 | 17.2 (14.6–19.0) | 191 / 300 (noise; reverted to 3072 — 512 leaves ~550 MiB headroom) |

MTP drafting: 89% of drafts accepted. Live server verified (`http://127.0.0.1:8080/v1`, model
`glm-5.3-flash`). GLM is the best dual-GPU model here so far — 4.5× Inkling's decode.

**Inkling-2-Small dual (tried, then deleted):** fixed its crash loop with `IK2_ROOM1_MB=2048`
(the engine reserves only 256 MiB on the peer GPU by default; prompt staging + cuBLAS workspace
need more → `cuBLAS status 2` / cudaMalloc OOM). Also `IK2_KV=fp8`, `--cache-gb 10`,
`IK2_VRAM_GB1` unset. Result: 3.8 tok/s (single 2.5). `IK2_CPU=1` is single-GPU-only in maya-ik2;
drafting measured slower (3.52) — off. Ceiling is PCIe: 133.8 GiB experts vs 32 GiB VRAM, ~54% of
picks fetched per token (~1.5 GiB/token). Model + config deleted 2026-12-18; disk back to 292 GB free.

**maya-ik2 `--gpus` is a COUNT (1..8), not device ids** — configs must pass `--gpus 2` for two
cards (the physical cards come from the config's `gpu` list / HIP_VISIBLE_DEVICES).

**Cleanup (2026-12-18):** Inkling-2-Small (141 GB) and GLM Maya-M-Derisked (116 GB + refusal
directions) deleted with their configs/scripts/logs/profiles; disk back to 402 GB free. GLM's dual
stats above stand as the record; DeepSeek-V4.1-Flash-1214 **Maya-XS** on the same dual (GPU 0,1)
is the next experiment (§10).

## 10. DeepSeek-V4.1-Flash-1214 Maya-XS on dual (7800 XT + 9060 XT) (2026-12-18)

Setup: `--model deepseek-1214-maya-xs --gpus 0,1 --download-model` — 278.1 GB (IQ1_S, 5 shards),
~70 min download + ~25 min sha256/pack; engine compile cached (~2 min). DSpark calibration:
**28.4 vs 22.0 tok/s (+29%), 83% acceptance** — drafter on.

| Variant (bench, 2 rounds, 256K ctx) | Decode | Prompt 2K / 8K |
|---|---|---|
| Baseline (reserve 3072) | 31.2 (27.0–32.0) | 130 / 298 |
| reserve 512 + `DS4_FLOW_COPY_DMA=1` | 28.0 (14.7–32.5) ❌ unstable | 132 / 298 |
| **reserve 2048 + DMA ← kept** | **28.9 (27.5–31.8)** | **134 / 301** |

- Unlike single 7900 XT (§5), reserve 512 does NOT help here — dual is VRAM-tight; 512 produced a
  14.7 tok/s outlier round. **2048 is the sweet spot**: best prefill, stable decode.
- Prefill is capped ~130/300 on this dual regardless of reserve (vs single 7900 XT's 215/529 on
  Maya-S — the 20 GB card + single link win on prefill; dual wins nothing here for DeepSeek).
- Config `maya-deepseek-1214-maya-xs-hip.json`: gpu [0,1], ctx 262144, `--reserve-mib 2048`,
  `--tp 1`, `--dspark on`, env `{MAYA_VRAM_RESERVE_SETUP_MB: 2048, DS4_FLOW_COPY_DMA: 1}`.
- Server verified live: `http://127.0.0.1:8080/v1`, model `deepseek-v4.1-flash-1214`, 256K ctx.

## 11. GPU swap: 7800 XT → RX 9070 XT (gfx1201); DeepSeek Maya-S/XS re-bench (2026-12-19)

Hardware: GPU 0 = 7900 XT (gfx1100, 20 GB), GPU 1 = **9070 XT (gfx1201, 16 GB)**, GPU 2 = 9060 XT
(gfx1200, 16 GB). Maya's allowlist already covers gfx1201 — no patch needed. Engine rebuilds per
card set (`--setup` recompiles for the selected GPUs' archs; `--bench` does NOT rebuild).

**Maya-XS (IQ1_S, root disk):**

| Config | Decode | Prompt 2K / 8K |
|---|---|---|
| 7800+9060 dual (old, §10) | 28.9 | 134 / 301 |
| 9070+9060 dual | ❌ broken | — |
| single 9070 (reserve 512) | 21.0 | 160 / 360 |

**Maya-S (IQ2_XXS, nvme2 `/run/media/xeon-x99/nvme2/Maya-data`):**

| Config | Decode | Prompt 2K / 8K |
|---|---|---|
| single 9070 (reserve 3072, no DMA) | 25.6 | 166 / 389 |
| single 9070 (reserve 512) | — | 42 / 45 ❌ (0 VRAM experts → prompt path stalls) |
| single 9070 (3072 + DMA, 1 round) | 25.3 | 142 / 347 |
| **single 7900 (reserve 512 + DMA) ← best** | **31.3** (27.0–31.5) | **212 / 527** |

- **Dual 9070+9060 is broken** with the current engine build: `cublasSgemm (mHC mixes)` fails on
  CUDA1 in every ordering ([1,2] and [2,1]) and at reserves 512/2048/3072, both models. The old
  7800+9060 dual worked — regression tied to the gfx1201 build / 9070-as-primary path. Do not use
  the dual until fixed.
- **Reserve rule on 16 GB cards**: Maya-S needs reserve 3072 (512 starves VRAM experts → 42 tok/s
  prompts); Maya-XS tolerates 512. DMA helps on 7900, slightly hurts on 9070.
- **Single 7900 XT still wins** on both axes vs the 9070 (31.3 vs 25.6 decode; 212/527 vs 166/389).
  The 9070 swap is a downgrade for DeepSeek — RDNA4 path is experimental and 4 GB smaller.
- Kept config: `maya-deepseek-1214-maya-s-hip.json` gpu [0], reserve 512 + DMA (matches built
  gfx1100 engine). Switching cards needs `--setup` re-compile first.

## 12. Deep dive: the 9070 XT breaks multi-GPU prefill (2026-12-19)

Symptom on any layout containing the 9070 (gfx1201): chunked prefill dies on a **non-primary**
device — `cublasSgemm (mHC mixes): status 6` (EXECUTION_FAILED; m=24 T=2048 k=20480) or a hang
(`reading the prompt: 0 of N`). Short prompts (<~300 tok) work; ≥512 tok fail.

Ruled out (each tested): card order [1,2] vs [2,1]; reserves 512/2048/3072; `DS4_HC_MIX_FUSED=1`
(moves the failure to the next cublasGemmEx); `DS4_CHUNK=16`, `DS4_BORROW=1`, `DS4_CHUNK_AUTO=1`;
upgrade v1.2.22 → **v1.2.32** (same failure — its RDNA4/HIP TP=2 prefill fixes #1876/#1900 are
Mistral-engine); peer access (always host-mapped on HIP).

**Isolation that cracked it:** [0,2] = 7900 XT + 9060 XT **without the 9070 works** — Maya-S
**28.0 (26.9–32.4) / 151 / 421**. Every layout containing the 9070 fails, on both Maya versions,
in every order, and in the 3-GPU [0,1,2] layout too (fails on dev=2). Single cards are fine
(9070: 20.8/148/355; 9060: 22.8/109/213; 7900: 31.3/212/527).

→ **The RX 9070 XT triggers an engine bug in multi-GPU chunked prefill** (non-primary devices' mHC
cublas GEMM). Avoid any multi-GPU layout that includes the 9070 until fixed upstream; report with
the repro: status 6, m=24/T=2048/k=20480, any non-primary dev, v1.2.22+v1.2.32, HIP/ROCm merged tree.

Kept: single 7900 XT (best overall: 31.3/212/527), reserve 512 + DMA, engine gfx1100+gfx1201+gfx1200
build. Server verified live (391 ✓).
## 13. Inkling 2 Small IQ2_XXS-mix on the RX 9070 XT + RX 9060 XT (Maya v1.2.32)

Inkling 2 Small (594B, 48 layers, 384 experts/8 active) from the 150 GB IQ2_XXS-mix GGUF, `--max-context 153600`, `IK2_KV=fp8`, drafting off. `maya-ik2` reads `--gpus` as a *count*; Maya maps the config's `gpu` list to the device order.

| layout | decode tok/s | prompt 2K | prompt 8K | notes |
|---|---|---|---|---|
| RX 9070 XT + RX 9060 XT, hot on (default) | ✗ crash | – | – | `cudaStreamSynchronize(g_s): illegal memory access` in the expert-trading path (`src/ik2/ik2_main.cu:12974`), ~36 s into the first long prompt |
| RX 9070 XT + RX 9060 XT, **`IK2_HOT=0`** | **2.3** (2.3–2.3) | 113 | 117 | working dual; expert cache 11.3% hit; GPU 1 holds ~1913 experts (13.4 GiB) |
| same + `IK2_SPLIT_TP=1` | 2.3 | 117 | 121 | no change |
| same + prompt-lookup drafting | 2.3 | 113 | 117 | no change |
| RX 9070 XT + RX 9060 XT, `IK2_TWO_GRAPH=0` | ✗ crash | – | – | same illegal access |
| RX 9070 XT + RX 9060 XT, `IK2_PART=0` | ✗ hang | – | – | prompt read never finished (>600 s watchdog) |
| RX 9070 XT single | 2.0 | 132 | 136 | |
| RX 9060 XT single | ~2.0 | 132 | 134 | |
| **RX 7900 XT single** | **2.6** | **185** | **339** | `--cache-gb 6` needed: the auto tier OOMs the desktop GPU |

Notes:
- **The dual is only worth ~0.3 tok/s over a single RDNA4 card and loses badly on prefill** (113/117 vs 185/339 on the 7900 XT): the split fetches every expert through host memory (`IK2_SPLIT_FETCH=0: GPU 0 alone`), so adding a second card does not add bandwidth, it adds hops.
- **The hot-expert path is broken for multi-GPU on this build**: `IK2_HOT` default-on crashes the split path on any card pair; `IK2_HOT=0` is the only working dual mode here. That is why the dual is now 2.3 tok/s where the old RX 7800 XT + RX 9060 XT pair reached 3.86 tok/s on v1.2.22 with hot learning enabled — this is an engine regression, not a hardware limit.
- On the single 7900 XT the engine auto-plans an 8.4 GiB expert cache and then OOMs (`cudaMalloc … out of memory, ik2_main.cu:611`); `--cache-gb 6` fixes it (the desktop consumes ~2 GB of that card).
- `maya-ik2` does **not** accept `--reserve-mib` (that flag is maya-ds4's); VRAM headroom on Inkling comes from `--cache-gb` and `IK2_ROOM1_MB`.
- Inkling's practical ceiling on this box stays ~2.3–2.6 tok/s decode at 150K context with the IQ2_XXS quant; DeepSeek Maya-S on the same 7900 XT is 31.3 tok/s decode / 212 / 527, i.e. an order of magnitude faster.

Kept: the dual works with `IK2_HOT=0` (2.3 / 113 / 117), but the best Inkling setup on this machine is the single 7900 XT at 2.6 / 185 / 339.

## 14. DeepSeek Maya-XS 9070 XT + 9060 XT: mixed-architecture ROCm metadata, fixed and validated at 149K (2026-12-20)

**This section supersedes the engine-bug conclusion in §12.** The failure was reproduced with standalone HIP,
hipBLAS and rocBLAS tests, without Maya or a GGUF shape. The merged `~/src/rocm-maya` tree combines
`gfx120X` hipBLAS/rocBLAS binaries with Tensile data from different architecture wheels (including `gfx110X`
fallback metadata). The second device then fails with cuBLAS status 6. This is a runtime-library/data mismatch,
not a model-specific or card-order bug.

Kept config: `maya-deepseek-1214-maya-xs-rdna4.json` (Maya-XS, GPU list `[1,2]`, context 153600,
`--mmap-experts on`, `--dspark off`, reserve 2048 MiB). Its `lib_dirs` contain the merged ROCm library directory
plus `rocm_sysdeps/lib`; its environment pins both Tensile paths to the matching complete `gfx120X` wheel:

- `ROCBLAS_TENSILE_LIBPATH=$HOME/src/venv/lib/python3.14/site-packages/_rocm_sdk_libraries_gfx120X_all/lib/rocblas/library`
- `HIPBLASLT_TENSILE_LIBPATH=$HOME/src/venv/lib/python3.14/site-packages/_rocm_sdk_libraries_gfx120X_all/lib/hipblaslt/library`

The same result is obtained by putting that complete `gfx120X` library directory first in `lib_dirs`; the
Tensile overrides are preferable because Maya prepends its configured directories. Do not globally point a
mixed-card setup at `gfx120X` data: a standalone test showed that it cannot serve the 7900 XT (`gfx1100`).
Architecture-specific configs are required. `DS4_WARM_CAP_GB=0` remains only a startup workaround, not the fix.

Fresh, tokenizer-sized prompts were used; API prompt counts include 30 chat-template tokens. All requests below
returned HTTP success, had `cached_tokens: 0`, and completed without a cuBLAS error:

| runtime config | requested prompt | actual/API prompt tokens | completion tokens | wall time |
|---|---:|---:|---:|---:|
| `g120` library-first | 2048 | 2048 / 2077 | 16 | 14.97 s |
| overrides | 2048 | 2047 / 2077 | 16 | 14.45 s |
| overrides, three fresh requests on one server | 8192 each | 8191–8192 / 8221–8222 | 51, 54, 64 (max 64) | 34.01, 30.90, 31.06 s |
| `g120` library-first | 131072 | 131072 / 131102 | 16 | 242.94 s |
| `g120` library-first | 149000 | 149000 / 149030 | 16 | 276.14 s |
| **persistent overrides config** | 149000 | 149000 / 149030 | 56 (max 64) | 277.65 s |
| final kept filename, fresh 8K | 8192 | 8192 / 8222 | 16 | 32.27 s |
| final kept filename, fresh 2K | 2048 | 2048 / 2078 | 16 | 17.89 s |

Thus the requested RX 9070 XT + RX 9060 XT pair now supports a real 128K and 149K-context request, including a
long generation on the persistent config. The 149K request used 149,030 API prompt tokens plus 56 completion
tokens, below the 153,600-token limit. These are request wall times, not isolated decode tok/s measurements.

Inkling move status: the external-drive copy is complete (13/13 files, all four GGUF shards, expert-hot bin,
mmproj and tokenizer files; sizes match). An external-path variant is saved as
`maya-inkling-2-small-external.json`, but the active config was restored to the known-working NVMe source path.
The destination engine did not reach `ready` within 900 s; `iostat` showed roughly 40–45 MB/s with 1 KiB reads
and 99% utilization. Large-block prefetch reached 155 MB/s, but the pinned loader issues `POSIX_FADV_DONTNEED`,
so prefetch did not solve it; `IK2_SPLIT_PIN=0` also did not reach readiness within 300 s. The NVMe control with
the active config reached `ready` in 158 s and returned a fresh 2K request with 32 completion tokens in 29.63 s.
Mixed-architecture pair `gpu [0,1]` (7900 XT gfx1100 + 9070 XT gfx1201) works with a **merged Tensile library**
(`~/src/tensile-mix`, 689 MB: gfx110X wheel copied first, gfx120X added `--ignore-existing`; both override paths
point there; persists across reboots). **Now the kept config** (`gpu [0,1]`, backup `.bak-dual9000`). Kept-config
verification, fresh prompts, `cached_tokens: 0`: cold 2K 10.75 s, warm 2K 10.0 s (222.3 tok/s), 8K 17.24/17.26 s
(489.9 tok/s), decode 25.2–28.0 tok/s — **best of all layouts**, beating single 9070 (11.68/22.23 s, ~20.3 tok/s)
and dual `[1,2]` (14.5/28.1 s, 21.6–23.8). All-3-GPU `[0,1,2]` started (120 s) and served one cold 2K (16.25 s,
133.6 tok/s) but the next request died: `CUDA2's part of a run of chunks failed: cublasSgemm (mHC mixes)` → chunk
run aborted (HTTP 400); the 9060 in the 3-way pipeline is not reliable with this runtime. The old `status 6` lines
elsewhere in the engine log are from the pre-fix era, not these runs.

**9060 XT as a dedicated expert-decode helper works** (`DS4_HELPER=2` + `DS4_HELPER_GB=auto`, config `gpu
[0,1,2]` visible with engine `--gpus 0,1`; the helper must be a *visible* device outside `--gpus` — with `gpu
[0,1]` alone the engine rejects `DS4_HELPER=2` as out of range). Helper holds 2100 experts / 14.9 GB = 51.4% of
the routing the layer devices' VRAM leaves over. Three detailed rounds (fresh prompts, `cached_tokens: 0`):

| request | R1 wall (decode, cache) | R2 | R3 |
|---|---|---|---|
| 2K | 17.72 s (25.0, 67.0%) | 12.09 s (28.8, 80.4%) | 9.33 s (33.3, 88.9%) |
| 8K | 19.78 s (27.3, 75.9%) | 19.41 s (31.2, 85.3%) | 15.91 s (34.8, 90.6%) |

Decode climbs 25→34.8 tok/s and cache hit 67→90.6% as the pool fills; by round 3 it beats the no-helper dual
(2K 10.0 s / 8K 17.24 s, decode 25–28) on both. 9060 sits near idle during prefill (1–7% avg) — it earns its
keep on decode. Startup 140 s vs 105 s. Kept config still the no-helper `[0,1]` until this is adopted.

More helper/plain variants, 3 rounds each (fresh prompts, `cached_tokens: 0`; helper = visible index, `--gpus`
uses visible indices — physical ids in `DS4_HELPER` are rejected as out of range):

| Config | 2K R1→R3 (tok/s) | 8K R1→R3 (tok/s) | Decode R1→R3 | Cache R3 |
|---|---|---|---|---|
| **7900 layer + 9060 helper** | 170.6→306.1→**424.5** (5.45 s) | 440.6→811.4→**876.4** (9.93 s) | 27.4→28.9→30.2 | 61.3% |
| 9070 layer + 9060 helper | 109.3→194.0→227.4 | 359.3→379.9→427.7 | 25.8→26.2→26.3 | 38.7% |
| 7900+9060 plain `[0,2]` | 154.1→169.0→188.9 | 365.5→363.5→411.3 | 21.7→24.0→25.9 | 79.1% |

**7900-layer + 9060-helper is the prefill champion** (8K 9.93 s, 876 tok/s — ~1.7× the `[0,1]` dual and ~1.6×
the 7900+9070-helper); its 20 GB VRAM holds more experts locally so less streams. The 7900+9070-helper keeps the
decode crown (33–35 tok/s). Plain `[0,2]` is mid-pack. Full steady-state order by prefill: 7900+9060-helper >
7900+9070-helper > `[0,1]` dual ≈ 9070+9060-helper > `[0,2]` > single 9070 > `[1,2]`.

**Single 7900 XT alone** (RAM-expert config, 3 rounds): 2K 110.6→315.4→423.1 tok/s (R3 5.56 s), 8K
843.7→812.8→887.8 tok/s (R3 9.91 s), decode 24.5→25.2, cache 29→35%, CPU lane 0.2–0.5%. Essentially ties the
7900+9060-helper on prefill (887.8 vs 876.4) with one card; the helper still wins decode (30.2 vs 25.2).

**Leaderboard (steady-state R3, fresh prompts; GPU 0 = RX 7900 XT, 1 = RX 9070 XT, 2 = RX 9060 XT):**

| # | Config | 9060 role | 2K tok/s (s) | 8K tok/s (s) | Decode tok/s |
|---|---|---|---|---|---|
| 1 | **RX 7900 XT layer + RX 9060 XT helper — ADOPTED (kept config)** | expert helper | 424.5 (5.45) | 876.4 (9.93) | 30.2 |
| 2 | single RX 7900 XT | idle | 423.1 (5.56) | 887.8 (9.91) | 25.2 |
| 3 | RX 7900 XT + RX 9070 XT layer + RX 9060 XT helper | expert helper | 235.0 (9.33) | 532.6 (15.91) | **34.8** |
| 4 | RX 7900 XT + RX 9070 XT (former kept config) | idle | 221.4 (9.39) | 493.4 (16.66) | 26.5 |
| 5 | RX 9070 XT layer + RX 9060 XT helper | expert helper | 227.4 (9.14) | 427.7 (19.22) | 26.3 |
| 6 | RX 7900 XT + RX 9060 XT | layer GPU | 188.9 (11.00) | 411.3 (19.99) | 25.9 |
| 7 | single RX 9070 XT | idle | 190.8 (10.88) | 383.7 (21.43) | 20.3 |
| 8 | RX 9070 XT + RX 9060 XT | layer GPU | ~150 (13.5–14.5) | ~292–300 (27.0–28.1) | 21.6–23.8 |

Kept config now = row 1: `gpu [0,2]` visible, engine `--gpus 0`, `DS4_HELPER=1`, `DS4_HELPER_GB=auto`
(backup `.bak-dual01` = row 4). Kept-config verification after adoption: startup 80 s, 2K cold 15.19 s → warm
7.52 s, 8K 10.78/10.93 s, fresh prompts `cached_tokens: 0`. All three 9060-as-expert-helper variants: 7900-layer
helper is prefill-best (row 1), 7900+9070-layer helper is decode-best (row 3), 9070-layer helper trails (row 5).
The plain 3-way layer split `[0,1,2]` stays excluded (crash on request 2).

**Maya built-in benchmark** (`maya.py --bench --bench-rounds 1`, medians of 3×256-token greedy answers and
3× 2K/8K prompt reads; ≥2 min quiet gap between configs; GPU 0 = RX 7900 XT, 1 = RX 9070 XT, 2 = RX 9060 XT):

| Config | decode tok/s | 2K prompt tok/s | 8K prompt tok/s |
|---|---|---|---|
| RX 7900 XT + RX 9070 XT + RX 9060 XT helper | **31.3** (29.4–31.4) | 214 (208–220) | 587 (586–589) |
| RX 7900 XT + RX 9070 XT | 28.8 (26.6–29.2) | 235 (232–243) | 577 (577–577) |
| RX 7900 XT + RX 9060 XT helper (kept) | 27.7 (27.1–27.8) | 192 (180–204) | 526 (518–532) |
| RX 7900 XT + RX 9060 XT helper + `DS4_HELPER_PROMPT=1` | 27.7 (27.2–27.7) | **302** (298–306) | 504 (502–507) |
| RX 7900 XT + RX 9060 XT helper + `DS4_HELPER_PROMPT=1` + `DS4_YOCO_CONE=1` (kept) | 27.4 (26.6–27.6) | **317** (316–332) | **552** (543–555) |
| kept config on Maya v1.2.35 (2 runs, 2-min gap) | 27.4–27.5 | **325** (325–341) | 554–557 |
| RX 7900 XT + RX 9060 XT helper + `DS4_HELPER_PROMPT=1` + `--prefill-chunk 4096` | 27.6 (26.9–27.7) | 303 (249–308) | 507 (501–510) |
| RX 9070 XT + RX 9060 XT helper + `DS4_HELPER_PROMPT=1` + `DS4_YOCO_CONE=1` | 22.8 (22.6–22.9) | 250 (244–254) | 394 (389–400) |
| RX 9070 XT + RX 9060 XT helper + `DS4_HELPER_PROMPT=1` | 22.3 (22.2–22.8) | 220 (212–226) | 351 (347–355) |
| RX 9070 XT + RX 7900 XT (9070 first) | 29.0 (26.8–29.1) | 245 (244–254) | 469 (469–471) |
| RX 7900 XT + RX 9070 XT (7900 first) | 28.8 (26.6–29.2) | 235 (232–243) | 577 (577–577) |

7900+9070 dual order: 7900-first wins 8K (577 vs 469), 9070-first wins 2K (245 vs 235); `DS4_YOCO_CONE=1`
changes neither order materially (248/472 and 233/572). The dual never beats the kept 7900+9060-helper+
HP+YOCO on 2K (317) and matches it at 8K (552 vs 572–577) — kept config stands.
| single RX 7900 XT | 25.4 (24.5–25.5) | **272** (272–285) | **637** (631–640) |
| RX 7900 XT + RX 9060 XT | 24.8 (23.4–24.9) | 165 (164–168) | 422 (421–423) |
| RX 9070 XT + RX 9060 XT helper | 22.6 (22.6–22.9) | 179 (179–186) | 393 (391–393) |
| single RX 9070 XT | 20.5 (20.3–20.6) | 192 (190–195) | 393 (392–393) |
| RX 9070 XT + RX 9060 XT | — refused: `chunk run aborted` (9060 cublas crash, reproducible under bench) | — | — |

Bench order differs from the API-request order: single 7900 leads 2K/8K prompt reads (637 vs 526–587), the
7900+9070+9060-helper leads decode (31.3), and the kept 7900+9060-helper sits mid-pack on prefill (192/526).
The API-prompt wall times above measure request latency incl. expert-cache effects; bench prompt reads are
steady-state medians, so the two tables answer different questions — keep both.

Prefill-optimization sweep (≥2 min gaps, Maya bench): within the 9060-helper scope the winner is
**7900+9060 helper + `DS4_HELPER_PROMPT=1` + `DS4_YOCO_CONE=1`** (317/552, decode 27.4) — adopted as the kept
config (backup `.bak-nohp`); `--prefill-chunk 4096` adds nothing (303/507). The 9070-layer variants improve 2K
(179→250) but never reach the 7900 layer's prefill. Kept-config env now: `DS4_HELPER=1`, `DS4_HELPER_GB=auto`,
`DS4_HELPER_PROMPT=1`, `DS4_YOCO_CONE=1`.

Single 9070 XT (`gpu [1]`, same RAM-expert config) vs dual `[1,2]`: single wins prefill — warm 2K 11.68 s
(190.8 tok/s vs 150), 8K 22.23 s (383.7 tok/s vs 299); decode slightly lower (20.3 vs 21.6–23.8 tok/s). The dual's
pipeline sync overhead costs more than the second card adds; for prefill-first use the single 9070 is the better
layout.

GPU-utilization balance (dual `[1,2]`, 8K request, rocm-smi sampling): the auto split gives the 9070 XT 20 layers and
the 9060 XT 21 + head; the slower 9060 bottlenecks (avg use 83% vs 42% on the 9070) and the engine ignores
`--layer-split` ("it balances its own split", ds4_main.cpp), so layers can't be rebalanced by hand. `DS4_BORROW=1`
changed nothing (35.03 s, 44%/83% — auto-borrow is already on at cpu_share ≥ 0.4); `--tp 2` was 34.09 s with the same
skew (38%/75%), within noise; swapping the order to `gpu [2,1]` moved +head onto the 9070 (its use 90% / 9060 70%)
but was 35.85 s — no wall-time gain; `DS4_SPLIT` (the honored manual override, e.g. `24,16`) moving layers onto the
9070 raised its use only to 38–48% and slowed wall time to 40.8–43.6 s vs 35.0 s — the fit-based auto split stays
best. No balance knob beat the kept split; the 9070's idle time is structural wait-at-sync.

RAM-expert placement (dual `[1,2]`, fresh prompts, `cached_tokens: 0`): the kept config's `--mmap-experts on` keeps the
94.5 GB of CPU-lane experts on NVMe, so private RAM stays ~24 GB. `--mmap-experts off` with `DS4_WARM_CAP_GB` removed
copies all 13,231 experts into RAM in ~30 s (startup 110–195 s) and is now the kept setting: decode rises from
14–16 to 21.6–23.8 tok/s, warm 2K prefill 118→150 tok/s (14.5 s), 8K 291→299 tok/s (28.1 s); the first request after
startup is slower (~60 tok/s at 2K) while NUMA pages settle. Fine-tune sweep vs control (cold 2K / warm 2K / 8K):
control 27.0 / 14.5 / 28.1 s; `DS4_INDEX_TC=1` 26.7 / 17.6 / 28.2; `DS4_REQUIRE_ALL_RAM=1` 20.9 / 17.7 / 30.4;
`DS4_YOCO_CONE=1` 19.1 / 17.9 / 31.1 — none beat control, so no extra env is kept. `--mmap-experts off` with
`DS4_WARM_CAP_GB=0` still leaves experts in place (no RAM copy) and was not faster. v1.2.34/v1.2.35 release notes and
`docs/FLAGS.md` checked: no DS4 blocker for this setup.

After a machine reboot, both external volumes were initially unmounted. NVMe2 was remounted read/write; the dirty
NTFS volume was mounted read-only without `force`. The source and destination still contain 13/13 files with no
missing, extra, or size-mismatched files. A further default destination attempt stalled for 300 s. A diagnostic
`IK2_KEEP_CACHE=1` build with `IK2_SPLIT_PIN=0` also stalled for 1,200 s; that patch was reverted and the unmodified
engine rebuilt. The NVMe source control then reached `ready` in 174 s and returned a fresh 3K request with 16
completion tokens in 27.85 s (`cached_tokens: 0`). The original source and external archive are both retained; do
not delete either until a destination request succeeds and a storage location is chosen.
