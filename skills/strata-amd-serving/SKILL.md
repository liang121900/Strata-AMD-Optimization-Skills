---
name: strata-amd-serving
description: Operate, benchmark, and optimize Strata and Project Maya LLM serving on AMD GPUs (this box: RX 7900 XT, RX 7800 XT, RX 9060 XT). Use when launching/stopping Strata presets or Maya servers, tuning prefill/decode speed, choosing drafters (MTP vs DFlash2 vs DSpark), building ROCm engines, or interpreting benchmark numbers.
---

# Strata AMD serving

Quick rules; full detail in `references/strata-general-optimization.md`, `references/strata-amd-specific.md`, and `references/project-maya-amd.md` (paths relative to this skill dir).

## Launch / stop

- Use `~/Desktop/launch-qwen4.sh 7900|7800|9060|stop` — it pins the engine each card needs (the pin is global per shape; the interactive launcher does not change it, so TUI profile picks can fail with "not an architecture this engine was compiled for").
- `--tui` keeps the monitor open; any time: `strata monitor --url http://127.0.0.1:8080`.
- Presets: `q4-7900xt` (DFlash2), `q4-7800xt` (MTP), `q4-9060xt` (DFlash2); all `--prefill 16384`, 200K ctx, LAN, no API key.

## Engine per card

- 7900 XT (gfx1100) + 7800 XT (gfx1101): shipped `0.1.83 rx7900` — one build covers both.
- 9060 XT (gfx1200): custom `0.1.84 rx9060`.
- Mixed-arch dual builds: work but run as a layer split (~2x slower than one card). Don't.

## Benchmarking

- Fresh unique prompts per run (conversation cache inflates prefill ~10x otherwise). Use `references/…` scripts `bench_card.py` / `bench_depth.py` (copy in `../../scripts/`).
- `strata tune auto` never varies `--prefill`; "already_fastest" ≠ done. Never pass `--serve-dir/--work-dir` to it (self-deadlock).
- Decode comparisons: tune's short-prompt figure (134) ≠ bench's 128-token figure (103).

## Speed knobs that mattered

- `--prefill 16384` = +30% prefill over 4096 (the single biggest win). 32768 adds nothing.
- DFlash2: +3-4% long answers, −6-12% fresh short prompts, −680 MiB VRAM vs MTP. gfx11 greedy-safe window = 5.
- gfx11: keep RDNA3 defaults on; `STRATA_SCORES_THREAD=1` helps only at 131k+ tokens.
- Keep experts 100% VRAM-resident (`--expert-cache auto`), PLE table in RAM.

## Project Maya (DeepSeek-V4.1-Flash-1214 Maya-S)

- Single 7900 XT wins; dual split (7900+9060) is slower (decode 28.6 vs 32.2, 8K prompt 434 vs 523). 7800 XT (gfx1101) is unsupported by Maya's HIP build.
- Biggest knob: `--reserve-mib` 3072→512 → prefill +80-105%, decode +13% (more experts fit in VRAM). 0 gains nothing more.
- `DS4_FLOW_COPY_DMA=1`: small win here (~5%), kept.
- Toolchain: `~/src/rocm-maya` (merged TheRock wheels + rocWMMA headers); export `ROCM_PATH`/`HIP_PATH`/`HIP_DEVICE_LIB_PATH`/`LD_LIBRARY_PATH` before any build or run (full recipe in `references/project-maya-amd.md`).
- DSpark drafter on: +20% decode, 84-88% acceptance. Context 204800 in the config. Maya v1.2.22: single decode 31.4, prompt 215/529; dual and gfx1101 (7800 XT) still no.
