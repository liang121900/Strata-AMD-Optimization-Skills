# Strata on AMD — field notes & skills

> Measured field notes for serving LLMs with Strata on consumer AMD GPUs:
> which engine each card needs, the knobs that actually moved the numbers, and the traps that wasted days.
> Everything below was benchmarked on one real machine (dual Xeon E5-2695 v4, three RDNA3/4 cards), Dec 2026.

![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)
![GPUs: gfx1100 · gfx1101 · gfx1200](https://img.shields.io/badge/GPUs-gfx1100%20%C2%B7%20gfx1101%20%C2%B7%20gfx1200-red.svg)
![Format: docs + agent skill](https://img.shields.io/badge/format-human%20docs%20%2B%20agent%20skill-blue.svg)

---

## 🚀 Quick start

```bash
# serve Qwen4-35B-A3B on one card (pins the engine that card needs, then launches)
./scripts/launch-qwen4.sh 7900          # RX 7900 XT  → q4-7900xt  (DFlash2)
./scripts/launch-qwen4.sh 7800          # RX 7800 XT  → q4-7800xt  (MTP)
./scripts/launch-qwen4.sh 9060          # RX 9060 XT  → q4-9060xt  (DFlash2)
./scripts/launch-qwen4.sh 9060 --tui    # …with the monitor left open
./scripts/launch-qwen4.sh stop          # stop everything
```

## 🗺️ Where to read what

| I want to… | Read |
|---|---|
| Understand *why* numbers moved & tune any backend | [docs/strata-general-optimization.md](docs/strata-general-optimization.md) |
| Pick/build the right engine for my AMD card | [docs/strata-amd-specific.md](docs/strata-amd-specific.md) |
| Run DeepSeek-V4.1-Flash Maya-S on AMD | [docs/project-maya-amd.md](docs/project-maya-amd.md) |
| Let an agent operate this box | [skills/strata-amd-serving/SKILL.md](skills/strata-amd-serving/SKILL.md) |
| Reproduce the benchmarks | [scripts/bench_card.py](scripts/bench_card.py) · [scripts/bench_depth.py](scripts/bench_depth.py) |

**General optimization** covers: benchmark hygiene (the conversation-cache trap), the prefill-chunk win
(+30%), MTP vs DFlash2 trade-offs, MoE memory layout, `tune auto`'s blind spot, per-GPU presets and the
engine-pin workaround, and why dual-GPU layer-split loses.

**AMD-specific** covers: the card→engine map, measured results per card, the custom engine build recipe
(ROCm wheel merge + packaging pitfalls), gfx11/gfx12 knobs, and DFlash2 window caps.

**Project Maya** covers: the DeepSeek-V4.1-Flash-1214 Maya-S build on gfx1100 without system ROCm
(merged TheRock wheels + rocWMMA headers), the VRAM-reserve tuning win (+80-105% prefill), and why the
dual-GPU split loses (7800 XT gfx1101 unsupported).

## 📊 Key results

Qwen4-35B-A3B, 15.7k-token prefill, fresh prompts per run, `--prefill 16384`, GPU vision on:

| Card | Arch | Engine | Drafter | Prefill | Decode |
|---|---|---|---|---:|---:|
| **RX 7900 XT** | gfx1100 | shipped `rx7900` | DFlash2 | **3148 tok/s** | **107 tok/s** |
| RX 9060 XT | gfx1200 | custom `rx9060` | DFlash2 | 2714 tok/s | 71 tok/s |
| RX 7800 XT | gfx1101 | shipped `rx7900` | MTP | 2320 tok/s | 84 tok/s |

Two headlines: **`--prefill 16384` was the single biggest win** (+30% on the 7900 XT, decode unchanged);
**dual-GPU layer-split is ~2× slower than one card** — not useful for this model.

## 🃏 Card → engine map

| Card | Strata `--gpu` | Engine folder | Why |
|---|---|---|---|
| RX 7900 XT | 2 | `0.1.83 rx7900` (shipped) | gfx1100 in the shipped build |
| RX 7800 XT | 0 | `0.1.83 rx7900` (shipped) | gfx1101 shares the same build — no separate engine needed |
| RX 9060 XT | 1 | `0.1.84 rx9060` (custom) | gfx1200 needs its own build |

The engine pin is **global per shape** and the interactive launcher never changes it — hence
[launch-qwen4.sh](scripts/launch-qwen4.sh), which pins then launches. Details in the
[AMD doc](docs/strata-amd-specific.md#custom-engine-builds-no-system-rocm-no-sudo-after-one-apt-install).

## 📁 Repo layout

```text
├── README.md                  ← you are here
├── docs/
│   ├── strata-general-optimization.md   (backend-agnostic lessons)
│   ├── strata-amd-specific.md           (cards, engines, builds, knobs)
│   └── project-maya-amd.md              (Maya build + tuning on AMD)
├── scripts/
│   ├── launch-qwen4.sh        (pin + launch per card; --tui / stop)
│   ├── bench_card.py          (prefill/decode bench, fresh prompts)
│   ├── bench_depth.py         (decode at prompt depths 0/4k/8k)
│   └── apply-server-tuning.sh (one-time OS tuning: NUMA, swappiness, governor)
└── skills/strata-amd-serving/
    ├── SKILL.md               (Agent Skills spec — concise rules for agents)
    └── references/            (the docs above, bundled for portability)
```

## 🤖 Agent skill

[skills/strata-amd-serving/SKILL.md](skills/strata-amd-serving/SKILL.md) is the machine-readable twin of
these docs (Agent Skills format: frontmatter for routing, imperative rules, full docs bundled under
`references/`). Install by symlinking the skill directory into your agent skills path
(e.g. `~/.agents/skills/`).

---

<sub>Measured 2026-12-15..17 on a dual Xeon E5-2695 v4, 247 GiB RAM, Ubuntu. Numbers are tok/s on
15.7k-token prompts (1 warmup + 3 measured, unique prompts each run). MIT licensed.</sub>
