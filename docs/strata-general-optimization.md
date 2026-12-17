# Strata optimization — general (any GPU/backend)

Field notes that apply to Strata serving regardless of which GPU runs it. Measured on a dual
Xeon E5-2695 v4 box with three AMD cards (see `strata-amd-specific.md` for the hardware side).

## 1. Benchmark hygiene first — the conversation cache lies

Strata keeps a conversation cache (62 GiB here). If your benchmark reuses the same prompt text,
the second run reads it from cache and reports absurd prefill numbers (we saw **21,000 tok/s** for
a prompt that really runs at 2,300). Rules:

- Generate **fresh, unique prompts per iteration** (our `bench_card.py` draws a random `RUN_SEED`
  per run and logs it).
- 1 warmup + 3 measured iterations, report the mean.
- `strata tune auto`'s own numbers use short prompts and different aggregation — its decode figure
  (134.6) is not comparable to a 128-token bench (103). Compare like with like.

## 2. The prefill chunk is the biggest single lever

`--prefill N` sets the prompt chunk size. Our preset shipped with `--prefill 4096`; raising it:

| Card | 4096 | 16384 | gain |
|---|---:|---:|---:|
| RX 7900 XT | 2383 | **3097** | +30% |
| RX 7800 XT | 1762 | **2326** | +32% |
| RX 9060 XT | 2276 | **2688** | +18% |

Decode is unchanged; 32768 gave nothing more (3110 vs 3097); an 82.8k-token prompt reads at
3206 tok/s with no OOM. **16384 is the sweet spot** on 16–20 GB cards. Persist it in the preset:

```json
"extra": {"--prefill": "16384"}
```

(`--set prefill=...` on the command line does **not** persist into a preset.)

## 3. Drafter choice: MTP vs DFlash2

Both are speculative decoding; prefill is identical either way. Measured (7900 XT, fresh prompts):

| | MTP | DFlash2 |
|---|---|---|
| 128-tok decode avg | 103.3 | **107.6** |
| Fresh short prompt (d0) | **116.2** | 102.6 |
| 4k-deep answer (d4096) | 103.8 | **106.6** |
| VRAM | 1082 MiB | **405 MiB** |
| Draft acceptance | 51–56% | 48–50% |

DFlash2 wins long generations and saves VRAM; MTP wins short replies at fresh context. It's a
workload choice, not a free win. Notes:

- AMD's `auto` never picks DFlash2 — name it: `--drafting dflash2`.
- Qwen4 needs `--draft-tap block-input` (the Control adds it automatically).
- On gfx11, window 5 keeps greedy-identical output; windows 6–8 change answers.
- Gotcha: `strata drafting fetch --model <qwen4> --mode dflash2` downloads the **wrong family's**
  pack (Qwen3.8-Flash-Next). Fetch via `strata_control.drafting_fetch.ensure_qwen4()` with the
  control's own Python.

## 4. Memory layout that works for MoE models

- **Keep experts fully resident in VRAM** — `--expert-cache auto` fills the card; this is *the*
  optimization (streaming experts over PCIe drops decode to ~10 tok/s and, on a faulty-PCIe box,
  triggers MCE storms).
- **Keep the PLE/n-gram table in host RAM** (`--ple-io ram`, chosen automatically when RAM is
  plentiful) — in VRAM it would evict experts.
- KV int8 + `--kv-resident 32768` is fine; context 200K costs nothing measurable at our sizes.

## 5. Auto-tune: useful, with one blind spot

`strata tune auto --mode quick --goal speed <model>` ran 5 runs, noise 0.4%, and concluded
`default_confirmed / already_fastest`. True for everything it tries — **but it never varies the
prefill chunk**, which was worth +30% (section 2). Don't treat "already_fastest" as "done".
Also: never pass `--serve-dir/--work-dir` to `tune auto` — it pattern-matches ` --serve` and
deadlocks on itself.

## 6. One preset per GPU + the engine-pin workaround

Engines are compiled per GPU architecture, so **different cards may need different engine builds**
(e.g. our 7800/7900 XT share one build; the 9060 XT needs its own). The pin is **global per shape**
(`~/.local/share/strata/components/shapes/<shape>/.updates/state.json` → `engine.pinned`) and the
interactive launcher never changes it — picking a preset whose engine isn't pinned fails with
"not an architecture this engine was compiled for".

Workaround: a script that pins then launches — `~/Desktop/launch-qwen4.sh 7900|7800|9060|stop [--tui]`.
Pin directly by editing `state.json` when the CLI can't disambiguate (`strata components use 0.1.83`
matches two installed engines).

Preset fields worth knowing: `gpu_roles`/`gpus` (which card is main), `drafting`, `context`,
`extra` (raw engine flags), `access: lan` + `no_key: true` (LAN, no token — fine on an isolated
box, risky otherwise since the model has shell/file tools), `tune: skip` to skip calibration.

## 7. Dual GPU: layer split, not expert pool

Strata's dual mode splits layers across cards (0-14 / 15-39, one hand-off per window). Measured:
prefill 1119 vs 2387 single-card, decode 56 vs 103 — **~2× slower than one card**. Two cards do not
help this model. (`--pipeline-windows` is a layer-split option; not useful here.)

## 8. Watching a running server

- `strata monitor --url http://127.0.0.1:8080` (or `--tui` at launch keeps it open).
- `strata logs --follow` tails the engine log.
- Engine log: `~/.local/state/strata/launch/<preset>.engine.log` — drafter lines, expert-cache
  size, draft acceptance ("drafts accepted X of Y"), per-card GPU lines.

