#!/usr/bin/env python3
"""Generic Strata card benchmark (OpenAI API on http://127.0.0.1:8080).
Usage: python3 bench_card.py LABEL [--short]
Priority: prefill first, then decode. Appends to ~/strata-bench/bench-results.jsonl.
Prompts are unique per iteration so the conversation cache cannot inflate prefill."""
import json, sys, time, urllib.request, random, subprocess, pathlib

BASE = "http://127.0.0.1:8080"
LABEL = sys.argv[1] if len(sys.argv) > 1 else "run"
RUN_SEED = int(sys.argv[3]) if len(sys.argv) > 3 else random.randrange(100000)  # fresh prompts every run, so no conversation-cache hit
WARM, MEAS = 1, 3
NS = 500 if "--short" in sys.argv else 1100  # sentences in the long prompt (~15.7k tok)

def api(path, payload=None, timeout=1800):
    req = urllib.request.Request(BASE + path,
        data=json.dumps(payload).encode() if payload else None,
        headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read()), time.perf_counter() - t0

def wait_ready(limit=1800):
    t0 = time.time()
    while time.time() - t0 < limit:
        try:
            with urllib.request.urlopen(BASE + "/v1/models", timeout=5) as r:
                ids = json.loads(r.read())["data"]
                if ids: return ids[0]["id"]
        except Exception:
            time.sleep(3)
    return None

WORDS = ("system memory controller thread expert cache kernel bandwidth router stream "
         "tensor weight matrix token layer attention gradient batch vector clock buffer "
         "socket channel page latency pipeline token model neural network decode prefill").split()

def big_prompt(nsent, seed):
    rng = random.Random(seed)  # unique content per seed, same length
    return " ".join(" ".join(rng.choice(WORDS) for _ in range(8)) + f" sequence {i}." for i in range(nsent))

DECODE_QS = ["Explain in one short paragraph why the night sky is dark.",
             "Give three short reasons oceans are salty.",
             "Write one short paragraph about how bees find flowers.",
             "Explain briefly what a cache line is."]

def run():
    out = {"label": LABEL, "ts": time.strftime("%F %T"), "seed": RUN_SEED}
    print("waiting for server...", flush=True)
    model = wait_ready()
    if not model:
        print("server not ready"); return None
    out["model"] = model
    print(f"model: {model}", flush=True)
    pre = []
    for i in range(WARM + MEAS):
        d, el = api("/v1/chat/completions",
                    {"model": model, "messages": [{"role": "user", "content": big_prompt(NS, 100 + i)}],
                     "max_tokens": 1, "temperature": 0, "reasoning_effort": "none"})
        pt = d["usage"]["prompt_tokens"]
        if i >= WARM:
            pre.append((pt, el))
            print(f"  prefill {i-WARM+1}: {pt} tok in {el:.1f}s = {pt/el:.1f} tok/s", flush=True)
    out["prefill_tokens"] = pre[0][0]
    out["prefill_tok_s"] = round(sum(p / e for p, e in pre) / len(pre), 1)
    out["prefill_wall_s"] = round(sum(e for _, e in pre) / len(pre), 1)
    dec = []
    for i in range(WARM + MEAS):
        d, el = api("/v1/chat/completions",
                    {"model": model, "messages": [{"role": "user", "content": DECODE_QS[i % len(DECODE_QS)]}],
                     "max_tokens": 128, "temperature": 0, "reasoning_effort": "none"})
        ct = d["usage"]["completion_tokens"]
        if i >= WARM:
            dec.append((ct, el))
            print(f"  decode  {i-WARM+1}: {ct} tok in {el:.1f}s = {ct/el:.1f} tok/s", flush=True)
    out["decode_tok_s"] = round(sum(c / e for c, e in dec) / len(dec), 1)
    try:
        out["gpu_busy_percent"] = {c: int(pathlib.Path(f"/sys/class/drm/{c}/device/gpu_busy_percent").read_text())
                                   for c in ("card0", "card1", "card2")}
    except Exception:
        pass
    try:
        out["mce_lines_since_start"] = subprocess.run(
            ["journalctl", "-k", "--since", out["ts"], "--no-pager"],
            capture_output=True, text=True).stdout.count("Machine check")
    except Exception:
        pass
    print(json.dumps(out, indent=1))
    with open(pathlib.Path.home() / "strata-bench/bench-results.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")
    return out

if __name__ == "__main__":
    run()
