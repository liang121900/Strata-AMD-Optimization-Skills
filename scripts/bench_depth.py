#!/usr/bin/env python3
"""Decode speed vs context depth (the draft-acceptance regime), unique prompts.
Usage: python3 bench_depth.py LABEL [depths_csv]
Measures prefill of the prefix and decode tok/s of a 256-token answer, at depths 0 / 4k / 8k / 16k tokens."""
import json, sys, time, random, pathlib, urllib.request

BASE = "http://127.0.0.1:8080"
LABEL = sys.argv[1] if len(sys.argv) > 1 else "run"
RUN_SEED = int(sys.argv[3]) if len(sys.argv) > 3 else random.randrange(100000)  # fresh prompts every run, so no conversation-cache hit
DEPTHS = [int(x) for x in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["0", "4096", "8192"])]
ANSWER = 256

WORDS = ("system memory controller thread expert cache kernel bandwidth router stream "
         "tensor weight matrix token layer attention gradient batch vector clock buffer "
         "socket channel page latency pipeline token model neural network decode prefill").split()

def big_prompt(nsent, seed):
    rng = random.Random(seed)
    return " ".join(" ".join(rng.choice(WORDS) for _ in range(8)) + f" sequence {i}." for i in range(nsent))

def api(path, payload=None, timeout=1800):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode() if payload else None,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read()), time.perf_counter() - t0

def model_id():
    with urllib.request.urlopen(BASE + "/v1/models", timeout=10) as r:
        return json.loads(r.read())["data"][0]["id"]

def stream_decode(payload, timeout=1800):
    """Stream a completion; return (tokens, ttft_s, decode_s)."""
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = None
    n = 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                ch = json.loads(body)
            except Exception:
                continue
            d = (ch.get("choices") or [{}])[0]
            tok = (d.get("delta") or {}).get("content") or d.get("text") or ""
            if tok:
                if first is None:
                    first = time.perf_counter()
                n += 1
    return n, (first - t0) if first else 0.0, (time.perf_counter() - first) if first else 0.0

out = {"label": LABEL, "ts": time.strftime("%F %T"), "seed": RUN_SEED, "depths": {}}
m = model_id()
print("model:", m, flush=True)
for depth in DEPTHS:
    nsent = int(depth / 10.9)  # ~10.9 tokens per sentence in big_prompt
    rows = []
    for rep in range(3):
        content = (big_prompt(nsent, RUN_SEED + depth * 10 + rep) + "\n\n" if nsent else "") + \
                  "Write a short paragraph listing three reasons a server rack needs airflow, then three reasons it does not."
        n, ttft, dec = stream_decode({"model": m, "messages": [{"role": "user", "content": content}],
                                      "max_tokens": ANSWER, "temperature": 0,
                                      "reasoning_effort": "none", "stream": True})
        if n > 10 and rep:
            rows.append((ttft, dec, n))
    if rows:
        out["depths"][f"d{depth}"] = {
            "tokens": sum(n for _, _, n in rows),
            "decode_tok_s": round(sum((n - 1) / dec for _, dec, n in rows) / len(rows), 1),
            "ttft_s": round(sum(tt for tt, _, _ in rows) / len(rows), 2),
        }
        print(f"d{depth}: decode {out['depths'][f'd{depth}']['decode_tok_s']} tok/s "
              f"({out['depths'][f'd{depth}']['tokens']} tok), ttft {out['depths'][f'd{depth}']['ttft_s']}s", flush=True)
try:
    pathlib.Path.home().joinpath("strata-bench/bench-depth.jsonl").open("a").write(json.dumps(out) + "\n")
except Exception as e:
    print("save failed", e)
