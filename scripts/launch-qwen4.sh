#!/usr/bin/env bash
# Launch the Qwen4 preset for one GPU. Pins the engine that card needs first (the pin is
# global per shape, so the interactive launcher alone can pick the wrong one).
#   usage: launch-qwen4.sh 7900|7800|9060|stop [--tui]
#   --tui  keep the monitor open after launch (default: headless, prints the address)
#   monitor any time instead:  strata monitor --url http://127.0.0.1:8080
#   7900 -> q4-7900xt (RX 7900 XT, gfx1100, engine 0.1.83 rx7900, DFlash2)
#   7800 -> q4-7800xt (RX 7800 XT, gfx1101, engine 0.1.83 rx7900, MTP)
#   9060 -> q4-9060xt (RX 9060 XT, gfx1200, engine 0.1.84 rx9060, DFlash2)
#   stop -> stop every Qwen4 preset
set -eu
card=${1:?usage: launch-qwen4.sh 7900|7800|9060|stop [--tui]}
shift
tui=0
[ "${1:-}" = "--tui" ] && tui=1
S=~/.local/bin/strata
STATE=~/.local/share/strata/components/shapes/q4_lite/.updates/state.json

stop_all() {
  for p in q4-7900xt q4-7800xt q4-9060xt q4-swift-iq3; do
    timeout 60 "$S" launch --preset "$p" --stop --yes >/dev/null 2>&1 || true
  done
}

if [ "$card" = "stop" ]; then stop_all; echo "all Qwen4 presets stopped"; exit 0; fi

case "$card" in
  7900) ENG=0.1.83-linux-x86_64-hip-rx7900; PRESET=q4-7900xt ;;
  7800) ENG=0.1.83-linux-x86_64-hip-rx7900; PRESET=q4-7800xt ;;
  9060) ENG=0.1.84-linux-x86_64-hip-rx9060; PRESET=q4-9060xt ;;
  *) echo "unknown card '$card'" >&2; exit 2 ;;
esac

python3 - "$STATE" "$ENG" <<'EOF'
import json, sys, pathlib
p, eng = pathlib.Path(sys.argv[1]), sys.argv[2]
d = json.loads(p.read_text()) if p.exists() else {}
d.setdefault("engine", {})["pinned"] = eng
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(d, indent=1))
print("engine pinned:", eng)
EOF

stop_all
if [ "$tui" = "1" ]; then
  exec "$S" launch --preset "$PRESET" --tune skip --yes
else
  exec "$S" launch --preset "$PRESET" --tune skip --no-tui --yes
fi
