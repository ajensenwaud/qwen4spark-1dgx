#!/usr/bin/env bash
# The release speed set, against the server start.sh runs, into OUT (default results/release). Drafter on, then off:
#   SHAPE=long: one stream over the 16 bench prompts at temperature 0 and 1, then decode after a 128K, 256K, 512K and
#   1M-token message at both temperatures (each message's cold prefill timed once);
#   SHAPE=agents: 1, 4 and 8 streams on four prompts at both temperatures.
# Drafted and concurrent replies are checked against solo ones. About 3.5 hours, most of it reading the long prompts.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/config.sh
OUT="${OUT:-results/release}"; mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
T="$TF_DIR/tools"
URL="http://127.0.0.1:$PORT"
bench() { docker run --rm --network host -v "$T:/tools:ro" -v "$OUT:/out" python:3.12-slim python "$@"; }
python3 - "$T/bench_prompts.json" "$OUT/prompts.json" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
json.dump([p[i] for i in (0, 1, 4, 6)], open(sys.argv[2], "w"), indent=1)   # francip's four, as in arm A0
PY

for d in 1 0; do
  tag=$([[ $d == 1 ]] && echo mtp || echo plain)
  DRAFTER=$d SHAPE=long ./start.sh restart
  python3 tools/bench/serial.py "$URL" "$SERVED_NAME" "$T/bench_prompts.json" --tokens 512 > /dev/null   # warm pass
  for t in 0 1; do
    python3 tools/bench/serial.py "$URL" "$SERVED_NAME" "$T/bench_prompts.json" --tokens 512 --temperature $t \
      --output "$OUT/serial-$tag-t$t.json" > "$OUT/serial-$tag-t$t.txt"
  done
  for w in 128000 256000 512000 1000000; do
    bench /tools/bench_long_decode.py "$URL" "$SERVED_NAME" --context-words $w --tokens 256 --reps 3 \
      --temperatures 0,1 --output "/out/depth-$tag-$w.json" > "$OUT/depth-$tag-$w.log" 2>&1
  done
  ./stop.sh
  DRAFTER=$d SHAPE=agents ./start.sh
  bench /tools/bench_concurrent.py "$URL" "$SERVED_NAME" --levels 1,4,8 --alone --temperatures 0,1 \
    --tokens 256 --reps 3 --prompts /out/prompts.json --output "/out/agents-$tag.json" > "$OUT/agents-$tag.bench" 2>&1
  ./stop.sh
done
log "release numbers in $OUT"
