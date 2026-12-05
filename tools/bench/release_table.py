#!/usr/bin/env python3
"""The README speed tables from a release.sh run.

  release_table.py results/release
"""
import json, sys
from pathlib import Path

d = Path(sys.argv[1])
J = lambda name: json.load(open(d / name))


def depth(tag, w):
    x = J(f"depth-{tag}-{w}.json")
    f = x["first"]
    new = f["prompt_tokens"] - f["cached_tokens"]
    m = x["decode_tps_median"]
    return f["prompt_tokens"], m["0.0"], m["1.0"], new / f["ttft_s"], x["qualified"]


print("One conversation at the 1M window (`SHAPE=long`), 256-token replies, decode at temperature 0 / 1:\n")
print("| Context | With the drafter | Plain | Reading the prompt |")
print("|---|---|---|---|")
for w, label in ((128000, "128K"), (256000, "256K"), (512000, "512K"), (1000000, "1M")):
    p, m0, m1, rm, qm = depth("mtp", w)
    _, p0, p1, rp, qp = depth("plain", w)
    assert qm and qp
    print(f"| {label} | {m0:.1f} / {m1:.1f} tok/s | {p0:.1f} / {p1:.1f} tok/s | {(rm + rp) / 2:.0f} tok/s |")
s = {f"{t}-{k}": J(f"serial-{t}-t{k}.json")["pooled_tps"] for t in ("mtp", "plain") for k in (0, 1)}
print(f"\nShort prompts, 16 coding and chat prompts in turn, temperature 0 / 1: {s['mtp-0']:.1f} / {s['mtp-1']:.1f} tok/s "
      f"with the drafter, {s['plain-0']:.1f} / {s['plain-1']:.1f} plain.\n")
print("Eight conversations at 128K each (`SHAPE=agents`), short prompts, total tok/s at temperature 0 / 1:\n")
print("| Streams | With the drafter | Plain |")
print("|---|---|---|")
cells = {}
for tag in ("mtp", "plain"):
    for c in J(f"agents-{tag}.json")["cells"]:
        assert c["failed"] == 0 and c["alone"]["unequal"] == 0 and c["alone"]["failed"] == 0, c
        cells[(tag, c["streams"], c["temperature"])] = c["aggregate_tps"]
for n in (1, 4, 8):
    print(f"| {n} | {cells[('mtp', n, 0.0)]:.1f} / {cells[('mtp', n, 1.0)]:.1f} | "
          f"{cells[('plain', n, 0.0)]:.1f} / {cells[('plain', n, 1.0)]:.1f} |")
