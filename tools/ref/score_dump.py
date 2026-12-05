#!/usr/bin/env python3
"""The engine's teacher-forced scores (flashnext-score) against the BF16 teacher (teacher.py) on the same rows.

  score_dump.py ids  --rows rows.npz --dir DIR            # DIR/row_NN.ids, the files flashnext-score reads
  score_dump.py diff --rows rows.npz --teacher teacher-bf16.npz --dir DIR --out arm.json

Per row: true-token NLL (so perplexity) exactly, top-1 agreement with the teacher, and KL(teacher || engine) over the
teacher's top 32. A teacher token outside the engine's top 64 takes the engine's 64th score, so that KL is a lower
bound; how often that happened is reported.
"""
import argparse, json, math
from pathlib import Path

import numpy as np

TOP = 64
REC = np.dtype([("argmax", "<i4"), ("lse", "<f4"), ("true", "<f4"), ("top", [("id", "<i4"), ("s", "<f4")], TOP)])


def ids(a):
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    for r, row in enumerate(np.load(a.rows)["ids"]):
        (d / f"row_{r:02d}.ids").write_text(" ".join(str(int(x)) for x in row) + "\n")


def diff(a):
    t = np.load(a.teacher)
    rows = []
    for r in range(len(t["nll"])):
        f = Path(a.dir) / f"row_{r:02d}.ids.score"
        if not f.exists():
            continue
        e = np.fromfile(f, dtype=REC)
        ti, tv = t["top_i"][r], t["top_v"][r]
        assert len(e) == len(ti), (len(e), len(ti))
        nll = (e["lse"] - e["true"]).astype(np.float64)
        top1 = float(np.mean(e["argmax"] == ti[:, 0]))
        kl, missed = [], 0
        for p in range(len(e)):
            have = dict(zip(e["top"]["id"][p].tolist(), e["top"]["s"][p].tolist()))
            floor = float(e["top"]["s"][p].min())
            lse = float(e["lse"][p])
            k = 0.0
            for i, v in zip(ti[p].tolist(), tv[p].tolist()):
                s = have.get(i)
                missed += s is None
                k += math.exp(v) * (v - ((s if s is not None else floor) - lse))
            kl.append(k)
        rows.append({"row": r, "domain": str(t["domain"][r]), "nll": float(nll.mean()),
                     "teacher_nll": float(np.mean(t["nll"][r])), "top1": top1, "kl": float(np.mean(kl)),
                     "kl_median": float(np.median(kl)), "missed": missed})
    out: dict = {"rows": rows}
    for d in sorted({x["domain"] for x in rows}):
        xs = [x for x in rows if x["domain"] == d]
        out[d] = {"n": len(xs), "ppl": math.exp(np.mean([x["nll"] for x in xs])),
                  "teacher_ppl": math.exp(np.mean([x["teacher_nll"] for x in xs])),
                  "top1": float(np.mean([x["top1"] for x in xs])), "kl": float(np.mean([x["kl"] for x in xs])),
                  "kl_median": float(np.median([x["kl_median"] for x in xs])),
                  "rows_better_than_teacher": sum(x["nll"] < x["teacher_nll"] for x in xs),
                  "teacher_tokens_outside_top64": sum(x["missed"] for x in xs)}
        print(d, json.dumps(out[d]))
    json.dump(out, open(a.out, "w"), indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["ids", "diff"])
    p.add_argument("--rows", required=True); p.add_argument("--dir", required=True)
    p.add_argument("--teacher"); p.add_argument("--out")
    a = p.parse_args()
    ids(a) if a.cmd == "ids" else diff(a)


if __name__ == "__main__":
    main()
