#!/usr/bin/env python3
"""Score a served engine against the BF16 teacher on the same frozen rows.

Sends each row as token ids to /v1/completions with prompt_logprobs=20 and compares, position by position, with
teacher.py's output: true-token NLL (so perplexity), top-1 agreement, and KL(teacher || engine) over the tokens
both sides list (teacher top 32, engine top 20). The KL is a lower-tail approximation; NLL and top-1 are exact.

  score_engine.py --url http://127.0.0.1:8888 --model NAME --rows rows.npz --teacher teacher-bf16.npz --out arm.json
"""
import argparse, json, math, sys, time, urllib.request
import numpy as np


def ask(url, model, ids):
    body = json.dumps({"model": model, "prompt": [int(x) for x in ids], "max_tokens": 1, "temperature": 0,
                       "prompt_logprobs": 20}).encode()
    req = urllib.request.Request(url + "/v1/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)["choices"][0]["prompt_logprobs"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True); p.add_argument("--model", required=True)
    p.add_argument("--rows", required=True); p.add_argument("--teacher", required=True)
    p.add_argument("--out", required=True); p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    rows = np.load(a.rows)["ids"]
    t = np.load(a.teacher)
    n = len(t["nll"]) if not a.limit else min(a.limit, len(t["nll"]))
    per_row = []
    for r in range(n):
        t0 = time.time()
        plp = ask(a.url, a.model, rows[r])
        assert len(plp) == len(rows[r]) and plp[0] is None, "unexpected prompt_logprobs shape"
        nll, agree, kl = [], 0, []
        for pos in range(1, len(rows[r])):
            e = {int(k): v["logprob"] for k, v in plp[pos].items()}
            tgt = int(rows[r][pos])
            nll.append(-e[tgt])
            best_e = max(e, key=lambda k: e[k])
            ti, tv = t["top_i"][r, pos - 1], t["top_v"][r, pos - 1]
            agree += int(best_e == int(ti[0]))
            kl.append(sum(math.exp(v) * (v - e[int(i)]) for i, v in zip(ti, tv) if int(i) in e))
        tn = t["nll"][r]
        per_row.append({"row": r, "domain": str(t["domain"][r]), "nll": float(np.mean(nll)),
                        "teacher_nll": float(np.mean(tn)), "top1": agree / (len(rows[r]) - 1),
                        "kl": float(np.mean(kl))})
        x = per_row[-1]
        print(f"row {r} {x['domain']}: ppl {math.exp(x['nll']):.4f} vs {math.exp(x['teacher_nll']):.4f}, "
              f"top-1 {x['top1']:.3f}, kl {x['kl']:.4f} ({time.time() - t0:.1f} s)", flush=True)
    out = {"url": a.url, "model": a.model, "rows": per_row}
    for d in sorted({x["domain"] for x in per_row}):
        xs = [x for x in per_row if x["domain"] == d]
        out[d] = {"ppl": math.exp(np.mean([x["nll"] for x in xs])),
                  "teacher_ppl": math.exp(np.mean([x["teacher_nll"] for x in xs])),
                  "top1": float(np.mean([x["top1"] for x in xs])), "kl": float(np.mean([x["kl"] for x in xs])),
                  "rows_better_than_teacher": sum(x["nll"] < x["teacher_nll"] for x in xs), "n": len(xs)}
        print(d, json.dumps(out[d]))
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
