#!/usr/bin/env python3
"""Tech2Wild's 16-prompt suite (tonyd2wild/Qwen4-35B-A3B-DGX-Spark, tensorfold/prompts/suite.json) scored their way:
streamed chat, greedy, reasoning_effort none, 512 tokens; decode tok/s = (completion_tokens - 1) / (last - first token
time). Prints the mean of per-prompt rates ("mean") and all tokens over all decode seconds ("total"), as their README
does. Replies are not executed or graded here.

  t2w_suite.py BASE MODEL suite.json OUT.json
"""
import json, statistics, sys, time, urllib.request

base, model, suite, out = sys.argv[1:5]
rows = []
for p in json.load(open(suite))["prompts"]:
    body = {"model": model, "messages": p["messages"], "max_tokens": 512, "stream": True, "temperature": 0,
            "stream_options": {"include_usage": True}, "reasoning_effort": "none"}
    if p.get("tools"):
        body.update(tools=p["tools"], tool_choice=p.get("tool_choice", "auto"))
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    first = last = None
    usage = {}
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            ev = json.loads(line[5:])
            usage = ev.get("usage") or usage
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content") or d.get("tool_calls"):
                    now = time.perf_counter()
                    first = first or now
                    last = now
    n = usage.get("completion_tokens", 0)
    rate = (n - 1) / (last - first) if first and last > first else 0.0
    rows.append({"id": p["id"], "type": p["type"], "tokens": n, "decode_s": (last - first) if first else 0, "tps": rate})
    print(f"{p['id']:22s} {p['type']:10s} {n:4d} tokens {rate:7.1f} tok/s", flush=True)
mean = statistics.mean(r["tps"] for r in rows)
total = sum(r["tokens"] - 1 for r in rows) / sum(r["decode_s"] for r in rows)
by = {}
for r in rows:
    by.setdefault(r["type"], []).append(r["tps"])
print(json.dumps({"mean": round(mean, 1), "total": round(total, 1),
                  "by_type": {k: round(statistics.mean(v), 1) for k, v in by.items()}}))
json.dump({"mean": mean, "total": total, "rows": rows}, open(out, "w"), indent=1)
