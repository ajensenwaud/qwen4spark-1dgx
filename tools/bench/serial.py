#!/usr/bin/env python3
"""One stream, every prompt in a bench_prompts.json list in turn, thinking off, greedy unless --temperature.

Prints each reply's tokens and wall time, then the pooled rate (sum of tokens / sum of seconds), so one easy prompt
can't stand for the set. Prompts are short, so prefill is a small share of the wall time.

  serial.py http://127.0.0.1:8888 q4 tools/bench_prompts.json --tokens 512 --output out.json
"""
import argparse, json, time, urllib.request


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base"); p.add_argument("model"); p.add_argument("prompts")
    p.add_argument("--tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--output")
    a = p.parse_args()
    rows = []
    for item in json.load(open(a.prompts)):
        body = {"model": a.model, "max_tokens": a.tokens, "temperature": a.temperature}
        if a.temperature > 0:
            body["seed"] = a.seed
        if item.get("kind") == "completion":
            url, body["prompt"] = a.base + "/v1/completions", item["prompt"]
        else:
            url = a.base + "/v1/chat/completions"
            body["messages"] = [{"role": "user", "content": item["prompt"]}]
            body["chat_template_kwargs"] = {"enable_thinking": False}
        t0 = time.time()
        r = post(url, body)
        wall = time.time() - t0
        n = r["usage"]["completion_tokens"]
        c = r["choices"][0]
        text = c.get("text") if "text" in c else c["message"].get("content", "")
        rows.append({"name": item.get("name"), "tokens": n, "wall_s": round(wall, 3), "text": text})
        print(f"{item.get('name'):24s} {n:4d} tokens {wall:6.2f} s {n / wall:7.1f} tok/s", flush=True)
    tok = sum(r["tokens"] for r in rows)
    wall = sum(r["wall_s"] for r in rows)
    print(f"pooled: {tok} tokens in {wall:.1f} s = {tok / wall:.1f} tok/s (wall, includes prefill)")
    if a.output:
        json.dump({"pooled_tps": tok / wall, "rows": rows}, open(a.output, "w"), indent=1)


if __name__ == "__main__":
    main()
