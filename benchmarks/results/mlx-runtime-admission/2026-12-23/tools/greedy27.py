"""Greedy chat completions on the 27B: text hash, TTFT, decode tok/s per prompt.

usage: greedy27.py <port> <model> <max_tokens> <out.json>
"""
import hashlib
import http.client
import json
import statistics
import sys
import time

port, model, max_tokens, out_path = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]
PROMPTS = [
    "Explain how a hash table handles collisions, with a short Python example.",
    "Write a haiku sequence of three stanzas about autumn rain in a mountain town.",
    "List the first ten prime numbers and explain how you checked each one.",
    "Summarize the causes of the French Revolution in five bullet points.",
    "Write a Rust function that reverses the words in a sentence, with tests.",
    "Describe the water cycle to a ten-year-old in two short paragraphs.",
]


def one(prompt):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "repetition_penalty": 1.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    })
    t0 = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    first = end = None
    parts, usage = [], None
    for raw in conn.getresponse():
        line = raw.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"):
            continue
        chunk = json.loads(line[5:])
        if chunk.get("usage"):
            usage = chunk["usage"]
        for choice in chunk.get("choices", []):
            text = (choice.get("delta") or {}).get("content")
            if text:
                now = time.perf_counter()
                first = first or now
                end = now
                parts.append(text)
    conn.close()
    text = "".join(parts)
    tokens = (usage or {}).get("completion_tokens")
    decode = (tokens - 1) / (end - first) if tokens and end and end > first else None
    return {
        "sha": hashlib.sha256(text.encode()).hexdigest()[:12],
        "tokens": tokens,
        "ttft_ms": round((first - t0) * 1e3, 1) if first else None,
        "decode_tok_s": round(decode, 2) if decode else None,
    }


one("Warm up: say hello.")
rows = [one(p) for p in PROMPTS]
summary = {
    "rows": rows,
    "median_decode_tok_s": statistics.median(r["decode_tok_s"] for r in rows),
    "median_ttft_ms": statistics.median(r["ttft_ms"] for r in rows),
}
json.dump(summary, open(out_path, "w"), indent=1)
print(json.dumps(summary["rows"]), summary["median_decode_tok_s"], summary["median_ttft_ms"], flush=True)
