#!/usr/bin/env python3
"""Measure the pinned Orin server over its OpenAI-compatible chat endpoint."""

import argparse
import concurrent.futures
import hashlib
import json
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

CORPUS = (
    "The field team mapped a coastal marsh at low tide. They marked the water level, counted nesting birds, and noted which plants grew near the channels. The next survey will repeat the route after heavy rain.",
    "The library moved its local history collection to a new room. Staff checked each box against the catalog, repaired torn folders, and reserved a table for visitors to examine maps and photographs.",
)


def emit(**record):
    print(json.dumps(record), flush=True)


def request(base, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data, {"Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(req, timeout=240)
    except urllib.error.HTTPError as error:
        with error:
            detail = error.read(2048).decode(errors="replace")
        raise RuntimeError(f"{path}: HTTP {error.code}: {detail}") from error


def get_json(base, path, body=None):
    with request(base, path, body) as response:
        return json.load(response)


def chat(model, content, cap, options):
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": cap,
        "temperature": 0,
        "seed": 42,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
        **options,
    }


def make_prompt(base, model, paragraph, target, options):
    prefix = "Read the field notes and write a detailed account of the events.\n\n"
    suffix = "\n\nWrite the account now."
    words = (paragraph + " ") * (target // 10)
    words = words.split()

    def token_count(content):
        rendered = get_json(base, "/apply-template", chat(model, content, 1, options))["prompt"]
        return len(get_json(base, "/tokenize", {"content": rendered, "add_special": True})["tokens"])

    low, high = 0, len(words)
    while low <= high:
        count = (low + high) // 2
        content = prefix + " ".join(words[:count]) + suffix
        length = token_count(content)
        if length == target:
            return content
        if length < target:
            low = count + 1
        else:
            high = count - 1

    # Punctuation lets the prompt reach counts skipped by multi-token words.
    for count in range(max(0, high - 4), high + 1):
        for marks in (" .", " . .", " . . .", " . . . .", " . . . . ."):
            content = prefix + " ".join(words[:count]) + marks + suffix
            if token_count(content) == target:
                return content
    raise RuntimeError(f"could not construct a {target}-token prompt")


def stream(base, body, gate=None):
    body = dict(body, stream=True, stream_options={"include_usage": True}, timings_per_token=True)
    times, chunks, answers, reasons = [], [], [], []
    usage = timings = None
    done = False
    if gate is not None:
        gate.wait(timeout=10)
    start_unix_ns = time.time_ns()
    start_ns = time.monotonic_ns()
    with request(base, "/v1/chat/completions", body) as response:
        if response.headers.get_content_type() != "text/event-stream":
            raise RuntimeError("expected text/event-stream")
        for line in response:
            if not line.startswith(b"data: "):
                continue
            now_ns = time.monotonic_ns()
            data = line[6:].strip()
            if done:
                raise RuntimeError("received data after [DONE]")
            if data == b"[DONE]":
                done = True
                continue
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            for choice in event.get("choices", []):
                reason = choice.get("finish_reason")
                if reason:
                    reasons.append(reason)
                delta = choice["delta"]
                answer = delta.get("content") or ""
                content = (delta.get("reasoning_content") or "") + answer
                if content:
                    answers.append(answer)
                    chunks.append(content)
                    times.append(now_ns)
            if event.get("usage"):
                usage = event["usage"]
                timings = event.get("timings")

    if not done or len(reasons) != 1 or not usage or not timings or not times:
        raise RuntimeError(f"incomplete stream: done={done}, reasons={reasons}, usage={usage}, timings={timings}")
    return {
        "usage": usage, "timings": timings, "finish_reason": reasons[0], "done": done,
        "text": "".join(chunks), "answer": "".join(answers),
        "start_ns": start_ns, "first_content_ns": times[0],
        "end_ns": time.monotonic_ns(),
        "start_unix_ns": start_unix_ns, "end_unix_ns": time.time_ns(),
        "ttft_ms": (times[0] - start_ns) / 1e6,
        "chunk_gaps_ms": [(b - a) / 1e6 for a, b in zip(times, times[1:])],
    }


def smoke(base, model, cap, options):
    body = chat(model, "What is the capital of France? Answer with only the city name.", cap, options)
    result = get_json(base, "/v1/chat/completions", body)
    streamed = stream(base, body)
    choice = result["choices"][0]
    content = choice["message"]["content"]
    if not isinstance(content, str) or not re.fullmatch(r"\s*Paris[.!]?\s*", content, re.I):
        raise RuntimeError(f"unexpected smoke-test answer: {choice!r}, usage: {result['usage']!r}")
    for key in ("prompt_tokens", "completion_tokens"):
        if result["usage"][key] != streamed["usage"][key] or result["usage"][key] <= 0:
            raise RuntimeError(f"stream/nonstream {key} mismatch")
    if streamed["answer"] != content or streamed["finish_reason"] != choice["finish_reason"]:
        raise RuntimeError("stream/nonstream answer or finish mismatch")
    emit(kind="smoke", model=model, response=result, stream=streamed)


def measure(base, model, slots, rounds, runs, output, options):
    workloads = {}
    for length, cap in ((512, 64), (2048, 128)):
        bodies = []
        for paragraph in CORPUS[:slots]:
            prompt = make_prompt(base, model, paragraph, length, options)
            bodies.append(dict(chat(model, prompt, cap, options), ignore_eos=True))
        workloads[length, cap] = bodies

    Path(output).write_text(json.dumps(list(workloads.values()), indent=2) + "\n")
    with concurrent.futures.ThreadPoolExecutor(max_workers=slots) as pool:
        for round_id in range(rounds):
            for (length, cap), bodies in workloads.items():
                for sample in range(-1 if round_id == 0 else 0, runs):
                    gate = threading.Barrier(slots)
                    futures = [pool.submit(stream, base, body, gate) for body in bodies]
                    results = [future.result() for future in futures]
                    if max(r["first_content_ns"] for r in results) >= min(r["end_ns"] for r in results):
                        raise RuntimeError("concurrent requests did not overlap")
                    for result in results:
                        if (result["usage"]["prompt_tokens"] != length
                                or result["usage"]["prompt_tokens_details"]["cached_tokens"] != 0
                                or result["timings"]["prompt_n"] != length
                                or result["usage"]["completion_tokens"] != cap
                                or result["finish_reason"] != "length"):
                            raise RuntimeError(f"unexpected workload counts or finish: {result}")
                        result.pop("answer")
                        result["text_sha256"] = hashlib.sha256(result.pop("text").encode()).hexdigest()
                    elapsed = (max(r["end_ns"] for r in results) - min(r["start_ns"] for r in results)) / 1e9
                    emit(kind="warmup" if sample == -1 else "measure", slots=slots, round=round_id,
                         sample=sample, prompt_tokens=length, output_cap=cap,
                         aggregate_tokens_per_second=slots * cap / elapsed, requests=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--slots", type=int, choices=(1, 2), default=1)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--prompts", default="prompts.json")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--reasoning-effort", choices=("none",), help="request the template's explicit text-only effort level")
    parser.add_argument("--reasoning-budget", type=int, choices=(0,), help="end the reasoning block immediately")
    parser.add_argument("--smoke-cap", type=int, default=32)
    args = parser.parse_args()
    if args.rounds < 1 or args.runs < 1 or args.smoke_cap < 1:
        parser.error("--rounds, --runs and --smoke-cap must be positive")
    base = f"http://127.0.0.1:{args.port}"
    health = get_json(base, "/health")
    if health.get("status") != "ok":
        raise RuntimeError(f"server is not healthy: {health}")
    models = get_json(base, "/v1/models")
    model = models["data"][0]["id"]
    emit(kind="ready", health=health, models=models)
    options = {"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else {}
    if args.reasoning_budget is not None:
        options["reasoning_budget_tokens"] = args.reasoning_budget
    smoke(base, model, args.smoke_cap, options)
    if not args.smoke_only:
        measure(base, model, args.slots, args.rounds, args.runs, args.prompts, options)


if __name__ == "__main__":
    main()
