"""Paired, local GGUF benchmark. Model paths and generated text stay out of the report."""

from __future__ import annotations

import argparse
import hashlib
from http.client import HTTPConnection
import json
import math
from pathlib import Path
import statistics
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from littlebit_runtime.web import Worker, Model, resident_bytes


PROMPTS = {
    "repeat": "Repeat this list exactly.\n" + "red blue green\n" * 7,
    "prose": "Explain the water cycle to a student. Give a clear example for each stage.",
}


def sample(worker, prompt, tokens):
    pid = worker.process.pid
    rss = []
    stop = threading.Event()

    def monitor():
        while True:
            value = resident_bytes(pid)
            if value:
                rss.append(value)
            if stop.wait(0.025):
                return

    monitor_thread = threading.Thread(target=monitor)
    monitor_thread.start()
    conn = HTTPConnection("127.0.0.1", worker.port, timeout=120)
    try:
        body = {
            "model": worker.model.id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "seed": 32,
            "max_tokens": tokens,
            "cache_prompt": False,
            "stream": True,
            "stream_options": {"include_usage": True},
            "verbose": True,
            "return_tokens": True,
            "timings_per_token": True,
        }
        first = None
        timings = {}
        ids = []
        finish = False
        start = time.perf_counter()
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(response.read()[:400])
        for line in response:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                finish = True
                break
            event = json.loads(line[5:])
            if "error" in event:
                raise RuntimeError(event["error"])
            timings.update(event.get("timings", {}))
            if first is None and any(
                c["delta"].get("content") or c["delta"].get("reasoning_content")
                for c in event.get("choices", [])
            ):
                first = time.perf_counter()
            if event.get("__verbose", {}).get("tokens"):
                ids = event["__verbose"]["tokens"]
        if not (first and finish and ids and timings.get("predicted_n")):
            raise RuntimeError(f"Incomplete stream or missing token trace ({timings}, {len(ids)} IDs)")
    finally:
        stop.set()
        monitor_thread.join()
        conn.close()
    return dict(
        ttft_ms=(first - start) * 1000,
        peak_mib=max(rss) / 1048576 if rss else None,
        decode_tps=timings["predicted_per_second"],
        prefill_tps=timings["prompt_per_second"],
        tokens=len(ids),
        digest=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        drafted=timings.get("draft_n", 0),
        accepted=timings.get("draft_n_accepted", 0),
    )


METRICS = ("ttft_ms", "peak_mib", "prefill_tps", "decode_tps")
LOWER_IS_BETTER = ("ttft_ms", "peak_mib")


def summarize(samples):
    """Match by trial ID. A missing sample or metric can never earn a pass."""
    groups = {}
    for s in samples:
        key = s["backend"], s["model"], s["case"]
        trials = groups.setdefault(key, {}).setdefault(s["profile"], {})
        if s["pair"] in trials:
            raise ValueError(f"Duplicate trial for {key} / {s['profile']}")
        trials[s["pair"]] = s

    rows = []
    for (backend, model, case), profiles in groups.items():
        base = profiles.get("off", {})
        for profile, trials in profiles.items():
            paired = trials.keys() & base.keys()
            matches = sum(
                bool(trials[i].get("digest")) and trials[i]["digest"] == base[i].get("digest") for i in paired
            )
            row = dict(
                backend=backend,
                model=model,
                case=case,
                profile=profile,
                pairs=len(paired),
                matches=matches,
                drafted=sum(s["drafted"] for s in trials.values()),
                accepted=sum(s["accepted"] for s in trials.values()),
            )
            issues = []
            if len(paired) < 5 or trials.keys() != base.keys():
                issues.append("incomplete pairing")
            if matches != len(paired):
                issues.append("token mismatch")
            changes = {}
            for metric in METRICS:
                values = [s.get(metric) for s in trials.values()]
                good = all(v is not None and math.isfinite(v) and v > 0 for v in values)
                row[metric] = round(statistics.median(values), 2) if good else None
                baseline = [base[i].get(metric) for i in paired]
                if (
                    not paired
                    or not good
                    or not all(v is not None and math.isfinite(v) and v > 0 for v in baseline)
                ):
                    issues.append(f"missing {metric}")
                    continue
                ratio = statistics.median(trials[i][metric] / base[i][metric] for i in paired)
                changes[metric] = ratio
                regressed = ratio > 1.05 if metric in LOWER_IS_BETTER else ratio < 0.95
                if regressed:
                    issues.append(f"{metric} regression")
            if not (
                changes.get("prefill_tps", 1) >= 1.10
                or changes.get("decode_tps", 1) >= 1.10
                or changes.get("peak_mib", 1) <= 0.90
            ):
                issues.append("gain below 10%")
            row["change_pct"] = {metric: round(100 * (ratio - 1), 2) for metric, ratio in changes.items()}
            row["gate"] = "baseline" if profile == "off" else "fail" if issues else "pass"
            row["issues"] = [] if profile == "off" else issues
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--backends", nargs="+", default=["cpu"], choices=("cpu", "metal", "cuda"))
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument(
        "--profiles", nargs="+", choices=("off", "repeat", "prefill", "memory"), default=["off", "repeat"]
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.pairs < 1 or args.tokens < 1 or not args.output.parent.is_dir():
        parser.error("Supply a positive sample size and an existing output directory")
    if "off" not in args.profiles or len(set(args.profiles)) != len(args.profiles):
        parser.error("Supply unique profiles, including off as the baseline")
    if len(set(args.backends)) != len(args.backends) or len({p.stem for p in args.models}) != len(
        args.models
    ):
        parser.error("Backend and model names must be unique")
    samples = []
    for backend in args.backends:
        for path in args.models:
            model = Model("gguf/" + path.name, path.stem, backend, path.resolve(strict=True))
            for pair in range(args.pairs):
                for profile in args.profiles[:: 1 if pair % 2 == 0 else -1]:
                    options = {"threads": 4}
                    if profile != "off":
                        options["optimization"] = profile
                    worker = Worker(model, 1024, load_options=options)
                    try:
                        worker.ready()
                        sample(worker, "Say hello.", 4)
                        for name, prompt in PROMPTS.items():
                            data = sample(worker, prompt, args.tokens)
                            samples.append(
                                dict(
                                    backend=backend,
                                    model=model.name,
                                    profile=profile,
                                    pair=pair,
                                    case=name,
                                    **data,
                                )
                            )
                    finally:
                        worker.stop()
                    args.output.write_text(json.dumps({"samples": samples}, indent=2) + "\n")
    summary = summarize(samples)
    for row in summary:
        print(row, flush=True)
    args.output.write_text(json.dumps({"samples": samples, "summary": summary}, indent=2) + "\n")


if __name__ == "__main__":
    main()
