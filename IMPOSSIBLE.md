# IMPOSSIBLE.md

Empirical log of ambitious tasks the agent tried and failed to pass under real
verification. Re-run entries as checks, prompts, and models improve.

---

## [2026-12-13] A faster universal GGUF default

- **Status:** `OPEN`
- **Diagnosis:** `model-ceiling`
- **Model / Harness:** Codex with LMengine, SmolLM2-135M-Instruct and tiny1m Q4_0 on the M3 Pro
- **Goal:** Find a profile worth enabling for both local models on CPU and Metal.
- **Prompt used:**
  > Run five paired trials on repeated text and ordinary prose. Require exact greedy output, at least 10% higher throughput or lower memory, and at most 5% regression in every other key metric.
- **Context:** Local changes from `3a3789b`, llama.cpp `1848628`, [benchmark and evidence](docs/optimization-results.md).
- **Failing check:** Run [the paired benchmark command](docs/runtime-validation.md#reproduction). On December 13, drafting passed one of eight workloads. The Q8 profile matched 15 of 40 Off sequences. The December 15 rerun again found one drafting pass and 15 Q8 matches. On tiny1m with CPU and repeated text, zero of 40 proposals were accepted, median decode fell from 7,117.04 to 6,022.94 tok/s and peak sampled RSS rose from 22.38 to 38.31 MiB. Only one of eight tuned-prefill workloads passed on the rerun.
- **Next time, try:** Keep all profiles opt-in. Test a per-workload selection rule using a separate set of prompts and bound the cost of misses. Evaluate longer prompts separately. Retain exact ID comparison and report any lossy cache mode independently.

---

## [2026-12-13] Useful replies with untrained recurrent and binary weights

- **Status:** `OPEN`
- **Diagnosis:** `model-ceiling`
- **Model / Harness:** Codex with SmolLM2-135M-Instruct and Qwen3 LittleBit on Metal
- **Goal:** Check if applying recurrent passes and continuous hidden-state feedback to ordinary weights preserves usable answers.
- **Prompt used:**
  > Name one color of the sky.
- **Context:** `tools/check_modes.py` and `littlebit_runtime/packing.py` in the working tree based on `3a3789b`. Loop used two passes and Coconut used one latent step. No model training was requested.
- **Failing check:** Run `.venv/bin/python tools/check_modes.py gguf/SmolLM2-135M-Instruct.gguf --backend metal --modes off loop coconut both --tokens 8`. The December 15 Both answer was `---_----`, consistent with the five-token December 13 prefix `---_-`. Qwen3 LittleBit produced spaces. One untrained SmolLM2 LittleBit initialization also repeated “linestyle” with recurrence off. Independent logit replay passed. That establishes numerical behavior only.
- **Next time, try:** Compare a checkpoint specifically trained for the feedback protocol and a calibrated or trained LittleBit checkpoint against their originals on held-out prompts. Keep the experiments labeled and off by default.

---

## [2026-12-15] Real BasinKV CUDA execution

- **Status:** `OPEN`
- **Diagnosis:** `missing-check`
- **Model / Harness:** Codex on an Apple M3 Pro with CPU and Metal
- **Goal:** Validate the external Betelgeuse Qwen4 profile, including populated-context memory and speed.
- **Prompt used:**
  > Gate the NVIDIA-only optimization on actual backend, model and hardware support.
- **Context:** `littlebit_runtime/betelgeuse.py`, `rust/launch.rs` and [hardware requirements](docs/runtime-validation.md#optional-betelgeuse-server).
- **Failing check:** The host has no CUDA SM86 adapter. `.venv/bin/python -m pytest tests/test_betelgeuse.py -q` verifies rejection and mocked launch checks. These checks cannot demonstrate CUDA execution, NVFP4 accuracy or a full 524,288-token context.
- **Next time, try:** Run on the target Linux SM86 host with a trusted bel-server and matching Qwen4 pair. Verify short-context greedy output, then increase populated input in stages, recording VRAM, RAM, latency, acceptance and agreement against a reference.

---

## [2026-12-15] Completion and cancellation during worker reload

- **Status:** `SOLVED`
- **Diagnosis:** `missing-check`
- **Model / Harness:** Codex and the real local streaming API on CPU and Metal
- **Goal:** Cancel one model while a second finishes, retry, reload, then batch two bounded requests.
- **Prompt used:**
  > Exercise independent cancellation and immediate reuse with two loaded models.
- **Context:** `littlebit_runtime/web.py`, `littlebit_runtime/scheduler.py` and `tools/check_concurrency.py`.
- **Failing check:** In the [concurrency check](docs/runtime-validation.md#reproduction), a client could receive the final stream marker before the worker lock was released. An immediate reload could observe the worker as busy.
- **Next time, try:** Keep the client retry and reload adjacent to completion with no sleeps. Run on both CPU and Metal.
- **Solved on:** 2026-12-15 with Codex. The gateway now publishes completion after releasing the scheduler slot. Both real-worker checks passed, including deterministic retry, batching and single-model recovery.

---

## [2026-12-15] Compatibility run with Rust disabled

- **Status:** `SOLVED`
- **Diagnosis:** `missing-check`
- **Model / Harness:** Codex and pytest on the Python compatibility path
- **Goal:** Preserve the original model-switching and InferSSD trace behavior.
- **Prompt used:**
  > Run the entire existing suite with the Rust extension disabled.
- **Context:** `littlebit_runtime/web.py`, working tree based on `3a3789b`.
- **Failing check:** `LMENGINE_DISABLE_RUST=1 .venv/bin/python -m pytest tests -q` initially failed `test_ssd_stream_missing_tokens_reports_clear_note` and `test_model_switch_stream_and_errors`. The trace lost its InferSSD label and a mock context field was treated as a byte count.
- **Next time, try:** Retain the full compatibility run and the adapter-specific warning check whenever telemetry changes.
- **Solved on:** 2026-12-15 with Codex. Restored adapter-specific wording and validated numeric telemetry before serialization. The full fallback run passed.

---

## [2026-12-15] Native and portable validation setup

- **Status:** `SOLVED`
- **Diagnosis:** `missing-check`
- **Model / Harness:** Codex, Cargo debug tests, pytest and local GGUF workers on macOS
- **Goal:** Exercise the same worker builds, folder identifiers and context bounds in the test harness and the app.
- **Prompt used:**
  > Verify the native runtime, external folders and live concurrent streams on the installed CPU and Metal builds.
- **Context:** `rust/build.rs`, `littlebit_runtime/folders.py`, `tools/check_concurrency.py`.
- **Failing check:** During development, the all-feature Cargo test executable could not resolve the native libraries outside the worker directory. Folder tests exposed noncanonical paths. The initial tiny1m live check also exceeded the model's 256-token budget.
- **Next time, try:** Repeat the [reproduction commands](docs/runtime-validation.md#reproduction) with canonical temporary roots and explicit per-model token budgets.
- **Solved on:** 2026-12-15 with Codex. Debug tests use the selected native library directory. Folder roots are canonicalized. The tiny1m request reserves at most 112 input and 96 output tokens. The all-feature suite and CPU and Metal live checks passed.

---

## [2026-12-19] Reliable answers from all seven saved variants

- **Status:** `OPEN`
- **Diagnosis:** `model-ceiling`
- **Model / Harness:** Codex with LMengine, Qwen4-35B-A3B-MLX-4bit on Metal and SmolLM2-135M-Instruct Q8_0 on CPU and Metal
- **Goal:** Preserve useful answers when any combination of Loop, Coconut and LittleBit runs after a restart.
- **Prompt used:**
  > Make every combination selectable and runnable from a local model folder. Check “What is the capital of France?” and “How many days are in a week?” on Qwen4 and “Name one color of the sky.” and “What is two plus two?” on SmolLM2.
- **Context:** Working tree based on `cbbc909`. The builder uses independent decoder caches, continuous hidden-state feedback and actual binary projection factors. All sources were left intact.
- **Failing check:** Follow [the variant reproduction commands](docs/variant-validation.md#reproduce) and require the expected answers in the 12-token replies. Qwen4 with Loop repeated “officially” instead of giving a week length. Loop + Coconut repeated “love” on the France prompt. The three-feature SmolLM2 reply contained only punctuation. Reducing the scope of packing improved some LittleBit-only replies. This did not fix recurrence. The results preclude a general production-quality claim.
- **Next time, try:** Evaluate checkpoints trained for recurrent and latent feedback, then compare calibrated and trained binary factors against their original models on a larger held-out set. Require adapter-specific cache replay and answer checks before enabling additional architectures.
