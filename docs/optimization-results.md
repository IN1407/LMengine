# CPU and Metal profile measurements

**Decision on December 13, confirmed December 15, 2026.** Keep all profiles off by default. Repetition was the one reliable win for n-gram drafting on SmolLM2 with Metal. The same choice cost memory and often speed on tiny1m. Using a Q8 KV cache changed the greedy token sequence in 25 of 40 comparisons on each date, including some substantially shorter answers.

| Profile | Dec 13 workloads passing | Dec 15 workloads passing | Exact matches per date |
| --- | ---: | ---: | ---: |
| N-gram drafting | 1 / 8 | 1 / 8 | 40 / 40 |
| Tuned prefill | 3 / 8 | 1 / 8 | 40 / 40 |
| Q8 KV cache | 1 / 8 | 0 / 8 | 15 / 40 |

On repeated text with SmolLM2 and Metal, drafting raised median decode speed from **237.70 to 490.55 tok/s** on December 15. Median time to first text fell from 10.32 to 10.24 ms. Peak sampled RSS rose from 391.38 to 409.06 MiB. The earlier paired run measured 202.73 to 397.44 tok/s, 11.95 to 12.17 ms and 392.05 to 409.36 MiB. Both runs accepted all 165 proposed tokens across five trials. The prose prompt produced zero drafts on this model.

## Method

- Apple M3 Pro, macOS arm64, native GGUF server based on llama.cpp `1848628` with this project's patches. One local worker at a time, four CPU threads, a 1,024-token context, no concurrency. Use the two local checkpoints listed below. Weights are not distributed.
- Five matched trials per backend, model, and prompt. Alternate profile order each trial. Start a new worker per profile and trial. Warm it with a separate four-token request. Stream up to 64 tokens with temperature zero, seed 32 and prompt caching disabled. Time generation after load and warmup. Each date's comparison contains 160 measurements.
- The repeated prompt asks for seven copies of “red blue green”. The prose prompt asks for a student explanation of the water cycle. See [the benchmark](../tools/bench_profiles.py) for exact text and request fields.
- TTFT measures from the local HTTP request to the first nonempty content or reasoning delta. Prompt and decode speeds come from server timings. RSS is the maximum process resident size sampled during generation every 25 ms, including sampling overhead. Short runs can have very few samples. This is neither total device memory nor a high-water mark for loading. Prompt throughput is noisy on short inputs.
- A workload passes when all five greedy ID digests match Off, a median paired throughput gain or RSS reduction reaches 10%, and no other metric regresses more than 5%. Calculate the median of the five per-trial ratios before rounding. The displayed numbers are medians for each column, so dividing them can give a different result. Missing measurements fail the gate. A pass on one workload does not qualify a profile for general use.
- [Raw measurements](optimization-trials.csv) include the eight initial baselines and both 160-sample comparisons. Each digest is SHA-256 over the JSON array of generated token IDs. The CSV omits model paths, prompts and responses.

## December 15 medians

The arrow shows the favorable direction. A dash under acceptance means there were no proposals. “Matches” counts complete greedy ID sequences identical to the corresponding Off trial.

### SmolLM2-135M-Instruct

| Backend | Input | Profile | TTFT ms ↓ | Prompt tok/s ↑ | Decode tok/s ↑ | Peak MiB ↓ | Accepted / drafted | Matches | Gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| CPU | Repeat | Off | 47.39 | 1,411.81 | 287.98 | 322.39 | — | — | Baseline |
| CPU | Repeat | N-gram | 43.42 | 1,539.53 | 386.54 | 341.06 | 165 / 165 | 5 / 5 | Fail |
| CPU | Repeat | Prefill | 43.48 | 1,539.20 | 311.35 | 322.39 | — | 5 / 5 | Fail |
| CPU | Repeat | Q8 KV | 45.17 | 1,479.77 | 306.69 | 312.27 | — | 0 / 5 | Fail |
| CPU | Prose | Off | 40.79 | 1,187.28 | 312.86 | 325.38 | — | — | Baseline |
| CPU | Prose | N-gram | 40.90 | 1,181.49 | 313.84 | 344.09 | — | 5 / 5 | Fail |
| CPU | Prose | Prefill | 40.95 | 1,179.85 | 315.77 | 325.38 | — | 5 / 5 | Fail |
| CPU | Prose | Q8 KV | 41.90 | 1,148.31 | 314.69 | 312.66 | — | 0 / 5 | Fail |
| Metal | Repeat | Off | 10.32 | 7,515.27 | 237.70 | 391.38 | — | — | Baseline |
| Metal | Repeat | N-gram | 10.24 | 7,410.84 | 490.55 | 409.06 | 165 / 165 | 5 / 5 | **Pass** |
| Metal | Repeat | Prefill | 10.21 | 7,453.13 | 226.31 | 391.44 | — | 5 / 5 | Fail |
| Metal | Repeat | Q8 KV | 11.12 | 6,828.85 | 212.98 | 384.75 | — | 5 / 5 | Fail |
| Metal | Prose | Off | 10.45 | 5,421.33 | 234.30 | 394.31 | — | — | Baseline |
| Metal | Prose | N-gram | 10.45 | 5,393.36 | 240.37 | 412.14 | — | 5 / 5 | Fail |
| Metal | Prose | Prefill | 10.42 | 5,348.22 | 235.26 | 394.38 | — | 5 / 5 | Fail |
| Metal | Prose | Q8 KV | 11.03 | 4,925.58 | 223.25 | 386.34 | — | 0 / 5 | Fail |

### tiny1m.Q4_0

| Backend | Input | Profile | TTFT ms ↓ | Prompt tok/s ↑ | Decode tok/s ↑ | Peak MiB ↓ | Accepted / drafted | Matches | Gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| CPU | Repeat | Off | 4.30 | 60,308.56 | 7,117.04 | 22.38 | — | — | Baseline |
| CPU | Repeat | N-gram | 5.04 | 53,549.19 | 6,022.94 | 38.31 | 0 / 40 | 5 / 5 | Fail |
| CPU | Repeat | Prefill | 5.29 | 54,020.10 | 6,853.04 | 22.39 | — | 5 / 5 | Fail |
| CPU | Repeat | Q8 KV | 5.39 | 54,522.40 | 6,310.10 | 21.30 | — | 0 / 5 | Fail |
| CPU | Prose | Off | 3.17 | 72,679.51 | 9,710.23 | 23.00 | — | — | Baseline |
| CPU | Prose | N-gram | 3.32 | 74,640.29 | 8,257.96 | 39.08 | 10 / 40 | 5 / 5 | Fail |
| CPU | Prose | Prefill | 3.91 | 67,977.07 | 8,683.67 | 23.05 | — | 5 / 5 | Fail |
| CPU | Prose | Q8 KV | 3.85 | 78,598.48 | 8,605.38 | 21.81 | — | 0 / 5 | Fail |
| Metal | Repeat | Off | 3.97 | 57,384.34 | 993.11 | 99.02 | — | — | Baseline |
| Metal | Repeat | N-gram | 3.89 | 58,081.95 | 952.14 | 114.53 | 0 / 40 | 5 / 5 | Fail |
| Metal | Repeat | Prefill | 4.01 | 56,678.38 | 978.63 | 98.92 | — | 5 / 5 | Fail |
| Metal | Repeat | Q8 KV | 4.27 | 52,524.43 | 888.27 | 97.53 | — | 5 / 5 | Fail |
| Metal | Prose | Off | 3.73 | 42,346.94 | 1,309.91 | 99.31 | — | — | Baseline |
| Metal | Prose | N-gram | 3.41 | 43,184.18 | 1,152.98 | 115.02 | 10 / 40 | 5 / 5 | Fail |
| Metal | Prose | Prefill | 3.76 | 47,239.61 | 1,044.65 | 99.39 | — | 5 / 5 | **Pass** |
| Metal | Prose | Q8 KV | 3.82 | 44,527.90 | 1,084.80 | 97.58 | — | 5 / 5 | Fail |

## Baseline comparison

The first measurement was a single pre-change run per workload on December 13. Every Off, N-gram and Prefill trial in both five-pair runs reproduced that workload’s original greedy token sequence. Use the paired measurements above for speed comparisons. The initial single samples below also include load-independent timing variation.

| Model | Backend | Input | Initial → final Off TTFT ms | Initial → final Off decode tok/s | Initial → final Off peak MiB |
| --- | --- | --- | ---: | ---: | ---: |
| SmolLM2 | CPU | Repeat | 58.64 → 47.39 | 184.35 → 287.98 | 322.38 → 322.39 |
| SmolLM2 | CPU | Prose | 45.04 → 40.79 | 260.43 → 312.86 | 325.39 → 325.38 |
| tiny1m | CPU | Repeat | 2.94 → 4.30 | 9,036.14 → 7,117.04 | 22.53 → 22.38 |
| tiny1m | CPU | Prose | 3.63 → 3.17 | 9,398.78 → 9,710.23 | 23.17 → 23.00 |
| SmolLM2 | Metal | Repeat | 108.17 → 10.32 | 214.86 → 237.70 | 391.73 → 391.38 |
| SmolLM2 | Metal | Prose | 11.10 → 10.45 | 214.45 → 234.30 | 394.59 → 394.31 |
| tiny1m | Metal | Repeat | 3.10 → 3.97 | 1,987.70 → 993.11 | 97.97 → 99.02 |
| tiny1m | Metal | Prose | 2.47 → 3.73 | 2,155.17 → 1,309.91 | 98.45 → 99.31 |
