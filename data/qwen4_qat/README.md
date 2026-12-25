# Qwen4 QAT sample set

30 English-language training conversations, 13,501 tokens, 82–1,444 tokens per example. All three files represent the same examples in the same shuffled order (seed 42). Use one representation per run.

- **text.jsonl** contains one rendered `text` field per line. Tokenize without adding special tokens. Do not apply another chat template.
- **tokens.jsonl** contains `id`, `input_ids`, `attention_mask` and `assistant_masks`. Rows are unpadded. For causal LM training copy the input IDs to labels and mask padding with -100. For assistant-only supervision also mask positions where assistant_masks is zero.
- **train.jsonl** contains structured messages, tools, rendered text, source row references, metadata and token counts. Use a JSON reader per line since tool schemas and arguments vary across records.

The local checkpoint was lmstudio-community/Qwen4-35B-A3B-MLX-4bit. Rendering used Transformers 5.23.0 with the bundled tokenizer_config.json Jinja template, reasoning_effort=xhigh, add_generation_prompt=false and the saved LMengine prompt “You are a helpful assistant”. The template emits its own effort/tool system block before the supplied system message. No reasoning was invented for turns without a trace. Those turns contain empty think tags, so this sample is unsuitable as a standalone dataset for teaching extended reasoning.

Template SHA-256: fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f

## Selection and attribution

Selected six per source from Hugging Face viewer rows 0–599 of each split. Selection favored varied tasks, coherent answers, complete conversations and compatibility with 2,048-token blocks. This is a curated sample, not a global ranking. Source licenses and attribution requirements remain applicable. The source cards are linked below.

| Source | Config / split | Adaptation | Tokens |
| --- | --- | --- | ---: |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | sample-10BT / train | New educational questions and answers inspired by high-scoring articles. Original URLs and IDs are in metadata. | 611 |
| [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) | all / train | Single- and multi-turn conversations. Edited one writing answer for clarity. | 2,980 |
| [OpenMathInstruct-2](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2) | default / train | Augmented problems with worked solutions. Each boxed result matches the source answer. | 2,396 |
| [SelfCodeAlign](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k) | default / train | Instruction and response pairs. Revised examples 37, 59, 65 and 107. Python syntax checked, code not executed. | 1,879 |
| [NVIDIA Nemotron SFT Agentic v4](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v4) | default / tool_calling | Synthetic calls and responses. Kept schemas for called functions only, parsed argument objects and preserved tool IDs and supplied reasoning. | 5,635 |

Tool results are synthetic training data. No live calls were made. All 8 calls matched response IDs and passed argument schema validation. All rows round-tripped through the local tokenizer. Content was not exhaustively fact-checked.

This is a small pilot set with no evaluation split. Equal row counts give unequal token weights. LMengine’s Retrain action reads the structured file and uses the token masks for Qwen4. The standalone LittleBit CLI requires a custom loader for JSONL files.
