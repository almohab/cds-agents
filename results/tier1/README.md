# Tier-1 per-question results (partial release)

**Status (6 December 2026): partial.** Arms **A** (LLM alone) and **B** (single-call RAG)
are complete on all 1,273 MedQA-US questions. Arms C, D_V, D_S, D and the
compute-matched comparator B-SC5 are still running; their files and the analysis
tables will be added here when the runs are complete. No summary statistics are
reported in this folder.

## Files

| File | Content |
|---|---|
| `A.tier1.jsonl` | arm A, one JSON record per question (1,273 lines) |
| `B.tier1.jsonl` | arm B, one JSON record per question (1,273 lines) |
| `manifest.tier1.json` | run manifest: package versions, config, prompt and dataset SHA-256 hashes, backbone settings |
| `SHA256SUMS` | checksums of the files above |

## Fields (per line)

`item_id` (MIRAGE MedQA-US identifier), `arm`, `answer` (option letter), `correct`
(answer equals the MIRAGE key; added by `scripts/make_data_deposit.py`), `confidence`,
`abstained`, `escalated`, `escalation_reasons`, `claims`, `latency_s`,
`prompt_tokens`, `completion_tokens`, `n_calls`, `calls` (per agent call: tokens,
latency, success), `failed`, `failure_reason`, `retrieved` (snippet `id`, textbook
`title`, `source`, retrieval `score`), and `raw` (the model's own output text).

The text of retrieved textbook snippets has been removed: the MedRAG Textbooks corpus
is not the authors' to redistribute. Snippets can be looked up by `id` in the public
corpus (https://huggingface.co/datasets/MedRAG/textbooks). The questions themselves are
not included; rebuild them with `data/prepare_mirage.py` (checked against
`data/tier1_items.sha256`).

Run settings: Qwen2.5-7B-Instruct via Ollama (`qwen2.5:7b-instruct`, Q4_K_M),
temperature 0, seed 20261205, 8,192-token context, on a Google Colab GPU runtime.

## Licence

These data files are released under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). The code in this repository is MIT-licensed.
