# Tier-1 per-question results (complete)

**Status (6 December 2026): complete.** All six arms answered all 1,273 MedQA-US questions of MIRAGE,
each exactly once, with no failed calls. The compute-matched comparator (B-SC5) and the 100-item
consistency sub-study in the protocol were not run (see the paper's deviations); the clinician-rated
Tier 2 has not been conducted.

| Arm | Configuration | File | Run on |
|---|---|---|---|
| A | LLM alone | `A.tier1.jsonl` | Google Colab, 1 × T4, 4 concurrent requests |
| B | single-call RAG | `B.tier1.jsonl` | Google Colab, 1 × T4, 4 concurrent requests |
| C | three-agent pipeline | `C.tier1.jsonl.gz` | Kaggle, 2 × T4, 16 concurrent requests |
| D_V | C + separate-context verifier | `D_V.tier1.jsonl.gz` | Kaggle, 2 × T4, 16 concurrent requests |
| D_S | C + safety agent | `D_S.tier1.jsonl.gz` | Kaggle, 2 × T4, 16 concurrent requests |
| D | C + verifier + safety agent + oversight gate | `D.tier1.jsonl.gz` | Kaggle, 2 × T4, 16 concurrent requests |

Every run used the same code, prompts (SHA-256 `5a017444…`), frozen item file (`e28186ea…`), corpus
(MedRAG Textbooks, 125,847 snippets, `a301d812…`), configuration (apart from the arm list) and model build
(Ollama 0.40.21, `qwen2.5:7b-instruct`, Q4_K_M, digest `845dbda0ea48…`), at temperature 0 with seed
20261205. Manifests: `manifest.tier1.json` (Colab run, arms A and B), `manifest_kaggle_arms_C_D.json`,
`manifest_kaggle_arms_DS_DV.json`. Latency is comparable within, not between, the two machines.

Files ending in `.gz` are gzip-compressed JSON Lines (`gunzip` or `pandas.read_json(..., lines=True)` reads them); the checksums in `SHA256SUMS` are of the uncompressed files and of the `.gz` files.

## Fields (per line)

`item_id` (MIRAGE MedQA-US identifier), `arm`, `answer` (option letter), `correct` (answer equals the
MIRAGE key; added by `scripts/make_data_deposit.py`), `confidence`, `abstained` (the system declared
insufficient evidence; the selected option is still scored in the primary analysis), `escalated`,
`escalation_reasons`, `claims`, `latency_s`, `prompt_tokens`, `completion_tokens`, `n_calls`, `calls`,
`failed`, `failure_reason`, `retrieved` (snippet `id`, textbook `title`, `source`, retrieval `score`) and
`raw` (the model's own output text).

The text of retrieved textbook snippets has been removed: the MedRAG Textbooks corpus is not the authors'
to redistribute. Snippets can be looked up by `id` in the public corpus
(https://huggingface.co/datasets/MedRAG/textbooks). The questions are not included; rebuild them with
`data/prepare_mirage.py` (checked against `data/tier1_items.sha256`).

## Analysis (`analysis/`)

Produced by `analysis/run_all.py` from these files: `t1_accuracy.csv` (per arm), `t1_pairwise.csv`
(paired contrasts: exact McNemar, mid-p, Holm within the three confirmatory contrasts, bootstrap CIs;
latency and token Wilcoxon tests), `results.json` (including Cochran's Q),
`t1_sensitivity_strict_*.csv` (sensitivity analysis counting answers flagged as insufficient evidence as
wrong), `env.json` (run environments) and `figure2_accuracy_vs_latency.png`.

## Licence

These data files are released under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
The code in this repository is MIT-licensed.
