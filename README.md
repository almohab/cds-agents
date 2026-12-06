# cds-agents: component-wise evaluation of a human-supervised multi-agent CDS system

Code, protocol and analysis for the study *Component-Wise Experimental Evaluation of a
Human-Supervised Multi-Agent Large Language Model System for Evidence-Grounded
Clinical Decision Support* (manuscript in preparation for *Applied Clinical Informatics*).

> **To run Phase 1 (Tier 1): free on Kaggle → kaggle/KAGGLE_STEPS.md; on your own NVIDIA-GPU PC → RUN_ON_MY_PC.md.**
>
> **Status (6 December 2026).** The Tier-1 experiment is complete: all six arms (A, B, C, D_V, D_S,
> D) answered all 1,273 MedQA-US questions of MIRAGE with Qwen2.5-7B-Instruct (Ollama 0.40.21, Q4_K_M,
> digest 845dbda0ea48). Per-question outputs, run manifests and analysis tables are in
> [`results/tier1/`](results/tier1/). The compute-matched comparator (B-SC5) and the consistency
> sub-study were not run, and the clinician-rated Tier 2 described in `docs/PROTOCOL.md` has **not**
> been conducted. Outputs produced with `configs/smoke_stub.yaml` come from a deterministic rule-based
> stub, not a language model.
>
> **Data are not included.** The MIRAGE questions and the MedRAG Textbooks corpus are
> downloaded from their original sources by `data/prepare_mirage.py` and
> `data/build_corpus.py`; the item file is checked against `data/tier1_items.sha256`
> (see `docs/DATASET.md`). `scripts/make_data_deposit.py` builds the public deposit from
> raw runs and removes the textbook text of retrieved snippets, which may not be
> redistributed.

## What is compared

| Arm | Pipeline |
|---|---|
| A | backbone LLM only |
| B | retrieve 8 snippets → answer (single-call RAG) |
| C | interpreter → multi-query retriever → evidence-grounded reasoner |
| D_V | C + separate-context verifier (1 revision, unsupported claims pruned) |
| D_S | C + safety agent (LLM review + frozen red-flag rules) |
| D | C + verifier + safety + oversight gate (escalated cases → clinician queue) |
| D+H | D after clinician review of escalated cases (`annotation/apply_reviews.py`) |
| B-SC5 | B × 5 at temperature 0.7, majority vote (compute-matched, Tier 1, secondary) |

All arms share the backbone, decoding, output schema, corpus, retriever and an
8-snippet context, and every arm may abstain or escalate.

## Layout

```
cdsa/                 package
  llm.py              OpenAI-compatible client (stdlib only) + offline StubLLM
  retrieval.py        BM25, MedCPT dense retrieval, reciprocal-rank fusion
  prompts.py          every prompt, verbatim (hashed into each run manifest)
  orchestrator.py     dependency-free state-graph runner (+ optional LangGraph export)
  pipelines.py        agent nodes and the six automated arms
  safety_rules.py     deterministic red-flag rules (clinicians must review and freeze)
  runner.py           runs arms over items; resumable JSONL logs; manifests
  stats.py            McNemar (exact, mid-p), Cochran's Q, Holm, bootstrap, Wilcoxon,
                      kappa (Cohen, weighted, Fleiss), Brier, ECE, AUROC, Wilson
  evaluation/metrics.py  metric definitions (formulas in the docstring)
  evaluation/judge.py    claim-support judge + blinded clinician rating sheets
analysis/run_all.py   the prespecified analysis; every Results number comes from here
analysis/power_mcnemar.py  exact power of the McNemar test (sample size)
data/                 MIRAGE sampling, corpus build, vignette schema + freezer, DRAFT examples
annotation/           rating guide, D+H construction
configs/              experiment.yaml (study), smoke_stub.yaml (offline check)
docs/                 PROTOCOL.md (SAP), DATASET.md, POWER.md, ERROR_ANALYSIS.md, architecture.dot
results_power/        executed sample-size tables and Figure 1
tests/                32 tests
```

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# 0. offline check (no network, no model): must print "32 passed"
python -m pytest -q

# 1. data
#    put MIRAGE benchmark.json at data/raw/mirage/benchmark.json
#    put MedRAG textbooks + statpearls chunks at data/raw/medrag/<corpus>/chunk/*.jsonl
python data/prepare_mirage.py --config configs/experiment.yaml      # all 1,273 MedQA-US items
python data/build_corpus.py   --config configs/experiment.yaml
#    clinicians write + adjudicate 150 vignettes (docs/DATASET.md), then:
python data/freeze_vignettes.py data/vignettes/vignettes_adjudicated.jsonl data/vignettes/vignettes_frozen.jsonl

# 2. fill configs/experiment.yaml (backbone model id + revision, judge model, prices),
#    register docs/PROTOCOL.md, export CDSA_BACKBONE_API_KEY / CDSA_JUDGE_API_KEY if needed

# 3. runs
python -m cdsa.runner --config configs/experiment.yaml --tier 1 --out runs/main
python -m cdsa.runner --config configs/experiment.yaml --tier 2 --out runs/main
python -m cdsa.runner --config configs/experiment.yaml --tier 1 --consistency --out runs/consistency
python -m cdsa.runner --config configs/experiment.yaml --tier 1 --self_consistency --out runs/sc
python -m cdsa.runner --config configs/experiment.yaml --tier 2 --contradiction --out runs/contradiction

# 4. human steps (annotation/README.md)
#    oversight reviewer completes annotation/completed/oversight_reviews.csv from runs/main/oversight_queue_tier2.jsonl
python annotation/apply_reviews.py runs/main/D.tier2.jsonl annotation/completed/oversight_reviews.csv runs/main/DH.tier2.jsonl
python -m cdsa.evaluation.judge --config configs/experiment.yaml --runs runs/main --items data/vignettes/vignettes_frozen.jsonl
python -m cdsa.evaluation.judge --config configs/experiment.yaml --runs runs/contradiction --items data/vignettes/vignettes_frozen.jsonl --sheets annotation/sheets_probe
#    two raters complete annotation/sheets/response_sheet.csv, claim_audit.csv and sheets_probe/response_sheet.csv -> merge -> adjudicate

# 5. analysis
python analysis/run_all.py --config configs/experiment.yaml --runs runs/main --out results \
  --annotations annotation/completed/merged.csv --uid_key annotation/sheets/response_uid_key.csv \
  --claim_audit annotation/completed/claim_audit.csv --consistency runs/consistency --sc runs/sc \
  --contradiction runs/contradiction --contradiction_annotations annotation/completed/merged_probe.csv \
  --contradiction_uid_key annotation/sheets_probe/response_uid_key.csv
```

Dense retrieval (`hybrid_rrf`, the study setting) needs `torch` and `transformers`
and downloads the MedCPT encoders; `retrieval.method: bm25` runs without them.
LangGraph is optional: `build_graph(arm).to_langgraph()` compiles the same graph.
Neither LangGraph nor MedCPT was executed in the authoring environment.

## Integrity rules for whoever runs this

- Freeze and hash the data, prompts, red-flag rules and config before the first call on study items.
- Report every arm and every prespecified outcome, including null and unfavourable ones.
- Never fill a manuscript `[RUN]` field by hand: copy it from `results/`.
- Log deviations in docs/PROTOCOL.md §11.
