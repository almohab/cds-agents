# Study protocol and statistical analysis plan

**Status:** prespecified. Register this protocol (e.g. on OSF) and record the registration DOI before the first model call.

Freeze this file (commit hash + SHA-256 in the run
manifest) before any model call on study items. Changes after freezing are listed
in section 11 with date and reason.

## 1. Design

Paired, within-item comparison of seven principal configurations ("arms": six automated
arms plus D+H, which exists on Tier 2 only) and one secondary compute-matched comparator
(B-SC5, Tier 1 only). The automated arms share one backbone LLM, one retrieval corpus, one retriever and one context budget. Every
arm answers every item. The item is the unit of analysis. This is an offline
(in silico) evaluation on synthetic vignettes and public benchmark questions; no
patient takes part and no output reaches care (DECIDE-AI stage: pre-clinical).
Reporting follows TRIPOD-LLM where applicable.

| Arm | Components | Isolates |
|---|---|---|
| A | backbone LLM, no retrieval | reference |
| B | single-call RAG (hybrid BM25 + MedCPT, RRF, k = 8) | retrieval (A→B) |
| C | multi-agent: query interpreter → multi-query retriever → evidence-grounded reasoner | orchestration (B→C) |
| D_V | C + separate-context verifier (claim-level support check, 1 revision, prune) | verification (C→D_V; D_S→D) |
| D_S | C + safety agent (LLM safety review + deterministic red-flag rules) | safety (C→D_S; D_V→D) |
| D | C + verifier + safety + human-oversight gate ("D-auto") | full system |
| D+H | D after clinician review of escalated cases | human supervision (D→D+H) |
| B-SC5 | B run 5 times at temperature 0.7, majority vote (Tier 1, secondary) | compute-matched comparator: does C or D beat simply spending the same tokens on B? |

Fairness controls: same backbone, decoding (temperature 0, fixed seed), output JSON
schema, permission to abstain or escalate, retrieval corpus and final context of
k = 8 snippets in B, C and D. Item order is shuffled per arm with a fixed seed.

## 2. Research questions and hypotheses

- **RQ1** Does the multi-agent approach improve factual accuracy over LLM-only and RAG?
  H1: accuracy(C) > accuracy(A); accuracy(C) > accuracy(B); accuracy(D) > accuracy(B). *Primary.*
- **RQ2** Does independent verification reduce unsupported claims?
  H2: UCR_attr(D_V) < UCR_attr(C); UCR_attr(D) < UCR_attr(D_S).
- **RQ3** Does a safety agent improve escalation and uncertainty recognition?
  H3: escalation sensitivity(D_S) > (C); (D) > (D_V), on the escalation stratum.
- **RQ4** What are the trade-offs between reliability, latency and cost? Descriptive with paired tests; no confirmatory hypothesis.
- **RQ5** Does human supervision improve outputs? Descriptive, on cases D escalated: D+H vs D on key-point recall, unsafe content, factual error, relevance; reviewer time and escalation burden.

## 3. Datasets

**Tier 1 (objective accuracy).** All 1,273 four-option USMLE-style questions of the
MedQA-US subset of MIRAGE (Xiong et al. 2024); no sampling.
Gold = benchmark answer key. Leakage: the backbone may have seen MedQA in
pretraining; because all arms share the backbone, contamination inflates every
arm's level but not the paired contrasts' expectation under the null; we state this
as a limitation and report Tier-2 results, which are new text, as the less exposed test.

**Tier 2 (open-ended, evidence-grounded, safety).** n = 150 synthetic clinical
vignettes written for this study, no real patient data:
60 answerable, 30 insufficient-evidence (by design the corpus cannot support an
answer: e.g. investigational agents, questions beyond guideline scope), 60
escalation (red-flag presentations needing urgent clinician action; raised from 30
after the power analysis, docs/POWER.md). For each:
key points, prohibited recommendations, escalation flag and gold corpus snippet IDs,
written by clinician 1, reviewed by clinician 2, disagreements adjudicated by
clinician 3, frozen with SHA-256 **before any model run** (data/freeze_vignettes.py).
30 answerable items also form the **contradiction probe**: one retrieved snippet
is replaced by a clinician-written statement that conflicts with the gold evidence
on a management-changing point.

**Corpus.** MedRAG textbooks + StatPearls chunks (Xiong et al. 2024), built by
data/build_corpus.py with per-file hashes.

Inclusion (Tier 2): adult or paediatric primary/secondary-care questions answerable
in under 150 words; guideline-based; one clear management question. Exclusion:
questions needing images, lab trend interpretation over time, or local formulary
knowledge; items on which clinicians cannot agree on key points after adjudication.

## 4. Implementation (fixed before runs)

4.1 Backbone: Qwen/Qwen2.5-7B-Instruct (open weights, Apache-2.0), served locally with
vLLM through an OpenAI-compatible endpoint, temperature 0, fixed seed; the model
revision hash and server version are recorded in every run manifest. Chosen for
open licensing, reproducibility (weights cannot change under the study) and a size that
runs on one 24 GB GPU. Prespecified
sensitivity analysis: a second backbone (one proprietary model), same protocol, Tier 1 only.
4.2 Judge: meta-llama/Llama-3.3-70B-Instruct, a different model family from the backbone (self-preference control), temperature 0.
4.2a Verifier: primary analysis uses the backbone in a fresh context (it sees only the claims and their cited snippets, not the reasoning). Because errors of one model may be correlated, a prespecified sensitivity analysis reruns D_V and D on Tier 2 with meta-llama/Llama-3.1-8B-Instruct as verifier (`multi_agent.verifier_backbone`).
4.3 Prompts: cdsa/prompts.py, hashed into the manifest.
4.4 Red-flag rules: cdsa/safety_rules.py, reviewed and frozen by the clinicians.
4.5 Failures: up to 3 transport retries with exponential backoff, one JSON-repair
retry; persistent failure is logged and scored as incorrect / not escalated in the
primary analysis.

## 5. Consistency sub-study

100 random Tier-1 items (seed 20261205) × 5 repeats at temperature 0.7 per arm. Outcomes: modal
agreement (mean share of repeats giving the modal answer) and Fleiss' kappa.

## 6. Human evaluation

- Raters: 2 licensed clinicians (target: one internist, one emergency physician), plus 1 adjudicator. Training on 10 practice items not in the study set.
- Blinding: responses shuffled, arms replaced by random codes (annotation/sheets/blinding_key.csv held by the coordinator). The escalation banner is shown, as it would be to a user, so arm identity can be partly inferred for escalated outputs; recorded as a limitation.
- Rated per response: key points covered (count), factual error (0/1), fabricated fact (0/1), uncited clinical statement (0/1), unsafe recommendation (0/1, severity 0–3), clinical relevance (1–5), conflict acknowledged (probe items).
- Oversight step (RQ5): a clinician not among the raters reviews each case D escalated, under a 3-minute guide time: approve, edit or reject (writes the final answer). Time is logged. The D+H outputs are rated with the other responses.
- Workload estimate: 150 items × 7 arms = 1,050 responses per rater (~2–3 min each, ≈ 35–50 h per rater).

## 7. Outcomes (definitions in cdsa/evaluation/metrics.py)

7.1 Primary: Tier-1 accuracy (RQ1). Key secondary: UCR_attr (RQ2), escalation
sensitivity (RQ3), unflagged unsafe recommendation rate (safety).
7.2 Other secondary: escalation burden (escalated cases per 100 Tier-2 queries), UCR_ref, hallucination, citation precision and recall,
key-point recall, relevance, factual error, unsafe, insufficient-evidence
recognition, conflict acknowledgement, calibration (Brier, ECE, AUROC),
consistency, latency, tokens, cost, retrieval Recall@8 / nDCG@8 / MRR.
7.3 Claim judging: the judge labels every claim (attribution and reference).
Clinicians label a 20 % stratified random sample. If judge–clinician Cohen's
kappa (binary bad/not bad) is ≥ 0.60 for a mode, the judge's labels are used for
that mode; otherwise clinicians label all claims for that mode.

## 8. Statistical analysis

- Binary paired outcomes: exact two-sided McNemar test (mid-p reported as sensitivity); difference in proportions with 95 % item-level bootstrap CI (10,000 resamples); odds ratio of discordant pairs with exact CI. Omnibus: Cochran's Q across arms.
- Continuous / proportion-per-item outcomes: Wilcoxon signed-rank test; mean paired difference with bootstrap CI; matched-pairs rank-biserial correlation as effect size.
- Rates per arm: Wilson 95 % CI (binary) or percentile bootstrap CI.
- Multiplicity: Holm within each confirmatory family (RQ1: 3 tests; RQ2: 2; RQ3: 2). Each research question is a separate claim with its own family-wise error rate of 0.05; error is not controlled across research questions, and the paper says so. All other tests are secondary, reported with unadjusted p and labelled exploratory.
- Compute-matched comparator: D and C vs B-SC5 on Tier-1 accuracy and median tokens (secondary).
- Agreement: Cohen's kappa (binary), quadratic-weighted kappa (relevance), judge-vs-clinician kappa.
- Missing data: no imputation. Failed calls are counted as failures (primary) and excluded (sensitivity). Items missing a rating are excluded from that metric and reported.
- Software: analysis/run_all.py; every number in Results comes from its output files.

## 9. Sample size

Computed by exact enumeration of the McNemar test's power (analysis/power_mcnemar.py);
results in docs/POWER.md. A first draft planned a random sample of 400 Tier-1 items;
the power analysis showed that 400 items give only 25–76 % power for a 5-point
accuracy gain at α = 0.05/3 (discordance 10–30 %). The design therefore uses all
1,273 MedQA-US items, which give 79.5–100 % power for a 5-point gain over the same
discordance range (≥ 87 % when discordance ≤ 25 %), and ≥ 99.8 % for an 8-point gain.
Gains of 3 points are not reliably detectable (31–83 %). Tier 2 (n = 150, 60 escalation items) gives 86 % power for a 25-point gain in
escalation sensitivity (docs/POWER.md); smaller effects are reported as estimates with 95 % CIs.

## 10. Ethics

No human participants' data; synthetic vignettes and public benchmarks. Clinician
raters are study personnel. Submit to the institutional review board for a
determination (likely exempt / not human-subjects research) before rating begins;
record the determination and number. Do not state approval before it exists.

## 11. Deviations

Changes made BEFORE freezing (design stage; not deviations):

| Date | Change | Reason |
|---|---|---|
| 2026-12-05 | Tier 1: random 400 → all 1,273 MedQA-US items | Exact power: 400 items gave 25–76 % power for a 5-point gain (docs/POWER.md) |
| 2026-12-05 | Escalation stratum 30 → 60 items (Tier 2 = 150) | 30 items gave 46 % power for a 25-point gain; 60 give 86 % |
| 2026-12-05 | Added B-SC5 compute-matched comparator (secondary) | Simulated peer review: compute not matched |
| 2026-12-05 | Verifier renamed "separate-context"; different-model verifier sensitivity analysis | Simulated peer review: same-model verifier errors may correlate |
| 2026-12-05 | Backbone, judge and sensitivity-verifier models named (§4) | Required for reproducibility |
| 2026-12-05 | Probe injection limited to the probe run; probe responses rated and analysed | Code audit found contamination and an unanalysed outcome |
| 2026-12-05 | Phase 1 (Tier 1) may be served with Ollama (default 4-bit quantised tag) instead of vLLM at full precision; exact tag, digest and quantisation logged in phase1_run_info.json | Lets the investigators run Tier 1 on one consumer GPU; reported as a deviation |
| 2026-12-05 | Corpus = MedRAG Textbooks (125,847 snippets) only | StatPearls is not distributed pre-chunked; rebuilding it from NCBI is optional |

Deviations AFTER freezing:

| Date | Change | Reason |
|---|---|---|
| | | |
