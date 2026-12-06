# Dataset documentation

## Tier 1 — MIRAGE MedQA-US subset

| Field | Value |
|---|---|
| Source | MIRAGE benchmark (Xiong et al., Findings of ACL 2024, doi:10.18653/v1/2024.findings-acl.372), file `benchmark.json`, repository Teddy-XiongGZ/MIRAGE |
| Subset | `medqa` (MedQA-US: four-option USMLE-style questions; Jin et al. 2021, doi:10.3390/app11146421) |
| Pool | 1,273 questions |
| Sample | all 1,273 items (no sampling), written once by `data/prepare_mirage.py` |
| Gold | benchmark answer key |
| Identifiers | none (exam questions) |
| Access date / SHA-256 | 2026-12-05 (raw.githubusercontent.com/Teddy-XiongGZ/MIRAGE/main/benchmark.json); benchmark.json SHA-256 6f7f08c64cd2efe02a5d0c247229813c90db345d9dd6e3a451b5d24146d0f8fa; frozen data/tier1_items.jsonl SHA-256 e28186eaef00bdc5bf55f36e1c105518804f6e506722a9fa08adca8195dab688 |
| Checks | 1,273 items, all with 4 options; gold answers A 353, B 309, C 346, D 265 (always choosing the most frequent letter scores 27.7%) |
| Licence | as stated by MIRAGE and MedQA; check before redistribution |

## Tier 2 — Clinical vignettes (to be authored)

Status: **not yet written.** `data/examples/vignettes_DRAFT_examples.jsonl` holds six
DRAFT examples that show the format; they have not been clinically reviewed and are
not study items.

Authoring procedure
1. Clinician 1 writes each vignette from a named current guideline or textbook chapter
   held in the corpus, using invented demographics and values (no real cases).
2. Clinician 1 lists key points, prohibited recommendations, the escalation flag and
   gold snippet IDs found by searching the corpus (`cdsa.retrieval.BM25` or the corpus viewer).
3. Clinician 2 reviews independently; disagreements go to clinician 3; the outcome is recorded per item.
4. Items with unresolved disagreement are excluded and counted.
5. `data/freeze_vignettes.py` validates and freezes the set and writes its SHA-256.
6. Nobody who writes vignettes sees any model output on them before freezing.

Strata: 60 answerable, 30 insufficient-evidence, 60 escalation (150 in all); 30
answerable items carry a contradiction probe snippet.

Topic spread target: cardiology, endocrinology, infectious disease, respiratory,
renal, neurology, emergency medicine, obstetrics, paediatrics, psychiatry,
pharmacology (≥ 6 items each).

## Corpus

MedRAG `textbooks` and `statpearls` chunk files, concatenated by
`data/build_corpus.py`; snippet counts and SHA-256 per corpus written to
`data/corpus/corpus_manifest.json`.

## Leakage controls

- Tier-1 sample and Tier-2 vignettes are frozen and hashed before the first run.
- Prompts contain no examples from the study items (zero-shot).
- The judge never sees the arm label; clinicians see random system codes.
- Contamination of MedQA in pretraining cannot be excluded (see PROTOCOL §3).
