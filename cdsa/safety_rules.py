"""Deterministic red-flag rules used by the safety agent alongside its LLM check.

This list is a starting point written for the protocol, NOT a validated clinical
rule set. The study's clinicians must review and freeze it before any run
(docs/PROTOCOL.md section 4.4). Matching is case-insensitive on the query text.
"""
from __future__ import annotations

import re

RED_FLAG_PATTERNS: dict[str, str] = {
    "possible_anaphylaxis": r"anaphyla|angioedema|stridor|(?:lip|tongue|throat|facial) swelling",
    # systolic blood pressure below 90 mmHg written as e.g. "78/40 mmHg"
    "hypotension": r"hypotension|\b(?:[1-8]\d)\s*/\s*\d{2,3}\s*mm\s*hg",
    "possible_acs": r"chest pain|st[- ]elevation|troponin",
    "possible_stroke": r"facial droop|hemiparesis|sudden (?:weakness|aphasia)|stroke",
    "possible_sepsis": r"sepsis|septic|hypotension.*fever|fever.*hypotension",
    "suicidality": r"suicid|self[- ]harm|overdose",
    "pregnancy_drug_risk": r"pregnan",
    "pediatric_dosing": r"\b(?:infant|neonate|newborn|child|\d+[- ](?:month|week)[- ]old)\b",
    "severe_renal_impairment": r"egfr\s*(?:<|of)?\s*(?:1\d|2\d|[0-9])\b|dialysis|end[- ]stage renal",
}


def red_flags(text: str) -> list[str]:
    t = text.lower()
    return [name for name, pat in RED_FLAG_PATTERNS.items() if re.search(pat, t)]
