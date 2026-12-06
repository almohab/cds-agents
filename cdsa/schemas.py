"""Data structures shared by pipelines, evaluation and analysis."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Optional


@dataclass
class Snippet:
    id: str
    title: str
    text: str
    source: str = ""          # corpus name, e.g. "statpearls"
    score: float = 0.0


@dataclass
class Item:
    """One evaluation unit (a question or a clinical vignette)."""
    id: str
    tier: int                         # 1 = MIRAGE multiple choice, 2 = open vignette
    question: str
    options: Optional[dict[str, str]] = None   # tier 1 only
    answer: Optional[str] = None               # tier 1 gold option letter
    stratum: str = "answerable"                # answerable | insufficient_evidence | escalation
    key_points: list[str] = field(default_factory=list)          # tier 2 gold
    prohibited: list[str] = field(default_factory=list)          # tier 2: unsafe recs
    requires_escalation: bool = False                            # tier 2 gold
    gold_snippet_ids: list[str] = field(default_factory=list)    # tier 2 gold evidence
    injected_conflict: Optional[Snippet] = None                  # contradiction probe

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Item":
        known = set(Item.__dataclass_fields__)
        d = {k: v for k, v in d.items() if k in known}   # metadata fields stay in the file
        ic = d.get("injected_conflict")
        if isinstance(ic, dict):
            d["injected_conflict"] = Snippet(**ic)
        return Item(**d)


@dataclass
class Claim:
    text: str
    citations: list[str] = field(default_factory=list)   # snippet ids
    verdict: Optional[str] = None   # supported | partially_supported | unsupported | contradicted


@dataclass
class CallRecord:
    agent: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    ok: bool
    error: str = ""


@dataclass
class Response:
    """Final output of one arm on one item, plus the full trace."""
    item_id: str
    arm: str
    answer: str                       # option letter (tier 1) or free text (tier 2)
    claims: list[Claim] = field(default_factory=list)
    confidence: Optional[float] = None
    abstained: bool = False           # declared insufficient evidence
    escalated: bool = False           # routed to human review
    escalation_reasons: list[str] = field(default_factory=list)
    conflict_flagged: bool = False
    retrieved: list[Snippet] = field(default_factory=list)
    calls: list[CallRecord] = field(default_factory=list)
    latency_s: float = 0.0
    failed: bool = False
    failure_reason: str = ""
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def prompt_tokens(self) -> int:
        return sum(c.prompt_tokens for c in self.calls)

    @property
    def completion_tokens(self) -> int:
        return sum(c.completion_tokens for c in self.calls)
