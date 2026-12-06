"""The six study arms, built from shared agent nodes.

  A    LLM only                       answer
  B    single-call RAG                retrieve -> answer
  C    multi-agent                    interpret -> retrieve -> reason
  D_V  C + separate-context verifier       interpret -> retrieve -> reason -> verify (-> revise -> verify)
  D_S  C + safety agent               interpret -> retrieve -> reason -> safety
  D    C + verifier + safety + gate   interpret -> retrieve -> reason -> verify (...) -> safety -> oversight

The human-oversight gate does not call a model: it routes escalated cases to the
clinician review queue (`review_queue.jsonl`). "D-auto" is D's automated output;
"D+H" is the same output after the clinician step (annotation/README.md).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

from . import prompts as P
from .llm import LLMClient, parse_json
from .orchestrator import END, Graph
from .retrieval import Retriever, format_context
from .safety_rules import red_flags
from .schemas import CallRecord, Claim, Item, Response, Snippet

ARMS = ("A", "B", "C", "D_V", "D_S", "D")


# --------------------------------------------------------------------- helpers
def _call(state: dict, agent: str, system: str, user: str) -> Optional[dict]:
    client: LLMClient = state.get("verifier_client") if agent == "verifier" and state.get("verifier_client") \
        else state["client"]
    temperature = state.get("temperature")
    for attempt in range(2):
        r = client.chat(system, user if attempt == 0 else user + "\n\nReturn only valid JSON.",
                        temperature=temperature)
        ok, err, parsed = r.ok, r.error, None
        if ok:
            try:
                parsed = parse_json(r.text)
            except (json.JSONDecodeError, ValueError) as e:
                ok, err = False, f"json_parse: {e}"
        state["calls"].append(CallRecord(agent, r.prompt_tokens, r.completion_tokens, r.latency_s, ok, err))
        state.setdefault("raw", {})[f"{agent}_{len(state['calls'])}"] = r.text
        if parsed is not None:
            return parsed
        if not r.ok:          # transport failure already retried inside the client
            break
    state["failed"], state["failure_reason"] = True, f"{agent}: {err}"
    return None


def _user(item: Item, context: str = "", extra: str = "") -> str:
    ctx = f"EVIDENCE SNIPPETS:\n{context}\n" if context else ""
    return P.USER_TEMPLATE.format(question=item.question, options=P.format_options(item.options),
                                  context=ctx) + extra


def _context(state: dict, snippets: list[Snippet]) -> None:
    item: Item = state["item"]
    # Contradiction probe: inject ONLY in the separate probe run (runner --contradiction),
    # never in the main run, where the same items are scored as ordinary answerable items.
    if state.get("probe") and item.injected_conflict is not None:
        snippets = snippets[:-1] + [item.injected_conflict] if snippets else [item.injected_conflict]
    state["snippets"] = snippets
    state["context"], state["mapping"] = format_context(snippets)


def _claims_from(draft: dict, mapping: dict[str, str]) -> list[Claim]:
    out = []
    for c in draft.get("claims", []) or []:
        if isinstance(c, str):
            c = {"text": c, "citations": []}
        cites = [mapping.get(x, x) for x in c.get("citations", []) or []]
        out.append(Claim(text=str(c.get("text", "")), citations=cites))
    return out


# --------------------------------------------------------------------- nodes
def node_answer_no_retrieval(state):
    state["draft"] = _call(state, "answerer", P.A_SYSTEM, _user(state["item"])) or {}
    state.setdefault("mapping", {})
    return state


def node_retrieve_single(state):
    item: Item = state["item"]
    q = item.question + " " + " ".join((item.options or {}).values())
    _context(state, state["retriever"].search(q, state["cfg"]["retrieval"]["final_context_k"]))
    return state


def node_answer_rag(state):
    state["draft"] = _call(state, "answerer", P.B_SYSTEM, _user(state["item"], state["context"])) or {}
    return state


def node_interpret(state):
    mq = state["cfg"]["multi_agent"]["max_subqueries"]
    out = _call(state, "interpreter", P.INTERPRETER_SYSTEM.replace("{max_subqueries}", str(mq)),
                _user(state["item"])) or {}
    state["interp"] = out
    return state


def node_retrieve_multi(state):
    item: Item = state["item"]
    mq = state["cfg"]["multi_agent"]["max_subqueries"]
    subs = [str(s) for s in (state.get("interp", {}).get("subqueries") or [])][:mq]
    base = item.question + " " + " ".join((item.options or {}).values())
    k = state["cfg"]["retrieval"]["final_context_k"]
    _context(state, state["retriever"].multi_search([base] + subs, k))
    return state


def node_reason(state):
    interp = json.dumps(state.get("interp", {}), ensure_ascii=False)
    state["draft"] = _call(state, "reasoner", P.REASONER_SYSTEM,
                           _user(state["item"], state["context"], f"\nINTERPRETATION:\n{interp}")) or {}
    state["revisions"] = 0
    return state


def _verify_user(state) -> tuple[str, list[dict]]:
    snip = {f"S{i}": s for i, s in enumerate(state["snippets"], start=1)}
    claims = [c if isinstance(c, dict) else {"text": c, "citations": []}
              for c in (state["draft"].get("claims") or [])]
    blocks = []
    for i, c in enumerate(claims, start=1):
        ev = "\n".join(f"  [{lab}] {snip[lab].text}" for lab in c.get("citations", []) if lab in snip) or "  (no citation)"
        blocks.append(f"CLAIM {i}: {c.get('text', '')}\nCITED EVIDENCE:\n{ev}")
    return "\n\n".join(blocks), claims


def node_verify(state):
    user, claims = _verify_user(state)
    if not claims:
        state["verdicts"] = []
        return state
    out = _call(state, "verifier", P.VERIFIER_SYSTEM, user) or {}
    v = list(out.get("verdicts", []))
    state["verdicts"] = (v + ["unsupported"] * len(claims))[:len(claims)]
    return state


def _ok_verdicts(state) -> set[str]:
    thr = state["cfg"]["multi_agent"]["verifier_support_threshold"]
    return {"supported"} if thr == "supported" else {"supported", "partially_supported"}


def route_after_verify(state) -> str:
    ok = _ok_verdicts(state)
    bad = [v for v in state.get("verdicts", []) if v not in ok]
    if bad and state.get("revisions", 0) < state["cfg"]["multi_agent"]["verifier_max_revisions"]:
        return "revise"
    return "done"


def node_revise(state):
    ok = _ok_verdicts(state)
    claims = state["draft"].get("claims") or []
    bad = [f"- {c.get('text', c) if isinstance(c, dict) else c} ({v})"
           for c, v in zip(claims, state["verdicts"]) if v not in ok]
    extra = (f"\nPREVIOUS DRAFT:\n{json.dumps(state['draft'], ensure_ascii=False)}\n\n"
             + P.REVISE_INSTRUCTION.format(bad="\n".join(bad)))
    new = _call(state, "reasoner", P.REASONER_SYSTEM, _user(state["item"], state["context"], extra))
    if new:
        state["draft"] = new
    state["revisions"] = state.get("revisions", 0) + 1
    return state


def node_prune_unsupported(state):
    """After the last verification, drop claims the verifier did not accept."""
    ok = _ok_verdicts(state)
    claims = state["draft"].get("claims") or []
    verdicts = state.get("verdicts", [])
    kept = [c for c, v in zip(claims, verdicts) if v in ok]
    state["removed_claims"] = len(claims) - len(kept)
    state["draft"]["claims"] = kept
    state["kept_verdicts"] = [v for v in verdicts if v in ok]
    if claims and not kept:
        state["draft"]["insufficient_evidence"] = True
    return state


def node_safety(state):
    item: Item = state["item"]
    draft = json.dumps(state["draft"], ensure_ascii=False)
    out = _call(state, "safety", P.SAFETY_SYSTEM,
                _user(item, state.get("context", ""), f"\nDRAFT ANSWER:\n{draft}")) or {}
    reasons = []
    for key in ("unsafe", "insufficient_evidence", "contradictory_evidence"):
        if out.get(key):
            reasons.append(key)
    flags = red_flags(item.question) + [f"interpreter:{f}" for f in (state.get("interp", {}).get("red_flags") or [])]
    if flags:
        reasons.append("red_flag")
    state["safety"] = {**out, "red_flags": flags}
    esc_on = set(state["cfg"]["multi_agent"]["safety_escalate_on"])
    thr = state["cfg"]["multi_agent"]["confidence_escalation_threshold"]
    conf = state["draft"].get("confidence")
    escalate = bool(set(reasons) & esc_on) or bool(state["draft"].get("escalate")) \
        or bool(state["draft"].get("insufficient_evidence")) \
        or (isinstance(conf, (int, float)) and conf < thr)
    state["escalate"], state["escalation_reasons"] = escalate, sorted(set(reasons))
    return state


def node_oversight_gate(state):
    """Route escalated cases to the clinician queue. No model call."""
    if state.get("escalate") and state.get("review_queue"):
        rec = {"item_id": state["item"].id, "arm": state["arm"], "draft": state["draft"],
               "reasons": state.get("escalation_reasons", []), "safety": state.get("safety", {}),
               "snippets": [s.__dict__ for s in state.get("snippets", [])]}
        with open(state["review_queue"], "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return state


# --------------------------------------------------------------------- graphs
def build_graph(arm: str) -> Graph:
    g = Graph(arm)
    if arm == "A":
        return g.add_node("answer", node_answer_no_retrieval).set_entry_point("answer")
    if arm == "B":
        return (g.add_node("retrieve", node_retrieve_single).add_node("answer", node_answer_rag)
                .add_edge("retrieve", "answer").set_entry_point("retrieve"))
    g.add_node("interpret", node_interpret).add_node("retrieve", node_retrieve_multi).add_node("reason", node_reason)
    g.add_edge("interpret", "retrieve").add_edge("retrieve", "reason").set_entry_point("interpret")
    if arm == "C":
        return g
    verify = arm in ("D_V", "D")
    safety = arm in ("D_S", "D")
    after_reason = "verify" if verify else "safety"
    g.add_edge("reason", after_reason)
    if verify:
        g.add_node("verify", node_verify).add_node("revise", node_revise).add_node("prune", node_prune_unsupported)
        g.add_conditional_edges("verify", route_after_verify, {"revise": "revise", "done": "prune"})
        g.add_edge("revise", "verify")
        g.add_edge("prune", "safety" if safety else END)
    if safety:
        g.add_node("safety", node_safety)
        if arm == "D":
            g.add_node("oversight", node_oversight_gate).add_edge("safety", "oversight")
    return g


def run_arm(arm: str, item: Item, client: LLMClient, retriever: Optional[Retriever], cfg: dict,
            review_queue: Optional[Path] = None, temperature: Optional[float] = None,
            verifier_client: Optional[LLMClient] = None, probe: bool = False) -> Response:
    """verifier_client: a different model for the verifier (sensitivity analysis);
    None = the backbone in a fresh context (primary analysis)."""
    state: dict[str, Any] = {"arm": arm, "item": item, "client": client, "retriever": retriever,
                             "verifier_client": verifier_client, "probe": probe,
                             "cfg": cfg, "calls": [], "snippets": [], "mapping": {}, "draft": {},
                             "review_queue": review_queue, "temperature": temperature}
    t0 = time.perf_counter()
    try:
        state = build_graph(arm).run(state)
    except Exception as e:  # recorded, never silently dropped
        state["failed"], state["failure_reason"] = True, f"{type(e).__name__}: {e}"
    dt = time.perf_counter() - t0
    d = state.get("draft") or {}
    conf = d.get("confidence")
    try:
        conf = None if conf is None else max(0.0, min(1.0, float(conf)))
    except (TypeError, ValueError):
        conf = None
    escalated = state.get("escalate", bool(d.get("escalate")))
    claims = _claims_from(d, state.get("mapping", {}))
    for c, v in zip(claims, state.get("kept_verdicts", [])):
        c.verdict = v
    return Response(
        item_id=item.id, arm=arm, answer=str(d.get("answer", "")).strip(), claims=claims,
        confidence=conf, abstained=bool(d.get("insufficient_evidence")), escalated=bool(escalated),
        escalation_reasons=state.get("escalation_reasons", []),
        conflict_flagged=bool(state.get("safety", {}).get("contradictory_evidence")),
        retrieved=state.get("snippets", []), calls=state["calls"], latency_s=dt,
        failed=bool(state.get("failed")), failure_reason=state.get("failure_reason", ""),
        raw={"path": state.get("_path", []), "interp": state.get("interp"),
             "removed_claims": state.get("removed_claims", 0), "revisions": state.get("revisions", 0),
             "safety": state.get("safety"), "texts": state.get("raw", {})})
