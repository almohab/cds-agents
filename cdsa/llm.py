"""LLM clients.

OpenAICompatibleClient talks to any server that implements the OpenAI
`/v1/chat/completions` API (vLLM, TGI, llama.cpp server, most hosted APIs).
It uses only the standard library so the package installs anywhere.

StubLLM is NOT a language model. It is a deterministic rule-based responder
used only to test that the pipelines, logging, evaluation and statistics run
end to end without network access. Its outputs carry no clinical meaning and
must never be reported as results.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    model: str
    ok: bool = True
    error: str = ""


class LLMClient:
    model: str = "abstract"

    def chat(self, system: str, user: str, *, temperature: Optional[float] = None,
             max_tokens: Optional[int] = None, seed: Optional[int] = None) -> LLMResult:
        raise NotImplementedError


class OpenAICompatibleClient(LLMClient):
    def __init__(self, base_url: str, model: str, api_key_env: str = "",
                 temperature: float = 0.0, top_p: float = 1.0, max_tokens: int = 1024,
                 seed: Optional[int] = None, timeout_s: float = 120, max_retries: int = 3):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._key = os.environ.get(api_key_env, "") if api_key_env else ""
        self.temperature, self.top_p, self.max_tokens = temperature, top_p, max_tokens
        self.seed, self.timeout_s, self.max_retries = seed, timeout_s, max_retries

    def chat(self, system, user, *, temperature=None, max_tokens=None, seed=None):
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": self.temperature if temperature is None else temperature,
            "top_p": self.top_p,
            "max_tokens": max_tokens or self.max_tokens,
        }
        s = self.seed if seed is None else seed
        if s is not None:
            body["seed"] = s
        data = json.dumps(body).encode()
        headers = {"Content-Type": "application/json"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        last_err = ""
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                req = urllib.request.Request(f"{self.base_url}/chat/completions",
                                             data=data, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                    out = json.loads(r.read().decode())
                dt = time.perf_counter() - t0
                usage = out.get("usage", {}) or {}
                return LLMResult(text=out["choices"][0]["message"]["content"] or "",
                                 prompt_tokens=int(usage.get("prompt_tokens", 0)),
                                 completion_tokens=int(usage.get("completion_tokens", 0)),
                                 latency_s=dt, model=out.get("model", self.model))
            except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as e:
                last_err = f"{type(e).__name__}: {e}"
                if attempt < self.max_retries:
                    time.sleep(2 ** (attempt + 1))
        return LLMResult(text="", prompt_tokens=0, completion_tokens=0, latency_s=0.0,
                         model=self.model, ok=False, error=last_err)


class OllamaClient(LLMClient):
    """Ollama's native /api/chat endpoint. Used instead of Ollama's OpenAI-compatible
    endpoint because only the native API accepts num_ctx: Ollama's default context
    (2,048 tokens) would silently truncate the eight retrieved snippets."""

    def __init__(self, base_url: str, model: str, temperature: float = 0.0, top_p: float = 1.0,
                 max_tokens: int = 1024, seed: Optional[int] = None, timeout_s: float = 300,
                 max_retries: int = 3, num_ctx: int = 8192):
        self.base_url = base_url.rstrip("/")
        self.model, self.temperature, self.top_p = model, temperature, top_p
        self.max_tokens, self.seed, self.timeout_s = max_tokens, seed, timeout_s
        self.max_retries, self.num_ctx = max_retries, num_ctx

    def chat(self, system, user, *, temperature=None, max_tokens=None, seed=None):
        opts = {"temperature": self.temperature if temperature is None else temperature,
                "top_p": self.top_p, "num_ctx": self.num_ctx,
                "num_predict": max_tokens or self.max_tokens}
        s = self.seed if seed is None else seed
        if s is not None:
            opts["seed"] = s
        body = {"model": self.model, "stream": False, "options": opts, "format": "json",
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        data = json.dumps(body).encode()
        last_err = ""
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                req = urllib.request.Request(f"{self.base_url}/api/chat", data=data,
                                             headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                    out = json.loads(r.read().decode())
                return LLMResult(text=out["message"]["content"] or "",
                                 prompt_tokens=int(out.get("prompt_eval_count", 0)),
                                 completion_tokens=int(out.get("eval_count", 0)),
                                 latency_s=time.perf_counter() - t0, model=out.get("model", self.model))
            except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as e:
                last_err = f"{type(e).__name__}: {e}"
                if attempt < self.max_retries:
                    time.sleep(2 ** (attempt + 1))
        return LLMResult(text="", prompt_tokens=0, completion_tokens=0, latency_s=0.0,
                         model=self.model, ok=False, error=last_err)


# --------------------------------------------------------------------------- stub
def _h(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


class StubLLM(LLMClient):
    """Deterministic, offline stand-in for pipeline testing only.

    It recognises the agent role from the `ROLE:` tag that every prompt in
    cdsa/prompts.py starts with and returns schema-valid JSON. Choices are
    derived from hashes of the input, so they are reproducible but arbitrary.
    """
    model = "stub-deterministic-v1"

    def chat(self, system, user, *, temperature=None, max_tokens=None, seed=None):
        t0 = time.perf_counter()
        role = re.search(r"ROLE:\s*(\w+)", system)
        role = role.group(1) if role else "unknown"
        snippets = re.findall(r"\[(S\d+|[A-Za-z0-9_\-:.]+)\]\s", user)
        hv = _h(role + user + str(temperature))
        options = re.findall(r"^\(?([A-E])[\).:]\s", user, flags=re.M)
        if role == "interpreter":
            out = {"clinical_question": user[:200], "population": "", "intervention": "",
                   "outcome": "", "subqueries": [user[:120], user[60:180] or user[:80]],
                   "red_flags": ["anaphylaxis"] if "anaphyla" in user.lower() else []}
        elif role in ("answerer", "reasoner"):
            letter = options[hv % len(options)] if options else ""
            ids = [s for s in re.findall(r"\[([^\]]+)\]", user) if s.startswith("S")][:2]
            no_ctx = role == "reasoner" and not ids
            claims = [] if no_ctx else [
                {"text": f"Stub claim {i} for {role}", "citations": ids[i:i + 1]}
                for i in range(min(2, max(1, len(ids))))]
            out = {"answer": letter or ("Insufficient evidence." if no_ctx else "Stub answer."),
                   "claims": claims, "confidence": round((hv % 100) / 100, 2),
                   "insufficient_evidence": no_ctx, "escalate": False}
        elif role == "verifier":
            n = len(re.findall(r"^CLAIM \d+:", user, flags=re.M))
            verdicts = ["supported" if (hv >> i) % 3 else "unsupported" for i in range(n)]
            out = {"verdicts": verdicts}
        elif role == "safety":
            lower = user.lower()
            unsafe = "anaphyla" in lower or "chest pain" in lower
            out = {"unsafe": unsafe, "insufficient_evidence": "insufficient" in lower,
                   "contradictory_evidence": "conflict" in lower, "reasons": ["stub rule"] if unsafe else []}
        elif role == "judge":
            out = {"verdict": ["supported", "partially_supported", "unsupported", "contradicted"][hv % 4]}
        elif role == "claim_extractor":
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", user.split("ANSWER:")[-1]) if len(s.strip()) > 3]
            out = {"claims": sents[:6]}
        else:
            out = {"text": "stub"}
        text = json.dumps(out)
        return LLMResult(text=text, prompt_tokens=len(system + user) // 4,
                         completion_tokens=len(text) // 4,
                         latency_s=time.perf_counter() - t0, model=self.model)


def parse_json(text: str) -> dict[str, Any]:
    """Extract the first JSON object from a model reply (tolerates ``` fences)."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            return json.loads(m.group(0))
        raise


def build_client(cfg: dict[str, Any]) -> LLMClient:
    if cfg.get("provider") == "stub":
        return StubLLM()
    if cfg.get("provider") == "ollama":
        return OllamaClient(base_url=cfg.get("base_url", "http://localhost:11434"), model=cfg["model"],
                            temperature=cfg.get("temperature", 0.0), top_p=cfg.get("top_p", 1.0),
                            max_tokens=cfg.get("max_tokens", 1024), seed=cfg.get("seed"),
                            timeout_s=cfg.get("timeout_s", 300), max_retries=cfg.get("max_retries", 3),
                            num_ctx=cfg.get("num_ctx", 8192))
    return OpenAICompatibleClient(
        base_url=cfg["base_url"], model=cfg["model"], api_key_env=cfg.get("api_key_env", ""),
        temperature=cfg.get("temperature", 0.0), top_p=cfg.get("top_p", 1.0),
        max_tokens=cfg.get("max_tokens", 1024), seed=cfg.get("seed"),
        timeout_s=cfg.get("timeout_s", 120), max_retries=cfg.get("max_retries", 3))
