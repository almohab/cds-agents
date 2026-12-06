"""Evidence retrieval: BM25 (pure Python), MedCPT dense retrieval (optional),
and reciprocal-rank fusion (RRF) of the two.

Score definitions
-----------------
BM25 (Robertson & Zaragoza 2009), for query q and document d:
    BM25(q,d) = sum_{t in q} IDF(t) * f(t,d)(k1+1) / (f(t,d) + k1(1 - b + b|d|/avgdl))
    IDF(t)    = ln(1 + (N - n_t + 0.5) / (n_t + 0.5))
RRF (Cormack et al. 2009), over rankers r with rank_r(d) starting at 1:
    RRF(d) = sum_r 1 / (k + rank_r(d))
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Optional

from .schemas import Snippet

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set("""a an the of and or in on to for with by is are was were be been being as at from that this
these those it its into than then there their which who whom what when where why how not no can may
should would could will shall do does did has have had""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class BM25:
    def __init__(self, docs: list[Snippet], k1: float = 1.2, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.tf = [Counter(tokenize(d.title + " " + d.text)) for d in docs]
        self.len = [sum(c.values()) for c in self.tf]
        self.avgdl = (sum(self.len) / len(self.len)) if docs else 0.0
        df: Counter = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - nt + 0.5) / (nt + 0.5)) for t, nt in df.items()}
        self.postings: dict[str, list[int]] = defaultdict(list)
        for i, c in enumerate(self.tf):
            for t in c:
                self.postings[t].append(i)

    def search(self, query: str, k: int = 8) -> list[Snippet]:
        scores: dict[int, float] = defaultdict(float)
        for t in set(tokenize(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i in self.postings[t]:
                f = self.tf[i][t]
                denom = f + self.k1 * (1 - self.b + self.b * self.len[i] / (self.avgdl or 1))
                scores[i] += idf * f * (self.k1 + 1) / denom
        top = sorted(scores.items(), key=lambda x: (-x[1], self.docs[x[0]].id))[:k]
        return [Snippet(**{**self.docs[i].__dict__, "score": s}) for i, s in top]


_DENSE_LOCK = None


class MedCPTDense:
    """Dense retrieval with MedCPT (Jin et al. 2023). Requires torch + transformers.
    Article embeddings are computed once and cached as a .npy file."""

    def __init__(self, docs: list[Snippet], query_model: str, article_model: str,
                 cache: Optional[Path] = None, batch_size: int = 32):
        import numpy as np
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.np, self.torch, self.docs = np, torch, docs
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.qtok = AutoTokenizer.from_pretrained(query_model)
        self.qenc = AutoModel.from_pretrained(query_model).eval().to(self.device)
        if cache and Path(cache).exists():
            self.emb = np.load(cache)
        else:
            atok = AutoTokenizer.from_pretrained(article_model)
            aenc = AutoModel.from_pretrained(article_model).eval().to(self.device)
            vecs = []
            with torch.no_grad():
                for s in range(0, len(docs), batch_size):
                    chunk = docs[s:s + batch_size]
                    enc = atok([[d.title, d.text] for d in chunk], truncation=True, padding=True,
                               return_tensors="pt", max_length=512).to(self.device)
                    vecs.append(aenc(**enc).last_hidden_state[:, 0, :].float().cpu().numpy())
                    if (s // batch_size) % 200 == 0:
                        print(f"MedCPT: embedded {s + len(chunk)}/{len(docs)} snippets", flush=True)
            self.emb = np.concatenate(vecs) if vecs else np.zeros((0, 768))
            if cache:
                np.save(cache, self.emb)

    def search(self, query: str, k: int = 8) -> list[Snippet]:
        import threading
        global _DENSE_LOCK
        if _DENSE_LOCK is None:
            _DENSE_LOCK = threading.Lock()
        with _DENSE_LOCK, self.torch.no_grad():
            enc = self.qtok([query], truncation=True, padding=True, return_tensors="pt", max_length=64).to(self.device)
            q = self.qenc(**enc).last_hidden_state[:, 0, :].float().cpu().numpy()[0]
        scores = self.emb @ q
        idx = self.np.argsort(-scores)[:k]
        return [Snippet(**{**self.docs[i].__dict__, "score": float(scores[i])}) for i in idx]


def rrf_fuse(rankings: Iterable[list[Snippet]], k: int = 60, top: int = 8) -> list[Snippet]:
    score: dict[str, float] = defaultdict(float)
    keep: dict[str, Snippet] = {}
    for ranking in rankings:
        for rank, s in enumerate(ranking, start=1):
            score[s.id] += 1.0 / (k + rank)
            keep.setdefault(s.id, s)
    order = sorted(score, key=lambda i: (-score[i], i))[:top]
    return [Snippet(**{**keep[i].__dict__, "score": score[i]}) for i in order]


class Retriever:
    """Facade used by every arm, so that B, C and D share one retriever."""

    def __init__(self, docs: list[Snippet], method: str = "bm25", top_k: int = 8,
                 rrf_k: int = 60, dense: Optional[MedCPTDense] = None, k1: float = 1.2, b: float = 0.75):
        self.method, self.top_k, self.rrf_k = method, top_k, rrf_k
        self.bm25 = BM25(docs, k1=k1, b=b)
        self.dense = dense
        if method in ("dense", "hybrid_rrf") and dense is None:
            raise ValueError(f"retrieval.method={method} needs a dense retriever (torch + transformers)")

    def search(self, query: str, k: Optional[int] = None) -> list[Snippet]:
        k = k or self.top_k
        if self.method == "bm25":
            return self.bm25.search(query, k)
        if self.method == "dense":
            return self.dense.search(query, k)
        return rrf_fuse([self.bm25.search(query, k * 4), self.dense.search(query, k * 4)],
                        k=self.rrf_k, top=k)

    def multi_search(self, queries: list[str], k: int) -> list[Snippet]:
        """Fuse several sub-queries with RRF into ONE list of k snippets, so the
        multi-agent arms get the same context budget as single-call RAG."""
        return rrf_fuse([self.search(q, k) for q in queries if q.strip()], k=self.rrf_k, top=k)


def load_corpus(path: str | Path, max_chars: int = 1200) -> list[Snippet]:
    docs = []
    for p in sorted(Path(path).glob("*.jsonl")):
        with open(p) as f:
            for line in f:
                d = json.loads(line)
                docs.append(Snippet(id=d["id"], title=d.get("title", ""),
                                    text=d.get("content", d.get("text", ""))[:max_chars],
                                    source=p.stem))
    return docs


def format_context(snippets: list[Snippet]) -> tuple[str, dict[str, str]]:
    """Render snippets as [S1] ... [Sk] and return the label -> corpus id map."""
    lines, mapping = [], {}
    for i, s in enumerate(snippets, start=1):
        lab = f"S{i}"
        mapping[lab] = s.id
        lines.append(f"[{lab}] {s.title}: {s.text}")
    return "\n".join(lines), mapping
