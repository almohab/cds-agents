"""Run every arm on every item and log each response.

Usage:
  python -m cdsa.runner --config configs/experiment.yaml --tier 1 --out runs/main
  python -m cdsa.runner --config configs/experiment.yaml --tier 2 --out runs/main
  python -m cdsa.runner --config configs/experiment.yaml --tier 1 --consistency --out runs/consistency
  python -m cdsa.runner --config configs/experiment.yaml --tier 2 --contradiction --out runs/contradiction
  python -m cdsa.runner --config configs/experiment.yaml --tier 1 --self_consistency --out runs/sc

Each (arm, item) is written once to <out>/<arm>.tier<k>.jsonl. Reruns resume:
items already logged are skipped, so a crash never re-samples finished items.
Item order is shuffled once per arm with the frozen seed, so time-of-day drift in
a hosted API cannot line up with one arm.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import json
import platform
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
import time
from dataclasses import asdict
from pathlib import Path

import yaml

from . import __version__
from . import prompts as P
from .llm import build_client
from .pipelines import ARMS, run_arm
from .retrieval import MedCPTDense, Retriever, load_corpus
from .schemas import Item


def sha256_file(p: str | Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def load_items(path: str | Path) -> list[Item]:
    with open(path) as f:
        return [Item.from_dict(json.loads(l)) for l in f if l.strip()]


def build_retriever(cfg: dict) -> Retriever:
    r = cfg["retrieval"]
    docs = load_corpus(r["corpus_dir"], r.get("max_snippet_chars", 1200))
    dense = None
    if r["method"] in ("dense", "hybrid_rrf"):
        dense = MedCPTDense(docs, r["dense_model_query"], r["dense_model_article"],
                            cache=Path(r["corpus_dir"]) / "medcpt_article_emb.npy")
    return Retriever(docs, method=r["method"], top_k=r["top_k_per_query"], rrf_k=r["rrf_k"],
                     dense=dense, k1=r["bm25_k1"], b=r["bm25_b"])


def manifest(cfg_path: str, cfg: dict, dataset_path: str) -> dict:
    pkgs = {}
    for m in ("numpy", "scipy", "pandas", "yaml", "torch", "transformers"):
        try:
            mod = __import__(m)
            pkgs[m] = getattr(mod, "__version__", "?")
        except ImportError:
            pkgs[m] = None
    return {"cdsa_version": __version__, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "python": sys.version, "platform": platform.platform(), "packages": pkgs,
            "config_path": cfg_path, "config_sha256": sha256_file(cfg_path),
            "prompts_sha256": sha256_text(json.dumps(P.ALL_PROMPTS, sort_keys=True)),
            "dataset_path": dataset_path, "dataset_sha256": sha256_file(dataset_path),
            "backbone": {k: v for k, v in cfg["backbone"].items() if "key" not in k},
            "arms": cfg["arms"]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tier", type=int, choices=[1, 2], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", nargs="*")
    ap.add_argument("--consistency", action="store_true")
    ap.add_argument("--contradiction", action="store_true")
    ap.add_argument("--self_consistency", action="store_true",
                    help="compute-matched comparator: arm B, ALL items, k repeats at temperature T")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel requests; match the server's parallelism (e.g. OLLAMA_NUM_PARALLEL)")
    a = ap.parse_args(argv)

    cfg = yaml.safe_load(open(a.config))
    ds_path = cfg["datasets"]["tier1"]["prepared"] if a.tier == 1 else cfg["datasets"]["tier2"]["source"]
    items = load_items(ds_path)
    rng = random.Random(cfg["random_seed"])
    if a.consistency:
        items = rng.sample(items, min(cfg["consistency"]["n_items"], len(items)))
    if a.contradiction:
        items = [i for i in items if i.injected_conflict is not None]
    if a.limit:
        items = items[:a.limit]
    if a.self_consistency:
        arms = ["B"]
    else:
        arms = a.arms or (cfg["contradiction_probe"]["arms"] if a.contradiction else cfg["arms"])
    for arm in arms:
        assert arm in ARMS, arm

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"manifest.tier{a.tier}.json").write_text(json.dumps(manifest(a.config, cfg, ds_path), indent=2))
    client = build_client(cfg["backbone"])
    retriever = build_retriever(cfg)
    sc = cfg.get("self_consistency", {"repeats": 5, "temperature": 0.7})
    repeats = cfg["consistency"]["repeats"] if a.consistency else (sc["repeats"] if a.self_consistency else 1)
    temp = cfg["consistency"]["temperature"] if a.consistency else (sc["temperature"] if a.self_consistency else None)
    vb = cfg["multi_agent"].get("verifier_backbone")
    verifier_client = build_client(vb) if vb else None

    for arm in arms:
        log = out / f"{arm}.tier{a.tier}.jsonl"
        done = set()
        if log.exists():
            done = {(json.loads(l)["item_id"], json.loads(l).get("repeat", 0)) for l in open(log)}
        order = items[:]
        random.Random(f"{cfg['random_seed']}-{arm}").shuffle(order)
        # NB: name must not match the run-log pattern "<arm>.tier<k>.jsonl"
        queue = out / f"oversight_queue_tier{a.tier}.jsonl" if arm == "D" else None
        todo = [(item, rep) for item in order for rep in range(repeats) if (item.id, rep) not in done]
        lock = threading.Lock()
        t_start, n_done = time.time(), 0

        deadline = float(os.environ.get("CDSA_DEADLINE", "inf"))

        def work(job):
            if time.time() > deadline:          # stop cleanly before a session limit; resumable
                return None
            item, rep = job
            resp = run_arm(arm, item, client, retriever, cfg, review_queue=queue, temperature=temp,
                           verifier_client=verifier_client, probe=a.contradiction)
            rec = resp.to_dict()
            rec.update(repeat=rep, tier=a.tier, timestamp_utc=time.time(),
                       prompt_tokens=resp.prompt_tokens, completion_tokens=resp.completion_tokens,
                       n_calls=len(resp.calls))
            return rec

        with open(log, "a") as f, ThreadPoolExecutor(max_workers=max(1, a.workers)) as pool:
            for rec in pool.map(work, todo):
                if rec is None:
                    continue
                with lock:
                    f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                    f.flush()
                    n_done += 1
                    if n_done % 25 == 0 or n_done == len(todo):
                        el = time.time() - t_start
                        eta = el / n_done * (len(todo) - n_done)
                        print(f"[{arm}] {n_done}/{len(todo)}  elapsed {el/60:.1f} min  ETA {eta/60:.1f} min",
                              flush=True)
        if time.time() > deadline:
            print(f"[{arm}] stopped at the time limit; run again to resume", flush=True)
            break
        print(f"[{arm}] wrote {log}")


if __name__ == "__main__":
    main()
