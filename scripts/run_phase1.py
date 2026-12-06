"""Phase 1: run the whole Tier-1 experiment on your own PC, then pack the results.

    python scripts/run_phase1.py --pilot 20          # quick check: 20 items, all arms (about 10-30 min)
    python scripts/run_phase1.py --workers 4         # full run: 1,273 items, all arms, B-SC5, consistency

Every step is resumable: if the PC sleeps or you stop it, run the same command again.
At the end it writes phase1_outputs.zip. Upload that file to the chat.
Nothing here needs clinicians; Tier 2 (vignettes, safety, D+H) is Phase 2.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import json
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
CFG = ROOT / "configs" / "local_ollama.yaml"


def say(msg):
    print(f"\n=== {msg}", flush=True)


def run(args, **kw):
    print("  $", " ".join(str(a) for a in args), flush=True)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")   # Windows: UTF-8 everywhere
    subprocess.run([str(a) for a in args], cwd=ROOT, check=True, env=env, **kw)


def check_packages(bm25_only):
    say("Checking Python packages")
    need = ["numpy", "scipy", "pandas", "yaml", "matplotlib"]
    if not list((ROOT / "data/raw/medrag/textbooks/chunk").glob("*.jsonl")):
        need.append("huggingface_hub")
    if not bm25_only:
        need += ["torch", "transformers"]
    missing = []
    for m in need:
        try:
            __import__(m)
        except ImportError:
            missing.append(m)
    if missing:
        names = {"yaml": "pyyaml", "huggingface_hub": "huggingface_hub"}
        sys.exit(f"Missing packages: {missing}. Install with:\n  pip install " +
                 " ".join(names.get(m, m) for m in missing) +
                 ("\n(For torch on an NVIDIA GPU see RUN_ON_MY_PC.md, or rerun with --bm25.)" if "torch" in missing else ""))
    if not bm25_only:
        import torch
        print("  torch", torch.__version__, "| CUDA GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU embeddings will be slow)")


def check_ollama(cfg):
    say("Checking Ollama")
    base, model = cfg["backbone"]["base_url"].rstrip("/"), cfg["backbone"]["model"]
    try:
        tags = json.loads(urllib.request.urlopen(f"{base}/api/tags", timeout=10).read())
    except Exception as e:
        sys.exit(f"Ollama is not reachable at {base} ({e}). Start the Ollama app, then rerun.")
    names = {m["name"] for m in tags.get("models", [])}
    if model not in names and f"{model}:latest" not in names:
        sys.exit(f"Model '{model}' is not pulled. Run:  ollama pull {model}")
    req = urllib.request.Request(f"{base}/api/show", data=json.dumps({"model": model}).encode(),
                                 headers={"Content-Type": "application/json"})
    info = json.loads(urllib.request.urlopen(req, timeout=30).read())
    digest = next((m.get("digest") for m in tags["models"] if m["name"] in (model, f"{model}:latest")), None)
    meta = {"model": model, "digest": digest, "details": info.get("details"),
            "ollama_version": json.loads(urllib.request.urlopen(f"{base}/api/version", timeout=10).read()).get("version")}
    print("  ", meta)
    # one real call to confirm JSON output and the context setting
    sys.path.insert(0, str(ROOT))
    from cdsa.llm import build_client
    r = build_client(cfg["backbone"]).chat("ROLE: answerer\nReturn ONLY a JSON object {\"answer\": \"A\"}.", "Say A.")
    if not r.ok:
        sys.exit(f"Test call failed: {r.error}")
    print(f"  test call ok: {r.text[:60]!r} ({r.latency_s:.1f} s)")
    return meta


def get_corpus():
    say("Retrieval corpus (MedRAG Textbooks)")
    raw = ROOT / "data/raw/medrag/textbooks"
    if not list((raw / "chunk").glob("*.jsonl")):
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id="MedRAG/textbooks", repo_type="dataset", local_dir=str(raw))
    out = ROOT / "data/corpus/textbooks.jsonl"
    if not out.exists():
        run([PY, "data/build_corpus.py", "--config", CFG])
    n = sum(1 for _ in open(out, encoding="utf-8"))
    print(f"  {n} snippets")
    return n


def tier1_check():
    p = ROOT / "data/tier1_items.jsonl"
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    expected = (ROOT / "data/tier1_items.sha256").read_text().split()[0]
    if h != expected:
        sys.exit("data/tier1_items.jsonl has changed since it was frozen; restore the original file.")
    print(f"  Tier-1 items verified (SHA-256 {h[:12]}...)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=int, help="run only the first N Tier-1 items (quick check)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--bm25", action="store_true", help="BM25 only (no torch); logged as a deviation")
    ap.add_argument("--skip_sc", action="store_true", help="skip the B-SC5 comparator")
    ap.add_argument("--skip_consistency", action="store_true")
    ap.add_argument("--max_hours", type=float, help="stop model calls after this many hours (e.g. 11 on Kaggle), then analyse and pack what is done; rerun to resume")
    a = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(open(CFG))
    check_packages(a.bm25)
    cfg_path = CFG
    if a.bm25:
        cfg["retrieval"]["method"] = "bm25"
        cfg_path = ROOT / "configs/_local_ollama_bm25.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    meta = check_ollama(cfg)
    tier1_check()
    n_snip = get_corpus()

    if a.max_hours:
        os.environ["CDSA_DEADLINE"] = str(time.time() + a.max_hours * 3600)
    tag = f"pilot{a.pilot}" if a.pilot else "full"
    runs, res = ROOT / f"runs_phase1_{tag}", ROOT / f"results_phase1_{tag}"
    limit = ["--limit", str(a.pilot)] if a.pilot else []
    w = ["--workers", str(a.workers)]
    t0 = time.time()
    say(f"Tier 1, all arms ({'first ' + str(a.pilot) if a.pilot else 'all 1,273'} items)")
    run([PY, "-m", "cdsa.runner", "--config", cfg_path, "--tier", "1", "--out", runs / "main", *limit, *w])
    if not a.skip_sc:
        say("B-SC5 (B x 5 at temperature 0.7)")
        run([PY, "-m", "cdsa.runner", "--config", cfg_path, "--tier", "1", "--self_consistency",
             "--out", runs / "sc", *limit, *w])
    if not a.skip_consistency and not a.pilot:
        say("Consistency sub-study (100 items x 5 repeats)")
        run([PY, "-m", "cdsa.runner", "--config", cfg_path, "--tier", "1", "--consistency",
             "--out", runs / "consistency", *w])
    say("Analysis")
    args = [PY, "analysis/run_all.py", "--config", cfg_path, "--runs", runs / "main", "--out", res]
    if (runs / "sc").exists():
        args += ["--sc", runs / "sc"]
    if (runs / "consistency").exists():
        args += ["--consistency", runs / "consistency"]
    run(args)

    deviations = {
        "backbone_serving": f"Ollama {meta.get('ollama_version')} tag {meta['model']} digest {meta.get('digest')} "
                            f"(protocol: vLLM, full precision); quantization: {(meta.get('details') or {}).get('quantization_level')}",
        "corpus": f"MedRAG Textbooks only, {n_snip} snippets (protocol: Textbooks + StatPearls)",
        "retrieval": "BM25 only" if a.bm25 else "hybrid BM25 + MedCPT (as protocol)",
        "items": f"first {a.pilot} items (PILOT, not a study result)" if a.pilot else "all 1,273 items",
    }
    import yaml as _y
    t1 = [json.loads(l)["id"] for l in open(ROOT / "data/tier1_items.jsonl", encoding="utf-8")]
    expected = min(len(t1), a.pilot or len(t1))
    progress = {}
    for arm in cfg["arms"]:
        f = runs / "main" / f"{arm}.tier1.jsonl"
        progress[arm] = sum(1 for _ in open(f, encoding="utf-8")) if f.exists() else 0
    complete = all(v >= expected for v in progress.values())
    run_info = {"phase": 1, "tag": tag, "complete": complete, "items_done_per_arm": progress,
                "items_expected": expected, "hours": round((time.time() - t0) / 3600, 2), "deviations": deviations,
                "platform": platform.platform(), "python": sys.version}
    (res / "phase1_run_info.json").write_text(json.dumps(run_info, indent=2))
    say("Packing results")
    zpath = ROOT / f"phase1_outputs_{tag}.zip"            # compact: for upload to the chat
    zfull = ROOT / f"phase1_outputs_{tag}_FULL.zip"       # complete raw logs: keep as the study archive
    with zipfile.ZipFile(zfull, "w", zipfile.ZIP_DEFLATED) as zf, zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zc:
        for folder in (runs, res):
            for f in folder.rglob("*"):
                if not f.is_file():
                    continue
                arc = str(f.relative_to(ROOT))
                zf.write(f, arc)
                if f.suffix == ".jsonl":      # compact copy: snippet ids kept, snippet text and raw agent texts dropped
                    lines = []
                    for line in open(f, encoding="utf-8"):
                        r = json.loads(line)
                        for snip in r.get("retrieved", []) or []:
                            snip.pop("text", None)
                        (r.get("raw") or {}).pop("texts", None)
                        lines.append(json.dumps(r, ensure_ascii=False))
                    zc.writestr(arc, "\n".join(lines) + "\n")
                else:
                    zc.write(f, arc)
        for z in (zf, zc):
            z.write(cfg_path, cfg_path.relative_to(ROOT))
    print(f"  upload file: {zpath.name} ({zpath.stat().st_size / 1e6:.1f} MB); archive: {zfull.name} ({zfull.stat().st_size / 1e6:.1f} MB)")
    if not complete:
        print("\nNOT COMPLETE yet (time limit). Results so far are partial and must not be reported. Run again to resume.")
    print(f"\nDone in {run_info['hours']} h. Upload this file to the chat:\n  {zpath}")


if __name__ == "__main__":
    main()
