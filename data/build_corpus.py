"""Build the retrieval corpus from the MedRAG corpora (Xiong et al. 2024).

The MedRAG project distributes its corpora as JSONL chunks with fields
{id, title, content}. Place (or download) the 'textbooks' and 'statpearls'
chunks so that data/raw/medrag/<corpus>/chunk/*.jsonl exist, then run:

  python data/build_corpus.py --config configs/experiment.yaml

This concatenates them into data/corpus/<corpus>.jsonl and writes a manifest
with per-file SHA-256 so the exact corpus can be reproduced. Check each corpus's
licence before redistribution (StatPearls content carries its own licence).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--raw", default="data/raw/medrag")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(a.config))
    out_dir = Path(cfg["retrieval"]["corpus_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name in cfg["retrieval"]["corpora"]:
        files = sorted((Path(a.raw) / name / "chunk").glob("*.jsonl"))
        if not files:
            raise SystemExit(f"no chunks for corpus '{name}' under {a.raw}/{name}/chunk/")
        n, out = 0, out_dir / f"{name}.jsonl"
        with open(out, "w") as f:
            for p in files:
                for line in open(p):
                    d = json.loads(line)
                    f.write(json.dumps({"id": d["id"], "title": d.get("title", ""), "content": d["content"]}) + "\n")
                    n += 1
        manifest[name] = {"snippets": n, "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
                          "source_files": len(files)}
        print(name, manifest[name])
    (out_dir / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
