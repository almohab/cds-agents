"""Sample the tier-1 items from the public MIRAGE benchmark (Xiong et al. 2024).

1. Download benchmark.json from https://github.com/Teddy-XiongGZ/MIRAGE (rawdata)
   into data/raw/mirage/benchmark.json and record its SHA-256 in docs/DATASET.md.
2. python data/prepare_mirage.py --config configs/experiment.yaml

The sample is drawn ONCE with the frozen seed before any model is run and is
written with its SHA-256; the runner refuses to start if the file changes.
MIRAGE's own licence and the licences of its source datasets apply.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import yaml


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(a.config))
    t1 = cfg["datasets"]["tier1"]
    bench = json.load(open(t1["source"]))
    pool = bench[t1["subset"]]
    keys = sorted(pool)
    rng = random.Random(cfg["random_seed"])
    chosen = sorted(rng.sample(keys, min(t1["n_items"], len(keys))))
    out = Path(t1["prepared"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for k in chosen:
            q = pool[k]
            f.write(json.dumps({"id": f"{t1['subset']}-{k}", "tier": 1, "question": q["question"],
                                "options": q["options"], "answer": q["answer"]}) + "\n")
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix(".sha256").write_text(h + "\n")
    print(f"{len(chosen)} items -> {out}  sha256={h}")


if __name__ == "__main__":
    main()
