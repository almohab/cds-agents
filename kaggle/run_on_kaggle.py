"""Phase 1 (Tier 1) on a free Kaggle GPU session: everything after the kit is unpacked.

Called by the one-cell Kaggle notebook. Steps:
  1. restore finished work from a previous session's output, if attached as an input;
  2. download the public MIRAGE benchmark.json, check its SHA-256, rebuild data/tier1_items.jsonl
     (run_phase1.py then checks it against the frozen SHA-256);
  3. install and start Ollama on the GPU, pull qwen2.5:7b-instruct;
  4. run scripts/run_phase1.py (resumable, stops model calls after MAX_HOURS);
  5. copy the output zips to /kaggle/working and print COMPLETE or NOT COMPLETE.
"""
import glob
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

MAX_HOURS = float(os.environ.get("MAX_HOURS", "10.5"))
WORKERS = int(os.environ.get("WORKERS", "4"))
KIT = pathlib.Path(__file__).resolve().parents[1]
W = pathlib.Path(os.environ.get("OUTDIR", "/kaggle/working"))
W.mkdir(parents=True, exist_ok=True)
MIRAGE_URL = "https://raw.githubusercontent.com/Teddy-XiongGZ/MIRAGE/main/benchmark.json"
MIRAGE_SHA = "6f7f08c64cd2efe02a5d0c247229813c90db345d9dd6e3a451b5d24146d0f8fa"
os.environ["PYTHONUTF8"] = "1"


def sh(cmd, **kw):
    print("$", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), **kw)


print(sh(["nvidia-smi"], capture_output=True, text=True).stdout[:900], flush=True)

# 1. restore
prev = glob.glob("/kaggle/input/**/phase1_outputs_full_FULL.zip", recursive=True)
if prev:
    with zipfile.ZipFile(prev[0]) as z:
        z.extractall(KIT)
    print("restored from", prev[0])
    for f in sorted(KIT.glob("runs_phase1_full/main/*.tier1.jsonl")):
        print("  ", f.name, sum(1 for _ in open(f, encoding="utf-8")), "items")
else:
    print("no previous output attached: starting fresh")

# 2. Tier-1 items: the frozen file ships with the kit; rebuild it from the public benchmark only if absent
if not (KIT / "data/tier1_items.jsonl").exists():
    raw = KIT / "data/raw/mirage/benchmark.json"
    raw.parent.mkdir(parents=True, exist_ok=True)
    if not raw.exists():
        urllib.request.urlretrieve(MIRAGE_URL, raw)
    h = hashlib.sha256(raw.read_bytes()).hexdigest()
    print("benchmark.json sha256", h)
    if h != MIRAGE_SHA:
        sys.exit("MIRAGE benchmark.json differs from the version frozen on 2026-12-05; stop and report this.")
    sh([sys.executable, "data/prepare_mirage.py", "--config", "configs/local_ollama.yaml"], cwd=KIT, check=True)

# 3. Ollama on the GPU
sh("apt-get -qq update >/dev/null 2>&1; apt-get -qq install -y zstd pciutils >/dev/null 2>&1; true")
if not shutil.which("ollama"):
    sh("curl -fsSL https://ollama.com/install.sh | sh", check=True)
env = dict(os.environ, OLLAMA_NUM_PARALLEL=str(WORKERS), OLLAMA_CONTEXT_LENGTH="8192", OLLAMA_KEEP_ALIVE="24h")
server = subprocess.Popen(["ollama", "serve"], env=env, stdout=open(W / "ollama.log", "w"), stderr=subprocess.STDOUT)
for _ in range(60):
    try:
        urllib.request.urlopen("http://127.0.0.1:11434/api/version", timeout=2)
        break
    except Exception:
        time.sleep(2)
sh(["ollama", "pull", "qwen2.5:7b-instruct"], check=True)
print(sh(["ollama", "list"], capture_output=True, text=True).stdout)

# 4. run
sh([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pyyaml"], check=True)
p = sh([sys.executable, "scripts/run_phase1.py", "--workers", str(WORKERS), "--max_hours", str(MAX_HOURS)], cwd=KIT)
print("exit code", p.returncode)
print("--- GPU check from the Ollama log:")
print(sh(f"grep -i -E 'cuda|gpu|vram' {W}/ollama.log | head -8", capture_output=True, text=True).stdout)

# 5. save
for z in KIT.glob("phase1_outputs_full*.zip"):
    shutil.copy(z, W / z.name)
info_p = KIT / "results_phase1_full/phase1_run_info.json"
if info_p.exists():
    info = json.load(open(info_p))
    print(json.dumps({k: info[k] for k in ("complete", "items_done_per_arm", "items_expected", "hours")}, indent=1))
    print("COMPLETE" if info["complete"] else
          "NOT COMPLETE: add this notebook's output as an input and run again")
else:
    print("NOT COMPLETE: the run stopped before analysis; see the log above")
server.terminate()
