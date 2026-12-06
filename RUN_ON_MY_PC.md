# Run Phase 1 (Tier 1) on your Windows PC

This produces the study's **real** Tier-1 results: accuracy of all six automated arms
and B-SC5 on the 1,273 frozen MedQA-US questions, with calibration, latency, token use
and the paired statistics (RQ1 and RQ4). No clinicians are needed for Phase 1.

You need an NVIDIA GPU with at least 8 GB of memory (12 GB or more is better) and about
20 GB of free disk. Without a GPU the run would take many days.

## 1. Install Ollama and the model (once)

1. Download and install Ollama for Windows from https://ollama.com/download
2. Open **Command Prompt** and run:

```bat
setx OLLAMA_NUM_PARALLEL 4
setx OLLAMA_CONTEXT_LENGTH 8192
ollama pull qwen2.5:7b-instruct
```

3. Quit Ollama from the system tray and start it again, so the two settings take effect.

If your GPU has 16 GB or more, you can use the unquantised model instead:
`ollama pull qwen2.5:7b-instruct-fp16`, then change `model:` in `configs\local_ollama.yaml` to that tag.

## 2. Set up Python (once)

Unzip `ACI_Supplementary_Code_and_Outputs.zip`, then in **Anaconda Prompt**:

```bat
cd path\to\cds-agents
conda create -n cdsa python=3.11 -y
conda activate cdsa
pip install -r requirements.txt huggingface_hub
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

The last line installs PyTorch with GPU support, which the MedCPT dense retriever uses.
Skip it, and add `--bm25` to the commands below, if you cannot install it (this is logged as
a deviation from the protocol).

## 3. Pilot (about 15 to 40 minutes)

```bat
conda activate cdsa
set PYTHONUTF8=1
python scripts\run_phase1.py --pilot 20 --workers 4
```

This checks every step on the first 20 questions. It prints an estimated time per arm.
The first run also downloads the MedRAG Textbooks corpus (about 200 MB) and the MedCPT
encoders, and embeds the corpus (about 10 to 30 minutes on a GPU, once).

**Pilot numbers are not study results.** Upload `phase1_outputs_pilot20.zip` to the chat
if you want me to check that everything looks right before the full run.

## 4. Full run (roughly 1 to 3 days on one consumer GPU)

```bat
python scripts\run_phase1.py --workers 4
```

- It is about 35,000 model calls: about 23,000 for the six arms, 6,400 for B-SC5 and 7,500 for the consistency study.
- If the PC sleeps or you stop it, run the same command again: finished work is kept.
- To finish sooner, add `--skip_consistency` and/or `--skip_sc`. These are secondary analyses, and skipping them will be reported.
- Keep the PC awake (Settings → System → Power → Sleep: Never) while it runs.

## 5. Send me the results

At the end the script prints two file names:

- `phase1_outputs_full.zip`: **upload this one to the chat.** It has every answer, the logs and the analysis. Snippet texts are removed to keep it small.
- `phase1_outputs_full_FULL.zip`: the complete raw logs. Keep it as the study archive (it goes into the data repository).

I will then check the logs and analysis, fill Tables 3, 4 and 6 and Figure 2, and write the RQ1 and RQ4 results and Discussion from the real numbers.

## What Phase 1 cannot give

Tier 2 needs clinician-written vignettes and clinician ratings: the evidence-support,
safety, escalation and human-oversight results (RQ2, RQ3, RQ5). That is Phase 2
(README, steps 1 and 4).
