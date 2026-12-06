# Free GPU run on Kaggle (no payment)

Kaggle gives every verified account about 30 free GPU hours a week on NVIDIA T4 GPUs.
That is enough for the Tier-1 experiment, spread over two or three sessions of up to 12 hours.

## Once

1. Create a free account at https://www.kaggle.com and verify your phone number
   (Settings → Phone verification). Without it, GPU and internet stay switched off.
2. **Upload the kit as a dataset:** Datasets → New Dataset → upload `ACI_Phase1_Run_Kit.zip` →
   title `cds-agents-kit` → keep it **Private** → Create.
3. **Import the notebook:** Code → New Notebook → File → Import Notebook → choose `phase1_kaggle.ipynb`.
4. In the notebook's right-hand panel (Session options):
   - Accelerator: **GPU T4 x2**
   - Internet: **On**
   - Add Input → Your Datasets → `cds-agents-kit`

## Each session (about 11 hours, runs without your browser open)

5. Click **Save Version → Save & Run All (Commit) → Save**. You can close the browser.
6. When it finishes, open the version's **Output** tab. The last cell says either
   `COMPLETE` or `NOT COMPLETE`.

## If it says NOT COMPLETE

7. In the notebook, choose Add Input → Your Work → this notebook (its latest version). This
   brings in `phase1_outputs_full_FULL.zip`, and the run resumes from where it stopped.
8. Commit again (step 5). Repeat until the output says `COMPLETE`.

## When it says COMPLETE

9. Download `phase1_outputs_full.zip` from the Output tab and upload it to the chat.
   Keep `phase1_outputs_full_FULL.zip` too: it is the complete archive for the data repository.

Partial results (NOT COMPLETE) must not be reported; they only allow the run to resume.

## Expected time

About 35,000 model calls in all: roughly 15 to 25 GPU hours, so 2 or 3 sessions within one or
two weeks of free quota. The main six arms run first; B-SC5 and the consistency study follow.
