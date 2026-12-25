"""Runs the project in three steps. Edit the settings below, then run:  python main.py

Step 1  preprocess  raw dataset -> cache/ (once; the longest step)
Step 2  train       cache/ -> runs/don_pod64_best.pt (GPU, about 8 min on a T4),
                    or download the checkpoint of the reported run instead
Step 3  evaluate    test errors vs the paper -> results/don_pod64_results.json and results/figures/
"""
from pathlib import Path

from pod_deeponet.evaluate import evaluate
from pod_deeponet.preprocess import preprocess_cache
from pod_deeponet.train import download_checkpoint, run_training

# ---------------- settings: edit these ----------------
RAW_DATA = "C:/path/to/PerfectShell_LinearFEA"   # files 6 to 12 of the dataset, extracted (see README)
CACHE = "cache"
RUNS = "runs"
RESULTS = "results"
RUN_NAME = "don_pod64"                           # names every output file: <RUN_NAME>_best.pt, ...
CHECKPOINT_URL = ("https://github.com/<username>/shell-pod-deeponet/releases/download/v1.0/"
                  "don_pod64_best.pt")

PREPROCESS = True    # step 1: False once the caches exist
TRAIN = False        # step 2: True = train (needs a GPU); False = download the checkpoint of the reported run
EVALUATE = True      # step 3

checkpoint = Path(RUNS) / f"{RUN_NAME}_best.pt"

# ---------------- step 1: preprocess ----------------
# To evaluate only (TRAIN = False), the testing split is enough: add splits=("testing",).
if PREPROCESS:
    preprocess_cache(RAW_DATA, CACHE)

# ---------------- step 2: train, or download the trained model ----------------
if TRAIN:
    run_training(CACHE, RUNS, RUN_NAME)          # settings of the reported run (see run_training)
else:
    download_checkpoint(CHECKPOINT_URL, checkpoint)

# ---------------- step 3: evaluate ----------------
if EVALUATE:
    evaluate(checkpoint, CACHE, RESULTS)
