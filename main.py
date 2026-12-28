"""Runs the project. Edit the settings below, then run:  python main.py

Step 1  preprocess        raw dataset -> cache/ (once; the longest step). Shared by both models.
Step 2  POD-DeepONet      train (GPU, about 8 min on a T4) or download runs/don_pod64_best.pt,
                          then test errors -> results/don_pod64_results.json and results/figures/
Step 3  CNN-DeepONet      train the stress and buckling CNNs (GPU, about 16 min each) or download
                          runs/cnn_pod64_best.pt and runs/cnn_buck_best.pt,
                          then test errors -> results/cnn_results.json and results/figures/cnn_*
"""
from pathlib import Path

from pod_deeponet.evaluate import evaluate, evaluate_cnn
from pod_deeponet.preprocess import preprocess_cache
from pod_deeponet.train import download_checkpoint, run_cnn_training, run_training

# ---------------- settings: edit these ----------------
RAW_DATA = "C:/path/to/PerfectShell_LinearFEA"   # files 6 to 12 of the dataset, extracted (see README)
CACHE = "cache"
RUNS = "runs"
RESULTS = "results"
RUN_NAME = "don_pod64"                           # names every output file: <RUN_NAME>_best.pt, ...
RELEASES = "https://github.com/wilngk/shell-pod-deeponet/releases/download"
CHECKPOINT_URL = f"{RELEASES}/v1.0/don_pod64_best.pt"
CNN_URLS = {"cnn_pod64_best.pt": f"{RELEASES}/v1.1/cnn_pod64_best.pt",
            "cnn_buck_best.pt": f"{RELEASES}/v1.1/cnn_buck_best.pt"}

PREPROCESS = True    # step 1: False once the caches exist
TRAIN = False        # step 2: True = train the POD-DeepONet (GPU); False = download the reported model
EVALUATE = True      # step 2
CNN_TRAIN = False    # step 3: True = train both CNNs (GPU); False = download the reported models
CNN_EVALUATE = True  # step 3

checkpoint = Path(RUNS) / f"{RUN_NAME}_best.pt"
cnn_stress, cnn_buck = Path(RUNS) / "cnn_pod64_best.pt", Path(RUNS) / "cnn_buck_best.pt"

# ---------------- step 1: preprocess ----------------
# To evaluate only (TRAIN = CNN_TRAIN = False), the testing split is enough: add splits=("testing",).
if PREPROCESS:
    preprocess_cache(RAW_DATA, CACHE)

# ---------------- step 2: POD-DeepONet ----------------
if TRAIN:
    run_training(CACHE, RUNS, RUN_NAME)          # settings of the reported run (see run_training)
else:
    download_checkpoint(CHECKPOINT_URL, checkpoint)
if EVALUATE:
    evaluate(checkpoint, CACHE, RESULTS)

# ---------------- step 3: CNN-DeepONet ----------------
if CNN_TRAIN:
    run_cnn_training(CACHE, RUNS)                # settings of the reported run (see run_cnn_training)
else:
    for path in (cnn_stress, cnn_buck):
        download_checkpoint(CNN_URLS[path.name], path)
if CNN_EVALUATE:
    evaluate_cnn(cnn_stress, cnn_buck, CACHE, RESULTS)
