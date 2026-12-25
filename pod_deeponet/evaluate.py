"""Step 3: test errors of a trained model, compared with the paper's best MLP, and the figures.

The test split is used only here. evaluate() prints the comparison table and writes
<out_dir>/<run_name>_results.json and the figures in <out_dir>/figures/.
"""
import json
from pathlib import Path

import torch

from .data import load_split
from .metrics import PAPER_MLP, buckling_metrics, comparison_table, relative_l2, stress_metrics
from .plotting import nodal_mae, predicted_vs_fe, save_fig, sigma3_field
from .pod import decode_buckling, encode, reconstruct
from .train import get_device, load_model


def evaluate(checkpoint, cache_dir="cache", out_dir="results", figures=True):
    """checkpoint: a <run_name>_best.pt file. Returns the dict of test errors."""
    device = get_device()
    model, basis = load_model(checkpoint, device)
    test, stress_scale = load_split(cache_dir, "testing")
    kpa = stress_scale / 1e3                                   # cache units -> kPa

    enc = encode(test, basis)
    with torch.no_grad():
        z, bz = model(enc["x"].to(device))
        pred = reconstruct(z, basis).cpu()                                   # (N, K, 3)
        b_pred = decode_buckling(bz, test["scal"][:, 3].to(device), basis).cpu()
        floor = reconstruct(enc["coef"].to(device), basis).cpu()            # exact coefficients = POD floor
    true, b_true = test["stress"], test["buck"]

    m = stress_metrics(pred, true, kpa)
    m.update(buckling_metrics(b_pred, b_true))
    m["pod_floor_l2"] = relative_l2(floor, true)
    print(comparison_table(m))

    run_name = Path(checkpoint).stem.replace("_best", "")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = dict(run_name=run_name, metrics=m, paper_mlp=PAPER_MLP, n_test=len(b_true), n_nodes=true.shape[1],
               model_cfg=model.cfg, n_params=sum(p.numel() for p in model.parameters()))
    with open(out / f"{run_name}_results.json", "w") as f:
        json.dump(res, f, indent=2)

    if figures:
        fig_dir = out / "figures"
        peak_true, peak_pred = true.abs().amax(1) * kpa, pred.abs().amax(1) * kpa
        save_fig(predicted_vs_fe(b_pred, b_true, peak_pred, peak_true), fig_dir, "predicted_vs_FE")
        err = (pred - true) * kpa
        save_fig(nodal_mae(test["xs"][0], err.abs().mean(0)[:, 2]), fig_dir, "nodal_mae_sigma3")
        rel = ((pred - true) ** 2).sum((1, 2)) / (true ** 2).sum((1, 2))
        i = int(torch.argsort(rel)[len(rel) // 2])                         # median shell by relative L2 error
        save_fig(sigma3_field(test["xs"][i], true[i, :, 2] * kpa, pred[i, :, 2] * kpa, f"median shell #{i}"),
                 fig_dir, "sigma3_median_shell")
    print("saved in", out)
    return m
