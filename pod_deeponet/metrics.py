"""Test errors, defined as in the notebook, and the values of the paper's best model (Pollet et al. 2026).

Stress errors are computed on the K cached nodes of every test shell, for each principal
stress (s1, s2, s3). The peak stress of a shell is max |s_i| over its K nodes.
"""
import torch

# Best MLP and best CNN of Pollet et al. (2026), Tables 8 and 10 (stresses in kPa).
PAPER_MLP = dict(mae=(1.690, 1.811, 2.462), rmse=(6.263, 8.197, 7.681),
                 peak_mape=(0.2985, 0.5092, 0.1643),
                 buck_mae=0.0778, buck_rmse=0.119, buck_mape=0.269, buck_mape5=0.609)
PAPER_CNN = dict(mae=(1.715, 1.816, 2.411), rmse=(6.256, 8.207, 7.321),
                 peak_mape=(0.3037, 0.5078, 0.1695),
                 buck_mae=0.108, buck_rmse=0.243, buck_mape=0.302, buck_mape5=0.546)
# POD-DeepONet of this repository (results/don_pod64_results.json); its buckling MAE was not recorded
POD_DEEPONET = dict(mae=(1.372, 1.440, 2.184), rmse=(3.381, 3.934, 4.353),
                    peak_mape=(0.238, 0.173, 0.131),
                    buck_mae=float("nan"), buck_rmse=0.120, buck_mape=0.187, buck_mape5=0.337)


def relative_l2(pred, true):
    """Relative L2 error (%) over all shells, nodes and stresses."""
    return float(100 * ((pred - true).pow(2).sum() / true.pow(2).sum()).sqrt())


def stress_metrics(pred, true, kpa):
    """pred, true (N, K, 3) in cache units; kpa converts them to kPa."""
    err = (pred - true) * kpa
    peak_true = true.abs().amax(1) * kpa
    peak_pred = pred.abs().amax(1) * kpa
    return dict(mae=err.abs().mean((0, 1)).tolist(),
                rmse=err.pow(2).mean((0, 1)).sqrt().tolist(),
                peak_mape=(100 * (peak_pred - peak_true).abs() / peak_true).mean(0).tolist(),
                rel_l2=relative_l2(pred, true))


def buckling_metrics(pred, true, low_quantile=0.05):
    """pred, true (N,) buckling factors. mape5 = MAPE on the 5 % lowest true factors."""
    err = pred - true
    ape = 100 * err.abs() / true
    low = true <= torch.quantile(true, low_quantile)
    return dict(buck_mae=float(err.abs().mean()), buck_rmse=float(err.pow(2).mean().sqrt()),
                buck_mape=float(ape.mean()), buck_mape5=float(ape[low].mean()))


def comparison_table(m):
    """Text table: this model vs the paper's best MLP."""
    fmt = lambda v: " / ".join(f"{float(a):.3f}" for a in v)
    rows = [("MAE (kPa)", fmt(m["mae"]), fmt(PAPER_MLP["mae"])),
            ("RMSE (kPa)", fmt(m["rmse"]), fmt(PAPER_MLP["rmse"])),
            ("peak MAPE (%)", fmt(m["peak_mape"]), fmt(PAPER_MLP["peak_mape"])),
            ("buckling MAPE (%)", f"{m['buck_mape']:.3f}", f"{PAPER_MLP['buck_mape']}"),
            ("buckling MAPE, 5 % lowest (%)", f"{m['buck_mape5']:.3f}", f"{PAPER_MLP['buck_mape5']}"),
            ("buckling RMSE", f"{m['buck_rmse']:.3f}", f"{PAPER_MLP['buck_rmse']}")]
    lines = [f"{'':30s}{'model':>24s}{'paper MLP':>24s}"]
    lines += [f"{a:30s}{b:>24s}{c:>24s}" for a, b, c in rows]
    lines.append(f"relative L2 (%): {m['rel_l2']:.3f} (POD floor {m['pod_floor_l2']:.3f})")
    return "\n".join(lines)


def cnn_comparison_table(m):
    """Text table: CNN-DeepONet vs the paper's CNN and MLP and the POD-DeepONet."""
    fmt = lambda v: " / ".join(f"{float(a):.3f}" for a in v)
    cols = [("CNN-DeepONet", m), ("paper CNN", PAPER_CNN), ("paper MLP", PAPER_MLP), ("POD-DeepONet", POD_DEEPONET)]
    lines = [f"{'':30s}" + "".join(f"{c:>24s}" for c, _ in cols)]
    for label, key in [("stress MAE (kPa)", "mae"), ("stress RMSE (kPa)", "rmse"), ("peak MAPE (%)", "peak_mape")]:
        lines.append(f"{label:30s}" + "".join(f"{fmt(v[key]):>24s}" for _, v in cols))
    for label, key in [("buckling MAE", "buck_mae"), ("buckling RMSE", "buck_rmse"),
                       ("buckling MAPE (%)", "buck_mape"), ("buckling MAPE, 5 % lowest (%)", "buck_mape5")]:
        lines.append(f"{label:30s}" + "".join(f"{float(v[key]):>24.3f}" for _, v in cols))
    lines.append(f"stress relative L2 (%): {m['rel_l2']:.3f} | POD floor (%): {m['pod_floor_l2']:.3f} "
                 f"(POD-DeepONet: 0.197 and 0.116)")
    return "\n".join(lines)
