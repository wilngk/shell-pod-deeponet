"""Figures of the README: the same plots as the notebook. Each function returns a figure;
save_fig writes it as PNG and PDF."""
from pathlib import Path

import matplotlib.pyplot as plt
import torch


def save_fig(fig, fig_dir, name):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(fig_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def loss_curves(train_loss, val_loss, best_epoch):
    fig, ax = plt.subplots(figsize=(6, 4))
    epochs = range(1, len(train_loss) + 1)
    ax.semilogy(epochs, train_loss, label="train")
    ax.semilogy(epochs, val_loss, label="validation")
    ax.axvline(best_epoch, ls="--", lw=0.8, c="k", label=f"best epoch ({best_epoch})")
    ax.set(xlabel="epoch", ylabel="loss (MSE)")
    ax.legend()
    ax.grid(alpha=0.3)
    return fig


def predicted_vs_fe(b_pred, b_true, peak_pred, peak_true):
    """Buckling factor and peak |s_i| (kPa) of every test shell."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    pairs = [(b_pred, b_true, "buckling factor")] + \
            [(peak_pred[:, i], peak_true[:, i], f"peak |sigma{i + 1}| (kPa)") for i in range(3)]
    for a, (p, t, title) in zip(axes, pairs):
        m = float(max(p.max(), t.max()))
        a.plot([0, m], [0, m], "k-", lw=1)
        a.scatter(p, t, s=6, marker="x", c="red", alpha=0.7)
        a.set(title=title, xlabel="predicted", ylabel="FE", aspect="equal", xlim=(0, m), ylim=(0, m))
    fig.tight_layout()
    return fig


def nodal_mae(xs, mae):
    """Plan view of the nodal MAE (kPa); bottom nodes drawn last (seen from below)."""
    order = torch.argsort(-xs[:, 2])
    fig, ax = plt.subplots(figsize=(6, 5.5))
    sc = ax.scatter(xs[order, 0], xs[order, 1], c=mae[order], s=4, cmap="YlOrRd")
    fig.colorbar(sc, ax=ax, label="MAE (kPa)")
    ax.set(title="Nodal MAE of sigma3, seen from below", aspect="equal")
    return fig


def sigma3_field(xs, fe, pred, label):
    """FE field, prediction and error (kPa) of one shell, plan view."""
    order = torch.argsort(-xs[:, 2])
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    err = pred - fe
    for a, (v, title, cmap) in zip(axes, [(fe, "FE", "viridis"), (pred, "prediction", "viridis"),
                                          (err, "error", "RdBu_r")]):
        lim = dict(vmin=-float(v.abs().max()), vmax=float(v.abs().max())) if title == "error" \
            else dict(vmin=float(fe.min()), vmax=float(fe.max()))
        sc = a.scatter(xs[order, 0], xs[order, 1], c=v[order], s=4, cmap=cmap, **lim)
        fig.colorbar(sc, ax=a, label="kPa")
        a.set(title=f"sigma3 {title} ({label})", aspect="equal")
    fig.tight_layout()
    return fig
