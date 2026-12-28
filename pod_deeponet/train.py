"""Step 2: training, and the checkpoint files.

run_training() does the whole step: loads the caches, fits the POD basis on the training shells,
trains the network and saves <out_dir>/<run_name>_best.pt (the model with the lowest validation
loss), <run_name>_history.json and <run_name>_loss_curves.png.
Loss = MSE of the normalised POD coefficients + MSE of the normalised buckling target.

CNN-DeepONet (end of the file): run_cnn_training() trains the stress CNN (POD coefficients) and the
buckling CNN, with Adamax and the same cosine decay of the learning rate, and saves
<out_dir>/cnn_pod<r>_best.pt and cnn_buck_best.pt with their histories and loss curves.
"""
import json
import random
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .data import load_split
from .model import BUCK_CNN, STRESS_CNN, ShellCNN, ShellPODDeepONet
from .plotting import loss_curves, save_fig
from .pod import encode, encode_cnn, fit_basis, fit_cnn_inputs, fit_stress_basis


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------- checkpoints ----------------
def save_model(model, basis, path):
    """Weights + everything needed to reuse them (POD basis, input and buckling normalisation)."""
    torch.save(dict(model=model.state_dict(), cfg=model.cfg,
                    **{k: v.cpu() if torch.is_tensor(v) else v for k, v in basis.items()}), path)


def load_model(path, device):
    """Returns (model in eval mode, basis dict). The PCA bases are moved to `device`."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = ShellPODDeepONet(**ck["cfg"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    basis = {k: ck[k] for k in ("s_mean", "s_modes", "c_scale", "g_mean", "g_comp", "x_mean", "x_std",
                                "b_mu", "b_sd", "stress_scale")}
    for k in ("s_mean", "s_modes", "g_mean", "g_comp"):
        basis[k] = basis[k].to(device)
    return model, basis


def download_checkpoint(url, path):
    """Downloads the checkpoint of the reported run, unless `path` already exists."""
    path = Path(path)
    if path.exists():
        print("checkpoint already there:", path)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print("downloading", url)
    urllib.request.urlretrieve(url, path)
    print(f"saved {path} ({path.stat().st_size / 1e6:.0f} MB)")
    return path


# ---------------- training ----------------
def train_model(train, val, basis, path, epochs=200, batch_size=128, lr=1e-3, seed=42):
    """train, val: dicts with x, coef, bz (on the device). Saves the best model to `path`.
    Returns the best model and the history (losses, best epoch, minutes, number of parameters)."""
    set_seed(seed)
    device = train["x"].device
    train_loader = DataLoader(TensorDataset(train["x"], train["coef"], train["bz"]),
                              batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(TensorDataset(val["x"], val["coef"], val["bz"]), batch_size=1024, shuffle=False)

    model = ShellPODDeepONet(n_in=train["x"].shape[1], n_modes=train["coef"].shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    train_losses, val_losses = [], []
    best_val, best_epoch = float("inf"), 0
    t0 = time.time()
    bar = tqdm(range(epochs), desc=Path(path).stem)
    for epoch in bar:
        model.train()
        total, n_batches = torch.zeros((), device=device), 0
        for x, coef, bz_true in train_loader:
            z, bz = model(x)
            loss = F.mse_loss(z, coef) + F.mse_loss(bz, bz_true)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.detach()
            n_batches += 1
        scheduler.step()

        model.eval()                                   # validation, averaged over all validation shells
        val_sum, n_val = 0.0, 0
        with torch.no_grad():
            for x, coef, bz_true in val_loader:
                z, bz = model(x)
                val_sum += float(F.mse_loss(z, coef) + F.mse_loss(bz, bz_true)) * len(x)
                n_val += len(x)
        val_loss = val_sum / n_val

        train_losses.append(float(total) / n_batches)
        val_losses.append(val_loss)
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch + 1
            save_model(model, basis, path)
        bar.set_postfix(train=f"{train_losses[-1]:.2e}", val=f"{val_loss:.2e}", best_epoch=best_epoch)

    minutes = (time.time() - t0) / 60
    print(f"training time {minutes:.1f} min | best val loss {best_val:.2e} at epoch {best_epoch}")
    model.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model"])
    hist = dict(train_loss=train_losses, val_loss=val_losses, best_val=best_val, best_epoch=best_epoch,
                minutes=minutes, n_params=sum(p.numel() for p in model.parameters()))
    return model, hist


def run_training(cache_dir="cache", out_dir="runs", run_name="don_pod64", n_modes=64, n_geo=8,
                 n_train=None, epochs=200, batch_size=128, lr=1e-3, seed=42):
    """The whole training step, with the settings of the reported run as defaults.
    n_train: train on the first n_train training shells only (None = all 12,800)."""
    device = get_device()
    print("device:", device)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train, stress_scale = load_split(cache_dir, "training", n_train)
    val, _ = load_split(cache_dir, "validation")
    print(len(train["buck"]), "training and", len(val["buck"]), "validation shells")

    basis = fit_basis(train, n_modes, n_geo, stress_scale, device)
    train = {k: v.to(device) for k, v in encode(train, basis).items()}
    val = {k: v.to(device) for k, v in encode(val, basis).items()}

    model, hist = train_model(train, val, basis, out / f"{run_name}_best.pt", epochs, batch_size, lr, seed)
    print(f"{run_name}: {hist['n_params']:,} parameters")

    hist.update(run_name=run_name, n_train=len(train["x"]), n_modes=n_modes, n_geo=n_geo, epochs=epochs,
                batch_size=batch_size, lr=lr, seed=seed, device=str(device))
    with open(out / f"{run_name}_history.json", "w") as f:
        json.dump(hist, f, indent=2)
    save_fig(loss_curves(hist["train_loss"], hist["val_loss"], hist["best_epoch"]), out, f"{run_name}_loss_curves")
    print("saved in", out)
    return model, hist


# ---------------- CNN-DeepONet ----------------
CNN_KEYS = ("img_mean", "img_std", "sc_mean", "sc_std", "b_mean", "b_std")
BASIS_KEYS = ("s_mean", "s_modes", "c_scale", "stress_scale")


def save_cnn(model, norm, basis, path):
    """Weights + input normalisation + POD basis + buckling normalisation (the keys of the notebook)."""
    torch.save(dict(model=model.state_dict(), cfg=model.cfg, **norm,
                    **{k: v.cpu() if torch.is_tensor(v) else v for k, v in basis.items()}), path)


def load_cnn(path, device):
    """Returns (model in eval mode, norm dict, basis dict). The POD basis is moved to `device`."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = ShellCNN(**ck["cfg"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    norm = {k: ck[k] for k in CNN_KEYS}
    basis = {k: ck[k] for k in BASIS_KEYS}
    basis["s_mean"], basis["s_modes"] = basis["s_mean"].to(device), basis["s_modes"].to(device)
    return model, norm, basis


def train_cnn(train, val, target, cfg, norm, basis, path, epochs=200, batch_size=256, lr=1e-2, seed=42):
    """train, val: dicts with img, sc and the target ('coef': POD coefficients, 'bz': buckling), on the
    device. Adamax + MSE, cosine decay of the learning rate to 1e-5, fixed number of epochs; the model
    with the lowest validation loss is saved to `path`. Returns the best model and the history."""
    set_seed(seed)
    device = train["img"].device
    train_loader = DataLoader(TensorDataset(train["img"], train["sc"], train[target]),
                              batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(TensorDataset(val["img"], val["sc"], val[target]), batch_size=1024, shuffle=False)

    model = ShellCNN(**cfg, n_out=train[target].shape[1]).to(device)
    optimizer = torch.optim.Adamax(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    train_losses, val_losses = [], []
    best_val, best_epoch = float("inf"), 0
    t0 = time.time()
    bar = tqdm(range(epochs), desc=Path(path).stem)
    for epoch in bar:
        model.train()
        total, n_batches = torch.zeros((), device=device), 0
        for img, sc, y in train_loader:
            loss = F.mse_loss(model(img, sc), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.detach()
            n_batches += 1
        scheduler.step()

        model.eval()                                   # validation, averaged over all validation shells
        val_sum, n_val = 0.0, 0
        with torch.no_grad():
            for img, sc, y in val_loader:
                val_sum += float(F.mse_loss(model(img, sc), y)) * len(y)
                n_val += len(y)
        val_loss = val_sum / n_val

        train_losses.append(float(total) / n_batches)
        val_losses.append(val_loss)
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch + 1
            save_cnn(model, norm, basis, path)
        bar.set_postfix(train=f"{train_losses[-1]:.2e}", val=f"{val_loss:.2e}", best_epoch=best_epoch)

    minutes = (time.time() - t0) / 60
    print(f"training time {minutes:.1f} min | best val loss {best_val:.2e} at epoch {best_epoch}")
    model.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model"])
    model.eval()
    hist = dict(train_loss=train_losses, val_loss=val_losses, best_val=best_val, best_epoch=best_epoch,
                epochs=epochs, minutes=minutes, lr=lr, batch_size=batch_size, cfg=model.cfg,
                n_params=sum(p.numel() for p in model.parameters()))
    return model, hist


def run_cnn_training(cache_dir="cache", out_dir="runs", n_modes=64, n_train=None, epochs_stress=200,
                     epochs_buck=200, stress_lr=1e-2, stress_batch=256, buck_lr=1e-4, buck_batch=32):
    """Trains the stress CNN (CNN-DeepONet, n_modes POD coefficients) and the buckling CNN, with the
    architectures of the paper's Table 6 and the settings of the reported run as defaults."""
    device = get_device()
    print("device:", device)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train, stress_scale = load_split(cache_dir, "training", n_train, hmap=True)
    val, _ = load_split(cache_dir, "validation", hmap=True)
    print(len(train["buck"]), "training and", len(val["buck"]), "validation shells")

    basis = fit_stress_basis(train, n_modes, stress_scale, device)
    norm = fit_cnn_inputs(train)
    train = {k: v.to(device) for k, v in encode_cnn(train, norm, basis).items()}
    val = {k: v.to(device) for k, v in encode_cnn(val, norm, basis).items()}

    models = {}
    for name, target, cfg, epochs, lr, batch in [(f"cnn_pod{n_modes}", "coef", STRESS_CNN, epochs_stress, stress_lr, stress_batch),
                                                 ("cnn_buck", "bz", BUCK_CNN, epochs_buck, buck_lr, buck_batch)]:
        model, hist = train_cnn(train, val, target, cfg, norm, basis, out / f"{name}_best.pt", epochs, batch, lr)
        print(f"{name}: {hist['n_params']:,} parameters")
        hist.update(n_train=len(train["img"]), n_modes=n_modes, device=str(device))
        with open(out / f"{name}_history.json", "w") as f:
            json.dump(hist, f, indent=2)
        save_fig(loss_curves(hist["train_loss"], hist["val_loss"], hist["best_epoch"]), out, f"{name}_loss_curves")
        models[name] = model
    print("saved in", out)
    return models
