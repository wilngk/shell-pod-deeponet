"""POD basis and normalisation, fitted on the training shells only.

A stress field s (K nodes x 3 stresses, flattened) is written as the training mean plus its
first r modes:  s = s_mean + sum_k c_k phi_k,  c_k = phi_k . (s - s_mean).
The network predicts the r coefficients, divided by their training RMS (c_scale).

Network inputs: the 4 shell parameters and the first 8 PCA coefficients of the node
coordinates, standardised. Buckling target: log(buckling factor / E), standardised.

Everything fitted is kept in one dict, `basis`, whose keys are those saved in the checkpoint:
s_mean, s_modes, c_scale, g_mean, g_comp, x_mean, x_std, b_mu, b_sd, stress_scale.

CNN-DeepONet (end of the file): the same stress POD, without the PCA of the node coordinates, since
the CNN reads the height map; its inputs and buckling target are standardised in a dict `norm`.
"""
import torch

from .data import node_coords


def fit_pca(X, n_modes):
    """X (N, M) training snapshots -> mean (M,) and orthonormal modes (n_modes, M), by randomised SVD."""
    mean = X.mean(0)
    _, _, V = torch.svd_lowrank(X - mean, q=n_modes + 16, niter=6)
    return mean, V[:, :n_modes].T.contiguous()


def project(X, mean, modes):
    """Coefficients (N, n_modes) of the rows of X, computed on the device of the basis, returned on the CPU."""
    return ((X.to(mean.device) - mean) @ modes.T).cpu()


def log_buckling(t):
    return torch.log(t["buck"] / t["scal"][:, 3])


def fit_basis(train, n_modes, n_geo, stress_scale, device, seed=0):
    """Fits the PCA of the node coordinates, the input statistics, the stress POD basis and the
    buckling statistics on the training split. The PCA bases stay on `device`."""
    torch.manual_seed(seed)                                    # randomised SVD
    g_mean, g_comp = fit_pca(node_coords(train).to(device), n_geo)
    x = torch.cat([train["scal"], project(node_coords(train), g_mean, g_comp)], 1)
    S = train["stress"].flatten(1).to(device)
    s_mean, s_modes = fit_pca(S, n_modes)
    c_scale = ((S - s_mean) @ s_modes.T).pow(2).mean().sqrt().cpu()
    del S
    lb = log_buckling(train)
    return dict(s_mean=s_mean, s_modes=s_modes, c_scale=c_scale, g_mean=g_mean, g_comp=g_comp,
                x_mean=x.mean(0), x_std=x.std(0), b_mu=lb.mean(), b_sd=lb.std(), stress_scale=stress_scale)


def encode(t, basis):
    """Split dict -> network inputs x (N, 12), normalised POD coefficients coef (N, r),
    normalised buckling target bz (N, 1). CPU tensors."""
    b = basis
    x = torch.cat([t["scal"], project(node_coords(t), b["g_mean"], b["g_comp"])], 1)
    return dict(x=(x - b["x_mean"]) / b["x_std"],
                coef=project(t["stress"].flatten(1), b["s_mean"], b["s_modes"]) / b["c_scale"],
                bz=((log_buckling(t) - b["b_mu"]) / b["b_sd"]).unsqueeze(1))


def reconstruct(z, basis):
    """Normalised POD coefficients (N, r), on the device of the basis -> stresses (N, K, 3), cache units."""
    s = basis["s_mean"] + (z * basis["c_scale"].to(z.device)) @ basis["s_modes"]
    return s.view(z.shape[0], -1, 3)


def decode_buckling(bz, E, basis):
    """Normalised network output (N, 1) and E (N,) in GPa, same device -> buckling factor (N,)."""
    return torch.exp(bz.squeeze(1) * basis["b_sd"].to(bz.device) + basis["b_mu"].to(bz.device)) * E


# ---------------- CNN-DeepONet ----------------
def fit_stress_basis(train, n_modes, stress_scale, device, seed=0):
    """Stress POD basis of the CNN-DeepONet, fitted on the training split with the same method as
    fit_basis. Returns a dict usable by reconstruct()."""
    torch.manual_seed(seed)                                    # randomised SVD
    S = train["stress"].flatten(1).to(device)
    s_mean, s_modes = fit_pca(S, n_modes)
    c_scale = ((S - s_mean) @ s_modes.T).pow(2).mean().sqrt().cpu()
    del S
    return dict(s_mean=s_mean, s_modes=s_modes, c_scale=c_scale, stress_scale=stress_scale)


def fit_cnn_inputs(train):
    """Training statistics of the height map, the 4 scalars and the buckling factor."""
    return dict(img_mean=train["hmap"].mean(), img_std=train["hmap"].std(),
                sc_mean=train["scal"].mean(0), sc_std=train["scal"].std(0),
                b_mean=train["buck"].mean(), b_std=train["buck"].std())


def encode_cnn(t, norm, basis):
    """Split dict (loaded with hmap=True) -> standardised height map img (N, 1, 99, 99), scalars sc
    (N, 4), normalised POD coefficients coef (N, r), standardised buckling factor bz (N, 1). CPU tensors."""
    return dict(img=((t["hmap"] - norm["img_mean"]) / norm["img_std"]).unsqueeze(1),
                sc=(t["scal"] - norm["sc_mean"]) / norm["sc_std"],
                coef=project(t["stress"].flatten(1), basis["s_mean"], basis["s_modes"]) / basis["c_scale"],
                bz=((t["buck"] - norm["b_mean"]) / norm["b_std"]).unsqueeze(1))


def decode_buckling_cnn(bz, norm):
    """Output of the buckling CNN (N, 1) -> buckling factor (N,)."""
    return bz.squeeze(1) * norm["b_std"].to(bz.device) + norm["b_mean"].to(bz.device)
