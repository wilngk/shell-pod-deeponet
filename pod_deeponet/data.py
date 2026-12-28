"""Loads the caches written by preprocess.py (one file per split: training, validation, testing).

Each split is a dict of CPU tensors, for N shells and K nodes per shell:
    scal   (N, 4)     span (m), height (m), thickness (m), E (GPa)
    xs     (N, K, 3)  node positions (x/span + 0.5, y/span + 0.5, 8 z/span)
    stress (N, K, 3)  principal stresses s1, s2, s3, divided by stress_scale (Pa / 1e7)
    buck   (N,)       linear buckling factor
    hmap   (N, 99, 99) height map seen from the top (m), corners = 0; loaded only for the CNN
"""
from pathlib import Path

import torch


def load_split(cache_dir, split, n=None, hmap=False):
    """Returns (split dict, stress_scale). n: keep only the first n shells (None = all).
    hmap: also load the height maps (input of the CNN)."""
    d = torch.load(Path(cache_dir) / f"cache_{split}.pt", map_location="cpu", weights_only=False)
    t = dict(scal=d["scal"][:n].float(), xs=d["xs"][:n].float(), stress=d["stress"][:n].float(),
             buck=d["buck"].reshape(-1)[:n].float())
    if hmap:
        t["hmap"] = d["hmap"][:n].float()
    return t, float(d["stress_scale"])


def node_coords(t):
    """Physical node coordinates (m), flattened to (N, 3K): undoes the scaling of the cache."""
    sp = t["scal"][:, :1]
    xs = t["xs"]
    return torch.stack([(xs[..., 0] - 0.5) * sp, (xs[..., 1] - 0.5) * sp, xs[..., 2] * sp / 8], -1).flatten(1)
