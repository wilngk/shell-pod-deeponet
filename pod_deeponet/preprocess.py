"""Step 1, run once: reads the raw files of ConcreteShellFEA (PerfectShell_LinearFEA) and keeps
K nodes per shell, the same node indices for all shells (the mesh topology is identical).
It checks that the coordinates, stresses and parameters of each row belong to the same shell
(order check against the scalars csv) before saving cache_<split>.pt in out_dir.

Per shell it stores:
  xs     (K,3) = (x/span + 0.5, y/span + 0.5, 8 z/span)     node positions (shape input)
  stress (K,3) = (s1, s2, s3) / 1e7                          principal stresses (Pa -> scaled)
  scal   (4,)  = span, height, thickness (m), E (GPa)
  buck   scalar buckling factor
  hmap   (99,99) mid-surface height (m)                      stored, not used by the model

Example:
  preprocess_cache("C:/data/PerfectShell_LinearFEA", "cache")                       # all shells
  preprocess_cache(root, "cache_test", limit=300, splits=("training", "validation"))   # quick test
"""
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

STRESS_SCALE = 1e7
SPLITS = ("training", "validation", "testing")


def get_dataset(h, label):
    """2-D array of an h5 file: key 'data' normally, otherwise the only 2-D dataset found."""
    if "data" in h and isinstance(h["data"], h5py.Dataset):
        return h["data"]
    found = []
    h.visititems(lambda n, o: found.append((n, o.shape)) if isinstance(o, h5py.Dataset) else None)
    twod = [(n, sh) for n, sh in found if len(sh) == 2]
    if len(twod) == 1:
        print(f"  [{label}] key 'data' absent -> using '{twod[0][0]}' {twod[0][1]}", flush=True)
        return h[twod[0][0]]
    raise KeyError(f"{label}: no 'data' array. Datasets found in this file: {found}")


def preprocess_cache(root, out_dir="cache", k=8192, splits=SPLITS, limit=None, chunk=10):
    """root: the PerfectShell_LinearFEA folder (with images/ and tabular/).
    k: nodes kept per shell (of 134,724). splits: which splits to process.
    limit: keep only the first `limit` shells of each split (None = all).
    chunk: rows read at a time (memory only).
    The kept nodes are drawn with a fixed seed, so they are the same from one call to another
    as long as k does not change. Use another out_dir for a limited run: the file names are fixed."""
    root, out = Path(root), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tab = root / "tabular"
    rng = np.random.default_rng(0)
    idx_nodes, cut = None, None

    for split in splits:
        t0 = time.time()
        img = root / "images" / "input" / split
        df = pd.read_csv(img / f"{split}_scalars.csv", header=None)
        names = df[0].astype(str).tolist()
        scal = df[[1, 2, 3, 4]].to_numpy(np.float32)            # span, height, thick, E(GPa)
        buck = np.loadtxt(tab / "output" / split / "buckling_output" / f"buckling_{split}.csv",
                          delimiter=",").astype(np.float32)
        n = len(names) if limit is None else min(limit, len(names))
        assert len(buck) >= n, "buckling file shorter than the scalars csv"

        pts_dir = tab / "input" / split / "raw_input"
        str_dir = tab / "output" / split / "raw_output"
        n_files = len(list(pts_dir.glob("pts_*.h5")))
        xs = stress = None
        g = 0
        for fi in range(n_files):
            if g >= n:
                break
            with h5py.File(pts_dir / f"pts_{fi}.h5", "r") as hp, \
                    h5py.File(str_dir / f"s_GQ_{fi}.h5", "r") as hs:
                dp = get_dataset(hp, str(pts_dir / f"pts_{fi}.h5"))
                ds = get_dataset(hs, str(str_dir / f"s_GQ_{fi}.h5"))
                rows = dp.shape[0]
                for r0 in range(0, rows, chunk):
                    r1 = min(rows, r0 + chunk, r0 + (n - g))
                    if r1 <= r0:
                        break
                    head = np.asarray(dp[r0:r1, :3], dtype=np.float32)
                    if not np.allclose(head, scal[g:g + (r1 - r0), :3], rtol=1e-3):
                        raise ValueError(f"[{split}] file pts_{fi}.h5 rows {r0}:{r1} do not match the "
                                         f"scalars csv (span, height, thickness): order mismatch?")
                    P = np.asarray(dp[r0:r1, 4:], dtype=np.float32)       # (c, 3N) interleaved
                    S = np.asarray(ds[r0:r1, 4:-1], dtype=np.float32)     # (c, 3N) blocks
                    c, m = P.shape
                    N = m // 3
                    assert m == 3 * N and S.shape[1] == 3 * N, "pts / stress length mismatch"
                    if idx_nodes is None:
                        idx_nodes = np.sort(rng.choice(N, k, replace=False))
                        P0 = P[0].reshape(N, 3)
                        u, v = P0[:, 0] / scal[g, 0] + 0.5, P0[:, 1] / scal[g, 0] + 0.5
                        cut = float(max(min((u + v).min(), (1 - u + v).min(),
                                            (u + 1 - v).min(), (1 - u + 1 - v).min()), 0.0))
                        print(f"N nodes per shell = {N}, keeping K = {k}, cut corner ~ {cut:.4f}")
                    if xs is None:
                        xs = np.empty((n, k, 3), np.float32)
                        stress = np.empty((n, k, 3), np.float32)
                    P3 = P.reshape(c, N, 3)[:, idx_nodes, :]
                    S3 = S.reshape(c, 3, N)[:, :, idx_nodes].transpose(0, 2, 1)
                    sp = scal[g:g + c, 0][:, None]
                    xs[g:g + c, :, 0] = P3[..., 0] / sp + 0.5
                    xs[g:g + c, :, 1] = P3[..., 1] / sp + 0.5
                    xs[g:g + c, :, 2] = 8.0 * P3[..., 2] / sp
                    stress[g:g + c] = S3 / STRESS_SCALE
                    prev, g = g, g + c
                    if g // 200 != prev // 200 or g == n:
                        el = time.time() - t0
                        print(f"[{split}] {g}/{n} shells | {el/60:.1f} min | "
                              f"ETA {el / g * (n - g) / 60:.1f} min", flush=True)
        assert g == n, f"read {g} shells but expected {n}"

        hmap = np.empty((n, 99, 99), np.float32)
        for i in range(n):
            with h5py.File(img / "height_map_99x99" / f"{names[i]}.h5", "r") as h:
                hmap[i] = h["image_data"][()]

        torch.save(dict(xs=torch.from_numpy(xs), stress=torch.from_numpy(stress),
                        scal=torch.from_numpy(scal[:n]), buck=torch.from_numpy(buck[:n]),
                        hmap=torch.from_numpy(hmap), names=names[:n],
                        idx_nodes=torch.from_numpy(idx_nodes), cut=cut,
                        stress_scale=STRESS_SCALE, k=k),
                   out / f"cache_{split}.pt")
        print(f"[{split}] saved {out / f'cache_{split}.pt'} ({n} shells, {(time.time()-t0)/60:.1f} min)")

