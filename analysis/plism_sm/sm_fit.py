#!/usr/bin/env python3
"""Fit and evaluate one (c, lambda) setting of the 33^3 LUT on the PLISM-sm pairs from sm_prep_chunk.py.

usage: python sm_fit.py C LAM
  C    Tukey constant of the robust fit (0 = no robust weighting; negative = no mapping, raw GT450 vs P)
  LAM  lattice smoothness

Run in the folder with sm_pairs_*.pkl. 15% of the groups of every stain are held out (seed 0).
Writes sm_bins.npz (joint histogram of the training groups; built once and reused),
sm_lut_c<C>_lam<LAM>.npy and sm_res_c<C>_lam<LAM>.json: hold-out metrics (region dE00 of 64 px regions
and its 95th percentile, contrast, darkest / brightest 1% L* difference), region dE00 per held-out group,
and the list of held-out groups. profiles/plism_sm_lut/tuning_holdout15.csv collects these results.
Requires numpy, scipy, scikit-image; plism_icc.py and fit_blur.py from the repository root.
"""
import glob
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import fit_blur as FB    # noqa: E402
import plism_icc as P    # noqa: E402

REGION = 8               # 8 x 8 block means of 8 px -> 64 px regions
BINS = "sm_bins.npz"


def load_groups():
    groups = []
    for f in sorted(glob.glob("sm_pairs_*.pkl")):
        with open(f, "rb") as fh:
            groups += pickle.load(fh)
    return groups


def split(groups):
    """15% of every stain's groups held out, seed 0."""
    rng = np.random.default_rng(0)
    test = set()
    for st in sorted({g["stain"] for g in groups}):
        idx = [i for i, g in enumerate(groups) if g["stain"] == st]
        test |= set(rng.choice(idx, int(round(0.15 * len(idx))), replace=False).tolist())
    return [g for i, g in enumerate(groups) if i not in test], [g for i, g in enumerate(groups) if i in test]


def training_bins(train, held):
    if not os.path.exists(BINS):
        parts = []
        for k in range(0, len(train), 400):
            x = np.concatenate([g["X"].reshape(-1, 3) for g in train[k:k + 400]]).astype(np.float64) / 65535
            y = np.concatenate([g["Y"].reshape(-1, 3) for g in train[k:k + 400]]).astype(np.float64) / 65535
            parts.append(FB.joint_bins(x, y, 7))
        u, cnt, sx, sy = FB.reduce_bins(parts)
        np.savez(BINS, u=u, cnt=cnt, sx=sx, sy=sy)
        print(f"train {len(train)} groups, test {len(held)} groups ({len({g['tissue'] for g in held})} tissues); "
              f"{len(u):,} joint bins", flush=True)
    z = np.load(BINS)
    return z["u"], z["cnt"], z["sx"], z["sy"]


def evaluate(lut, groups):
    """Hold-out metrics of a LUT (None = no mapping) and the mean region dE00 of every group."""
    R = REGION
    reg_m, reg_t, contrast, L_m, L_t = [], [], [], [], []
    for g in groups:
        x = g["X"].astype(np.float64) / 65535
        y = g["Y"].astype(np.float64) / 65535
        h, w = x.shape[:2]
        m = x.reshape(-1, 3) if lut is None else P.apply_lut(lut, x.reshape(-1, 3))
        m = m.reshape(x.shape)
        regions = lambda a: P.srgb_encode(P.srgb_decode(a).reshape(h // R, R, w // R, R, 3).mean((1, 3))).reshape(-1, 3)
        reg_m.append(regions(m)); reg_t.append(regions(y))
        lm, lt = P.srgb_to_lab_d50(m)[..., 0], P.srgb_to_lab_d50(y)[..., 0]
        sm = lm.reshape(h // R, R, w // R, R).std((1, 3)).ravel()
        st = lt.reshape(h // R, R, w // R, R).std((1, 3)).ravel()
        ok = st > 2
        contrast.append(sm[ok] / st[ok]); L_m.append(lm.ravel()); L_t.append(lt.ravel())
    de = P.delta_e00(np.concatenate(reg_m), np.concatenate(reg_t))
    L_m, L_t = np.concatenate(L_m), np.concatenate(L_t)
    per_group = np.split(de, np.cumsum([len(r) for r in reg_m])[:-1])
    res = dict(region_dE00=float(de.mean()), p95=float(np.percentile(de, 95)),
               contrast=float(np.median(np.concatenate(contrast))),
               dark1=float(np.percentile(L_m, 1) - np.percentile(L_t, 1)),
               bright99=float(np.percentile(L_m, 99) - np.percentile(L_t, 99)))
    return res, [float(s.mean()) for s in per_group]


def main():
    c, lam = float(sys.argv[1]), float(sys.argv[2])
    train, held = split(load_groups())
    bins = training_bins(train, held)
    t0 = time.time()
    if c < 0:
        res, per_group = evaluate(None, held)
        rejected = 0.0
    else:
        lut, _, hist = FB.robust_fit(bins, 33, lam, c, 4)
        rejected = hist[-1][1] if hist else 0.0
        res, per_group = evaluate(lut, held)
        np.save(f"sm_lut_c{c:g}_lam{lam:g}.npy", lut)
    res.update(c=c, lam=lam, rejected=rejected, secs=round(time.time() - t0))
    with open(f"sm_res_c{c:g}_lam{lam:g}.json", "w") as f:
        json.dump(dict(res=res, per_group=per_group, groups=[(g["stain"], g["tissue"], g["coord"]) for g in held]), f)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
