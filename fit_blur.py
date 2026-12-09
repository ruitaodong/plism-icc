#!/usr/bin/env python3
"""
Fit a SRC -> TARGET color mapping from pre-registered patch pairs (no alignment step) and write
it as ICC profiles + .cube.

  python fit_blur.py SRC.h5 TGT.h5 --out gt450_to_p [--sigma 3] [--robust 2.5]
  # parallel extraction (8 shards), then one merge + fit:
  for i in $(seq 1 8); do python fit_blur.py SRC.h5 TGT.h5 --shard $i/8 --save-bins bins_$i.npz --no-fit & done; wait
  python fit_blur.py --from-bins bins_*.npz --out gt450_to_p --name GT450 --robust 3

Method
  1. For every patch present in both files (same name, same shape; (H, W, 3) uint8 RGB):
     blur BOTH images with the same Gaussian (--sigma px, float) in linear light, so focus
     differences between the scans matter less; take pixel pairs every --stride px.
  2. Accumulate a joint histogram of (source color, target color) pairs: --bits per channel on
     each side. Each joint bin keeps its count and the exact mean source and target colors.
     The histogram is a lossless-enough summary for refitting, including robust reweighting,
     so it can be saved (--save-bins) and refit later without the images (--from-bins).
  3. Fit affine + 3D lattice (plism_icc.fit_lut, --lut-size, --lam). Robust fitting: --iters
     rounds of Tukey reweighting on the joint bins; --robust c sets the strength:
        weight = (1 - (r / (c * s))^2)^2 for r < c * s, else 0;  s = 1.4826 * median residual
        r is the length of the RGB residual vector (not one channel) and the median is count-weighted,
        so c is not on the textbook one-dimensional scale (where 4.685 gives 95% efficiency): tune it
        on a hold-out. 4.685 is mild, 2-3 strong (PLISM-sm optimum: 1.5-2), 0 = off.
     Extreme colors that are rare in the blurred data are extrapolated by the lattice
     (affine + smoothly decaying residual).
  4. Write <out>_devicelink.icc (RGB -> RGB), <out>_input.icc (RGB -> Lab, target treated as sRGB),
     <out>.cube and <out>_lut.npy.
  --model xyz fits a linear map instead of the cube in step 3: source RGB -> XYZ by a fixed step
  (--src-icc profile, or --src-gamma curve + sRGB primaries), then one 3x3 matrix in XYZ, by least
  squares on Lab differences with the same reweighting. It writes the same files (the model sampled
  at 65^3), <out>_xyz3x3.txt and, with --src-gamma, <out>_matrix.icc (curve + matrix, no table).
  See fit_pyr.py for details.

Requires plism_icc.py next to this script; numpy, scipy, h5py.
"""
import argparse
import os
import sys
import time

import h5py
import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plism_icc as PI   # noqa: E402

FIT_BITS = 7   # source-color bins used for the lattice fit (as in plism_icc)


# ----------------------------------------------------------------------------- image side
def blur(rgb_u8, sigma):
    """Gaussian blur in linear light; returns encoded RGB float32 in [0, 1]."""
    c = rgb_u8.astype(np.float32) / 255.0
    if sigma <= 0:
        return c
    lin = PI.srgb_decode(c).astype(np.float32)
    out = np.stack([ndimage.gaussian_filter(lin[..., k], sigma, mode="reflect") for k in range(3)], -1)
    return PI.srgb_encode(out).astype(np.float32)


# ----------------------------------------------------------------------------- joint histogram
def joint_bins(x, y, bits):
    """Joint (source, target) histogram: keys, counts, sum_x, sum_y (float64)."""
    n = 1 << bits
    qx = np.clip((x * n).astype(np.int64), 0, n - 1)
    qy = np.clip((y * n).astype(np.int64), 0, n - 1)
    key = (((qx[:, 0] << bits) | qx[:, 1]) << bits | qx[:, 2]) << (3 * bits) | \
          (((qy[:, 0] << bits) | qy[:, 1]) << bits | qy[:, 2])
    u, inv = np.unique(key, return_inverse=True)
    cnt = np.bincount(inv).astype(np.float64)
    sx = np.stack([np.bincount(inv, x[:, i]) for i in range(3)], 1)
    sy = np.stack([np.bincount(inv, y[:, i]) for i in range(3)], 1)
    return u, cnt, sx, sy


def reduce_bins(parts):
    """Merge partial joint histograms (sums and counts add exactly)."""
    if len(parts) == 1:
        return parts[0]
    keys = np.concatenate([p[0] for p in parts])
    u, inv = np.unique(keys, return_inverse=True)
    cnt = np.bincount(inv, np.concatenate([p[1] for p in parts]))
    sx = np.stack([np.bincount(inv, np.concatenate([p[2][:, i] for p in parts])) for i in range(3)], 1)
    sy = np.stack([np.bincount(inv, np.concatenate([p[3][:, i] for p in parts])) for i in range(3)], 1)
    return u, cnt, sx, sy


def save_bins(path, b, meta):
    u, cnt, sx, sy = b
    np.savez_compressed(path, keys=u, counts=cnt, mean_src=(sx / cnt[:, None]).astype(np.float32),
                        mean_tgt=(sy / cnt[:, None]).astype(np.float32), **{f"meta_{k}": v for k, v in meta.items()})


def load_bins(paths):
    parts, meta = [], None
    for p in paths:
        z = np.load(p)
        m = {k[5:]: z[k].item() if z[k].ndim == 0 else z[k] for k in z.files if k.startswith("meta_")}
        if meta is None:
            meta = m
        elif any(str(meta.get(k)) != str(m.get(k)) for k in ("sigma", "stride", "bits")):
            sys.exit(f"{p}: sigma/stride/bits differ from {paths[0]}; cannot merge")
        c = z["counts"].astype(np.float64)
        parts.append((z["keys"], c, z["mean_src"].astype(np.float64) * c[:, None], z["mean_tgt"].astype(np.float64) * c[:, None]))
    return reduce_bins(parts), meta


# ----------------------------------------------------------------------------- fitting
def src_bins(x):
    """Key of the FIT_BITS source-color bin of every sample, for the lattice fit."""
    n = 1 << FIT_BITS
    q = np.clip((x * n).astype(np.int64), 0, n - 1)
    key = (q[:, 0] << (2 * FIT_BITS)) | (q[:, 1] << FIT_BITS) | q[:, 2]
    return key


def fit(xm, ym, cnt, w, lut_size, lam, key, penalty="slope", lam0=0.0):
    ww = cnt * w
    u, inv = np.unique(key, return_inverse=True)
    c = np.bincount(inv, ww)
    keep = c > 0
    sx = np.stack([np.bincount(inv, ww * xm[:, i]) for i in range(3)], 1)[keep] / c[keep, None]
    sy = np.stack([np.bincount(inv, ww * ym[:, i]) for i in range(3)], 1)[keep] / c[keep, None]
    return PI.fit_lut(sx, sy, c[keep], g=lut_size, lam=lam, penalty=penalty, lam0=lam0)


def apply_chunked(lut, x, chunk=2_000_000):
    return np.concatenate([PI.apply_lut(lut, x[i:i + chunk]) for i in range(0, len(x), chunk)])


def tukey_weights(r, cnt, c):
    """Tukey biweights for residual lengths r of bins with pair counts cnt -> (weights, scale s);
    s = 1.4826 * count-weighted median of r."""
    o = np.argsort(r); cw = np.cumsum(cnt[o]); med = r[o][np.searchsorted(cw, cw[-1] / 2)]   # count-weighted median
    s = 1.4826 * med
    uu = r / (c * s)
    return np.where(uu < 1, (1 - uu ** 2) ** 2, 0.0), s


def robust_fit_xyz(b, to_xyz, c_tukey, iters):
    """--model xyz: one 3x3 matrix in XYZ on the joint bins, with the same Tukey reweighting.
    to_xyz: the fixed step source RGB -> XYZ (plism_icc.source_to_xyz); the target is treated as sRGB.
    Residuals are Lab differences (length = dE76). Returns (M, weights, history)."""
    u, cnt, sx, sy = b
    X = np.concatenate([to_xyz(sx[i:i + 1_000_000] / cnt[i:i + 1_000_000, None]) for i in range(0, len(cnt), 1_000_000)])
    Y = PI.srgb_decode(sy / cnt[:, None]) @ PI.M_SRGB_D50.T
    lab_y = PI.xyz_to_lab(np.clip(Y, 1e-9, None))
    w = np.ones(len(cnt))
    M = PI.fit_xyz_matrix(X, Y, cnt)
    hist = []
    for it in range(iters if c_tukey > 0 else 0):
        r = np.linalg.norm(PI.xyz_to_lab(np.clip(X @ M.T, 1e-9, None)) - lab_y, axis=1)
        w, s = tukey_weights(r, cnt, c_tukey)
        M = PI.fit_xyz_matrix(X, Y, cnt * w)
        hist.append((s, float((cnt * (w == 0)).sum() / cnt.sum()), float((cnt * w).sum() / cnt.sum())))
        print(f"  robust round {it + 1}: scale {s:.2f} dE76, rejected {100 * hist[-1][1]:.1f}% of pairs, "
              f"mean weight {hist[-1][2]:.2f}", flush=True)
    return M, w, hist


def robust_fit(b, lut_size, lam, c_tukey, iters, penalty="slope", lam0=0.0):
    u, cnt, sx, sy = b
    xm, ym = sx / cnt[:, None], sy / cnt[:, None]
    key = src_bins(xm)
    w = np.ones(len(cnt))
    lut = fit(xm, ym, cnt, w, lut_size, lam, key, penalty, lam0)
    hist = []
    for it in range(iters if c_tukey > 0 else 0):
        r = np.linalg.norm(apply_chunked(lut, xm) - ym, axis=1)
        w, s = tukey_weights(r, cnt, c_tukey)
        lut = fit(xm, ym, cnt, w, lut_size, lam, key, penalty, lam0)
        hist.append((s * 255, float((cnt * (w == 0)).sum() / cnt.sum()), float((cnt * w).sum() / cnt.sum())))
        print(f"  robust round {it + 1}: scale {s * 255:.2f} levels, rejected {100 * hist[-1][1]:.1f}% of pairs, "
              f"mean weight {hist[-1][2]:.2f}", flush=True)
    return lut, w, hist


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", nargs="?"); ap.add_argument("tgt", nargs="?")
    ap.add_argument("--out", help="output prefix: <out>_devicelink.icc, <out>_input.icc, <out>.cube, <out>_lut.npy")
    ap.add_argument("--name", default="SRC", help="source device name used in the ICC descriptions")
    PI.add_profile_args(ap)
    PI.add_model_args(ap)
    ap.add_argument("--sigma", type=float, default=3.0, help="common Gaussian blur, px (float; 0 = none)")
    ap.add_argument("--stride", type=int, default=0, help="pair sampling step, px (default: round(sigma), >= 1)")
    ap.add_argument("--bits", type=int, default=7, help="joint-histogram bits per channel per side (default 7; 6 = smaller file, ~0.3 level mean LUT difference)")
    ap.add_argument("--robust", type=float, default=2.5, help="Tukey constant c (lower = stronger; 4.685 standard; 0 = off)")
    ap.add_argument("--iters", type=int, default=4, help="robust reweighting rounds")
    ap.add_argument("--lam", type=float, default=3e-4, help="lattice smoothness")
    ap.add_argument("--lut-size", type=int, default=None, help="lattice nodes per axis (default 33; 65 for --model xyz)")
    ap.add_argument("--penalty", choices=["slope", "curvature"], default="slope", help="lattice penalty (see plism_icc.fit_lut)")
    ap.add_argument("--lam0", type=float, default=0.0, help="ridge toward the affine base (needed for --penalty curvature, e.g. 1e-4)")
    ap.add_argument("--save-bins", help="write the joint histogram to this .npz")
    ap.add_argument("--from-bins", nargs="+", help="skip images; merge these .npz histograms and fit")
    ap.add_argument("--shard", default="1/1", help="i/n: process every n-th patch starting at i (parallel extraction)")
    ap.add_argument("--no-fit", action="store_true", help="only build (and save) the histogram")
    args = ap.parse_args()

    t0 = time.time()
    if args.from_bins:
        b, meta = load_bins(args.from_bins)
        print(f"loaded {len(args.from_bins)} histogram file(s): {len(b[0])} joint bins, {b[1].sum():.0f} pairs "
              f"(sigma {meta.get('sigma')}, stride {meta.get('stride')}, bits {meta.get('bits')})", flush=True)
    else:
        if not (args.src and args.tgt):
            ap.error("give SRC.h5 and TGT.h5, or --from-bins")
        stride = args.stride or max(1, int(round(args.sigma)))
        i, n = (int(v) for v in args.shard.split("/"))
        parts, done = [], 0
        with h5py.File(args.src, "r") as fs, h5py.File(args.tgt, "r") as ft:
            ids = sorted(PI.patch_ids(fs) & PI.patch_ids(ft), key=PI.patch_sort_key)[i - 1::n]
            for k, pid in enumerate(ids, 1):
                a, t = fs[pid][()], ft[pid][()]
                if a.shape != t.shape:
                    print(f"skip {pid}: shapes {a.shape} vs {t.shape}", file=sys.stderr); continue
                x = blur(a, args.sigma)[::stride, ::stride].reshape(-1, 3)
                y = blur(t, args.sigma)[::stride, ::stride].reshape(-1, 3)
                parts.append(joint_bins(x, y, args.bits)); done += 1
                if len(parts) >= 64:
                    parts = [reduce_bins(parts)]
                if k % 50 == 0 or k == len(ids):
                    print(f"  {k}/{len(ids)} patches ({k / (time.time() - t0):.1f}/s)", flush=True)
        if not parts:
            sys.exit("no patch pairs with matching names and shapes in the two files")
        b = reduce_bins(parts)
        meta = dict(sigma=args.sigma, stride=stride, bits=args.bits, src=os.path.basename(args.src),
                    tgt=os.path.basename(args.tgt), patches=done, shard=args.shard)
        print(f"{done} patch pairs -> {len(b[0])} joint bins, {b[1].sum():.0f} pairs", flush=True)
        if args.save_bins:
            save_bins(args.save_bins, b, meta)
            print(f"saved {args.save_bins} ({os.path.getsize(args.save_bins) / 1e6:.1f} MB)")
    if args.no_fit:
        return
    if not args.out:
        ap.error("--out is required for fitting")

    args.lut_size = args.lut_size or (65 if args.model == "xyz" else 33)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    title = f"{args.name} to target (sigma {meta.get('sigma')})"
    if args.model == "xyz":
        to_xyz = PI.source_to_xyz(args.src_gamma, args.src_icc)
        M, w, hist = robust_fit_xyz(b, to_xyz, args.robust, args.iters)
        print("M (XYZ_target = M @ XYZ_source) =\n" + "\n".join("  " + " ".join(f"{v: .5f}" for v in row) for row in M))
        files = PI.write_xyz_outputs(args.out, M, args, PI.xyz_map_lut(M, to_xyz, args.lut_size), args.name, title,
                                     args.target_name, args.copyright)
    else:
        lut, w, hist = robust_fit(b, args.lut_size, args.lam, args.robust, args.iters, args.penalty, args.lam0)
        PI.write_profiles(args.out, lut, args.name, title, args.target_name, args.copyright)
        files = [args.out + e for e in ("_devicelink.icc", "_input.icc", ".cube", "_lut.npy")]
    print(f"wrote {', '.join(files)}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
