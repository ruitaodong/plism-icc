#!/usr/bin/env python3
"""Fit the PLISM-sm GT450 -> P bridge as one 3x3 matrix in CIE XYZ, and write it as ICC profiles.

    GT450 RGB --[Segue_v2: GT450 embedded ICC]--> XYZ --[M, 3x3]--> XYZ <--[sRGB decode + matrix]-- P RGB

Both sides are converted with fixed, known steps; only M is fitted, by least squares on Lab differences
with a soft-L1 loss. Results are reported as CIEDE2000 of 64 px region means.
PLISM's GT450 PNGs are raw slide pixels (gamma-2.2 encoded, Segue_v2 not applied); PLISM's P PNGs
are the stored UFS sRGB pixels.

Inputs
  --root      folder with <STAIN>/GT450/<coord>.png and <STAIN>/P/<coord>.png (PLISM-sm, from the PLISM dataset)
  --manifest  lists/plism_sm/gt450_p_all_4454groups_manifest.csv
  --segue     the Segue_v2 profile, extracted from a PLISM GT450 slide:
              exiftool -icc_profile -b HRH_GT450.svs > GT450_v2.icc
Outputs (prefix --out)
  <out>.txt                 the matrix
  <out>_metrics.csv         hold-out (random 15% by stain) and leave-one-stain-out region dE00
  <out>_input.icc           ICC v4.3 input profile RGB -> XYZ (Segue_v2 + M), 65^3   [--write-icc]
  <out>_devicelink.icc      ICC v4.3 device link RGB -> sRGB, 65^3                    [--write-icc]

Example
  python sm_xyz_fit.py --root PLISM_sm --manifest gt450_p_all_4454groups_manifest.csv \\
                       --segue GT450_v2.icc --out plism_gt450_to_p_xyz3x3 --write-icc

Profiles from a matrix that is already fitted (no images needed), e.g. the published one:
  python sm_xyz_fit.py --from-matrix profiles/plism_sm_xyz/plism_gt450_to_p_xyz3x3.txt \\
                       --segue GT450_v2.icc --out profiles/plism_sm_xyz/plism_gt450_to_p_xyz3x3

Pairs: integer shift by phase correlation (ignored above 24 px), then 32 px block means in linear light
(XYZ) on both sides; groups with a lightness correlation below --min-corr (0.6) are left out.
Requires numpy, scipy, scikit-image, pandas, pillow; plism_icc.py and wsi_xyz.py from the repository root.
"""
import argparse
import csv
import datetime
import hashlib
import os
import struct
import sys

import numpy as np
import pandas as pd
from PIL import Image
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares
from skimage.color import deltaE_ciede2000

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from plism_icc import M_SRGB_D50, srgb_decode, srgb_encode, xyz_to_lab   # noqa: E402
from wsi_xyz import ICCLut16                                             # noqa: E402

D50 = np.array([0.9642, 1.0, 0.82491])            # ICC profile illuminant as stored (s15Fixed16)
V8 = np.arange(256) / 255.0
SRGB_DEC = srgb_decode(V8)


# ---------- colour utilities ----------
def segue_table(path):
    """The Segue profile (A2B1) evaluated for all 256^3 8-bit RGB values -> float32 (256, 256, 256, 3) XYZ."""
    segue = ICCLut16(path)
    gg, bb = np.meshgrid(V8, V8, indexing="ij")
    table = np.empty((256, 256, 256, 3), np.float32)
    for r in range(256):
        table[r] = segue(np.c_[np.full(gg.size, V8[r]), gg.ravel(), bb.ravel()]).reshape(256, 256, 3)
    return table


def lab(xyz):
    return xyz_to_lab(np.clip(xyz, 1e-9, None), D50)


# ---------- pairs ----------
def shift(a, b):
    """Integer (dy, dx) by phase correlation: a[y, x] matches b[y - dy, x - dx]."""
    A, B = np.fft.fft2(a - a.mean()), np.fft.fft2(b - b.mean())
    R = A * np.conj(B)
    R /= np.abs(R) + 1e-9
    r = np.abs(np.fft.ifft2(R))
    i = np.unravel_index(r.argmax(), r.shape)
    return [int(x if x < n // 2 else x - n) for x, n in zip(i, r.shape)]


def blocks(x, k):
    """Means over k x k pixel blocks."""
    h, w = x.shape[0] // k * k, x.shape[1] // k * k
    return x[:h, :w].reshape(h // k, k, w // k, k, -1).mean((1, 3))


def prepare(root, manifest, segue_xyz, limit=None, maxshift=24):
    """One dict per group: stain, coordinate, lightness correlation r, and 32 px block means in XYZ for
    GT450 (through the Segue table) and P (sRGB definition), after the integer shift."""
    df = pd.read_csv(manifest)
    df = df[df.device == "GT450"].reset_index(drop=True)
    if limit:
        df = df.sample(limit, random_state=0).reset_index(drop=True)
    out = []
    for row in df.itertuples():
        a = np.asarray(Image.open(f"{root}/{row.stain}/GT450/{row.coordinate}.png").convert("RGB"))
        b = np.asarray(Image.open(f"{root}/{row.stain}/P/{row.coordinate}.png").convert("RGB"))
        dy, dx = shift(a.mean(-1), b.mean(-1))
        if max(abs(dy), abs(dx)) > maxshift:
            dy = dx = 0
        A = a[max(dy, 0):a.shape[0] + min(dy, 0), max(dx, 0):a.shape[1] + min(dx, 0)]
        B = b[max(-dy, 0):b.shape[0] + min(-dy, 0), max(-dx, 0):b.shape[1] + min(-dx, 0)]
        h, w = A.shape[0] // 64 * 64, A.shape[1] // 64 * 64
        A, B = A[:h, :w], B[:h, :w]
        corr = np.corrcoef(A.mean(-1).ravel(), B.mean(-1).ravel())[0, 1]
        out.append(dict(stain=row.stain, coord=row.coordinate, r=corr,
                        g=blocks(segue_xyz[A[..., 0], A[..., 1], A[..., 2]], 32).reshape(-1, 3),
                        p=blocks(SRGB_DEC[B] @ M_SRGB_D50.T, 32).reshape(-1, 3)))
    return out


# ---------- fit / evaluate ----------
def fit_M(groups, n=150000, seed=0):
    """3x3 matrix in column form (XYZ_P = M @ XYZ_GT450): soft-L1 least squares on Lab differences."""
    X = np.vstack([g["g"] for g in groups])
    Y = np.vstack([g["p"] for g in groups])
    j = np.random.default_rng(seed).choice(len(X), min(n, len(X)), replace=False)
    X, Y = X[j], Y[j]
    q0 = np.linalg.lstsq(X, Y, rcond=None)[0]
    lab_y = lab(Y)
    q = least_squares(lambda q: (lab(X @ q.reshape(3, 3)) - lab_y).ravel(), q0.ravel(), loss="soft_l1", f_scale=3).x
    return q.reshape(3, 3).T


def region_de(groups, M=None):
    """Mean CIEDE2000 per group between 64 px region means (2 x 2 of the 32 px blocks); M=None: no matrix."""
    M = np.eye(3) if M is None else M

    def regions(x):
        s = int(np.sqrt(len(x)))
        x = x.reshape(s, -1, 3)
        h, w = x.shape[0] // 2 * 2, x.shape[1] // 2 * 2
        return x[:h, :w].reshape(h // 2, 2, w // 2, 2, 3).mean((1, 3)).reshape(-1, 3)

    return np.array([deltaE_ciede2000(lab(regions(g["g"]) @ M.T), lab(regions(g["p"]))).mean() for g in groups])


# ---------- ICC v4.3 writers ----------
def _s15(x):
    return struct.pack(">i", int(round(x * 65536)))


def _mluc(text):
    u = text.encode("utf-16-be")
    return b"mluc\0\0\0\0" + struct.pack(">II", 1, 12) + b"enUS" + struct.pack(">II", len(u), 28) + u


def _write(path, cls, pcs, tags, attr=0):
    """tags: list of (signature, bytes), or (signature, other signature) to share that tag's data."""
    off, table, data, seen = 128 + 4 + 12 * len(tags), b"", b"", {}
    for sig, b in tags:
        if isinstance(b, str):
            table += sig.encode() + struct.pack(">II", *seen[b])
            continue
        o = off + len(data)
        seen[sig] = (o, len(b))
        table += sig.encode() + struct.pack(">II", o, len(b))
        data += b + b"\0" * (-len(b) % 4)
    body = struct.pack(">I", len(tags)) + table + data
    t = datetime.datetime.now(datetime.timezone.utc)
    h = struct.pack(">I", 128 + len(body)) + b"\0" * 4 + struct.pack(">I", 0x04300000) + cls + b"RGB " + pcs
    h += struct.pack(">6H", t.year, t.month, t.day, t.hour, t.minute, t.second) + b"acsp" + b"\0" * 16 + struct.pack(">Q", attr)
    h += struct.pack(">I", 1) + b"".join(_s15(c) for c in D50) + b"\0" * 48
    profile = bytearray(h + body)
    z = bytearray(profile)                      # profile ID: MD5 with flags, intent and ID zeroed
    z[44:48] = z[64:68] = b"\0" * 4
    z[84:100] = b"\0" * 16
    profile[84:100] = hashlib.md5(z).digest()
    with open(path, "wb") as f:
        f.write(profile)


def write_icc(prefix, M, segue_path, N=65):
    f = RegularGridInterpolator((V8, V8, V8), segue_table(segue_path))
    g = np.linspace(0, 1, N)
    grid = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    xyz = np.clip(f(grid) @ M.T, 0, None)
    srgb = srgb_encode(xyz @ np.linalg.inv(M_SRGB_D50).T)
    ident = struct.pack(">6H", 0, 65535, 0, 65535, 0, 65535)                   # three 2-entry identity curves
    head = b"mft2\0\0\0\0" + bytes([3, 3, N, 0]) + b"".join(_s15(x) for x in np.eye(3).ravel()) + struct.pack(">HH", 2, 2) + ident
    cprt = _mluc("Derived from PLISM (CC BY 4.0, Ochi et al. 2024); research use only")
    a2b = head + np.round(np.clip(xyz * 32768, 0, 65535)).astype(">u2").tobytes() + ident     # lut16 XYZ: 1.0 = 0x8000
    _write(prefix + "_input.icc", b"scnr", b"XYZ ", [
        ("desc", _mluc("PLISM-sm GT450 (gamma 2.2) -> P look: Segue_v2 + XYZ 3x3")), ("cprt", cprt),
        ("wtpt", b"XYZ \0\0\0\0" + b"".join(_s15(c) for c in D50)), ("A2B0", a2b), ("A2B1", "A2B0")], attr=1)
    link = head + np.round(srgb * 65535).astype(">u2").tobytes() + ident
    _write(prefix + "_devicelink.icc", b"link", b"RGB ", [
        ("desc", _mluc("PLISM-sm GT450 -> P device link: Segue_v2 + XYZ 3x3 + sRGB")), ("cprt", cprt),
        ("A2B0", link), ("pseq", b"pseq\0\0\0\0" + struct.pack(">I", 0))])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="folder with <STAIN>/<DEVICE>/<coord>.png")
    ap.add_argument("--manifest", help="CSV with columns stain, device, coordinate")
    ap.add_argument("--from-matrix", metavar="TXT", help="skip the fit: write the ICC profiles for this 3x3 matrix (column form)")
    ap.add_argument("--segue", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-corr", type=float, default=0.6, help="leave out groups with a lower lightness correlation")
    ap.add_argument("--limit", type=int, help="use a random subset of N groups (testing)")
    ap.add_argument("--write-icc", action="store_true")
    a = ap.parse_args()

    if a.from_matrix:
        write_icc(a.out, np.loadtxt(a.from_matrix).reshape(3, 3), a.segue)
        print(f"wrote {a.out}_input.icc and {a.out}_devicelink.icc")
        return
    if not (a.root and a.manifest):
        ap.error("--root and --manifest are required for fitting")
    groups = [g for g in prepare(a.root, a.manifest, segue_table(a.segue), a.limit) if g["r"] >= a.min_corr]
    stains = np.array([g["stain"] for g in groups])
    rng = np.random.default_rng(0)
    test = set()
    for s in sorted(set(stains)):
        idx = np.where(stains == s)[0]
        test |= set(rng.choice(idx, int(round(0.15 * len(idx))), replace=False))
    train = [g for i, g in enumerate(groups) if i not in test]
    held = [g for i, g in enumerate(groups) if i in test]
    rows = [("vendor_profile_only", "all", len(held), region_de(held).mean()),
            ("holdout15", "all", len(held), region_de(held, fit_M(train)).mean())]
    if len(set(stains)) > 1:
        for s in sorted(set(stains)):
            rows.append(("leave_one_stain_out", s, int((stains == s).sum()),
                         region_de([g for g in groups if g["stain"] == s], fit_M([g for g in groups if g["stain"] != s])).mean()))
    M = fit_M(groups)
    with open(a.out + "_metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test", "stain", "n_groups", "region_dE00"])
        w.writerows(rows)
    with open(a.out + ".txt", "w") as f:
        f.write(f"# XYZ_P = M @ XYZ_GT450(Segue_v2), D50, white Y = 1; {len(groups)} groups (corr >= {a.min_corr})\n")
        f.write("\n".join(" ".join(f"{v: .5f}" for v in r) for r in M) + "\n")
    for r in rows:
        print(*r)
    print("M =\n", M.round(5))
    if a.write_icc:
        write_icc(a.out, M, a.segue)


if __name__ == "__main__":
    main()
