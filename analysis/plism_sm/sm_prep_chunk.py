#!/usr/bin/env python3
"""Prepare PLISM-sm GT450 / P pairs for sm_fit.py, one chunk of groups per call (run the chunks in parallel).

usage: python sm_prep_chunk.py LO HI      # groups LO .. HI-1 of the GT450 rows of PLISM_sm_en.csv

Run in a folder that holds PLISM_sm_en.csv and psm/<stain>/<device>/<coordinate>.png (PLISM-sm, from the PLISM dataset).
Per group: integer shift by phase correlation on L* (kept as stored when above 24 px), crop to the overlap,
8 x 8 block means in linear light, stored sRGB-encoded as uint16.
Writes sm_pairs_<LO>.pkl: a list of dicts with stain, tissue, coord, dy, dx, r (L* correlation after the
shift), X (GT450) and Y (P), each (h / 8, w / 8, 3) uint16.
Requires numpy, pandas, pillow, scikit-image; align_score.py and plism_icc.py from the repository root.
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image
from skimage.registration import phase_cross_correlation

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import align_score as AS                               # noqa: E402
from plism_icc import srgb_decode, srgb_encode         # noqa: E402

BLOCK = 8
MAX_SHIFT = 24


def block_means_u16(img, h, w):
    lin = srgb_decode(img / 255.0).reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK, 3).mean((1, 3))
    return np.round(srgb_encode(lin) * 65535).astype(np.uint16)


def main():
    lo, hi = int(sys.argv[1]), int(sys.argv[2])
    df = pd.read_csv("PLISM_sm_en.csv")
    groups = df[df.device == "GT450"][["stain", "coordinate", "tissue_type"]].reset_index(drop=True)
    out, t0 = [], time.time()
    for _, r in groups.iloc[lo:hi].iterrows():
        a = np.asarray(Image.open(f"psm/{r.stain}/GT450/{r.coordinate}.png").convert("RGB"))
        b = np.asarray(Image.open(f"psm/{r.stain}/P/{r.coordinate}.png").convert("RGB"))
        (dy, dx), _, _ = phase_cross_correlation(AS.lightness(a), AS.lightness(b), upsample_factor=1, normalization=None)
        dy, dx = int(dy), int(dx)
        if max(abs(dy), abs(dx)) > MAX_SHIFT:          # implausible -> keep as stored
            dy = dx = 0
        A = a[max(dy, 0):512 + min(dy, 0), max(dx, 0):512 + min(dx, 0)]
        B = b[max(-dy, 0):512 + min(-dy, 0), max(-dx, 0):512 + min(-dx, 0)]
        h, w = (A.shape[0] // 64) * 64, (A.shape[1] // 64) * 64
        A, B = A[:h, :w], B[:h, :w]
        out.append(dict(stain=r.stain, tissue=r.tissue_type, coord=r.coordinate, dy=dy, dx=dx,
                        r=AS.pearson(AS.lightness(A), AS.lightness(B)),
                        X=block_means_u16(A, h, w), Y=block_means_u16(B, h, w)))
    with open(f"sm_pairs_{lo:05d}.pkl", "wb") as f:
        pickle.dump(out, f)
    print("done", lo, hi, len(out), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
