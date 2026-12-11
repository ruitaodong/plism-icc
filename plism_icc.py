"""
Shared library of the repository.

  patch_ids, patch_sort_key        patch datasets of an HDF5 file and their order
  merge_bins                       reduce partial color-bin sums (keys, counts, sum_x, sum_y)
  fit_lut, apply_lut               weighted affine map plus a 3D lattice (default 33^3) on its residual,
                                   with a smoothness penalty; where there is no data the lattice falls
                                   back smoothly to the affine map
  source_to_xyz, fit_xyz_matrix,   the alternative model: a fixed step source RGB -> XYZ, then one fitted
  xyz_map_lut                      3x3 matrix in XYZ; sampled to a LUT for the common outputs
  ICCLut16                         reader for an RGB -> XYZ lut16 input profile (GT450 Segue_v2)
  srgb_decode, srgb_encode, xyz_to_lab, srgb_to_lab_d50, delta_e00
  write_devicelink                 ICC v2.4 device link, RGB(source) -> RGB(target), A2B0 lut16
  write_input_profile              ICC v2.4 input profile, RGB(source) -> Lab, built so that converting to
                                   sRGB reproduces the target (target treated as sRGB)
  write_cube, write_profiles       the same LUT as .cube; all outputs of one fit
  write_matrix_profile             ICC v2.4 matrix/TRC input profile: decoding curve + 3x3, no table
  build_icc, tag_*                 ICC building blocks for the other profile writers

Requires numpy and scipy; scikit-image for delta_e00, h5py for patch_ids.
"""
import datetime
import os
import struct

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.interpolate import RegularGridInterpolator


# ----------------------------------------------------------------------------
# Patches in HDF5 files
# ----------------------------------------------------------------------------
def patch_ids(h5):
    """Names of the (H, W, 3) image datasets at the top level of an open HDF5 file."""
    import h5py
    return {k for k, v in h5.items() if isinstance(v, h5py.Dataset) and v.ndim == 3 and v.shape[-1] == 3}


def patch_sort_key(k):
    """Numeric order for "0", "1", ... and tile_<level>_<x>_<y> names; other names sort last, by name."""
    if k.isdigit():
        return (0, (int(k),), "")
    parts = k.split("_")[1:]
    if parts and all(p.isdigit() for p in parts):
        return (1, tuple(int(p) for p in parts), "")
    return (2, (), k)


# ----------------------------------------------------------------------------
# Color bins
# ----------------------------------------------------------------------------
def merge_bins(parts):
    """Reduce a list of (keys, counts, sum_x, sum_y) bin sums into (mean_x, mean_y, counts)."""
    keys = np.concatenate([p[0] for p in parts])
    u, inv = np.unique(keys, return_inverse=True)
    cnt = np.bincount(inv, np.concatenate([p[1] for p in parts]))
    sx = np.stack([np.bincount(inv, np.concatenate([p[2][:, c] for p in parts])) for c in range(3)], 1)
    sy = np.stack([np.bincount(inv, np.concatenate([p[3][:, c] for p in parts])) for c in range(3)], 1)
    return sx / cnt[:, None], sy / cnt[:, None], cnt


# ----------------------------------------------------------------------------
# Fitting
# ----------------------------------------------------------------------------
def fit_affine(x, y, w):
    X = np.hstack([x, np.ones((len(x), 1))])
    sw = np.sqrt(w)[:, None]
    A, *_ = np.linalg.lstsq(X * sw, y * sw, rcond=None)
    return A  # (4, 3)


def trilinear_weights(x, g):
    """Sparse (N, g^3) interpolation matrix for points x in [0,1]^3 on a g^3 grid."""
    p = np.clip(x, 0, 1) * (g - 1)
    i0 = np.minimum(np.floor(p).astype(np.int64), g - 2)
    f = p - i0
    rows, cols, vals = [], [], []
    r = np.arange(len(x))
    for dr in (0, 1):
        for dg in (0, 1):
            for db in (0, 1):
                wgt = ((f[:, 0] if dr else 1 - f[:, 0]) * (f[:, 1] if dg else 1 - f[:, 1])
                       * (f[:, 2] if db else 1 - f[:, 2]))
                idx = ((i0[:, 0] + dr) * g + (i0[:, 1] + dg)) * g + (i0[:, 2] + db)
                rows.append(r); cols.append(idx); vals.append(wgt)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(len(x), g ** 3))


def grid_difference_operator(g):
    """First differences along each axis of a g^3 grid (C-order: r slowest, b fastest)."""
    d1 = sp.diags([-np.ones(g - 1), np.ones(g - 1)], [0, 1], shape=(g - 1, g))
    I = sp.identity(g)
    return sp.vstack([sp.kron(sp.kron(d1, I), I), sp.kron(sp.kron(I, d1), I),
                      sp.kron(sp.kron(I, I), d1)]).tocsr()


def d2_operator(g):
    """Second differences of a g^3 grid, pure (rr, gg, bb) and mixed (rg, rb, gb): zero for any affine field."""
    I = sp.identity(g, format="csr")
    d1 = sp.diags([-np.ones(g - 1), np.ones(g - 1)], [0, 1], shape=(g - 1, g))
    d2 = sp.diags([np.ones(g - 2), -2 * np.ones(g - 2), np.ones(g - 2)], [0, 1, 2], shape=(g - 2, g))
    k3 = lambda a, b, c: sp.kron(sp.kron(a, b), c)
    return sp.vstack([k3(d2, I, I), k3(I, d2, I), k3(I, I, d2),
                      np.sqrt(2) * k3(d1, d1, I), np.sqrt(2) * k3(d1, I, d1), np.sqrt(2) * k3(I, d1, d1)]).tocsr()


def fit_lut(x, y, cnt, g=33, lam=3e-4, solver="cg", penalty="slope", lam0=0.0):
    """Weighted affine fit plus a g^3 lattice on its residual. x, y: (N, 3) source / target colors in [0, 1],
    cnt: (N,) pair counts. Returns a LUT of shape (g, g, g, 3), values in [0, 1], indexed [r, g, b].

    penalty="slope" (default): lam * first differences of the lattice residual (decays to the affine base
    away from data). penalty="curvature": lam * second differences (pure + mixed), zero for any affine map, so
    lam penalises non-linearity only; needs lam0 > 0 (e.g. 1e-4, ridge on the residual) to pull unsupported
    regions back to the affine base. lam0 can also be used with "slope"."""
    w = np.sqrt(cnt)  # dampen dominance of background/glass pixels
    w = w / w.sum()
    A_aff = fit_affine(x, y, w)
    resid = y - np.hstack([x, np.ones((len(x), 1))]) @ A_aff
    B = trilinear_weights(x, g)
    if penalty == "curvature" and lam0 <= 0:
        raise ValueError("penalty='curvature' needs lam0 > 0 (e.g. 1e-4); without it the problem is ill-posed")
    D = grid_difference_operator(g) if penalty == "slope" else d2_operator(g)
    Wm = sp.diags(w)
    M = (B.T @ Wm @ B + lam * (D.T @ D) + (lam0 + 1e-9) * sp.identity(g ** 3)).tocsr()
    rhs = B.T @ (w[:, None] * resid)
    if solver == "direct":       # sparse LU: exact, ~10 s and ~1 GB at g=33
        solve = spla.factorized(M.tocsc())
        L = np.stack([solve(rhs[:, c]) for c in range(3)], axis=1)
    else:                        # Jacobi-preconditioned CG: same result (<1e-4 levels), ~0.4 s
        Pinv = sp.diags(1.0 / M.diagonal())
        L = np.empty((g ** 3, 3))
        for c in range(3):
            L[:, c], info = spla.cg(M, rhs[:, c], rtol=1e-8, maxiter=40000, M=Pinv)
            if info != 0:        # fall back if CG did not converge
                L[:, c] = spla.spsolve(M.tocsc(), rhs[:, c])
    axis = np.linspace(0, 1, g)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    out = np.hstack([grid, np.ones((len(grid), 1))]) @ A_aff + L
    return np.clip(out, 0, 1).reshape(g, g, g, 3)


def apply_lut(lut, img):
    """Trilinear application of a (g,g,g,3) LUT to float RGB in [0,1] of any shape (...,3)."""
    g = lut.shape[0]
    shp = img.shape
    B = trilinear_weights(img.reshape(-1, 3), g)
    return (B @ lut.reshape(-1, 3)).reshape(shp)


# ----------------------------------------------------------------------------
# Color science helpers (sRGB, D50 PCS)
# ----------------------------------------------------------------------------
M_SRGB_D50 = np.array([[0.4360747, 0.3850649, 0.1430804],     # linear sRGB -> XYZ, Bradford-adapted to D50
                       [0.2225045, 0.7168786, 0.0606169],
                       [0.0139322, 0.0971045, 0.7141733]])
D50 = np.array([0.9642, 1.0, 0.8249])


def srgb_decode(c):
    """sRGB-encoded values (0..1) -> linear light."""
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb_encode(lin):
    """Linear light -> sRGB-encoded values, clipped to 0..1."""
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)


def xyz_to_lab(xyz, white=D50):
    t = xyz / white
    f = np.where(t > 216 / 24389, np.cbrt(t), (24389 / 27 * t + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], -1)


def srgb_to_lab_d50(rgb):
    return xyz_to_lab(srgb_decode(rgb) @ M_SRGB_D50.T)


def delta_e00(a_rgb, b_rgb):
    from skimage.color import deltaE_ciede2000
    return deltaE_ciede2000(srgb_to_lab_d50(a_rgb), srgb_to_lab_d50(b_rgb))


# ----------------------------------------------------------------------------
# Linear map in XYZ (alternative to the lattice)
#   source RGB --[fixed: vendor profile, or decoding curve + sRGB primaries]--> XYZ --[M, 3x3]--> XYZ
#   target RGB is treated as sRGB, as everywhere else. Only M is fitted.
# ----------------------------------------------------------------------------
def decoding_curve(gamma):
    """'srgb' or a gamma value -> function from encoded values (0..1) to linear light."""
    if str(gamma).lower() == "srgb":
        return srgb_decode
    g = float(gamma)
    return lambda c: np.clip(c, 0, 1) ** g


def source_to_xyz(gamma="srgb", icc=None):
    """The fixed step source RGB (0..1) -> XYZ (D50, white Y = 1), as a function of (..., 3) arrays.
    icc: an RGB -> XYZ input profile with a lut16 table, e.g. the scanner's vendor profile; otherwise the
    decoding curve `gamma` followed by the sRGB primaries (their choice does not matter: M absorbs it)."""
    if icc:
        return ICCLut16(icc)
    dec = decoding_curve(gamma)
    return lambda rgb: dec(np.asarray(rgb, np.float64)) @ M_SRGB_D50.T


class ICCLut16:
    """Reader for an RGB -> XYZ ICC input profile whose A2B tag is lut16Type ('mft2'), as in the GT450
    Segue profiles. Calling it converts (..., 3) RGB in 0..1 to XYZ (D50, white Y = 1): input curves,
    3D grid (trilinear), output curves."""

    def __init__(self, path, tag="A2B1"):  # A2B1 = media-relative colorimetric (same data as A2B0 in the Segue profiles)
        with open(path, "rb") as f:
            d = f.read()
        if d[20:24] != b"XYZ ":
            raise ValueError("profile PCS is not XYZ")
        n = struct.unpack(">I", d[128:132])[0]
        tags = {}
        for i in range(n):
            sig, off, ln = struct.unpack(">4sII", d[132 + 12 * i:144 + 12 * i])
            tags[sig.decode()] = (off, ln)
        if tag not in tags:
            tag = "A2B0"
        off, _ = tags[tag]
        t = d[off:]
        if t[:4] != b"mft2":
            raise ValueError(f"{tag} is {t[:4]!r}, expected lut16 'mft2'")
        nin, nout, g = t[8], t[9], t[10]
        if nin != 3 or nout != 3:
            raise ValueError(f"expected an RGB -> XYZ table, got {nin} -> {nout} channels")
        nI, nO = struct.unpack(">HH", t[48:52])
        p = 52
        u16 = lambda k: np.frombuffer(t, dtype=">u2", count=k, offset=p).astype(np.float64) / 65535.0
        self.inp = u16(nin * nI).reshape(nin, nI); p += nin * nI * 2
        clut = u16(g ** nin * nout).reshape((g,) * nin + (nout,)); p += g ** nin * nout * 2
        self.out = u16(nout * nO).reshape(nout, nO)
        axis = np.linspace(0, 1, g)
        self.interp = RegularGridInterpolator((axis,) * nin, clut)
        # lut16 XYZ encoding: 1.0 is stored as 0x8000, i.e. value * 65535/32768
        self.xyz_scale = 65535.0 / 32768.0

    @staticmethod
    def _curves(x, tables):
        return np.stack([np.interp(x[..., c], np.linspace(0, 1, tables.shape[1]), tables[c])
                         for c in range(x.shape[-1])], axis=-1)

    def __call__(self, rgb01):
        shape = rgb01.shape
        x = self._curves(rgb01.reshape(-1, 3), self.inp)
        y = self._curves(self.interp(x), self.out)
        return (y * self.xyz_scale).reshape(shape)


def fit_xyz_matrix(X, Y, w=None, max_n=300_000, seed=0):
    """M (3x3) with XYZ_target = M @ XYZ_source, by weighted least squares on Lab differences.
    X, Y: (N, 3) XYZ of source and target; w: (N,) weights. More than max_n samples: a seeded random subset."""
    from scipy.optimize import least_squares
    w = np.ones(len(X)) if w is None else np.asarray(w, np.float64)
    keep = np.flatnonzero(w > 0)
    if len(keep) > max_n:
        keep = np.random.default_rng(seed).choice(keep, max_n, replace=False)
    X, Y, sw = X[keep], Y[keep], np.sqrt(w[keep] / w[keep].sum())[:, None]
    q0 = np.linalg.lstsq(X * sw, Y * sw, rcond=None)[0]                 # row form: Y ~ X @ q
    lab_y = xyz_to_lab(np.clip(Y, 1e-9, None))
    q = least_squares(lambda q: (sw * (xyz_to_lab(np.clip(X @ q.reshape(3, 3), 1e-9, None)) - lab_y)).ravel(), q0.ravel()).x
    return q.reshape(3, 3).T


def xyz_map_rgb(M, to_xyz, rgb):
    """The model applied to source RGB (0..1): fixed step, M, then XYZ -> sRGB (clipped)."""
    return srgb_encode(np.clip(to_xyz(rgb) @ M.T, 0, None) @ np.linalg.inv(M_SRGB_D50).T)


def xyz_map_lut(M, to_xyz, g=33):
    """The model sampled on a g^3 lattice -> LUT (g, g, g, 3) indexed [r, g, b], like fit_lut."""
    ax = np.linspace(0, 1, g)
    grid = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    return xyz_map_rgb(M, to_xyz, grid).reshape(g, g, g, 3)


# ----------------------------------------------------------------------------
# ICC writing (v2.4, lut16Type)
# ----------------------------------------------------------------------------
def s15f16(v):
    return struct.pack(">i", int(round(v * 65536)))


def tag_desc(text):
    a = text.encode("ascii", "replace") + b"\0"
    return (b"desc" + b"\0" * 4 + struct.pack(">I", len(a)) + a
            + struct.pack(">II", 0, 0) + struct.pack(">HB", 0, 0) + b"\0" * 67)


def tag_text(text):
    return b"text" + b"\0" * 4 + text.encode("ascii", "replace") + b"\0"


def tag_xyz(xyz):
    return b"XYZ " + b"\0" * 4 + b"".join(s15f16(v) for v in xyz)


def tag_lut16(clut_u16, n_table=256, curves_in=None, curves_out=None):
    """lut16Type tag. clut_u16: (g, g, g, 3) uint16, first input channel slowest. curves_in / curves_out:
    (3, n) arrays in 0..1; default: identity curves with n_table entries."""
    g = clut_u16.shape[0]
    ident = np.tile(np.linspace(0, 1, n_table), (3, 1))
    cin, cout = (ident if c is None else np.asarray(c) for c in (curves_in, curves_out))
    u16 = lambda a: np.clip(np.round(a * 65535), 0, 65535).astype(">u2").tobytes()
    matrix = b"".join(s15f16(v) for v in (1, 0, 0, 0, 1, 0, 0, 0, 1))
    return (b"mft2" + b"\0" * 4 + struct.pack(">BBBB", 3, 3, g, 0) + matrix
            + struct.pack(">HH", cin.shape[1], cout.shape[1]) + u16(cin)
            + clut_u16.astype(">u2").tobytes() + u16(cout))


def tag_pseq(entries):
    out = b"pseq" + b"\0" * 4 + struct.pack(">I", len(entries))
    for mfg, model in entries:
        out += b"\0" * 4 + b"\0" * 4 + b"\0" * 8 + b"dcam" + tag_desc(mfg) + tag_desc(model)
    return out


def build_icc(dev_class, colorspace, pcs, tags):
    now = datetime.datetime.now(datetime.timezone.utc)
    body, table, offset = b"", b"", 128 + 4 + 12 * len(tags)
    for sig, data in tags:
        pad = (-len(data)) % 4
        table += sig + struct.pack(">II", offset + len(body), len(data))
        body += data + b"\0" * pad
    size = offset + len(body)
    header = (struct.pack(">I", size) + b"\0" * 4 + struct.pack(">I", 0x02400000)
              + dev_class + colorspace + pcs
              + struct.pack(">6H", now.year, now.month, now.day, now.hour, now.minute, now.second)
              + b"acsp" + b"\0" * 4 + struct.pack(">I", 0) + b"\0" * 8 + struct.pack(">Q", 0)
              + struct.pack(">I", 0) + b"".join(s15f16(v) for v in D50) + b"\0" * 4 + b"\0" * 44)
    assert len(header) == 128
    return header + struct.pack(">I", len(tags)) + table + body


COPYRIGHT = "Derived from PLISM (CC BY 4.0), Ochi et al. 2024"   # default cprt tag; pass your own for other data
TARGET_NAME = "P (Philips)"


def write_bytes(path, data):
    with open(path, "wb") as f:
        f.write(data)


def write_devicelink(path, lut, src, tgt=TARGET_NAME, cprt=COPYRIGHT):
    """ICC v2.4 device link, RGB(src) -> RGB(tgt); src and tgt are the device names used in the description."""
    clut = np.round(np.clip(lut, 0, 1) * 65535).astype(np.uint16)
    write_bytes(path, build_icc(b"link", b"RGB ", b"RGB ", [
        (b"desc", tag_desc(f"{src} -> {tgt} device link")),
        (b"cprt", tag_text(cprt)),
        (b"A2B0", tag_lut16(clut)),
        (b"pseq", tag_pseq([("plism-icc", f"{src} scanner"), ("plism-icc", f"{tgt} scanner (sRGB reference)")])),
    ]))


def write_input_profile(path, lut, src, tgt=TARGET_NAME, cprt=COPYRIGHT):
    """ICC v2.4 input profile, RGB(src) -> Lab, with the target treated as sRGB."""
    lab = srgb_to_lab_d50(np.clip(lut, 0, 1))
    enc = np.stack([np.clip(lab[..., 0], 0, 100) * 652.8,               # L: 0..100 -> 0..0xFF00
                    np.clip((lab[..., 1] + 128) * 256, 0, 65535),        # a: 0 -> 0x8000
                    np.clip((lab[..., 2] + 128) * 256, 0, 65535)], -1)
    write_bytes(path, build_icc(b"scnr", b"RGB ", b"Lab ", [
        (b"desc", tag_desc(f"{src} scanner, characterized to {tgt} as sRGB")),
        (b"cprt", tag_text(cprt)),
        (b"wtpt", tag_xyz(D50)),
        (b"A2B0", tag_lut16(np.round(enc).astype(np.uint16))),
    ]))


def write_matrix_profile(path, M, gamma, src, tgt=TARGET_NAME, cprt=COPYRIGHT):
    """ICC v2.4 matrix/TRC input profile for the linear map: source RGB -> decoding curve -> 3x3 -> XYZ.
    No table: the profile is the model itself, and converting to sRGB reproduces the target."""
    colorants = M @ M_SRGB_D50                                           # columns: XYZ of source R, G, B
    curve = np.round(decoding_curve(gamma)(np.linspace(0, 1, 1024)) * 65535).astype(">u2").tobytes()
    trc = b"curv" + b"\0" * 4 + struct.pack(">I", 1024) + curve
    write_bytes(path, build_icc(b"scnr", b"RGB ", b"XYZ ", [
        (b"desc", tag_desc(f"{src} scanner, characterized to {tgt} as sRGB (curve + 3x3 matrix)")),
        (b"cprt", tag_text(cprt)),
        (b"wtpt", tag_xyz(D50)),
        (b"rXYZ", tag_xyz(colorants[:, 0])), (b"gXYZ", tag_xyz(colorants[:, 1])), (b"bXYZ", tag_xyz(colorants[:, 2])),
        (b"rTRC", trc), (b"gTRC", trc), (b"bTRC", trc),
    ]))


def add_model_args(ap):
    """Command-line options shared by the fitting tools for the choice of model."""
    ap.add_argument("--model", choices=["lut", "xyz"], default="lut",
                    help="lut (default): affine + lattice cube. xyz: one 3x3 matrix in XYZ after a fixed source RGB -> XYZ step "
                         "(--src-icc or --src-gamma); 9 numbers instead of a cube")
    ap.add_argument("--src-gamma", default="srgb",
                    help="--model xyz: decoding curve of the source pixels, 'srgb' (default) or a gamma value such as 2.2")
    ap.add_argument("--src-icc", help="--model xyz: RGB -> XYZ input profile of the source (lut16 table, e.g. the scanner's "
                                      "vendor profile) used instead of --src-gamma")


def write_xyz_outputs(prefix, M, args, lut, src, title, tgt=TARGET_NAME, cprt=COPYRIGHT):
    """Outputs of an --model xyz fit: <prefix>_xyz3x3.txt, the model sampled as a LUT in the usual four files,
    and <prefix>_matrix.icc when the source step is a curve. Returns the list of files."""
    step = f"input profile {os.path.basename(args.src_icc)}" if args.src_icc else f"decoding curve {args.src_gamma} + sRGB primaries"
    with open(prefix + "_xyz3x3.txt", "w") as f:
        f.write(f"# XYZ_target = M @ XYZ_source (D50, white Y = 1); source RGB -> XYZ: {step}; target treated as sRGB\n")
        f.write("\n".join(" ".join(f"{v: .6f}" for v in row) for row in M) + "\n")
    write_profiles(prefix, lut, src, title, tgt, cprt)
    files = [prefix + e for e in ("_xyz3x3.txt", "_devicelink.icc", "_input.icc", ".cube", "_lut.npy")]
    if not args.src_icc:
        write_matrix_profile(prefix + "_matrix.icc", M, args.src_gamma, src, tgt, cprt)
        files.insert(1, prefix + "_matrix.icc")
    return files


def add_profile_args(ap):
    """Command-line options shared by the fitting tools for the text stored in the profiles."""
    ap.add_argument("--target-name", default=TARGET_NAME, help="target device name used in the ICC descriptions (default: %(default)s)")
    ap.add_argument("--copyright", default=COPYRIGHT,
                    help="ICC copyright tag (default credits PLISM, as CC BY 4.0 requires; change it for profiles fitted on other data)")


def write_profiles(prefix, lut, src, title, tgt=TARGET_NAME, cprt=COPYRIGHT):
    """<prefix>_lut.npy, <prefix>_devicelink.icc, <prefix>_input.icc and <prefix>.cube for one fitted LUT."""
    np.save(prefix + "_lut.npy", lut)
    write_devicelink(prefix + "_devicelink.icc", lut, src, tgt, cprt)
    write_input_profile(prefix + "_input.icc", lut, src, tgt, cprt)
    write_cube(prefix + ".cube", lut, title)


def write_cube(path, lut, title):
    g = lut.shape[0]
    with open(path, "w") as f:
        f.write(f'TITLE "{title}"\nLUT_3D_SIZE {g}\n')
        for b in range(g):          # .cube: red varies fastest
            for gg in range(g):
                for r in range(g):
                    f.write("%.6f %.6f %.6f\n" % tuple(lut[r, gg, b]))
