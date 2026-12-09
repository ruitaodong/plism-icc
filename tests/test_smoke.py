"""Smoke tests on synthetic data (no downloads): python -m pytest tests -q

They cover the lattice fit, the linear map in XYZ, the robust fits, the ICC / .cube writers against the readers and against
LittleCMS (Pillow), and the pipeline end to end (h5_pyramid -> fit_pyr -> grid_eval).
"""
import csv
import os
import subprocess
import sys

import h5py
import numpy as np
import pytest
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import affine_icc                # noqa: E402
import apply_icc_patch as AP     # noqa: E402
import fit_blur as FB            # noqa: E402
import plism_icc as PI           # noqa: E402

A = np.array([[0.90, 0.06, 0.02], [0.03, 0.82, 0.05], [0.04, 0.08, 0.80]])   # source -> target, linear light (no clipping)


def to_target(src01):
    """A smooth, invertible color change standing in for a second scanner."""
    return PI.srgb_encode(PI.srgb_decode(src01) @ A.T * 0.85 + 0.01)


def patches(n, size, seed=0):
    """Smooth random H&E-like RGB patches, uint8."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        t = ndimage.gaussian_filter(rng.random((size, size, 2)), (6, 6, 0))
        t = (t - t.min((0, 1))) / np.ptp(t, (0, 1))
        pink, purple, glass = np.array([0.86, 0.55, 0.72]), np.array([0.35, 0.22, 0.55]), np.array([0.95, 0.94, 0.95])
        img = glass + t[..., :1] * (pink - glass) + t[..., :1] * t[..., 1:] * (purple - pink)
        out.append(np.round(np.clip(img + rng.normal(0, 0.004, img.shape), 0, 1) * 255).astype(np.uint8))
    return out


def run(script, *args, cwd=None):
    r = subprocess.run([sys.executable, os.path.join(ROOT, script), *map(str, args)], cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout


@pytest.fixture(scope="module")
def lut():
    rng = np.random.default_rng(1)
    x = rng.random((60000, 3))
    return PI.fit_lut(x, to_target(x), np.ones(len(x)), lam=1e-4)


def test_fit_lut_follows_the_mapping(lut):
    x = np.random.default_rng(2).random((5000, 3)) * 0.9 + 0.05
    err = np.abs(PI.apply_lut(lut, x) - to_target(x))
    assert err.mean() < 0.006 and err.max() < 0.02           # the smoothness penalty pulls toward the affine base


def test_robust_fit_ignores_outliers():
    rng = np.random.default_rng(3)
    x = rng.random((80000, 3))
    y = to_target(x)
    bad = rng.random(len(x)) < 0.15
    y[bad] = rng.random((bad.sum(), 3))                       # 15% of the pairs carry no information
    bins = FB.joint_bins(x, y, 7)
    probe = rng.random((4000, 3)) * 0.8 + 0.1
    err = lambda lut: np.abs(PI.apply_lut(lut, probe) - to_target(probe)).mean()
    plain, _, _ = FB.robust_fit(bins, 33, 3e-4, 0, 0)
    robust, _, hist = FB.robust_fit(bins, 33, 3e-4, 2.5, 4)
    assert err(robust) < 0.5 * err(plain)
    assert 0.10 < hist[-1][1] < 0.40                          # share of pairs with weight zero


def test_devicelink_reader_and_table(lut, tmp_path):
    p = str(tmp_path / "link.icc")
    PI.write_devicelink(p, lut, "SRC", "TGT", "test")
    cin, clut, cout = AP.read_devicelink(p)
    assert np.abs(clut - lut).max() < 1 / 65535
    rgb = np.random.default_rng(4).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    out = AP.apply(p, rgb)
    assert np.array_equal(AP.apply_table(AP.devicelink_table(p), rgb), out)
    assert np.abs(out / 255.0 - PI.apply_lut(lut, rgb / 255.0)).max() < 2.5 / 255    # tetrahedral vs trilinear


def test_cube_axis_order(lut, tmp_path):
    p = str(tmp_path / "x.cube")
    PI.write_cube(p, lut, "t")
    rows = np.loadtxt(p, skiprows=2)
    assert np.abs(rows.reshape(33, 33, 33, 3).transpose(2, 1, 0, 3) - lut).max() < 1e-6   # .cube: red fastest


def test_input_profile_agrees_with_devicelink_in_littlecms(lut, tmp_path):
    from PIL import Image, ImageCms
    link, inp = str(tmp_path / "link.icc"), str(tmp_path / "in.icc")
    PI.write_devicelink(link, lut, "SRC")
    PI.write_input_profile(inp, lut, "SRC")
    rgb = np.random.default_rng(5).integers(30, 256, (64, 64, 3), dtype=np.uint8)
    t = ImageCms.buildTransform(ImageCms.ImageCmsProfile(inp), ImageCms.createProfile("sRGB"), "RGB", "RGB",
                                renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC, flags=ImageCms.Flags.NOOPTIMIZE)
    via_lab = np.asarray(ImageCms.applyTransform(Image.fromarray(rgb), t)).astype(int)
    assert np.abs(via_lab - AP.apply(link, rgb).astype(int)).max() <= 2


def test_affine_profile_matches_its_formula(tmp_path):
    M = np.loadtxt(os.path.join(ROOT, "profiles", "plism_sm_affine", "plism_gt450_to_p_affine.txt")).reshape(3, 4)
    affine_icc.build(M, 2.2, 2.2, str(tmp_path / "a"), "T")
    rgb = np.random.default_rng(6).integers(0, 256, (20000, 1, 3), dtype=np.uint8)
    x = rgb.reshape(-1, 3) / 255.0
    ref = np.clip(np.hstack([x ** 2.2, np.ones((len(x), 1))]) @ M.T, 0, 1) ** (1 / 2.2) * 255
    err = np.abs(AP.apply(str(tmp_path / "a_devicelink.icc"), rgb).reshape(-1, 3) - np.round(ref))
    assert err[ref >= 8].max() <= 1 and err.max() <= 3        # 16-bit steps of the linear grid show only near black
    shipped = AP.read_devicelink(os.path.join(ROOT, "profiles", "plism_sm_affine", "plism_gt450_to_p_affine_devicelink.icc"))
    assert all(np.array_equal(a, b) for a, b in zip(shipped, AP.read_devicelink(str(tmp_path / "a_devicelink.icc"))))


def test_shipped_lut_files_agree():
    d = os.path.join(ROOT, "profiles", "plism_sm_lut")
    lut = np.load(os.path.join(d, "gt450_to_p_plism_sm_lut.npy"))
    cube = np.loadtxt(os.path.join(d, "gt450_to_p_plism_sm.cube"), skiprows=2).reshape(33, 33, 33, 3).transpose(2, 1, 0, 3)
    assert np.abs(cube - lut).max() < 1e-6
    assert np.abs(AP.read_devicelink(os.path.join(d, "gt450_to_p_plism_sm_devicelink.icc"))[1] - lut).max() < 1 / 65535


def test_xyz_matrix_is_recovered():
    rng = np.random.default_rng(8)
    M = PI.M_SRGB_D50 @ A @ np.linalg.inv(PI.M_SRGB_D50)                  # the test mapping, written in XYZ
    X = PI.srgb_decode(rng.random((50000, 3))) @ PI.M_SRGB_D50.T
    Y = X @ M.T
    assert np.abs(PI.fit_xyz_matrix(X, Y) - M).max() < 1e-4
    Y[:5000] = rng.random((5000, 3))                                      # 10% of the pairs carry no information
    bins = (None, np.ones(len(X)), PI.srgb_encode(X @ np.linalg.inv(PI.M_SRGB_D50).T), PI.srgb_encode(Y @ np.linalg.inv(PI.M_SRGB_D50).T))
    plain, _, _ = FB.robust_fit_xyz(bins, PI.source_to_xyz("srgb"), 0, 0)
    robust, _, hist = FB.robust_fit_xyz(bins, PI.source_to_xyz("srgb"), 2.5, 4)
    assert np.abs(robust - M).max() < 0.2 * np.abs(plain - M).max()
    assert 0.05 < hist[-1][1] < 0.30


def test_matrix_profile_is_the_model_in_littlecms(tmp_path):
    from PIL import Image, ImageCms
    M = PI.M_SRGB_D50 @ A @ np.linalg.inv(PI.M_SRGB_D50) * 0.8
    p = str(tmp_path / "m.icc")
    PI.write_matrix_profile(p, M, 2.2, "SRC", "TGT", "test")
    rgb = np.random.default_rng(9).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    exact = np.round(PI.xyz_map_rgb(M, PI.source_to_xyz(2.2), rgb / 255.0) * 255).astype(int)
    for flags in (0, ImageCms.Flags.NOOPTIMIZE):                          # unlike a table profile: no need to switch optimisation off
        t = ImageCms.buildTransform(ImageCms.ImageCmsProfile(p), ImageCms.createProfile("sRGB"), "RGB", "RGB",
                                    renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC, flags=flags)
        assert np.abs(np.asarray(ImageCms.applyTransform(Image.fromarray(rgb), t)).astype(int) - exact).max() <= 1
    lut = PI.xyz_map_lut(M, PI.source_to_xyz(2.2), 65)                    # the sampled form used for device link and .cube
    assert np.abs(PI.apply_lut(lut, rgb / 255.0) * 255 - exact).mean() < 0.3


def test_patch_order():
    names = ["tile_16_10_2", "tile_16_9_30", "10", "9", "zeta", "alpha"]
    assert sorted(names, key=PI.patch_sort_key) == ["9", "10", "tile_16_9_30", "tile_16_10_2", "alpha", "zeta"]


def test_pyramid_fit_and_evaluation(tmp_path):
    src = patches(16, 128)
    with h5py.File(tmp_path / "src.h5", "w") as fs, h5py.File(tmp_path / "tgt.h5", "w") as ft:
        for i, a in enumerate(src):
            fs[str(i)] = a
            ft[str(i)] = np.round(to_target(a / 255.0) * 255).astype(np.uint8)
    run("h5_pyramid.py", tmp_path / "src.h5", tmp_path / "src_pyr", "--levels", 2)
    run("h5_pyramid.py", tmp_path / "tgt.h5", tmp_path / "tgt_pyr", "--levels", 2)
    run("fit_pyr.py", "--src", tmp_path / "src_pyr", "--tgt", tmp_path / "tgt_pyr", "--level", 0, "--sigma", 0, 0.5,
        "--robust", 0, 2.5, "--group-regex", "none", "--holdout", 0.25, "--out", tmp_path / "fit", "--name", "SRC",
        "--target-name", "TGT", "--copyright", "synthetic test data")
    with open(tmp_path / "fit_tuning.csv") as f:
        tuning = list(csv.DictReader(f))
    assert len(tuning) == 4 and min(float(r["region_dE00"]) for r in tuning) < 0.5
    with open(tmp_path / "fit_devicelink.icc", "rb") as f:
        data = f.read()
    assert b"SRC -> TGT device link" in data and b"synthetic test data" in data and b"PLISM" not in data
    run("grid_eval.py", "--src", tmp_path / "src_pyr", "--ref", tmp_path / "tgt_pyr", "--icc", tmp_path / "fit_devicelink.icc",
        "--split", tmp_path / "fit_split.csv", "--out", tmp_path / "ge", "--n", 2)
    with open(tmp_path / "ge_patches.csv") as f:
        rows = list(csv.DictReader(f))
    assert rows and all(float(r["region_dE00"]) < 0.2 * float(r["region_dE00_before"]) for r in rows)
    # the same data with a linear map in XYZ instead of the cube
    out = run("fit_pyr.py", "--src", tmp_path / "src_pyr", "--tgt", tmp_path / "tgt_pyr", "--level", 0, "--robust", 0, 2.5,
              "--group-regex", "none", "--holdout", 0.25, "--out", tmp_path / "xyz", "--name", "SRC", "--model", "xyz")
    with open(tmp_path / "xyz_tuning.csv") as f:
        tuning = list(csv.DictReader(f))
    assert len(tuning) == 2 and tuning[0]["model"] == "xyz" and min(float(r["region_dE00"]) for r in tuning) < 1.0, out[-600:]
    assert np.loadtxt(tmp_path / "xyz_xyz3x3.txt").shape == (3, 3) and np.load(tmp_path / "xyz_lut.npy").shape == (65, 65, 65, 3)
    assert all(os.path.exists(tmp_path / f"xyz{e}") for e in ("_matrix.icc", "_devicelink.icc", "_input.icc", ".cube"))

