# plism-icc

Color calibration from the Leica Aperio GT450 to the Philips UltraFast Scanner (P), developed on the
PLISM-sm images of the PLISM dataset.

The tools fit a mapping from the colors of a source scanner to a target scanner on registered image
pairs: a 3D lookup table (affine + 33^3 lattice), or one 3x3 matrix in CIE XYZ after the source's
vendor profile. The result is written as ICC profiles (device link and input profile) and as a
`.cube` LUT. The repository holds the fitted GT450 -> P profiles, the scripts that produced them,
and the general fitting path: pyramid building, robust fitting with hold-out tuning, evaluation and
applying a profile to an image.

> Research use only. The profiles are not validated for clinical or diagnostic use.

## Data origin

All data published with this repository come from PLISM, created by Ochi, Komura, Onoyama and
Ishikawa (University of Tokyo):

| What | Where | License |
|------|-------|---------|
| Original dataset. PLISM: 46 tissue types, 13 H&E staining conditions, 7 WSI scanners + 6 smartphones | Figshare+, [doi:10.25452/figshare.plus.c.6773925](https://doi.org/10.25452/figshare.plus.c.6773925) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

PLISM-sm is the part used here: 512 x 512 PNG fields in `<stain>/<device>/<coordinate>.png`, of which
only the `GT450` (Leica Aperio GT450) and `P` (Philips UltraFast Scanner) images are taken: 4,454
each, all 13 stains; lists in `lists/plism_sm/`. Get them from Figshare+; they are not republished
here. See [PLISM_sm.md](PLISM_sm.md).

The GT450's vendor profile (Segue_v2), needed for the 3x3-in-XYZ mapping, is embedded in every PLISM
GT450 slide; `HRH_GT450.svs` is in [release PLISM_wsi](https://github.com/ruitaodong/plism-icc/releases/tag/PLISM_wsi)
(see `profiles/plism_sm_xyz/README.md`).

Licensing, attribution and the list of changes are in [license.md](license.md).

### Staining conditions

| Abbrev. | Hematoxylin | Hematoxylin (min) | Eosin (min) | Dehydrations |
|---------|-------------|-------------------|-------------|--------------|
| `GIVH` | Gill IV | 0.5 | 15 | 0 |
| `GIV` | Gill IV | overnight* | 15 | 3 |
| `GMH` | GM | 2 | 15 | 0 |
| `GM` | New Type G | 5 | 15 | 3 |
| `GVH` | Gill V | 5 | 15 | 0 |
| `GV` | Gill V | 60 | 15 | 3 |
| `MY` | Mayer | 3 | 3 | 0 |
| `HRH` | Harris | 2 | 15 | 0 |
| `HR` | Harris | overnight* | 15 | 0 |
| `KRH` | Carrazi | 5 | 15 | 0 |
| `KR` | Carrazi | 60 | 15 | 3 |
| `LMH` | Lillie-Mayer | 2 | 15 | 0 |
| `LM` | Lillie-Mayer | 2 | 15 | 4 |

\* About 24 hours. Tables follow the PLISM project page, https://p024eb.github.io/ (figures:
[devices](https://p024eb.github.io/images/graph/counterpart.png),
[staining](https://p024eb.github.io/images/graph/stain_condition.png)). The figures are linked,
not copied into this repository.

## How it works

1. **Pairs.** Source and target images of the same tissue, stored as HDF5 files with one dataset
   per patch and the same patch names on both sides. Pairs must be registered; small residual
   shifts are handled by the blur in step 3 or measured with `align_score.py`.
2. **Pyramids.** `h5_pyramid.py` builds a Gaussian pyramid per patch (filtering in linear
   light), so the fit can run at a reduced resolution with a known, documented blur.
3. **Fit.** `fit_pyr.py` takes both pyramid sets at one level, applies an optional extra Gaussian
   blur to both sides (so focus and small registration differences matter less), accumulates a
   joint (source, target) color histogram, and fits an affine + 33^3 lattice with Tukey
   reweighting against outliers (dust, folds, pen, residual misregistration). With `--model xyz`
   it fits a linear map instead of the cube: source RGB -> XYZ by a fixed step (the source's
   vendor profile with `--src-icc`, or a decoding curve with `--src-gamma`), then one 3x3 matrix
   in XYZ, with the same reweighting.
4. **Tune.** Candidate settings (extra blur, robust strength, lattice smoothness) are scored on
   held-out slides, never held-out pixels or patches of a training slide. The best setting is
   refit on all data.
5. **Write.** ICC v2.4 device link (RGB -> RGB), ICC v2.4 input profile (RGB -> Lab, target
   treated as sRGB), `.cube` and `.npy`.
6. **Apply.** `apply_icc_patch.py` evaluates the device link's table with tetrahedral
   interpolation, as LittleCMS does without transform precalculation. Alternatively, embed the
   input profile so color-managed viewers convert the image.
7. **Check.** `grid_eval.py` scores every hold-out patch and draws random and worst cases.

## Repository contents

| File | Purpose |
|------|---------|
| `h5_pyramid.py` | Patch HDF5 -> pyramidal TIFF per patch (L1 = 1/2, L2 = 1/4, ...; level 0 is not stored). Gaussian + 2x2 reduce in linear light; uint8/uint16/float16/float32; top-level pages (default, OpenSlide-readable) or SubIFDs; `--only N` writes a single level. Metadata (equivalent blur, sampling grid) in the ImageDescription. |
| `fit_pyr.py` | Main fitting tool: source/target pyramid lists at `--level`, extra `--sigma` grid, `--robust` and `--lam` grids, lattice penalty (`--penalty slope` default, or `curvature` with a ridge `--lam0`), `--model xyz` for a 3x3 matrix in XYZ instead of the cube, slide-level hold-out (`--group-regex`, or your own `--train-list` / `--test-list`), cached histograms, tuning table, profile output. |
| `fit_blur.py` | Same fit (cube or `--model xyz`) directly from two patch HDF5 files, without pyramids or tuning. Saves/merges joint histograms (`--save-bins`, `--from-bins`, `--shard i/n`) for parallel extraction and refits. |
| `align_score.py` | Alignment score per patch (L* correlation before shift, best shift, after shift, overlap, texture, tissue) and optionally per block (`--grid N`). |
| `apply_icc_patch.py` | Apply a device link to one image (PNG/TIFF/...); minimal, numpy + Pillow only. Also the device-link reader of the other tools: `apply(icc, rgb_uint8)`, `read_devicelink`, `tetrahedral`, `devicelink_table` (all 256^3 colors), `apply_table`. |
| `affine_icc.py` | Write a linear-light affine map (3 x 4 matrix, gamma in / out) as an exact device link and as an input / output profile pair (`profiles/plism_sm_affine/`). |
| `grid_eval.py` | Per-patch hold-out evaluation of a fitted device link against the reference (region/pixel dE00, contrast, dark tail) to CSV, and a grid of N random and N worst patches with an error map. |
| `apply_xyz_bridge.py` | Apply the GT450 -> P XYZ bridge with Pillow/LittleCMS: optional `--gamma` encoding (default off), then the bridge input profile -> sRGB; single images or folders. The profile is not shipped: build it first (`profiles/plism_sm_xyz/README.md`). |
| `analysis/plism_sm/` | PLISM-sm analyses. `sm_prep_chunk.py`, `sm_fit.py`: pair preparation and LUT fit / hold-out evaluation for one setting. `sm_xyz_fit.py`: the XYZ bridge (alignment, linear-light block means, soft-L1 fit of a 3x3 on Lab differences, 15% hold-out and leave-one-stain-out); writes the ICC input profile and device link, also from an existing matrix (`--from-matrix`). |
| `plism_icc.py` | Shared library: patch listing, sRGB / Lab / dE00, lattice fit (`fit_lut`, `apply_lut`), the 3x3-in-XYZ model and the reader for the vendor profile (`ICCLut16`), ICC and `.cube` writers. |
| `tests/` | Smoke tests on synthetic data: lattice fit, linear map in XYZ, robust fits, ICC writers against the readers and LittleCMS, the pipeline end to end with both models. `python -m pytest tests -q` (about 1 min). |

Requirements: `pip install -r requirements.txt` (`numpy scipy scikit-image h5py tifffile imagecodecs
pillow matplotlib`); optional: `pandas` (`analysis/plism_sm/`), `pytest`. The scripts import each other from the repository root; run them from a clone.

The ICC description and copyright tags default to PLISM (`... -> P (Philips)`, `Derived from PLISM
(CC BY 4.0), Ochi et al. 2024`). For profiles fitted on other data, set `--name`, `--target-name`
and `--copyright` in `fit_pyr.py` and `fit_blur.py`.

## Typical workflow

```bash
# 1. pyramids for both scanners (one TIFF per patch)
python h5_pyramid.py SRC.h5 src_pyr --levels 3
python h5_pyramid.py TGT.h5 tgt_pyr --levels 3

# 2. fit and tune with a slide-level hold-out (your own lists, or --holdout 0.15 --group-regex ...)
python fit_pyr.py --src src_pyr --tgt tgt_pyr --level 1 \
                  --sigma 0 0.4 0.75 --robust 0 2.5 --lam 1e-4 3e-4 \
                  --train-list train.txt --test-list test.txt \
                  --bins-dir bins --out src_to_tgt --name SRC

# 3. check the hold-out patches: per-patch metrics + grid of 5 random and 5 worst
python grid_eval.py --src src_pyr --ref tgt_pyr --icc src_to_tgt_devicelink.icc \
                    --split src_to_tgt_split.csv --out src_vs_tgt --n 5

# 4. apply (images read the same way as the training data)
python apply_icc_patch.py src_to_tgt_devicelink.icc patch.png patch_as_tgt.png
```

Outputs of `fit_pyr.py`:

| File | Description |
|------|-------------|
| `<out>_devicelink.icc` | ICC v2.4 device link, RGB(source) -> RGB(target), A2B0 lut16 with 33^3 grid and 256-entry curves |
| `<out>_input.icc` | ICC v2.4 input profile, RGB(source) -> Lab; converting to sRGB reproduces the target |
| `<out>.cube`, `<out>_lut.npy` | Same LUT as `.cube` and as a (33, 33, 33, 3) NumPy array |
| `<out>_tuning.csv` | Hold-out metrics for every candidate setting |
| `<out>_split.csv` | Train / hold-out assignment of every patch |

With `--model xyz` the fit is a linear map in XYZ instead of the cube:

```bash
# source decoded with its vendor profile (RGB -> XYZ, lut16), then one fitted 3x3
python fit_pyr.py --src src_pyr --tgt tgt_pyr --level 1 --sigma 0 0.75 --robust 0 2.5 \
                  --model xyz --src-icc GT450_v2.icc --out src_to_tgt_xyz --name SRC
# no vendor profile: a decoding curve ('srgb' or a gamma value), then the 3x3
python fit_pyr.py ... --model xyz --src-gamma 2.2 --out src_to_tgt_xyz --name SRC
```

| File | Description |
|------|-------------|
| `<out>_xyz3x3.txt` | The matrix M: XYZ(target) = M @ XYZ(source), D50, white Y = 1 |
| `<out>_matrix.icc` | With `--src-gamma`: ICC v2.4 matrix/TRC input profile (decoding curve + 3x3, no table). It is the model itself; converting to sRGB reproduces the target within 1 level, also with LittleCMS's default (optimised) transform |
| `<out>_devicelink.icc`, `<out>_input.icc`, `<out>.cube`, `<out>_lut.npy` | The model sampled on a 65^3 grid (`--lut-size`), in the same four forms as for the cube, so `grid_eval.py` and the apply tools work unchanged. The sampling is within 1-2 of 255 levels of the model for tissue colors and coarser for colors far from tissue (up to about 17 levels over random RGB) |

The matrix has no smoothness settings (`--lam`, `--lam0`, `--penalty` are ignored); `--sigma` and
`--robust` are tuned on the hold-out as for the cube. On PLISM-sm the matrix is as accurate as the
cube (see "Profile-based bridge" below). Colors the training data do not span are still not
determined by the data: there the matrix extrapolates linearly, where the cube falls back to its
affine base.

### Evaluation metrics

- `region_dE00`: CIEDE2000 between region means (linear light) of mapped source and target;
  insensitive to focus and small misregistration. Default selection metric.
- `pixel_dE00`: per-pixel error on a sample; includes optics, focus and registration differences
  that no color mapping can remove.
- `contrast`: median ratio of local L* spread, mapped / target (1 = same local contrast).
- `dark1`, `bright99`: L* difference of the darkest 1% and brightest 1% of pixels.

## Findings on PLISM-sm

**Registration and scale (PLISM-sm).** The GT450 and P fields are aligned as published: lightness
correlation 0.93, median shift 1 px, 97% of pairs above 0.6. The PNGs are on the `S60` pixel grid,
about 0.219 um/px. See `PLISM_sm.md`.

**GT450 -> P on PLISM-sm (15% hold-out, region dE00).** No mapping 8.80; 33^3 LUT 0.877 without and
0.748 with robust weighting (c = 2, lambda 1e-4), which wins in 83% of the held-out groups and fixes
the dark tail. Per stain the result ranges from 0.50 (`MY`) to 1.07 (`GV`); darker, low-contrast
stains (`GV`, `LM`, `HR`, `GIV`) are hardest. A linear-light affine map (12 numbers) is as good:
0.72 against 0.76 for the LUT in the same check (`profiles/plism_sm_affine/`).

**Vendor profiles and pixel encodings (GT450, Philips UFS).**
- PLISM's GT450 slides store gamma-2.2-encoded raw RGB (SVS header `Gamma = 2.2`) and embed the
  vendor profile `Segue_v2` (RGB -> XYZ, 103^3 lookup table). The profile is stored, not applied;
  OpenSlide returns the stored pixels.
- The Philips UFS applies its own calibration on the scanner (matrix-only profile, absolute
  colorimetric rendering to sRGB). Stored P pixels are sRGB; the profile kept with iSyntax files
  documents that conversion and must not be applied again.
- The PLISM-sm PNGs are these stored pixels, resampled to the `S60` grid (about 0.219 um/px).

**Profile-based bridge.** Converting GT450 with its vendor profile and P with the sRGB definition
leaves a difference that is linear in light: one 3x3 matrix in XYZ reaches region dE00 0.744 on a
15% hold-out of PLISM-sm (0.79 leave-one-stain-out, worst `HR` 1.60), the same accuracy as the
33^3 LUT, with sensible behaviour for white, gray and saturated colors. The vendor profile alone
reduces the error from 8.8 to 5.6; the matrix removes P's darker glass rendering and a hue rotation
of about 11 deg. Details in `PLISM_sm.md` section 6 and `profiles/plism_sm_xyz/`.

## Practical guidance

- **A profile is specific to the scanner units and the image reading path.** The relationship
  between two scanner models can differ between units, sites and processing pipelines, so do not
  apply a profile fitted on PLISM's scanners to other units of the same models. Read images the
  same way for fitting and for application (same reader/exporter, no extra color management
  step on one side); a different export path can shift colors by several dE00.
- **Focus differences are random and bias pixel-level fits toward lower contrast.** Apply the
  same Gaussian blur to both sides before pairing (in linear light, larger than the expected
  defocus and registration error), or average over blocks of a few micrometres. Blurring only
  the sharper image, to match the other, removes the target's extreme colors and makes the fit
  worse.
- **Check registration before fitting.** Fitting on misaligned pairs flattens contrast (dark colors
  are pulled toward the middle), and robust reweighting does not make up for dense misalignment.
  Align per patch and leave out pairs whose aligned L* correlation is below about 0.6
  (`align_score.py`).
- **Fit close to the application resolution**, no more than about 2x below it. With stronger
  downsampling the darkest and most saturated pixel colors no longer occur in the training data and
  fall outside the data-supported part of the LUT.
- **Use region-level metrics** to judge the color mapping and keep pixel-level metrics for the
  optics; validate on held-out slides, and for robustness on held-out groups (organ, staining
  batch), judging by the worst group.
- **Cover the color range.** Include deliberately dark and pale slides and several organs and
  staining batches, scanned on both scanners. At application time, report the share of pixels
  outside the training color coverage and flag slides above a few percent.
- **Work on raw pixels on both sides.** Slide readers such as OpenSlide return the stored pixels
  and do not apply a slide's embedded ICC profile (OpenSlide 4 attaches it to the regions it reads;
  strip it before saving). Know what each vendor profile describes before using it: the GT450's
  Segue profile describes its stored gamma-2.2 RGB and is a good first step toward XYZ (see the
  profile-based bridge); the Philips UFS profile describes the linear sensor data and has already
  been applied to the stored sRGB pixels. Fit and apply on pixels read the same way, and do not
  carry the source slide's embedded profile into converted files, or color-managed viewers will
  convert twice.
- **Check the pixel encoding.** The XYZ bridge expects gamma-2.2-encoded GT450 pixels, as in PLISM.
  If your GT450 data is linear (for example after an export step, or if the SVS header has no
  `Gamma = 2.2`), encode it first (`apply_xyz_bridge.py --gamma 2.2`) and check a few paired
  tiles: an encoding mismatch costs about 10 dE00, far more than any profile or model choice.
- **Apply device links exactly.** Use tetrahedral (or trilinear) interpolation of the table:
  coarse precalculated transforms in color-management engines can shift colors by several
  levels. LittleCMS's default 8-bit optimisation also keeps white at white: converting the
  PLISM-sm input profile to sRGB with Pillow's default transform leaves glass at 255 instead of
  P's glass color (233, 226, 238), 29 levels off; with `ImageCms.Flags.NOOPTIMIZE` the result
  agrees with the device link to 1-2 levels. Color-managed viewers that optimise their transforms
  the same way may show an embedded input profile with white glass, too. When reading the `.cube` file yourself, note that red varies fastest: a plain
  `reshape(33, 33, 33, 3)` gives `[b, g, r]` and swaps red and blue; `<out>_lut.npy` is already
  `[r, g, b]`.
- **ICC is static.** Remaining sharpness and noise differences between scanners need a separate
  spatial step or training-time augmentation.

## Published results

| Folder | Content |
|---|---|
| `profiles/plism_sm_lut/` | PLISM-sm GT450 -> P 33^3 LUT profile (robust c = 2, lambda 1e-4), tuning and 15% hold-out tables |
| `profiles/plism_sm_affine/` | the same mapping as a linear-light affine (12 numbers) with exact ICC files |
| `profiles/plism_sm_xyz/` | profile-based bridge: GT450 Segue_v2 -> XYZ -> 3x3 (9 numbers); the ICC input profile and device link are built from the matrix and the Segue_v2 profile, not shipped |
| `analysis/plism_sm/` | pair preparation and fit / evaluation scripts for PLISM-sm |
| `lists/plism_sm/` | PLISM-sm GT450/P file lists and manifests |
| `figures/` | PLISM-sm figures (hold-out examples, affine vs LUT); captions in `figures/README.md` |

See `PLISM_sm.md` for the details.

## Citation

If you use this repository or its data, please cite the original PLISM work:

```bibtex
@article{ochi2024plism,
  title   = {Registered multi-device/staining histology image dataset for domain-agnostic machine learning models},
  author  = {Ochi, Mieko and Komura, Daisuke and Onoyama, Takumi and others},
  journal = {Scientific Data},
  volume  = {11},
  pages   = {330},
  year    = {2024},
  doi     = {10.1038/s41597-024-03122-5}
}

@misc{ochi2023plismdata,
  title     = {Pathology Images of Scanners and Mobilephones (PLISM) Dataset},
  author    = {Ochi, Mieko and Komura, Daisuke and Onoyama, Takumi and Ishikawa, Shumpei},
  publisher = {Figshare+},
  year      = {2023},
  doi       = {10.25452/figshare.plus.c.6773925}
}
```

## License

Data and derived data: CC BY 4.0, with attribution to the PLISM authors. Code: to be decided.
See [license.md](license.md) for details, the changes made to the data, and the attribution text
for the release.
