# Figures

All figures are made from PLISM data (Ochi et al. 2024, CC BY 4.0); see [license.md](../license.md).

| File | Shows |
|---|---|
| `plism_v1_hrh_worst_alignment.png` | Owkin tiles, stain `HRH` (release `v1`): the five worst-aligned GT450 / P tissue tiles and a typical one, with lightness overlays before and after the estimated shift. |
| `plism_v1_hrh_worst_alignment_rot_scale.png` | The same tiles: phase-correlation shift, masked-NCC shift, and rotation + scale + shift estimates side by side. |
| `plism300_gt450_vs_p_registration.png` | Release `300`: GT450 vs P lightness overlays for all 13 stains (same glass slide per stain). |
| `plism300_registration_vs_HRH_P.png` | Release `300`: tiles of other slides (other scanner, other stains) against `HRH` / P, with correlations and best shifts; different stains are different serial sections. |
| `plism300_affine_vs_cube.png` | Release `300`, held-out tiles: GT450, affine fit, 33^3 LUT and the P reference (fit on 80% of the tiles of all 13 stains). |
| `plism_sm_holdout_5_examples.png` | PLISM-sm held-out groups: GT450, GT450 -> P with the LUT profile fitted on the other 85% (robust c = 2, lambda 1e-4), P, and a region dE00 map. |
| `plism_sm_affine_icc_vs_lut_vs_p.png` | PLISM-sm: the affine ICC (applied with `tificc -c0 -l`) against the 33^3 LUT profile and P. |
| `plism_sm_separate_vs_affine_vs_p.png` | PLISM-sm held-out groups: per-channel white / black correction (6 parameters) against the affine map (12 parameters) and P. |
