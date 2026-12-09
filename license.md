# Licenses

This file covers the licenses of the data, derived data and code in
[plism-icc](README.md), and how this repository complies with them.

## Summary

- **Data and derived data** (release files, LUTs, matrices, ICC profiles, tables, figures):
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with attribution to Ochi et al. (2024)
  as described below.
- **Code**: **TODO: choose a code license (e.g. MIT or Apache-2.0) and add a `LICENSE` file.**
  Code licenses do not apply to the data.

## Data sources and their licenses

| Source | Where | License |
|--------|-------|---------|
| PLISM (Ochi, Komura, Onoyama, Ishikawa; University of Tokyo) | Figshare+, [doi:10.25452/figshare.plus.c.6773925](https://doi.org/10.25452/figshare.plus.c.6773925) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Subset of the original PLISM files (this repository) | Release [PLISM_wsi](https://github.com/ruitaodong/plism-icc/releases/tag/PLISM_wsi) | CC BY 4.0 (inherited) |

The PLISM figures referenced in the README are linked from the PLISM project page
(https://p024eb.github.io/), not copied into this repository.

## How we respect the license

PLISM is released under
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
CC BY 4.0 allows copying, redistribution and adaptation, including commercially, under these
conditions. This is how this repository meets each one:

| CC BY 4.0 condition | What we do |
|---------------------|------------|
| **Give appropriate credit** | The original authors, the dataset DOI and the paper are credited in the README, in this file, in the release notes (see the attribution block below), and in the copyright tag of every ICC profile we write (`Derived from PLISM (CC BY 4.0), Ochi et al. 2024`). |
| **Provide a link to the license** | Linked in the README, in this file and in the release notes. |
| **Indicate if changes were made** | Listed under "Changes made" below. |
| **No additional restrictions** | The redistributed data stays under CC BY 4.0. We add no terms, access controls or technical measures that would restrict what the license allows. |
| **No implied endorsement** | This project is independent. It is not affiliated with or endorsed by the PLISM authors, the University of Tokyo, or any scanner vendor. |

### Changes made

To the redistributed whole-slide images and tiles (release PLISM_wsi):

- Taken from the original PLISM dataset (Figshare+).
- Subset only: slides of stains `HRH` and `HR` from the Leica Aperio GT450 (`HRH_GT450.svs`,
  `HR_GT450.svs`) and the Philips UltraFast Scanner (`HRH_P.tiff`, `HR_P.tiff`), and `HRH_AT2.svs`
  (Leica Aperio AT2). Slide files are not modified or recompressed: uploaded as published, including
  their embedded ICC profiles and vendor metadata.
- The PLISM-wsi PNG tiles of stain `HRH` for `GT450` and `P`, repackaged into one `.tar.gz` per
  scanner, and the tile list `PLISM_wsi_en.csv`.

PLISM-sm images are not redistributed; `lists/plism_sm/` only names the files that were used.

Derived data produced by the tools in this repository (fitted LUTs and matrices, ICC profiles,
`.cube` files, result tables, comparison figures) are adaptations of PLISM. We release them
under CC BY 4.0 as well, with the same attribution.

### Attribution block for the release

Release `PLISM_wsi` carries this text in its notes:

```text
Contains data from PLISM (Pathology Images of Scanners and Mobilephones),
Ochi M., Komura D., Onoyama T., Ishikawa S., Figshare+ (2023),
https://doi.org/10.25452/figshare.plus.c.6773925, and Ochi et al., Sci Data 11, 330 (2024).
Licensed under CC BY 4.0, https://creativecommons.org/licenses/by/4.0/.
Changes: subset of devices/slides only; files are unmodified; see license.md "Changes made".
Not endorsed by the PLISM authors.
```

### Third-party components

- Scanner and vendor names are trademarks of their owners and are used only to identify devices.

### If you reuse the data

Keep the attribution, link to CC BY 4.0, and cite the PLISM paper and dataset (see
[Citation for attribution](#citation-for-attribution)).

## Citation for attribution

Cite the PLISM paper and dataset (BibTeX in the [README](README.md#citation)):

- Ochi, M., Komura, D., Onoyama, T. et al. Registered multi-device/staining histology image
  dataset for domain-agnostic machine learning models. *Scientific Data* 11, 330 (2024).
  https://doi.org/10.1038/s41597-024-03122-5
- Ochi, M., Komura, D., Onoyama, T., Ishikawa, S. Pathology Images of Scanners and Mobilephones
  (PLISM) Dataset. Figshare+ (2023). https://doi.org/10.25452/figshare.plus.c.6773925
