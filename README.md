# A minimum period ratio explains the spacing of compact multi-planet systems

Code and data for the paper "A Minimum Period Ratio Explains the Regular Spacing of Compact Multi-planet Systems and Predicts Where Missing Planets Lie" by Shailesh Shivakumar (submitted to The Astronomical Journal).

## Contents

- `scripts/`: analysis code. Files are numbered by work step (`w2` to `w36`). Shared helpers are in `common.py`, `geom.py`, `thg.py`, `rmt.py`, `parking.py`, `lcfetch.py` and `lcsearch.py`.
  - `w5_loo*.py`: leave-one-planet-out benchmark of the spacing laws.
  - `w14*.py`, `w20_soft_exclusion.py`, `w23_exclusion_scaling.py`: exclusion null model.
  - `w9_audit.py`: audit of published missing-planet predictions.
  - `w10_targets.py`, `w11_search.py`, `w18_vet.py`, `w22_inject.py`, `w35*_snr_calibration*.py`: targeted gap search, vetting, injection tests and per-star thresholds.
  - `w28` to `w34`: candidate vetting for TOI-173 and TOI-707 (centroids, Gaia neighbours, transit fits, TRICERATOPS, QLP check).
  - `w16_prereg_list.py`, `w21_prereg_doc.py`: pre-registered list of TESS gaps.
  - `w36_paper_figures.py`: paper figures.
- `data/predictions/`: published missing-planet predictions compiled for the audit, the rebuilt input planet lists they were made from (`*_inputs*.csv`), and the scripts that built them. `INDEX.csv` lists each table.
- `data/catalogs/`: snapshots of the input catalogues used (NASA Exoplanet Archive KOI cumulative and DR25, PSCompPars, TOI list, ExoFOP TOI and CTOI lists, Lissauer et al. 2024), downloaded 20 to 22 Dec 2026.
- `results/tables/`: benchmark scores, prediction tables (`w6_predictions_all.csv`), audit results (`w9_*`), search results (`w18_*`), yields (`w33_*`), threshold calibration (`w35_*`) and fit outputs.
- `results/tables/w16_prereg_tess.csv`: the pre-registered list of 78 TESS gaps with future sector coverage. `w21_prereg_tess_scored.csv` is the same list with scores.
- `results/archives/`: per-gap search outputs, null-model outputs and injection-test outputs (zip).

## Candidates reported in the paper

- TOI-173 (TIC 270341214): new candidate at P = 19.14549 d, Rp = 1.87 Re.
- TOI-707 (TIC 167342439): signal at P = 28.9880 d, independently recovered. It is SPOC TCE 00167342439-03 in the sector 1 to 96 multi-sector run.

## Running

Python 3 with numpy 1.26, scipy 1.13, pandas 2.3, astropy 7.2, lightkurve 2.6, wotan 2.1, batman 2.5, emcee 3.1, rebound 4.6, spock 2.1, triceratops 1.1 and matplotlib. Run scripts from `scripts/`. Light curves and SPOC target pixel files are downloaded from MAST by `lcfetch.py` and are not included. The SPOC multi-sector TCE lists are available from the MAST TESS bulk download page.

## Licence

Code is released under the MIT licence. Tables are released under CC BY 4.0. Tables compiled from published papers keep the credit due to those papers; please cite them as given in the manuscript.
