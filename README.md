# Validation audit of the ConvSpec glucose SVR (code for the Matters Arising)

Reanalysis of the publicly released glucose spectra and SVR pipeline of Yao et al., "Optical convolutional spectrometer",
Nature Photonics 20, 664-672 (2026), doi:10.1038/s41566-026-01891-6.

## How to cite

If you use this code, the group assignments or the results in this repository, please cite the accompanying Matters Arising:

> Ghamari, M. Glucose prediction accuracy in optical convolutional spectroscopy depends on spectral overlap. Matters Arising on Yao, C. et al., *Nature Photonics* **20**, 664–672 (2026). Manuscript in submission to *Nature Photonics* (2026).

Please also cite the original study, whose spectra and preprocessing code this analysis uses:

> Yao, C. et al. Optical convolutional spectrometer. *Nature Photonics* **20**, 664–672 (2026). https://doi.org/10.1038/s41566-026-01891-6

The citation will be updated with the final reference and DOI after publication. GitHub's "Cite this repository" button uses `CITATION.cff`.

## Inputs (not included)
Clone https://github.com/GlitterinTechRnD/ConvSpec next to this repository folder, so that the two folders sit side by side (../ConvSpec relative to this README) and check out commit
706ac03567cc6897f588cd69a72893eeb8c5218e. Used: Blood_glucose_spectral_datasets_multi_participents.xlsx
(SHA-256 a2d59e0316f201a293340a86591ab7fe806c2698e184385465e760b2f7b94f3e) and AnalyticsFunctions.py, imported by the
analysis scripts. Both are under the authors' academic non-commercial licence and are not redistributed here.

## Setup
    git clone https://github.com/arash1602/ConvSpec-Glucose-Validation.git
    git clone https://github.com/GlitterinTechRnD/ConvSpec.git && (cd ConvSpec && git checkout 706ac03567cc6897f588cd69a72893eeb8c5218e)
    python -m pip install -r ConvSpec-Glucose-Validation/requirements.txt   # tested with Python 3.10.12 (runtime.txt)

## Run order (any working directory; scripts resolve paths themselves)
1. python prepare_data.py            -> X.npy, y.npy in this folder (checks the data file hash)
2. python make_groups.py             -> groups/grp_*.npy (label-free groupings and the size-matched random control; deterministic;
                                        computed on all unlabelled spectra before any split, without glucose values)
3. python audit2.py published 40     -> results/res2_published.json   (SPXY split as released; 3 Optuna seeds)
   python audit2.py label 40         -> results/res2_label.json       (groups = identical reference value; 5 seeds)
   python audit2.py knn1 40          -> results/res2_knn1.json
   python audit3.py <grouping> 40    -> results/res3_<grouping>.json, grouping in
                                        knn1_corr, knn1_snv_deriv, knn1_pca20, complete_thr95, random_size_matched
4. python distribution_check.py      -> results/distribution_check.json (Supplementary Table 3)
5. python nn_distance.py             -> results/nn_distance_points.csv
   python nn_distance_ci2.py         -> printed intervals (saved copy: results/nn_distance_ci2.txt; Supplementary Table 2, sections A-C)
6. python sensitivity_checks.py      -> results/sensitivity_checks.json (Supplementary Table 2 reweighted row and section D;
                                        Supplementary Table 4)
7. python fig1_main.py               -> results/Fig1_main.pdf/.png (manuscript Figure 1) and results/fig1_main_values.csv
                                        (every plotted value; Table 1 and Supplementary Table 1)
   python sfig1.py                   -> results/SFig1.pdf/.png (Supplementary Fig. 1)

Legacy outputs (earlier figure versions, not used in the manuscript): fig1.py -> results/Fig1.*, results/fig1_rows.csv;
fig1_simple.py -> results/Fig1_simple.*.
Each SVR design takes a few minutes on a laptop. results/ already holds the outputs used in the manuscript.

## Verification (7 December 2026)
From a fresh copy of this archive and a fresh clone of ConvSpec at the commit above: make_groups.py reproduced all six
group files exactly; fig1.py, nn_distance_ci2.py and distribution_check.py reproduced fig1_rows.csv, the interval output
and distribution_check.json exactly; refitting all eight SVR designs (38 reported final evaluation runs) reproduced identical test sets, tuned parameters and
predictions (environment in requirements.txt and runtime.txt). Runs used 40 Optuna trials (released default 100).
Details: results/verification_log.txt.

## Additions (10 December 2026): figure and sensitivity checks

- `fig1_main.py` draws the four-panel Figure 1 (`results/Fig1_main.pdf/.png`) and writes every plotted value to `results/fig1_main_values.csv`. (`fig1.py` and `fig1_simple.py` are legacy versions of the figure, kept for reference.)
- `sfig1.py` draws Supplementary Fig. 1 (`results/SFig1.pdf/.png`) from `results/nn_distance_ci2.txt` and `results/sensitivity_checks.json`; run it after `nn_distance_ci2.py` and `sensitivity_checks.py`.
- `sensitivity_checks.py` writes `results/sensitivity_checks.json` and prints: (1) improvements against the training-set median; (2) an independent scikit-learn re-implementation of the nearest-neighbour lookup with a label-permutation control; (3, 4) the distance balance inside the matched band and the distance-reweighted estimate; (5) a summary of the 100-trial tuning runs; (6) direct bootstrap contrasts between groups, resampling reference-value clusters jointly.
- The 100-trial runs in `results/tuning100/` were produced with the same scripts, using 100 Optuna trials:
  `python3 audit2.py published 100` (copy `results/res2_published.json` to `results/tuning100/` before rerunning the 40-trial version), and, one split at a time, `SEEDS=<k> python3 audit3.py random_size_matched 100` and `SEEDS=<k> python3 audit3.py knn1 100` for k = 0–4. Setting `SEEDS` runs only that split and appends `_s<k>` to the output name; without it, `audit3.py` behaves exactly as before.
