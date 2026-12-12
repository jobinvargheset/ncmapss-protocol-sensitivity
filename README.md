# The protocol picks the winner: how evaluation choices reorder remaining-useful-life models on N-CMAPSS

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25116302.svg)](https://doi.org/10.5281/zenodo.25116302)

Code, analysis plan, all predictions and result tables. Author: Jobin Varghese (Villa College).

The study trains seven simple remaining-useful-life models on nine N-CMAPSS sub-datasets under 36 training protocols with ten seeds (22,680 fits), scores them in up to 32 ways, and measures how often one protocol choice reverses the order of two models beyond seed noise.

## Contents
| Path | What it is |
|---|---|
| `PREREGISTRATION.md` | Analysis plan, fixed on 11 December 2026 before any model was run on the real data. It was **not** deposited in a public registry; the article calls it a pre-specified analysis plan. |
| `DEVIATIONS.md` | Changes to the plan. The only one is a post-hoc control in which two sensor models also receive the cycle number. The "Step 2 referee review" named in `code/pm07_cyclectrl.py` was an internal, AI-assisted pre-submission review, not journal peer review. |
| `code/pm07.py` | Main experiment: preparation, tuning, training, statistics |
| `code/pm07_cyclectrl.py` | Post-hoc control |
| `code/level_pairs.py`, `code/check_manuscript_numbers.py`, `submission_RESS/_build/supp_tables.py` | Descriptive breakdown, number checks, supplementary tables |
| `code/make_figures_journal.py` | Figures 2–5 of the article |
| `code/make_figures_3d.py` | Figures 1 and 6–8 and the graphical abstract (needs the unpacked predictions) |
| `kaggle/` | Notebooks used for the runs (CPU only, four cores, about 2.4 hours for the main run) |
| `kaggle_output/results/` | Result tables of the main run |
| `kaggle_output/results_pm07.zip` | Everything the main run wrote: predictions (`cells/`), tuning trials (`tuning/`), all scores (`metrics_long.csv`) |
| `kaggle_output_control/` | Scores of the control run |

## Data
N-CMAPSS is not included. It is available from the NASA Prognostics Center of Excellence data repository; the copy used is named in `data/SOURCES.md` with the SHA-256 of every file. DS08d could not be read and was excluded in advance.

## Rebuild tables and figures (no training)
```
unzip -o kaggle_output/results_pm07.zip -d kaggle_output/results
python code/check_manuscript_numbers.py
python submission_RESS/_build/supp_tables.py
python code/make_figures_journal.py figures
python code/make_figures_3d.py figures
```

## Rerun the experiment
See `kaggle/HOW_TO_RUN.md`. Versions used: numpy 2.1.3, pandas 2.3.3, scikit-learn 1.6.1, lightgbm 4.6.0, torch 2.11.0 (CPU).

## Versions
- **1.0.1**: adds `code/make_figures_3d.py`; `make_figures_journal.py` renumbered to match the article; Table S7 caption states how ties are credited. Experiment code, predictions and results are unchanged.
- **1.0.0**: first release.

## Licence
MIT for the code. The data keep their own terms.
