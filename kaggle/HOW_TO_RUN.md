# PM-07: how to run on Kaggle (CPU session, no GPU quota)

Notebook: `kaggle/pm07_kaggle.ipynb` (built from `code/pm07.py` by `kaggle/make_notebook.py`; rebuild after editing the script).
Design: `PREREGISTRATION.md` (fixed 11 Dec 2026). Changes: `DEVIATIONS.md`.

## Before you start (once)
Nothing to join or accept. The data is the public Kaggle dataset `bishals098/nasa-cmapss-2-engine-degradation` (the same one PM-04 uses; licence field "U.S. Government Works"). No models are downloaded.

## Settings
1. Kaggle → **New Notebook** → File → **Import Notebook** → `kaggle/pm07_kaggle.ipynb`.
2. Right panel: **Accelerator: None** (CPU). **Internet: On** (only for `pip install baycomp`; with Internet off everything still runs, and the S5 Bayesian table will say "baycomp not installed").
3. **Add Input** → Datasets → `bishals098/nasa-cmapss-2-engine-degradation`.
4. **Save Version → Save & Run All (Commit)**. You can close the tab; it keeps running.

**It uses no GPU hours**, so it can run now, alongside PM-04/PM-05's GPU sessions. Kaggle CPU sessions have 4 CPUs, 30 GB RAM and a 12 h limit.

## Time (one session)
| Stage | What | Wall time |
|---|---|---|
| Install + versions | `pip install baycomp` | 1 min |
| Prepare | read 9 HDF5 files (~14 GB), cycle means, SHA-256 of each file | 10–25 min |
| Tuning | 12 trials × 6 models × 9 sub-datasets = 648 fits | 10–20 min |
| Cells | 9 sub-datasets × 36 training protocols × 7 models × 10 seeds = 22,680 fits (19,440 + Age baseline), 4 workers × 1 thread | **3.5–6 h** |
| Analysis | all scoring variants, primary test (200 seed half-splits), Friedman/Nemenyi, ANOVA, Bayes, figures | 15–40 min |
| Zip | | 1 min |

**Total: about 4.5–7 h, one session.** Basis: per-fit times measured on this PC at the real settings (40 epochs, 1 thread, `logs/probe_timing.json`): 0–2 s for Age/Ridge/ExtraTrees/LightGBM/MLP, up to 3.6 s for the CNN and 9.4 s for the GRU (L = 30, 40 epochs). Real sub-datasets have about 1–2× the cycles of the fake test file, and this PC's cores were shared with PM-01..03, so the range allows for both. The workers stop taking new work after **10.5 h**, so analysis and the zip always fit in the 12 h limit.

## While it runs
- The prepare cell prints one line per sub-dataset: dev/test unit counts, cycles, EOL range (roughly 50–100 cycles) and knee-RUL range. Expect 9 lines (DS01–DS07, DS08a, DS08c) plus a line saying whether the excluded DS08d file opens. If any file shows `missing`, stop and tell me.
- The launcher cell prints `tuning a/54  cells b/2268` every 5 minutes. The reference protocol R0 (official split, no cap, L = 15) runs first.

## If the session stops before all 2,268 cells are done (unlikely)
1. Open the same notebook → **Add Input** → **Your Work** → choose **this notebook's output** (the version that stopped). Keep the dataset attached.
2. Save & Run All again. Finished cells and tuning results are copied and skipped; a half-finished tuning job continues from its last finished trial.

## What to send back
Download **`results_pm07.zip`** from the Output tab (about 100–200 MB: predictions of every fit) and send it to me. I then fill in the checksums in `data/SOURCES.md` and write `RESULTS_SUMMARY.md`.

## What is in `results/`
| File | What |
|---|---|
| `SUMMARY.md` | primary table (excess ranking discordance per factor vs seed noise; Holm; top-1 flips), S1–S5 |
| `table_primary.csv`, `table_primary_per_ds.csv`, `fig_primary_excess.png` | primary test (H1); the `split_leaky` row is S4 |
| `table_friedman.csv`, `fig_cd_R0.png` | Friedman + Nemenyi per protocol, changes vs R0 |
| `table_effect_sizes.csv`, `table_anova.csv`, `table_bayes_winner.csv` | S2, S3, S5 |
| `table_main.csv`, `table_main_rmse_ci.csv`, `metrics_long.csv` | every metric per sub-dataset × protocol × model × seed; mean, SD, bootstrap CI |
| `cells/*.npz` + `.json` | predictions, truth, unit, cycle, knee of every fit; config, seconds and status per seed |
| `tuning/*.json` | all 12 trials per sub-dataset × model, chosen configuration, seconds |
| `data_manifest.json`, `run_log.txt`, `errors.txt`, `stdout_w*.txt` | SHA-256 and unit counts per file; logs |

## Checks already done (11 Dec 2026, this PC, 1 thread per process, ≤ 2 processes, `C:\venvs\pdm` + LightGBM from `C:\venvs\pm07_extra`)
Logs: `logs/smoke_local.log`, `logs/smoke_add3rd.log`, `logs/probe_timing.log/.json`; outputs in `results_smoke/results/`.
- **Whole pipeline** (`code/smoke_local.sh`, then `code/smoke_add3rd.sh`): fake HDF5 files with the real N-CMAPSS key layout (`A` = unit, cycle, Fc, hs; `W`, `X_s`, `Y`, `_dev/_test`) and realistic cycle counts (9 units, 55–92 cycles); 2 seeds, 2 trials, 4 epochs. Stage 1 stopped on a 2-minute time guard after 53 cells; stage 2 resumed and finished all 504 cells; a third file was then added and the resumed run finished all 756 cells. **0 failed jobs; no `errors.txt` was written.** Analysis produced every table and both figures: the primary test with Holm, top-1 flips and the S4 row, Friedman/Nemenyi with CD, effect sizes, ANOVA and the `baycomp` signed-rank table.
- **Timing probe** (`code/probe_timing.py`) at full settings, as above.
- **Not tested here:** the real N-CMAPSS files (no local copy; the key layout was taken from PM-04's check of the authors' example notebook), Kaggle itself, resuming from an attached Kaggle output, and the analysis at full size (10 seeds, 9 sub-datasets). Smoke numbers mean nothing (fake data).
