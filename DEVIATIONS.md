# PM-07: deviations from PREREGISTRATION.md
Each entry gives the date, what changed, why, and its likely effect. Report all of them in the paper's Methods/Limitations.

| ID | Date | Change | Reason | Expected effect on the claim |
|---|---|---|---|---|
| — | 11 Dec 2026 | none during the main run: all 22,680 pre-specified fits and analyses ran as planned | | |
| D1 | 12 Dec 2026 | **Added control, not pre-specified, designed after the main results were seen.** At R0 only (official split, no cap, L = 15, seeds 0–9, 9 sub-datasets), ExtraTrees and LightGBM were refitted with the current cycle number appended to the 57 window features (180 fits), reusing the configurations tuned in the main run (same budget, no re-tuning). The same run refits the age baseline and the plain ExtraTrees/LightGBM as a reproduction check. Code `code/pm07_cyclectrl.py`; Kaggle CPU kernel `jobinvarghese1/pm07-cycle-number-control`; output `kaggle_output_control/`. | Internal, AI-assisted pre-submission review by the author (issue M4; not journal peer review): the age baseline uses the cycle number, which the pre-specified sensor models never receive, so their loss to the age baseline at R0 may reflect that design choice | None on H1 (the primary analysis is unchanged). Affects only how the age-baseline result (second key finding) is worded; reported in the paper as a post-hoc control |

**Result (12 Dec 2026 run):** reproduction check exact (age identical; plain ExtraTrees/LightGBM within 2e-6 cycles). ExtraTrees + cycle mean RMSE 8.87 = age 8.87; lower on 6/9 sub-datasets (age ahead on DS02, DS04, DS08a); median diff −0.44, Wilcoxon p = 0.82; 49/90 seed-level wins. LightGBM + cycle 9.54 (3/9, p = 0.43). Cycle number lowered both models' RMSE on every sub-dataset by 0.6–6.2 cycles. Late-life scoring: ExtraTrees + cycle best on 7/9 (5.97 vs age 8.43). Reported in the paper §5.3 as a post-hoc control.

## Implementation notes (not deviations; written 11 Dec 2026, before any real run)
- **Window features:** "valid part" = the real-history steps of the window; padded steps are ignored. The fraction of real history is an extra feature (57 in total) and, for CNN/GRU, a mask channel. This is the only age information the learned models get.
- **CNN head** pools the last conv layer by mean and by its last time step (concatenated). **GRU** uses the last hidden state.
- **LightGBM** uses up to 2,000 trees with early stopping (50 rounds) on the validation units, inside every fit. Its tuning space covers learning rate, leaves etc.; the number of trees is set by early stopping, as for the neural models' epochs.
- **α-λ accuracy:** λ is taken as a fraction of the span of the scored points of a unit (first to last scored cycle). With "late" points this span is the last 30 cycles, so "late" α-λ is a late-life accuracy by construction.
- **Trunc points:** one point per test unit, drawn with `RandomState(4000 + seed)` in unit order; the same draw for every model and training protocol with that seed, so the draw does not favour one model.
- **Leaky split, scoring:** test windows of a unit are scattered over its life; trajectory metrics (α-λ, PH) use the scored points in cycle order.
- **Bayesian test (S5):** `baycomp.SignedRankTest.probs` on the pooled sub-dataset × seed relative differences (winner − runner-up, scaled by the runner-up's mean); ROPE ±1 %. This is the non-hierarchical signed-rank test; the pre-registration says "over sub-datasets × seeds", which this implements.
- **Primary test p-values:** one-sided Wilcoxon over 9 sub-datasets has a smallest possible p of 1/512 ≈ 0.002, so Holm over 6 factors can still reach 0.05.
