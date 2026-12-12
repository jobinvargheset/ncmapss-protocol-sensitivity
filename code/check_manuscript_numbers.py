"""Recomputes the numbers quoted in the manuscript from the result tables (no model is trained).
Also gives two descriptive sensitivity checks added at revision: the ANOVA without the leaky split,
and the ranking-relevant verdict at thresholds 0.04 and 0.06. Usage: python code/check_manuscript_numbers.py"""
import numpy as np, pandas as pd
R = "kaggle_output/results/"
cat = ["ds", "split", "cap", "points", "truth", "metric", "model"]
d = pd.read_csv(R + "metrics_long.csv", usecols=cat + ["L", "seed", "value"], dtype={c: "category" for c in cat})
b = d[(d.points == "all") & (d.truth == "true") & (d.metric == "rmse")].copy(); b["y"] = np.log(b.value)

def anova(b):                                   # balanced design: sums of squares from group means
    g = b.y.mean(); ss = lambda c: ((b.groupby(c, observed=True).y.transform("mean") - g) ** 2).sum()
    S = {f: ss([f]) for f in ["ds", "model", "cap", "L", "split"]}
    I = {"model:" + f: ss(["model", f]) - S["model"] - S[f] for f in ["cap", "L", "split", "ds"]}
    res = ((b.y - g) ** 2).sum() - sum(S.values()) - sum(I.values())
    return {k: round(float(v / (v + res)), 3) for k, v in {**S, **I}.items()}

print("ANOVA partial eta2, all splits (must match table_anova.csv):", anova(b))
print("ANOVA partial eta2, without the leaky split:", anova(b[b.split != "leaky"]))
p = pd.read_csv(R + "table_primary.csv").set_index("factor").mean_excess_discord
for t in (0.04, 0.05, 0.06): print("threshold", t, [f for f in p.index if p[f] >= t and f != "split_leaky"])
r = b[(b.cap == "none") & (b.L == 15)]
o = r[r.split == "official"].groupby(["ds", "model"], observed=True).value
print("R0 mean RMSE\n", o.mean().unstack().round(2).to_string()); print("R0 seed SD\n", o.std().unstack().round(2).to_string())
print("mean over sub-datasets\n", r.groupby(["split", "ds", "model"], observed=True).value.mean().groupby(["split", "model"], observed=True).mean().unstack().round(2).to_string())
l = d[(d.points == "late") & (d.truth == "true") & (d.metric == "rmse") & (d.split == "official") & (d.cap == "none") & (d.L == 15)]
m = l.groupby(["ds", "model"], observed=True).value.mean().unstack(); print("late:", m.mean().round(2).to_dict(), m.T.idxmin().to_dict())

# Post-hoc control (cycle number as an input; DEVIATIONS.md D1)
from scipy.stats import wilcoxon
c = pd.read_csv("kaggle_output_control/results_ctrl/ctrl_metrics.csv"); c = c[(c.metric == "rmse") & (c.truth.astype(str).str.lower() == "true")]
for pt in ("all", "late"):
    q = c[c.points == pt]; t = q.groupby(["ds", "model"]).value.mean().unstack(); s = q.pivot_table(index=["ds", "seed"], columns="model", values="value")
    print("control", pt, t.mean().round(2).to_dict())
    for m in ("etr_cyc", "lgbm_cyc"):
        g = t[m[:-4]] - t[m]
        print(" ", m, "median diff", round(float((t[m] - t.age).median()), 3), "p", round(float(wilcoxon(t[m], t.age).pvalue), 3), "sub-datasets won", int((t[m] < t.age).sum()),
              "seed-level", int((s[m] < s.age).sum()), "gain over plain", round(float(g.min()), 2), round(float(g.max()), 2))
