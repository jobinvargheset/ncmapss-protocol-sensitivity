"""Supplementary tables S1-S8 from the saved results -> supp.json. Run from the PM-07 folder with the pdm venv."""
import json, hashlib, os, sys, re
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
R = "kaggle_output/results/"; T = []
DS = ["DS01", "DS02", "DS03", "DS04", "DS05", "DS06", "DS07", "DS08a", "DS08c"]
N = {"age": "Age", "ridge": "Ridge", "etr": "ExtraTrees", "lgbm": "LightGBM", "mlp": "MLP", "cnn": "1-D CNN", "gru": "GRU"}
F = {"split": "Unit split (official vs grouped)", "points": "Scored test points", "L": "Window length", "metric": "Metric", "cap": "RUL cap", "truth": "Capped vs true truth", "split_leaky": "Leaky vs grouped split"}
add = lambda cap, head, rows, widths=None: T.append(dict(caption=cap, head=head, rows=[[str(c) for c in r] for r in rows], widths=widths))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()

# S1
rows = []
for line in open("data/SOURCES.md", encoding="utf-8"):
    m = re.match(r"\| (N-CMAPSS_\S+\.h5) \| ([\d,]+) \| `([0-9a-f]{64})` \|", line)
    if m: rows.append(m.groups())
assert len(rows) == 9
for f in ("PREREGISTRATION.md", "code/pm07.py", "code/pm07_cyclectrl.py"): rows.append((os.path.basename(f), f"{os.path.getsize(f):,}", sha(f)))
add("SHA-256 checksums of the data files, the analysis plan (PREREGISTRATION.md), the main code (pm07.py) and the post-hoc control (pm07_cyclectrl.py).", ["File", "Bytes", "SHA-256"], rows, [5.0, 3.0, 12.5])

# S2 search spaces and selected values
sys.path.insert(0, "code")
src = open("code/pm07.py", encoding="utf-8").read(); ns = {}
exec(src[src.index("SPACES = {"):src.index("\n}\n", src.index("SPACES = {")) + 3], ns); SP = ns["SPACES"]
sel = {}
for f in os.listdir(R + "tuning"):
    if f.endswith(".json"):
        j = json.load(open(R + "tuning/" + f)); k = f[:-5].split("__"); ds, m = (k[0], k[1]) if k[0] in DS else (k[1], k[0])
        sel[(m, ds)] = j.get("best_cfg") or j.get("cfg") or j.get("best")
fmt = lambda v: "none" if v is None else (f"{v:.3g}" if isinstance(v, float) else str(v))
rng = lambda s: (f"log-uniform {s[1]:g}–{s[2]:g}" if s[0] == "log" else f"uniform {s[1]:g}–{s[2]:g}" if s[0] == "uniform" else "{" + ", ".join(fmt(x) for x in s[1]) + "}")
rows = []
for m in SP:
    for h in SP[m]: rows.append([N[m], h, rng(SP[m][h])] + [fmt(sel[(m, d)][h]) for d in DS])
add("Random-search spaces (12 trials per model and sub-dataset) and the selected values.", ["Model", "Hyperparameter", "Space"] + DS, rows, [2.0, 3.2, 3.9] + [1.7] * 9)

# S3 per sub-dataset excess
p = pd.read_csv(R + "table_primary_per_ds.csv").pivot(index="factor", columns="ds", values="excess_discord")
add("Excess discordance ΔD per factor and sub-dataset.", ["Factor"] + DS, [[F[f]] + [f"{p.loc[f, d]:.3f}" for d in DS] for f in F], [5.4] + [1.7] * 9)

# S4 level pairs
l = pd.read_csv(R + "table_level_pairs.csv"); nm = {"alpha_lambda": "α-λ accuracy", "ph": "prognostic horizon", "rmse": "RMSE", "mae": "MAE", "nasa": "NASA", "phm21": "PHM 2021", "trunc": "truncation"}
fn = {"split": "Unit split", "points": "Scored points", "L": "Window (cycles)", "metric": "Metric", "cap": "RUL cap", "truth": "Truth"}
rows = []
for f in fn:
    for _, r in l[l.factor == f].sort_values("mean_excess", ascending=False).iterrows():
        a, b = [s.strip() for s in r.pair.split("<->")]; rows.append([fn[f], f"{nm.get(a, a)} vs {nm.get(b, b)}", *[f"{v + 0.0 if abs(v) >= 5e-4 else 0.0:.3f}".replace("-", "−") for v in (r.mean_excess, r.min_ds, r.max_ds)]])
add("Excess discordance by pair of factor levels: mean, minimum and maximum over the nine sub-datasets (descriptive).", ["Factor", "Levels compared", "Mean", "Min", "Max"], rows, [3.4, 6.6, 2, 2, 2])

# S5 R0 all models
d = pd.read_csv(R + "metrics_long.csv", usecols=["ds", "split", "cap", "L", "model", "points", "truth", "metric", "value"])
q = d[(d.split == "official") & (d.cap == "none") & (d.L == 15) & (d.points == "all") & (d.truth.astype(str).str.lower() == "true") & (d.metric == "rmse")].groupby(["ds", "model"]).value.agg(["mean", "std"])
O = ["age", "gru", "etr", "lgbm", "cnn", "ridge", "mlp"]
add("RMSE (cycles) at the reference protocol R0: mean (standard deviation) over ten seeds, all seven pre-specified models.", ["Sub-dataset"] + [N[m] for m in O],
    [[s] + [f"{q.loc[(s, m), 'mean']:.2f} ({q.loc[(s, m), 'std']:.2f})" for m in O] for s in DS], [2.6] + [2.8] * 7)

# S6 Bayes
b = pd.read_csv(R + "table_bayes_winner.csv"); pr = lambda s: {"R0": "R0 (reference)"}.get(s, s.replace("L=", "window = ").replace("alpha_lambda", "α-λ accuracy").replace("ph", "prognostic horizon") if s == "metric=ph" or "alpha" in s else s.replace("L=", "window = ").replace("phm21", "PHM 2021").replace("mae", "MAE").replace("nasa", "NASA").replace("points=trunc", "points = truncation").replace("points=late", "points = late life")).replace("=", " = ").replace("  ", " ").replace(" =  ", " = ").replace(",", ", ")
assert set(b.winner) == {"age"} and set(b.runner_up) == {"gru"}
add("Bayesian signed-rank test of the age baseline (best at R0) against the GRU (runner-up at R0) under R0 and each single-factor change. Relative advantage: mean over sub-datasets and seeds of the difference divided by the GRU's score; positive values favour the age baseline. P: posterior probability that the age baseline is better by more than 1 %.",
    ["Protocol", "Relative advantage", "P(age baseline better)"], [[pr(r.protocol), f"{r.mean_rel_diff:+.3f}".replace("-", "−"), ("> 0.999" if r.p_winner_better > 0.999 else "< 0.001" if r.p_winner_better < 0.001 else f"{r.p_winner_better:.2f}")] for r in b.itertuples()], [7, 4, 5])

# S7 best counts
t = pd.read_csv(R + "table_friedman.csv"); ct = pd.crosstab([t.split, t.points], t.best); rows = []
for s in ("official", "grouped", "leaky"):
    for k, kn in (("all", "all cycles"), ("trunc", "truncation"), ("late", "late life")): rows.append([s, kn] + [int(ct.loc[(s, k)].get(m, 0)) for m in O] + [int(ct.loc[(s, k)].sum())])
rows.append(["All", ""] + [int((t.best == m).sum()) for m in O] + [len(t)]); assert len(t) == 1008
add("Number of evaluation protocols in which each model had the best mean rank over the nine sub-datasets. Ties (74 protocols) are credited to the model listed first in Table 3 of the article; counting every tied model gives age 169, ExtraTrees 365, LightGBM 260, 1-D CNN 211 and GRU 80.", ["Split", "Scored points"] + [N[m] for m in O] + ["Total"], rows, [2.2, 2.8] + [2.1] * 8)

# S8 ANOVA
x = d[(d.points == "all") & (d.truth.astype(str).str.lower() == "true") & (d.metric == "rmse")].copy(); x["y"] = np.log(x.value)
def anova(b):
    g = b.y.mean(); ss = lambda c: ((b.groupby(c).y.transform("mean") - g) ** 2).sum()
    S = {f: ss([f]) for f in ["ds", "model", "cap", "L", "split"]}; I = {"model:" + f: ss(["model", f]) - S["model"] - S[f] for f in ["cap", "L", "split", "ds"]}
    res = ((b.y - g) ** 2).sum() - sum(S.values()) - sum(I.values()); return {k: v / (v + res) for k, v in {**S, **I}.items()}
A, B = anova(x), anova(x[x.split != "leaky"]); ref = pd.read_csv(R + "table_anova.csv").set_index("term").partial_eta2
for k, r in {"ds": "C(ds)", "model": "C(model)", "cap": "C(cap)", "L": "C(L)", "split": "C(split)", "model:cap": "C(model):C(cap)", "model:L": "C(model):C(L)", "model:split": "C(model):C(split)", "model:ds": "C(ds):C(model)"}.items(): assert abs(A[k] - ref[r]) < 1e-3, k
an = {"split": "Split", "ds": "Sub-dataset", "cap": "RUL cap", "model": "Model", "L": "Window length", "model:ds": "Model × sub-dataset", "model:split": "Model × split", "model:L": "Model × window", "model:cap": "Model × cap"}
add("Analysis of variance of log RMSE (all cycles, true RUL): partial η². The right-hand column (without the leaky split) was added after the primary analysis and is descriptive.", ["Term", "All three splits (pre-specified)", "Without the leaky split"], [[an[k], f"{A[k]:.3f}", f"{B[k]:.3f}"] for k in an], [6, 5, 5])
json.dump(T, open("submission_RESS/_build/supp.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for i, t in enumerate(T, 1): print(f"S{i}", len(t["rows"]), "rows;", t["rows"][0])
