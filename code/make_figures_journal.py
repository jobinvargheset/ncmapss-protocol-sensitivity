"""Journal figures (vector PDF + 600 dpi PNG) from the saved results. No new statistics.
Usage: python code/make_figures_journal.py <out dir>"""
import sys, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R, O = "kaggle_output/results/", sys.argv[1]; os.makedirs(O, exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "axes.edgecolor": "#555555", "xtick.color": "#333333", "ytick.color": "#333333", "pdf.fonttype": 42})
BLUE, ORANGE, INK, GREY = "#2a78d6", "#c2410c", "#222222", "#8a8a8a"
N = {"age": "Age baseline", "ridge": "Ridge", "etr": "ExtraTrees", "lgbm": "LightGBM", "mlp": "MLP", "cnn": "1-D CNN", "gru": "GRU"}
def save(f, n):
    f.savefig(f"{O}/{n}.pdf", bbox_inches="tight", pad_inches=0.03); f.savefig(f"{O}/{n}.png", dpi=1000, bbox_inches="tight", pad_inches=0.03); plt.close(f)

# Figure 1: primary outcome
p = pd.read_csv(R + "table_primary.csv").set_index("factor").loc[["split", "points", "L", "metric", "cap", "truth", "split_leaky"]]
lab = ["Unit split (official vs grouped)", "Scored test points", "Window length", "Metric", "RUL cap", "Capped vs true truth", "Leaky vs grouped split"]
f, ax = plt.subplots(figsize=(5.5, 2.7)); y = np.array([7, 6, 5, 4, 3, 2, 0.6]); m = 100 * p.mean_excess_discord.to_numpy()
ax.axvline(5, color=GREY, ls=(0, (4, 3)), lw=0.9, zorder=1); ax.text(5.15, 7.62, "5 % threshold", color="#555555", fontsize=7.5, va="center")
for k, fac in enumerate(p.index):
    c = ORANGE if fac == "split_leaky" else BLUE; rel = bool(p.ranking_relevant.iloc[k])
    ax.plot([100 * p.ci_lo.iloc[k], 100 * p.ci_hi.iloc[k]], [y[k]] * 2, color=c, lw=1.6, solid_capstyle="round", zorder=2)
    ax.plot(m[k], y[k], "D" if fac == "split_leaky" else "o", ms=6.5, mfc=c if (rel or fac == "split_leaky") else "white", mec=c, mew=1.4, zorder=3)
    ax.text(100 * p.ci_hi.iloc[k] + 0.35, y[k], f"{m[k]:.1f}", va="center", fontsize=7.5, color=INK)
ax.set_yticks(y); ax.set_yticklabels(lab); ax.set_ylim(0, 8); ax.set_xlim(0, 16.5); ax.tick_params(axis="y", length=0)
ax.axhline(1.3, color="#dddddd", lw=0.6); ax.set_xlabel("Model pairs reversed beyond seed noise (%)"); save(f, "Figure_1")

# Figure 2: level pairs, grouped by factor
lp = pd.read_csv(R + "table_level_pairs.csv"); nm = {"alpha_lambda": "α-λ", "ph": "PH", "rmse": "RMSE", "mae": "MAE", "nasa": "NASA", "phm21": "PHM 2021", "trunc": "truncation",
      "5": "5", "15": "15", "30": "30", "50": "50", "80": "80"}
groups = [("split", "Unit split"), ("points", "Scored points"), ("L", "Window (cycles)"), ("metric", "Metric"), ("cap", "RUL cap"), ("truth", "Truth")]
f, ax = plt.subplots(figsize=(5.9, 6.6)); y0, yt, yl = 0, [], []
for g, t in groups:
    q = lp[lp.factor == g].sort_values("mean_excess", ascending=False)
    ax.text(-2.4, y0, t, fontweight="bold", fontsize=8.5, va="center", ha="right", transform=ax.transData); y0 -= 1
    for _, r in q.iterrows():
        a, b = [s.strip() for s in r.pair.split("<->")]
        ax.plot([100 * r.min_ds, 100 * r.max_ds], [y0, y0], color="#b9c4d2", lw=2.6, solid_capstyle="round"); ax.plot(100 * r.mean_excess, y0, "o", ms=4.6, color=BLUE)
        yt.append(y0); yl.append(f"{nm.get(a, a)} vs {nm.get(b, b)}"); y0 -= 1
    y0 -= 0.35
ax.axvline(0, color="#555555", lw=0.6); ax.axvline(5, color=GREY, ls=(0, (4, 3)), lw=0.9)
ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=7.5); ax.tick_params(axis="y", length=0); ax.set_ylim(y0 + 0.6, 1)
ax.set_xlabel("Model pairs reversed beyond seed noise (%)"); save(f, "Figure_2")

# Figure 3: critical-difference diagram at R0
t = pd.read_csv(R + "table_friedman.csv"); t = t[(t.split == "official") & (t.cap == "none") & (t.L == 15) & (t.points == "all") & (t.truth.astype(str).str.lower() == "true") & (t.metric == "rmse")].iloc[0]
rk = sorted(((t["rank_" + k], N[k]) for k in N)); cd = float(t.cd)
f, ax = plt.subplots(figsize=(5.5, 2.35)); ax.set_xlim(-1.2, 9.2); ax.set_ylim(-3.6, 1.6); ax.axis("off")
ax.plot([1, 7], [0, 0], color=INK, lw=1)
for k in range(1, 8): ax.plot([k, k], [0, 0.12], color=INK, lw=1); ax.text(k, 0.2, str(k), ha="center", va="bottom", fontsize=8)
ax.plot([1, 1 + cd], [1.05, 1.05], color=INK, lw=1.2)
for x in (1, 1 + cd): ax.plot([x, x], [0.97, 1.13], color=INK, lw=1.2)
ax.text(1 + cd / 2, 1.17, f"Critical difference = {cd:.1f}", ha="center", fontsize=7.8)
h = (len(rk) + 1) // 2
for i, (r, n) in enumerate(rk):
    left = i < h; yy = -1.25 - 0.62 * (i if left else len(rk) - 1 - i); xe = 0.7 if left else 7.3
    ax.plot([r, r, xe], [0, yy, yy], color=ORANGE if n == N["age"] else "#555555", lw=1)
    ax.text(xe + (-0.1 if left else 0.1), yy, f"{n} ({r:.1f})", ha="right" if left else "left", va="center", fontsize=8, fontweight="bold" if n == N["age"] else "normal")
bars, last = [], -1                                                   # maximal groups within one critical difference
for i in range(len(rk)):
    j = max(k for k in range(len(rk)) if rk[k][0] - rk[i][0] < cd)
    if j > last and j > i: bars.append((rk[i][0], rk[j][0])); last = j
for k, (a, b) in enumerate(bars): ax.plot([a - 0.06, b + 0.06], [-0.28 - 0.24 * k] * 2, color=INK, lw=3, solid_capstyle="round")
print("CD bars:", bars); save(f, "Figure_3")

# Figure 4: RMSE per sub-dataset, three splits
d = pd.read_csv(R + "metrics_long.csv", usecols=["ds", "split", "cap", "L", "model", "points", "truth", "metric", "value"])
d = d[(d.cap == "none") & (d.L == 15) & (d.points == "all") & (d.truth.astype(str).str.lower() == "true") & (d.metric == "rmse")].groupby(["split", "ds", "model"]).value.mean().reset_index()
order = ["age", "etr", "gru", "lgbm", "cnn", "ridge", "mlp"]; f, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
for ax, s, tt in zip(axs, ["official", "grouped", "leaky"], ["Official split (R0)", "Grouped split", "Leaky split"]):
    for k, m in enumerate(order):
        v = d[(d.split == s) & (d.model == m)].sort_values("ds").value.to_numpy(); x = k + np.linspace(-0.24, 0.24, len(v)); a = m == "age"
        ax.plot(x, v, "s" if a else "o", ms=3.9, color=ORANGE if a else BLUE, alpha=0.85, mew=0, zorder=3); ax.plot([k - 0.34, k + 0.34], [np.median(v)] * 2, color=INK, lw=1.4, zorder=4)
    ax.set_xticks(range(7)); ax.set_xticklabels([N[m].replace(" baseline", "") for m in order], rotation=50, ha="right", rotation_mode="anchor", fontsize=7.8)
    ax.set_title(tt, fontsize=8.8, loc="left"); ax.set_ylim(0, 30); ax.yaxis.grid(True, color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
axs[0].set_ylabel("RMSE (cycles)"); f.tight_layout(w_pad=1.2); print("above axis:", d[d.value > 30].round(1).values.tolist()); save(f, "Figure_4")

# Graphical abstract (optional at RESS)
m = 100 * p.mean_excess_discord.to_numpy(); f, ax = plt.subplots(figsize=(6.64, 2.66)); lb = lab[:6]; yy = np.arange(6)[::-1]
ax.barh(yy, m[:6], height=0.55, color=[BLUE] * 4 + ["#a9b4c2"] * 2); ax.axvline(5, color=GREY, ls=(0, (4, 3)), lw=1)
for a, b in zip(m[:6], yy): ax.text(a + (0.18 if 4.5 < a < 5 else 0.1), b, f"{a:.1f}", va="center", fontsize=8.5)
ax.set_yticks(yy); ax.set_yticklabels(lb, fontsize=9); ax.tick_params(axis="y", length=0); ax.set_xlim(0, 8.6); ax.set_xlabel("Model pairs reversed beyond seed noise (%)", fontsize=8.5)
ax.set_title("One change in the evaluation protocol reorders RUL models\n7 models, 9 N-CMAPSS sub-datasets, 10 seeds, 22,680 fits", loc="left", fontsize=9.5); f.tight_layout(); save(f, "Graphical_abstract")
