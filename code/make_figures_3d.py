"""Figures 1, 6, 7, 8 and the graphical abstract (3D and map views) from the saved results. No new statistics.
Needs kaggle_output/results/cells (unzip results_pm07.zip). Usage: python code/make_figures_3d.py <out dir>"""
import sys, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.colors import LinearSegmentedColormap, to_rgb
R, O = "kaggle_output/results/", sys.argv[1]; os.makedirs(O, exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "font.size": 8.5, "axes.linewidth": 0.6, "pdf.fonttype": 42})
INK, MID = "#222222", "#666666"
MODELS = ["age", "ridge", "etr", "lgbm", "mlp", "cnn", "gru"]
N = {"age": "Age baseline", "etr": "ExtraTrees", "lgbm": "LightGBM", "cnn": "1-D CNN", "gru": "GRU"}
COL = {"age": "#d9480f", "etr": "#257de0", "lgbm": "#00b894", "cnn": "#5b2a86", "gru": "#f2c200"}   # passes all-pairs CVD check
LET = {"age": "A", "etr": "E", "lgbm": "L", "cnn": "C", "gru": "G"}; TXT = {"age": "white", "etr": "white", "lgbm": INK, "cnn": "white", "gru": INK}
def save(f, n):
    f.savefig(f"{O}/{n}.pdf", bbox_inches="tight", pad_inches=0.04); f.savefig(f"{O}/{n}.png", dpi=600, bbox_inches="tight", pad_inches=0.04); plt.close(f)
shade = lambda c, k: tuple(np.clip(np.array(to_rgb(c)) * k, 0, 1))
C30, S30 = np.cos(np.pi / 6), np.sin(np.pi / 6)
iso = lambda x, y, z, o=(0, 0), s=1.0: (o[0] + s * (x - y) * C30, o[1] + s * (-(x + y) * S30 + z))          # x right-down, y left-down, z up
def box(ax, x, y, z, dx, dy, dz, c, o, s, lw=0.5, ec="white", zo=2):
    P = lambda *v: iso(*v, o, s)
    ax.add_patch(Polygon([P(x, y + dy, z), P(x + dx, y + dy, z), P(x + dx, y + dy, z + dz), P(x, y + dy, z + dz)], fc=shade(c, 0.80), ec=ec, lw=lw, zorder=zo))
    ax.add_patch(Polygon([P(x + dx, y, z), P(x + dx, y + dy, z), P(x + dx, y + dy, z + dz), P(x + dx, y, z + dz)], fc=shade(c, 0.64), ec=ec, lw=lw, zorder=zo))
    ax.add_patch(Polygon([P(x, y, z + dz), P(x + dx, y, z + dz), P(x + dx, y + dy, z + dz), P(x, y + dy, z + dz)], fc=c, ec=ec, lw=lw, zorder=zo))
    return P(x + dx / 2, y + dy / 2, z + dz)

t = pd.read_csv(R + "table_friedman.csv"); t["truth"] = t.truth.astype(str).str.lower(); t["cap"] = t.cap.astype(str)
rk = t[["rank_" + m for m in MODELS]].to_numpy(); tie = np.isclose(rk, rk.min(1, keepdims=True))
t["tied"] = [[m for m, k in zip(MODELS, r) if k] for r in tie]; assert all(a[0] == b for a, b in zip(t.tied, t.best)) and set(t.best) <= set(COL)
CAPS, LS, SPL = ["none", "80", "50", "knee"], [5, 15, 30], ["official", "grouped", "leaky"]

# ---------- Figure 1: study design ----------
f, ax = plt.subplots(figsize=(7.4, 3.35)); ax.set_xlim(0, 15.4); ax.set_ylim(0, 7.0); ax.axis("off")
def head(x, n, s): ax.text(x, 6.75, n, ha="center", va="top", fontsize=9, fontweight="bold", color=INK); ax.text(x, 6.3, s, ha="center", va="top", fontsize=7.3, color=MID, linespacing=1.25)
def arrow(x0, x1, y=3.1): ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=11, lw=1.3, color=MID))
head(1.35, "N-CMAPSS", "9 sub-datasets")
for k in range(9):                                                                                     # nine stacked data slabs
    box(ax, 0, 0, k * 0.36, 1.35, 1.35, 0.27, ["#8fb4e3", "#6f9fdb"][k % 2], (1.35, 2.45), 0.82, zo=2 + k)
ax.text(1.35, 0.72, "14 sensors,\none vector per flight", ha="center", va="top", fontsize=7.3, color=INK)
arrow(2.62, 3.12, 5.35)
head(5.55, "36 training protocols", "split × RUL cap × window"); o, s = (5.55, 4.1), 0.60; g = 0.16                  # the cube
base = {"official": "#3f7fcf", "grouped": "#8fb4e3", "leaky": "#b4bbc4"}
for kz, sp in enumerate(["leaky", "grouped", "official"]):
    for i in range(4):
        for j in range(3): box(ax, i * (1 + g), j * (1 + g), kz * (1 + g) - 1.6, 1, 1, 1, "#d9480f" if (sp == "official" and i == 0 and j == 1) else base[sp], o, s, lw=0.4, zo=3 + 20 * kz + i + j)
    q = iso(0, 3 * (1 + g), kz * (1 + g) - 1.1, o, s); ax.text(q[0] - 0.1, q[1], sp, ha="right", va="center", fontsize=7.3, color=INK)
for i, c in enumerate(["none", "80", "50", "knee"]):
    q = iso(i * (1 + g) + 0.5, 3 * (1 + g), -1.6, o, s); ax.text(q[0] - 0.08, q[1] - 0.12, c, ha="center", va="top", fontsize=6.8, color=INK)
for j, c in enumerate([5, 15, 30]):
    q = iso(4 * (1 + g), j * (1 + g) + 0.5, -1.6, o, s); ax.text(q[0] + 0.10, q[1] - 0.12, c, ha="center", va="top", fontsize=6.8, color=INK)
q = iso(2.3, 3.45, -1.6, o, s); ax.text(q[0] - 0.80, q[1] - 0.50, "RUL cap", ha="center", va="top", fontsize=7.3, color=MID); q = iso(4.6, 1.7, -1.6, o, s); ax.text(q[0] + 0.62, q[1] - 0.36, "window\n(cycles)", ha="center", va="top", fontsize=7.3, color=MID, linespacing=1.1)
ax.add_patch(Rectangle((4.05, 0.02), 0.2, 0.2, fc="#d9480f", ec="none")); ax.text(4.35, 0.12, "reference protocol R0", fontsize=7.3, va="center", color=INK)
arrow(8.0, 8.5)
head(9.6, "7 models", "× 10 seeds = 22,680 fits")
for k, n in enumerate(["Age baseline", "Ridge", "ExtraTrees", "LightGBM", "MLP", "1-D CNN", "GRU"]):
    y = 5.05 - 0.62 * k; ax.add_patch(FancyBboxPatch((8.7, y - 0.22), 1.8, 0.44, boxstyle="round,pad=0,rounding_size=0.1", fc="#fbe3d6" if k == 0 else "#e8effa", ec="none")); ax.text(9.6, y, n, ha="center", va="center", fontsize=7.5, color=INK)
arrow(10.65, 11.15)
head(13.35, "Up to 32 scorings each", "1,008 evaluation protocols")
for k, (a, b) in enumerate([("Scored points", "all · truncation · late life"), ("Truth", "true · capped"), ("Metric", "RMSE · MAE · NASA ·\nPHM 2021 · α-λ · PH")]):
    y = 4.85 - 0.98 * k; ax.text(11.45, y, a, fontsize=7.6, fontweight="bold", va="center", color=INK); ax.text(11.45, y - 0.18, b, fontsize=7.2, va="top", color=INK, linespacing=1.15)
ax.add_patch(FancyBboxPatch((11.3, 0.2), 4.0, 1.45, boxstyle="round,pad=0,rounding_size=0.12", fc="#f4f4f2", ec="none"))
ax.text(13.3, 0.925, "Question: does changing one\nchoice reverse model pairs more\noften than changing the seeds?", ha="center", va="center", fontsize=7.4, color=INK, linespacing=1.25)
save(f, "Figure_1")

# ---------- Figure 6: winner stacks ----------
LAY = [("all", "all cycles"), ("trunc", "truncation"), ("late", "late life")]
def stack(ax, sp, o, s, labels=True, fs=6.6, gap=3.95):
    g, n = 0.10, 0
    for kz, (pt, nm) in enumerate(LAY[::-1]):
        z = kz * gap
        for i, c in enumerate(CAPS):
            for j, L in enumerate(LS):
                q = t[(t.split == sp) & (t.cap == c) & (t.L == L) & (t.points == pt) & (t.truth == "true") & (t.metric == "rmse")]; assert len(q) == 1; w = q.iloc[0].tied; n += 1
                p = box(ax, i * (1 + g), j * (1 + g), z, 1, 1, 0.42, COL[w[0]], o, s, lw=0.4, zo=2 + 20 * kz + i + j); ax.text(*p, "=".join(LET[m] for m in w), ha="center", va="center", fontsize=fs - (1.2 if len(w) > 1 else 0), color=TXT[w[0]], fontweight="bold", zorder=20 + 20 * kz)
        if labels: q = iso(0, 3.3, z + 0.4, o, s); ax.text(q[0] - 0.12, q[1] + 0.25, nm, ha="right", va="center", fontsize=7.2, color=INK)
    for i, c in enumerate(CAPS): q = iso(i * (1 + g) + 0.5, 3.3, 0, o, s); ax.text(q[0] - 0.06, q[1] - 0.10, c, ha="center", va="top", fontsize=6.4, color=MID)
    for j, c in enumerate(LS): q = iso(4.4, j * (1 + g) + 0.5, 0, o, s); ax.text(q[0] + 0.10, q[1] - 0.10, c, ha="center", va="top", fontsize=6.4, color=MID)
    return n
def legend(ax, x, y, dx, fs=7.5):
    for k, m in enumerate(N): ax.add_patch(Rectangle((x + k * dx, y - 0.14), 0.3, 0.3, fc=COL[m], ec="none")); ax.text(x + k * dx + 0.15, y + 0.01, LET[m], ha="center", va="center", fontsize=6, fontweight="bold", color=TXT[m]); ax.text(x + k * dx + 0.4, y + 0.01, N[m], va="center", fontsize=fs, color=INK)
f, ax = plt.subplots(figsize=(7.3, 4.6)); ax.set_xlim(0, 14.6); ax.set_ylim(0, 9.2); ax.axis("off"); cnt = 0
for k, (sp, tt) in enumerate(zip(SPL, ["Official split", "Grouped split", "Leaky split"])):
    x = 2.75 + 4.75 * k; cnt += stack(ax, sp, (x, 2.95), 0.56, labels=(k == 0)); ax.text(x + 0.2, 8.15, tt, ha="center", fontsize=9, fontweight="bold", color=INK)
    ax.text(x - 1.0, 0.72, "RUL cap", ha="center", va="top", fontsize=7, color=MID); ax.text(x + 1.85, 0.87, "window", ha="center", va="top", fontsize=7, color=MID)
assert cnt == 108; legend(ax, 1.4, 8.9, 2.55); save(f, "Figure_6")

# ---------- Figure 7: map of all 1,008 evaluation protocols ----------
MET = [("rmse", "RMSE"), ("mae", "MAE"), ("nasa", "NASA"), ("phm21", "PHM 2021"), ("alpha_lambda", "α-λ"), ("ph", "PH")]
rows = [(p, tr, m, n) for p, _ in LAY for tr in ("true", "capped") for m, n in MET if not (p == "trunc" and m in ("alpha_lambda", "ph"))]
cols = [(s, c, L) for s in SPL for c in CAPS for L in LS]; K = {(r.split, r.cap, r.L, r.points, r.truth, r.metric): r.tied for r in t.itertuples()}
f, ax = plt.subplots(figsize=(7.3, 6.0)); used = 0; gx = lambda i: i + 0.55 * (i // 12) + 0.14 * (i // 3); yv, y, prev = [], 0.0, None
for r in rows:
    if prev: y += 1 + (0.7 if r[0] != prev[0] else 0.28 if r[1] != prev[1] else 0)
    yv.append(y); prev = r
for (p, tr, m, n), y in zip(rows, yv):
    for i, (s, c, L) in enumerate(cols):
        w = K.get((s, c, L, p, tr, m))
        if w is None: ax.add_patch(Rectangle((gx(i) + 0.04, y + 0.04), 0.92, 0.92, fc="#f1f1ef", ec="none")); continue
        used += 1; ax.add_patch(Rectangle((gx(i) + 0.04, y + 0.04), 0.92, 0.92, fc=COL[w[0]], ec="none")); ax.text(gx(i) + 0.5, y + 0.52, LET[w[0]], ha="center", va="center", fontsize=4.6, color=TXT[w[0]])
        if len(w) > 2: ax.add_patch(Polygon([(gx(i) + 0.04, y + 0.96), (gx(i) + 0.04, y + 0.5), (gx(i) + 0.5, y + 0.96)], fc=COL[w[2]], ec="white", lw=0.3))
        if len(w) > 1: ax.add_patch(Polygon([(gx(i) + 0.96, y + 0.04), (gx(i) + 0.96, y + 0.5), (gx(i) + 0.5, y + 0.04)], fc=COL[w[1]], ec="white", lw=0.3))
    ax.text(-0.25, y + 0.5, n, ha="right", va="center", fontsize=6.6, color=INK)
assert used == 1008
for p, nm in LAY:
    for tr in ("true", "capped"):
        v = [y for r, y in zip(rows, yv) if r[0] == p and r[1] == tr]; ax.text(-4.15, (v[0] + v[-1] + 1) / 2, f"{tr} RUL", rotation=90, ha="center", va="center", fontsize=6.8, color=MID)
    v = [y for r, y in zip(rows, yv) if r[0] == p]; ax.text(-5.3, (v[0] + v[-1] + 1) / 2, nm, rotation=90, ha="center", va="center", fontsize=8, fontweight="bold", color=INK)
for k, s in enumerate(SPL):
    ax.text((gx(12 * k) + gx(12 * k + 11) + 1) / 2, -2.75, ["Official split", "Grouped split", "Leaky split"][k], ha="center", fontsize=8.5, fontweight="bold", color=INK)
    for c in range(4): ax.text(gx(12 * k + 3 * c) + 1.5, -1.45, ("cap " + CAPS[c]) if CAPS[c] != "none" else "no cap", ha="center", fontsize=6.2, color=MID)
for i, (s, c, L) in enumerate(cols): ax.text(gx(i) + 0.5, -0.3, L, ha="center", fontsize=5.2, color=MID)
ax.text(-0.25, -0.3, "window", ha="right", fontsize=6.2, color=MID)
for k, m in enumerate(N): x = 1.5 + 7.6 * k; ax.add_patch(Rectangle((x, yv[-1] + 2.1), 1, 1, fc=COL[m], ec="none")); ax.text(x + 0.5, yv[-1] + 2.63, LET[m], ha="center", va="center", fontsize=5.5, color=TXT[m]); ax.text(x + 1.35, yv[-1] + 2.63, N[m], va="center", fontsize=7.5, color=INK)
ax.set_xlim(-5.8, gx(35) + 1.1); ax.set_ylim(yv[-1] + 3.3, -3.8); ax.axis("off"); save(f, "Figure_7")

# ---------- Figure 8: error surfaces at R0 ----------
DSS = ["DS01", "DS02", "DS03", "DS04", "DS05", "DS06", "DS07", "DS08a", "DS08c"]; X = {}
for m in ("age", "etr", "gru"):
    q = []
    for ds in DSS:
        z = np.load(f"{R}cells/{ds}__official__none__L15__{m}.npz", allow_pickle=True)
        for s in range(10): q.append(np.c_[z[f"y_{s}"], z[f"eol_{s}"], z[f"p_{s}"] - z[f"y_{s}"]])
    X[m] = np.concatenate(q).astype(float)
yy, ee = np.arange(0, 91, 2.5), np.arange(54, 99.1, 2.5); YY, EE = np.meshgrid(yy, ee); HY, HE = 4.0, 4.0
def surf(a):
    Z = np.full(YY.shape, np.nan)
    for i in range(YY.shape[0]):
        for j in range(YY.shape[1]):
            if YY[i, j] > EE[i, j] - 2: continue                                                        # RUL cannot exceed total life
            w = np.exp(-0.5 * ((a[:, 0] - YY[i, j]) / HY) ** 2 - 0.5 * ((a[:, 1] - EE[i, j]) / HE) ** 2); Z[i, j] = (w * a[:, 2]).sum() / w.sum()
    return Z
cm = LinearSegmentedColormap.from_list("d", ["#0b4a9e", "#5c97de", "#ededeb", "#ea7a6a", "#a8201a"]); V = 20; Zs = {m: surf(X[m]) for m in X}
for m in Zs: print(m, "surface", np.nanmin(Zs[m]).round(1), np.nanmax(Zs[m]).round(1), "range along RUL (median over lives)", np.median(np.nanmax(Zs[m], 1) - np.nanmin(Zs[m], 1)).round(1))
f = plt.figure(figsize=(7.5, 3.15)); norm = plt.Normalize(-V, V)
for k, (m, tt) in enumerate([("age", "Age baseline"), ("etr", "ExtraTrees"), ("gru", "GRU")]):
    ax = f.add_axes([0.02 + 0.325 * k, 0.12, 0.325, 0.86], projection="3d"); ax.computed_zorder = False; ax.patch.set_alpha(0); Z = Zs[m]
    ax.contourf(YY, EE, np.ma.masked_invalid(Z), levels=np.linspace(-V, V, 17), cmap=cm, norm=norm, offset=-32, alpha=0.75, extend="both", zorder=1)
    fc = cm(norm(np.nan_to_num(Z))); fc[np.isnan(Z)] = (1, 1, 1, 0)
    ax.plot_surface(YY, EE, Z, facecolors=fc, rstride=1, cstride=1, lw=0.25, edgecolor=(1, 1, 1, 0.55), antialiased=True, shade=False, zorder=3)
    ax.set_xlim(0, 90); ax.set_ylim(54, 99); ax.set_zlim(-32, 20); ax.set_zticks([-20, -10, 0, 10, 20]); ax.set_xticks([0, 30, 60, 90]); ax.set_yticks([60, 80, 100][:2] + [95]); ax.set_yticklabels(["60", "80", "95"])
    ax.view_init(24, -122); ax.tick_params(labelsize=6.3, pad=-3.2); ax.set_xlabel("True RUL (cycles)", fontsize=7, labelpad=-8); ax.set_ylabel("Engine life (cycles)", fontsize=7, labelpad=-8)
    if k == 0: ax.text2D(-0.035, 0.60, "Mean error (cycles)", transform=ax.transAxes, rotation=90, ha="center", va="center", fontsize=7)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis): a.pane.set_facecolor((0.975, 0.975, 0.97, 1)); a.pane.set_edgecolor("#dddddd"); a._axinfo["grid"].update(color="#dedede", linewidth=0.4)
    ax.set_title(tt, fontsize=9, fontweight="bold", y=0.97)
cax = f.add_axes([0.31, 0.065, 0.38, 0.028]); cb = f.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cm), cax=cax, orientation="horizontal"); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6.8, length=2)
cb.set_label("Mean error, predicted − true RUL (cycles): blue = too early, red = too late", fontsize=7.4, labelpad=2); save(f, "Figure_8")

# ---------- Graphical abstract ----------
f, ax = plt.subplots(figsize=(6.64, 3.55)); ax.set_xlim(0, 14.6); ax.set_ylim(0, 7.8); ax.axis("off")
ax.text(0.2, 7.6, "The protocol picks the winner", fontsize=13, fontweight="bold", va="top", color=INK); ax.text(0.2, 6.87, "Best remaining-useful-life model on N-CMAPSS under 108 of 1,008 evaluation protocols (RMSE)", fontsize=7.8, va="top", color=MID)
for k, (sp, tt) in enumerate(zip(SPL, ["Official split", "Grouped split", "Leaky split"])):
    x = 2.75 + 4.75 * k; stack(ax, sp, (x, 2.32), 0.44, labels=(k == 0), fs=5.4); ax.text(x + 0.15, 6.12, tt, ha="center", fontsize=8.5, fontweight="bold", color=INK)
legend(ax, 1.4, 0.2, 2.55, fs=7.5); save(f, "Graphical_abstract")
