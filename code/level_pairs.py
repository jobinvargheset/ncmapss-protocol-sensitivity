"""Descriptive breakdown of the pre-registered primary quantity (excess ranking discordance) by LEVEL PAIR within each
factor, e.g. points all<->late. Same half-splits and formula as pm07.analyse(); written 11 Dec 2026 after the primary
analysis, for the manuscript text only (not a new hypothesis test). Usage: PM07_OUT=<results dir> python level_pairs.py"""
import itertools, numpy as np, pandas as pd, pm07 as P
df = pd.read_csv(f"{P.OUT}/metrics_long.csv")
df["oriented"] = np.where(df["metric"].isin(P.HIGHER_BETTER), -df["value"], df["value"])
seeds = sorted(df.seed.unique()); nS = len(seeds); M = [m for m in P.MODELS if m in set(df.model)]
piv = df.pivot_table(index=["ds"] + P.PFACT, columns=["model", "seed"], values="oriented", aggfunc="first")
piv = piv.reindex(columns=pd.MultiIndex.from_product([M, seeds])); piv = piv[piv.notna().all(axis=1)]
S = piv.to_numpy().reshape(len(piv), len(M), nS); idx = piv.index.to_frame(index=False)
rng = np.random.RandomState(12345); H = []
for _ in range(P.N_HALVES):
    p = rng.permutation(nS); H.append((p[:nS // 2], p[nS // 2:2 * (nS // 2)]))
A = np.stack([S[:, :, a].mean(2) for a, b in H], 1); B = np.stack([S[:, :, b].mean(2) for a, b in H], 1)
noise = np.concatenate([P.discord(A[i:i + 500], B[i:i + 500]) for i in range(0, len(A), 500)])
rows = []
for F in P.PFACT:
    others = [c for c in ["ds"] + P.PFACT if c != F]
    acc = {}
    for grp, sub in idx.groupby(others, sort=False):
        if F == "truth" and dict(zip(others, grp))["cap"] == "none":
            continue
        for i, j in itertools.combinations(sub.index.to_numpy(), 2):
            a, b = sorted([str(idx.at[i, F]), str(idx.at[j, F])])
            ex = (P.discord(A[i], B[j]) - 0.5 * (noise[i] + noise[j])).mean()
            acc.setdefault((a, b), {}).setdefault(idx.at[i, "ds"], []).append(ex)
    for (a, b), byds in acc.items():
        v = np.array([np.mean(x) for x in byds.values()])
        rows.append(dict(factor=F, pair=f"{a} <-> {b}", mean_excess=v.mean(), min_ds=v.min(), max_ds=v.max(), n_ds=len(v)))
out = pd.DataFrame(rows).sort_values(["factor", "mean_excess"], ascending=[True, False])
out.to_csv(f"{P.OUT}/table_level_pairs.csv", index=False); print(out.round(3).to_string(index=False))
