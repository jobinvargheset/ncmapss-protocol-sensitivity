"""PM-07 post-hoc control (added 12 Dec 2026 after Step 2 referee review, issue M4; NOT pre-specified).

Question: does the age baseline still lead at R0 when the sensor-based models are also given the cycle number?
R0 = official split, no RUL cap, window L = 15, all test cycles, true RUL.
Models: ExtraTrees and LightGBM with the 57 window features + the current cycle number (58 features), using the
hyperparameters tuned in the main run (no re-tuning). Same seeds 0-9 and same splits as the main run.
Sanity check in the same run: the age baseline and the plain ExtraTrees/LightGBM are refitted; their RMSE must equal the
main run's (deterministic code paths), which shows that the control uses the same data and splits.

Runs on Kaggle CPU (this PC is reserved for other runs). Locally only as a smoke test: PM07_SMOKE=1 (fake data).
Output: <OUT>/ctrl_metrics.csv (one row per ds x model x seed x points x metric) and ctrl_log.txt.
"""
import os, sys, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
if os.path.isdir("/kaggle/working"):
    os.environ.setdefault("PM07_OUT", "/kaggle/working/results_ctrl")
import pm07 as P

CFG_FILE = os.path.join(HERE, "ctrl_tuned_cfg.json")
TUNED = json.load(open(CFG_FILE)) if os.path.exists(CFG_FILE) else {}
MODELS = ["age", "etr", "lgbm", "etr_cyc", "lgbm_cyc"]


def cfg_for(ds, base):
    if P.SMOKE:   # fake data: small fixed configs
        return {"etr": {"n_estimators": 50, "max_depth": 8, "min_samples_leaf": 2, "max_features": 0.6},
                "lgbm": {"num_leaves": 15, "learning_rate": 0.1, "min_child_samples": 20, "subsample": 0.9,
                         "colsample_bytree": 0.9, "reg_lambda": 0.1}}[base]
    return TUNED[f"{ds}__{base}"]


def fit_cyc(base, cfg, tr, va, te, seed):
    """Same as pm07.fit_predict for etr/lgbm (cap none), with the cycle number appended as one feature."""
    F = [np.c_[P.feats(d["W"]), d["cycle"].astype(np.float32)] for d in (tr, va, te)]
    ytr, yva = tr["y"].copy(), va["y"].copy()
    if base == "etr":
        from sklearn.ensemble import ExtraTreesRegressor
        m = ExtraTreesRegressor(n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"], min_samples_leaf=cfg["min_samples_leaf"],
                                max_features=cfg["max_features"], n_jobs=1, random_state=seed).fit(F[0], ytr)
        return np.maximum(m.predict(F[2]), 0.0)
    import lightgbm as lgb
    m = lgb.LGBMRegressor(n_estimators=2000, num_leaves=cfg["num_leaves"], learning_rate=cfg["learning_rate"],
                          min_child_samples=cfg["min_child_samples"], subsample=cfg["subsample"], subsample_freq=1,
                          colsample_bytree=cfg["colsample_bytree"], reg_lambda=cfg["reg_lambda"], n_jobs=1,
                          random_state=seed, verbose=-1)
    m.fit(F[0], ytr, eval_set=[(F[1], yva)], callbacks=[lgb.early_stopping(50, verbose=False)])
    return np.maximum(m.predict(F[2]), 0.0)


def main():
    os.makedirs(P.OUT, exist_ok=True)
    P.prepare()                       # same data preparation as the main run (writes data_manifest.json, jobs.json)
    rows, t0 = [], time.time()
    logf = open(f"{P.OUT}/ctrl_log.txt", "a", encoding="utf-8")
    for ds in P.DATASETS:
        if not os.path.exists(f"{P.WORK}/data/{ds}.pkl"):
            print("missing", ds, file=logf); continue
        for seed in P.SEEDS:
            tr_p, va_p, te_p = P.split_units(ds, "official", seed)
            tr, va, te = (P.make_windows(ds, x, 15) for x in (tr_p, va_p, te_p))
            for model in MODELS:
                t = time.time()
                base = model.replace("_cyc", "")
                if model.endswith("_cyc"):
                    p = fit_cyc(base, cfg_for(ds, base), tr, va, te, seed)
                else:
                    p, _ = P.fit_predict(model, {} if model == "age" else cfg_for(ds, model), tr, va, te, "none", seed)
                rec = dict(y=te["y"], p=p, uid=np.array([f"u{P.uid_sort(u)}" for u in te["uid"]]), cycle=te["cycle"],   # as pm07.collect_metrics
                           knee=te["knee"], eol=te["eol"])
                for pts, truth, metric, v in P.eval_cell(rec, "none", seed):
                    rows.append(dict(ds=ds, model=model, seed=seed, points=pts, truth=truth, metric=metric, value=v))
                print(f"{ds} seed {seed} {model}: {time.time()-t:.1f}s", file=logf, flush=True)
        print(f"{ds} done, {time.time()-t0:.0f}s total", flush=True)
    import pandas as pd
    df = pd.DataFrame(rows); df.to_csv(f"{P.OUT}/ctrl_metrics.csv", index=False)
    r = df[(df.points == "all") & (df.metric == "rmse")].groupby(["ds", "model"]).value.mean().unstack()
    print(r.round(2).to_string()); print(r.round(2).to_string(), file=logf)
    print(f"rows {len(df)}, {time.time()-t0:.0f}s", file=logf)


if __name__ == "__main__":
    main()
