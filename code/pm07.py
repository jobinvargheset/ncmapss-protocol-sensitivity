"""PM-07: how much do evaluation-protocol choices change RUL model rankings on N-CMAPSS?
Design: ../PREREGISTRATION.md (fixed 11 Dec 2026). Changes: ../DEVIATIONS.md.

One script, run by the Kaggle notebook (kaggle/pm07_kaggle.ipynb, built by kaggle/make_notebook.py):
  --prepare                 find data, build cycle-level arrays (+ knee), checksums, job list, copy earlier output (resume)
  --worker K --nworkers N   claim and run jobs (tuning first, then training cells); 1 CPU thread per worker
  --analyse                 pre-registered statistics -> results/SUMMARY.md, tables, figures

Environment:
  PM07_SMOKE=1     tiny local test: fake N-CMAPSS files with the real key layout, 2 seeds, 2 trials, few epochs
  PM07_OUT, PM07_WORK, PM07_T0, PM07_GUARD_H (default 10.5), PM07_DATASETS (comma list), PM07_SEEDS (e.g. 0,1)
  PM07_HALVES      seed half-splits for the primary analysis (default 200)
"""
import os, sys, json, glob, math, time, random, argparse, traceback, shutil, hashlib, itertools
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message=".*eval_set.*")          # LightGBM >= 4.7 deprecation notice (same behaviour)
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

SMOKE = os.environ.get("PM07_SMOKE") == "1"
KAGGLE = os.path.isdir("/kaggle/working")
OUT = os.environ.get("PM07_OUT") or ("/kaggle/working/results" if KAGGLE else os.path.abspath("results"))
WORK = os.environ.get("PM07_WORK") or ("/tmp/pm07work" if KAGGLE else os.path.abspath("work"))
T0 = float(os.environ.get("PM07_T0", time.time()))
GUARD_H = float(os.environ.get("PM07_GUARD_H", "10.5"))   # leaves >= 1 h of the 12 h session for analysis + zip

NCM_FILES = {"DS01": "N-CMAPSS_DS01-005.h5", "DS02": "N-CMAPSS_DS02-006.h5", "DS03": "N-CMAPSS_DS03-012.h5",
             "DS04": "N-CMAPSS_DS04.h5", "DS05": "N-CMAPSS_DS05.h5", "DS06": "N-CMAPSS_DS06.h5",
             "DS07": "N-CMAPSS_DS07.h5", "DS08a": "N-CMAPSS_DS08a-009.h5", "DS08c": "N-CMAPSS_DS08c-008.h5"}
EXCLUDED_FILE = "N-CMAPSS_DS08d-010.h5"               # excluded a priori (PREREGISTRATION §2); only logged
DEFAULT_DS = "fakeA,fakeB" if SMOKE else ",".join(NCM_FILES)
DATASETS = os.environ.get("PM07_DATASETS", DEFAULT_DS).split(",")

SEEDS = [int(s) for s in os.environ.get("PM07_SEEDS", "0,1" if SMOKE else ",".join(map(str, range(10)))).split(",")]
N_TRIALS = 2 if SMOKE else 12
SPLITS = ["official", "grouped", "leaky"]
CAPS = ["none", "80", "50", "knee"]
LS = [5, 15, 30]
MODELS = ["age", "ridge", "etr", "lgbm", "mlp", "cnn", "gru"]
TUNED = MODELS[1:]
NN_MODELS = {"mlp", "cnn", "gru"}
R0 = dict(split="official", cap="none", L=15)
MAX_EPOCHS = 4 if SMOKE else 40
PATIENCE = 5
BATCH = 64
YSCALE = 100.0
LATE_RUL = 30.0
ALPHA_PH = 0.1
ALPHA_AL = 0.2
LAMBDAS = (0.25, 0.5, 0.75)
N_HALVES = int(os.environ.get("PM07_HALVES", "20" if SMOKE else "200"))

SPACES = {   # random search, N_TRIALS draws each, frozen with the pre-registration
    "ridge": {"alpha": ("log", 1e-3, 1e3)},
    "etr": {"n_estimators": ("choice", [100, 200, 300]), "max_depth": ("choice", [None, 8, 16]),
            "min_samples_leaf": ("choice", [1, 3, 5, 10]), "max_features": ("choice", [0.3, 0.6, 1.0])},
    "lgbm": {"num_leaves": ("choice", [7, 15, 31, 63]), "learning_rate": ("log", 0.01, 0.2),
             "min_child_samples": ("choice", [5, 10, 20, 40]), "subsample": ("uniform", 0.6, 1.0),
             "colsample_bytree": ("uniform", 0.5, 1.0), "reg_lambda": ("log", 1e-3, 10.0)},
    "mlp": {"hidden": ("choice", [32, 64, 128]), "layers": ("choice", [1, 2]), "dropout": ("choice", [0.0, 0.1, 0.3]),
            "lr": ("log", 3e-4, 3e-3), "wd": ("log", 1e-6, 1e-3)},
    "cnn": {"filters": ("choice", [16, 32, 64]), "kernel": ("choice", [3, 5]), "layers": ("choice", [1, 2, 3]),
            "dropout": ("choice", [0.0, 0.1, 0.3]), "lr": ("log", 3e-4, 3e-3), "wd": ("log", 1e-6, 1e-3)},
    "gru": {"hidden": ("choice", [16, 32, 64]), "layers": ("choice", [1, 2]), "dropout": ("choice", [0.0, 0.1, 0.3]),
            "lr": ("log", 3e-4, 3e-3), "wd": ("log", 1e-6, 1e-3)},
}


def log(*a):
    msg = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(msg, flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/run_log.txt", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def sha256_file(path, bufsize=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# =====================================================================================================
# Data: cycle-level arrays per unit (same preprocessing as PM-04 §3) + knee cycle from hs
# =====================================================================================================
def find_file(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    return hits[0] if hits else None


def make_fake_ncmapss(path, seed):
    """Same keys/layout as the N-CMAPSS HDF5 files (A: unit, cycle, Fc, hs). Sizes ~ real cycle counts."""
    import h5py
    rng = np.random.RandomState(seed)
    def units(ids):
        rA, rW, rX, rY = [], [], [], []
        for u in ids:
            eol = rng.randint(55, 95); knee = int(eol * rng.uniform(0.2, 0.45))
            for c in range(1, eol + 1):
                n = rng.randint(8, 15)
                fc = rng.randint(1, 4)
                W = np.c_[rng.uniform(0, 30000, n), rng.uniform(0.2, 0.8, n), rng.uniform(40, 90, n), rng.uniform(400, 520, n)]
                deg = max(0.0, (c - knee) / (eol - knee)) ** 1.5
                X = 0.002 * W[:, [0] * 14] + 50 * W[:, [1] * 14] + deg * np.linspace(1, 3, 14) + rng.normal(0, 0.3, (n, 14))
                rA.append(np.c_[np.full(n, u), np.full(n, c), np.full(n, fc), np.full(n, float(c < knee))])
                rW.append(W); rX.append(X); rY.append(np.full((n, 1), eol - c))
        return [np.vstack(r) for r in (rA, rW, rX, rY)]
    with h5py.File(path, "w") as f:
        for part, ids in (("dev", list(range(1, 7))), ("test", [7, 8, 9])):
            A, W, X, Y = units(ids)
            f[f"A_{part}"], f[f"W_{part}"], f[f"X_s_{part}"], f[f"Y_{part}"] = A, W, X, Y
            f[f"X_v_{part}"], f[f"T_{part}"] = np.zeros((len(A), 2)), np.zeros((len(A), 2))
        f["A_var"] = np.array([b"unit", b"cycle", b"Fc", b"hs"])
        f["W_var"] = np.array([b"alt", b"Mach", b"TRA", b"T2"])
        f["X_s_var"] = np.array([f"s{i}".encode() for i in range(14)])


def prep_ncmapss(path):
    import h5py
    from sklearn.linear_model import Ridge
    units = {}
    with h5py.File(path, "r") as f:
        info = {"keys": sorted(f.keys()), "A_var": [x.decode() if isinstance(x, bytes) else str(x) for x in f["A_var"][()]]}
        for part in ("dev", "test"):
            A = f[f"A_{part}"][()]
            W = f[f"W_{part}"][()].astype(np.float64)
            X = f[f"X_s_{part}"][()].astype(np.float64)
            Y = f[f"Y_{part}"][()].astype(np.float64).ravel()
            key = A[:, 0] * 100000 + A[:, 1]
            if np.any(np.diff(key) < 0):
                o = np.argsort(key, kind="stable")
                A, W, X, Y, key = A[o], W[o], X[o], Y[o], key[o]
                info[f"resorted_{part}"] = True
            starts = np.r_[0, np.flatnonzero(np.diff(key) != 0) + 1]
            cnt = np.diff(np.r_[starts, len(key)]).astype(np.float64)[:, None]
            Xm = np.add.reduceat(X, starts, axis=0) / cnt
            Wm = np.add.reduceat(W, starts, axis=0) / cnt
            Wsd = np.sqrt(np.maximum(np.add.reduceat(W ** 2, starts, axis=0) / cnt - Wm ** 2, 0))
            Ym = np.add.reduceat(Y, starts) / cnt.ravel()
            HS = np.add.reduceat(A[:, 3].astype(np.float64), starts) / cnt.ravel()
            u_of, c_of, fc_of = A[starts, 0].astype(int), A[starts, 1].astype(int), A[starts, 2].astype(int)
            for u in np.unique(u_of):
                s = u_of == u
                units[f"u{u}"] = dict(Xraw=Xm[s], Wm=Wm[s], Wsd=Wsd[s], fc=fc_of[s], cycle=c_of[s], y=Ym[s], hs=HS[s], role=part)
            del A, W, X, Y
    def Z(u):
        fc = np.eye(8)[np.clip(u["fc"], 0, 7)]
        return np.c_[u["Wm"], u["Wsd"], fc]
    dev = [u for u in units.values() if u["role"] == "dev"]
    Zh = np.vstack([Z(u)[:10] for u in dev]); Xh = np.vstack([u["Xraw"][:10] for u in dev])
    mu_z, sd_z = Zh.mean(0), Zh.std(0) + 1e-9
    reg = Ridge(alpha=1.0).fit((Zh - mu_z) / sd_z, Xh)
    res_dev = np.vstack([u["Xraw"] - reg.predict((Z(u) - mu_z) / sd_z) for u in dev])
    r_sd = res_dev.std(0) + 1e-9
    out = {}
    for k, u in units.items():
        Xr = (u["Xraw"] - reg.predict((Z(u) - mu_z) / sd_z)) / r_sd
        bad = np.flatnonzero(u["hs"] < 0.5)
        knee_i = int(bad[0]) if len(bad) else len(u["y"]) - 1
        out[k] = dict(X=Xr.astype(np.float32), y=u["y"].astype(np.float32), cycle=u["cycle"].astype(np.int32),
                      eol=float(u["y"][0] + 1), knee_rul=float(u["y"][knee_i]), role=u["role"])
    info.update(n_dev=sum(u["role"] == "dev" for u in out.values()), n_test=sum(u["role"] == "test" for u in out.values()),
                cycles=int(sum(len(u["y"]) for u in out.values())),
                eol_range=[float(min(u["eol"] for u in out.values())), float(max(u["eol"] for u in out.values()))],
                knee_rul_range=[float(min(u["knee_rul"] for u in out.values())), float(max(u["knee_rul"] for u in out.values()))])
    return out, info


_DS = {}


def load_ds(ds):
    import pickle
    if ds not in _DS:
        with open(f"{WORK}/data/{ds}.pkl", "rb") as f:
            _DS[ds] = pickle.load(f)
    return _DS[ds]


def uid_sort(k):
    return int(k[1:])


# =====================================================================================================
# Splits, caps, windows
# =====================================================================================================
def split_units(ds, split, seed):
    """-> (train, val, test) as lists of (uid, row-index array or None=all rows)."""
    U = load_ds(ds)["units"]
    dev = sorted([k for k, u in U.items() if u["role"] == "dev"], key=uid_sort)
    tst = sorted([k for k, u in U.items() if u["role"] == "test"], key=uid_sort)
    if split == "official":
        nval = 2 if len(dev) >= 8 else 1
        val = [dev[(seed * nval + j) % len(dev)] for j in range(nval)]
        train = [u for u in dev if u not in val]
        return [(u, None) for u in train], [(u, None) for u in val], [(u, None) for u in tst]
    pool = sorted(dev + tst, key=uid_sort)
    if split == "grouped":
        rng = np.random.RandomState(2000 + seed)
        perm = [pool[i] for i in rng.permutation(len(pool))]
        nt = max(2, int(round(0.3 * len(pool))))
        nval = 2 if len(dev) >= 8 else 1
        test, val, train = perm[:nt], perm[nt:nt + nval], perm[nt + nval:]
        return [(u, None) for u in sorted(train, key=uid_sort)], [(u, None) for u in sorted(val, key=uid_sort)], \
               [(u, None) for u in sorted(test, key=uid_sort)]
    # leaky: windows of all pooled units split at random (70/10/20)
    rng = np.random.RandomState(3000 + seed)
    tr, va, te = [], [], []
    for u in pool:
        n = len(U[u]["y"]); r = rng.rand(n)
        tr.append((u, np.flatnonzero(r < 0.7))); va.append((u, np.flatnonzero((r >= 0.7) & (r < 0.8))))
        te.append((u, np.flatnonzero(r >= 0.8)))
    return [x for x in tr if len(x[1])], [x for x in va if len(x[1])], [x for x in te if len(x[1])]


def cap_value(u, cap):
    if cap == "none":
        return np.inf
    if cap == "knee":
        return u["knee_rul"]
    return float(cap)


def make_windows(ds, parts, L):
    """parts: [(uid, idx)] -> dict(W (n,L,C) NaN-padded, y true RUL, cycle, uid, capk (knee rul), eol)."""
    U = load_ds(ds)["units"]
    Ws, ys, cyc, uids, knee, eol = [], [], [], [], [], []
    for uid, idx in parts:
        u = U[uid]; X = u["X"]; T = len(u["y"])
        idx = np.arange(T) if idx is None else idx
        W = np.full((len(idx), L, X.shape[1]), np.nan, np.float32)
        for j, i in enumerate(idx):
            seg = X[max(0, i - L + 1): i + 1]
            W[j, L - len(seg):] = seg
        Ws.append(W); ys.append(u["y"][idx]); cyc.append(u["cycle"][idx])
        uids += [uid] * len(idx); knee.append(np.full(len(idx), u["knee_rul"], np.float32)); eol.append(np.full(len(idx), u["eol"], np.float32))
    return dict(W=np.concatenate(Ws), y=np.concatenate(ys).astype(np.float32), cycle=np.concatenate(cyc),
                uid=np.array(uids), knee=np.concatenate(knee), eol=np.concatenate(eol))


def capped(y, knee, cap):
    if cap == "none":
        return y.copy()
    if cap == "knee":
        return np.minimum(y, knee)
    return np.minimum(y, float(cap))


def feats(W):
    """Per channel: last, mean, SD, slope over the valid part + fraction valid -> (n, 4C+1)."""
    n, L, C = W.shape
    valid = np.isfinite(W[:, :, 0])
    nv = valid.sum(1).astype(np.float32)
    Wz = np.where(np.isfinite(W), W, 0.0)
    last = W[:, -1, :]
    mean = Wz.sum(1) / nv[:, None]
    var = (np.where(np.isfinite(W), (W - mean[:, None, :]) ** 2, 0.0)).sum(1) / nv[:, None]
    t = np.arange(L, dtype=np.float32)[None, :]
    tm = (t * valid).sum(1) / nv
    tc = np.where(valid, t - tm[:, None], 0.0)
    den = (tc ** 2).sum(1)
    slope = (tc[:, :, None] * np.where(np.isfinite(W), W - mean[:, None, :], 0.0)).sum(1) / np.maximum(den, 1e-9)[:, None]
    return np.c_[last, mean, np.sqrt(var), slope, (nv / L)[:, None]].astype(np.float32)


def nn_input(W):
    m = np.isfinite(W[:, :, :1]).astype(np.float32)
    return np.concatenate([np.where(np.isfinite(W), W, 0.0), m], axis=2).astype(np.float32)   # (n, L, C+1)


# =====================================================================================================
# Models
# =====================================================================================================
def sample_cfg(space, rng):
    cfg = {}
    for k, (kind, *a) in space.items():
        if kind == "choice":
            cfg[k] = a[0][rng.randint(len(a[0]))]
        elif kind == "log":
            cfg[k] = float(math.exp(rng.uniform(math.log(a[0]), math.log(a[1]))))
        else:
            cfg[k] = float(rng.uniform(a[0], a[1]))
    return cfg


def _torch():
    import torch
    torch.set_num_threads(1)
    return torch


def build_net(model, cfg, C, L):
    torch = _torch(); nn = torch.nn
    if model == "mlp":
        d_in = 4 * (C - 1) + 1
        layers, d = [], d_in
        for _ in range(cfg["layers"]):
            layers += [nn.Linear(d, cfg["hidden"]), nn.ReLU(), nn.Dropout(cfg["dropout"])]; d = cfg["hidden"]
        return nn.Sequential(*layers, nn.Linear(d, 1))
    if model == "cnn":
        class CNN(nn.Module):
            def __init__(s):
                super().__init__()
                ls, d = [], C
                for _ in range(cfg["layers"]):
                    ls += [nn.Conv1d(d, cfg["filters"], cfg["kernel"], padding=cfg["kernel"] // 2), nn.ReLU(), nn.Dropout(cfg["dropout"])]
                    d = cfg["filters"]
                s.body = nn.Sequential(*ls); s.head = nn.Linear(2 * d, 1)
            def forward(s, x):                       # x (B, L, C)
                h = s.body(x.transpose(1, 2))
                return s.head(torch.cat([h.mean(2), h[:, :, -1]], 1))
        return CNN()
    class GRU(nn.Module):
        def __init__(s):
            super().__init__()
            s.rnn = nn.GRU(C, cfg["hidden"], cfg["layers"], batch_first=True, dropout=cfg["dropout"] if cfg["layers"] > 1 else 0.0)
            s.head = nn.Linear(cfg["hidden"], 1)
        def forward(s, x):
            h, _ = s.rnn(x)
            return s.head(h[:, -1])
    return GRU()


def fit_predict(model, cfg, tr, va, te, cap, seed):
    """Train on tr (capped target), early-stop on va (capped target), predict te. Returns preds (uncapped clip >= 0)."""
    ytr = capped(tr["y"], tr["knee"], cap); yva = capped(va["y"], va["knee"], cap)
    if model == "age":
        U_eol = {}
        for uid, e in zip(tr["uid"], tr["eol"]):
            U_eol[uid] = e
        m = float(np.mean(list(U_eol.values())))
        p = np.maximum(m - te["cycle"].astype(np.float64), 0.0)
        if cap == "knee":
            kn = {}
            for uid, k in zip(tr["uid"], tr["knee"]):
                kn[uid] = k
            p = np.minimum(p, float(np.mean(list(kn.values()))))
        elif cap != "none":
            p = np.minimum(p, float(cap))
        return p, {}
    if model in ("ridge", "etr", "lgbm"):
        Ftr, Fva, Fte = feats(tr["W"]), feats(va["W"]), feats(te["W"])
        if model == "ridge":
            from sklearn.linear_model import Ridge
            from sklearn.preprocessing import StandardScaler
            sc = StandardScaler().fit(Ftr)
            m = Ridge(alpha=cfg["alpha"]).fit(sc.transform(Ftr), ytr)
            return np.maximum(m.predict(sc.transform(Fte)), 0.0), {}
        if model == "etr":
            from sklearn.ensemble import ExtraTreesRegressor
            m = ExtraTreesRegressor(n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"], min_samples_leaf=cfg["min_samples_leaf"],
                                    max_features=cfg["max_features"], n_jobs=1, random_state=seed).fit(Ftr, ytr)
            return np.maximum(m.predict(Fte), 0.0), {}
        import lightgbm as lgb
        m = lgb.LGBMRegressor(n_estimators=2000, num_leaves=cfg["num_leaves"], learning_rate=cfg["learning_rate"],
                              min_child_samples=cfg["min_child_samples"], subsample=cfg["subsample"], subsample_freq=1,
                              colsample_bytree=cfg["colsample_bytree"], reg_lambda=cfg["reg_lambda"], n_jobs=1,
                              random_state=seed, verbose=-1)
        m.fit(Ftr, ytr, eval_set=[(Fva, yva)], callbacks=[lgb.early_stopping(50, verbose=False)])
        return np.maximum(m.predict(Fte), 0.0), {"best_iter": int(m.best_iteration_ or 0)}
    torch = _torch()
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if model == "mlp":
        Ftr, Fva, Fte = feats(tr["W"]), feats(va["W"]), feats(te["W"])
        mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
        Xtr, Xva, Xte = [(F - mu) / sd for F in (Ftr, Fva, Fte)]
        net = build_net("mlp", cfg, tr["W"].shape[2] + 1, tr["W"].shape[1])
    else:
        Xtr, Xva, Xte = nn_input(tr["W"]), nn_input(va["W"]), nn_input(te["W"])
        net = build_net(model, cfg, Xtr.shape[2], Xtr.shape[1])
    Xtr, Xva, Xte = [torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)) for a in (Xtr, Xva, Xte)]
    Ytr = torch.from_numpy((ytr / YSCALE).astype(np.float32))
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad, ep_run = np.inf, None, 0, 0
    def pred(X):
        net.eval()
        with torch.no_grad():
            return np.concatenate([net(X[i:i + 1024]).squeeze(1).numpy() for i in range(0, len(X), 1024)]) * YSCALE
    for ep in range(MAX_EPOCHS):
        net.train(); perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            loss = torch.mean((net(Xtr[b]).squeeze(1) - Ytr[b]) ** 2)
            opt.zero_grad(); loss.backward(); opt.step()
        ep_run = ep + 1
        v = float(np.sqrt(np.mean((pred(Xva) - yva) ** 2)))
        if not np.isfinite(v):
            raise FloatingPointError("NaN validation loss")
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    net.load_state_dict(best_state)
    return np.maximum(pred(Xte), 0.0), {"epochs": ep_run}


# =====================================================================================================
# Metrics (pre-registered)
# =====================================================================================================
def nasa_score(y, p):
    d = p - y
    return float(np.mean(np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)))


def ph_frac(y, p, eol):
    ok = np.abs(p - y) <= ALPHA_PH * eol
    if ok.all():
        return 1.0
    last_bad = np.flatnonzero(~ok)[-1]
    return float(len(y) - 1 - last_bad) / max(len(y), 1)


def alpha_lambda(y, p, eol):
    """Fraction of lambda points (fractions of the unit's scored life span) where |p - y| <= alpha * y."""
    hits = []
    for lam in LAMBDAS:
        target = (1 - lam) * y[0] + lam * y[-1] if len(y) > 1 else y[0]       # y decreasing in time
        j = int(np.argmin(np.abs(y - target)))
        hits.append(float(abs(p[j] - y[j]) <= ALPHA_AL * max(y[j], 1.0)))
    return float(np.mean(hits))


POINT_METRICS = ["rmse", "mae", "nasa", "phm21"]
TRAJ_METRICS = ["alpha_lambda", "ph"]
METRICS = POINT_METRICS + TRAJ_METRICS
HIGHER_BETTER = {"alpha_lambda", "ph"}


def score_all(y, p, uid, cyc, eol):
    d = p - y
    out = dict(rmse=float(np.sqrt(np.mean(d ** 2))), mae=float(np.mean(np.abs(d))), nasa=nasa_score(y, p))
    out["phm21"] = 0.5 * out["rmse"] + 0.5 * out["nasa"]
    return out


def score_traj(y, p, uid, cyc, eol):
    al, ph = [], []
    for u in np.unique(uid):
        m = uid == u
        o = np.argsort(cyc[m])
        yy, pp, ee = y[m][o], p[m][o], eol[m][0]
        al.append(alpha_lambda(yy, pp, ee)); ph.append(ph_frac(yy, pp, ee))
    return dict(alpha_lambda=float(np.mean(al)), ph=float(np.mean(ph)))


def eval_cell(rec, cap, seed):
    """rec: dict y, p, uid, cycle, knee, eol for one seed -> list of (points, truth, metric, value)."""
    rows = []
    y_true, p = rec["y"].astype(np.float64), rec["p"].astype(np.float64)
    for truth in ("true", "capped"):
        if truth == "capped" and cap == "none":
            continue
        y = y_true if truth == "true" else capped(y_true, rec["knee"], cap).astype(np.float64)
        sel = {"all": np.ones(len(y), bool), "late": y_true <= LATE_RUL}
        rng = np.random.RandomState(4000 + seed)
        tr = np.zeros(len(y), bool)
        for u in sorted(np.unique(rec["uid"]), key=uid_sort):
            ii = np.flatnonzero(rec["uid"] == u)
            tr[ii[rng.randint(len(ii))]] = True
        sel["trunc"] = tr
        for pts, m in sel.items():
            if m.sum() == 0:
                continue
            for k, v in score_all(y[m], p[m], rec["uid"][m], rec["cycle"][m], rec["eol"][m]).items():
                rows.append((pts, truth, k, v))
            if pts != "trunc":
                for k, v in score_traj(y[m], p[m], rec["uid"][m], rec["cycle"][m], rec["eol"][m]).items():
                    rows.append((pts, truth, k, v))
    return rows


# =====================================================================================================
# Jobs, tuning, cells, workers, resume
# =====================================================================================================
def cell_name(ds, split, cap, L, model):
    return f"{ds}__{split}__{cap}__L{L}__{model}"


def tune_path(ds, model):
    return f"{OUT}/tuning/{ds}__{model}.json"


def get_cfg(ds, model):
    if model == "age":
        return {}
    return json.load(open(tune_path(ds, model)))["best_cfg"]


def tune_job(ds, model):
    path = tune_path(ds, model)
    part = f"{WORK}/tune_partial/{ds}__{model}.json"
    state = json.load(open(part)) if os.path.exists(part) else {"trials": []}
    rng = np.random.RandomState(int(hashlib.md5(f'{ds}|{model}'.encode()).hexdigest()[:7], 16))   # fixed per ds x model
    cfgs = [sample_cfg(SPACES[model], rng) for _ in range(N_TRIALS)]
    tr_p, va_p, _ = split_units(ds, R0["split"], 0)
    tr, va = make_windows(ds, tr_p, R0["L"]), make_windows(ds, va_p, R0["L"])
    t0 = time.time()
    for i in range(len(state["trials"]), N_TRIALS):
        cfg = cfgs[i]; t = time.time()
        try:
            p, extra = fit_predict(model, cfg, tr, va, va, R0["cap"], 0)
            v = float(np.sqrt(np.mean((p - capped(va["y"], va["knee"], R0["cap"])) ** 2)))
        except Exception as e:
            v, extra = float("inf"), {"error": repr(e)}
        state["trials"].append(dict(cfg=cfg, val_rmse=v, sec=time.time() - t, **extra))
        os.makedirs(os.path.dirname(part), exist_ok=True)
        json.dump(state, open(part, "w"))
        if time_up():
            return False
    best = min(state["trials"], key=lambda r: r["val_rmse"])
    res = dict(ds=ds, model=model, best_cfg=best["cfg"], best_val_rmse=best["val_rmse"], trials=state["trials"],
               tune_sec=float(sum(r["sec"] for r in state["trials"])))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(res, open(path + ".tmp", "w"), default=str); os.replace(path + ".tmp", path)
    return True


def cell_job(ds, split, cap, L, model):
    name = cell_name(ds, split, cap, L, model)
    cfg = get_cfg(ds, model)
    arrays, meta = {}, dict(ds=ds, split=split, cap=cap, L=L, model=model, cfg=cfg, seeds={})
    for seed in SEEDS:
        tr_p, va_p, te_p = split_units(ds, split, seed)
        tr, va, te = make_windows(ds, tr_p, L), make_windows(ds, va_p, L), make_windows(ds, te_p, L)
        t = time.time(); status = "ok"; extra = {}
        for attempt in range(2):
            try:
                p, extra = fit_predict(model, cfg, tr, va, te, cap, seed + 1000 * attempt)
                if not np.all(np.isfinite(p)):
                    raise FloatingPointError("non-finite predictions")
                status = "ok" if attempt == 0 else "ok_retry"
                break
            except Exception as e:
                status = "failed"; extra = {"error": repr(e)}
                with open(f"{OUT}/errors.txt", "a", encoding="utf-8") as f:
                    f.write(f"{name} seed {seed} attempt {attempt}: {traceback.format_exc()}\n")
        meta["seeds"][seed] = dict(status=status, sec=time.time() - t, n_train=len(tr["y"]), n_test=len(te["y"]), **extra)
        if status != "failed":
            arrays[f"p_{seed}"] = p.astype(np.float32)
            for k in ("y", "cycle", "knee", "eol"):
                arrays[f"{k}_{seed}"] = te[k]
            arrays[f"uid_{seed}"] = np.array([uid_sort(u) for u in te["uid"]], np.int32)
    os.makedirs(f"{OUT}/cells", exist_ok=True)
    tmp = f"{OUT}/cells/{name}.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    json.dump(meta, open(f"{OUT}/cells/{name}.json", "w"), default=str)
    os.replace(tmp, f"{OUT}/cells/{name}.npz")
    return True


def build_jobs():
    jobs = [dict(type="tune", ds=ds, model=m) for ds in DATASETS for m in TUNED]
    # R0 cells first (so a partial run still has the reference protocol), then the rest
    cells = [dict(type="cell", ds=ds, split=s, cap=c, L=L, model=m)
             for ds in DATASETS for s in SPLITS for c in CAPS for L in LS for m in MODELS]
    cells.sort(key=lambda j: (not (j["split"] == R0["split"] and j["cap"] == R0["cap"] and j["L"] == R0["L"]),
                              SPLITS.index(j["split"]), CAPS.index(j["cap"]), LS.index(j["L"]), j["ds"], MODELS.index(j["model"])))
    return jobs + cells


def job_id(j):
    return f"tune__{j['ds']}__{j['model']}" if j["type"] == "tune" else cell_name(j["ds"], j["split"], j["cap"], j["L"], j["model"])


def is_done(j):
    if j["type"] == "tune":
        return os.path.exists(tune_path(j["ds"], j["model"]))
    return os.path.exists(f"{OUT}/cells/{job_id(j)}.npz")


def time_up():
    return (time.time() - T0) / 3600.0 > GUARD_H


def prepare():
    os.makedirs(f"{WORK}/data", exist_ok=True); os.makedirs(f"{WORK}/claims", exist_ok=True); os.makedirs(OUT, exist_ok=True)
    # resume: copy finished work from an attached earlier output of this notebook
    if KAGGLE:
        for old in glob.glob("/kaggle/input/**/results/cells", recursive=True):
            root = os.path.dirname(old); n = 0
            for sub in ("cells", "tuning"):
                for f in glob.glob(f"{root}/{sub}/*"):
                    if f.endswith(".tmp.npz"):
                        continue
                    dst = f"{OUT}/{sub}/{os.path.basename(f)}"
                    if not os.path.exists(dst):
                        os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy2(f, dst); n += 1
            for f in glob.glob(f"{root}/tune_partial/*.json"):
                dst = f"{WORK}/tune_partial/{os.path.basename(f)}"
                if not os.path.exists(dst):
                    os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy2(f, dst)
            log(f"resume: copied {n} finished files from {root}")
    man_path = f"{OUT}/data_manifest.json"
    man = json.load(open(man_path)) if os.path.exists(man_path) else {}
    for ds in DATASETS:
        if os.path.exists(f"{WORK}/data/{ds}.pkl") and ds in man:
            continue
        if SMOKE:
            path = f"{WORK}/{ds}.h5"
            if not os.path.exists(path):
                make_fake_ncmapss(path, seed=DATASETS.index(ds))
        else:
            path = find_file(NCM_FILES[ds])
            if path is None:
                log(f"MISSING {NCM_FILES[ds]}"); man[ds] = {"file": NCM_FILES[ds], "missing": True}; continue
        t = time.time()
        units, info = prep_ncmapss(path)
        import pickle
        with open(f"{WORK}/data/{ds}.pkl", "wb") as f:
            pickle.dump(dict(units=units, info=info), f)
        info.update(file=os.path.basename(path), bytes=os.path.getsize(path), sha256=sha256_file(path))
        man[ds] = info
        log(f"prepared {ds}: {info['n_dev']} dev + {info['n_test']} test units, {info['cycles']} cycles, EOL {info['eol_range']}, "
            f"knee RUL {info['knee_rul_range']}, {time.time()-t:.0f}s")
        json.dump(man, open(man_path, "w"), indent=1)
    if KAGGLE:
        ex = find_file(EXCLUDED_FILE)
        if ex:
            try:
                import h5py
                with h5py.File(ex, "r") as f:
                    man["_excluded_DS08d"] = {"file": EXCLUDED_FILE, "opens": True, "keys": sorted(f.keys())[:5], "note": "not used (prereg §2)"}
            except Exception as e:
                man["_excluded_DS08d"] = {"file": EXCLUDED_FILE, "opens": False, "error": repr(e)[:200]}
    json.dump(man, open(man_path, "w"), indent=1)
    jobs = [j for j in build_jobs() if not man.get(j["ds"], {}).get("missing")]
    json.dump(jobs, open(f"{OUT}/jobs.json", "w"))
    # fresh session: unfinished claims from an earlier session are void
    for f in glob.glob(f"{WORK}/claims/*"):
        if not f.endswith(".failed"):
            os.remove(f)
    log(f"jobs: {len(jobs)} ({sum(is_done(j) for j in jobs)} already done)")


def claim(jid):
    try:
        fd = os.open(f"{WORK}/claims/{jid}", os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd); return True
    except FileExistsError:
        return False


def worker(k, n):
    jobs = json.load(open(f"{OUT}/jobs.json"))
    order = [j for j in jobs if j["type"] == "tune"] + [j for j in jobs if j["type"] == "cell"]
    failed = lambda j: os.path.exists(f"{WORK}/claims/{job_id(j)}.failed")
    claimed = lambda j: os.path.exists(f"{WORK}/claims/{job_id(j)}")
    while not time_up():
        left = [j for j in order if not is_done(j) and not failed(j)]
        unclaimed = [j for j in left if not claimed(j)]
        if not unclaimed:
            break                      # everything left is running in another worker
        did = False
        for j in unclaimed:
            if time_up():
                break
            if is_done(j) or claimed(j):
                continue
            if j["type"] == "cell" and j["model"] != "age" and not os.path.exists(tune_path(j["ds"], j["model"])):
                continue               # waits for its tuning job
            jid = job_id(j)
            if not claim(jid):
                continue
            t = time.time()
            try:
                ok = tune_job(j["ds"], j["model"]) if j["type"] == "tune" else cell_job(j["ds"], j["split"], j["cap"], j["L"], j["model"])
                if ok:
                    log(f"[w{k}] done {jid} {time.time()-t:.1f}s")
                else:
                    os.remove(f"{WORK}/claims/{jid}")
            except Exception:
                with open(f"{OUT}/errors.txt", "a", encoding="utf-8") as f:
                    f.write(f"{jid}: {traceback.format_exc()}\n")
                open(f"{WORK}/claims/{jid}.failed", "w").close()
                log(f"[w{k}] FAILED {jid}")
            did = True
            break                      # re-scan from the top: tuning jobs and the R0 cells keep priority
        if not did:
            time.sleep(3 if SMOKE else 20)
    log(f"[w{k}] stop ({'time guard' if time_up() else 'no work left'})")


# =====================================================================================================
# Analysis (pre-registered §7)
# =====================================================================================================
NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def md(df, floatfmt=".4g"):
    try:
        return df.to_markdown(index=False, floatfmt=floatfmt)
    except Exception:
        return "```\n" + df.to_string(index=False) + "\n```"


def collect_metrics():
    rows = []
    for f in sorted(glob.glob(f"{OUT}/cells/*.npz")):
        if f.endswith(".tmp.npz"):
            continue
        ds, split, cap, Ls, model = os.path.basename(f)[:-4].split("__")
        z = np.load(f)
        for seed in SEEDS:
            if f"p_{seed}" not in z:
                continue
            rec = dict(p=z[f"p_{seed}"], y=z[f"y_{seed}"], cycle=z[f"cycle_{seed}"], knee=z[f"knee_{seed}"], eol=z[f"eol_{seed}"],
                       uid=np.array([f"u{u}" for u in z[f"uid_{seed}"]]))
            for pts, truth, met, v in eval_cell(rec, cap, seed):
                rows.append((ds, split, cap, int(Ls[1:]), model, seed, pts, truth, met, v))
    return pd.DataFrame(rows, columns=["ds", "split", "cap", "L", "model", "seed", "points", "truth", "metric", "value"])


PFACT = ["split", "cap", "L", "points", "truth", "metric"]


def discord(a, b):
    """a, b: (..., M) score arrays (oriented: lower is better). Fraction of model pairs ordered oppositely (ties 1/2)."""
    M = a.shape[-1]; iu = np.triu_indices(M, 1)
    da = np.sign(a[..., :, None] - a[..., None, :])[..., iu[0], iu[1]]
    db = np.sign(b[..., :, None] - b[..., None, :])[..., iu[0], iu[1]]
    return np.mean(np.where(da * db < 0, 1.0, np.where((da == 0) ^ (db == 0), 0.5, 0.0)), axis=-1)


def top1_change(a, b):
    return (np.argmin(a, -1) != np.argmin(b, -1)).astype(float)


def analyse():
    from scipy import stats
    os.makedirs(OUT, exist_ok=True)
    df = collect_metrics()
    if df.empty:
        log("analyse: no finished cells"); return
    df.to_csv(f"{OUT}/metrics_long.csv", index=False)
    # orient: lower is better
    df["oriented"] = np.where(df["metric"].isin(HIGHER_BETTER), -df["value"], df["value"])
    seeds = sorted(df.seed.unique()); nS = len(seeds)
    models_present = [m for m in MODELS if m in set(df.model)]
    piv = df.pivot_table(index=["ds"] + PFACT, columns=["model", "seed"], values="oriented", aggfunc="first")
    # protocols complete for all models and seeds only
    full_cols = pd.MultiIndex.from_product([models_present, seeds])
    piv = piv.reindex(columns=full_cols)
    piv = piv[piv.notna().all(axis=1)]
    S = piv.to_numpy().reshape(len(piv), len(models_present), nS)          # (P, M, seeds)
    idx = piv.index.to_frame(index=False)
    log(f"analyse: {len(df)} metric rows, {len(idx)} complete protocol cells, {len(models_present)} models, {nS} seeds")
    rng = np.random.RandomState(12345)
    halves = []
    for _ in range(N_HALVES):
        perm = rng.permutation(nS); h = nS // 2
        halves.append((perm[:h], perm[h:2 * h]))
    A = np.stack([S[:, :, a].mean(2) for a, b in halves], 1)               # (P, H, M)
    B = np.stack([S[:, :, b].mean(2) for a, b in halves], 1)
    noise = np.concatenate([discord(A[i:i + 500], B[i:i + 500]) for i in range(0, len(A), 500)])   # (P, H)
    noise_t1 = top1_change(A, B)
    key = {tuple(r): i for i, r in enumerate(idx.itertuples(index=False, name=None))}
    prim_rows, per_ds = [], []
    for F in PFACT + ["split_leaky"]:                  # split_leaky = S4 (grouped vs leaky), not in the Holm family
        Fc = "split" if F == "split_leaky" else F
        others = [c for c in ["ds"] + PFACT if c != Fc]
        dfd = {}
        for grp, sub in idx.groupby(others, sort=False):
            ii = sub.index.to_numpy()
            if F == "truth" and dict(zip(others, grp if isinstance(grp, tuple) else (grp,)))["cap"] == "none":
                continue
            if F == "split":
                sub = sub[sub.split != "leaky"]; ii = sub.index.to_numpy()
            if F == "split_leaky":
                sub = sub[sub.split != "official"]; ii = sub.index.to_numpy()
            for i, j in itertools.combinations(ii, 2):
                ex = discord(A[i], B[j]) - 0.5 * (noise[i] + noise[j])
                ex1 = top1_change(A[i], B[j]) - 0.5 * (noise_t1[i] + noise_t1[j])
                ds = idx.at[i, "ds"]
                dfd.setdefault(ds, []).append((ex.mean(), ex1.mean(), discord(A[i], B[j]).mean(), 0.5 * (noise[i] + noise[j]).mean()))
        if not dfd:
            continue
        dss = sorted(dfd)
        d_ex = np.array([np.mean([r[0] for r in dfd[d]]) for d in dss])
        d_ex1 = np.array([np.mean([r[1] for r in dfd[d]]) for d in dss])
        d_raw = np.array([np.mean([r[2] for r in dfd[d]]) for d in dss])
        d_noise = np.array([np.mean([r[3] for r in dfd[d]]) for d in dss])
        for d, a, b, c, e in zip(dss, d_ex, d_ex1, d_raw, d_noise):
            per_ds.append(dict(factor=F, ds=d, excess_discord=a, excess_top1=b, raw_discord=c, noise_floor=e, n_pairs=len(dfd[d])))
        bs = rng.randint(0, len(dss), (2000, len(dss)))
        def wil(x):
            try:
                return float(stats.wilcoxon(x, alternative="greater").pvalue) if len(x) >= 2 and np.any(x != 0) else float("nan")
            except Exception:
                return float("nan")
        prim_rows.append(dict(factor=F, n_ds=len(dss), mean_excess_discord=d_ex.mean(),
                              ci_lo=np.percentile(d_ex[bs].mean(1), 2.5), ci_hi=np.percentile(d_ex[bs].mean(1), 97.5),
                              p_wilcoxon=wil(d_ex), mean_raw_discord=d_raw.mean(), mean_noise_floor=d_noise.mean(),
                              mean_excess_top1=d_ex1.mean(), top1_ci_lo=np.percentile(d_ex1[bs].mean(1), 2.5),
                              top1_ci_hi=np.percentile(d_ex1[bs].mean(1), 97.5), p_wilcoxon_top1=wil(d_ex1)))
    prim = pd.DataFrame(prim_rows)
    if len(prim):
        fam = prim.factor != "split_leaky"
        for col in ("p_wilcoxon", "p_wilcoxon_top1"):
            p = prim.loc[fam, col].fillna(1.0).to_numpy(); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
            for r, i in enumerate(o):
                run = max(run, min(1.0, (len(p) - r) * p[i])); adj[i] = run
            prim[col + "_holm"] = np.nan
            prim.loc[fam, col + "_holm"] = adj
        prim["ranking_relevant"] = fam & (prim["p_wilcoxon_holm"] < 0.05) & (prim["mean_excess_discord"] >= 0.05)
    prim.to_csv(f"{OUT}/table_primary.csv", index=False)
    pd.DataFrame(per_ds).to_csv(f"{OUT}/table_primary_per_ds.csv", index=False)

    # --- main table: mean, SD, bootstrap CI per ds x protocol x model (RMSE, all points, true truth)
    base = df[(df.points == "all") & (df.truth == "true")]
    g = base.groupby(["ds", "split", "cap", "L", "metric", "model"])["value"]
    def bci(x):
        x = np.asarray(x); b = np.random.RandomState(0).randint(0, len(x), (10000, len(x)))
        m = x[b].mean(1); return pd.Series(dict(lo=np.percentile(m, 2.5), hi=np.percentile(m, 97.5)))
    tm = g.agg(["mean", "std", "count"]).reset_index()
    ci = base[base.metric == "rmse"].groupby(["ds", "split", "cap", "L", "model"])["value"].apply(bci).unstack().reset_index()
    tm.to_csv(f"{OUT}/table_main.csv", index=False); ci.to_csv(f"{OUT}/table_main_rmse_ci.csv", index=False)

    # --- S1 Friedman + Nemenyi over datasets, per protocol
    proto_cols = PFACT
    mean_sc = pd.DataFrame(S.mean(2), index=piv.index, columns=models_present).reset_index()
    fr_rows = []
    for proto, sub in mean_sc.groupby(proto_cols):
        if len(sub) < 3:
            continue
        X = sub[models_present].to_numpy()
        R = np.apply_along_axis(stats.rankdata, 1, X)
        try:
            pval = float(stats.friedmanchisquare(*X.T).pvalue)
        except Exception:
            pval = float("nan")
        k, N = X.shape[1], X.shape[0]
        cd = NEMENYI_Q05.get(k, float("nan")) * math.sqrt(k * (k + 1) / (6.0 * N))
        mr = R.mean(0); best = int(np.argmin(mr))
        tied = sorted([models_present[i] for i in range(k) if mr[i] - mr[best] <= cd])
        fr_rows.append(dict(zip(proto_cols, proto), n_ds=N, friedman_p=pval, cd=cd, best=models_present[best],
                            best_group="+".join(tied), **{f"rank_{m}": r for m, r in zip(models_present, mr)}))
    fr = pd.DataFrame(fr_rows); fr.to_csv(f"{OUT}/table_friedman.csv", index=False)
    r0sel = None
    if len(fr):
        r0 = fr[(fr.split == R0["split"]) & (fr.cap == R0["cap"]) & (fr.L == R0["L"]) & (fr.points == "all") & (fr.truth == "true") & (fr.metric == "rmse")]
        if len(r0):
            r0sel = r0.iloc[0]
            fr["best_differs_from_R0"] = fr.best != r0sel.best
            fr["group_differs_from_R0"] = fr.best_group != r0sel.best_group
            fr.to_csv(f"{OUT}/table_friedman.csv", index=False)

    # --- S2 effect sizes on RMSE between factor levels (geometric mean ratio vs reference level)
    rm = df[df.metric == "rmse"].groupby(["ds", "split", "cap", "L", "points", "truth", "model"])["value"].mean().reset_index()
    eff = []
    refs = dict(split="official", cap="none", L=15, points="all", truth="true")
    for F, ref in refs.items():
        others = [c for c in ["ds", "split", "cap", "L", "points", "truth", "model"] if c != F]
        w = rm.pivot_table(index=others, columns=F, values="value")
        if ref not in w.columns:
            continue
        for lev in w.columns:
            if lev == ref:
                continue
            r = np.log(w[lev] / w[ref]).dropna()
            if F == "truth":
                r = r[r.index.get_level_values("cap") != "none"]
            if not len(r):
                continue
            per = r.groupby(level="ds").mean().to_numpy()
            b = np.random.RandomState(1).randint(0, len(per), (2000, len(per)))
            eff.append(dict(factor=F, level=str(lev), ref=str(ref), gm_ratio=float(np.exp(per.mean())),
                            ci_lo=float(np.exp(np.percentile(per[b].mean(1), 2.5))), ci_hi=float(np.exp(np.percentile(per[b].mean(1), 97.5))), n_ds=len(per)))
    pd.DataFrame(eff).to_csv(f"{OUT}/table_effect_sizes.csv", index=False)

    # --- S3 variance decomposition of log RMSE (all points, true truth)
    try:
        import statsmodels.formula.api as smf
        from statsmodels.stats.anova import anova_lm
        v = base[base.metric == "rmse"].copy(); v["logr"] = np.log(v["value"].clip(lower=1e-6)); v["L"] = v["L"].astype(str)
        fit = smf.ols("logr ~ C(ds) + C(model) + C(cap) + C(L) + C(split) + C(model):C(cap) + C(model):C(L) + C(model):C(split) + C(ds):C(model)", data=v).fit()
        an = anova_lm(fit, typ=2); an["partial_eta2"] = an["sum_sq"] / (an["sum_sq"] + an.loc["Residual", "sum_sq"])
        an.reset_index().rename(columns={"index": "term"}).to_csv(f"{OUT}/table_anova.csv", index=False)
    except Exception as e:
        an = None; log("ANOVA skipped:", repr(e))

    # --- S5 Bayesian signed-rank: R0 winner vs runner-up under R0 and its one-factor neighbours
    bay = []
    try:
        import baycomp
        have_bay = True
    except Exception:
        have_bay = False
    if r0sel is not None:
        rk = sorted(models_present, key=lambda m: r0sel[f"rank_{m}"])
        w1, w2 = rk[0], rk[1]
        r0d = dict(split=R0["split"], cap=R0["cap"], L=R0["L"], points="all", truth="true", metric="rmse")
        neigh = [("R0", r0d)]
        levels = dict(split=["grouped", "leaky"], cap=["80", "50", "knee"], L=[5, 30], points=["trunc", "late"], metric=["mae", "nasa", "phm21", "alpha_lambda", "ph"])
        for F, levs in levels.items():
            for lv in levs:
                d = dict(r0d); d[F] = lv; neigh.append((f"{F}={lv}", d))
        neigh.append(("cap=50,truth=capped", dict(r0d, cap="50", truth="capped")))
        for lab, d in neigh:
            m = np.ones(len(idx), bool)
            for c, vv in d.items():
                m &= (idx[c].astype(str) == str(vv)).to_numpy()
            if not m.any():
                continue
            Sw = S[m][:, models_present.index(w1)]; Sr = S[m][:, models_present.index(w2)]      # (nds, seeds)
            rel = (Sr - Sw) / np.abs(Sr).mean(1, keepdims=True)                                   # >0: winner better
            row = dict(protocol=lab, winner=w1, runner_up=w2, mean_rel_diff=float(rel.mean()), n=int(rel.size))
            if have_bay:
                try:
                    pl, pr, pR = baycomp.SignedRankTest.probs(rel.ravel(), np.zeros(rel.size), rope=0.01)
                    row.update(p_winner_better=float(pl), p_rope=float(pr))
                except Exception as e:
                    row.update(bayes_error=repr(e)[:120])
            else:
                row.update(note="baycomp not installed")
            bay.append(row)
    pd.DataFrame(bay).to_csv(f"{OUT}/table_bayes_winner.csv", index=False)

    # --- figures
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        if len(prim):
            fig, ax = plt.subplots(figsize=(6, 3.2))
            y = np.arange(len(prim))
            ax.errorbar(prim.mean_excess_discord, y, xerr=[prim.mean_excess_discord - prim.ci_lo, prim.ci_hi - prim.mean_excess_discord], fmt="o")
            ax.axvline(0, color="k", lw=0.8); ax.axvline(0.05, color="gray", ls="--", lw=0.8)
            ax.set_yticks(y); ax.set_yticklabels(prim.factor); ax.set_xlabel("excess pairwise ranking discordance (beyond seed noise)")
            fig.tight_layout(); fig.savefig(f"{OUT}/fig_primary_excess.png", dpi=150); plt.close(fig)
        if r0sel is not None:
            fig, ax = plt.subplots(figsize=(6, 1.8))
            mr = np.array([r0sel[f"rank_{m}"] for m in models_present])
            ax.scatter(mr, np.zeros_like(mr))
            for m, r in zip(models_present, mr):
                ax.annotate(m, (r, 0), textcoords="offset points", xytext=(0, 6 if models_present.index(m) % 2 else -14), ha="center", fontsize=8)
            ax.plot([mr.min(), mr.min() + r0sel.cd], [0.3, 0.3], "k-"); ax.text(mr.min(), 0.4, f"CD={r0sel.cd:.2f}", fontsize=8)
            ax.set_yticks([]); ax.set_xlabel("mean rank over sub-datasets (R0)"); ax.set_ylim(-1, 1)
            fig.tight_layout(); fig.savefig(f"{OUT}/fig_cd_R0.png", dpi=150); plt.close(fig)
    except Exception as e:
        log("figures skipped:", repr(e))

    # --- summary
    lines = ["# PM-07 results summary (auto-generated)", "",
             f"Cells: {len(glob.glob(OUT + '/cells/*.npz'))}; complete protocol cells: {len(idx)}; sub-datasets: {sorted(df.ds.unique())}; "
             f"seeds: {nS}; half-splits: {N_HALVES}.", ""]
    if os.path.exists(f"{OUT}/errors.txt"):
        lines.append(f"**errors.txt has {sum(1 for _ in open(OUT + '/errors.txt', encoding='utf-8'))} lines** (check).")
    lines += ["## Primary (H1): excess ranking discordance per factor (row split_leaky = S4, outside the Holm family)", md(prim) if len(prim) else "(none)", ""]
    if len(fr) and r0sel is not None:
        lines += [f"## S1 Friedman/Nemenyi: R0 best = {r0sel.best}, best group = {r0sel.best_group}, CD = {r0sel.cd:.2f}",
                  f"Protocols where the Friedman-best model differs from R0: {int(fr.best_differs_from_R0.sum())} / {len(fr)}; "
                  f"where the best group differs: {int(fr.group_differs_from_R0.sum())} / {len(fr)}.", ""]
    if eff:
        lines += ["## S2 RMSE ratio vs reference level (geometric mean over sub-datasets)", md(pd.DataFrame(eff)), ""]
    if an is not None:
        lines += ["## S3 ANOVA of log RMSE (partial eta^2)", md(an.reset_index().rename(columns={"index": "term"}).query("term != 'Residual'")[["term", "df", "partial_eta2"]]), ""]
    if bay:
        lines += ["## S5 R0 winner vs runner-up under one-factor changes", md(pd.DataFrame(bay)), ""]
    tun = [json.load(open(f)) for f in glob.glob(f"{OUT}/tuning/*.json")]
    if tun:
        tt = pd.DataFrame([dict(ds=t["ds"], model=t["model"], val_rmse=t["best_val_rmse"], tune_sec=t["tune_sec"]) for t in tun])
        lines += [f"## Tuning ({N_TRIALS} trials each at R0, seed 0)", md(tt.groupby("model")[["val_rmse", "tune_sec"]].mean().reset_index()), ""]
    open(f"{OUT}/SUMMARY.md", "w", encoding="utf-8").write("\n".join(lines))
    log("analyse: wrote SUMMARY.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true"); ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--worker", type=int); ap.add_argument("--nworkers", type=int, default=1)
    a = ap.parse_args()
    if a.prepare:
        prepare()
    if a.worker is not None:
        worker(a.worker, a.nworkers)
    if a.analyse:
        analyse()
