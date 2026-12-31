"""Shared code for the release-policy study (NHANES). Used by notebooks 02 to 09.

Sections: 1 settings, 2 cohort, 3 candidate models, 4 training, 5 metrics, 6 bootstrap, 7 release policies.
"""
from pathlib import Path
import json, time, warnings
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- 1. settings
HERE = Path(__file__).resolve().parent
DATA = HERE / "release_policy_study"
OUT = HERE / "outputs"; OUT.mkdir(exist_ok=True)
FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
SEED = 20261230

PERIODS = ["1999-2000", "2001-2002", "2003-2004", "2005-2006", "2007-2008", "2009-2010",
           "2011-2012", "2013-2014", "2015-2016", "2017-2018", "2021-2023"]
CBC = ["LBXWBCSI", "LBXLYPCT", "LBXMOPCT", "LBXNEPCT", "LBXEOPCT", "LBXBAPCT", "LBXRBCSI", "LBXHGB",
       "LBXHCT", "LBXMCVSI", "LBXMCHSI", "LBXMC", "LBXRDW", "LBXPLTSI", "LBXMPSI"]
BIO = ["LBXSAL", "LBXSATSI", "LBXSASSI", "LBXSAPSI", "LBXSBU", "LBXSCA", "LBXSCH", "LBXSC3SI", "LBXSGTSI",
       "LBXSGL", "LBXSIR", "LBXSPH", "LBXSTB", "LBXSTP", "LBXSTR", "LBXSUA", "LBXSCR", "LBXSNASI",
       "LBXSKSI", "LBXSCLSI"]                       # LDH is dropped (protocol, section 4)
PREDICTORS = ["age", "female"] + CBC + BIO           # 37
SKEWED = ["LBXWBCSI", "LBXEOPCT", "LBXBAPCT", "LBXPLTSI", "LBXSATSI", "LBXSASSI", "LBXSAPSI", "LBXSBU",
          "LBXSGTSI", "LBXSGL", "LBXSIR", "LBXSTB", "LBXSTR", "LBXSCR"]
TASKS = {
    "A": dict(name="Possible undiagnosed diabetes", ready="ready_A", case="case_A", pt=0.05,
              pts=[0.03, 0.05, 0.07, 0.10], releases=range(3, 11), primary=range(3, 11)),
    "B": dict(name="Raised urine albumin", ready="ready_B", case="case_B", pt=0.15,
              pts=[0.10, 0.15, 0.20, 0.25], releases=range(3, 11), primary=range(3, 10)),
}
ALGOS = ["LR", "SPL", "RF", "XGB", "LGB", "CAT"]
ALGO_NAMES = {"LR": "Logistic regression", "SPL": "Spline logistic", "RF": "Random forest",
              "XGB": "XGBoost", "LGB": "LightGBM", "CAT": "CatBoost"}
CANDS = [a + s for a in ALGOS for s in ("", "+r")]    # +r = logistic recalibration
CAND_NAMES = {a + s: ALGO_NAMES[a] + (", recalibrated" if s else "") for a in ALGOS for s in ("", "+r")}

# ---------------------------------------------------------------- 2. cohort
def load_cohort():
    """The analysis cohort saved by notebook 02 (built on the fly if it is not there yet)."""
    f = DATA / "analysis_cohort.csv.gz"
    return pd.read_csv(f) if f.exists() else build_cohort()

def build_cohort():
    """Participants who are eligible for at least one task, with the protocol's data steps applied."""
    d = pd.read_csv(DATA / "nhanes_participants.csv.gz")
    d["p"] = d["period"].map({x: i + 1 for i, x in enumerate(PERIODS)})     # period number 1..11
    d["age"] = d["RIDAGEYR"].clip(upper=80)
    d["female"] = (d["RIAGENDR"] == 2).astype(float)
    d["SCR_raw"] = d["LBXSCR"]
    y1, y4 = d["p"] == 1, d["p"] == 4
    d.loc[y1, "LBXSCR"] = 0.147 + 1.013 * d.loc[y1, "SCR_raw"]               # CDC codebook LAB18
    d.loc[y4, "LBXSCR"] = -0.016 + 0.978 * d.loc[y4, "SCR_raw"]              # CDC codebook BIOPRO_D
    d["psu"] = d["p"] * 1_000_000 + d["SDMVSTRA"] * 10 + d["SDMVPSU"]
    d["stratum"] = d["p"] * 1_000_000 + d["SDMVSTRA"]
    d["age_band"] = pd.cut(d["RIDAGEYR"], [19, 44, 64, 200], labels=["20-44", "45-64", "65+"]).astype(str)
    d["sex"] = np.where(d["RIAGENDR"] == 2, "Women", "Men")
    d["race"] = d["RIDRETH1"].map({1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic White",
                                   4: "Non-Hispanic Black", 5: "Other or multiracial"})
    suffix = ["", "_B", "_C", "_D", "_E", "_F", "_G", "_H", "_I", "_J", "_L"]
    q = pd.concat([pd.read_sas(DATA / "raw_nhanes" / f"DIQ{x}.xpt", format="xport")[["SEQN", "DIQ010"]] for x in suffix])
    d["told_diabetes"] = d["SEQN"].map(q.set_index("SEQN")["DIQ010"]).eq(1).astype(int)   # used only by the simple rule, Task B
    return d

def task_data(d, task, scenario="main"):
    """Rows, predictors, outcome and threshold for one task under one scenario."""
    t = TASKS[task]
    x = d[d[t["ready"]] == True].copy()                                     # noqa: E712
    y, pt, preds = x[t["case"]], t["pt"], list(PREDICTORS)
    if scenario == "alt_outcome":
        if task == "A": y, pt = x["case_A_alt"], 0.30
        else:           y = x["case_B_converted"]
    if scenario == "no_glucose": preds.remove("LBXSGL")
    if scenario == "raw_creatinine": x["LBXSCR"] = x["SCR_raw"]
    x["y"] = y.astype(int)
    if scenario == "complete_cases": x = x[x[preds].notna().all(axis=1)]
    return x.sort_values(["p", "SEQN"]).reset_index(drop=True), preds, pt

# ---------------------------------------------------------------- 3. candidate models
def grids():
    g = {
        "LR":  [dict(C=c) for c in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)],
        "SPL": [dict(C=c) for c in (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)],
        "RF":  [dict(max_features=m, min_samples_leaf=l) for m in ("sqrt", 0.33) for l in (10, 30, 80)],
        "XGB": [dict(max_depth=d, n_estimators=n, min_child_weight=w)
                for d, n, w in ((2, 150, 5), (2, 300, 5), (3, 150, 10), (3, 300, 10), (4, 150, 20), (5, 100, 20))],
        "LGB": [dict(num_leaves=l, n_estimators=n, min_child_samples=m)
                for l, n, m in ((4, 150, 50), (4, 300, 50), (8, 150, 50), (8, 300, 100), (16, 150, 100), (31, 100, 100))],
        "CAT": [dict(depth=d, iterations=n, l2_leaf_reg=r)
                for d, n, r in ((3, 200, 3), (3, 400, 3), (4, 200, 10), (4, 400, 10), (6, 200, 10), (6, 300, 30))],
    }
    return g

def make_model(algo, params, preds, seed=SEED):
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler, SplineTransformer, FunctionTransformer
    from sklearn.linear_model import LogisticRegression
    if algo in ("LR", "SPL"):
        steps = [LogSkewed([i for i, v in enumerate(preds) if v in SKEWED]), SimpleImputer(strategy="median"),
                 Winsorize(), StandardScaler()]
        if algo == "SPL":
            steps += [SplineTransformer(n_knots=5, degree=3, knots="quantile", extrapolation="linear"), StandardScaler()]
        return make_pipeline(*steps, LogisticRegression(C=params["C"], max_iter=3000))
    if algo == "RF":
        from sklearn.ensemble import RandomForestClassifier
        return make_pipeline(SimpleImputer(strategy="median"),
                             RandomForestClassifier(n_estimators=200, max_samples=0.5, n_jobs=-1, random_state=seed, **params))
    if algo == "XGB":
        from xgboost import XGBClassifier
        return XGBClassifier(learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0,
                             tree_method="hist", n_jobs=2, random_state=seed, eval_metric="logloss", **params)
    if algo == "LGB":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                              n_jobs=2, random_state=seed, verbose=-1, deterministic=True, force_row_wise=True, **params)
    from catboost import CatBoostClassifier
    return CatBoostClassifier(learning_rate=0.05, thread_count=2, random_seed=seed, verbose=0,
                              allow_writing_files=False, **params)

from sklearn.base import BaseEstimator, TransformerMixin
class LogSkewed(BaseEstimator, TransformerMixin):
    """log(1 + x) for laboratory values with a long right tail."""
    def __init__(self, cols=None): self.cols = cols
    def fit(self, X, y=None): return self
    def transform(self, X):
        X = np.array(X, dtype=float)
        X[:, self.cols] = np.log1p(np.clip(X[:, self.cols], 0, None))
        return X
class Winsorize(BaseEstimator, TransformerMixin):
    """Limit each predictor to the 0.1 to 99.9 percentile range of the training data."""
    def fit(self, X, y=None):
        self.lo_, self.hi_ = np.nanpercentile(X, [0.1, 99.9], axis=0); return self
    def transform(self, X): return np.clip(X, self.lo_, self.hi_)

EPS = 1e-6
def logit(p):
    p = np.clip(p, EPS, 1 - EPS); return np.log(p / (1 - p))
def expit(z): return 1 / (1 + np.exp(-z))
def fit_recal(p, y, w=None):
    """Logistic recalibration: intercept a and slope b in logit(q) = a + b*logit(p). Newton steps."""
    z = logit(p); X = np.column_stack([np.ones_like(z), z]); beta = np.array([0.0, 1.0])
    w = np.ones_like(z) if w is None else w
    for _ in range(50):
        q = expit(X @ beta); g = X.T @ (w * (y - q)); H = (X * (w * q * (1 - q))[:, None]).T @ X
        step = np.linalg.solve(H + 1e-9 * np.eye(2), g); beta = beta + np.clip(step, -2, 2)
        if np.abs(step).max() < 1e-8: break
    return beta
def apply_recal(p, ab): return expit(ab[0] + ab[1] * logit(p))
def logloss(y, p):
    p = np.clip(p, EPS, 1 - EPS); return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

# ---------------------------------------------------------------- 4. training
def folds_by_cluster(psu, k=3, seed=SEED):
    """Random folds that never split a survey cluster."""
    u = np.unique(psu); r = np.random.default_rng(seed).permutation(len(u)) % k
    return r[np.searchsorted(u, psu)]

def train_all(task, scenario="main", tuned=None, versions=None, log=print):
    """Train every candidate for every training window. Returns predictions, tuning table, recalibration table.

    pred[cand, j] holds predictions for ALL people in periods later than j (NaN for the training periods).
    """
    d, preds, _ = task_data(load_cohort(), task, scenario)
    X, y, p, psu = d[preds].to_numpy(float), d["y"].to_numpy(), d["p"].to_numpy(), d["psu"].to_numpy()
    pred, tune, recal = {}, [], []
    versions = range(2, len(PERIODS)) if versions is None else versions
    for j in versions:
        first = max(1, j - 2) if scenario == "recent3" else 1
        tr, fut = (p >= first) & (p <= j), p > j
        assert p[tr].max() < p[fut].min()                                   # no future data in training
        f = folds_by_cluster(psu[tr]); Xt, yt = X[tr], y[tr]
        for a in ALGOS:
            t0 = time.time(); best = None
            options = grids()[a] if tuned is None else [tuned[a, j]]
            for g in options:
                oof = np.empty(len(yt))
                for k in range(3):
                    m = make_model(a, g, preds)
                    m.fit(Xt[f != k], yt[f != k]); oof[f == k] = m.predict_proba(Xt[f == k])[:, 1]
                ll = logloss(yt, oof)
                tune.append(dict(task=task, scenario=scenario, version=j, algo=a, params=json.dumps(g), cv_logloss=ll))
                if best is None or ll < best[0]: best = (ll, g, oof)
            tune[-len(options) + [json.loads(t["params"]) for t in tune[-len(options):]].index(best[1])]["chosen"] = True
            m = make_model(a, best[1], preds); m.fit(Xt, yt)
            q = np.full(len(y), np.nan); q[fut] = m.predict_proba(X[fut])[:, 1]
            ab = fit_recal(best[2], yt)
            pred[a, j] = q; r = np.full(len(y), np.nan); r[fut] = apply_recal(q[fut], ab); pred[a + "+r", j] = r
            recal.append(dict(task=task, scenario=scenario, version=j, algo=a, intercept=ab[0], slope=ab[1]))
            log(f"{task} {scenario} v{j} {a} {best[1]} logloss {best[0]:.4f} ({time.time()-t0:.0f}s)")
    return pred, pd.DataFrame(tune), pd.DataFrame(recal)

def save_run(task, scenario, pred, tune, recal):
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / f"pred_{task}_{scenario}.npz", **{f"{c}|{j}": v.astype("float32") for (c, j), v in pred.items()})
    tune.to_csv(OUT / f"tuning_{task}_{scenario}.csv", index=False); recal.to_csv(OUT / f"recal_{task}_{scenario}.csv", index=False)

def load_pred(task, scenario="main"):
    z = np.load(OUT / f"pred_{task}_{scenario}.npz")
    return {(k.split("|")[0], int(k.split("|")[1])): z[k].astype(float) for k in z.files}

def load_tuned(task):
    t = pd.read_csv(OUT / f"tuning_{task}_main.csv"); t = t[t["chosen"] == True]   # noqa: E712
    return {(r.algo, r.version): json.loads(r.params) for r in t.itertuples()}
