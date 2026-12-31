"""Release policies, survey bootstrap and tests (protocol sections 6 to 10)."""
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
import relpol as R

B = 2000
POLICIES = ["Static", "Recalibrate", "Retrain", "Highest AUROC", "Lowest Brier", "Highest net benefit", "Average", "Release gate"]
GATE = dict(evidence=0.80, evidence_strong=0.975, lo=0.80, hi=1.25, budget=100.0, z_sub=-1.96)

class Study:
    """All predictions, outcomes and bootstrap weights for one task under one scenario."""

    def __init__(self, task, scenario="main", pt=None, B=B, seed=R.SEED, survey_weighted=False, releases=None):
        self.task, self.scenario, self.B = task, scenario, B
        d, self.preds, pt0 = R.task_data(R.load_cohort(), task, scenario)
        self.d, self.pt = d, pt0 if pt is None else pt
        self.pred = R.load_pred(task, scenario)
        assert len(next(iter(self.pred.values()))) == len(d)
        self.y, self.p = d["y"].to_numpy(float), d["p"].to_numpy()
        self.releases = list(R.TASKS[task]["primary"] if releases is None else releases)
        w = d["WTMEC2YR"].to_numpy(float) if survey_weighted else np.ones(len(d))
        self.rows, self.psu, self.W, self.w, self.strata = {}, {}, {}, {}, {}
        for q in range(3, len(R.PERIODS) + 1):                      # periods used as evidence or outcome
            r = np.flatnonzero(self.p == q); u, idx = np.unique(d["psu"].to_numpy()[r], return_inverse=True)
            h = d.groupby("psu")["stratum"].first().loc[u].to_numpy()
            self.rows[q], self.psu[q], self.strata[q] = r, idx, h
            self.w[q] = w[r] / w[r].mean()
            self.W[q] = self._rao_wu(h, np.random.default_rng([seed, q]))
        self._P, self._S, self._F = {}, {}, {}

    def _rao_wu(self, h, rng):
        """Rescaled bootstrap weights; row 0 is the original sample."""
        W = np.ones((self.B + 1, len(h)))
        for s in np.unique(h):
            c = np.flatnonzero(h == s); n = len(c)
            if n < 2: continue
            draws = rng.integers(0, n, size=(self.B, n - 1))
            counts = np.stack([(draws == i).sum(1) for i in range(n)], 1)
            W[1:, c] = counts * n / (n - 1)
        return W

    # ---- predictions of a "state": (candidate, version, recalibration period or 0) or ("AVG", version, 0)
    def prob(self, s, q):
        k = (s, q)
        if k not in self._P:
            c, j, r = s
            assert j < q and r < q, "a model may only be scored on a later period"
            if c == "AVG": v = np.mean([self.pred[a, j][self.rows[q]] for a in R.CANDS], axis=0)
            else:
                v = self.pred[c, j][self.rows[q]]
                if r:
                    v = R.apply_recal(v, R.fit_recal(self.pred[c, j][self.rows[r]], self.y[self.rows[r]], self.w[r]))
            self._P[k] = v
        return self._P[k]

    def cluster_sum(self, x, q):
        return np.bincount(self.psu[q], weights=x * self.w[q], minlength=self.W[q].shape[1])
    def mean(self, x, q, mask=None):
        """Weighted mean of x in period q: element 0 is the estimate, the rest are replicates."""
        m = np.ones(len(x)) if mask is None else mask.astype(float)
        return (self.W[q] @ self.cluster_sum(x * m, q)) / (self.W[q] @ self.cluster_sum(m, q))
    def nb_person(self, s, q, pt=None):
        """Per-person net benefit contribution, per 1,000."""
        pt = self.pt if pt is None else pt; y = self.y[self.rows[q]]; pos = self.prob(s, q) >= pt
        return 1000 * pos * (y - (1 - y) * pt / (1 - pt))
    def nb(self, s, q):
        k = ("nb", s, q)
        if k not in self._S: self._S[k] = self.mean(self.nb_person(s, q), q)
        return self._S[k]
    def brier(self, s, q):
        k = ("br", s, q)
        if k not in self._S: self._S[k] = self.mean((self.prob(s, q) - self.y[self.rows[q]]) ** 2, q)
        return self._S[k]
    def auroc(self, s, q):
        k = ("au", s, q)
        if k not in self._S:
            pr, y = self.prob(s, q), self.y[self.rows[q]]; o = np.argsort(pr, kind="stable")
            pr, y, c, w = pr[o], y[o], self.psu[q][o], self.w[q][o]
            new = np.r_[True, np.diff(pr) > 0]; g = np.cumsum(new) - 1; first = np.flatnonzero(new)
            out = np.empty(self.B + 1)
            for a in range(0, self.B + 1, 250):
                W = self.W[q][a:a + 250][:, c] * w
                pos = np.add.reduceat(W * y, first, axis=1); neg = np.add.reduceat(W * (1 - y), first, axis=1)
                cn = np.cumsum(neg, 1) - neg
                out[a:a + 250] = (pos * (cn + 0.5 * neg)).sum(1) / (pos.sum(1) * neg.sum(1))
            self._S[k] = out
        return self._S[k]
    def oe(self, s, q):
        k = ("oe", s, q)
        if k not in self._S: self._S[k] = self.mean(self.y[self.rows[q]], q) / self.mean(self.prob(s, q), q)
        return self._S[k]
    def slope(self, s, q):
        """Calibration slope. Replicates use one Newton step from the full-sample fit."""
        k = ("sl", s, q)
        if k not in self._S:
            z, y = R.logit(self.prob(s, q)), self.y[self.rows[q]]
            b = R.fit_recal(self.prob(s, q), y, self.w[q]); f = R.expit(b[0] + b[1] * z); v = f * (1 - f)
            g = np.stack([self.cluster_sum(y - f, q), self.cluster_sum((y - f) * z, q)], 1)
            H = np.stack([self.cluster_sum(v, q), self.cluster_sum(v * z, q), self.cluster_sum(v * z * z, q)], 1)
            G, Hw = self.W[q] @ g, self.W[q] @ H; det = Hw[:, 0] * Hw[:, 2] - Hw[:, 1] ** 2
            self._S[k] = b[1] + (Hw[:, 0] * G[:, 1] - Hw[:, 1] * G[:, 0]) / det
        return self._S[k]
    def flips(self, s1, s2, q):
        """Changed recommendations per 1,000 when s2 replaces s1."""
        k = (s1, s2, q)
        if k not in self._F:
            self._F[k] = np.zeros(self.B + 1) if s1 == s2 else self.mean(1000.0 * ((self.prob(s1, q) >= self.pt) != (self.prob(s2, q) >= self.pt)), q)
        return self._F[k]
    def se(self, x, q, mask=None):
        """Survey-design standard error of a mean (clusters within strata, linearized)."""
        m = np.ones(len(x)) if mask is None else mask.astype(float); n = (self.w[q] * m).sum(); mu = (self.w[q] * m * x).sum() / n
        t = self.cluster_sum((x - mu) * m, q); v = 0.0
        for h in np.unique(self.strata[q]):
            a = t[self.strata[q] == h]
            if len(a) > 1: v += len(a) / (len(a) - 1) * ((a - a.mean()) ** 2).sum()
        return np.sqrt(v) / n

    # ---- evidence on release day k: candidates trained to k-1, scored on period k
    def evidence(self, k):
        S = [(c, k - 1, 0) for c in R.CANDS]
        # Rounding removes floating-point noise, so exact ties are ties; the first candidate in R.CANDS then wins.
        return dict(auroc=np.round(np.stack([self.auroc(s, k) for s in S]), 10), brier=np.round(np.stack([self.brier(s, k) for s in S]), 12),
                    nb=np.round(np.stack([self.nb(s, k) for s in S]), 8))
    def groups(self, q):
        r = self.d.iloc[self.rows[q]]
        return [r["sex"].to_numpy() == "Men", r["sex"].to_numpy() == "Women"] + [r["age_band"].to_numpy() == a for a in ("20-44", "45-64", "65+")]

    def gate_check(self, live, chal, k, G):
        """All gate checks on period k, for the estimate and every replicate."""
        key = ("gate", live, chal, k, tuple(sorted(G.items())))
        if key not in self._S:
            d = self.nb_person(chal, k) - self.nb_person(live, k); se = self.se(d, k); dn = self.mean(d, k)
            pr = norm.cdf(dn / se) if se > 0 else np.zeros(self.B + 1)
            fl = self.flips(live, chal, k); oe, sl = self.oe(chal, k), self.slope(chal, k)
            calib = (oe >= G["lo"]) & (oe <= G["hi"]) & (sl >= G["lo"]) & (sl <= G["hi"])
            safe = np.ones(self.B + 1, bool)
            for m in self.groups(k):
                s = self.se(d, k, m)
                if s > 0: safe &= self.mean(d, k, m) / s >= G["z_sub"]
            ev, bud = pr >= G["evidence"], (fl <= G["budget"]) | (pr >= G["evidence_strong"])
            lo, ls = self.oe(live, k), self.slope(live, k)
            livebad = ~((lo >= G["lo"]) & (lo <= G["hi"]) & (ls >= G["lo"]) & (ls <= G["hi"]))
            self._S[key] = dict(ok=ev & calib & bud & safe, evidence=ev, calibration=calib, budget=bud, subgroups=safe,
                                livebad=livebad, prob=pr, delta=dn, flips=fl, oe=oe, slope=sl, live_oe=lo, live_slope=ls)
        return self._S[key]

    def run(self, gate=GATE):
        """Follow every policy through all releases, for the estimate and every replicate."""
        n, K = self.B + 1, self.releases; rows = np.arange(n)
        ev = {k: self.evidence(k) for k in K}; self.ev = ev
        pick = {k: dict(auroc=ev[k]["auroc"].argmax(0), brier=ev[k]["brier"].argmin(0), nb=ev[k]["nb"].argmax(0)) for k in K}
        C = R.CANDS; live = {pol: {} for pol in POLICIES}; self.gate_log = []
        for i, k in enumerate(K):
            c0 = pick[K[0]]["auroc"]
            live["Static"][k] = [(C[c], K[0], 0) for c in c0]
            live["Recalibrate"][k] = [(C[c], K[0], k if i else 0) for c in c0]
            live["Retrain"][k] = [(C[c], k, 0) for c in c0]
            for pol, m in (("Highest AUROC", "auroc"), ("Lowest Brier", "brier"), ("Highest net benefit", "nb")):
                live[pol][k] = [(C[c], k, 0) for c in pick[k][m]]
            live["Average"][k] = [("AVG", k, 0)] * n
            if i == 0: live["Release gate"][k] = list(live["Lowest Brier"][k])
            else:
                out = []
                for b in range(n):
                    old, ch = live["Release gate"][K[i - 1]][b], C[pick[k]["brier"][b]]
                    g = self.gate_check(old, (ch, k - 1, 0), k, gate)
                    new = (ch, k, 0) if g["ok"][b] else ((old[0], old[1], k) if g["livebad"][b] else old)
                    out.append(new)
                    if b == 0:
                        self.gate_log.append(dict(task=self.task, release_after=R.PERIODS[k - 1], live="|".join(map(str, old)), challenger=ch,
                            delta_nb=g["delta"][0], prob=g["prob"][0], changes_per_1000=g["flips"][0], challenger_oe=g["oe"][0], challenger_slope=g["slope"][0],
                            live_oe=g["live_oe"][0], live_slope=g["live_slope"][0], evidence=bool(g["evidence"][0]), calibration=bool(g["calibration"][0]),
                            budget=bool(g["budget"][0]), subgroups=bool(g["subgroups"][0]),
                            decision="replace" if g["ok"][0] else ("recalibrate" if g["livebad"][0] else "keep")))
                live["Release gate"][k] = out
        self.live = live
        def by_state(f, states):                                  # evaluate once per distinct state
            out = np.empty(n); s0 = {}
            for b, s in enumerate(states): s0.setdefault(s, []).append(b)
            for s, bs in s0.items(): out[bs] = f(s)[bs]
            return out
        self.NB = {pol: np.stack([by_state(lambda s: self.nb(s, k + 1), live[pol][k]) for k in K]) for pol in POLICIES}
        self.FL = {pol: np.stack([by_state(lambda s: self.flips(s[0], s[1], k + 1), list(zip(live[pol][K[i]], live[pol][k])))
                                  for i, k in enumerate(K[1:])]) for pol in POLICIES}
        cand = np.stack([np.stack([self.nb((c, k, 0), k + 1) for c in C]) for k in K])          # release x candidate x replicate
        self.cand_nb = cand
        self.NB["Average candidate (random choice)"] = cand.mean(1); self.NB["Best in hindsight"] = cand.max(1)
        allpos = []
        for k in K:
            y = self.y[self.rows[k + 1]]; allpos.append(self.mean(1000 * (y - (1 - y) * self.pt / (1 - self.pt)), k + 1))
        self.NB["Test everybody"] = np.stack(allpos)
        self.NB["Simple clinical rule"] = np.stack([self.rule_nb(k + 1) for k in K])
        self.rho = {}
        for m, sgn in (("auroc", 1), ("brier", -1), ("nb", 1)):
            self.rho[m] = np.stack([self._spearman(sgn * ev[k][m], cand[i]) for i, k in enumerate(K)])
        return self

    def rule_nb(self, q):
        r = self.d.iloc[self.rows[q]]; y = self.y[self.rows[q]]
        pos = (r["RIDAGEYR"].between(35, 70) & (r["BMXBMI"] >= 25)).to_numpy() if self.task == "A" else (r["told_diabetes"] == 1).to_numpy()
        return self.mean(1000 * pos * (y - (1 - y) * self.pt / (1 - self.pt)), q)

    @staticmethod
    def _spearman(a, b):
        ra, rb = rankdata(np.round(a, 8), axis=0), rankdata(np.round(b, 8), axis=0); ra -= ra.mean(0); rb -= rb.mean(0)
        den = np.sqrt((ra ** 2).sum(0) * (rb ** 2).sum(0))
        return np.divide((ra * rb).sum(0), den, out=np.zeros(den.shape), where=den > 0)

def ci(x):
    """Estimate (element 0) with a 95% percentile interval from the replicates."""
    return x[0], *np.percentile(x[1:], [2.5, 97.5])
def p_greater(diff):
    """One-sided bootstrap p-value for diff > 0."""
    return (1 + (diff[1:] <= 0).sum()) / len(diff)

def policy_table(S):
    ref, rows = S.NB["Highest AUROC"].mean(0), []
    for pol, nb in S.NB.items():
        m = nb.mean(0); e, lo, hi = ci(m); r = dict(task=S.task, policy=pol, net_benefit=e, nb_lo=lo, nb_hi=hi)
        if pol != "Highest AUROC":
            r["diff_vs_AUROC"], r["diff_lo"], r["diff_hi"] = ci(m - ref)
        if pol in S.FL: r["changes"], r["ch_lo"], r["ch_hi"] = ci(S.FL[pol].mean(0))
        rows.append(r)
    return pd.DataFrame(rows)

def hypotheses(S, margin=1.0):
    nb = {k: v.mean(0) for k, v in S.NB.items()}; rho = {k: v.mean(0) for k, v in S.rho.items()}; fl = {k: v.mean(0) for k, v in S.FL.items()}
    out = []
    def add(h, text, diff, p): e, lo, hi = ci(diff); out.append(dict(task=S.task, hypothesis=h, statement=text, estimate=e, lo=lo, hi=hi, p=p))
    d = nb["Highest net benefit"] - nb["Highest AUROC"]; add("H1a", "Net benefit: chosen by net benefit minus chosen by AUROC", d, p_greater(d))
    d = nb["Lowest Brier"] - nb["Highest AUROC"]; add("H1b", "Net benefit: chosen by Brier minus chosen by AUROC", d, p_greater(d))
    d = rho["nb"] - rho["auroc"]; add("H2a", "Rank agreement: net benefit minus AUROC", d, p_greater(d))
    d = rho["brier"] - rho["auroc"]; add("H2b", "Rank agreement: Brier minus AUROC", d, p_greater(d))
    d1, d2 = nb["Release gate"] - nb["Retrain"], fl["Retrain"] - fl["Release gate"]; p1, p2 = p_greater(d1 + margin), p_greater(d2)
    add("H3", "Gate minus Retrain, net benefit (margin -1)", d1, max(p1, p2))
    e, lo, hi = ci(-d2); out[-1].update(changes_diff=e, changes_lo=lo, changes_hi=hi, p_net_benefit=p1, p_changes=p2)
    return pd.DataFrame(out)

def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o): run = max(run, (m - i) * p[j]); adj[j] = min(1, run)
    return adj

def describe(S, pol, k, mask=None):
    """Descriptive metrics of one policy at release k on period k+1."""
    from sklearn.metrics import roc_auc_score, average_precision_score
    q, s = k + 1, S.live[pol][k][0]; y, p = S.y[S.rows[q]], S.prob(s, q); m = np.ones(len(y), bool) if mask is None else mask
    y, p = y[m], p[m]; pos = p >= S.pt
    return dict(task=S.task, policy=pol, release=S.releases.index(k) + 1 if k in S.releases else None, trained_to=R.PERIODS[s[1] - 1], tested_on=R.PERIODS[q - 1], model=s[0],
                recalibrated_on=R.PERIODS[s[2] - 1] if s[2] else "", n=len(y), cases=int(y.sum()), AUROC=roc_auc_score(y, p), AUPRC=average_precision_score(y, p),
                Brier=np.mean((p - y) ** 2), O_E=y.mean() / p.mean(), slope=R.fit_recal(p, y)[1], sensitivity=pos[y == 1].mean(), specificity=1 - pos[y == 0].mean(),
                tests_per_1000=1000 * pos.mean(), net_benefit=1000 * np.mean(pos * (y - (1 - y) * S.pt / (1 - S.pt))))
