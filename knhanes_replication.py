"""KNHANES replication of the release-policy study. NOT RUN: the files need the researcher's own data-use pledge.

1. Get the yearly base files (HN11_ALL to HN25_ALL, SAS or SPSS) from https://knhanes.kdca.go.kr after accepting the pledge yourself.
2. Put them in the folder knhanes_raw/ next to this script. Do not upload them anywhere else.
3. Run:  python knhanes_replication.py counts      (eligibility and cases only; look at this first)
         python knhanes_replication.py run         (trains and evaluates; several hours on two cores)
4. Share only the files in outputs_knhanes/. They hold totals, no individual records.

The design is the NHANES protocol with these differences, fixed before any KNHANES data were seen:
  * one period = one survey year, 2011 to 2025; the first training window is 2011-2013;
  * age 20+; known diabetes = DE1_dg or treatment; known kidney disease = DN1_dg;
  * predictors are the values KNHANES has: age, sex, 8 blood-count and 7 chemistry values (glucose is FASTING);
  * the two countries are never pooled, and models are never moved from one to the other in the main analysis;
  * the 2022 change of laboratory stays in as a real shift; HbA1c after conversion (y = 1.034x - 0.0448 for 2022 on) is a sensitivity analysis;
  * survey years in which urine albumin was not measured are left out of Task B.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import relpol as R

RAW = HERE / "knhanes_raw"
YEARS = list(range(2011, 2026))
MAP = {"HE_WBC": "LBXWBCSI", "HE_RBC": "LBXRBCSI", "HE_HB": "LBXHGB", "HE_HCT": "LBXHCT", "HE_Bplt": "LBXPLTSI", "HE_MCV": "LBXMCVSI", "HE_MCH": "LBXMCHSI",
       "HE_MCHC": "LBXMC", "HE_ast": "LBXSASSI", "HE_alt": "LBXSATSI", "HE_BUN": "LBXSBU", "HE_crea": "LBXSCR", "HE_chol": "LBXSCH", "HE_TG": "LBXSTR", "HE_glu": "LBXSGL"}
NEED = ["ID", "year", "age", "sex", "psu", "kstrata", "wt_itvex", "HE_prg", "HE_HbA1c", "HE_Ualb", "HE_Ucrea", "DE1_dg", "DE1_31", "DN1_dg", "HE_BMI", *MAP]

def read_year(y):
    import pyreadstat
    for f in sorted(RAW.glob("*")):
        if f.stem.lower() == f"hn{y % 100:02d}_all":
            d, _ = (pyreadstat.read_sas7bdat if f.suffix.lower() == ".sas7bdat" else pyreadstat.read_sav)(str(f)); break
    else: return None, None
    lower = {c.lower(): c for c in d.columns}
    out = pd.DataFrame({n: d[lower[n.lower()]] if n.lower() in lower else np.nan for n in NEED}); out["year"] = y
    return out, [n for n in NEED if n.lower() not in lower]

def build():
    parts, absent = [], {}
    for y in YEARS:
        d, a = read_year(y)
        if d is None: print("no file for", y); continue
        parts.append(d); absent[y] = a
    x = pd.concat(parts, ignore_index=True); num = [c for c in NEED if c not in ("ID", "psu")]; x[num] = x[num].apply(pd.to_numeric, errors="coerce")
    d = x.rename(columns=MAP); used = sorted(d["year"].unique()); d["p"] = d["year"].map({y: i + 1 for i, y in enumerate(used)})
    d["SEQN"] = np.arange(len(d)); d["female"] = (d["sex"] == 2).astype(float); d["RIDAGEYR"] = d["age"]; d["age"] = d["age"].clip(upper=80); d["BMXBMI"] = d["HE_BMI"]; d["WTMEC2YR"] = d["wt_itvex"].fillna(0)
    d["stratum"] = d["year"] * 100_000 + d["kstrata"]; d["psu"] = pd.factorize(d["year"].astype(str) + "_" + d["psu"].astype(str))[0]; d["SCR_raw"] = d["LBXSCR"]
    d["ACR"] = (d["HE_Ualb"] / d["HE_Ucrea"] * 100).round(2)
    d["age_band"] = pd.cut(d["RIDAGEYR"], [19, 44, 64, 200], labels=["20-44", "45-64", "65+"]).astype(str); d["sex"] = np.where(d["female"] == 1, "Women", "Men"); d["race"] = "Korean"
    d["told_diabetes"] = (d["DE1_dg"] == 1).astype(int)
    labs = d[list(MAP.values())].notna().sum(axis=1) >= 8; base = (d["RIDAGEYR"] >= 20) & (d["HE_prg"] != 1)
    d["ready_A"] = base & labs & d["HE_HbA1c"].notna() & (d["DE1_dg"] == 0) & (d["DE1_31"] != 1)
    d["ready_B"] = base & labs & d["ACR"].notna() & (d["DN1_dg"] == 0)
    d["case_A"] = np.where(d["ready_A"], d["HE_HbA1c"].round(2) >= 6.5, np.nan); d["case_B"] = np.where(d["ready_B"], d["ACR"] >= 30, np.nan)
    d["case_A_alt"], d["case_B_converted"] = d["case_A"], d["case_B"]
    return d, absent, used

def main(mode):
    d, absent, used = build(); OUT = HERE / "outputs_knhanes"; OUT.mkdir(exist_ok=True)
    c = pd.DataFrame({f"{t}_{k}": d[d[f"ready_{t}"]].groupby("year")[f"case_{t}"].agg({"people": "size", "cases": "sum"}[k]) for t in "AB" for k in ("people", "cases")}).fillna(0).astype(int)
    c.to_csv(OUT / "counts.csv"); print(c); print("Variables absent by year:", {k: v for k, v in absent.items() if v})
    if mode != "run": return
    import policies as P
    R.OUT, R.PERIODS, R.PREDICTORS = OUT, [str(y) for y in used], ["age", "female", *MAP.values()]
    for t in "AB":
        ok = c.index[c[f"{t}_cases"] >= 30]; keep = {y: i + 1 for i, y in enumerate(ok)}
        if len(ok) < 6: print("Task", t, ": too few usable years"); continue
        x = d[d["year"].isin(ok)].copy(); x["p"] = x["year"].map(keep); R.PERIODS = [str(y) for y in ok]; R.load_cohort = lambda x=x: x
        K = range(3, len(ok)); R.TASKS[t].update(releases=K, primary=K); R.save_run(t, "main", *R.train_all(t)); s = P.Study(t).run()
        P.policy_table(s).to_csv(OUT / f"policy_results_{t}.csv", index=False); P.hypotheses(s).to_csv(OUT / f"hypotheses_{t}.csv", index=False); print(P.policy_table(s).round(2).to_string())

if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else "counts")
