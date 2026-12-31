"""Draws the three figures of the paper from the saved result tables. Run: python make_figures.py"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; O = HERE / "outputs"; F = HERE / "figures"; F.mkdir(exist_ok=True)
TITLE = {"A": "Task A: undiagnosed diabetes", "B": "Task B: raised urine albumin"}
INK, GREY, BLUE, ORANGE = "#222222", "#8a8a8a", "#0B5CAD", "#C2570C"

def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 600, "savefig.bbox": "tight", "axes.linewidth": 0.8})
def letter(ax, s): ax.text(-0.14, 1.06, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")

def fig_rank():
    rho, ceil = pd.read_csv(O / "rank_agreement.csv"), pd.read_csv(O / "noise_ceiling.csv"); keys = {"AUROC": "auroc", "Brier score": "brier", "Net benefit": "nb"}
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.0), sharey=True, layout="constrained")
    for ax, t, l in zip(axs, "AB", "ab"):
        ax.axhline(0, color="#bbbbbb", lw=0.8, zorder=0)
        for i, (m, k) in enumerate(keys.items()):
            r = rho[(rho.task == t) & (rho.metric == m)].iloc[0]; v = r.drop(["task", "metric", "mean", "lo", "hi"]).dropna().astype(float).to_numpy()
            ax.scatter(i - 0.22 + np.linspace(-0.09, 0.09, len(v)), v, s=14, facecolor="white", edgecolor=GREY, lw=0.9, zorder=2, label="One release" if i == 0 else None)
            ax.errorbar(i + 0.03, r["mean"], [[r["mean"] - r["lo"]], [r["hi"] - r["mean"]]], fmt="o", color=BLUE, ms=5.5, capsize=3, lw=1.5, zorder=3, label="Mean over releases, 95% interval" if i == 0 else None)
            ax.scatter(i + 0.26, ceil.loc[ceil.task == t, k].mean(), marker="D", s=30, color=ORANGE, zorder=3, label="Two halves of the same period" if i == 0 else None)
        ax.set_xticks(range(3), keys); ax.set_xlim(-0.5, 2.5); ax.set_ylim(-1.05, 1.05); ax.set_title(TITLE[t]); letter(ax, l); ax.set_xlabel("Evidence used to rank the 12 candidates")
    axs[0].set_ylabel("Rank agreement with net benefit\nin the next period (Spearman)")
    h, lab = axs[0].get_legend_handles_labels(); fig.legend(h, lab, loc="outside lower center", ncols=3, handletextpad=0.3, columnspacing=1.2)
    return fig

def fig_trade():
    p = pd.read_csv(O / "policy_results.csv"); fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.6), layout="constrained")
    POL = ["Static", "Recalibrate", "Retrain", "Highest AUROC", "Lowest Brier", "Highest net benefit", "Average", "Release gate"]
    MK = dict(zip(POL, ["s", "P", "^", "o", "v", "D", "*", "X"])); CO = {n: "#5b5b5b" for n in POL}; CO.update({"Average": BLUE, "Release gate": ORANGE})
    for ax, t, l in zip(axs, "AB", "ab"):
        x = p[(p.task == t) & p.changes.notna()].set_index("policy")
        for n in POL:
            r = x.loc[n]; ax.plot([r.ch_lo, r.ch_hi], [r.net_benefit] * 2, color=CO[n], lw=0.9, alpha=0.45); ax.plot([r.changes] * 2, [r.nb_lo, r.nb_hi], color=CO[n], lw=0.9, alpha=0.45)
            ax.scatter(r.changes, r.net_benefit, marker=MK[n], s=95 if n == "Average" else 42, color=CO[n], edgecolor="white", lw=0.6, zorder=3, label=n)
        ax.set_title(TITLE[t]); letter(ax, l); ax.set_xlabel("Changed recommendations\nper 1,000 people at each release"); ax.margins(0.06)
    axs[0].set_ylabel("Net benefit in the next period\n(per 1,000 people)")
    h, lab = axs[0].get_legend_handles_labels(); fig.legend(h, lab, loc="outside lower center", ncols=4, handletextpad=0.3, columnspacing=1.2)
    return fig

def fig_aging():
    perf = pd.read_csv(O / "candidate_performance.csv"); P_ = ["2005-2006", "2007-2008", "2009-2010", "2011-2012", "2013-2014", "2015-2016", "2017-2018", "2021-2023"]
    ALL = ["1999-2000", "2001-2002", "2003-2004"] + P_; perf = perf[~perf.model.str.contains("r", regex=False)]
    year = {p: int(p[:4]) + 0.5 for p in P_}; year["2021-2023"] = 2022; fig, axs = plt.subplots(2, 2, figsize=(6.5, 4.6), sharex=True, layout="constrained")
    for c, t in enumerate("AB"):
        for r, (m, lab) in enumerate((("AUROC", "AUROC"), ("O_E", "Observed / expected cases"))):
            ax = axs[r, c]; x = perf[perf.task == t]
            old = x[x.version == 3].pivot(index="tested_on", columns="model", values=m).loc[P_]; new = x[x.version == x.tested_on.map({p: i for i, p in enumerate(ALL)})].pivot(index="tested_on", columns="model", values=m).loc[P_]; X = [year[p] for p in P_]
            for d, col, ls, mk, name in ((old, ORANGE, "--", "s", "Trained once, on 1999-2004"), (new, BLUE, "-", "o", "Retrained on all earlier periods")):
                ax.plot(X, d.to_numpy(), color=col, lw=0.6, alpha=0.3); ax.plot(X, d.mean(1), color=col, ls=ls, marker=mk, ms=4, lw=1.6, label=name)
            if m == "O_E": ax.axhline(1, color="#999999", lw=0.8, zorder=0); ax.set_xlabel("Survey period (middle year)")
            else: ax.set_title(TITLE[t])
            ax.margins(0.05); letter(ax, "abcd"[2 * r + c])
            if c == 0: ax.set_ylabel(lab)
    for r in (0, 1):
        lo = min(a.get_ylim()[0] for a in axs[r]); hi = max(a.get_ylim()[1] for a in axs[r])
        if r: [a.set_ylim(lo, hi) for a in axs[r]]
    h, lab = axs[0, 0].get_legend_handles_labels(); fig.legend(h, lab, loc="outside lower center", ncols=2)
    return fig

FIGS = {"fig1_rank_agreement.png": fig_rank, "fig2_benefit_and_changes.png": fig_trade, "fig3_aging.png": fig_aging}
if __name__ == "__main__":
    style()
    for n, f in FIGS.items(): g = f(); g.savefig(F / n); plt.close(g); print("saved", n)
