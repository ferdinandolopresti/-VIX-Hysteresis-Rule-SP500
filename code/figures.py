"""Figures of the paper (PNG, 200 dpi) written to output/figures."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import PercentFormatter
from config import *
from engine import *

plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 200})
C1, C2, C3 = "#1f3b73", "#b5462f", "#7a7a7a"


def make_all(df):
    FIG.mkdir(parents=True, exist_ok=True)
    B, S = buy_hold(df), vix_rule(df, *HEADLINE)
    L2 = vix_rule(df, *HEADLINE, lev=2.0, spread_bp=BORROW_SPREAD_BP)
    eq = lambda b: (1 + b.ret.iloc[2:]).cumprod()

    # Figure 1: threshold surface
    g = pd.read_csv(TAB / "grid_full_sample.csv")
    ref = summarise(B, df)["Sharpe"]
    fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.7))
    for a, (col, ttl) in zip(axs, [("Sharpe", "Sharpe ratio"), ("MaxDD", "Maximum drawdown"), ("CAGR", "CAGR")]):
        pv = g.pivot(index="entry", columns="exit", values=col)
        norm = TwoSlopeNorm(vcenter=ref, vmin=np.nanmin(pv.values), vmax=np.nanmax(pv.values)) if col == "Sharpe" else None
        im = a.imshow(pv.values, origin="lower", aspect="auto", cmap="RdBu" if col == "Sharpe" else "viridis", norm=norm,
                      extent=[pv.columns.min(), pv.columns.max(), pv.index.min(), pv.index.max()])
        a.plot(HEADLINE[1], HEADLINE[0], marker="*", color="gold", mec="k", ms=9)
        a.plot(PRIOR[1], PRIOR[0], marker="o", color="w", mec="k", ms=4)
        a.set_title(ttl, fontsize=8); a.set_xlabel("Exit threshold $X$")
        cb = fig.colorbar(im, ax=a, fraction=0.05, pad=0.02); cb.ax.tick_params(labelsize=6)
    axs[0].set_ylabel("Entry threshold $E$")
    fig.tight_layout(); fig.savefig(FIG / "fig1_heatmaps.png"); plt.close()

    # Figure 2: equity and drawdowns
    fig, ax = plt.subplots(2, 1, figsize=(6.5, 5.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for lbl, b, c, lw in [("Buy & hold S&P 500 TR", B, C3, 1.0), ("VIX 14/24", S, C1, 1.3), ("VIX 14/24, 2x (bills + 50 bp)", L2, C2, 1.0)]:
        e = eq(b); ax[0].plot(e.index, e, color=c, lw=lw, label=lbl); ax[1].plot(e.index, e / e.cummax() - 1, color=c, lw=0.8)
    ax[0].set_yscale("log"); ax[0].set_ylabel("Growth of 1 (log)"); ax[0].legend(frameon=False, fontsize=8)
    ax[1].set_ylabel("Drawdown"); ax[1].yaxis.set_major_formatter(PercentFormatter(1.0))
    fig.tight_layout(); fig.savefig(FIG / "fig2_equity.png"); plt.close()

    # Figure 3: VIX and state
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    ax.plot(df.index, df.vix, color="k", lw=0.4)
    ax.fill_between(df.index, 0, 85, where=S.pos > 0, color=C1, alpha=0.15, lw=0, label="Invested in S&P 500")
    ax.axhline(HEADLINE[0], color=C1, ls="--", lw=0.8); ax.axhline(HEADLINE[1], color=C2, ls="--", lw=0.8)
    ax.set_ylim(8, 85); ax.set_ylabel("VIX"); ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "fig3_vix_state.png"); plt.close()

    # Figure 4: conditional returns by VIX bucket
    cond = pd.read_csv(TAB / "vix_buckets.csv", index_col=0)
    lab = [s.replace("(", "").replace("]", "").replace(", ", "–") for s in cond.index]
    fig, ax = plt.subplots(figsize=(6.5, 2.5))
    ax.bar(range(len(cond)), cond.mean_ann, color=[C1 if i < 2 else (C2 if i >= 6 else C3) for i in range(len(cond))])
    ax.set_xticks(range(len(cond))); ax.set_xticklabels(lab, fontsize=7); ax.set_xlabel("VIX level at signal date")
    ax.set_ylabel("Annualised mean return"); ax.yaxis.set_major_formatter(PercentFormatter(1.0)); ax.axhline(0, color="k", lw=0.4)
    ax2 = ax.twinx(); ax2.plot(range(len(cond)), cond.vol_ann, "k.-", lw=0.8, ms=4)
    ax2.set_ylabel("Annualised vol"); ax2.yaxis.set_major_formatter(PercentFormatter(1.0))
    fig.tight_layout(); fig.savefig(FIG / "fig4_buckets.png"); plt.close()

    # Figure 5: rolling Sharpe
    w = 756
    roll = lambda b: ((b.ret - df.rf).rolling(w).mean() / (b.ret - df.rf).rolling(w).std() * np.sqrt(ANN))
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    ax.plot(df.index, roll(S), color=C1, lw=0.9, label="VIX 14/24"); ax.plot(df.index, roll(B), color=C3, lw=0.9, label="Buy & hold")
    ax.axhline(0, color="k", lw=0.4); ax.set_ylabel("Rolling 3-year Sharpe"); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig5_rolling.png"); plt.close()

    # Figure 6: walk-forward
    wf = pd.read_csv(TAB / "walkforward_returns.csv", index_col=0, parse_dates=True)
    wgt = (S.pos.iloc[2:] > 0).mean()
    st_ = wgt * df.r.loc["2000":] + (1 - wgt) * df.rf.loc["2000":]
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    ax.plot(wf.index, (1 + wf.ret).cumprod(), color=C1, lw=1, label="VIX walk-forward (expanding re-optimisation)")
    ax.plot(wf.index, (1 + df.r.loc["2000":]).cumprod(), color=C3, lw=1, label="Buy & hold")
    ax.plot(wf.index, (1 + st_).cumprod(), color=C2, lw=0.8, ls="--", label="Static 44% equity (full-sample weight)")
    ax.set_yscale("log"); ax.legend(frameon=False, fontsize=7); ax.set_ylabel("Growth of 1 (log)")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ax.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 4, 8])); ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    fig.tight_layout(); fig.savefig(FIG / "fig6_walkforward.png"); plt.close()

    # Figure 7: alternative configurations, risk/return map (full sample or 2008+)
    v = pd.read_csv(TAB / "table9_variants.csv")
    v = v[v.period == "2010-2026"]
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    for _, r in v.iterrows():
        code = r.variant.split(".")[0] if r.variant != "Buy & hold" else "B&H"
        c = C1 if code == "A" else (C3 if code == "B&H" else C2)
        ax.scatter(-r.MaxDD, r.CAGR, color=c, s=22, zorder=3); ax.annotate(code, (-r.MaxDD, r.CAGR), xytext=(4, 3), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Maximum drawdown, 2010–2026"); ax.set_ylabel("CAGR, 2010–2026")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0)); ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    fig.tight_layout(); fig.savefig(FIG / "fig7_variants.png"); plt.close()


def fig_threshold_paths():
    """Figure 8: thresholds chosen each January by the walk-forward procedure."""
    ch = pd.read_csv(TAB / "walkforward_choices_all.csv")
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.9), sharey=True)
    sets = [("Expanding from 1990", "Sharpe", C1, "-"), ("Expanding from 1990", "Calmar", C2, "--"),
            ("Rolling 10 years", "Sharpe", C3, "-"), ("Rolling 5 years", "Sharpe", "#d9a441", ":")]
    for a, col, ttl in [(axs[0], "entry", "Entry threshold $E$"), (axs[1], "exit", "Exit threshold $X$")]:
        for w, c, color, ls in sets:
            d = ch[(ch.window == w) & (ch.criterion == c)]
            a.step(d.year, d[col], where="post", color=color, ls=ls, lw=1.3, label=f"{w}, {c}")
        a.axhline(HEADLINE[0] if col == "entry" else HEADLINE[1], color="k", lw=0.6, alpha=0.4)
        a.set_title(ttl, fontsize=8); a.set_xlabel("Year of application")
    axs[0].set_ylabel("VIX level")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.5, frameon=False, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(FIG / "fig8_threshold_paths.png"); plt.close()


def fig_rolling(df):
    """Figure 9: rolling three-year Sharpe-ratio difference, rule minus buy-and-hold, with out-of-market periods."""
    d = pd.read_csv(TAB / "rolling3y_sharpe_diff.csv", index_col=0, parse_dates=True).iloc[:, 0]
    pos = vix_rule(df, *HEADLINE).pos
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    ax.fill_between(pos.index, d.min() - 0.1, d.max() + 0.1, where=(pos == 0).values, color=C3, alpha=0.15, lw=0, label="Rule in Treasury bills")
    ax.plot(d.index, d.values, color=C1, lw=1.0, label="Rolling 3-year Sharpe difference")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylim(d.min() - 0.1, d.max() + 0.1); ax.set_ylabel("Rule minus index")
    ax.legend(fontsize=6.5, frameon=False, loc="lower left", ncol=2)
    fig.tight_layout(); fig.savefig(FIG / "fig9_rolling_sharpe.png"); plt.close()
