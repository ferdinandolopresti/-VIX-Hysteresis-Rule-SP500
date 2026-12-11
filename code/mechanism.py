"""Why does the rule work, and when does it fail?

1. Predictive regressions (month-end sampling, overlapping horizons, Newey-West standard errors) of future
   realised volatility and future excess returns of the index on the VIX, past realised volatility, the
   variance risk premium and the rule's state.
2. Decomposition of the rule's performance into a volatility-timing and a return-timing component: the
   pure volatility-timing counterfactual removes all differences in the index's mean excess return between
   the rule's two states and keeps the differences in volatility.
3. Out-of-market spells: what the index did while the rule was in bills (losses avoided, gains missed),
   and rolling three-year performance relative to buy-and-hold.
"""
import numpy as np
import pandas as pd
from config import *
from engine import *
from analysis import R


def _nw(y, X, L):
    X = np.column_stack([np.ones(len(y)), X]); b = np.linalg.lstsq(X, y, rcond=None)[0]; u = y - X @ b
    Xi = np.linalg.inv(X.T @ X); S = (X * u[:, None]).T @ (X * u[:, None])
    for l in range(1, L + 1):
        G = (X[l:] * u[l:, None]).T @ (X[:-l] * u[:-l, None]); S += (1 - l / (L + 1)) * (G + G.T)
    se = np.sqrt(np.diag(Xi @ S @ Xi))
    r2 = 1 - (u ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return b, b / se, r2


# ============================================================================ 1. predictive regressions
def predictive_regressions(df):
    r, rf = df.r, df.rf
    ex = np.log1p(r) - np.log1p(rf)
    rv_past = r.rolling(21).std() * np.sqrt(ANN) * 100
    state = pd.Series(hysteresis(df.vix.values, *HEADLINE), index=df.index)   # rule's state at close t
    me = df.index.to_series().groupby(df.index.to_period("M")).max().values
    rows = []
    for h in [1, 3, 6, 12]:
        n = 21 * h
        fut_rv = r[::-1].rolling(n).std()[::-1].shift(-1) * np.sqrt(ANN) * 100
        fut_ex = ex[::-1].rolling(n).sum()[::-1].shift(-1) * 12 / h * 100  # annualised, %
        d = pd.DataFrame({"vix": df.vix, "rv": rv_past, "vrp": (df.vix ** 2 - rv_past ** 2) / 100,
                          "lo": (df.vix < HEADLINE[0]).astype(float), "hi": (df.vix > HEADLINE[1]).astype(float),
                          "on": state, "frv": fut_rv, "fex": fut_ex}).loc[me].dropna()
        L = max(h, 1) + 2
        specs = [("Realised vol", "frv", ["vix"]), ("Realised vol", "frv", ["rv"]), ("Realised vol", "frv", ["vix", "rv"]),
                 ("Excess return", "fex", ["vix"]), ("Excess return", "fex", ["vrp"]), ("Excess return", "fex", ["lo", "hi"]),
                 ("Excess return", "fex", ["on"])]
        for dep, y, xs in specs:
            b, t, r2 = _nw(d[y].values, d[xs].values, L)
            rows.append(dict(horizon_m=h, dependent=dep, regressors=" + ".join(xs), n=len(d),
                             **{f"b_{x}": b[i + 1] for i, x in enumerate(xs)}, **{f"t_{x}": t[i + 1] for i, x in enumerate(xs)},
                             const=b[0], r2=r2))
    T = pd.DataFrame(rows); T.to_csv(TAB / "tableR12_predictive.csv", index=False)
    R["predictive"] = T.to_dict("records")

    # conditional moments of the index while the rule is in and out of the market (days t+2 after the signal)
    S = vix_rule(df, *HEADLINE).iloc[2:]
    e = (df.r - df.rf).iloc[2:]
    cm = {}
    for k, m in [("in", S.pos > 0), ("out", S.pos == 0), ("all", S.pos >= 0)]:
        x = e[m]
        cm[k] = dict(share=float(m.mean()), mean_ann=float(x.mean() * ANN), vol_ann=float(x.std() * np.sqrt(ANN)),
                     sharpe=float(x.mean() / x.std() * np.sqrt(ANN)), skew=float(x.skew()),
                     worst_day=float(x.min()), p_down_2pct=float((x < -0.02).mean()))
    R["cond_moments"] = cm
    pd.DataFrame(cm).T.to_csv(TAB / "tableR13_conditional_moments.csv")
    return T


# ============================================================================ 2. decomposition
def decomposition(df):
    """Sharpe ratio of the rule's excess return under three counterfactual return processes for the index.

    actual           : observed index excess returns;
    vol timing only  : excess returns re-centred so that their mean is the same in both states (only the
                       difference in volatility remains);
    return timing only: excess returns re-scaled so that their volatility is the same in both states (only
                       the difference in mean remains)."""
    S = vix_rule(df, *HEADLINE).iloc[2:]
    w = S.pos.values
    e = (df.r - df.rf).iloc[2:].values
    on = w > 0
    mu, sd = e.mean(), e.std()
    e_vol = e.copy(); e_vol[on] += mu - e[on].mean(); e_vol[~on] += mu - e[~on].mean()
    e_ret = e.copy()
    for m in (on, ~on):
        e_ret[m] = e[m].mean() + (e[m] - e[m].mean()) * sd / e[m].std()
    sh = lambda x: x.mean() / x.std() * np.sqrt(ANN)
    out = {}
    for k, x in [("Actual", e), ("Volatility timing only", e_vol), ("Return timing only", e_ret), ("Neither", e - 0)]:
        if k == "Neither":
            x = np.where(on, (e - e[on].mean()) * sd / e[on].std() + mu, (e - e[~on].mean()) * sd / e[~on].std() + mu)
        out[k] = dict(rule=sh(w * x), index=sh(x), diff=sh(w * x) - sh(x))
    T = pd.DataFrame(out).T
    # contributions relative to an uninformed rule with the same time in the market ("Neither")
    base = out["Neither"]["rule"]
    vt = out["Volatility timing only"]["rule"] - base; rt = out["Return timing only"]["rule"] - base
    tot = out["Actual"]["rule"] - base
    T["contribution_vs_uninformed"] = T.rule - base
    T.to_csv(TAB / "tableR14_decomposition.csv")
    R["decomposition"] = out
    R["decomp_contrib"] = dict(uninformed=base, vol=vt, ret=rt, interaction=tot - vt - rt, total=tot, vol_share=vt / tot)
    # share of the index's variance and of its worst days that fall in the out-of-market state
    q = np.quantile(e, 0.01)
    R["risk_concentration"] = dict(var_share_out=float((e[~on] ** 2).sum() / (e ** 2).sum()),
                                   worst1pct_share_out=float((e[~on] <= q).sum() / (e <= q).sum()),
                                   share_days_out=float((~on).mean()))
    return T


# ============================================================================ 3. spells
def spells(df):
    S = vix_rule(df, *HEADLINE)
    pos = S.pos
    r = df.r
    rows = []
    out = pos == 0
    grp = (out != out.shift()).cumsum()
    for _, g in pos[out].groupby(grp[out]):
        a, b = g.index[0], g.index[-1]
        if a == df.index[0]:
            continue
        seg = r.loc[a:b]
        eq = (1 + seg).cumprod()
        rows.append(dict(start=a.date(), end=b.date(), days=len(seg), index_return=float(eq.iloc[-1] - 1),
                         bills_return=float((1 + df.rf.loc[a:b]).prod() - 1),
                         index_maxdd=float((eq / eq.cummax().clip(lower=1) - 1).min()),
                         # the position on day t reflects the signal of day t-2, so the VIX is read over the signal dates
                         vix_peak=float(df.vix.shift(2).loc[a:b].max())))
    T = pd.DataFrame(rows)
    T["net_effect"] = T.bills_return - T.index_return              # >0: loss avoided, <0: gain missed
    T.to_csv(TAB / "tableR15_out_spells.csv", index=False)
    R["spells_out"] = dict(n=len(T), share_avoided=float((T.net_effect > 0).mean()),
                           sum_avoided=float(T.net_effect[T.net_effect > 0].sum()), sum_missed=float(T.net_effect[T.net_effect < 0].sum()),
                           median_days=float(T.days.median()))
    # rolling three-year Sharpe difference
    e_s = (S.ret - df.rf); e_m = (df.r - df.rf)
    roll = lambda x: x.rolling(3 * ANN).mean() / x.rolling(3 * ANN).std() * np.sqrt(ANN)
    d = (roll(e_s) - roll(e_m)).dropna()
    R["rolling3y"] = dict(share_positive=float((d > 0).mean()), min=float(d.min()), max=float(d.max()),
                          share_positive_by_decade={int(k): float(v) for k, v in (d > 0).groupby((d.index.year // 10) * 10).mean().items()})
    d.to_frame("rolling3y_sharpe_diff").to_csv(TAB / "rolling3y_sharpe_diff.csv")
    return T


def run(df):
    predictive_regressions(df)
    decomposition(df)
    spells(df)
