"""Does implied volatility add value for drawdown management relative to conventional risk-management rules?

Conventional comparators, all with parameters fixed a priori and weights known in real time:
  * static equity/bills mix with the rule's average exposure to date (Section 5.11);
  * volatility-matched index, real time (Section 5.11);
  * 200-day moving-average timing (Faber, 2007);
  * 10% volatility targeting on 21-day realised volatility (Moreira and Muir, 2017);
  * trailing stop-loss: leave the index after a 10% fall from its highest close since entry, return when it
    closes at a new 63-day high;
  * drawdown control (Grossman and Zhou, 1993): exposure = min(1, m * (1 - a * M / W)) with a = 0.80
    (a 20% drawdown limit), m = 5 and M the strategy's highest value over the previous 252 days.

Incremental-value tests: spanning regressions of the VIX rule on the comparators (and the reverse), ensembles
with and without the VIX rule, crisis-by-crisis returns and bootstrap comparisons of maximum drawdown.
"""
import numpy as np
import pandas as pd
from config import *
from engine import *
from analysis import _sb_idx, R
from robustness import realtime_benchmarks, CRISES


def stop_loss(df, stop=0.10, reentry=63):
    p = df.tr.values
    hi = pd.Series(p).rolling(reentry).max().shift(1).values
    s = np.zeros(len(p)); state, peak = 1.0, p[0]
    for t in range(len(p)):
        if state == 1.0:
            peak = max(peak, p[t])
            if p[t] <= (1 - stop) * peak:
                state = 0.0
        else:
            if not np.isnan(hi[t]) and p[t] >= hi[t]:
                state, peak = 1.0, p[t]
        s[t] = state
    return backtest(df, s)


def drawdown_control(df, a=0.80, m=5.0, window=ANN):
    r, rf = df.r.values, df.rf.values
    T = len(r); W = np.ones(T); w = np.zeros(T); turn = np.zeros(T)
    prev = 0.0
    for t in range(1, T):
        lo = max(0, t - window)
        M = W[lo:t].max()
        wt = float(np.clip(m * (1 - a * M / W[t - 1]), 0, 1))
        w[t] = wt; turn[t] = abs(wt - prev); prev = wt
        W[t] = W[t - 1] * (1 + wt * r[t] + (1 - wt) * rf[t] - turn[t] * COST_BP / 1e4)
    ret = pd.Series(np.r_[0.0, W[1:] / W[:-1] - 1], index=df.index)
    return pd.DataFrame({"ret": ret, "pos": w, "turn": turn}, index=df.index)


def _cdar(ret, q=0.05):
    eq = (1 + ret).cumprod(); dd = (eq / eq.cummax() - 1).values
    k = max(int(q * len(dd)), 1)
    return float(-np.sort(dd)[:k].mean())


def run(df, P_vix):
    rng = np.random.default_rng(SEED + 7)
    B = realtime_benchmarks(df, P_vix)
    S = B["VIX 14/24 (headline)"]
    strat = {
        "VIX 14/24": S,
        "VIX 1%/1.5% implied move (a priori)": backtest(df, hysteresis(df.vix.values, 0.01 * np.sqrt(ANN) * 100, 0.015 * np.sqrt(ANN) * 100)),
        "Buy & hold": B["Buy & hold"],
        "Static mix, real-time": B["Static mix, real-time weight"],
        "Volatility-matched, real-time": B["Volatility-matched index, real-time"],
        "SMA-200 timing": B["SMA-200 timing"],
        "Volatility target 10%": B["Volatility target 10% (21-day)"],
        "Trailing stop-loss 10%": stop_loss(df),
        "Drawdown control (20% limit)": drawdown_control(df),
    }
    AP = "VIX 1%/1.5% implied move (a priori)"
    conv = ["SMA-200 timing", "Volatility target 10%", "Trailing stop-loss 10%", "Drawdown control (20% limit)"]
    ens = lambda ks: pd.DataFrame({"ret": sum(strat[k].ret for k in ks) / len(ks),
                                   "pos": sum(strat[k].pos for k in ks) / len(ks),
                                   "turn": sum(strat[k].turn for k in ks) / len(ks)})
    wf = pd.read_csv(TAB / "walkforward_returns.csv", index_col=0, parse_dates=True)
    strat["VIX, walk-forward thresholds"] = wf.reindex(df.index).fillna({"ret": 0.0, "pos": 0.0, "turn": 0.0})
    strat["Ensemble of conventional rules"] = ens(conv)
    strat["Ensemble + VIX 14/24"] = ens(conv + ["VIX 14/24"])
    rows = []
    for per, a in [("1991-2026", "1991"), ("2000-2026", "2000"), ("2010-2026", "2010")]:
        for k, b in strat.items():
            if k == "VIX, walk-forward thresholds" and a < "2000":
                continue
            m = summarise(b, df, a, None)
            m["CDaR95"] = _cdar(b.ret.loc[a:])
            m["AvgExposure"] = float(b.pos.loc[a:].mean())
            rows.append(dict(period=per, strategy=k, **m))
    T = pd.DataFrame(rows); T.to_csv(TAB / "tableR18_drawdown_management.csv", index=False)

    # crisis-by-crisis returns
    cr = []
    for n, a, b in CRISES:
        row = dict(episode=n)
        for k in ["VIX 14/24", AP, "Buy & hold", "SMA-200 timing", "Volatility target 10%", "Trailing stop-loss 10%", "Drawdown control (20% limit)"]:
            row[k] = float((1 + strat[k].ret.loc[a:b].iloc[1:]).prod() - 1)
        cr.append(row)
    pd.DataFrame(cr).to_csv(TAB / "tableR19_crisis_comparators.csv", index=False)

    # spanning regressions on monthly excess returns (Newey-West, 6 lags), from 1991
    AP = "VIX 1%/1.5% implied move (a priori)"
    mo = pd.DataFrame({k: strat[k].ret for k in ["VIX 14/24", AP, "Buy & hold"] + conv}).loc["1991":]
    mo["rf"] = df.rf.loc["1991":]
    mo = mo.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    ex = mo.drop(columns="rf").sub(mo.rf, axis=0)

    def nw(y, X, L=6):
        X = np.column_stack([np.ones(len(y)), X]); b = np.linalg.lstsq(X, y, rcond=None)[0]; u = y - X @ b
        Xi = np.linalg.inv(X.T @ X); Sg = (X * u[:, None]).T @ (X * u[:, None])
        for l in range(1, L + 1):
            G = (X[l:] * u[l:, None]).T @ (X[:-l] * u[:-l, None]); Sg += (1 - l / (L + 1)) * (G + G.T)
        se = np.sqrt(np.diag(Xi @ Sg @ Xi)); r2 = 1 - (u ** 2).sum() / ((y - y.mean()) ** 2).sum()
        return b, b / se, r2
    sp = []
    for dep in ["VIX 14/24", AP] + conv:
        regs = ["Buy & hold"] + [c for c in ["VIX 14/24"] + conv if c != dep] if dep != AP else ["Buy & hold"] + conv
        for label, xs in [("vs buy & hold", ["Buy & hold"]), ("vs all other rules", regs)]:
            b, t, r2 = nw(ex[dep].values, ex[xs].values)
            sp.append(dict(dependent=dep, regressors=label, alpha_ann=b[0] * 12, t_alpha=t[0], r2=r2,
                           **{f"beta_{x}": b[i + 1] for i, x in enumerate(xs)}))
    SP = pd.DataFrame(sp); SP.to_csv(TAB / "tableR20_spanning.csv", index=False)

    # bootstrap: probability that the VIX rule has the smaller maximum drawdown (block 126 days), 1991-2026
    mdd = lambda r: np.exp((np.cumsum(np.log1p(r)) - np.maximum.accumulate(np.cumsum(np.log1p(r)))).min()) - 1
    sv = S.ret.loc["1991":].values; Tn = len(sv)
    comp = {k: strat[k].ret.loc["1991":].values for k in strat if k not in ("VIX 14/24", "VIX, walk-forward thresholds")}
    cnt = {k: 0 for k in comp}; reps = 1000
    for _ in range(reps):
        i = _sb_idx(Tn, 126, rng); m0 = mdd(sv[i])
        for k, v in comp.items():
            cnt[k] += m0 > mdd(v[i])   # drawdowns are negative: larger = smaller loss
    R["dd_mgmt_exposure_vt"] = float(strat["Volatility target 10%"].pos.iloc[2:].mean())
    R["dd_mgmt"] = dict(p_vix_smaller_mdd={k: v / reps for k, v in cnt.items()},
                        spanning=SP.to_dict("records"))
    return T
