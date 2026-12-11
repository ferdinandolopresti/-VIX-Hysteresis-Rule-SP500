"""Where do the thresholds come from, and how much does the choice matter out of sample?

1. Economic reading: VIX / sqrt(252) is the market's expected daily move. An a priori rule that enters when
   the implied daily move is below 1% and exits when it is above 1.5% needs no search at all.
2. Adaptive thresholds that use only past data: the quantiles of the headline thresholds in the 1990s are
   carried forward on an expanding or rolling window of VIX history.
3. Drawdown-oriented selection criteria: Calmar ratio (on CAGR in excess of bills, so that near-cash rules do not win), Ulcer performance index, return over conditional
   drawdown at risk (CDaR 95%) and the highest CAGR within a 20% drawdown budget, next to the Sharpe ratio.
4. Walk-forward selection with each criterion and with expanding or rolling (5, 10, 15 years) calibration.
"""
import numpy as np
import pandas as pd
from config import *
from engine import *
from analysis import grid_values, smoothed_pick, R

CRITERIA = ["Sharpe", "Calmar", "Ulcer performance index", "Return / CDaR95", "Max CAGR, MaxDD within 20%"]
WINDOWS = {"Expanding from 1990": None, "Rolling 15 years": 15, "Rolling 10 years": 10, "Rolling 5 years": 5}


# ============================================================================ 1. economic reading
def economic_thresholds(df):
    v = df.vix
    rows = []
    for lvl in [12, 14, 15.87, 16, 20, 23.81, 24, 30]:
        rows.append(dict(vix=lvl, implied_daily_move_pct=lvl / np.sqrt(ANN), implied_monthly_move_pct=lvl / np.sqrt(12),
                         percentile=float((v < lvl).mean()), share_1990s=float((v.loc[:"1999"] < lvl).mean()),
                         share_2010s=float((v.loc["2010":"2019"] < lvl).mean())))
    pd.DataFrame(rows).to_csv(TAB / "tableR8_threshold_reading.csv", index=False)
    # realised volatility over the next 21 days, conditional on the VIX bucket
    fut = df.r[::-1].rolling(21).std()[::-1].shift(-1) * np.sqrt(ANN) * 100
    bk = pd.cut(v, [0, 14, 24, 100], labels=["VIX < 14", "14-24", "VIX > 24"])
    R["realised_by_regime"] = {str(k): dict(vix=float(v[bk == k].mean()), realised_next21=float(fut[bk == k].mean()),
                                            share_days=float((bk == k).mean())) for k in bk.cat.categories}
    e, x = 0.01 * np.sqrt(ANN) * 100, 0.015 * np.sqrt(ANN) * 100
    b = backtest(df, hysteresis(v.values, e, x))
    R["a_priori_rule"] = dict(entry=e, exit=x, full=summarise(b, df), from2004=summarise(b, df, "2004", None),
                              from2010=summarise(b, df, "2010", None))
    return b


# ============================================================================ 2. adaptive thresholds
def adaptive_thresholds(df, train_end="1999-12-31"):
    v = df.vix
    qe = float((v.loc[:train_end] < HEADLINE[0]).mean())
    qx = float((v.loc[:train_end] < HEADLINE[1]).mean())
    out, rows = {}, []
    specs = {"Expanding quantiles": v.expanding(min_periods=ANN * 5),
             "Rolling 10-year quantiles": v.rolling(ANN * 10, min_periods=ANN * 5),
             "Rolling 5-year quantiles": v.rolling(ANN * 5, min_periods=ANN * 5)}
    for k, roll in specs.items():
        e_t = roll.quantile(qe).shift(1); x_t = roll.quantile(qx).shift(1)
        s = np.full(len(v), np.nan)
        s[(v < e_t).values] = 1.0; s[(v > x_t).values] = 0.0
        s = pd.Series(s, index=v.index).ffill().fillna(0.0)
        s[e_t.isna()] = hysteresis(v.values, *HEADLINE)[e_t.isna().values]  # before enough history: fixed rule
        b = backtest(df, s.values)
        out[k] = b
        for per, a in [("2000-2026", "2000"), ("2010-2026", "2010")]:
            m = summarise(b, df, a, None)
            rows.append(dict(rule=k, period=per, entry_end=float(e_t.iloc[-1]), exit_end=float(x_t.iloc[-1]), **m))
    for per, a in [("2000-2026", "2000"), ("2010-2026", "2010")]:
        rows.append(dict(rule="Fixed 14/24", period=per, entry_end=14.0, exit_end=24.0, **summarise(vix_rule(df, *HEADLINE), df, a, None)))
        rows.append(dict(rule="Buy & hold", period=per, entry_end=np.nan, exit_end=np.nan, **summarise(buy_hold(df), df, a, None)))
    pd.DataFrame(rows).to_csv(TAB / "tableR9_adaptive_thresholds.csv", index=False)
    R["adaptive_quantiles"] = dict(q_entry=qe, q_exit=qx)
    return out


# ============================================================================ 3-4. criteria and calibration windows
def _criteria(X, rf):
    """Selection criteria for every column of the return matrix X (T x K)."""
    T = X.shape[0]
    ex = X - rf[:, None]
    L = np.cumsum(np.log1p(X), 0)
    dd = np.expm1(L - np.maximum.accumulate(L, 0))
    mdd = dd.min(0)
    cagr = np.exp(L[-1] * ANN / T) - 1
    rfc = np.exp(np.log1p(rf).sum() * ANN / T) - 1
    sd = ex.std(0)
    sharpe = np.where(sd > 0, ex.mean(0) / np.where(sd > 0, sd, 1) * np.sqrt(ANN), np.nan)
    ulcer = np.sqrt((dd ** 2).mean(0))
    k = max(int(0.05 * T), 1)
    cdar = -np.sort(dd, 0)[:k].mean(0)
    xs = cagr - rfc
    with np.errstate(divide="ignore", invalid="ignore"):
        out = {"Sharpe": sharpe,
               "Calmar": np.where(mdd < 0, xs / -mdd, np.nan),
               "Ulcer performance index": np.where(ulcer > 0, xs / ulcer, np.nan),
               "Return / CDaR95": np.where(cdar > 0, xs / cdar, np.nan),
               "Max CAGR, MaxDD within 20%": np.where(mdd >= -0.20, cagr, np.nan)}
    return out


def _surface(vals, keys, E, X):
    Z = np.full((len(E), len(X)), np.nan)
    for (e, x), z in zip(keys, vals):
        Z[np.searchsorted(E, e), np.searchsorted(X, x)] = z
    return Z


def criteria_walkforward(df, P_vix, first_year=2000):
    E, Xg = grid_values()
    keys = list(P_vix.keys())
    Rm = np.column_stack([P_vix[k].ret.values for k in keys])
    Pm = np.column_stack([P_vix[k].pos.values for k in keys])
    rf = df.rf.values; idx = df.index
    # full-sample choice by each criterion
    rows = []
    full = _criteria(Rm[2:], rf[2:])
    for c in CRITERIA:
        e, x, _ = smoothed_pick(_surface(full[c], keys, E, Xg), E, Xg)
        m = summarise(P_vix[(e, x)], df)
        rows.append(dict(criterion=c, entry=e, exit=x, **m))
    pd.DataFrame(rows).to_csv(TAB / "tableR10_criteria_full_sample.csv", index=False)

    # walk-forward: for each criterion and window, re-select every January using only past data
    years = range(first_year, idx[-1].year + 1)
    yr = idx.year.values
    res, paths, choices = [], {}, []
    for wname, wlen in WINDOWS.items():
        picks = {c: [] for c in CRITERIA}
        for y in years:
            lo = idx[2] if wlen is None else pd.Timestamp(f"{y - wlen}-01-01")
            m = (idx >= lo) & (yr < y)
            crit = _criteria(Rm[m], rf[m])
            for c in CRITERIA:
                e, x, _ = smoothed_pick(_surface(crit[c], keys, E, Xg), E, Xg)
                picks[c].append((y, e, x)); choices.append(dict(window=wname, criterion=c, year=y, entry=e, exit=x))
        for c in CRITERIA:
            pos = pd.Series(0.0, index=idx)
            for y, e, x in picks[c]:
                j = keys.index((e, x)); sel = yr == y
                pos[sel] = Pm[sel, j]
            turn = pos.diff().abs().fillna(0)
            b = pd.DataFrame({"ret": pos * df.r + (1 - pos) * df.rf - turn * COST_BP / 1e4, "pos": pos, "turn": turn})
            paths[(wname, c)] = b
            for per, a in [(f"{first_year}-2026", str(first_year)), ("2010-2026", "2010")]:
                mm = summarise(b, df, a, None)
                ee = [p[1] for p in picks[c] if p[0] >= int(a)]; xx = [p[2] for p in picks[c] if p[0] >= int(a)]
                res.append(dict(window=wname, criterion=c, period=per, entry_med=np.median(ee), entry_min=min(ee), entry_max=max(ee),
                                exit_med=np.median(xx), exit_min=min(xx), exit_max=max(xx),
                                changes=int(sum(1 for i in range(1, len(ee)) if (ee[i], xx[i]) != (ee[i - 1], xx[i - 1]))), **mm))
    T = pd.DataFrame(res); T.to_csv(TAB / "tableR11_walkforward_criteria.csv", index=False)
    pd.DataFrame(choices).to_csv(TAB / "walkforward_choices_all.csv", index=False)
    a = T[T.period == f"{first_year}-2026"]
    R["wf_criteria"] = dict(sharpe_range=[float(a.Sharpe.min()), float(a.Sharpe.max())],
                            mdd_range=[float(a.MaxDD.min()), float(a.MaxDD.max())],
                            cagr_range=[float(a.CAGR.min()), float(a.CAGR.max())],
                            share_mdd_below_25=float((a.MaxDD > -0.25).mean()), n=len(a))
    return T


def run(df, P_vix):
    economic_thresholds(df)
    adaptive_thresholds(df)
    criteria_walkforward(df, P_vix)
