"""Out-of-market evidence: the rule applied, without re-optimisation, to the Nasdaq-100 and the Russell 2000.

Three versions of the signal are evaluated for each index:
  (a) the S&P 500 rule itself: VIX 14/24 timing the other index;
  (b) the index's own implied volatility (VXN, RVX) with the thresholds 14/24 unchanged;
  (c) the index's own implied volatility with the thresholds scaled in real time by the median ratio of that
      index to the VIX observed up to the previous day (no parameter is estimated on returns).
The grid of Section 4 is also re-run on each index with its own volatility index, to see where the optimum lies.
"""
import numpy as np
import pandas as pd
from config import *
from engine import *
from analysis import grid_values, smoothed_pick, _sb_idx, R
import data as D


def _bt(r, rf, sig):
    d = pd.DataFrame({"r": r, "rf": rf})
    return backtest(d, sig)


def _sharpe_p(s, m, rf, rng, reps=BOOT_REPS):
    es, em = s - rf, m - rf
    sh = lambda x: x.mean() / x.std() * np.sqrt(ANN)
    d0 = sh(es) - sh(em); T = len(es)
    db = np.array([sh(es[i]) - sh(em[i]) for i in (_sb_idx(T, BOOT_BLOCK, rng) for _ in range(reps))])
    return float(d0), float(((db - d0) >= d0).mean())


def run(df):
    rng = np.random.default_rng(SEED + 5)
    mk = D.other_markets()
    rows, picks, sigs = [], {}, {}
    E, X = grid_values()
    for name, m in mk.items():
        idx = m.index
        rf = df.rf.reindex(idx); vix = df.vix.reindex(idx)
        ratio = (m.vol / vix).expanding(min_periods=ANN).median().shift(1)
        ratio = ratio.fillna((m.vol / vix).iloc[:ANN].median())     # first year: ratio of that year (disclosed)
        own = m.vol.values
        sc_e, sc_x = HEADLINE[0] * ratio, HEADLINE[1] * ratio
        s_sc = np.full(len(idx), np.nan); s_sc[(m.vol < sc_e).values] = 1.0; s_sc[(m.vol > sc_x).values] = 0.0
        s_sc = pd.Series(s_sc, index=idx).ffill().fillna(0.0).values
        spec = {"Buy & hold": None,
                "(a) VIX 14/24": hysteresis(vix.values, *HEADLINE),
                "(b) Own index 14/24": hysteresis(own, *HEADLINE),
                "(c) Own index, scaled 14/24": s_sc}
        d = pd.DataFrame({"r": m.r, "rf": rf})
        for k, s in spec.items():
            b = buy_hold(d) if s is None else backtest(d, s)
            sigs[(name, k)] = b
            met = metrics(b.ret.iloc[2:], rf.iloc[2:], b.pos.iloc[2:], b.turn.iloc[2:])
            dp = _sharpe_p(b.ret.values[2:], m.r.values[2:], rf.values[2:], rng) if s is not None else (np.nan, np.nan)
            rows.append(dict(market=name, start=str(idx[0].date()), rule=k, sharpe_diff=dp[0], p_sharpe=dp[1], **met))
        # S&P 500 rule over the same window, for comparison
        bs = vix_rule(df, *HEADLINE).loc[idx[0]:]
        met = metrics(bs.ret.iloc[2:], df.rf.loc[bs.index].iloc[2:], bs.pos.iloc[2:], bs.turn.iloc[2:])
        rows.append(dict(market=name, start=str(idx[0].date()), rule="S&P 500, VIX 14/24 (same window)", sharpe_diff=np.nan, p_sharpe=np.nan, **met))
        mb = metrics(df.r.loc[idx[0]:].iloc[2:], df.rf.loc[idx[0]:].iloc[2:])
        rows.append(dict(market=name, start=str(idx[0].date()), rule="S&P 500, buy & hold (same window)", sharpe_diff=np.nan, p_sharpe=np.nan, **mb))
        # where is the optimum with the own volatility index?
        Z = np.full((len(E), len(X)), np.nan)
        for e in E:
            for x in X:
                if x < e:
                    continue
                b = backtest(d, hysteresis(own, e, x)).iloc[2:]
                ex = b.ret - rf.iloc[2:]
                if ex.std() == 0:
                    continue
                Z[np.searchsorted(E, e), np.searchsorted(X, x)] = ex.mean() / ex.std() * np.sqrt(ANN)
        bh = (m.r - rf).iloc[2:]
        picks[name] = dict(pick=smoothed_pick(Z, E, X), share_beat=float(np.nanmean(Z > bh.mean() / bh.std() * np.sqrt(ANN))),
                           ratio_end=float(ratio.iloc[-1]), ratio_start=float(ratio.iloc[ANN]),
                           vol_mean=float(m.vol.mean()), vix_mean=float(vix.mean()),
                           corr_r=float(m.r.corr(df.r.reindex(idx))))
        pd.DataFrame(Z, index=E, columns=X).to_csv(TAB / f"grid_{name.replace(' ', '').replace('-', '').lower()}.csv")
    T = pd.DataFrame(rows); T.to_csv(TAB / "tableR16_other_markets.csv", index=False)
    R["other_markets"] = picks
    # crisis behaviour of the scaled own-index rule
    eps = [("2007-09 GFC", "2007-10-09", "2009-03-09"), ("2020 Covid", "2020-02-19", "2020-03-23"), ("2022 Inflation", "2022-01-03", "2022-10-12")]
    cr = []
    for name in mk:
        for n, a, b in eps:
            for k in ["Buy & hold", "(a) VIX 14/24", "(c) Own index, scaled 14/24"]:
                s = sigs[(name, k)]
                if pd.Timestamp(a) < s.index[0]:
                    continue
                cr.append(dict(market=name, episode=n, rule=k, ret=float((1 + s.ret.loc[a:b].iloc[1:]).prod() - 1)))
    pd.DataFrame(cr).to_csv(TAB / "tableR17_other_markets_crises.csv", index=False)
    return T
