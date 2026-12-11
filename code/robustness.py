"""Robustness checks on the data and on the multiple-testing inference.

1. Real-time volatility signal: the current VIX was launched on 22 September 2003 and its earlier values
   are back-calculated. Before that date the index that investors could actually observe was the VXO
   (the original S&P 100 methodology). The rule is re-run on (a) the VXO/VIX real-time series and
   (b) the post-launch sample only.
2. Cash return: daily DTB3 lagged one day (the default in data.load) against the monthly average used
   as an alternative, which embeds a small look-ahead within each month.
3. Multiple testing: White's Reality Check and Hansen's SPA test computed on the linearised Sharpe-ratio
   difference (delta method), and on excess returns over risk-matched benchmarks, over the full set of
   rules tried (grid, variants and percentile rules). The deflated Sharpe ratio uses the same count.
"""
import json
import numpy as np
import pandas as pd
from scipy import stats as st
from config import *
from engine import *
from analysis import grid_values, smoothed_pick, _sb_idx, R

NEW_VIX_LAUNCH = "2003-09-22"


def _P(df, col):
    """Backtests of the full threshold grid on volatility series `col`."""
    E, X = grid_values()
    v = df[col].values
    return {(e, x): backtest(df, hysteresis(v, e, x)) for e in E for x in X if x >= e}


def _surface(P, df, start, end):
    E, X = grid_values()
    Z = np.full((len(E), len(X)), np.nan)
    rf = df.rf.loc[start:end]
    for (e, x), b in P.items():
        ex = b.ret.loc[start:end] - rf
        Z[np.searchsorted(E, e), np.searchsorted(X, x)] = ex.mean() / ex.std() * np.sqrt(ANN)
    return Z


def _sharpe_boot(s, m, rf, rng, reps=BOOT_REPS):
    es, em = s - rf, m - rf
    T = len(es)
    sh = lambda x: x.mean() / x.std() * np.sqrt(ANN)
    d0 = sh(es) - sh(em)
    db = []
    for _ in range(reps):
        i = _sb_idx(T, BOOT_BLOCK, rng)
        db.append(sh(es[i]) - sh(em[i]))
    db = np.array(db)
    return dict(point=float(d0), ci=list(np.percentile(db, [2.5, 97.5])), p=float(((db - d0) >= d0).mean()))


# ============================================================================ 1. real-time signal
def realtime_signal(df, P_vix):
    E, X = grid_values()
    rng = np.random.default_rng(SEED)
    ov = df.loc[:"2003-09-19", ["vix", "vxo"]].dropna()
    R["vxo_vs_vix"] = dict(mean_gap=float((ov.vxo - ov.vix).mean()), median_gap=float((ov.vxo - ov.vix).median()),
                           corr=float(ov.vxo.corr(ov.vix)), n=len(ov))
    rows = []
    sig = {"VIX (back-calculated before Sep 2003)": "vix", "Real-time: VXO to Sep 2003, VIX after": "vix_rt"}
    for lbl, col in sig.items():
        b = backtest(df, hysteresis(df[col].values, *HEADLINE))
        for per, a, e in [("1990-2026", None, None), ("1990-Sep 2003", None, "2003-09-19"),
                          ("Oct 2003-2026", NEW_VIX_LAUNCH, None), ("2004-2026", "2004", None)]:
            if col == "vix_rt" and per in ("Oct 2003-2026", "2004-2026"):
                continue  # identical to the VIX rows
            rows.append(dict(signal=lbl, period=per, **summarise(b, df, a, e)))
    for per, a, e in [("1990-2026", None, None), ("1990-Sep 2003", None, "2003-09-19"),
                      ("Oct 2003-2026", NEW_VIX_LAUNCH, None), ("2004-2026", "2004", None)]:
        rows.append(dict(signal="Buy & hold", period=per, **summarise(buy_hold(df), df, a, e)))
    pd.DataFrame(rows).to_csv(TAB / "tableR1_realtime_signal.csv", index=False)

    # where would the grid optimum sit with the real-time signal, or with post-launch data only?
    P_rt = _P(df, "vix_rt")
    R["pick_realtime_full"] = smoothed_pick(_surface(P_rt, df, df.index[2], None), E, X)
    R["pick_vix_2004"] = smoothed_pick(_surface(P_vix, df, "2004", None), E, X)
    R["share_grid_beating_bh_2004"] = float(np.mean([summarise(b, df, "2004", None)["Sharpe"] for b in P_vix.values()]
                                                    > summarise(buy_hold(df), df, "2004", None)["Sharpe"]))
    # Sharpe difference test, headline rule on the post-launch sample and on the real-time signal
    s04 = P_vix[HEADLINE].loc["2004":]
    R["sharpe_diff_2004"] = _sharpe_boot(s04.ret.values, df.r.loc["2004":].values, df.rf.loc["2004":].values, rng)
    srt = P_rt[HEADLINE].iloc[2:]
    R["sharpe_diff_realtime"] = _sharpe_boot(srt.ret.values, df.r.iloc[2:].values, df.rf.iloc[2:].values, rng)
    R["headline_realtime"] = summarise(P_rt[HEADLINE], df)
    R["headline_2004"] = summarise(P_vix[HEADLINE], df, "2004", None)
    return P_rt


# ============================================================================ 2. cash return
def cash_return(df):
    rows = []
    d2 = df.copy(); d2["rf"] = d2.rf_monthly
    for lbl, d in [("Daily DTB3, lagged one day (baseline)", df), ("Monthly average DTB3 (alternative)", d2)]:
        rows.append(dict(cash=lbl, strategy="VIX 14/24", **summarise(vix_rule(d, *HEADLINE), d)))
        rows.append(dict(cash=lbl, strategy="Buy & hold", **summarise(buy_hold(d), d)))
    T = pd.DataFrame(rows); T.to_csv(TAB / "tableR2_cash_return.csv", index=False)
    R["cash_daily_vs_monthly"] = {r.cash: dict(CAGR=r.CAGR, Sharpe=r.Sharpe) for r in T[T.strategy == "VIX 14/24"].itertuples()}


# ============================================================================ 3. multiple testing
def _sr_influence(x):
    """Influence function of the (per-period) Sharpe ratio: SR + IF_t has mean SR to first order."""
    mu, sd = x.mean(0), x.std(0)
    return (x - mu) / sd - mu / (2 * sd ** 3) * ((x - mu) ** 2 - sd ** 2), mu / sd


def _spa(f, W, T):
    """Reality Check and SPA p-values for H0: max_k E[f_k] <= 0.
    f : T x K matrix of per-period performance differentials (mean = statistic of interest)
    W : B x T stationary-bootstrap weights (counts / T), so W @ f gives bootstrap means."""
    d = f.mean(0)
    fb = W @ (f - d)                        # recentred bootstrap means, B x K
    om = np.sqrt(T) * fb.std(0)             # bootstrap standard deviation of sqrt(T) * mean
    om = np.where(om > 0, om, np.inf)
    t_spa = max((np.sqrt(T) * d / om).max(), 0.0)
    thr = -om / np.sqrt(T) * np.sqrt(2 * np.log(np.log(T)))
    def p_spa(mu):
        stat = np.maximum((np.sqrt(T) * (fb + mu) / om).max(1), 0.0)
        return float((stat >= t_spa).mean())
    p_rc = float((np.sqrt(T) * fb.max(1) >= np.sqrt(T) * d.max()).mean())
    return dict(K=f.shape[1], best=int(np.argmax(np.sqrt(T) * d / om)), t_spa=float(t_spa), p_rc=p_rc,
                p_spa_c=p_spa(np.where(d < thr, d, 0.0)), p_spa_l=p_spa(np.minimum(d, 0.0)),
                p_spa_u=p_spa(np.zeros_like(d)))


def _universe(df, P_vix):
    """All rules tried in the paper, as daily return series (columns), with labels and start dates."""
    from analysis import variants  # noqa: F401  (variant definitions are rebuilt below, identically)
    cols, lab, start = [], [], []
    for (e, x), b in P_vix.items():
        cols.append(b.ret.values); lab.append(f"grid {e}/{x}"); start.append(df.index[2])
    v, rv21 = df.vix.values, df.r.rolling(21).std() * np.sqrt(ANN) * 100
    sma200 = (df.tr > df.tr.rolling(200).mean()).values
    base = hysteresis(v, *HEADLINE); in_band = v < HEADLINE[1]
    ts = (df.vix / df.vix3m).values; has3 = df.vix3m.notna().values
    var = {
        "B": (v < 24).astype(float),
        "C": hysteresis(df.vix.rolling(5).mean().values, *HEADLINE),
        "D": confirmed_hysteresis(v, *HEADLINE, n=3),
        "E": np.where(base == 1, 1.0, np.where(in_band, 0.5, 0.0)),
        "F": np.where((base == 1) | (in_band & sma200), 1.0, 0.0),
        "G": hysteresis((df.vix - rv21).values, 0.0, 0.0, below=False),
        "H": np.where(has3, hysteresis(ts, 1.0, 1.0), 0.0),
        "I": np.where(has3, hysteresis(ts, 0.95, 1.05), 0.0),
        "J": np.where(has3, base * (ts < 1), 0.0),
    }
    s08 = pd.Timestamp("2008-01-02")
    for k, s in var.items():
        cols.append(backtest(df, np.nan_to_num(s)).ret.values); lab.append(f"variant {k}")
        start.append(s08 if k in "HIJ" else df.index[200])
    for win in [252, 504, 1260]:
        rk = df.vix.rolling(win, min_periods=win).apply(lambda a: (a[:-1] < a[-1]).mean(), raw=True)
        for pin in [0.2, 0.3, 0.4, 0.5]:
            for pout in [0.6, 0.7, 0.8, 0.9]:
                cols.append(backtest(df, hysteresis(rk.values, pin, pout)).ret.values)
                lab.append(f"pct {win}d {pin}/{pout}"); start.append(pd.Timestamp("1995-01-03"))
    return np.column_stack(cols), lab, pd.DatetimeIndex(start)


def multiple_testing(df, P_vix):
    rng = np.random.default_rng(SEED + 1)
    Rall, lab, start = _universe(df, P_vix)
    R["n_rules_total"] = Rall.shape[1]
    out, rows = {}, []
    for per, a in [("1990-2026", df.index[200]), ("1995-2026", pd.Timestamp("1995-01-03")), ("2008-2026", pd.Timestamp("2008-01-02"))]:
        keep = start <= a
        m = df.index >= a
        X = Rall[m][:, keep]; rf = df.rf.values[m]; rm = df.r.values[m]
        T = X.shape[0]
        W = np.zeros((SPA_REPS, T))
        for bidx in range(SPA_REPS):
            W[bidx] = np.bincount(_sb_idx(T, BOOT_BLOCK, rng), minlength=T) / T
        ex, em = X - rf[:, None], rm - rf
        # (i) Sharpe ratio difference against buy-and-hold, linearised
        ifs, srs = _sr_influence(ex); ifm, srm = _sr_influence(em[:, None])
        f_sr = (srs - srm) + (ifs - ifm)
        # (ii) excess return over a volatility-matched position in the index
        f_vol = ex - (ex.std(0) / em.std()) * em[:, None]
        # (iii) excess return over a static mix with the same average exposure (time in market)
        lab_k = [l for l, k in zip(lab, keep) if k]
        pos_share = np.array([P_vix[tuple(float(z) for z in l.split()[1].split("/"))].pos.values[m].mean()
                              if l.startswith("grid") else np.nan for l in lab_k])
        # for non-grid rules the exposure is inferred from the return co-movement with the index (beta)
        beta = ((ex - ex.mean(0)) * (em - em.mean())[:, None]).mean(0) / em.var()
        w = np.where(np.isnan(pos_share), beta, pos_share)
        f_mix = ex - w * em[:, None]
        for name, f in [("Sharpe difference vs buy & hold", f_sr), ("Excess return vs vol-matched index", f_vol),
                        ("Excess return vs exposure-matched static mix", f_mix)]:
            r = _spa(f, W, T); r["best_rule"] = lab_k[r.pop("best")]
            out[(per, name)] = r
            rows.append(dict(sample=per, criterion=name, **r))
    T_ = pd.DataFrame(rows); T_.to_csv(TAB / "tableR3_spa.csv", index=False)
    R["spa"] = {f"{p} | {n}": v for (p, n), v in out.items()}

    # deflated Sharpe ratio with the full count of rules (full-sample comparable ones for the variance)
    a = df.index[2]
    S = P_vix[HEADLINE].iloc[2:]; es = S.ret.values - df.rf.values[2:]
    Tn = len(es)
    keep = start <= df.index[200]
    ex_all = Rall[200:][:, keep] - df.rf.values[200:, None]
    srs = ex_all.mean(0) / ex_all.std(0)
    V = srs.var(); gam = 0.5772156649
    sr = es.mean() / es.std(); sk = st.skew(es); ku = st.kurtosis(es, fisher=False)
    psr = lambda s0: float(st.norm.cdf((sr - s0) * np.sqrt(Tn - 1) / np.sqrt(1 - sk * sr + (ku - 1) / 4 * sr ** 2)))
    sr0 = lambda N: np.sqrt(V) * ((1 - gam) * st.norm.ppf(1 - 1 / N) + gam * st.norm.ppf(1 - 1 / (N * np.e)))
    ev = np.sort(np.linalg.eigvalsh(np.corrcoef(ex_all.T)))[::-1]
    neff = int(np.searchsorted(np.cumsum(ev) / ev.sum(), 0.95) + 1)
    N = Rall.shape[1]
    em = df.r.values[2:] - df.rf.values[2:]
    R["dsr"] = dict(N=N, Neff95=neff, sr0_N=sr0(N) * np.sqrt(ANN), dsr_N=psr(sr0(N)),
                    sr0_Neff=sr0(neff) * np.sqrt(ANN), dsr_Neff=psr(sr0(neff)), psr_vs_bh=psr(em.mean() / em.std()))
    return T_




# ============================================================================ 4. real-time benchmarks
CRISES = [("1990 Gulf War", "1990-07-16", "1990-10-11"), ("1998 LTCM / Russia", "1998-07-17", "1998-10-08"),
          ("2000-02 Dot-com", "2000-03-24", "2002-10-09"), ("2007-09 Global financial crisis", "2007-10-09", "2009-03-09"),
          ("2011 Euro-area debt", "2011-04-29", "2011-10-03"), ("2015-16 China / oil", "2015-05-21", "2016-02-11"),
          ("2018 Q4", "2018-09-20", "2018-12-24"), ("2020 Covid", "2020-02-19", "2020-03-23"),
          ("2022 Inflation", "2022-01-03", "2022-10-12"), ("2025 Tariff shock", "2025-02-19", "2025-04-08")]


def realtime_benchmarks(df, P_vix, start="2000"):
    """Benchmarks whose weights use only information available before each day.

    * static mix, real-time weight: equity weight = average exposure of the rule from 1990 to t-1;
    * volatility-matched index, real-time: weight = (rule volatility / index volatility), both estimated
      on an expanding window ending at t-1;
    plus the ex-post versions and the conventional overlays."""
    S = P_vix[HEADLINE]
    pos_bar = S.pos.expanding().mean().shift(1)
    vol_ratio = (S.ret.expanding(min_periods=ANN).std() / df.r.expanding(min_periods=ANN).std()).shift(1)
    w_ep = S.pos.iloc[2:].mean()
    k_ep = S.ret.iloc[2:].std() / df.r.iloc[2:].std()
    rv = df.r.rolling(21).std() * np.sqrt(ANN)
    sma = (df.tr > df.tr.rolling(200).mean()).astype(float).values
    mix = lambda w: pd.DataFrame({"ret": w * df.r + (1 - w) * df.rf, "pos": w, "turn": pd.Series(w, index=df.index).diff().abs().fillna(0)})
    B = {
        "VIX 14/24 (headline)": S,
        "Static mix, real-time weight": mix(pos_bar.fillna(0)),
        "Volatility-matched index, real-time": mix(vol_ratio.clip(upper=1).fillna(0)),
        "Static mix, full-sample weight (ex post)": mix(pd.Series(w_ep, index=df.index)),
        "Volatility-matched index (ex post)": mix(pd.Series(k_ep, index=df.index)),
        "SMA-200 timing": backtest(df, sma),
        "Volatility target 10% (21-day)": backtest(df, np.clip(0.10 / rv, 0, 1).fillna(0).values),
        "Buy & hold": buy_hold(df),
    }
    rows = []
    for per, a, e in [(f"{start}-2026", start, None), ("2010-2026", "2010", None)]:
        for k, b in B.items():
            rows.append(dict(period=per, strategy=k, **summarise(b, df, a, e)))
    T = pd.DataFrame(rows); T.to_csv(TAB / "tableR4_realtime_benchmarks.csv", index=False)
    R["rt_weights"] = dict(mix_2000=float(pos_bar.loc["2000"].iloc[0]), mix_end=float(pos_bar.iloc[-1]),
                           vol_2000=float(vol_ratio.loc["2000"].iloc[0]), vol_end=float(vol_ratio.iloc[-1]))
    return B


# ============================================================================ 5. bootstrap block length
def block_sensitivity(df, P_vix, B):
    rng = np.random.default_rng(SEED + 2)
    s = P_vix[HEADLINE].ret.values[2:]; m = df.r.values[2:]; rf = df.rf.values[2:]
    vm = B["Volatility-matched index, real-time"].ret.values[2:]
    sm = B["Static mix, real-time weight"].ret.values[2:]
    es, em = s - rf, m - rf
    T = len(s)
    sh = lambda x: x.mean() / x.std()
    mdd = lambda r: np.exp((np.cumsum(np.log1p(r)) - np.maximum.accumulate(np.cumsum(np.log1p(r)))).min()) - 1
    d0 = (sh(es) - sh(em)) * np.sqrt(ANN)
    rows = []
    for L in [21, 63, 126, 252]:
        db, rat, rvm, rsm = [], [], [], []
        for _ in range(BOOT_REPS):
            i = _sb_idx(T, L, rng)
            db.append((sh(es[i]) - sh(em[i])) * np.sqrt(ANN))
            ms = mdd(s[i]); rat.append(ms / mdd(m[i])); rvm.append(ms / mdd(vm[i])); rsm.append(ms / mdd(sm[i]))
        db, rat, rvm, rsm = map(np.array, (db, rat, rvm, rsm))
        rows.append(dict(block=L, sharpe_diff=d0, sd_lo=np.percentile(db, 2.5), sd_hi=np.percentile(db, 97.5),
                         sd_p=float(((db - d0) >= d0).mean()),
                         mdd_ratio_bh=np.median(rat), bh_lo=np.percentile(rat, 2.5), bh_hi=np.percentile(rat, 97.5),
                         p_ratio_bh_below_half=float((rat < 0.5).mean()),
                         mdd_ratio_volm=np.median(rvm), volm_hi=np.percentile(rvm, 97.5), p_volm_below_1=float((rvm < 1).mean()),
                         mdd_ratio_mix=np.median(rsm), mix_hi=np.percentile(rsm, 97.5), p_mix_below_1=float((rsm < 1).mean())))
    T_ = pd.DataFrame(rows); T_.to_csv(TAB / "tableR5_block_length.csv", index=False)
    R["block_sensitivity"] = T_.to_dict("records")


# ============================================================================ 6. excluding crises
def crisis_exclusion(df, P_vix):
    S = P_vix[HEADLINE].iloc[2:]; rf = df.rf.iloc[2:]; m = df.r.iloc[2:]
    def stats(mask):
        s, b, f = S.ret[mask], m[mask], rf[mask]
        ms, mb = metrics(s.values, f.values), metrics(b.values, f.values)
        return dict(cagr_rule=ms["CAGR"], cagr_bh=mb["CAGR"], sharpe_rule=ms["Sharpe"], sharpe_bh=mb["Sharpe"],
                    mdd_rule=ms["MaxDD"], mdd_bh=mb["MaxDD"])
    rows = [dict(excluded="No exclusion", days=0, **stats(np.ones(len(S), bool)))]
    allm = np.ones(len(S), bool)
    for n, a, b in CRISES:
        msk = ~((S.index >= a) & (S.index <= b)); allm &= msk
        rows.append(dict(excluded=n, days=int((~msk).sum()), **stats(msk)))
    rows.append(dict(excluded="All ten episodes", days=int((~allm).sum()), **stats(allm)))
    T = pd.DataFrame(rows); T["sharpe_diff"] = T.sharpe_rule - T.sharpe_bh
    T.to_csv(TAB / "tableR6_crisis_exclusion.csv", index=False)
    R["crisis_exclusion"] = T.set_index("excluded")[["sharpe_diff", "mdd_rule", "mdd_bh"]].to_dict("index")


# ============================================================================ 7. drawdown test adjusted for selection
def drawdown_test(df, P_vix, reps=500):
    """H0: no rule in the grid has a smaller maximum drawdown than its risk-matched benchmark.
    Statistic per rule: d_k = log-drawdown of benchmark minus log-drawdown of rule (positive = rule better).
    Reality-Check style recentred bootstrap; the headline rule's p-value is adjusted for the search by comparing
    its d with the bootstrap distribution of the maximum over the whole grid (single-step max-T)."""
    rng = np.random.default_rng(SEED + 3)
    keys = list(P_vix.keys()); h = keys.index(HEADLINE)
    Rk = np.column_stack([P_vix[k].ret.values[2:] for k in keys])
    w = np.array([P_vix[k].pos.values[2:].mean() for k in keys])
    m, rf = df.r.values[2:], df.rf.values[2:]
    kv = Rk.std(0) / m.std()
    T = len(m)
    def ldd(Lr):
        c = np.cumsum(Lr, 0); return -(c - np.maximum.accumulate(c, 0)).min(0)   # positive log drawdown
    Lk = np.log1p(Rk).astype(np.float32)
    bench = {"exposure-matched static mix": w, "volatility-matched index": kv}
    out = {}
    for name, wb in bench.items():
        Lb = np.log1p(wb[None, :] * m[:, None] + (1 - wb[None, :]) * rf[:, None]).astype(np.float32)
        d = ldd(Lb) - ldd(Lk)
        db = np.empty((reps, len(keys)), np.float32)
        for r in range(reps):
            i = _sb_idx(T, BOOT_BLOCK, rng)
            db[r] = ldd(Lb[i]) - ldd(Lk[i])
        # the bootstrap maximum drawdown is biased (resampling shortens crises), so the null distribution is
        # centred on the bootstrap mean rather than on the sample statistic
        c = db - db.mean(0)
        om = db.std(0); om = np.where(om > 1e-6, om, np.inf)
        t = d / om; ct = c / om
        out[name] = dict(K=len(keys), share_positive=float((d > 0).mean()), d_headline=float(d[h]), t_headline=float(t[h]),
                         best_rule="{}/{}".format(*keys[int(np.argmax(t))]), t_max=float(t.max()),
                         p_rc_studentised=float((ct.max(1) >= t.max()).mean()),
                         p_headline_unadjusted=float((ct[:, h] >= t[h]).mean()),
                         p_headline_adjusted=float((ct.max(1) >= t[h]).mean()),
                         bench_mdd_headline=float(np.expm1(-ldd(Lb[:, [h]])[0])), rule_mdd_headline=float(np.expm1(-ldd(Lk[:, [h]])[0])))
    R["dd_test"] = out
    pd.DataFrame(out).T.to_csv(TAB / "tableR7_drawdown_test.csv")

    # walk-forward rule (thresholds chosen each year with past data only) against real-time benchmarks
    wf = pd.read_csv(TAB / "walkforward_returns.csv", index_col=0, parse_dates=True)
    R["wf_drawdown"] = dict(rule=float(drawdown(wf.ret).min()))


def run(df, P_vix):
    realtime_signal(df, P_vix)
    cash_return(df)
    multiple_testing(df, P_vix)
    B = realtime_benchmarks(df, P_vix)
    block_sensitivity(df, P_vix, B)
    crisis_exclusion(df, P_vix)
    drawdown_test(df, P_vix)
    wf = pd.read_csv(TAB / "walkforward_returns.csv", index_col=0, parse_dates=True)
    for k in ["Static mix, real-time weight", "Volatility-matched index, real-time"]:
        R["wf_drawdown"][k] = float(drawdown(B[k].ret.loc[wf.index]).min())
    R["wf_drawdown"]["Buy & hold"] = float(drawdown(df.r.loc[wf.index]).min())
