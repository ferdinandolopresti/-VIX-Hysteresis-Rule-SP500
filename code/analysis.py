"""All empirical analyses of the paper. Writes CSV tables and results.json to output/tables."""
import json
import numpy as np
import pandas as pd
from scipy import stats as st
from scipy.ndimage import uniform_filter
from config import *
from engine import *

R = {}  # numbers quoted in the paper


def grid_values():
    E = np.round(np.arange(GRID_ENTRY[0], GRID_ENTRY[1] + 1e-9, GRID_ENTRY[2]), 2)
    X = np.round(np.arange(GRID_EXIT[0], GRID_EXIT[1] + 1e-9, GRID_EXIT[2]), 2)
    return E, X


# ============================================================================ 1. grid search
def run_grid(df):
    E, X = grid_values()
    rows, P = [], {}
    for e in E:
        for x in X:
            if x < e:
                continue
            b = vix_rule(df, e, x)
            P[(e, x)] = b
            m = summarise(b, df)
            m.update(entry=e, exit=x)
            rows.append(m)
    g = pd.DataFrame(rows)
    g.to_csv(TAB / "grid_full_sample.csv", index=False)
    return g, P


def smoothed_pick(Z, E, X, k=5):
    msk = (~np.isnan(Z)).astype(float)
    S = uniform_filter(np.nan_to_num(Z), k, mode="nearest") / np.maximum(uniform_filter(msk, k, mode="nearest"), 1e-9)
    S[np.isnan(Z)] = -9
    i, j = np.unravel_index(np.argmax(S), S.shape)
    return float(E[i]), float(X[j]), float(S[i, j])


def sharpe_surface(P, df, E, X, start, end):
    Z = np.full((len(E), len(X)), np.nan)
    rf = df.rf.loc[start:end]
    for (e, x), b in P.items():
        ex = b.ret.loc[start:end] - rf
        Z[np.searchsorted(E, e), np.searchsorted(X, x)] = ex.mean() / ex.std() * np.sqrt(ANN)
    return Z


# ============================================================================ 2. main tables
def main_tables(df, g, P):
    E, X = grid_values()
    Z = sharpe_surface(P, df, E, X, df.index[2], None)
    R["smoothed_pick"] = smoothed_pick(Z, E, X)
    best = g.sort_values("Sharpe", ascending=False).iloc[0]
    R["raw_best"] = (best.entry, best.exit, best.Sharpe)
    bh_sh = summarise(buy_hold(df), df)["Sharpe"]
    R["share_grid_beating_bh"] = float((g.Sharpe > bh_sh).mean())
    R["n_grid"] = len(g)

    sma = (df.tr > df.tr.rolling(200).mean()).astype(float).values
    rv = df.r.rolling(21).std() * np.sqrt(ANN)
    S = vix_rule(df, *HEADLINE)
    tin = summarise(S, df)["TimeIn"]
    strats = {
        "Buy & hold S&P 500 TR": buy_hold(df),
        "VIX 14/24 (headline)": S,
        "VIX 15/23 (original test)": vix_rule(df, *PRIOR),
        "Static equity/bills mix": pd.DataFrame({"ret": tin * df.r + (1 - tin) * df.rf, "pos": tin, "turn": 0.0}),
        "SMA-200 timing": backtest(df, sma),
        "Volatility target 10% (21-day)": backtest(df, np.clip(0.10 / rv, 0, 1).fillna(0).values),
        "VIX 14/24, 1.5x (bills + 50 bp)": vix_rule(df, *HEADLINE, lev=1.5, spread_bp=BORROW_SPREAD_BP),
        "VIX 14/24, 2x (bills + 50 bp)": vix_rule(df, *HEADLINE, lev=2.0, spread_bp=BORROW_SPREAD_BP),
        "VIX 14/24, cash at 0%": vix_rule(df, *HEADLINE, cash=False),
    }
    T = pd.DataFrame({k: summarise(v, df) for k, v in strats.items()}).T
    T.to_csv(TAB / "table2_full_sample.csv")
    R["static_weight"] = float(tin)

    # spells
    p = S.pos.values
    spells, cur = [], 0
    for x in p:
        if x > 0:
            cur += 1
        elif cur:
            spells.append(cur); cur = 0
    if cur:
        spells.append(cur)
    R["spells"] = dict(n=len(spells), median=float(np.median(spells)))

    # VIX descriptives
    R["vix"] = dict(mean=df.vix.mean(), median=df.vix.median(), p10=df.vix.quantile(.1), p90=df.vix.quantile(.9),
                    min=df.vix.min(), max=df.vix.max(), below14=(df.vix < 14).mean(), above24=(df.vix > 24).mean(),
                    by_decade={int(k): v for k, v in df.vix.groupby((df.index.year // 10) * 10).median().items()})

    # sub-periods
    rows = []
    for a, b in [("1990", "1999"), ("2000", "2009"), ("2010", "2019"), ("2020", "2026")]:
        for k in ["Buy & hold S&P 500 TR", "VIX 14/24 (headline)", "VIX 15/23 (original test)"]:
            m = summarise(strats[k], df, a, b)
            rows.append(dict(period=f"{a}-{b}", strategy=k, **{c: m[c] for c in ["CAGR", "Sharpe", "MaxDD", "TimeIn", "SwitchesPerYr"]}))
    pd.DataFrame(rows).to_csv(TAB / "table4_subperiods.csv", index=False)

    # crises and recoveries
    eps = [("1990 Gulf War", "1990-07-16", "1990-10-11"), ("1998 LTCM / Russia", "1998-07-17", "1998-10-08"),
           ("2000-02 Dot-com", "2000-03-24", "2002-10-09"), ("2007-09 Global financial crisis", "2007-10-09", "2009-03-09"),
           ("2011 Euro-area debt", "2011-04-29", "2011-10-03"), ("2015-16 China / oil", "2015-05-21", "2016-02-11"),
           ("2018 Q4", "2018-09-20", "2018-12-24"), ("2020 Covid", "2020-02-19", "2020-03-23"),
           ("2022 Inflation", "2022-01-03", "2022-10-12"), ("2025 Tariff shock", "2025-02-19", "2025-04-08")]
    B = strats["Buy & hold S&P 500 TR"]
    cum = lambda s, a, b: (1 + s.ret.loc[a:b].iloc[1:]).prod() - 1
    rows = []
    for n, a, b in eps:
        e2 = (pd.Timestamp(b) + pd.DateOffset(months=12)).strftime("%Y-%m-%d")
        rows.append(dict(episode=n, peak=a, trough=b, index=cum(B, a, b), vix=cum(S, a, b), time_in=S.pos.loc[a:b].mean(),
                         index_next12m=cum(B, b, e2), vix_next12m=cum(S, b, e2)))
    pd.DataFrame(rows).to_csv(TAB / "table3_crises.csv", index=False)

    # conditional returns by VIX bucket (return on t+2 given VIX at t)
    fwd = df.r.shift(-2)
    bk = pd.cut(df.vix, [0, 12, 14, 16, 18, 20, 24, 30, 40, 100])
    cond = pd.DataFrame({"mean_ann": fwd.groupby(bk, observed=False).mean() * ANN,
                         "vol_ann": fwd.groupby(bk, observed=False).std() * np.sqrt(ANN),
                         "share_days": bk.value_counts(normalize=True).sort_index()})
    cond.to_csv(TAB / "vix_buckets.csv")

    # costs, lag, execution at open
    rows = []
    for c in [0, 5, 10, 25, 50]:
        m = summarise(vix_rule(df, *HEADLINE, cost_bp=c), df); rows.append(dict(spec=f"Cost {c} bp", **m))
    for lg in [0, 1, 2, 5]:
        m = summarise(vix_rule(df, *HEADLINE, lag=lg), df); rows.append(dict(spec=f"Close execution, lag {lg}", **m))
    pd.DataFrame(rows).to_csv(TAB / "table7_costs_lag.csv", index=False)
    return strats


# ============================================================================ 3. execution at the open
def execution_test(df):
    s0 = SPY_START
    sig = {k: hysteresis(df.vix.values, *v) for k, v in {"14/24": HEADLINE, "15/23": PRIOR}.items()}
    rows = []
    for k, s in sig.items():
        for lbl, kw in [("Same close (lag 0, not strictly feasible)", dict(execution="close", lag=0)),
                        ("Next open (t+1)", dict(execution="open")),
                        ("Next close (t+1, baseline)", dict(execution="close", lag=1))]:
            m = summarise(backtest(df, s, **kw), df, s0, None)
            rows.append(dict(rule=k, execution=lbl, **m))
    m = summarise(buy_hold(df), df, s0, None); rows.append(dict(rule="Buy & hold", execution="—", **m))
    T = pd.DataFrame(rows); T.to_csv(TAB / "table8_execution.csv", index=False)
    return T


# ============================================================================ 4. alternative configurations
def variants(df):
    v, rv21 = df.vix.values, df.r.rolling(21).std() * np.sqrt(ANN) * 100
    sma200 = (df.tr > df.tr.rolling(200).mean()).values
    base = hysteresis(v, *HEADLINE)
    in_band = (v < HEADLINE[1])
    spec = {
        "A. Headline: VIX hysteresis 14/24": base,
        "B. Single threshold: in if VIX < 24": (v < 24).astype(float),
        "C. Smoothed VIX (5-day mean), 14/24": hysteresis(df.vix.rolling(5).mean().values, *HEADLINE),
        "D. Confirmation: 3 consecutive closes, 14/24": confirmed_hysteresis(v, *HEADLINE, n=3),
        "E. Graded: 100% if on, 50% if off but VIX < 24": np.where(base == 1, 1.0, np.where(in_band, 0.5, 0.0)),
        "F. VIX + trend: on, or VIX < 24 and price > SMA-200": np.where((base == 1) | (in_band & sma200), 1.0, 0.0),
        "G. Variance premium: in if VIX > 21-day realised vol": hysteresis((df.vix - rv21).values, 0.0, 0.0, below=False),
        "H. Term structure: in if VIX/VIX3M < 1 (from 2008)": np.where(df.vix3m.notna(), hysteresis((df.vix / df.vix3m).values, 1.0, 1.0), np.nan),
        "I. Term structure hysteresis 0.95/1.05 (from 2008)": np.where(df.vix3m.notna(), hysteresis((df.vix / df.vix3m).values, 0.95, 1.05), np.nan),
        "J. Headline AND VIX/VIX3M < 1 (from 2008)": np.where(df.vix3m.notna(), base * (df.vix / df.vix3m < 1).astype(float), np.nan),
    }
    rows = []
    for k, s in spec.items():
        s = np.nan_to_num(np.asarray(s, float), nan=0.0)
        b = backtest(df, s)
        for per, a, e in [("1990-2026", None, None), ("2008-2026", "2008-01-02", None), ("2010-2026", "2010", None)]:
            if per == "1990-2026" and "from 2008" in k:
                continue
            m = summarise(b, df, a, e)
            rows.append(dict(variant=k, period=per, **m))
    for per, a in [("1990-2026", None), ("2008-2026", "2008-01-02"), ("2010-2026", "2010")]:
        m = summarise(buy_hold(df), df, a, None); rows.append(dict(variant="Buy & hold", period=per, **m))
    T = pd.DataFrame(rows); T.to_csv(TAB / "table9_variants.csv", index=False)

    # relative (percentile) thresholds
    rows = []
    for win in [252, 504, 1260]:
        rk = df.vix.rolling(win, min_periods=win).apply(lambda a: (a[:-1] < a[-1]).mean(), raw=True)
        for pin in [0.2, 0.3, 0.4, 0.5]:
            for pout in [0.6, 0.7, 0.8, 0.9]:
                b = backtest(df, hysteresis(rk.values, pin, pout))
                m = summarise(b, df, "1995", None)
                rows.append(dict(window=win, enter_pct=pin, exit_pct=pout, **m))
    pd.DataFrame(rows).to_csv(TAB / "percentile_rules_1995.csv", index=False)
    R["headline_1995"] = summarise(vix_rule(df, *HEADLINE), df, "1995", None)
    return T


# ============================================================================ 5. out-of-sample
def out_of_sample(df, P):
    E, X = grid_values()
    rows = []
    for tr_end, te in [("2004-12-31", "2005"), ("2009-12-31", "2010"), ("2014-12-31", "2015")]:
        Z = sharpe_surface(P, df, E, X, "1990", tr_end)
        e, x, _ = smoothed_pick(Z, E, X)
        b = P[(e, x)]
        mi = summarise(b, df, "1990", tr_end); mo = summarise(b, df, te, None); mb = summarise(buy_hold(df), df, te, None)
        rows.append(dict(train=f"1990-{tr_end[:4]}", entry=e, exit=x, is_sharpe=mi["Sharpe"], test=f"{te}-2026",
                         oos_cagr=mo["CAGR"], oos_sharpe=mo["Sharpe"], oos_mdd=mo["MaxDD"],
                         bh_cagr=mb["CAGR"], bh_sharpe=mb["Sharpe"], bh_mdd=mb["MaxDD"]))
    pos = pd.Series(0.0, index=df.index); ch = []
    for yr in range(2000, 2027):
        Z = sharpe_surface(P, df, E, X, "1990", f"{yr - 1}-12-31")
        e, x, _ = smoothed_pick(Z, E, X); ch.append((yr, e, x))
        pos.loc[str(yr)] = P[(e, x)].pos.loc[str(yr)]
    turn = pos.diff().abs().fillna(0)
    wf = pd.DataFrame({"ret": pos * df.r + (1 - pos) * df.rf - turn * COST_BP / 1e4, "pos": pos, "turn": turn}).loc["2000":]
    mw = metrics(wf.ret, df.rf.loc[wf.index], wf.pos, wf.turn); mb = summarise(buy_hold(df), df, "2000", None)
    rows.append(dict(train="Expanding, yearly", entry=min(c[1] for c in ch), exit=max(c[2] for c in ch), is_sharpe=np.nan,
                     test="2000-2026", oos_cagr=mw["CAGR"], oos_sharpe=mw["Sharpe"], oos_mdd=mw["MaxDD"],
                     bh_cagr=mb["CAGR"], bh_sharpe=mb["Sharpe"], bh_mdd=mb["MaxDD"]))
    pd.DataFrame(rows).to_csv(TAB / "table5_oos.csv", index=False)
    pd.DataFrame(ch, columns=["year", "entry", "exit"]).to_csv(TAB / "walkforward_thresholds.csv", index=False)
    wf.to_csv(TAB / "walkforward_returns.csv")
    w = R["static_weight"]
    for s in ["2000", "2010"]:
        R[f"static_from_{s}"] = metrics(w * df.r.loc[s:] + (1 - w) * df.rf.loc[s:], df.rf.loc[s:])


# ============================================================================ 6. inference
def _sb_idx(T, L, rng):
    idx = np.empty(T, int); idx[0] = rng.integers(T)
    u, j = rng.random(T), rng.integers(T, size=T)
    for t in range(1, T):
        idx[t] = j[t] if u[t] < 1 / L else (idx[t - 1] + 1) % T
    return idx


def _sh(x, axis=0):
    return x.mean(axis) / x.std(axis) * np.sqrt(ANN)


def inference(df, g):
    rng = np.random.default_rng(SEED)
    S = vix_rule(df, *HEADLINE).iloc[2:]
    rf = df.rf.iloc[2:].values; es = S.ret.values - rf; em = df.r.iloc[2:].values - rf
    T = len(es)
    idxs = [_sb_idx(T, BOOT_BLOCK, rng) for _ in range(BOOT_REPS)]
    d0 = _sh(es) - _sh(em)
    db = np.array([_sh(es[i]) - _sh(em[i]) for i in idxs])
    R["sharpe_diff"] = dict(point=d0, ci=list(np.percentile(db, [2.5, 97.5])), p=float(((db - d0) >= d0).mean()))
    mdd = lambda r: (np.cumprod(1 + r) / np.maximum.accumulate(np.cumprod(1 + r)) - 1).min()
    sv, mv = S.ret.values, df.r.iloc[2:].values
    ratio = np.array([mdd(sv[i]) / mdd(mv[i]) for i in idxs[:1000]])
    R["mdd_ratio"] = dict(median=float(np.median(ratio)), ci=list(np.percentile(ratio, [2.5, 97.5])), p_below_half=float((ratio < 0.5).mean()))

    # deflated Sharpe ratio
    srs = g.Sharpe.values / np.sqrt(ANN); V = srs.var(); gam = 0.5772156649
    sr = es.mean() / es.std(); sk = st.skew(es); ku = st.kurtosis(es, fisher=False)
    psr = lambda s0: st.norm.cdf((sr - s0) * np.sqrt(T - 1) / np.sqrt(1 - sk * sr + (ku - 1) / 4 * sr ** 2))
    sr0 = lambda N: np.sqrt(V) * ((1 - gam) * st.norm.ppf(1 - 1 / N) + gam * st.norm.ppf(1 - 1 / (N * np.e)))
    sub = g[(g.entry % 1 == 0) & (g.exit % 1 == 0)]
    rets = np.column_stack([vix_rule(df, e, x).ret.values[2:] for e, x in zip(sub.entry, sub.exit)])
    ev = np.sort(np.linalg.eigvalsh(np.corrcoef(rets.T)))[::-1]
    neff = int(np.searchsorted(np.cumsum(ev) / ev.sum(), 0.95) + 1)
    R["dsr"] = dict(N=len(g), Neff95=neff, sr0_N=sr0(len(g)) * np.sqrt(ANN), dsr_N=psr(sr0(len(g))),
                    sr0_Neff=sr0(neff) * np.sqrt(ANN), dsr_Neff=psr(sr0(neff)), psr_vs_bh=psr(em.mean() / em.std()))

    # White Reality Check and Hansen SPA (integer grid)
    exr = rets - rf[:, None]
    f0 = _sh(exr) - _sh(em)
    fb = np.array([_sh(exr[i]) - _sh(em[i]) for i in idxs[:SPA_REPS]])
    om = fb.std(0); tst = max((f0 / om).max(), 0)
    thr = -om * np.sqrt(2 * np.log(np.log(T)))
    pv = lambda mu: float((np.maximum(((fb - f0 + mu) / om).max(1), 0) >= tst).mean())
    R["rc_spa_resampled_sharpe"] = dict(K=exr.shape[1], p_rc=float(((fb - f0).max(1) >= f0.max()).mean()),
                       p_spa_c=pv(np.where(f0 < thr, f0, 0.0)), p_spa_l=pv(np.minimum(f0, 0)), p_spa_u=pv(np.zeros_like(f0)))

    # regressions on monthly excess returns, Newey-West (6 lags)
    mo = pd.DataFrame({"s": S.ret, "m": df.r.iloc[2:], "rf": df.rf.iloc[2:]}).resample("ME").apply(lambda x: (1 + x).prod() - 1)
    y = (mo.s - mo.rf).values; xm = (mo.m - mo.rf).values

    def nw(y, X, L=6):
        X = np.column_stack([np.ones(len(y)), X]); b = np.linalg.lstsq(X, y, rcond=None)[0]; u = y - X @ b
        Xi = np.linalg.inv(X.T @ X); Sg = (X * u[:, None]).T @ (X * u[:, None])
        for l in range(1, L + 1):
            G = (X[l:] * u[l:, None]).T @ (X[:-l] * u[:-l, None]); Sg += (1 - l / (L + 1)) * (G + G.T)
        return b, b / np.sqrt(np.diag(Xi @ Sg @ Xi))
    b1, t1 = nw(y, xm); b2, t2 = nw(y, np.column_stack([xm, xm ** 2])); b3, t3 = nw(y, np.column_stack([xm, np.maximum(xm, 0)]))
    up = xm > 0
    R["regs"] = dict(n=len(y), capm=dict(a=b1[0] * 12, ta=t1[0], b=b1[1], tb=t1[1]),
                     tm=dict(a=b2[0] * 12, ta=t2[0], g=b2[2], tg=t2[2]), hm=dict(a=b3[0] * 12, ta=t3[0], g=b3[2], tg=t3[2]),
                     up=float(y[up].mean() / xm[up].mean()), down=float(y[~up].mean() / xm[~up].mean()))


def run(df):
    TAB.mkdir(parents=True, exist_ok=True)
    g, P = run_grid(df)
    main_tables(df, g, P)
    execution_test(df)
    variants(df)
    out_of_sample(df, P)
    inference(df, g)
    import robustness
    robustness.run(df, P)
    import thresholds
    thresholds.run(df, P)
    import mechanism
    mechanism.run(df)
    import markets
    markets.run(df)
    import drawdown_control
    drawdown_control.run(df, P)
    json.dump(R, open(TAB / "results.json", "w"), indent=1, default=float)
    return R
