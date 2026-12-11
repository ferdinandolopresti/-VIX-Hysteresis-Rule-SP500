"""Signal construction, backtest engine and performance metrics."""
import numpy as np
import pandas as pd
from config import ANN, COST_BP, LAG


# ----------------------------------------------------------------------------- signals
def hysteresis(x, enter, exit_, init=0.0, below=True):
    """Two-threshold state machine.
    below=True : state -> 1 when x < enter, -> 0 when x > exit_, unchanged in between (enter <= exit_).
    below=False: state -> 1 when x > enter, -> 0 when x < exit_ (for 'high is good' signals)."""
    x = np.asarray(x, float)
    s = np.full(len(x), np.nan)
    if below:
        s[x < enter] = 1.0
        s[x > exit_] = 0.0
    else:
        s[x > enter] = 1.0
        s[x < exit_] = 0.0
    s[np.isnan(x)] = np.nan
    return pd.Series(s).ffill().fillna(init).values


def confirmed_hysteresis(x, enter, exit_, n=3):
    """Hysteresis that switches only after n consecutive closes beyond a threshold."""
    x = pd.Series(np.asarray(x, float))
    below = (x < enter).rolling(n).sum() == n
    above = (x > exit_).rolling(n).sum() == n
    s = np.full(len(x), np.nan)
    s[below.values] = 1.0
    s[above.values] = 0.0
    return pd.Series(s).ffill().fillna(0.0).values


# ----------------------------------------------------------------------------- backtest
def backtest(df, signal, lag=LAG, cost_bp=COST_BP, lev=1.0, spread_bp=0.0, execution="close", cash=True):
    """Daily strategy returns from a target-weight signal observed at each close.

    execution="close": the weight observed at close t is traded at close t+lag, so it earns r_{t+lag+1}.
    execution="open" : the weight observed at close t is traded at the open of t+1; on day t+1 the
                       overnight segment keeps the old weight and the intraday segment uses the new one.
    Uninvested capital earns the 3-month T-bill rate (cash=False sets it to zero); leverage above 1 is
    financed at the T-bill rate plus spread_bp per year. cost_bp is charged on each unit of turnover."""
    w = pd.Series(np.asarray(signal, float) * lev, index=df.index)
    rf = df.rf if cash else df.rf * 0.0
    fin = df.rf + spread_bp / 1e4 / ANN
    if execution == "close":
        pos = w.shift(lag + 1).fillna(0.0)
        ret = pos * df.r + (1 - pos.clip(upper=1)) * rf - (pos - 1).clip(lower=0) * fin
        turn = pos.diff().abs().fillna(pos.abs())
        expo = pos
    elif execution == "open":
        w_on = w.shift(2).fillna(0.0)    # overnight segment of day t: decided at close t-2
        w_id = w.shift(1).fillna(0.0)    # intraday segment of day t: decided at close t-1, traded at open t
        g, i = df.overnight, df.intraday
        ret = (1 + w_on * g) * (1 + w_id * i) - 1
        avg = 0.5 * (w_on + w_id)
        ret = ret + (1 - avg.clip(upper=1)) * rf - (avg - 1).clip(lower=0) * fin
        turn = w_id.diff().abs().fillna(w_id.abs())
        expo = w_id
    else:
        raise ValueError(execution)
    ret = ret - turn * cost_bp / 1e4
    return pd.DataFrame({"ret": ret, "pos": expo, "turn": turn})


def buy_hold(df):
    return pd.DataFrame({"ret": df.r, "pos": 1.0, "turn": 0.0}, index=df.index)


def vix_rule(df, entry, exit_, **kw):
    return backtest(df, hysteresis(df.vix.values, entry, exit_), **kw)


# ----------------------------------------------------------------------------- metrics
def drawdown(ret):
    eq = (1 + pd.Series(ret)).cumprod()
    return eq / eq.cummax() - 1


def metrics(ret, rf, pos=None, turn=None):
    ret = pd.Series(ret)
    rf = pd.Series(rf).reindex(ret.index)
    yrs = len(ret) / ANN
    eq = (1 + ret).cumprod()
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    ex = ret - rf
    dd = eq / eq.cummax() - 1
    mdd = dd.min()
    under = (dd < 0).values
    longest = cur = 0
    for u in under:
        cur = cur + 1 if u else 0
        longest = max(longest, cur)
    q5 = ret.quantile(0.05)
    m = {
        "CAGR": cagr, "Vol": ret.std() * np.sqrt(ANN),
        "Sharpe": ex.mean() / ex.std() * np.sqrt(ANN) if ex.std() > 0 else np.nan,
        "Sortino": ex.mean() * ANN / (np.sqrt((np.minimum(ex, 0) ** 2).mean()) * np.sqrt(ANN)),
        "MaxDD": mdd, "Calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
        "Ulcer": np.sqrt((dd ** 2).mean()), "LongestDD_yrs": longest / ANN,
        "Skew": ret.skew(), "Kurt": ret.kurt(), "VaR95": q5, "CVaR95": ret[ret <= q5].mean(),
    }
    if pos is not None:
        m["TimeIn"] = (pd.Series(pos) > 0).mean()
    if turn is not None:
        m["SwitchesPerYr"] = (pd.Series(turn) > 0).sum() / yrs
    return m


def summarise(bt, df, start=None, end=None, skip=2):
    """Metrics of a backtest frame over [start, end]; skip drops the warm-up days of the full sample."""
    b = bt.iloc[skip:] if (start is None and end is None) else bt.loc[start:end]
    return metrics(b.ret, df.rf.loc[b.index], b.pos, b.turn)
