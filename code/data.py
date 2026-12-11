"""Data reconstruction and loading.

Raw inputs (data/raw) are the raw data files from the original sources, updated to 30 Nov 2026:

* tr_c*.txt      ^SP500TR (Yahoo Finance): daily changes of round(1e4 * ln(TR_t / TR_0)), i.e. 1 bp precision
* vix_c*.txt     VIXCLS (FRED): daily changes of the VIX close in hundredths, on index trading days
                 (three missing VIX days forward-filled at source: 1991-03-01, 1997-01-31, 1997-11-26)
* vix3m_c*.txt   VXVCLS (FRED, CBOE 3-month VIX): daily changes in hundredths from 2007-12-04
* spygap_c*.txt  SPY (Yahoo Finance): overnight total return round(1e4 * ln(Open_t*AdjFactor_t / AdjClose_{t-1}))
                 from 1993-02-01; used to split the index return into overnight and intraday parts
* dtb3_monthly_bp.txt  DTB3 (FRED) 3-month T-bill rate, monthly averages, in basis points, Jan 1990 - Nov 2026
                 (used only to compare with the daily rate; the cash return uses the daily series)
* dtb3_daily_rle.txt   DTB3 (FRED) daily rate in basis points on all weekdays 1989-12-01 to 2026-11-27
                 (FRED gaps forward-filled), stored as daily changes; a run of N zero changes is written zN
* vxo_weekdays_1989_2004.txt  VXOCLS (FRED, CBOE S&P 100 volatility index, the original VIX methodology):
                 daily changes in hundredths on all weekdays 1989-12-01 to 2004-12-31 (gaps forward-filled)
* nasdaq100_qqq_weekdays.txt  QQQ (Invesco QQQ Trust, Yahoo Finance) dividend-adjusted close, round(1e4*ln(P_t/P_0)),
                 all weekdays from 2001-02-01 (gaps forward-filled), stored as daily changes; zN = N zero changes
* russell2000tr_weekdays.txt  ^RUTTR (Russell 2000 total return, Yahoo Finance), same encoding, from 2003-12-31
* vxn_weekdays.txt / rvx_weekdays.txt  VXNCLS and RVXCLS (FRED), hundredths, all weekdays from 2001-02-02 / 2004-01-02
* tr_missing_weekdays.txt  weekdays on which the index did not trade (NYSE holidays and closures)

Each block was verified against source-side checksums (count, sum, sum of absolute values).
"""
import numpy as np
import pandas as pd
from config import RAW, PROC, START, END, TR_BASE_LEVEL, SPY_START, VIX3M_START, ANN

CHECKSUMS = {
    "tr": [(2400, 15811, 150639), (2400, -3245, 217819), (2400, 14095, 168129), (2095, 10823, 168481)],
    "vix": [(2400, 2109, 191779), (2400, 2805, 243169), (2400, -3611, 247549), (2095, 1078, 255594)],
    "vix3m": [(2400, 1291, 189165), (2376, 1091, 185991)],
    "spygap": [(2900, 14865, 111519), (2900, 7049, 128033), (2715, 10791, 119343)],
}
SINGLE = {  # file: (count, sum, sum of absolute values, first weekday, run-length coded)
    "dtb3_daily_rle.txt": (9651, 417, 21623, "1989-12-01", True),
    "vxo_weekdays_1989_2004.txt": (3936, 1358, 358592, "1989-12-01", False),
    # other US equity markets (Section 5.14): log total-return levels in bp and volatility indices in hundredths
    "nasdaq100_qqq_weekdays.txt": (6737, 24741, 684137, "2001-02-01", True),
    "russell2000tr_weekdays.txt": (5978, 19026, 620108, "2003-12-31", True),
    "vxn_weekdays.txt": (6736, 3334, 704770, "2001-02-02", True),
    "rvx_weekdays.txt": (5976, 2536, 622664, "2004-01-02", True),
}
# Yahoo's ^RUTTR series has a one-day print error on 20-21 October 2015 (-30.2% followed by +28.5%);
# the two-day change is kept and split evenly between the two days.
RUT_FIX = {"2015-10-20": -84, "2015-10-21": -83}
NEW_VIX_LAUNCH = "2003-09-22"  # CBOE introduced the current VIX methodology; earlier values are back-calculated


def _read_blocks(name):
    out = []
    for i, (n, s, a) in enumerate(CHECKSUMS[name]):
        v = np.array(open(RAW / f"{name}_c{i}.txt").read().strip().split(","), dtype=np.int64)
        assert (len(v), v.sum(), np.abs(v).sum()) == (n, s, a), f"checksum failure in {name}_c{i}"
        out.append(v)
    return np.concatenate(out)


def _read_single(fname):
    n, s_, a, first, rle = SINGLE[fname]
    out = []
    for t in open(RAW / fname).read().strip().split(","):
        if rle and t.startswith("z"):
            out += [0] * int(t[1:])
        else:
            out.append(int(t))
    v = np.array(out, dtype=np.int64)
    assert (len(v), v.sum(), np.abs(v).sum()) == (n, s_, a), f"checksum failure in {fname}"
    return pd.Series(np.cumsum(v), index=pd.bdate_range(first, periods=n))


def other_markets():
    """Daily total returns and volatility indices for the Nasdaq-100 and the Russell 2000, on index trading days."""
    out = {}
    days = trading_days()
    for name, px, vol in [("Nasdaq-100", "nasdaq100_qqq_weekdays.txt", "vxn_weekdays.txt"),
                          ("Russell 2000", "russell2000tr_weekdays.txt", "rvx_weekdays.txt")]:
        lv = _read_single(px).astype(float)
        if name == "Russell 2000":
            d = lv.diff().fillna(lv.iloc[0])
            for k, v in RUT_FIX.items():
                d.loc[k] = v
            lv = d.cumsum()
        lv = lv.reindex(days).dropna()
        r = np.expm1(lv.diff() / 1e4)
        v = (_read_single(vol) / 100.0).reindex(days)
        out[name] = pd.DataFrame({"r": r, "vol": v}).dropna()
    return out


def trading_days(start=START, end=END):
    miss = set(open(RAW / "tr_missing_weekdays.txt").read().split())
    return pd.DatetimeIndex([d for d in pd.bdate_range(start, end) if d.strftime("%Y%m%d") not in miss])


def build():
    """Rebuild every processed CSV from the raw data files."""
    PROC.mkdir(parents=True, exist_ok=True)
    days = trading_days()
    L = np.cumsum(_read_blocks("tr"))
    V = np.cumsum(_read_blocks("vix")) / 100.0
    assert len(L) == len(V) == len(days)
    tr = pd.Series(TR_BASE_LEVEL * np.exp(L / 1e4), index=days, name="sp500tr")
    vix = pd.Series(V, index=days, name="vix")

    d3 = trading_days(VIX3M_START)
    v3 = pd.Series(np.cumsum(_read_blocks("vix3m")) / 100.0, index=d3, name="vix3m")

    ds = trading_days(SPY_START)
    gap = pd.Series(np.expm1(_read_blocks("spygap") / 1e4), index=ds, name="spy_overnight")

    tb = np.array(open(RAW / "dtb3_monthly_bp.txt").read().strip().split(","), dtype=float) / 100
    tbm = pd.Series(tb, index=pd.period_range("1990-01", periods=len(tb), freq="M"), name="dtb3")

    # daily T-bill rate (percent); the cash return on day t uses the rate published for day t-1
    tbd = _read_single("dtb3_daily_rle.txt") / 100.0
    tbd.name = "dtb3"
    tb_lag = tbd.shift(1).reindex(days)
    # VXO: the volatility index that was actually published in real time before September 2003
    vxo = (_read_single("vxo_weekdays_1989_2004.txt") / 100.0).reindex(days).dropna()
    vxo.name = "vxo"

    tbd.to_frame().to_csv(PROC / "tbill3m_daily.csv", index_label="date")
    vxo.to_frame().to_csv(PROC / "vxo_daily.csv", index_label="date")
    tr.to_frame().to_csv(PROC / "sp500tr_daily.csv", index_label="date")
    vix.to_frame().to_csv(PROC / "vix_daily.csv", index_label="date")
    v3.to_frame().to_csv(PROC / "vix3m_daily.csv", index_label="date")
    gap.to_frame().to_csv(PROC / "spy_overnight_return.csv", index_label="date")
    tbm.to_frame().to_csv(PROC / "tbill3m_monthly.csv", index_label="month")

    df = pd.DataFrame({"tr": tr, "vix": vix})
    df["tbill_monthly"] = tbm.reindex(df.index.to_period("M")).values
    df["tbill"] = tb_lag.values
    df["vxo"] = vxo
    # real-time volatility signal: VXO until the new VIX was launched, VIX afterwards
    df["vix_rt"] = np.where(df.index < NEW_VIX_LAUNCH, df.vxo, df.vix)
    df["vix3m"] = v3
    df["overnight"] = gap
    df.to_csv(PROC / "dataset.csv", index_label="date")
    return df


def load():
    df = pd.read_csv(PROC / "dataset.csv", index_col=0, parse_dates=True)
    df["r"] = df.tr.pct_change().fillna(0.0)
    df["rf"] = (1 + df.tbill / 100) ** (1 / ANN) - 1          # daily DTB3, lagged one day
    df["rf_monthly"] = (1 + df.tbill_monthly / 100) ** (1 / ANN) - 1
    # intraday (open-to-close) part of the index return, consistent with the overnight SPY return
    df["intraday"] = (1 + df.r) / (1 + df.overnight) - 1
    return df


if __name__ == "__main__":
    d = build()
    print(d.head(), d.tail(), len(d), sep="\n")
