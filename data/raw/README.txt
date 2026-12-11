Raw data files (updated to 30 Nov 2026). Integer daily changes, comma-separated, in blocks; see code/data.py for formats and checksums.
tr_c0-3.txt         ^SP500TR, change of round(1e4*ln(TR_t/TR_0)); TR_0 = 386.1600036621094 on 1990-01-02
vix_c0-3.txt        VIXCLS close in hundredths (first value = level), index trading days 1990-01-02..2026-11-27
vix3m_c0-1.txt      VXVCLS close in hundredths, 2007-12-04..2026-11-27
spygap_c0-2.txt     SPY overnight total return round(1e4*ln(Open_t*Adj_t/Close_t / Adj_{t-1})), 1993-02-01..2026-11-27
dtb3_monthly_bp.txt DTB3 monthly average, basis points, 1990-01..2026-11 (comparison only)
dtb3_daily_rle.txt DTB3 daily, basis points, all weekdays 1989-12-01..2026-11-27, daily changes (zN = N zero changes)
vxo_weekdays_1989_2004.txt VXOCLS daily, hundredths, all weekdays 1989-12-01..2004-12-31, daily changes
tr_missing_weekdays.txt  weekdays without an index close (NYSE holidays/closures), YYYYMMDD

nasdaq100_qqq_weekdays.txt QQQ dividend-adjusted close (Yahoo Finance), round(1e4*ln(P/P0)), weekdays from 2001-02-01, daily changes (zN = N zeros)
russell2000tr_weekdays.txt ^RUTTR (Yahoo Finance), same encoding, weekdays from 2003-12-31 (print error 20-21 Oct 2015 corrected in code/data.py)
vxn_weekdays.txt VXNCLS (FRED), hundredths, weekdays from 2001-02-02, daily changes
rvx_weekdays.txt RVXCLS (FRED), hundredths, weekdays from 2004-01-02, daily changes
