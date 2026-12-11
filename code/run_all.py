"""Reproduces every table and figure of the working paper from the raw data files.

    uv run python code/run_all.py      (or: python code/run_all.py)

Steps: (1) rebuild data/processed from data/raw with checksum verification, (2) run every analysis and write
output/tables, (3) draw output/figures, (4) export an Excel workbook with all tables.
Runtime: about ten to fifteen minutes on a laptop (the bootstrap and multiple-testing procedures dominate).
Requirements: Python 3.10+, numpy, pandas, scipy, matplotlib, openpyxl.
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import data, analysis, figures
from config import TAB


def export_excel():
    with pd.ExcelWriter(TAB / "all_tables.xlsx") as xw:
        for f in sorted(TAB.glob("*.csv")):
            if f.stem in ("walkforward_returns",):
                continue
            pd.read_csv(f).to_excel(xw, sheet_name=f.stem[:31], index=False)


if __name__ == "__main__":
    t0 = time.time()
    print("1/4 rebuilding data ..."); data.build()
    df = data.load()
    print("2/4 running analyses ..."); analysis.run(df)
    print("3/4 drawing figures ..."); figures.make_all(df); figures.fig_threshold_paths(); figures.fig_rolling(df)
    print("4/4 exporting Excel tables ..."); export_excel()
    print(f"done in {time.time() - t0:.0f}s")
