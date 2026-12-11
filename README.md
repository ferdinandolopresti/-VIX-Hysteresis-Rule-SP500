# VIX Hysteresis Risk-On/Risk-Off for the S&P 500 — Replication package

Ferdinando Lo Presti, MSc in Finance, International University of Monaco — December 2026

## Contents

| Folder | What it holds |
|---|---|
| `paper/` | Manuscript `LoPresti_VIX_Drawdown_Management.pdf` |
| `code/` | Full Python pipeline (only Python is used) |
| `data/raw/` | Raw data files from the sources, with checksums verified in `code/data.py` |
| `data/processed/` | Daily/monthly CSVs rebuilt from `data/raw` (S&P 500 TR, VIX, VIX3M, SPY overnight return, 3m T-bill, merged dataset) |
| `output/tables/` | Every table of the paper as CSV, `all_tables.xlsx`, `results.json` (all numbers quoted in the text) |
| `output/figures/` | The nine figures of the paper (PNG, 200 dpi) |

## Reproduce everything

```bash
pip install numpy pandas scipy matplotlib openpyxl
python code/run_all.py
```

`run_all.py` rebuilds the processed data from the raw files (with checksum checks), runs every analysis, draws the figures and exports the tables to Excel (about ten to fifteen minutes on a laptop).

## Code map

| File | Purpose |
|---|---|
| `config.py` | Paths and parameters (headline thresholds 14/24, costs 5 bp, lag, grid, bootstrap settings) |
| `data.py` | Rebuilds the dataset from `data/raw`; loads returns, T-bill rate, overnight/intraday split |
| `engine.py` | Hysteresis signal, backtest engine (next-close or next-open execution, costs, leverage, cash leg), metrics |
| `analysis.py` | Grid search, main tables, crises, execution test, alternative configurations, out-of-sample and walk-forward, bootstrap, regressions |
| `thresholds.py` | Economic reading of the thresholds (implied daily move), a priori 1%/1.5% rule, adaptive real-time thresholds, selection by Sharpe, Calmar, Ulcer, CDaR and drawdown budget, walk-forward with expanding and rolling windows |
| `mechanism.py` | Predictive regressions of future volatility and returns on the VIX and the variance risk premium, volatility-timing vs return-timing decomposition, out-of-market spells, rolling three-year comparison |
| `drawdown_control.py` | Trailing stop-loss, Grossman–Zhou drawdown control, ensembles, crisis comparison and spanning regressions against conventional drawdown-management rules (Section 6) |
| `markets.py` | The rule applied without re-optimisation to the Nasdaq-100 (QQQ, VXN) and the Russell 2000 (total return, RVX) |
| `robustness.py` | Real-time VXO/VIX signal and post-2003 sample, daily vs monthly cash rate, Reality Check / SPA on the linearised Sharpe difference and on risk-matched benchmarks over all 2,148 rules, deflated Sharpe ratio |
| `figures.py` | Figures 1–9 |
| `run_all.py` | Runs the full pipeline |

## Data sources (downloaded 30 Nov 2026)

* S&P 500 Total Return index `^SP500TR` — Yahoo Finance (daily close, 1990-01-02 to 2026-11-27)
* VIX — FRED `VIXCLS`; VIX3M — FRED `VXVCLS` (from 2007-12-04)
* 3-month Treasury bill — FRED `DTB3` (monthly averages)
* SPY — Yahoo Finance (open, close, adjusted close; used only for the overnight/intraday split, from 1993-02-01)

Storage precision: index at 1 bp of cumulative log level (final level reproduced within 0.001%), volatility indices at 0.01 points, SPY overnight returns at 1 bp.
