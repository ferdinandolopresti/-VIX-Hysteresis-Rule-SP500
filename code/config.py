"""Global configuration for the VIX hysteresis working paper."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
TAB = ROOT / "output" / "tables"
FIG = ROOT / "output" / "figures"
PAPER = ROOT / "paper"

ANN = 252                      # trading days per year
START, END = "1990-01-02", "2026-11-27"
TR_BASE_LEVEL = 386.1600036621094   # ^SP500TR close on 1990-01-02 (Yahoo Finance)
SPY_START = "1993-02-01"            # first day with an SPY overnight return
VIX3M_START = "2007-12-04"          # first VXVCLS observation in FRED

HEADLINE = (14.0, 24.0)        # headline entry / exit thresholds
PRIOR = (15.0, 23.0)           # thresholds of the author's original exploratory test
COST_BP = 5.0                  # one-way switching cost, basis points
LAG = 1                        # signal at close t, trade at close t+1
BORROW_SPREAD_BP = 50.0        # annual spread over T-bills for leveraged variants

GRID_ENTRY = (10.0, 30.0, 0.5)
GRID_EXIT = (10.0, 45.0, 0.5)
BOOT_BLOCK = 21                # mean block length, stationary bootstrap
BOOT_REPS = 2000
SPA_REPS = 1000
SEED = 42
