"""
Interest Rate Parity — Bond Duration & Holding Period Analysis
==============================================================

Generalization of the CIP round-trip trade to arbitrary bond durations.

For each rolling window of HOLDING_MONTHS, computes:
  - **Bond mode (default):** CHF bond vs convert CHF→FX, hold foreign bond, convert back.
  - **Equity mode (`--equities`):** Swiss broad index vs convert, hold foreign broad index,
    convert back (same FX math; legs are Yahoo index levels, not yields).
  - The difference (positive = foreign round-trip beat staying in CHF).

Bond return model (mark-to-market over holding period):
  If you buy a bond with yield y and modified duration D, then sell it
  after h months when the yield has moved to y':
    period_return ≈ y × (h/12)  -  D × (y' - y)
  The first term is the carry; the second is the price change from rate moves.
  For a T-bill (duration ≈ maturity), this reduces to the simple accrual case.

Currencies: USD, EUR, GBP, JPY, CAD, AUD, NZD, SEK, NOK, DKK
Maturities: 3M, 10Y

Data sources (no API key required):
  Yields : OECD SDMX API  https://sdmx.oecd.org/public/rest/
  FX     : ECB SDMX API   https://data-api.ecb.europa.eu/

Requirements:
  pip install pandas requests matplotlib
"""

import os
import argparse
from dataclasses import dataclass
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import warnings
warnings.filterwarnings("ignore")


@dataclass(frozen=True)
class Duration:
    """
    Bond or holding-period duration stored as whole months (int).

    Arithmetic is done in months, so equality checks are always exact
    integer comparisons — no floating-point rounding hazards.

    Attributes
    ----------
    months : int
        Whole number of months.

    Methods
    -------
    modified_duration(yield_pct) -> float
        Exact modified duration for a par bond (coupon = yield) with annual coupons:

            ModDur = (1/y) × (1 − (1+y)^(−n))

        where y = yield in decimal, n = maturity in years.
        For bills (n ≤ 1Y) this reduces to ≈ n, matching the hold-to-maturity intuition.
        Override globally with MODIFIED_DURATION_OVERRIDE if you want a fixed value.
    """
    months: int

    @property
    def years(self) -> float:
        return self.months / 12

    def modified_duration(self, yield_pct: float) -> float:
        if MODIFIED_DURATION_OVERRIDE is not None:
            return float(MODIFIED_DURATION_OVERRIDE)
        y = yield_pct / 100
        n = self.years
        if y <= 0:
            return n   # zero/negative yield: all value at maturity, duration = maturity
        return (1 / y) * (1 - (1 + y) ** (-n))

    def __str__(self) -> str:
        if self.months % 12 == 0:
            return f"{self.months // 12}Y"
        return f"{self.months}M"

# ── ECB SDMX API ─────────────────────────────────────────────────────────────
# Free, no API key required.
# Quotes: units of foreign currency per 1 EUR (e.g. EURUSD = USD per EUR).
ECB_BASE = "https://data-api.ecb.europa.eu/service/data/EXR"

# ── Cache directory ────────────────────────────────────────────
# Raw FRED series are saved here as CSVs on first download.
# Delete a file (or the whole folder) to force a fresh fetch.
# Audit DataFrames (one per currency) are also saved here.
CACHE_DIR = "./cip_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

# ── Series definitions ───────────────────────────────────────────────────────
# FRED FX series are units of FOREIGN CURRENCY per 1 USD, except where noted.
# We'll normalise everything to "CHF per 1 unit of foreign currency" later.
#
# Rates are annualised %, monthly frequency where possible.

# ── Parameters ────────────────────────────────────────────────────────────────
# Modify these to explore different scenarios.

BOND_DURATION = Duration(months=3)   # Duration of bond held. Use Duration(months=3) for a
                                     # 3M bill, Duration(months=12) for 1Y, Duration(months=120)
                                     # for 10Y, etc. Modified duration is derived automatically
                                     # (bills: = maturity; coupon bonds: maturity × 0.85).

HOLDING_PERIOD = Duration(months=3)  # How long you hold the position before selling/converting
                                     # back. Can differ from BOND_DURATION (though holding longer
                                     # than maturity implies rolling, which is not modelled here).

# Earliest calendar month included in analysis (common window across currencies). Currencies
# whose aligned CHF + foreign + FX history does not reach back to this month are dropped so
# cross-country charts compare the same period. Override with CLI `--start-year`.
START_YEAR = 2003

MODIFIED_DURATION_OVERRIDE = None    # Set to a float (e.g. 8.5) to override the automatic
                                     # effective duration computed by Duration.modified_duration().
                                     # None = use the built-in bill/coupon-bond rules.

# Investment leg for the CHF benchmark vs foreign round-trip:
#   "bonds"   — OECD government yields + duration model (default).
#   "equities" — broad local-currency equity index per country (S&P 500–style proxy), monthly
#                levels from Yahoo Finance via yfinance (see EQUITY_INDEX_TICKERS).
# Override with CLI:  python cip_analysis.py --equities
INVESTMENT_MODE = "bonds"  # "bonds" | "equities"

# Yahoo Finance symbols: local-currency headline broad indices (price levels; dividends not
# reinvested — see README). CHF leg uses the Swiss benchmark; each foreign leg matches the currency.
EQUITY_INDEX_TICKERS = {
    "CHF": "^SSMI",       # Swiss Market Index
    "USD": "^GSPC",       # S&P 500
    "EUR": "^STOXX50E",   # EURO STOXX 50 (euro-area large-cap proxy)
    "GBP": "^FTSE",       # FTSE 100
    "JPY": "^N225",       # Nikkei 225
    "CAD": "^GSPTSE",     # S&P/TSX Composite
    "AUD": "^AXJO",       # S&P/ASX 200
    "NZD": "^NZ50",       # S&P/NZX 50
    "SEK": "^OMX",        # OMX Stockholm 30 (Yahoo; ^OMXS30 is broken on yfinance)
    "NOK": "OSEBX.OL",    # Oslo Børs Benchmark (Oslo listing)
    "DKK": "^OMXC25",     # OMX Copenhagen 25
}

# ── Currencies covered ────────────────────────────────────────────────────────
# Yields are fetched exclusively from OECD (see OECD_COUNTRY / OECD_MEASURES).
# FX rates are still fetched from FRED (no OECD equivalent).

CURRENCIES = ["USD", "EUR", "GBP", "JPY", "CAD", "AUD", "NZD", "SEK", "NOK", "DKK"]

# FX configuration (unchanged from original)
# ECB quotes all rates as "foreign currency units per 1 EUR".
# CHF per foreign = EURCHF / EUR{foreign}  (EUR special case: CHF per EUR = EURCHF directly).
ECB_CURRENCIES = ["CHF", "USD", "GBP", "JPY", "CAD", "AUD", "NZD", "SEK", "NOK", "DKK"]

# ── Duration helpers ───────────────────────────────────────────────────────────

# Only two maturities with exact data: "3M" (90-day T-bill) and "10Y" (benchmark bond).
MATURITY_YEARS = {"3M": 0.25, "10Y": 10.0}

def select_maturity_label(duration: Duration) -> str:
    """Return '3M' or '10Y', whichever is closest to the given Duration."""
    return min(MATURITY_YEARS, key=lambda k: abs(MATURITY_YEARS[k] - duration.years))


# ── Data fetching ─────────────────────────────────────────────────────────────

def fetch_ecb(currency: str, start: str = "2000-01") -> pd.Series:
    """
    Fetch a monthly EUR/{currency} exchange rate from the ECB SDMX API.
    No API key required. Values are units of {currency} per 1 EUR.
    Results are cached to CACHE_DIR/ECB_{currency}.csv.
    """
    from io import StringIO
    cache_key  = f"ECB_{currency}"
    cache_path = os.path.join(CACHE_DIR, f"{cache_key}.csv")

    if os.path.exists(cache_path):
        print(f"  [cache] ECB EUR/{currency}")
        s = pd.read_csv(cache_path, index_col=0).iloc[:, 0]
        s.index = pd.PeriodIndex(s.index, freq="M")
        s.name  = cache_key
        return s

    url = f"{ECB_BASE}/M.{currency}.EUR.SP00.A?format=csvdata&startPeriod={start}"
    r = requests.get(url, headers={"Accept": "text/csv"}, timeout=30)
    r.raise_for_status()

    df = pd.read_csv(StringIO(r.text))
    if "TIME_PERIOD" not in df.columns or "OBS_VALUE" not in df.columns:
        raise RuntimeError(f"Unexpected ECB response for {currency}: {df.columns.tolist()}")

    s = df.set_index("TIME_PERIOD")["OBS_VALUE"]
    s.index = pd.PeriodIndex(s.index, freq="M")
    s = pd.to_numeric(s, errors="coerce").dropna()
    s.name = cache_key

    s.to_csv(cache_path, header=True)
    print(f"  [ecb] EUR/{currency}  ({len(s)} months) → saved to {cache_path}")
    return s


# ── OECD SDMX API ─────────────────────────────────────────────────────────────
#
# Base URL: https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_FINMARK
# Key structure: {COUNTRY}.{FREQ}.{MEASURE}.{UNIT}.....
#
# MEASURE codes used here:
#   IR3TTS01  – 3M/90-day Treasury Securities yield  (actual gov bill yield ✓)
#   IR3TIB    – 3M interbank rate (Libor/Euribor etc.) — fallback if no T-bill
#   IRLT      – 10Y long-term government bond yield
#
# OECD country codes for our currencies:
OECD_COUNTRY = {
    "USD": "USA", "EUR": "DEU", "GBP": "GBR", "JPY": "JPN",  # DEU = German Bunds as EUR risk-free
    "CAD": "CAN", "AUD": "AUS", "NZD": "NZL", "SEK": "SWE",
    "NOK": "NOR", "DKK": "DNK", "CHF": "CHE",
}

# Preferred measure per maturity bucket: try these in order, use first that returns data
OECD_MEASURES = {
    # IR3TTS01 = exact 90-day Treasury Securities yield (government, not interbank)
    # IR3TIB   = 3M interbank fallback — has credit spread baked in
    # IRLT     = exact 10Y benchmark government bond yield
    "3M":  ["IR3TTS01", "IR3TIB"],
    "10Y": ["IRLT"],
}

OECD_BASE = "https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_FINMARK"


def fetch_oecd(country_code: str, measure: str, start: str = "2000-01") -> pd.Series | None:
    """
    Fetch a monthly interest rate series from the OECD SDMX API.
    Returns a pd.Series with PeriodIndex (monthly), or None if unavailable.

    Key: {country}.M.{measure}.PA.....
    PA = per annum (annualised %).
    """
    cache_key  = f"OECD_{country_code}_{measure}"
    cache_path = os.path.join(CACHE_DIR, f"{cache_key}.csv")

    if os.path.exists(cache_path):
        print(f"  [cache] OECD {country_code}/{measure}")
        s = pd.read_csv(cache_path, index_col=0).iloc[:, 0]
        s.index = pd.PeriodIndex(s.index, freq="M")
        s.name  = cache_key
        return s

    url = f"{OECD_BASE}/{country_code}.M.{measure}.PA.....?startPeriod={start}&dimensionAtObservation=AllDimensions&format=csvfile"
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0",
                                        "Accept": "application/vnd.sdmx.data+csv; charset=utf-8"},
                         timeout=30)
        if r.status_code == 404 or len(r.text.strip()) < 50:
            return None
        r.raise_for_status()
    except Exception as e:
        print(f"  [oecd] {country_code}/{measure} failed: {e}")
        return None

    from io import StringIO
    try:
        df = pd.read_csv(StringIO(r.text))
    except Exception:
        return None

    # The CSV has a TIME_PERIOD column and an OBS_VALUE column
    if "TIME_PERIOD" not in df.columns or "OBS_VALUE" not in df.columns:
        return None

    df = df[["TIME_PERIOD", "OBS_VALUE"]].copy()
    df["TIME_PERIOD"] = pd.to_datetime(df["TIME_PERIOD"], format="%Y-%m", errors="coerce")
    df = df.dropna(subset=["TIME_PERIOD"])
    df = df.set_index("TIME_PERIOD")["OBS_VALUE"]
    df.index = df.index.to_period("M")
    df = pd.to_numeric(df, errors="coerce").dropna()

    if len(df) < 12:
        return None

    s = df.rename(cache_key)
    s.to_csv(cache_path, header=True)
    print(f"  [oecd] {country_code}/{measure}  ({len(s)} months) → saved to {cache_path}")
    return s


def fetch_rate_oecd(ccy_or_chf: str, mat_label: str) -> pd.Series:
    """
    Fetch a yield series from OECD, trying each measure in OECD_MEASURES order.
    Raises RuntimeError if no data is available.
    """
    country = OECD_COUNTRY.get(ccy_or_chf)
    if not country:
        raise RuntimeError(f"No OECD country mapping for '{ccy_or_chf}'")
    for measure in OECD_MEASURES.get(mat_label, []):
        s = fetch_oecd(country, measure)
        if s is not None and len(s) > 12:
            return s
    raise RuntimeError(f"OECD returned no data for {ccy_or_chf}/{mat_label}")


def load_all_data(mat_label: str) -> tuple:
    """
    Fetch yield and FX series for the chosen maturity label.
    Yields come from OECD. FX rates come from ECB (no API key required).
    Returns (chf_yields, {ccy: {"rate": Series, "fx": Series}})
    where fx is CHF per 1 unit of foreign currency.
    """
    print(f"Fetching CHF yield ({mat_label})...")
    chf_yield = fetch_rate_oecd("CHF", mat_label)

    print("Fetching ECB EUR/CHF...")
    eurchf   = fetch_ecb("CHF")   # CHF per EUR — anchor for all crosses
    data     = {}
    fx_cache = {}                  # EUR/{ccy} series, keyed by ccy

    for ccy in CURRENCIES:
        print(f"Fetching {ccy} yield ({mat_label})...")
        try:
            rate = fetch_rate_oecd(ccy, mat_label)
        except RuntimeError as e:
            print(f"  Skipped {ccy}: {e}")
            continue

        # ECB: CHF per foreign = EURCHF / EUR{ccy}
        # EUR is special: CHF per EUR = EURCHF directly (no division needed)
        eur_foreign = fx_cache.get(ccy)
        if eur_foreign is None:
            if ccy == "EUR":
                eur_foreign = eurchf  # 1 EUR = EURCHF CHF, so CHF per EUR = EURCHF
            else:
                eur_foreign = fetch_ecb(ccy)
                fx_cache[ccy] = eur_foreign

        if ccy == "EUR":
            fx = eurchf.rename("chf_per_foreign")
        else:
            fx = (eurchf / eur_foreign).rename("chf_per_foreign")

        data[ccy] = {"rate": rate, "fx": fx}

    return chf_yield, data


def january_period(year: int) -> pd.Period:
    """First month of `year` on a monthly PeriodIndex."""
    return pd.Period(f"{year}-01", freq="M")


def trim_series_from(s: pd.Series, start: pd.Period) -> pd.Series:
    """Keep rows with index >= start (monthly PeriodIndex)."""
    return s[s.index >= start]


def alignment_covers_start(
    chf_leg: pd.Series,
    ccy_data: dict,
    *,
    equities: bool,
    start_period: pd.Period,
) -> bool:
    """
    True iff the inner join of CHF leg, foreign leg, and FX has a first month on or before
    start_period (January of the sample start year), so the series can be trimmed to a common
    window from that year without shortening only some currencies.
    """
    if equities:
        base = pd.DataFrame({
            "chf": chf_leg,
            "for": ccy_data["equity"],
            "fx":  ccy_data["fx"],
        }).dropna()
    else:
        base = pd.DataFrame({
            "chf": chf_leg,
            "for": ccy_data["rate"],
            "fx":  ccy_data["fx"],
        }).dropna()
    if base.empty:
        return False
    return base.index.min() <= start_period


def filter_currencies_by_start_year(
    chf_leg: pd.Series,
    raw_data: dict,
    *,
    start_year: int,
    equities: bool,
) -> tuple[pd.Series, dict]:
    """
    Drop currencies that do not have aligned data back to January of start_year.
    Returns trimmed CHF leg and a new raw_data dict (same structure) with only kept keys.
    """
    start_p = january_period(start_year)
    kept: dict = {}
    for ccy, ccy_data in raw_data.items():
        if alignment_covers_start(chf_leg, ccy_data, equities=equities, start_period=start_p):
            kept[ccy] = ccy_data
        else:
            first = None
            try:
                if equities:
                    b = pd.DataFrame({
                        "chf": chf_leg,
                        "for": ccy_data["equity"],
                        "fx":  ccy_data["fx"],
                    }).dropna()
                else:
                    b = pd.DataFrame({
                        "chf": chf_leg,
                        "for": ccy_data["rate"],
                        "fx":  ccy_data["fx"],
                    }).dropna()
                if not b.empty:
                    first = b.index.min()
            except Exception:
                pass
            msg = f"aligned data starts {first}, after {start_year}-01" if first is not None else "no overlap"
            print(f"  Dropped CHF/{ccy}: {msg} (need history through {start_year}-01)")

    chf_trim = trim_series_from(chf_leg, start_p)
    out = {}
    for ccy, ccy_data in kept.items():
        if equities:
            out[ccy] = {
                **ccy_data,
                "equity": trim_series_from(ccy_data["equity"], start_p),
                "fx":     trim_series_from(ccy_data["fx"], start_p),
            }
        else:
            out[ccy] = {
                "rate": trim_series_from(ccy_data["rate"], start_p),
                "fx":   trim_series_from(ccy_data["fx"], start_p),
            }
    return chf_trim, out


def load_fx_only() -> dict:
    """
    Build CHF-per-foreign FX series for each currency (same construction as load_all_data)
    without fetching OECD yields. Used for equity mode where returns come from indices.
    Returns {ccy: {"fx": Series}} with fx = CHF per 1 unit of foreign currency.
    """
    print("Fetching ECB FX (no yields)...")
    eurchf = fetch_ecb("CHF")
    data = {}
    fx_cache: dict = {}

    for ccy in CURRENCIES:
        eur_foreign = fx_cache.get(ccy)
        if eur_foreign is None:
            if ccy == "EUR":
                eur_foreign = eurchf
            else:
                eur_foreign = fetch_ecb(ccy)
                fx_cache[ccy] = eur_foreign

        if ccy == "EUR":
            fx = eurchf.rename("chf_per_foreign")
        else:
            fx = (eurchf / eur_foreign).rename("chf_per_foreign")

        data[ccy] = {"fx": fx}

    return data


def fetch_equity_monthly_yahoo(ticker: str, start: str = "2000-01-01") -> pd.Series:
    """
    Monthly index levels from Yahoo Finance (yfinance). Cached under CACHE_DIR.
    Uses Adjusted Close when present (splits), else Close. Index is month-end Period[M].
    """
    try:
        import yfinance as yf
    except ImportError as e:
        raise RuntimeError(
            "equities mode requires yfinance. In your conda env:  pip install yfinance"
        ) from e

    safe = ticker.replace("^", "caret_").replace("/", "_").replace(".", "_")
    cache_path = os.path.join(CACHE_DIR, f"EQUITY_YAHOO_{safe}.csv")

    if os.path.exists(cache_path):
        print(f"  [cache] equity {ticker}")
        s = pd.read_csv(cache_path, index_col=0, parse_dates=True).iloc[:, 0]
        s.index = pd.PeriodIndex(s.index, freq="M")
        s.name = ticker
        return s.astype(float)

    hist = yf.Ticker(ticker).history(start=start, interval="1mo", auto_adjust=False)
    if hist is None or len(hist) < 24:
        raise RuntimeError(f"Yahoo Finance returned insufficient history for {ticker}")

    col = "Adj Close" if "Adj Close" in hist.columns else "Close"
    s = hist[col].copy()
    dtindex = pd.DatetimeIndex(pd.to_datetime(s.index))
    if dtindex.tz is not None:
        dtindex = dtindex.tz_convert(None)
    s.index = pd.PeriodIndex(dtindex.to_period("M"))
    s = s[~s.index.duplicated(keep="last")]
    s = pd.to_numeric(s, errors="coerce").dropna()
    s.name = ticker
    s.to_csv(cache_path, header=True)
    print(f"  [yfinance] {ticker}  ({len(s)} months) → {cache_path}")
    return s


# ── Per-period return computation ─────────────────────────────────────────────

def bond_period_return(
    yield_at_buy:  float,   # annualised yield at purchase (%)
    yield_at_sell: float,   # annualised yield when sold (%)
    mod_duration:  float,   # modified duration of bond (years)
    holding_months: int,    # how many months held
) -> float:
    """
    Approximate mark-to-market return over the holding period (as a decimal).

    return ≈ carry  +  price_change
           = yield_at_buy × (h/12)  -  mod_duration × Δyield/100

    Δyield is in percentage points; divide by 100 to get decimal change.
    Returns a decimal (e.g. 0.02 = 2% return for the period).
    """
    carry       = yield_at_buy / 100 * holding_months / 12
    price_chg   = -mod_duration * (yield_at_sell - yield_at_buy) / 100
    return carry + price_chg


def compute_per_period_returns(
    chf_yield:       pd.Series,
    ccy_data:        dict,
    holding_period:  Duration = Duration(months=3),
    bond_duration:   Duration = Duration(months=3),
    ccy:             str      = "",   # used only for labelling the audit CSV
) -> pd.DataFrame:
    """
    For each month t, compute the holding-period return from two strategies:
      A) CHF bond: buy at t, sell at t+holding_months
      B) Round-trip: convert CHF→foreign at FX(t), buy foreign bond,
                     sell at t+holding_months, convert back to CHF

    Returns a DataFrame where every intermediate value is preserved as its
    own column so you can audit exactly how each number was derived.

    Column reference
    ────────────────
    Inputs (raw, from FRED):
      chf_yield_t0   annualised CHF yield at start of period (%)
      chf_yield_t1   annualised CHF yield at end of period (%)
      for_yield_t0   annualised foreign yield at start (%)
      for_yield_t1   annualised foreign yield at end (%)
      fx_raw_a_t0    raw FRED series A at t0 (e.g. JPY/USD or USD/EUR)
      fx_raw_a_t1    raw FRED series A at t1
      fx_raw_b_t0    raw FRED series B at t0 (USDCHF, used for crosses; NaN if not needed)
      fx_raw_b_t1    raw FRED series B at t1

    FX construction:
      fx_t0          CHF per 1 foreign unit at t0  (derived from raw series)
      fx_t1          CHF per 1 foreign unit at t1


    Bond return decomposition (all as decimals, i.e. 0.01 = 1%):
      chf_carry      CHF yield × holding_months/12  (carry component, decimal)
      chf_price_chg  −mod_duration × Δchf_yield/100 (price change, decimal)
      ret_chf        chf_carry + chf_price_chg       (total CHF period return)

      for_carry      foreign yield × holding_months/12
      for_price_chg  −mod_duration × Δfor_yield/100
      ret_for        for_carry + for_price_chg        (total foreign bond return, in local ccy)

    Round-trip:
      fx_change      fx_t1/fx_t0 − 1  (positive = CHF weakened = tailwind for round-trip)
      ret_roundtrip  (1 + ret_for) × (1 + fx_change) − 1  (total return in CHF)

    Summary (annualised by × 12/holding_months, in %):
      chf_ann        ret_chf annualised %
      roundtrip_ann  ret_roundtrip annualised %
      diff_ann       roundtrip_ann − chf_ann  (positive = round-trip won)
      carry_diff_ann for_yield_t0 − chf_yield_t0  (raw rate spread, already annualised)
      fx_change_ann  fx_change annualised %
    """
    fx = ccy_data["fx"]

    # Align all raw inputs on a common monthly index before looping
    base = pd.DataFrame({
        "chf_yield": chf_yield,
        "for_yield": ccy_data["rate"],
        "fx":        fx,
    }).dropna(subset=["chf_yield", "for_yield", "fx"])

    hold_to_maturity = (bond_duration.months == holding_period.months)  # exact int comparison
    h                = holding_period.months

    periods = base.index.tolist()
    rows = []

    for i in range(len(periods) - h):
        t0 = periods[i]
        t1 = periods[i + h]
        if t1 not in base.index:
            continue

        y_chf0 = base.loc[t0, "chf_yield"]
        y_chf1 = base.loc[t1, "chf_yield"]
        y_for0 = base.loc[t0, "for_yield"]
        y_for1 = base.loc[t1, "for_yield"]
        fx0    = base.loc[t0, "fx"]
        fx1    = base.loc[t1, "fx"]

        if any(pd.isna([y_chf0, y_chf1, y_for0, y_for1, fx0, fx1])):
            continue
        if fx0 <= 0 or fx1 <= 0:
            continue

        # ── CHF bond return ───────────────────────────────────────────────────
        # When bond_duration == holding_period the bond is held to maturity:
        # face value is guaranteed, so there is no mark-to-market price change.
        # Otherwise use the exact par-bond modified duration formula at entry yield.
        chf_carry    = y_chf0 / 100 * h / 12
        chf_price    = 0.0 if hold_to_maturity else \
                       -bond_duration.modified_duration(y_chf0) * (y_chf1 - y_chf0) / 100
        ret_chf      = chf_carry + chf_price

        # ── Foreign bond return (in local currency) ───────────────────────────
        for_carry    = y_for0 / 100 * h / 12
        for_price    = 0.0 if hold_to_maturity else \
                       -bond_duration.modified_duration(y_for0) * (y_for1 - y_for0) / 100
        ret_for      = for_carry + for_price

        # ── FX leg ────────────────────────────────────────────────────────────
        fx_change     = fx1 / fx0 - 1

        # ── Round-trip total ──────────────────────────────────────────────────
        ret_roundtrip = (1 + ret_for) * (1 + fx_change) - 1

        # ── Annualise for display ─────────────────────────────────────────────
        ann = 12 / h

        rows.append({
            # period boundaries
            "date":           t0.to_timestamp(),
            "date_t1":        t1.to_timestamp(),
            # yields at entry
            "chf_yield_t0":   y_chf0,           # Swiss yield at start — the benchmark opportunity cost
            "for_yield_t0":   y_for0,            # Foreign yield at start — what the foreign bond pays
            "carry_diff_ann": y_for0 - y_chf0,  # Interest rate differential (CIP driver): positive = foreign pays more
            # constructed CHF-per-foreign exchange rate
            "fx_t0":          fx0,               # CHF per 1 foreign unit at entry
            "fx_t1":          fx1,               # CHF per 1 foreign unit at exit
            "fx_change":      fx_change,         # fx_t1/fx_t0 - 1: FX leg return (positive = CHF weakened = helps round-trip)
            "fx_change_ann":  fx_change * ann * 100,  # fx_change annualised to %, comparable to yield differentials
            # CHF bond return decomposition (decimal)
            "chf_carry":      chf_carry,         # Coupon income on CHF bond over holding period
            "chf_price_chg":  chf_price,         # Capital gain/loss from CHF yield moves (duration-based)
            "ret_chf":        ret_chf,           # chf_carry + chf_price_chg: total CHF bond return
            # Foreign bond return decomposition (decimal, local currency)
            "for_carry":      for_carry,         # Coupon income on foreign bond over holding period
            "for_price_chg":  for_price,         # Capital gain/loss from foreign yield moves (duration-based)
            "ret_for":        ret_for,           # for_carry + for_price_chg: total foreign bond return in local ccy
            # round-trip total
            "ret_roundtrip":  ret_roundtrip,     # (1 + ret_for) * (1 + fx_change) - 1: full return after converting back to CHF
            # annualised % summary
            "chf_ann":        ret_chf       * ann * 100,           # ret_chf annualised to %
            "roundtrip_ann":  ret_roundtrip * ann * 100,           # ret_roundtrip annualised to %
            "diff_ann":       (ret_roundtrip - ret_chf) * ann * 100,  # edge from going abroad: positive = round-trip won
        })

    result = pd.DataFrame(rows).set_index("date")

    # Save audit CSV so you can open it in Excel / inspect it directly
    if ccy:
        audit_path = os.path.join(CACHE_DIR, f"audit_{ccy}.csv")
        result.to_csv(audit_path)
        print(f"  [audit] saved {audit_path}  ({len(result)} rows × {len(result.columns)} cols)")

    return result


def compute_per_period_equity_returns(
    chf_equity: pd.Series,
    ccy_data: dict,
    holding_period: Duration = Duration(months=3),
    ccy: str = "",
) -> pd.DataFrame:
    """
    Same two strategies as bond mode, but legs are local-currency broad equity indices:
      A) Hold Swiss index from t to t+h
      B) FX convert CHF→foreign at t, hold foreign index in local currency to t+h, convert back

    chf_equity / ccy_data['equity'] are monthly index levels (aligned dates).
    """
    for_eq = ccy_data["equity"]
    fx = ccy_data["fx"]

    base = pd.DataFrame({
        "chf_eq": chf_equity,
        "for_eq": for_eq,
        "fx":     fx,
    }).dropna(subset=["chf_eq", "for_eq", "fx"])

    h = holding_period.months
    periods = base.index.tolist()
    rows = []

    for i in range(len(periods) - h):
        t0 = periods[i]
        t1 = periods[i + h]
        if t1 not in base.index:
            continue

        p_chf0 = base.loc[t0, "chf_eq"]
        p_chf1 = base.loc[t1, "chf_eq"]
        p_for0 = base.loc[t0, "for_eq"]
        p_for1 = base.loc[t1, "for_eq"]
        fx0 = base.loc[t0, "fx"]
        fx1 = base.loc[t1, "fx"]

        if any(pd.isna([p_chf0, p_chf1, p_for0, p_for1, fx0, fx1])):
            continue
        if p_chf0 <= 0 or p_for0 <= 0 or fx0 <= 0 or fx1 <= 0:
            continue

        ret_chf = p_chf1 / p_chf0 - 1
        ret_for = p_for1 / p_for0 - 1
        fx_change = fx1 / fx0 - 1
        ret_roundtrip = (1 + ret_for) * (1 + fx_change) - 1

        ann = 12 / h
        ret_chf_ann = ret_chf * ann
        ret_for_ann = ret_for * ann
        carry_diff_ann = (ret_for_ann - ret_chf_ann) * 100

        rows.append({
            "date": t0.to_timestamp(),
            "date_t1": t1.to_timestamp(),
            "chf_yield_t0": np.nan,
            "for_yield_t0": np.nan,
            "carry_diff_ann": carry_diff_ann,
            "fx_t0": fx0,
            "fx_t1": fx1,
            "fx_change": fx_change,
            "fx_change_ann": fx_change * ann * 100,
            "chf_carry": ret_chf,
            "chf_price_chg": 0.0,
            "ret_chf": ret_chf,
            "for_carry": ret_for,
            "for_price_chg": 0.0,
            "ret_for": ret_for,
            "ret_roundtrip": ret_roundtrip,
            "chf_ann": ret_chf * ann * 100,
            "roundtrip_ann": ret_roundtrip * ann * 100,
            "diff_ann": (ret_roundtrip - ret_chf) * ann * 100,
        })

    result = pd.DataFrame(rows).set_index("date")

    if ccy:
        audit_path = os.path.join(CACHE_DIR, f"audit_{ccy}_equities.csv")
        result.to_csv(audit_path)
        print(f"  [audit] saved {audit_path}  ({len(result)} rows × {len(result.columns)} cols)")

    return result


# ── Plotting ───────────────────────────────────────────────────────────────────

CURRENCY_COLORS = {
    "USD": "#4FC3F7",
    "EUR": "#FFD54F",
    "GBP": "#CE93D8",
    "JPY": "#EF9A9A",
    "CAD": "#80CBC4",
    "AUD": "#FFCC80",
    "NZD": "#A5D6A7",
    "SEK": "#F48FB1",
    "NOK": "#90CAF9",
    "DKK": "#BCAAA4",
}

def plot_all(
    all_results: dict,
    raw_data: dict,
    chf_yield: pd.Series,
    title_suffix: str = "",
    investment_mode: str = "bonds",
):
    """
    Two figures:
      1. Grid of scatter plots: one per currency.
         Bonds: x = rate differential (foreign − CHF, ann. %), y = FX change (ann. %).
                 Dashed line = CIP (FX offsets the yield gap).
         Equities: x = local equity return gap (foreign − CHF, ann. %), y = FX change (ann. %).
                   No CIP diagonal — equities are not the CIP carry trade.

      2. Grid of time-series: diff (round-trip − CHF benchmark) per period, in annualised %.
         Positive = round-trip won, negative = CHF stay won.
    """
    ccys = list(all_results.keys())
    n = len(ccys)
    ncols = 2
    nrows = (n + ncols - 1) // ncols

    plt.style.use("dark_background")
    fig_style = dict(facecolor="#0d1117", edgecolor="none")

    eq_mode = investment_mode == "equities"
    scatter_sub = (
        f"Local equity return gap vs FX change — {title_suffix}\n"
        "No CIP line: benchmark is broad equity indices (not rate carry)."
        if eq_mode else
        f"Rate differential vs FX change — {title_suffix}\n"
        "CIP theory: dots should lie on the dashed diagonal (FX exactly offsets yield advantage)"
    )

    # ── Figure 1: Scatter (rate diff vs FX change) ────────────────────────────
    fig1, axes1 = plt.subplots(nrows, ncols, figsize=(14, nrows * 3.5), **fig_style)
    fig1.suptitle(scatter_sub, fontsize=13, color="#e6edf3", y=1.01, fontweight="bold")
    axes1 = axes1.flatten()

    for i, ccy in enumerate(ccys):
        df = all_results[ccy]
        ax = axes1[i]
        ax.set_facecolor("#161b22")
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")

        beat = df["diff_ann"] > 0
        lbl_stay = "CHF bench won" if eq_mode else "CHF stay won"
        ax.scatter(df.loc[~beat, "carry_diff_ann"], df.loc[~beat, "fx_change_ann"],
                   c="#F87171", alpha=0.5, s=12, label=lbl_stay)
        ax.scatter(df.loc[ beat, "carry_diff_ann"], df.loc[ beat, "fx_change_ann"],
                   c="#34D399", alpha=0.5, s=12, label="Round-trip won")

        if not eq_mode:
            rng = np.array([df["carry_diff_ann"].min(), df["carry_diff_ann"].max()])
            ax.plot(rng, -rng, color="#FBBF24", lw=1.2, ls="--", alpha=0.8, label="CIP theory")
        ax.axhline(0, color="#4b5563", lw=0.6)
        ax.axvline(0, color="#4b5563", lw=0.6)

        ax.set_title(f"CHF/{ccy}", color=CURRENCY_COLORS.get(ccy, "#e6edf3"),
                     fontsize=12, fontweight="bold", pad=6)
        xl = (
            "Local equity gap: foreign − CHF (ann. %)"
            if eq_mode else
            "Rate diff: foreign − CHF (ann. %)"
        )
        ax.set_xlabel(xl, color="#8b949e", fontsize=8)
        ax.set_ylabel("FX change, ann. %\n(+ve = CHF weakened)", color="#8b949e", fontsize=8)
        ax.tick_params(colors="#8b949e", labelsize=8)

        # Win rate annotation
        wr = beat.mean() * 100
        ax.text(0.97, 0.04, f"Round-trip wins: {wr:.0f}%",
                transform=ax.transAxes, ha="right", va="bottom",
                color="#e6edf3", fontsize=8,
                bbox=dict(facecolor="#21262d", edgecolor="none", alpha=0.8, pad=3))

        if i == 0:
            ax.legend(fontsize=7, facecolor="#21262d", edgecolor="#30363d",
                      labelcolor="#e6edf3", markerscale=1.3)

    # hide unused axes
    for j in range(i + 1, len(axes1)):
        axes1[j].set_visible(False)

    fig1.tight_layout()

    ts2_sub = (
        f"Round-trip minus CHF equity benchmark — {title_suffix}\n"
        "Green = foreign round-trip won  |  Red = stay in Switzerland won  |  Yahoo index tickers in titles"
        if eq_mode else
        f"Round-trip minus CHF stay (bars) — {title_suffix}\n"
        "Green bars = round-trip won  |  Red bars = CHF stay won  |  Source labels show OECD/ECB series used"
    )

    # ── Figure 2: Bars (diff) + dual yield lines ──────────────────────────────
    fig2, axes2 = plt.subplots(nrows, ncols, figsize=(14, nrows * 3.8), **fig_style,
                                sharex=False)
    fig2.suptitle(ts2_sub, fontsize=12, color="#e6edf3", y=1.01, fontweight="bold")
    axes2 = axes2.flatten()

    for i, ccy in enumerate(ccys):
        df    = all_results[ccy]
        cdata = raw_data.get(ccy, {})
        ax    = axes2[i]
        ax.set_facecolor("#161b22")
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")

        color = CURRENCY_COLORS.get(ccy, "#60a5fa")

        # ── Left axis: difference bars ────────────────────────────────────────
        pos = df["diff_ann"].clip(lower=0)
        neg = df["diff_ann"].clip(upper=0)
        ax.bar(df.index, pos, color="#34D399", alpha=0.6, width=25, label="Round-trip wins")
        bar_stay = "CHF bench wins" if eq_mode else "CHF stay wins"
        ax.bar(df.index, neg, color="#F87171", alpha=0.6, width=25, label=bar_stay)
        ax.plot(df.index, df["diff_ann"].rolling(12).mean(),
                color=color, lw=1.5, label="12M mean diff")
        ax.axhline(0, color="#4b5563", lw=0.8)
        ax.set_ylabel("Return diff (ann. %)", color="#8b949e", fontsize=8)
        ax.tick_params(axis="y", colors="#8b949e", labelsize=8)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))

        # ── Title with source label ───────────────────────────────────────────
        if eq_mode:
            fk = cdata.get("ticker", "?")
            ck = EQUITY_INDEX_TICKERS.get("CHF", "^SSMI")
            src_label = f"{ccy}: Yahoo {fk}  |  CHF bench: Yahoo {ck}"
        else:
            rate_name = cdata.get("rate", pd.Series(name="?")).name or "?"
            chf_name = chf_yield.name or "?"

            def short(n):
                if n.startswith("OECD_"):
                    parts = n.split("_", 2)
                    return f"OECD {parts[1]}/{parts[2]}" if len(parts) == 3 else n
                return f"FRED/{n}"

            src_label = f"{ccy}: {short(rate_name)}  |  CHF: {short(chf_name)}"

        ax.set_title(f"CHF/{ccy}", color=color, fontsize=12, fontweight="bold", pad=14)
        ax.text(0.5, 1.01, src_label, transform=ax.transAxes,
                ha="center", va="bottom", fontsize=7, color="#6b7280",
                style="italic")

        # ── Stats box ────────────────────────────────────────────────────────
        mean_d = df["diff_ann"].mean()
        std_d  = df["diff_ann"].std()
        ax.text(0.02, 0.97,
                f"Mean diff: {mean_d:+.1f}%   Std: {std_d:.1f}%",
                transform=ax.transAxes, ha="left", va="top",
                color="#e6edf3", fontsize=7,
                bbox=dict(facecolor="#21262d", edgecolor="none", alpha=0.8, pad=3))

        # ── Legend ───────────────────────────────────────────────────────────
        if i == 0:
            ax.legend(fontsize=7, facecolor="#21262d", edgecolor="#30363d",
                      labelcolor="#e6edf3", loc="upper right")

    for j in range(i + 1, len(axes2)):
        axes2[j].set_visible(False)

    fig2.tight_layout()

    # ── Figure 3: Summary violin/box per currency ─────────────────────────────
    fig3, ax3 = plt.subplots(figsize=(14, 5), **fig_style)
    ax3.set_facecolor("#161b22")
    for spine in ax3.spines.values():
        spine.set_edgecolor("#30363d")

    positions = np.arange(n)
    for i, ccy in enumerate(ccys):
        df = all_results[ccy]
        d  = df["diff_ann"].dropna()
        color = CURRENCY_COLORS.get(ccy, "#60a5fa")

        vp = ax3.violinplot(d, positions=[i], widths=0.6, showmedians=True,
                            showextrema=False)
        for pc in vp["bodies"]:
            pc.set_facecolor(color)
            pc.set_alpha(0.5)
        vp["cmedians"].set_color(color)
        vp["cmedians"].set_linewidth(2)

        # mean dot
        ax3.scatter([i], [d.mean()], color=color, zorder=5, s=50)

    ax3.axhline(0, color="#6b7280", lw=1, ls="--")
    ax3.set_xticks(positions)
    ax3.set_xticklabels([f"CHF/{c}" for c in ccys], color="#e6edf3", fontsize=10)
    ax3.set_ylabel("Round-trip − CHF stay (ann. %)", color="#8b949e")
    dist_title = (
        "Distribution of per-period equity round-trip edge vs CHF benchmark\n"
        "Median line + mean dot. (Not a pure CIP arbitrage — equity risk dominates.)"
        if eq_mode else
        "Distribution of per-period CIP deviation by currency\n"
        "Median line + mean dot shown. Spread = unexploited arbitrage in practice."
    )
    ax3.set_title(dist_title, color="#e6edf3", fontsize=12)
    ax3.tick_params(axis="y", colors="#8b949e")
    ax3.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))

    fig3.tight_layout()

    plt.show()
    print("\nDone. Three figures shown.")


# ── Summary table ─────────────────────────────────────────────────────────────

def print_summary(all_results: dict, investment_mode: str = "bonds"):
    rows = []
    for ccy, df in all_results.items():
        d = df["diff_ann"].dropna()
        rows.append({
            "Currency":       f"CHF/{ccy}",
            "N periods":      len(d),
            "Mean diff (%)":  round(d.mean(), 2),
            "Std (%)":        round(d.std(), 2),
            "Round-trip wins":f"{(d > 0).mean()*100:.0f}%",
            "Min (%)":        round(d.min(), 1),
            "Max (%)":        round(d.max(), 1),
        })
    summary = pd.DataFrame(rows).set_index("Currency")
    head = (
        "Equity round-trip vs CHF benchmark (annualised %)"
        if investment_mode == "equities" else
        "CIP deviation summary (annualised %)"
    )
    print(f"\n── {head} ──────────────────────────")
    print(summary.to_string())
    print()


def plot_holding_period_sweep(rows: list[tuple[str, dict]], ccy: str):
    """
    Show how the CIP deviation distribution changes with holding period,
    for multiple bond durations. Each entry in `rows` is (row_label, sweep_dict)
    where sweep_dict maps holding-period label → DataFrame.
    Plots as a grid: rows = bond durations, columns = holding periods.
    """
    n_cols = max(len(sweep) for _, sweep in rows)
    n_rows = len(rows)
    plt.style.use("dark_background")
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(3.5 * n_cols, 4 * n_rows),
                             facecolor="#0d1117", sharey=False, squeeze=False)
    fig.suptitle(
        f"CHF/{ccy}  —  round-trip vs CHF-stay distribution\n"
        "Rows: bond duration   |   Columns: holding period",
        color="#e6edf3", fontsize=12, fontweight="bold"
    )

    for r, (row_label, sweep) in enumerate(rows):
        for c, (label, df) in enumerate(sweep.items()):
            ax = axes[r][c]
            ax.set_facecolor("#161b22")
            for spine in ax.spines.values():
                spine.set_edgecolor("#30363d")

            d = df["diff_ann"].dropna()
            ax.hist(d, bins=30, color="#4FC3F7", alpha=0.7, edgecolor="#1a3a4a")
            ax.axvline(0,        color="#F87171", lw=1.5, ls="--", label="Break-even")
            ax.axvline(d.mean(), color="#FBBF24", lw=1.5, ls="-",  label=f"Mean {d.mean():+.1f}%")
            ax.set_title(f"{row_label}  ·  {label}", color="#e6edf3", fontsize=10)
            ax.set_xlabel("Ann. % outperformance", color="#8b949e", fontsize=8)
            ax.tick_params(colors="#8b949e", labelsize=8)
            ax.legend(fontsize=7, facecolor="#21262d", edgecolor="#30363d", labelcolor="#e6edf3")

            wr = (d > 0).mean() * 100
            ax.text(0.97, 0.96, f"Win rate: {wr:.0f}%\nStd: {d.std():.1f}%",
                    transform=ax.transAxes, ha="right", va="top", color="#e6edf3", fontsize=8,
                    bbox=dict(facecolor="#21262d", edgecolor="none", alpha=0.8, pad=3))

        # hide any unused columns in this row
        for c in range(len(sweep), n_cols):
            axes[r][c].set_visible(False)

    fig.tight_layout()
    plt.show()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="CIP-style analysis: OECD bond yields or broad equity indices + ECB FX."
    )
    g = ap.add_mutually_exclusive_group()
    g.add_argument(
        "--equities",
        action="store_true",
        help="Invest in each country's broad equity index (Yahoo Finance) instead of government bonds.",
    )
    g.add_argument(
        "--bonds",
        action="store_true",
        help="Use OECD bond yields (default when INVESTMENT_MODE is bonds and no flag is passed).",
    )
    ap.add_argument(
        "--start-year",
        type=int,
        default=START_YEAR,
        metavar="Y",
        help=(
            "First calendar year in the sample (January). Currencies without aligned CHF + "
            "foreign + FX data through that month are excluded so comparisons use the same "
            f"period. Default: {START_YEAR}."
        ),
    )
    args = ap.parse_args()

    if args.equities:
        mode = "equities"
    elif args.bonds:
        mode = "bonds"
    else:
        mode = INVESTMENT_MODE

    print(f"\nSettings:")
    print(f"  Investment mode: {mode}")
    print(f"  Holding period:  {HOLDING_PERIOD}")
    print(f"  Sample from:     January {args.start_year} onward (aligned across currencies)\n")

    all_results = {}
    chf_benchmark = None
    raw_data = {}

    if mode == "equities":
        print(f"  Equity indices (Yahoo): CHF {EQUITY_INDEX_TICKERS['CHF']}, etc.\n")
        fx_only = load_fx_only()
        print("Fetching Swiss benchmark index...")
        chf_eq = fetch_equity_monthly_yahoo(EQUITY_INDEX_TICKERS["CHF"])
        chf_eq.name = f"Yahoo_{EQUITY_INDEX_TICKERS['CHF']}"
        chf_benchmark = chf_eq

        for ccy in list(fx_only.keys()):
            tick = EQUITY_INDEX_TICKERS.get(ccy)
            if not tick:
                continue
            print(f"Fetching equity index for {ccy} ({tick})...")
            try:
                eq = fetch_equity_monthly_yahoo(tick)
                eq.name = f"Yahoo_{tick}"
                raw_data[ccy] = {
                    "fx": fx_only[ccy]["fx"],
                    "equity": eq,
                    "ticker": tick,
                }
            except Exception as e:
                print(f"  Skipped {ccy}: {e}")

        print(f"Applying start year {args.start_year} (drop currencies without history to Jan {args.start_year})...")
        chf_eq, raw_data = filter_currencies_by_start_year(
            chf_eq, raw_data, start_year=args.start_year, equities=True
        )

        for ccy, ccy_data in raw_data.items():
            print(f"Computing equity returns for CHF/{ccy}...")
            try:
                df = compute_per_period_equity_returns(
                    chf_eq,
                    ccy_data,
                    holding_period=HOLDING_PERIOD,
                    ccy=ccy,
                )
                if len(df) > 12:
                    all_results[ccy] = df
            except Exception as e:
                print(f"  Skipped {ccy}: {e}")

        title_suffix = (
            f"Equities (Yahoo)  |  Holding: {HOLDING_PERIOD}  |  ECB FX  |  from {args.start_year}"
        )

    else:
        mat_label = select_maturity_label(BOND_DURATION)
        print(f"  Bond duration:   {BOND_DURATION}  →  maturity series: {mat_label}")
        print(f"  Duration formula: exact par-bond (computed per period from entry yield)\n")

        chf_yield, raw_data = load_all_data(mat_label)
        print(f"Applying start year {args.start_year} (drop currencies without history to Jan {args.start_year})...")
        chf_yield, raw_data = filter_currencies_by_start_year(
            chf_yield, raw_data, start_year=args.start_year, equities=False
        )
        chf_benchmark = chf_yield

        for ccy, ccy_data in raw_data.items():
            print(f"Computing returns for CHF/{ccy}...")
            try:
                df = compute_per_period_returns(
                    chf_yield,
                    ccy_data,
                    holding_period=HOLDING_PERIOD,
                    bond_duration=BOND_DURATION,
                    ccy=ccy,
                )
                if len(df) > 12:
                    all_results[ccy] = df
            except Exception as e:
                print(f"  Skipped {ccy}: {e}")

        title_suffix = (
            f"Bond duration: {BOND_DURATION}  |  "
            f"Holding: {HOLDING_PERIOD}  |  "
            f"Duration: exact par-bond formula  |  from {args.start_year}"
        )

    print_summary(all_results, investment_mode=mode)
    plot_all(
        all_results,
        raw_data=raw_data,
        chf_yield=chf_benchmark,
        title_suffix=title_suffix,
        investment_mode=mode,
    )

    if mode == "bonds":
        mat_label = select_maturity_label(BOND_DURATION)
        SWEEP_DURATIONS = [
            (Duration(months=3),   "3M"),
            (Duration(months=120), "10Y"),
        ]
        SWEEP_HOLDS = [1, 3, 6, 12]

        sweep_rows = []
        for bond_dur, dur_label in SWEEP_DURATIONS:
            mat = select_maturity_label(bond_dur)
            print(f"\nRunning holding-period sweep: {dur_label} bond (1M, 3M, 6M, 12M holds)...")

            if mat != mat_label:
                try:
                    chf_sweep, sweep_raw = load_all_data(mat)
                except Exception as e:
                    print(f"  Could not load {mat} data: {e}")
                    continue
            else:
                chf_sweep = chf_benchmark
                sweep_raw = raw_data

            chf_sweep, sweep_raw = filter_currencies_by_start_year(
                chf_sweep, sweep_raw, start_year=args.start_year, equities=False
            )

            if "USD" not in sweep_raw:
                print(f"  USD not available for {mat}, skipping.")
                continue

            sweep = {}
            for h in SWEEP_HOLDS:
                try:
                    df = compute_per_period_returns(
                        chf_sweep,
                        sweep_raw["USD"],
                        holding_period=Duration(months=h),
                        bond_duration=bond_dur,
                    )
                    sweep[f"{h}M hold"] = df
                except Exception as e:
                    print(f"  {h}M failed: {e}")

            if sweep:
                sweep_rows.append((f"{dur_label} bond", sweep))

        if sweep_rows:
            plot_holding_period_sweep(sweep_rows, ccy="USD")

    try:
        input("\nPress Enter to exit...")
    except (KeyboardInterrupt, EOFError):
        pass
