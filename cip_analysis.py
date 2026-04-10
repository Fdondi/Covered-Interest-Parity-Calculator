"""
Interest Rate Parity — Bond Duration & Holding Period Analysis
==============================================================

Generalization of the CIP round-trip trade to arbitrary bond durations.

For each rolling window of HOLDING_MONTHS, computes:
  - Return from holding a CHF bond of BOND_DURATION_YEARS
  - Return from: convert CHF→FX, hold foreign bond of same duration,
                 convert back to CHF after HOLDING_MONTHS
  - The difference (positive = foreign round-trip beat CHF)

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
from dataclasses import dataclass
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec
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

MODIFIED_DURATION_OVERRIDE = None    # Set to a float (e.g. 8.5) to override the automatic
                                     # effective duration computed by Duration.modified_duration().
                                     # None = use the built-in bill/coupon-bond rules.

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

def plot_all(all_results: dict, raw_data: dict, chf_yield: pd.Series, title_suffix: str = ""):
    """
    Two figures:
      1. Grid of scatter plots: one per currency.
         x-axis = rate differential (foreign − CHF, annualised %)
         y-axis = FX change (annualised %) for that period
         The CIP theory line: FX change should ≈ −rate differential

      2. Grid of time-series: diff (round-trip − CHF) per period, in annualised %.
         Positive = round-trip won, negative = CHF stay won.
    """
    ccys = list(all_results.keys())
    n = len(ccys)
    ncols = 2
    nrows = (n + ncols - 1) // ncols

    plt.style.use("dark_background")
    fig_style = dict(facecolor="#0d1117", edgecolor="none")

    # ── Figure 1: Scatter (rate diff vs FX change) ────────────────────────────
    fig1, axes1 = plt.subplots(nrows, ncols, figsize=(14, nrows * 3.5), **fig_style)
    fig1.suptitle(
        f"Rate Differential vs FX Change — {title_suffix}\n"
        "CIP theory: dots should lie on the dashed diagonal (FX exactly offsets yield advantage)",
        fontsize=13, color="#e6edf3", y=1.01, fontweight="bold"
    )
    axes1 = axes1.flatten()

    for i, ccy in enumerate(ccys):
        df = all_results[ccy]
        ax = axes1[i]
        ax.set_facecolor("#161b22")
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")

        beat = df["diff_ann"] > 0
        ax.scatter(df.loc[~beat, "carry_diff_ann"], df.loc[~beat, "fx_change_ann"],
                   c="#F87171", alpha=0.5, s=12, label="CHF stay won")
        ax.scatter(df.loc[ beat, "carry_diff_ann"], df.loc[ beat, "fx_change_ann"],
                   c="#34D399", alpha=0.5, s=12, label="Round-trip won")

        # CIP theory line: FX_change = −rate_diff (in same units)
        rng = np.array([df["carry_diff_ann"].min(), df["carry_diff_ann"].max()])
        ax.plot(rng, -rng, color="#FBBF24", lw=1.2, ls="--", alpha=0.8, label="CIP theory")
        ax.axhline(0, color="#4b5563", lw=0.6)
        ax.axvline(0, color="#4b5563", lw=0.6)

        ax.set_title(f"CHF/{ccy}", color=CURRENCY_COLORS.get(ccy, "#e6edf3"),
                     fontsize=12, fontweight="bold", pad=6)
        ax.set_xlabel("Rate diff: foreign − CHF (ann. %)", color="#8b949e", fontsize=8)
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

    # ── Figure 2: Bars (diff) + dual yield lines ──────────────────────────────
    fig2, axes2 = plt.subplots(nrows, ncols, figsize=(14, nrows * 3.8), **fig_style,
                                sharex=False)
    fig2.suptitle(
        f"Round-trip minus CHF Stay (bars, left axis) with raw yields (lines, right axis) — {title_suffix}\n"
        "Green bars = round-trip won  |  Red bars = CHF stay won  |  Source labels show actual data used",
        fontsize=12, color="#e6edf3", y=1.01, fontweight="bold"
    )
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
        ax.bar(df.index, neg, color="#F87171", alpha=0.6, width=25, label="CHF stay wins")
        ax.plot(df.index, df["diff_ann"].rolling(12).mean(),
                color=color, lw=1.5, label="12M mean diff")
        ax.axhline(0, color="#4b5563", lw=0.8)
        ax.set_ylabel("Return diff (ann. %)", color="#8b949e", fontsize=8)
        ax.tick_params(axis="y", colors="#8b949e", labelsize=8)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))

        # ── Title with source label ───────────────────────────────────────────
        rate_name = cdata.get("rate", pd.Series(name="?")).name or "?"
        chf_name  = chf_yield.name or "?"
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
    ax3.set_title(
        "Distribution of per-period CIP deviation by currency\n"
        "Median line + mean dot shown. Spread = unexploited arbitrage in practice.",
        color="#e6edf3", fontsize=12
    )
    ax3.tick_params(axis="y", colors="#8b949e")
    ax3.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))

    fig3.tight_layout()

    plt.show()
    print("\nDone. Three figures shown.")


# ── Summary table ─────────────────────────────────────────────────────────────

def print_summary(all_results: dict):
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
    print("\n── CIP Deviation Summary (annualised %) ──────────────────────────")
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
    mat_label = select_maturity_label(BOND_DURATION)

    print(f"\nSettings:")
    print(f"  Bond duration:   {BOND_DURATION}  →  maturity series: {mat_label}")
    print(f"  Duration formula: exact par-bond (computed per period from entry yield)")
    print(f"  Holding period:  {HOLDING_PERIOD}\n")

    # 1. Fetch
    chf_yield, raw_data = load_all_data(mat_label)

    # 2. Compute per-period returns for each currency
    all_results = {}
    for ccy, ccy_data in raw_data.items():
        print(f"Computing returns for CHF/{ccy}...")
        try:
            df = compute_per_period_returns(
                chf_yield, ccy_data,
                holding_period=HOLDING_PERIOD,
                bond_duration=BOND_DURATION,
                ccy=ccy,
            )
            if len(df) > 12:
                all_results[ccy] = df
        except Exception as e:
            print(f"  Skipped {ccy}: {e}")

    # 3. Summary table
    print_summary(all_results)

    # 4. Main cross-currency plots
    title_suffix = (
        f"Bond duration: {BOND_DURATION}  |  "
        f"Holding: {HOLDING_PERIOD}  |  "
        f"Duration: exact par-bond formula"
    )
    plot_all(all_results, raw_data=raw_data, chf_yield=chf_yield, title_suffix=title_suffix)

    # 5. Sweep holding periods for both 3M and 10Y bonds (USD as representative currency)
    SWEEP_DURATIONS = [
        (Duration(months=3),   "3M"),
        (Duration(months=120), "10Y"),
    ]
    SWEEP_HOLDS = [1, 3, 6, 12]

    sweep_rows = []
    for bond_dur, dur_label in SWEEP_DURATIONS:
        mat = select_maturity_label(bond_dur)
        print(f"\nRunning holding-period sweep: {dur_label} bond (1M, 3M, 6M, 12M holds)...")

        # Load yield data for this maturity if different from the main run
        if mat != mat_label:
            try:
                _, sweep_raw = load_all_data(mat)
            except Exception as e:
                print(f"  Could not load {mat} data: {e}")
                continue
        else:
            sweep_raw = raw_data

        if "USD" not in sweep_raw:
            print(f"  USD not available for {mat}, skipping.")
            continue

        sweep = {}
        for h in SWEEP_HOLDS:
            try:
                df = compute_per_period_returns(
                    chf_yield, sweep_raw["USD"],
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
