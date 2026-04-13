# CIP Analysis — Covered Interest Parity across CHF Bond Pairs

Tests whether the **Covered Interest Parity** condition holds in practice for Swiss franc investors.

For every rolling holding window, the script asks:

> Does converting CHF → foreign currency, holding a foreign bond, then converting back beat simply holding a Swiss bond of the same maturity?

Under perfect CIP, the answer is always "no difference". The analysis shows how often, by how much, and in which regimes it does or doesn't hold.

---

## What it does

For each month *t* and each currency pair CHF/X, it computes:

| Strategy | Description |
|---|---|
| **CHF bond** | Buy a CHF bond at *t*, hold for `HOLDING_PERIOD`, earn carry ± price change |
| **Round-trip** | Convert CHF → X at *t*, hold a foreign bond, convert back at *t + h* |
| **Difference** | Round-trip return − CHF return (positive = going abroad won) |

The bond return model is:

```
period_return ≈ yield_t0 × (h/12)  −  effective_duration × Δyield
                └─── carry ───────┘   └──────── price change ────────┘
```

For T-bills held to maturity (`BOND_DURATION == HOLDING_PERIOD`) the price change term is exactly zero — you hold to maturity and get face value back.

---

## Data sources

No API key required.

| Data | Source |
|---|---|
| Interest rates (3M, 10Y) | [OECD SDMX API](https://sdmx.oecd.org/public/rest/) |
| FX rates | [ECB SDMX API](https://data-api.ecb.europa.eu/) |
| Equity indices (optional) | [Yahoo Finance](https://finance.yahoo.com/) via `yfinance` — see `EQUITY_INDEX_TICKERS` in `cip_analysis.py` (e.g. S&P 500 `^GSPC`, Swiss `^SSMI`). Indices are **price levels** (dividends not reinvested), unlike a total-return benchmark. |

FX rates are all constructed as **CHF per 1 unit of foreign currency** via:

```
CHF/X  =  EUR/CHF  ÷  EUR/X
```

Fetched data is cached to `./cip_cache/` as CSV. Delete any file to force a fresh fetch.

---

## Currencies

USD, EUR, GBP, JPY, CAD, AUD, NZD, SEK, NOK, DKK

EUR yield uses German Bunds as the risk-free benchmark.

---

## Setup

Use the **`interest_rates`** conda environment (recommended on this machine):

```bash
conda activate interest_rates
pip install -r requirements.txt
python cip_analysis.py
```

**Equity mode** (broad local stock index per country, 3‑month holding vs Swiss benchmark index; Yahoo Finance via `yfinance`):

```bash
python cip_analysis.py --equities
```

Bond mode (default): `python cip_analysis.py` or `python cip_analysis.py --bonds`. You can also set `INVESTMENT_MODE = "equities"` at the top of `cip_analysis.py` and run without flags.

---

## Configuration

All parameters are at the top of `cip_analysis.py`:

```python
BOND_DURATION  = Duration(months=3)   # Maturity of the bond held
HOLDING_PERIOD = Duration(months=3)   # How long the position is held

MODIFIED_DURATION_OVERRIDE = None     # Override effective duration (e.g. 8.5 for a 10Y coupon bond)
```

`Duration` stores months as a whole integer — no floating-point comparison issues.

| `BOND_DURATION` | `HOLDING_PERIOD` | Behaviour |
|---|---|---|
| `Duration(months=3)` | `Duration(months=3)` | 3M T-bill held to maturity — pure carry, no price risk |
| `Duration(months=120)` | `Duration(months=3)` | 10Y bond held 3M — mark-to-market, price changes matter |
| `Duration(months=120)` | `Duration(months=12)` | 10Y bond held 1Y |

---

## Output

**Chart 1 — Scatter: rate differential vs FX change**
One panel per currency. Each dot is a holding period. Green = round-trip won, red = CHF stayed better. The dashed line is the CIP prediction.

**Chart 2 — Time series: return differential**
Green/red bars show the per-period edge. The solid line is the rolling 12-month mean.

**Chart 3 — Distribution: annualised outperformance**
Histogram of the round-trip edge across all periods, with win rate and mean.

**Audit CSV**
One file per currency saved to `./cip_cache/audit_{CCY}.csv` — every intermediate calculation for full transparency.

---

## Bond return model

```
carry       = yield_t0 / 100 × h / 12
price_chg   = −effective_duration × Δyield / 100   (0 if held to maturity)
ret_bond    = carry + price_chg

ret_roundtrip = (1 + ret_foreign_bond) × (1 + fx_change) − 1
diff          = ret_roundtrip − ret_chf
```

All returns are converted to annualised % for display.

---

## Limitations

- **Equity mode** — uses headline national indices as a rough “S&P 500–style” proxy; not total return; Yahoo symbols can change (see code comments for SEK/NOK).
- **No transaction costs** — bid/ask spreads, hedging costs, and taxes are not modelled.
- **No rolling** — holding longer than bond maturity is not supported.
- **Coupon bonds** — effective duration uses a rough `maturity × 0.85` approximation. Override with `MODIFIED_DURATION_OVERRIDE` for precision.
- **EUR yield** — proxied by German Bunds, not a euro-area composite.
