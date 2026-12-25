#!/usr/bin/env python3
"""Reproducible build of the normalized Bitcoin LR band (log regression channel).

This is a standalone port of a PHP implementation (``buildCalibration()``).
It uses the same constants, the same order of operations and the same libm
``log``, so on the same input data it gives the same numbers, bit for bit.

Pipeline
--------
1. Daily BTC ``PriceUSD`` from the CoinMetrics community API, starting
   2011-06-27 (rows without a positive price are dropped).
2. Two base log-curves, with ``d`` = days since 2012-01-01::

       top(d)    = ln(10) * (2.900 * ln(d + 1400) - 19.463)
       bottom(d) = ln(10) * (2.788 * ln(d + 1200) - 19.463)

3. Cycle highs and lows are found with an alternating 730-day window search
   on the raw price. The last 180 rows and all rows on or after 2023-07-01
   are not marked. Two manual overrides apply: 2021-11-08 is not a high, and
   2021-04-14 is a high.
4. Overshoot = ln(price) - top at the highs (the first high is scaled by
   0.6). Undershoot = ln(price) - bottom at the lows. Each is fitted with
   OLS against the row number.
5. high_model = top + overshoot fit, low_model = bottom + undershoot fit.
   index = clamp((ln(price) - low_model) / (high_model - low_model), 0, 1).

Reproducibility
---------------
The first run with ``--end-date`` downloads the raw API rows into a snapshot
JSON. Every later run reads that snapshot instead of the network. The output
``coefficients.json`` records the snapshot's SHA-256, the parameters and the
Python version. The script uses only the standard library.

Usage::

    # Reproduce the published results from the bundled snapshot
    python3 lr_band.py --snapshot data/raw_coinmetrics.json --out results

    # Build a new snapshot up to another date
    python3 lr_band.py --end-date 2027-01-31 --out results_2027-01
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import platform
import sys
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger("lr_band")

COINMETRICS_API = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
LN10 = math.log(10.0)


@dataclass(frozen=True)
class BandConfig:
    """All model constants; the defaults equal the PHP implementation."""

    begin_date: str = "2012-01-01"
    data_start_date: str = "2011-06-27"
    stabilize_date: str = "2023-07-01"
    top_a: float = 2.900
    top_shift: float = 1400.0
    bottom_a: float = 2.788
    bottom_shift: float = 1200.0
    curve_c: float = 19.463
    window_size: int = 730
    ignore_last_rows: int = 180
    begin_with_high: bool = False
    first_high_scale: float = 0.6
    force_not_high: Tuple[str, ...] = ("2021-11-08",)
    force_high: Tuple[str, ...] = ("2021-04-14",)


@dataclass(frozen=True)
class LinregCoef:
    slope: float
    intercept: float


@dataclass
class BandResult:
    dates: List[str]
    prices: List[float]
    price_logs: List[float]
    top_base: List[float]
    bottom_base: List[float]
    high_model: List[float]
    low_model: List[float]
    index: List[float]
    high_marks: List[bool]
    low_marks: List[bool]
    overshoot: LinregCoef
    undershoot: LinregCoef
    meta: Dict[str, object] = field(default_factory=dict)


# ─── Data ────────────────────────────────────────────────────────────────────

def fetch_coinmetrics(end_date: str, timeout: int = 60) -> List[dict]:
    """Download daily BlkCnt, IssTotNtv and PriceUSD rows up to end_date."""
    params = {
        "assets": "btc",
        "metrics": "BlkCnt,IssTotNtv,PriceUSD",
        "frequency": "1d",
        "start_time": "2009-01-03",
        "end_time": end_date,
        "paging_from": "start",
        "page_size": 10000,
        "sort": "time",
    }
    url: Optional[str] = f"{COINMETRICS_API}?{urllib.parse.urlencode(params)}"
    rows: List[dict] = []
    while url:
        req = urllib.request.Request(url, headers={"User-Agent": "lr-band/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        if "data" not in payload:
            raise ValueError("Unexpected CoinMetrics response format")
        rows.extend(payload["data"])
        url = payload.get("next_page_url")
    logger.info("Fetched %d raw rows up to %s", len(rows), end_date)
    return rows


def load_or_fetch(snapshot: Path, end_date: Optional[str]) -> Tuple[List[dict], str]:
    """Return the raw rows and the SHA-256 of the snapshot file."""
    if not snapshot.exists():
        if not end_date:
            raise SystemExit(f"Snapshot {snapshot} not found; pass --end-date to download it.")
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        rows = fetch_coinmetrics(end_date)
        snapshot.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
        logger.info("Wrote snapshot %s", snapshot)
    raw = snapshot.read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def process_rows(raw: Sequence[dict], cfg: BandConfig) -> Tuple[List[str], List[float]]:
    """Keep rows from data_start_date onward that have a positive price."""
    dates: List[str] = []
    prices: List[float] = []
    for row in raw:
        d = row["time"][:10]
        if row.get("PriceUSD") is None:
            continue
        price = float(row["PriceUSD"])
        if price <= 0 or d < cfg.data_start_date:
            continue
        dates.append(d)
        prices.append(price)
    return dates, prices


# ─── Model ───────────────────────────────────────────────────────────────────

def days_since(d: str, begin: str) -> float:
    """Whole days between two ISO dates (no time-zone or DST effects)."""
    return float(date.fromisoformat(d).toordinal() - date.fromisoformat(begin).toordinal())


def base_logs(days: float, cfg: BandConfig) -> Tuple[float, float]:
    """Top and bottom base curves in natural-log price space."""
    top = LN10 * (cfg.top_a * math.log(days + cfg.top_shift) - cfg.curve_c)
    bottom = LN10 * (cfg.bottom_a * math.log(days + cfg.bottom_shift) - cfg.curve_c)
    return top, bottom


def linreg(x: Sequence[float], y: Sequence[float]) -> LinregCoef:
    """Ordinary least squares y = intercept + slope * x (same sum order as PHP)."""
    n = len(x)
    if n == 0:
        return LinregCoef(0.0, 0.0)
    x_mean = sum(x) / n
    y_mean = sum(y) / n
    num = 0.0
    den = 0.0
    for xi, yi in zip(x, y):
        xc = xi - x_mean
        num += xc * (yi - y_mean)
        den += xc * xc
    slope = num / den if den != 0 else 0.0
    return LinregCoef(slope=slope, intercept=y_mean - slope * x_mean)


def mark_highs_lows(values: Sequence[float], dates: Sequence[str],
                    cfg: BandConfig) -> Tuple[List[bool], List[bool]]:
    """Alternating windowed search for cycle highs and lows.

    From the cursor, take the next window_size + 1 rows and find the first
    maximum (or minimum). If it is at the cursor, mark it and switch between
    searching for highs and lows; otherwise move the cursor to it.
    """
    n = len(values)
    highs = [False] * n
    lows = [False] * n
    search_high = cfg.begin_with_high
    cur = 0
    while True:
        end = min(cur + cfg.window_size, n - 1)
        window = list(values[cur:end + 1])
        if len(window) <= 1:
            break
        ext = max(window) if search_high else min(window)
        w_idx = cur + window.index(ext)
        if w_idx == cur:
            (highs if search_high else lows)[w_idx] = True
            search_high = not search_high
            w_idx += 1
        cur = w_idx

    for i in range(max(0, n - cfg.ignore_last_rows), n):
        highs[i] = lows[i] = False
    for i, d in enumerate(dates):
        if d >= cfg.stabilize_date:
            highs[i] = lows[i] = False
    for i, d in enumerate(dates):
        if d in cfg.force_not_high:
            highs[i] = False
        if d in cfg.force_high:
            highs[i] = True
    return highs, lows


def normalize(price_log: float, high: float, low: float) -> float:
    """Position of the log price between the bands, clamped to [0, 1]."""
    rng = high - low
    idx = (price_log - low) / rng if rng != 0 else 0.0
    return max(0.0, min(1.0, idx))


def build_band(dates: List[str], prices: List[float], cfg: BandConfig) -> BandResult:
    """Fit the overshoot/undershoot corrections and compute the normalized band."""
    n = len(dates)
    p_logs = [math.log(p) for p in prices]
    days = [days_since(d, cfg.begin_date) for d in dates]
    bases = [base_logs(d, cfg) for d in days]
    top = [b[0] for b in bases]
    bottom = [b[1] for b in bases]

    highs, lows = mark_highs_lows(prices, dates, cfg)
    high_idx = [i for i in range(n) if highs[i] and days[i] >= 0]
    low_idx = [i for i in range(n) if lows[i] and days[i] >= 0]

    high_y = [p_logs[i] - top[i] for i in high_idx]
    if high_y:
        high_y[0] *= cfg.first_high_scale
    low_y = [p_logs[i] - bottom[i] for i in low_idx]

    over = linreg([float(i) for i in high_idx], high_y)
    under = linreg([float(i) for i in low_idx], low_y)

    high_model = [top[i] + (over.intercept + over.slope * i) for i in range(n)]
    low_model = [bottom[i] + (under.intercept + under.slope * i) for i in range(n)]
    index = [normalize(p_logs[i], high_model[i], low_model[i]) for i in range(n)]

    return BandResult(
        dates=dates, prices=prices, price_logs=p_logs, top_base=top, bottom_base=bottom,
        high_model=high_model, low_model=low_model, index=index,
        high_marks=highs, low_marks=lows, overshoot=over, undershoot=under,
        meta={"high_dates": [dates[i] for i in high_idx],
              "low_dates": [dates[i] for i in low_idx]},
    )


def index_for_date(res: BandResult, d: str, price: float, cfg: BandConfig) -> Dict[str, float]:
    """Index for a date after the calibration data (same as computeIndexForDate)."""
    row_nr = len(res.dates) + int(days_since(d, res.dates[-1])) - 1
    top, bottom = base_logs(days_since(d, cfg.begin_date), cfg)
    high = top + res.overshoot.intercept + res.overshoot.slope * row_nr
    low = bottom + res.undershoot.intercept + res.undershoot.slope * row_nr
    p_log = math.log(price)
    return {"row_nr": row_nr, "price_log": p_log, "high_model": high,
            "low_model": low, "index": normalize(p_log, high, low)}


# ─── Output ──────────────────────────────────────────────────────────────────

def write_outputs(res: BandResult, out: Path, cfg: BandConfig, snapshot_sha: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "lr_band.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["date", "price", "price_log", "top_base", "bottom_base",
                    "high_model", "low_model", "index", "high_mark", "low_mark",
                    "price_high_band", "price_low_band"])
        for i, d in enumerate(res.dates):
            w.writerow([d, repr(res.prices[i]), repr(res.price_logs[i]),
                        repr(res.top_base[i]), repr(res.bottom_base[i]),
                        repr(res.high_model[i]), repr(res.low_model[i]), repr(res.index[i]),
                        int(res.high_marks[i]), int(res.low_marks[i]),
                        repr(math.exp(res.high_model[i])), repr(math.exp(res.low_model[i]))])
    summary = {
        "config": asdict(cfg),
        "overshoot": asdict(res.overshoot),
        "undershoot": asdict(res.undershoot),
        "rows": len(res.dates),
        "first_date": res.dates[0],
        "last_date": res.dates[-1],
        "last_index_pct": res.index[-1] * 100,
        "snapshot_sha256": snapshot_sha,
        "python": platform.python_version(),
        **res.meta,
    }
    (out / "coefficients.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Wrote %s and %s", out / "lr_band.csv", out / "coefficients.json")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--end-date", help="Last date to download (YYYY-MM-DD), used only to create the snapshot")
    ap.add_argument("--snapshot", type=Path, help="Raw CoinMetrics JSON (default: <out>/raw_coinmetrics.json)")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--date", help="Optional date after the data for a single-point index")
    ap.add_argument("--price", type=float, help="BTC price in USD for --date")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = BandConfig()
    snapshot = args.snapshot or args.out / "raw_coinmetrics.json"
    raw, sha = load_or_fetch(snapshot, args.end_date)
    dates, prices = process_rows(raw, cfg)
    res = build_band(dates, prices, cfg)
    write_outputs(res, args.out, cfg, sha)

    logger.info("Rows %d (%s … %s), overshoot %s, undershoot %s",
                len(dates), dates[0], dates[-1], res.overshoot, res.undershoot)
    logger.info("Last index %.2f%% on %s", res.index[-1] * 100, dates[-1])
    if args.date and args.price:
        point = index_for_date(res, args.date, args.price, cfg)
        logger.info("Index on %s at $%s: %.2f%%", args.date, args.price, point["index"] * 100)
    return 0


if __name__ == "__main__":
    sys.exit(main())
