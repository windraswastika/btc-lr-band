# btc-lr-band

Reproducible build of a normalized **Bitcoin log regression band** (LR channel).
It places today's log price between a fitted top band and bottom band and maps
that position to a 0–100% index.

> Educational tool only. Not financial advice.

## Model

With `d` = days since 2012-01-01 and prices in natural-log space:

| Step | Definition |
|------|------------|
| Base top curve | `ln(10) · (2.900 · ln(d + 1400) − 19.463)` |
| Base bottom curve | `ln(10) · (2.788 · ln(d + 1200) − 19.463)` |
| Cycle highs/lows | Alternating 730-day window search on daily price; last 180 rows and rows from 2023-07-01 excluded; 2021-11-08 forced not-high, 2021-04-14 forced high |
| Overshoot fit | OLS of `ln(price) − top` at highs vs. row number (first high × 0.6) |
| Undershoot fit | OLS of `ln(price) − bottom` at lows vs. row number |
| Bands | `high = top + overshoot(row)`, `low = bottom + undershoot(row)` |
| Index | `clamp((ln(price) − low) / (high − low), 0, 1)` |

All constants are in `BandConfig` in [`lr_band.py`](lr_band.py).

## Reproduce

Requires Python 3.8+ and no third-party packages.

```bash
python3 lr_band.py --snapshot data/raw_coinmetrics.json --out results
shasum -a 256 data/raw_coinmetrics.json
# c953f7e36e25625289c91c377958d3707f005fa683e2351a20f10175b93219d2
```

Expected for the bundled snapshot (data up to 2026-12-24, 5,660 rows):

| | slope | intercept |
|---|---|---|
| overshoot | −0.0004328697939916523 | 0.9182212921628465 |
| undershoot | −0.00023510944201596954 | 0.6174987824651738 |

The full result is in [`results/coefficients.json`](results/coefficients.json).
The run also writes `results/lr_band.csv`, with the daily price, both bands
(log and USD), the index and the high/low marks.

The code was checked against the original PHP implementation on the same
snapshot. Every band and index value matched exactly (max |diff| = 0).

### New data

```bash
python3 lr_band.py --end-date 2027-01-31 --out results_2027-01
python3 lr_band.py --snapshot results_2027-01/raw_coinmetrics.json \
    --out results_2027-01 --date 2027-02-01 --price 100000   # single-day index
```

The first command downloads a new snapshot and records its SHA-256 in
`coefficients.json`. Later runs read that snapshot, so the result does not
change.

## Data

`data/raw_coinmetrics.json` comes from the
[Coin Metrics Community API](https://docs.coinmetrics.io/api/v4/) (metrics
`PriceUSD`, `BlkCnt` and `IssTotNtv`, daily, downloaded 2026-12-26). Coin
Metrics Community data is licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): credit
Coin Metrics, and no commercial use.

## License

Code: MIT (see [LICENSE](LICENSE)). Data: CC BY-NC 4.0, © Coin Metrics.
