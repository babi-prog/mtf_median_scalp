# MTF Median Scalp — Raw Edge Autopsy

A memory-bounded M1 backtester, a nine-horizon composite-median scalping strategy, and a 90-combination, zero-friction, in-sample/out-of-sample parameter sweep.

> **Verdict up front:** there is a real, statistically visible mean-reversion edge in this system. It is also roughly **7x to 24x too small to survive live trading costs**, and the ranking metric used to find it is quietly lying. Details below. This is a research artifact, not a trading system, and not financial advice.

---

## What this repo is

| Path | Purpose |
|---|---|
| `cli.py` | Streaming M1 OHLCV pipeline: download, clean, checkpoint, audit, Parquet export |
| `adapters/` | Binance and Dukascopy data adapters |
| `core/` | Loader, cleaner, engine, metrics, state, writer |
| `strategies/median_reversion.py` | Baseline median-reversion strategy |
| `strategies/mtf_median_scalp.py` | MTF Median Scalper V1/V2 + streaming sweep primitives |
| `backtest.py` | Single-run backtester and the 90-combo sweep runner |
| `tests/` | 58 regression tests |
| `output/mtf_median_zero_friction_sweep.csv` | The committed sweep result this README analyzes |

The large market-data files are intentionally **not** committed. The BTCUSDT Parquet alone is ~99 MB.

---

## The strategy in one paragraph

Nine causal rolling midpoints — 1m, 3m, 15m, 30m, 1H, 3H, 6H, 12H, 1D — average into a **composite equilibrium median**. V1 fires on a displacement/reversal candle that crosses that median. V2 adds two strictly causal confirmations: a **Z-score stretch band** on `close - composite_median`, and a **1D/6H regime gate** built from midpoint slopes. Everything is computed on a halo-extended chunk so there is no lookahead. The streaming sweep path reproduces the same math one bar at a time.

Risk in the sweep is normalized: **1R = one Wilder ATR(14) in USD**, with a non-zero floor.

---

## The experiment

- **Data:** Binance BTCUSDT M1, **3,105,007 bars**, `2021-01-01 00:00` → `2026-11-27 23:59` (~5.9 years).
- **Split:** chronological 70/30.
  - IS: **2,173,505 bars** (`2021-01-01 00:00` → `2025-02-18 09:04`)
  - OOS: **931,502 bars** (`2025-02-18 09:05` → `2026-11-27 23:59`)
- **Grid:** 5 Z thresholds `[1.2, 1.5, 1.8, 2.0, 2.5]` x 3 Z windows `[30, 60, 120]` x 3 exits `[Exit_A_Median, Exit_B_1.5R, Exit_C_2.0R]` x 2 trend-filter states = **90 combinations**.
- **Execution model:** signal on the close of bar `t`, entry at the open of `t+1`. Hard stop `-1R` for every exit. `Exit_B` takes `+1.5R`, `Exit_C` takes `+2.0R`, `Exit_A` exits on the previous completed bar's median and keeps the hard stop. If one bar pierces both stop and target, **the stop always wins**.
- **Friction:** `--zero-friction` forces taker fee, maker fee, slippage and spread to exactly `0.0`. This measures the *ceiling*, not a live result.
- **Single pass:** shared median/ATR/Z state is computed once per bar and fanned out to 90 state machines. Peak OS RSS: **97.9 MB**, runtime **~111 s**, budget **150 MB** — PASS.

### Reproduce

```bash
python backtest.py \
  --data ./output/BTCUSDT_M1.parquet \
  --strategy mtf_median_scalp \
  --sweep \
  --zero-friction \
  --is-ratio 0.70 \
  --min-trades 300 \
  --batch-size 32768 \
  --max-rss-mb 150 \
  --sweep-out ./output/mtf_median_zero_friction_sweep.csv
```

Single-run backtests are unchanged and still print a round-trip breakeven fee:

```bash
python backtest.py --data ./output/BTCUSDT_M1.parquet --strategy mtf_median_scalp --risk-mode guarded --zero-friction
```

> Note: `--strategy` defaults to `median_reversion` so an unqualified single run behaves exactly as it did before. Pass `--strategy mtf_median_scalp` explicitly.

---

## The result, as printed

Top rows ranked by `IS_Exp_R`:

| # | Z | Win | Exit | Trend | IS Trades | IS Win% | IS Gross $ | IS PF | IS Exp R | IS DD% | OOS Trades | OOS Win% | OOS Exp R | BE bps | EDGE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2.5 | 30 | Exit_C_2.0R | Enabled | 45 | 44.44 | **-0.47** | 0.750 | +0.3333 | 0.12 | 37 | 32.43 | **-0.027** | **-0.525** | |
| 2 | 2.0 | 30 | Exit_A_Median | Enabled | 710 | 34.51 | 0.43 | 1.012 | +0.3175 | 0.41 | 400 | 27.25 | +0.1928 | 0.031 | EDGE |
| 3 | 1.8 | 30 | Exit_A_Median | Enabled | 1,667 | 33.29 | 17.44 | 1.205 | +0.2717 | 0.36 | 901 | 29.86 | +0.3967 | 0.523 | EDGE |
| 4 | 1.5 | 30 | Exit_A_Median | Enabled | 4,822 | 34.14 | 35.89 | 1.140 | +0.2241 | 0.60 | 2,407 | 30.29 | +0.2445 | 0.372 | EDGE |
| 5 | 2.0 | 30 | Exit_A_Median | Disabled | 1,030 | 30.29 | **-4.24** | 0.935 | +0.2193 | 0.62 | 586 | 24.74 | +0.1668 | **-0.206** | EDGE |

Rows ranked by actual dollars (`IS_Gross_PnL`):

| # | Z | Win | Exit | Trend | IS Trades | IS Gross $ | IS Exp R | OOS Exp R | BE bps |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.2 | 120 | Exit_A_Median | Disabled | 29,375 | 203.50 | +0.1318 | +0.1696 | 0.346 |
| 2 | 1.2 | 60 | Exit_A_Median | Disabled | 24,843 | 200.15 | +0.1536 | +0.2110 | 0.403 |
| 3 | 1.2 | 120 | Exit_B_1.5R | Disabled | 29,987 | 137.01 | +0.0620 | +0.0814 | 0.228 |
| 4 | 1.2 | 120 | Exit_C_2.0R | Disabled | 29,680 | 120.03 | +0.0761 | +0.1109 | 0.202 |
| 5 | 1.2 | 30 | Exit_A_Median | Disabled | 16,561 | 118.15 | +0.1606 | +0.2278 | 0.357 |

`Max_Breakeven_Fee_bps` is the **per-side** fee in basis points that exactly consumes gross PnL. Binance USDⓈ-M taker is **5 bps per side**; spot is 10 bps per side.

`[EDGE]` requires `IS_Trades >= 300` **and** `IS_Exp_R > +0.05` **and** `OOS_Exp_R > 0.0`. **79 of 90 rows qualified.**

---

## The hard truth

### 1. The fee budget is fractions of a basis point

Across all 90 combinations:

- median breakeven fee: **0.206 bps per side**
- mean: **0.170 bps**
- best in the entire grid: **0.71 bps** (Z=2.0, Win=60, Exit_A, no trend filter, 3,793 IS trades)
- 11 rows have a breakeven fee **at or below zero** — they lose money even with free execution

At 5 bps per side on Binance USDⓈ-M futures, the **best row in the grid is still ~7x too expensive**, and the **median row is ~24x too expensive**. Every single configuration is unprofitable live. Not "marginal." Not "needs tuning." Structurally dead.

### 2. Fees are larger than the entire risk unit

Because 1R is an M1 ATR(14), the dollar risk per trade is tiny. Median **1R ≈ $0.046** on a $100 position.

A 5 bps-per-side round trip on $100 costs **$0.10 ≈ 2.18R**.

In plain terms: **you pay more than two full stop-losses in fees per trade.** The strategy's average gross win is a fraction of one stop, and its cost is two stops. That is the whole story.

### 3. The best-dollar configuration is a money incinerator

Best config by gross dollars: **$203.50** over **29,375 IS trades**.

- gross per trade: **$0.0069** = **0.69 bps**
- at 5 bps/side: fees = **$2,937.50**
- net: **-$2,734.00**

You would need a **~7x larger gross edge per trade** just to break even at taker rates, and that edge does not exist in this grid.

### 4. R-expectancy and dollars disagree — and the ranking trusts R

**11 of 90 rows have positive `IS_Exp_R` but negative `IS_Gross_PnL`.**

Example: Z=2.0, Win=30, Exit_A, no trend filter — 1,030 trades, `IS_Exp_R = +0.2193`, **`IS_Gross_PnL = -$4.24`**. It is flagged `EDGE`.

Why? Expectancy in R weights each trade by `1 / risk_usd`. Trades with a small ATR get amplified. Those are exactly the trades most sensitive to a fixed fee. So the R metric systematically prefers **small-risk trades that lose money in dollars**. Normalizing by ATR makes the backtest look better while making it less tradable.

### 5. The `[EDGE]` flag is not a filter

**79 of 90 rows (88%) are flagged `EDGE`.** 84 of 90 clear the 300-trade bar. A gate that admits almost everything is a pass-through, not a selection rule.

Worse: the trade-count gate is applied *after* ranking, so the **#1 row by `IS_Exp_R` has only 45 trades, lost $0.47, and went negative out-of-sample**. The top of the table is noise. A reader who trusts rank order is reading a random number.

### 6. Dollar results are trivially small even before costs

**70 of the 79 `EDGE` rows earned less than $100 gross over the entire 4.1-year in-sample period** on a $100 position. The median gross per trade across the whole grid is **$0.0041** — four-tenths of one cent.

The total gross across all 90 configurations is only **$3,426**, and those are overlapping, non-additive trades.

### 7. The trend filter improves the wrong number

Mean by trend-filter state:

| Trend filter | Mean IS Exp R | Mean OOS Exp R | Mean IS Gross $ | Median IS trades |
|---|---|---|---|---|
| Enabled | 0.1395 | 0.1062 | 31.08 | 3,956 |
| Disabled | 0.0945 | 0.0983 | 45.06 | 6,698 |

The filter looks like a +48% improvement in R, but it **makes less money in dollars** ($31 vs $45) by taking fewer, smaller-risk trades. It flatters the R statistic. It does not increase the cash edge.

### 8. Drawdown is measured on a toy position

`IS_Max_DD%` ranges from **0.10% to 3.85%**, but the sizing is a fixed **$100 notional on $1,000 equity** — roughly 0.1x exposure — and the ledger records equity drawdown without modeling concurrent exposure or margin. These numbers are not a risk assessment. At any leverage that would make the dollar edge meaningful, the drawdown picture changes completely.

### 9. It is a sub-50% win-rate system that needs perfect execution

IS win rates span **28.7% – 46.7%**. OOS win rates span **14.3% – 44.3%**. It survives on R multiples and a tight stop. A tight M1 ATR stop plus real-world slippage, gaps, partial fills, latency, and exchange outages is the exact combination that turns a thin theoretical edge into a realized loss.

### 10. The one genuinely interesting result is also the trap

**83 of 90 rows stayed positive out-of-sample**, with mean OOS expectancy **0.1023R** vs **0.117R** in-sample. That is unusually stable for a parameter sweep and suggests the mean-reversion effect is real, not purely curve-fit.

But:
- 33 of 90 rows did degrade OOS (mean delta **-0.0147R**, worst **-0.636R**).
- OOS is 21 months of a single asset in a single regime.
- Stability of a sub-cost edge does not make it tradable. It makes it a **consistent way to lose money slowly**.

---

## What would have to change for this to be real

1. **Gross edge per trade must exceed ~10 bps of notional** (round-trip taker cost). The current best is **0.69 bps**. That is a ~15x improvement, not a parameter tweak.
2. **Stop using R alone.** Report and rank on dollar PnL and breakeven fee. If a metric can rank a losing config #1, the metric is the bug.
3. **Make the `EDGE` gate selective.** A credible gate should flag a handful of rows, not 88% of the grid.
4. **Hold longer than 1–2 M1 bars.** The exits cap at 1.5–2.0 ATR of an M1 candle, which is a few basis points. The move must be allowed to clear costs.
5. **Model costs as a first-class constraint**, not an afterthought: fees, spread, slippage on stop fills, funding, and latency. A strategy that only exists at zero friction does not exist.
6. **Test across assets and regimes.** One symbol, 21 months of OOS, is a hypothesis — not evidence.

---

## Install and test

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt

python -m pytest -q           # 58 passed
```

Core dependencies: `polars`, `numpy`, `pyarrow`, `psutil`, `pytest`. Deliberately no pandas, no numba, no eager full-file loads.

### Regenerate the dataset

The Parquet input is not committed. Rebuild it with the streaming pipeline:

```bash
python cli.py run --symbols BTCUSDT --start 2021-01-01 --end 2026-11-27 --parquet true
```

Outputs land in `./output/` as `BTCUSDT_M1.csv` and `BTCUSDT_M1.parquet` (capitalized `Date, Time, Open, High, Low, Close, Volume`).

---

## Repo notes

- The sweep reads only `open, high, low, close` through `pyarrow.iter_batches(32768)` and never materializes the 3.1M-row file.
- Windows peak RSS uses `psutil.Process().memory_info().peak_wset`, with a `ctypes` `K32GetProcessMemoryInfo` fallback; POSIX uses `resource.getrusage(RUSAGE_SELF).ru_maxrss`.
- Arrow buffers are released and the working set trimmed periodically; the guard fails the run above `--max-rss-mb`.
- `StreamingScalpEvaluator` is kept as an alias of `StreamingSweepEvaluator` for backward compatibility.

---

## Closing

The honest summary is short: **the median-reversion effect is probably real, and it is too small to trade.** The sweep did its job — it measured the ceiling, and the ceiling is below the floor of real-world costs. The useful output of this repo is not a strategy; it is the number `0.206 bps` and the knowledge that fees alone are ~2R per trade.

Anyone presenting this system as profitable is either ignoring costs, ranking on R, or both.
