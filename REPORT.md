# RMT Correlation-Matrix Cleaning — Project Report

*S&P 500 covariance denoising via Random Matrix Theory (Wigner → Marchenko-Pastur → Ledoit-Péché)*
Date of run: 2026-06-06 · Universe: 400 S&P 500 stocks · History: 5y daily (T=1255)

---

## 1. Executive summary

We built a pipeline that cleans a large, noisy stock correlation matrix using
Random Matrix Theory and validated it on real data with a walk-forward backtest.
The headline result: **the raw sample covariance is the worst estimator out of
sample** — its minimum-variance portfolio realizes 21.6% annualized volatility,
worse than naive equal-weight — while RMT cleaning roughly **halves out-of-sample
volatility (~10%)** and turns a worse-than-naive portfolio into a top performer.

| strategy (min-variance) | ann. return | ann. vol | Sharpe (rf=0) | max DD |
|-------------------------|------------:|---------:|--------------:|-------:|
| equal-weight (1/N)      | 17.7% | 14.6% | 1.22 | −17.9% |
| **raw sample cov**      |  5.4% | 21.6% | **0.25** | −22.5% |
| RMT eigenvalue clipping | 24.8% | 10.3% | **2.40** | −10.6% |
| nonlinear shrinkage (LP)| 19.9% | 10.1% | **1.98** | −9.5% |

*(11 walk-forward windows, 504d train / 63d test, ≈2.8y live, rf=0.)*

---

## 2. How we started

The premise: a sample correlation matrix estimated from T observations on N
assets is heavily contaminated by noise when q = N/T is non-trivial. With
N=400 and ~1255 daily observations, q ≈ 0.32 — and in any realistic *rolling*
estimation window (≈2y, 504 days) q jumps to ≈ **0.79**, i.e. the matrix is
nearly singular. RMT gives an analytical boundary (the Marchenko-Pastur edge)
that separates eigenvalues carrying genuine signal from those that are pure
estimation noise.

Initial objective (the brief):
1. Download 400 S&P 500 daily returns (5y).
2. Build the sample correlation matrix.
3. Derive the MP upper edge λ₊ = σ²(1+√q)².
4. Separate signal vs noise eigenvalues.
5. Apply Ledoit-Péché optimal nonlinear shrinkage.
6. Reconstruct the cleaned matrix.
7. Produce spectrum/heatmap/PCA/portfolio outputs.

---

## 3. What we did (methodology)

**Data.** Scraped the live S&P 500 constituent list, downloaded ~460 tickers via
`yfinance`, kept the 400 with the most complete history over a common window,
and computed daily simple returns. Prices are cached for instant re-runs.
Result: **T=1255 days, N=400 stocks, q=0.319**.

**Spectrum & MP fit.** Eigendecomposed the sample correlation matrix. Fit the
noise variance σ² *self-consistently* to the bulk (Laloux et al.): iterate
λ₊ = σ²(1+√q)², declare eigenvalues ≤ λ₊ as noise, reset σ² to their mean.
This matters because the market mode carries variance that does not belong to
the MP bulk and would otherwise bias σ².

Fitted values: **σ²=0.260, λ₊=0.64, λ₋=0.05**. Of 400 eigenvalues, **112 are
signal (> λ₊)** and **288 are noise**. The largest eigenvalue is **λ_max ≈ 120**
— a single "market mode" holding ~30% of total variance.

**Two cleaners.**
- *RMT clipping* (Laloux/Bouchaud/Potters): replace every noise eigenvalue by
  their common mean (trace-preserving), keep signal eigenvalues, reconstruct.
- *Nonlinear shrinkage* (Ledoit-Péché 2011): implemented via the Ledoit-Wolf
  analytical **Quadratic-Inverse Shrinkage (QIS)** estimator — the practical
  closed form of the LP oracle. It shrinks each eigenvalue smoothly (bulk pulled
  toward the centre, signal left almost untouched) with no hard cutoff.
  **The NumPy port is unit-tested against the authors' reference to 1e-14.**

**Outputs.** Eigenvalue histogram + MP overlay; clustered before/after heatmaps;
PCA cumulative-variance curves; min-variance weight distributions; condition
number and portfolio diagnostic tables.

---

## 4. Where we moved from there

The first cut produced the required figures and an in-sample comparison
(condition number 37,839 → 521 clipped → 15,493 shrink; gross leverage 8.3 → 5.3).
But in-sample numbers are not evidence — the sample matrix *always* wins
in-sample by construction. So we **pivoted to an out-of-sample walk-forward
backtest** (`analyze.py`, `perf.py`): estimate each covariance on a 504-day
training window, build a global-minimum-variance portfolio, and measure
*realized* return/vol/Sharpe on the next 63 days, rolled across 11 windows
(≈2.8 years live). This is the test that actually decides effectiveness.

---

## 5. Findings

**5.1 The overfitting is real and large.** The sample-cov portfolio shows an
in-sample vol of 3.6% but an out-of-sample vol of 21.6% — an **IS/OOS ratio of
0.17**. It looks 6× safer than it is. Cleaning raises that ratio to ~0.60
(sample 0.17 → clipped 0.62 → shrink 0.59): the cleaned portfolios mostly do
out of sample what they promised in sample.

**5.2 Cleaning ~halves out-of-sample risk.** OOS annualized vol: 21.6% (sample)
→ 10.3% (clipped) → 10.1% (shrink). Both cleaned versions also beat the
equal-weight benchmark (14.6%); the raw sample cov does *not*.

**5.3 Risk-adjusted returns improve dramatically.** Sharpe (rf=0) goes
0.25 (sample) → 2.40 (clipped) / 1.98 (shrink) vs 1.22 for equal-weight.
Max drawdown roughly halves (−22.5% → ~−10%).

**5.4 Condition number is a misleading quality proxy.** Clipping gives the best
condition number (521) yet shrinkage gives comparable/better *predictive*
behavior with cond=15,493. Collapsing all noise eigenvalues to one value
over-regularizes — good for `cond`, not the OOS objective. In-sample diagnostics
and the OOS objective disagree.

**5.5 The gain is mechanical, not magic.** Cleaning cut gross leverage (8.3 → 5.3)
and raised the effective number of holdings (3.2 → 8.5). The improvement comes
from *not* placing huge offsetting bets on noise eigen-directions — not from
forecasting returns better.

---

## 6. Current performance (with honest caveats)

Current OOS metrics over the ≈2.8y live span (rf=0):

| metric | clipped | shrinkage |
|--------|--------:|----------:|
| annualized return | 24.8% | 19.9% |
| annualized vol    | 10.3% | 10.1% |
| **Sharpe (rf=0)** | **2.40** | **1.98** |
| Sharpe (rf=4.5%)  | 1.96 | 1.53 |
| max drawdown      | −10.6% | −9.5% |

**Caveats — do not read these as deployable live numbers:**
- The test span (≈2023–2026) was a strong equity bull market; min-variance
  tilts toward low-volatility stocks that performed well, flattering returns.
- rf=0 inflates Sharpe; at a realistic rf≈4.5% the Sharpes fall to ~1.5–2.0.
- Returns are *not* what min-variance optimizes — the clipped > shrink return
  ordering is partly luck. The **robust, repeatable finding is the risk control
  (vol, drawdown, IS/OOS)**, where both cleaners dominate consistently.
- Unconstrained long/short, no transaction costs, no turnover penalty.

---

## 7. Current state of the project

**Working & verified.** End-to-end pipeline runs on live data; QIS port matches
the published reference to 1e-14; all figures and the walk-forward backtest
reproduce.

**Files** (`/Users/arav/rmt_correlation_cleaning/`):
- `rmt_clean.py` — main pipeline (data, MP fit, both cleaners, plots, tables)
- `analyze.py`   — walk-forward OOS volatility / overfitting analysis
- `perf.py`      — walk-forward OOS return / vol / Sharpe / drawdown
- `README.md`    — usage & summary
- `REPORT.md`    — this report
- `figures/`     — 4 PNGs (spectrum+MP, heatmaps, PCA, weights)
- `prices_cache.csv` — cached prices (delete to refresh)

**Known limitations / open items.**
- Self-consistent σ² fit labels 112/400 eigenvalues as signal (high) — real
  returns are fat-tailed/non-stationary and don't obey pure MP; clipping is
  sensitive to this, shrinkage is not (no cutoff). 
- No long-only / turnover / transaction-cost constraints.
- Static 5y window spans regime shifts; no mean-return denoising.
- Single universe (S&P 500); no sector/market-cap controls.

---

## 8. Use-case scenarios in trading

### A. As a plug-in / library component (drop-in covariance estimator)
- **Risk-model replacement:** swap the sample covariance for the shrunk one in
  any existing mean-variance / min-variance / risk-parity optimizer. One-line
  change, immediate OOS risk reduction. Highest-value, lowest-effort use.
- **VaR / Expected-Shortfall engines:** feed the cleaned covariance into
  parametric VaR so tail estimates aren't driven by spurious correlations.
- **Pre-conditioner for any matrix inversion:** portfolio optimizers, Kalman
  filters, GLS regressions — anywhere `Σ⁻¹` appears and ill-conditioning bites.
- **Pairs / stat-arb hygiene:** clean the correlation before selecting
  cointegrated/correlated pairs, to avoid trading noise relationships.
- **Hierarchical Risk Parity (HRP) input:** the clustered, denoised correlation
  feeds clustering-based allocation cleanly.

### B. As an isolated trading strategy
- **Minimum-variance / low-volatility fund:** the demonstrated strategy itself —
  cleaned-covariance min-variance portfolio, rebalanced quarterly. Add long-only
  + turnover caps for a deployable low-vol product.
- **Risk-parity / max-diversification sleeve:** same cleaned matrix, different
  objective; targets stable risk contributions.
- **Volatility-targeted overlay:** size a book to a target vol using the cleaned
  covariance for more reliable ex-ante vol forecasts (less de-risking whipsaw).
- **Market-neutral construction:** use the cleaned matrix to neutralize exposure
  to the dominant market/sector eigen-modes while keeping idiosyncratic bets.

### C. Otherwise (research, risk, infrastructure)
- **Regime / crisis detection:** track λ_max (market-mode share) and the number
  of signal eigenvalues over time; spikes flag rising systemic correlation
  ("everything moves together") — an early-warning risk signal.
- **Factor discovery:** the signal eigenvectors above λ₊ are empirical factors;
  inspect their loadings for sector/style structure.
- **Stress testing & scenario analysis:** cleaner correlations give more stable
  shock-propagation estimates.
- **Capital allocation across strategies/desks:** denoise the correlation of
  *strategy* return streams (often very short T) before allocating risk budget —
  a high-q regime where cleaning matters even more.
- **Backtest sanity layer:** compare IS vs OOS portfolio vol as an automated
  overfitting alarm in a research pipeline.

---

## 9. Recommended next steps
1. Add long-only + turnover/transaction-cost constraints and re-measure (moves
   numbers toward deployable reality).
2. Net Sharpe of fees; report rf-adjusted Sharpe by default.
3. Extend the walk-forward to 10+ years to span a bear market / crash.
4. Benchmark against Ledoit-Wolf *linear* shrinkage and a plain factor model.
5. Track the spectrum through time as a standalone systemic-risk monitor.
