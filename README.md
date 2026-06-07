# RMT Correlation-Matrix Cleaning

Cleans a 400-stock S&P 500 correlation matrix by separating signal from noise
eigenvalues using Random Matrix Theory (Wigner → Marchenko-Pastur → Ledoit-Péché).

## Run

```bash
python3 rmt_clean.py
```

First run downloads 5y of daily prices via `yfinance` and caches them to
`prices_cache.csv` (delete it to refresh). Figures are written to `figures/`.

Requires: `yfinance numpy scipy pandas matplotlib seaborn` (scikit-learn-style
covariance is implemented directly).

## What it does

1. **Data** — ~460 S&P 500 tickers downloaded, trimmed to the 400 with the most
   complete history over a common date window; daily simple returns.
2. **Sample correlation** `C` and its eigenvalue spectrum.
3. **Marchenko-Pastur edge** — with `q = N/T`, `λ± = σ²(1 ± √q)²`. The noise
   variance `σ²` is fit self-consistently to the bulk (Laloux et al.), because
   the market mode carries variance that does not belong to the MP bulk.
4. **Signal vs noise** — eigenvalues above `λ₊` are signal; the rest are noise.
5. **Two cleaners:**
   - *RMT clipping* — collapse all noise eigenvalues to their mean (trace-preserving).
   - *Nonlinear shrinkage* — Ledoit-Wolf analytical **QIS** estimator, the
     closed-form realisation of the Ledoit-Péché oracle. The NumPy port is
     unit-tested against the authors' reference (`selftest()`, agrees to 1e-14).
6. **Reconstruct** cleaned correlation matrices (rescaled to unit diagonal).
7. **Outputs** — spectrum/MP overlay, before/after heatmaps (clustered), PCA
   explained variance, min-variance portfolio weights, and console tables for
   condition number and portfolio diagnostics.

## Representative results (5y to 2026-06)

```
N=400, T=1255, q=0.319, fitted σ²=0.260, λ₊=0.64
signal eigenvalues: 112   noise: 288   market mode λ_max ≈ 120

condition number   original 37,839 → clipped 521 → shrinkage 15,493
min-variance       gross leverage 8.27 → 5.30 | eff. # names 3.2 → 8.5
```

Cleaning sharply reduces the condition number and de-concentrates the
minimum-variance portfolio — the classic RMT benefit: out-of-sample-fragile
noise directions are no longer inverted into extreme leveraged bets.

## Figures

| file | content |
|------|---------|
| `figures/1_spectrum_mp.png` | eigenvalue histogram + MP density overlay, `λ₊` marked |
| `figures/2_heatmaps.png`    | original vs clipped vs shrunk correlation (clustered order) |
| `figures/3_pca_variance.png`| cumulative explained variance per matrix |
| `figures/4_portfolio_weights.png` | min-variance weights, sample vs cleaned cov |
