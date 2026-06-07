"""
RMT correlation-matrix cleaning for a large stock universe
==========================================================

Pipeline
--------
1.  Download ~400 S&P 500 daily returns (yfinance, 5y), cached to disk.
2.  Build the sample correlation matrix C.
3.  Derive the Marchenko-Pastur (MP) upper edge lambda_+ for ratio q = N/T,
    fitting the noise variance sigma^2 to the bulk of the spectrum.
4.  Separate signal (lambda > lambda_+) from noise (lambda <= lambda_+).
5.  Clean C two ways:
        (a) Eigenvalue *clipping*  -- Laloux/Bouchaud/Potters (RMT).
        (b) *Nonlinear shrinkage*  -- Ledoit-Peche (2011), implemented via the
            Ledoit-Wolf analytical QIS estimator (the practical closed form).
6.  Reconstruct cleaned correlation matrices.
7.  Plots: eigenvalue spectrum vs MP overlay, original vs cleaned heatmaps,
    PCA explained-variance, min-variance portfolio weights.
8.  Tables: condition number and portfolio diagnostics before/after.

References
----------
Wigner (1955) semicircle law; Marchenko & Pastur (1967) limiting spectrum;
Laloux, Cizeau, Bouchaud, Potters (1999/2000) RMT denoising;
Ledoit & Peche (2011) eigenvalue shrinkage oracle;
Ledoit & Wolf (2020/2022) analytical / quadratic-inverse shrinkage.
"""

from __future__ import annotations

import os
import warnings
from io import StringIO
import urllib.request

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # headless: write PNGs, no display needed
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
CACHE = os.path.join(HERE, "prices_cache.csv")
os.makedirs(FIG_DIR, exist_ok=True)

N_TARGET = 400      # number of assets we want in the universe
YEARS = 5           # length of history
RNG = np.random.default_rng(0)


# --------------------------------------------------------------------------- #
# 1. Data                                                                     #
# --------------------------------------------------------------------------- #
def sp500_tickers() -> list[str]:
    """Scrape current S&P 500 constituents from Wikipedia (UA spoof needed)."""
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    html = urllib.request.urlopen(req, timeout=30).read().decode()
    df = pd.read_html(StringIO(html))[0]
    # yfinance uses '-' not '.' for share classes (BRK.B -> BRK-B)
    return df["Symbol"].str.replace(".", "-", regex=False).tolist()


def get_returns() -> pd.DataFrame:
    """Return a (T x N) DataFrame of daily simple returns for ~400 stocks.

    Prices are cached to CSV so the script is fast to re-run.  We deliberately
    download more tickers than needed and then keep the N_TARGET columns with
    the most complete history, so missing/late-listed names do not shrink T.
    """
    if os.path.exists(CACHE):
        prices = pd.read_csv(CACHE, index_col=0, parse_dates=True)
        print(f"[data] loaded cached prices: {prices.shape}")
    else:
        import yfinance as yf

        tickers = sp500_tickers()
        # grab a comfortable surplus so we can still net 400 clean series
        tickers = tickers[: N_TARGET + 60]
        print(f"[data] downloading {len(tickers)} tickers, {YEARS}y daily ...")
        raw = yf.download(
            tickers, period=f"{YEARS}y", auto_adjust=True, progress=False, threads=True
        )
        prices = raw["Close"]
        prices.to_csv(CACHE)
        print(f"[data] downloaded & cached prices: {prices.shape}")

    # keep the N_TARGET columns with the fewest missing observations
    completeness = prices.notna().sum().sort_values(ascending=False)
    keep = completeness.index[:N_TARGET]
    prices = prices[keep].dropna(how="any")  # common date window, no gaps

    rets = prices.pct_change().dropna(how="any")
    print(f"[data] returns matrix: T={rets.shape[0]} days, N={rets.shape[1]} stocks")
    return rets


# --------------------------------------------------------------------------- #
# 2-3. Marchenko-Pastur                                                       #
# --------------------------------------------------------------------------- #
def mp_pdf(x: np.ndarray, q: float, sigma2: float) -> np.ndarray:
    """Marchenko-Pastur density on [lam_-, lam_+].

    For an N x T data matrix of pure noise (population correlation = I) with
    q = N/T <= 1, the sample eigenvalues converge to this density:

        rho(x) = sqrt((lam_+ - x)(x - lam_-)) / (2*pi*sigma2*q*x)

    supported on  lam_+- = sigma2 * (1 +- sqrt(q))^2 .
    """
    lam_minus = sigma2 * (1 - np.sqrt(q)) ** 2
    lam_plus = sigma2 * (1 + np.sqrt(q)) ** 2
    pdf = np.zeros_like(x, dtype=float)
    inside = (x > lam_minus) & (x < lam_plus)
    pdf[inside] = np.sqrt((lam_plus - x[inside]) * (x[inside] - lam_minus)) / (
        2 * np.pi * sigma2 * q * x[inside]
    )
    return pdf


def fit_mp_edge(eigvals: np.ndarray, q: float, iters: int = 100) -> tuple[float, float]:
    """Fixed-point fit of the noise variance sigma^2 and the upper edge lam_+.

    The market mode (and other strong factors) carry variance that does *not*
    belong to the MP bulk, so naively using sigma^2 = 1 over-counts noise.
    We iterate: eigenvalues below the current lam_+ are declared "noise", and
    sigma^2 is reset to their mean (the MP distribution has mean sigma^2),
    which updates lam_+.  This is the Laloux et al. self-consistent fit.
    """
    sigma2 = 1.0
    for _ in range(iters):
        lam_plus = sigma2 * (1 + np.sqrt(q)) ** 2
        noise = eigvals[eigvals <= lam_plus]
        if noise.size == 0:
            break
        new_sigma2 = float(noise.mean())
        if abs(new_sigma2 - sigma2) < 1e-12:
            sigma2 = new_sigma2
            break
        sigma2 = new_sigma2
    lam_plus = sigma2 * (1 + np.sqrt(q)) ** 2
    return sigma2, lam_plus


# --------------------------------------------------------------------------- #
# 4-6a. RMT eigenvalue clipping                                               #
# --------------------------------------------------------------------------- #
def clip_clean(corr: np.ndarray, q: float) -> tuple[np.ndarray, dict]:
    """Replace every noise eigenvalue (<= lam_+) by their common average.

    Signal eigenvalues are kept untouched.  The shared replacement value is
    chosen to preserve the trace (= N), i.e. the total variance is conserved.
    The reconstructed matrix is rescaled back to unit diagonal (a correlation).
    """
    vals, vecs = np.linalg.eigh(corr)            # ascending
    order = vals[::-1]                            # descending, for reporting
    sigma2, lam_plus = fit_mp_edge(vals, q)

    is_noise = vals <= lam_plus
    cleaned = vals.copy()
    if is_noise.any():
        # preserve trace: noise block keeps its summed variance, spread evenly
        cleaned[is_noise] = vals[is_noise].mean()

    C = vecs @ np.diag(cleaned) @ vecs.T
    C = _to_correlation(C)
    info = dict(
        sigma2=sigma2,
        lam_plus=lam_plus,
        n_signal=int((~is_noise).sum()),
        n_noise=int(is_noise.sum()),
        spectrum=order,
    )
    return C, info


# --------------------------------------------------------------------------- #
# 6b. Ledoit-Peche / Ledoit-Wolf analytical nonlinear shrinkage (QIS)         #
# --------------------------------------------------------------------------- #
def nonlinear_shrinkage(Y: np.ndarray, demean: bool = True) -> np.ndarray:
    """Quadratic-Inverse Shrinkage covariance estimator (Ledoit & Wolf 2022).

    This is the practical, closed-form realisation of the Ledoit-Peche (2011)
    optimal nonlinear-shrinkage oracle.  Instead of a hard signal/noise cut it
    applies a smooth, eigenvalue-specific shrinkage: bulk (noise) eigenvalues
    are pulled strongly toward the centre while large signal eigenvalues are
    left almost unchanged.  Ported faithfully to NumPy from the authors'
    reference implementation.

    Parameters
    ----------
    Y : (n_obs x p) data matrix.
    Returns the (p x p) shrunk covariance matrix.
    """
    Y = np.asarray(Y, dtype=float)
    n_obs, p = Y.shape
    if demean:
        Y = Y - Y.mean(axis=0)
        k = 1
    else:
        k = 0
    n = n_obs - k                       # effective sample size
    c = p / n                           # concentration ratio q

    sample = (Y.T @ Y) / n
    sample = (sample + sample.T) / 2
    lam, u = np.linalg.eigh(sample)     # ascending eigenvalues, matching vecs
    lam = np.clip(lam.real, 0.0, None)

    # smoothing bandwidth (kernel width grows with concentration)
    h = (min(c ** 2, 1.0 / c ** 2) ** 0.35) / p ** 0.35

    # work with the non-null eigenvalues only
    if p <= n:
        invlambda = 1.0 / lam
    else:
        invlambda = 1.0 / lam[p - n:]
    L = invlambda.size

    # Lj[i,j] = 1/lam_i ; Lj_i[i,j] = 1/lam_i - 1/lam_j
    Lj = np.tile(invlambda.reshape(-1, 1), (1, L))
    Lj_i = Lj - Lj.T
    denom = Lj_i ** 2 + (Lj ** 2) * h ** 2

    # theta = smoothed Stein shrinker, Htheta = its Hilbert-transform conjugate
    theta = np.mean(Lj * Lj_i / denom, axis=0)
    Htheta = np.mean(Lj * Lj * h / denom, axis=0)
    Atheta2 = theta ** 2 + Htheta ** 2          # squared amplitude

    if p <= n:
        delta = 1.0 / (
            (1 - c) ** 2 * invlambda
            + 2 * c * (1 - c) * invlambda * theta
            + c ** 2 * invlambda * Atheta2
        )
    else:
        delta0 = 1.0 / ((c - 1) * np.mean(invlambda))
        delta1 = 1.0 / (invlambda * Atheta2)
        delta = np.concatenate([np.repeat(delta0, p - n), delta1])

    delta = delta * (lam.sum() / delta.sum())   # preserve trace
    return u @ np.diag(delta) @ u.T


def shrink_corr(rets: pd.DataFrame) -> np.ndarray:
    """Cleaned *correlation* via nonlinear shrinkage of standardised returns."""
    Z = (rets - rets.mean()) / rets.std(ddof=0)         # unit-variance columns
    cleaned_cov = nonlinear_shrinkage(Z.values, demean=True)
    return _to_correlation(cleaned_cov)


# --------------------------------------------------------------------------- #
# helpers                                                                     #
# --------------------------------------------------------------------------- #
def _to_correlation(M: np.ndarray) -> np.ndarray:
    """Rescale a symmetric PSD matrix to unit diagonal (a correlation matrix)."""
    M = (M + M.T) / 2
    d = np.sqrt(np.clip(np.diag(M), 1e-300, None))
    C = M / np.outer(d, d)
    np.fill_diagonal(C, 1.0)
    return C


def min_variance_weights(cov: np.ndarray) -> np.ndarray:
    """Long/short global minimum-variance weights  w = S^-1 1 / (1' S^-1 1)."""
    ones = np.ones(cov.shape[0])
    inv1 = np.linalg.solve(cov, ones)
    return inv1 / (ones @ inv1)


# --------------------------------------------------------------------------- #
# self-test: NumPy port matches the authors' pandas reference                 #
# --------------------------------------------------------------------------- #
def _qis_reference(Y: pd.DataFrame, k=None):
    """Verbatim Ledoit-Wolf QIS (pandas) -- used only to validate the port."""
    import math

    N, p = Y.shape[0], Y.shape[1]
    if k is None or math.isnan(k):
        Y = Y.sub(Y.mean(axis=0), axis=1)
        k = 1
    n = N - k
    c = p / n
    sample = pd.DataFrame(np.matmul(Y.T.to_numpy(), Y.to_numpy())) / n
    sample = (sample + sample.T) / 2
    lambda1, u = np.linalg.eig(sample)
    lambda1 = lambda1.real
    u = u.real
    lambda1 = lambda1.real.clip(min=0)
    dfu = pd.DataFrame(u, columns=lambda1)
    dfu.sort_index(axis=1, inplace=True)
    lambda1 = dfu.columns
    h = (min(c ** 2, 1 / c ** 2) ** 0.35) / p ** 0.35
    invlambda = 1 / lambda1[max(1, p - n + 1) - 1 : p]
    dfl = pd.DataFrame()
    dfl["lambda"] = invlambda
    Lj = dfl[np.repeat(dfl.columns.values, min(p, n))]
    Lj = pd.DataFrame(Lj.to_numpy())
    Lj_i = Lj.subtract(Lj.T)
    theta = Lj.multiply(Lj_i).div(Lj_i.multiply(Lj_i).add(Lj.multiply(Lj) * h ** 2)).mean(axis=0)
    Htheta = Lj.multiply(Lj * h).div(Lj_i.multiply(Lj_i).add(Lj.multiply(Lj) * h ** 2)).mean(axis=0)
    Atheta2 = theta ** 2 + Htheta ** 2
    if p <= n:
        delta = 1 / ((1 - c) ** 2 * invlambda + 2 * c * (1 - c) * invlambda * theta + c ** 2 * invlambda * Atheta2)
        delta = delta.to_numpy()
    else:
        delta0 = 1 / ((c - 1) * np.mean(invlambda.to_numpy()))
        delta = np.repeat(delta0, p - n)
        delta = np.concatenate((delta, 1 / (invlambda * Atheta2)), axis=None)
    deltaQIS = delta * (sum(lambda1) / sum(delta))
    temp1 = dfu.to_numpy()
    temp2 = np.diag(deltaQIS)
    temp3 = dfu.T.to_numpy().conjugate()
    return np.matmul(np.matmul(temp1, temp2), temp3)


def selftest():
    X = RNG.standard_normal((300, 80))
    a = nonlinear_shrinkage(X)
    b = _qis_reference(pd.DataFrame(X))
    err = np.abs(a - b).max()
    assert err < 1e-8, f"port mismatch: {err}"
    print(f"[selftest] NumPy QIS matches reference (max abs diff {err:.2e})")


# --------------------------------------------------------------------------- #
# plotting                                                                    #
# --------------------------------------------------------------------------- #
def plot_spectrum(eigvals, q, sigma2, lam_plus, path):
    """Eigenvalue histogram with the MP density overlaid + signal markers."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # left: full spectrum (log y) so the few huge signal eigenvalues are visible
    ax1.hist(eigvals, bins=120, density=True, color="#4c72b0", alpha=0.7,
             label="empirical eigenvalues")
    xs = np.linspace(eigvals.min(), eigvals.max(), 2000)
    ax1.plot(xs, mp_pdf(xs, q, sigma2), "r-", lw=2, label="Marchenko-Pastur")
    ax1.axvline(lam_plus, color="k", ls="--", lw=1.5, label=fr"$\lambda_+={lam_plus:.2f}$")
    ax1.set_yscale("log")
    ax1.set_xlabel("eigenvalue"); ax1.set_ylabel("density (log)")
    ax1.set_title("Full spectrum vs MP"); ax1.legend()

    # right: zoom into the noise bulk where the MP fit lives
    bulk = eigvals[eigvals <= lam_plus * 1.5]
    ax2.hist(bulk, bins=80, density=True, color="#4c72b0", alpha=0.7,
             label="empirical (bulk)")
    xs = np.linspace(bulk.min(), lam_plus * 1.5, 2000)
    ax2.plot(xs, mp_pdf(xs, q, sigma2), "r-", lw=2, label="Marchenko-Pastur")
    ax2.axvline(lam_plus, color="k", ls="--", lw=1.5, label=fr"$\lambda_+={lam_plus:.2f}$")
    ax2.set_xlabel("eigenvalue"); ax2.set_ylabel("density")
    ax2.set_title(fr"Noise bulk ($\sigma^2={sigma2:.3f}$, $q={q:.3f}$)"); ax2.legend()

    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    print(f"[plot] {path}")


def cluster_order(corr: np.ndarray) -> np.ndarray:
    """Leaf order from hierarchical clustering, so sector blocks line up."""
    from scipy.cluster.hierarchy import linkage, leaves_list
    from scipy.spatial.distance import squareform

    dist = np.sqrt(np.clip(2 * (1 - corr), 0, None))   # correlation distance
    np.fill_diagonal(dist, 0.0)
    Z = linkage(squareform(dist, checks=False), method="average")
    return leaves_list(Z)


def plot_heatmaps(orig, clipped, shrunk, path):
    """Side-by-side correlation heatmaps: original / clipped / shrunk.

    All three share one clustering order (computed on the original matrix) so
    sector blocks align and the noise reduction off the blocks is visible.
    """
    order = cluster_order(orig)
    reorder = lambda M: M[np.ix_(order, order)]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    titles = ["Original (sample)", "RMT clipped", "Nonlinear shrinkage"]
    for ax, M, t in zip(axes, [orig, clipped, shrunk], titles):
        sns.heatmap(reorder(M), ax=ax, cmap="coolwarm", center=0, vmin=-0.4, vmax=0.8,
                    square=True, cbar_kws={"shrink": 0.7}, xticklabels=False,
                    yticklabels=False)
        ax.set_title(t)
    fig.suptitle("Correlation matrices before / after cleaning", y=1.02, fontsize=14)
    fig.tight_layout(); fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"[plot] {path}")


def plot_pca(orig, clipped, shrunk, path):
    """Cumulative explained variance from each correlation matrix's spectrum."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for M, lab, c in [(orig, "original", "#4c72b0"),
                      (clipped, "clipped", "#dd8452"),
                      (shrunk, "shrinkage", "#55a868")]:
        ev = np.sort(np.linalg.eigvalsh(M))[::-1]
        ax.plot(np.arange(1, len(ev) + 1), np.cumsum(ev) / ev.sum(),
                label=lab, color=c, lw=2)
    ax.set_xlabel("number of components"); ax.set_ylabel("cumulative explained variance")
    ax.set_title("PCA explained variance"); ax.set_xlim(0, 60); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    print(f"[plot] {path}")


def plot_weights(w_sample, w_clean, tickers, path):
    """Min-variance weight distribution: sample cov vs cleaned cov."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.hist(w_sample, bins=60, alpha=0.6, label="sample cov", color="#c44e52")
    ax1.hist(w_clean, bins=60, alpha=0.6, label="cleaned cov", color="#55a868")
    ax1.axvline(0, color="k", lw=0.8)
    ax1.set_xlabel("portfolio weight"); ax1.set_ylabel("count")
    ax1.set_title("Min-variance weight distribution"); ax1.legend()

    idx = np.argsort(w_sample)
    ax2.plot(np.array(w_sample)[idx], label="sample cov", color="#c44e52")
    ax2.plot(np.array(w_clean)[idx], label="cleaned cov", color="#55a868")
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_xlabel("asset (sorted by sample weight)"); ax2.set_ylabel("weight")
    ax2.set_title("Sorted min-variance weights"); ax2.legend()

    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    print(f"[plot] {path}")


# --------------------------------------------------------------------------- #
# main                                                                        #
# --------------------------------------------------------------------------- #
def main():
    selftest()

    rets = get_returns()
    T, N = rets.shape
    q = N / T
    tickers = rets.columns.tolist()

    # ---- sample correlation & its spectrum -------------------------------- #
    corr = rets.corr().values
    eigvals = np.linalg.eigvalsh(corr)            # ascending, real (symmetric)
    sigma2, lam_plus = fit_mp_edge(eigvals, q)
    n_signal = int((eigvals > lam_plus).sum())

    print("\n========== Random Matrix Theory summary ==========")
    print(f"N assets                 : {N}")
    print(f"T observations           : {T}")
    print(f"q = N/T                  : {q:.4f}")
    print(f"fitted noise sigma^2     : {sigma2:.4f}")
    print(f"MP upper edge lambda_+   : {lam_plus:.4f}")
    print(f"MP lower edge lambda_-   : {sigma2*(1-np.sqrt(q))**2:.4f}")
    print(f"signal eigenvalues (> +) : {n_signal}")
    print(f"noise  eigenvalues (<=+) : {N - n_signal}")
    print(f"largest eigenvalue       : {eigvals.max():.2f}  (market mode)")

    # ---- clean two ways --------------------------------------------------- #
    corr_clip, clip_info = clip_clean(corr, q)
    corr_shrink = shrink_corr(rets)

    # ---- condition numbers ------------------------------------------------ #
    def cond(M):
        ev = np.linalg.eigvalsh(M)
        return ev.max() / max(ev.min(), 1e-12)

    print("\n========== Condition number (lambda_max / lambda_min) ==========")
    print(f"{'matrix':<22}{'cond number':>16}")
    print(f"{'original':<22}{cond(corr):>16.1f}")
    print(f"{'RMT clipped':<22}{cond(corr_clip):>16.1f}")
    print(f"{'nonlinear shrinkage':<22}{cond(corr_shrink):>16.1f}")

    # ---- min-variance portfolios (use covariance, not correlation) -------- #
    sample_cov = rets.cov().values
    clean_cov = nonlinear_shrinkage(rets.values, demean=True)
    w_sample = min_variance_weights(sample_cov)
    w_clean = min_variance_weights(clean_cov)

    def port_stats(w):
        return dict(
            gross=np.abs(w).sum(),              # gross leverage (sum |w|)
            short=-w[w < 0].sum(),              # total short exposure
            max_w=np.abs(w).max(),              # largest single bet
            n_eff=1.0 / np.sum(w ** 2),         # effective number of names
        )

    ss, sc = port_stats(w_sample), port_stats(w_clean)
    print("\n========== Min-variance portfolio diagnostics ==========")
    print(f"{'metric':<26}{'sample cov':>14}{'cleaned cov':>14}")
    for key, lab in [("gross", "gross leverage |w|"),
                     ("short", "total short"),
                     ("max_w", "max abs weight"),
                     ("n_eff", "effective # names")]:
        print(f"{lab:<26}{ss[key]:>14.3f}{sc[key]:>14.3f}")

    # ---- figures ---------------------------------------------------------- #
    print()
    plot_spectrum(eigvals, q, sigma2, lam_plus, os.path.join(FIG_DIR, "1_spectrum_mp.png"))
    plot_heatmaps(corr, corr_clip, corr_shrink, os.path.join(FIG_DIR, "2_heatmaps.png"))
    plot_pca(corr, corr_clip, corr_shrink, os.path.join(FIG_DIR, "3_pca_variance.png"))
    plot_weights(w_sample, w_clean, tickers, os.path.join(FIG_DIR, "4_portfolio_weights.png"))

    print("\nDone. Figures written to:", FIG_DIR)


if __name__ == "__main__":
    main()
