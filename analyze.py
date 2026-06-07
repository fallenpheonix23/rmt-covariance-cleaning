"""
Effectiveness analysis: does RMT cleaning actually help OUT OF SAMPLE?

The sample covariance always minimises IN-sample portfolio variance by
construction -- that is exactly why it overfits.  The honest test is:
estimate weights on a training window, then measure REALISED volatility on a
disjoint test window.  We compare equal-weight, sample cov, RMT clipping and
nonlinear shrinkage across rolling splits.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import rmt_clean as r

rets = r.get_returns()
R = rets.values
T, N = R.shape
ann = np.sqrt(252)  # annualisation factor for daily vol

def min_var(cov):
    w = np.linalg.solve(cov, np.ones(N))
    return w / w.sum()

def realised_vol(w, X):
    return w @ X.T  # daily portfolio return series

# Rolling walk-forward: estimate on `train` days, test on next `test` days.
train, test = 504, 63  # ~2y train, ~1 quarter test
starts = range(0, T - train - test, test)

rows = {k: [] for k in ["equal", "sample", "clipped", "shrink"]}
insample = {k: [] for k in ["sample", "clipped", "shrink"]}

for s in starts:
    tr = R[s:s + train]
    te = R[s + train:s + train + test]
    q = N / train

    cov_sample = np.cov(tr, rowvar=False)
    corr = np.corrcoef(tr, rowvar=False)
    std = tr.std(axis=0, ddof=1)

    # clipped covariance: clean correlation, then rescale by sample stds
    corr_clip, _ = r.clip_clean(corr, q)
    cov_clip = corr_clip * np.outer(std, std)
    cov_shrink = r.nonlinear_shrinkage(tr, demean=True)

    weights = {
        "equal":   np.ones(N) / N,
        "sample":  min_var(cov_sample),
        "clipped": min_var(cov_clip),
        "shrink":  min_var(cov_shrink),
    }
    for k, w in weights.items():
        rows[k].append(realised_vol(w, te))
        if k != "equal":
            insample[k].append(realised_vol(w, tr))

print(f"\nWalk-forward: {len(list(starts))} windows, "
      f"train={train}d test={test}d, N={N}\n")
print(f"{'strategy':<12}{'OOS vol(ann)':>14}{'IS vol(ann)':>14}{'IS/OOS':>9}{'gross |w|':>11}")

# recompute gross leverage on the full sample for a representative number
def gross(cov):
    w = min_var(cov); return np.abs(w).sum()
gl = {
    "sample":  gross(np.cov(R, rowvar=False)),
    "clipped": gross(r.clip_clean(np.corrcoef(R, rowvar=False), N/T)[0]
                     * np.outer(R.std(0,ddof=1), R.std(0,ddof=1))),
    "shrink":  gross(r.nonlinear_shrinkage(R)),
    "equal":   1.0,
}
for k in ["equal", "sample", "clipped", "shrink"]:
    oos = np.concatenate(rows[k]).std() * ann
    if k == "equal":
        print(f"{k:<12}{oos:>14.4f}{'--':>14}{'--':>9}{gl[k]:>11.2f}")
    else:
        is_ = np.concatenate(insample[k]).std() * ann
        print(f"{k:<12}{oos:>14.4f}{is_:>14.4f}{is_/oos:>9.2f}{gl[k]:>11.2f}")

print("\nLower OOS vol = better risk control. IS/OOS << 1 = overfitting "
      "(portfolio looks safe in-sample, is risky live).")
