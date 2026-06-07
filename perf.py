"""Out-of-sample return / vol / Sharpe for each min-variance estimator."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import rmt_clean as r

rets = r.get_returns()
R = rets.values
T, N = R.shape
ann = 252

def min_var(cov):
    w = np.linalg.solve(cov, np.ones(N)); return w / w.sum()

train, test = 504, 63
starts = list(range(0, T - train - test, test))
series = {k: [] for k in ["equal", "sample", "clipped", "shrink"]}

for s in starts:
    tr, te = R[s:s+train], R[s+train:s+train+test]
    q = N / train
    std = tr.std(0, ddof=1)
    cov_sample = np.cov(tr, rowvar=False)
    corr = np.corrcoef(tr, rowvar=False)
    cov_clip = r.clip_clean(corr, q)[0] * np.outer(std, std)
    cov_shrink = r.nonlinear_shrinkage(tr)
    W = {"equal": np.ones(N)/N, "sample": min_var(cov_sample),
         "clipped": min_var(cov_clip), "shrink": min_var(cov_shrink)}
    for k, w in W.items():
        series[k].append(w @ te.T)

print(f"\nWalk-forward OOS: {len(starts)} windows, train={train}d test={test}d, "
      f"N={N}, ~{len(starts)*test/252:.1f}y live  (rf=0)\n")
print(f"{'strategy':<12}{'ann.return':>12}{'ann.vol':>10}{'Sharpe':>9}{'maxDD':>9}")
for k in ["equal", "sample", "clipped", "shrink"]:
    d = np.concatenate(series[k])
    ar = d.mean()*ann; av = d.std()*np.sqrt(ann); sh = ar/av
    eq = np.cumprod(1+d); dd = (eq/np.maximum.accumulate(eq)-1).min()
    print(f"{k:<12}{ar:>12.4f}{av:>10.4f}{sh:>9.2f}{dd:>9.2%}")
