"""Core statistics: how much of a daily (or weekly) community average is signal, and how many posts are needed.

Model for post i on day d:   y_di = mu + a_d + e_di,   Var(a_d) = s2_day,  Var(e_di) = s2_post
ICC (one post)            =   s2_day / (s2_day + s2_post)
Reliability of a mean of n posts:  R(n) = n*ICC / (1 + (n-1)*ICC)        (Spearman-Brown)
Posts needed for reliability R:    n(R) = R/(1-R) * (1-ICC)/ICC
"""

import numpy as np, pandas as pd
from scipy.stats import f as Fdist


def anova(v, g, conf=0.95):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    v = v[ok]
    g = np.unique(np.asarray(g)[ok], return_inverse=True)[1]
    n = np.bincount(g).astype(float)
    S = np.bincount(g, v)
    k = len(n)
    N = n.sum()
    m = S / n
    msw = (np.bincount(g, (v - m[g]) ** 2).sum()) / (N - k)
    msb = (n * (m - v.mean()) ** 2).sum() / (k - 1)
    n0 = (N - (n**2).sum() / N) / (k - 1)
    F = msb / msw
    a = (1 - conf) / 2
    FL = F / Fdist.ppf(1 - a, k - 1, N - k)
    FU = F / Fdist.ppf(a, k - 1, N - k)  # exact when balanced, close otherwise
    icc = lambda x: (x - 1) / (x - 1 + n0)
    rel = lambda x: 1 - 1 / x
    return dict(
        k=k,
        N=int(N),
        n_per_day=n0,
        F=F,
        p=Fdist.sf(F, k - 1, N - k),
        icc=icc(F),
        icc_lo=icc(FL),
        icc_hi=icc(FU),
        rel=rel(F),
        rel_lo=rel(FL),
        rel_hi=rel(FU),
    )


def reliability(n, icc):
    return n * icc / (1 + (n - 1) * icc)


def posts_needed(icc, R=0.8):
    return np.where(
        np.asarray(icc) > 0, R / (1 - R) * (1 - np.asarray(icc)) / np.where(np.asarray(icc) > 0, icc, 1), np.inf
    )


def split_half(v, g, B=200, seed=0):
    """Average correlation between two random halves of each day's posts, stepped up to full length (Spearman-Brown)."""
    rng = np.random.default_rng(seed)
    v = np.asarray(v, float)
    g = np.unique(np.asarray(g), return_inverse=True)[1]
    k = g.max() + 1
    r = []
    o = np.argsort(g, kind="stable")
    v, g = v[o], g[o]
    n = np.bincount(g)
    start = np.r_[0, np.cumsum(n)[:-1]]
    for _ in range(B):
        rk = np.lexsort((rng.random(len(v)), g))
        h = (np.arange(len(v)) - start[g]) % 2  # alternate after shuffling within day
        a = np.bincount(g[rk][h == 0], v[rk][h == 0], k) / np.maximum(np.bincount(g[rk][h == 0], minlength=k), 1)
        b = np.bincount(g[rk][h == 1], v[rk][h == 1], k) / np.maximum(np.bincount(g[rk][h == 1], minlength=k), 1)
        ok = n >= 2
        r.append(np.corrcoef(a[ok], b[ok])[0, 1])
    r = np.mean(r)
    return r, 2 * r / (1 + r)
