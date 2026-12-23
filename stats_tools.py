"""Helper statistics: multiple-testing correction and the Diebold-Yilmaz spillover index."""

import numpy as np


def bh(p):
    p = np.asarray(p)
    o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    r = np.empty_like(q)
    r[o] = np.minimum(q, 1)
    return r


def clean(P):
    P = P.interpolate(limit_direction="both")
    T = len(P)
    Z = np.column_stack([np.ones(T), np.arange(T) / T] + [(P.index.dayofweek == j).astype(float) for j in range(6)])
    X = P.values
    R = X - Z @ np.linalg.lstsq(Z, X, rcond=None)[0]
    return R / R.std(0)


def spillover(X, H=7):
    """Diebold-Yilmaz total spillover index (%) from a VAR(1) with generalised variance decomposition."""
    T, N = X.shape
    Y = X[1:]
    Z = np.column_stack([np.ones(T - 1), X[:-1]])
    B = np.linalg.lstsq(Z, Y, rcond=None)[0]
    U = Y - Z @ B
    S = U.T @ U / (T - 1 - N - 1)
    A = B[1:].T
    F = np.eye(N)
    num = np.zeros((N, N))
    den = np.zeros(N)
    for _ in range(H):
        num += (F @ S) ** 2 / np.diag(S)
        den += np.einsum("ij,jk,ik->i", F, S, F)
        F = A @ F
    th = num / den[:, None]
    th /= th.sum(1, keepdims=True)
    return 100 * (1 - np.trace(th) / N)
