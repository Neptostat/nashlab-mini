from __future__ import annotations
import numpy as np

def best_responses_row(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    pay = A @ y
    mx = pay.max()
    return np.isclose(pay, mx)

def best_responses_col(B: np.ndarray, x: np.ndarray) -> np.ndarray:
    pay = x @ B
    mx = pay.max()
    return np.isclose(pay, mx)

def pure_nash(A: np.ndarray, B: np.ndarray):
    m, n = A.shape
    row_br = np.zeros((n, m), dtype=bool)
    for j in range(n):
        col = A[:, j]
        row_br[j, :] = np.isclose(col, col.max())
    col_br = np.zeros((m, n), dtype=bool)
    for i in range(m):
        row = B[i, :]
        col_br[i, :] = np.isclose(row, row.max())
    eq = []
    for i in range(m):
        for j in range(n):
            if row_br[j, i] and col_br[i, j]:
                eq.append((i, j))
    return eq

def mixed_2x2(A: np.ndarray, B: np.ndarray):
    if A.shape != (2,2) or B.shape != (2,2):
        raise ValueError("mixed_2x2 expects two 2x2 matrices.")
    pures = pure_nash(A, B)
    denom_p = (B[0,0] - B[1,0] - B[0,1] + B[1,1])
    if np.isclose(denom_p, 0):
        p_star = None
    else:
        p_star = (B[1,1] - B[1,0]) / denom_p
    denom_q = (A[0,0] - A[0,1] - A[1,0] + A[1,1])
    if np.isclose(denom_q, 0):
        q_star = None
    else:
        q_star = (A[1,1] - A[0,1]) / denom_q
    def valid(p): return (p is not None) and (p >= -1e-10) and (p <= 1+1e-10)
    mixed = None
    if valid(p_star) and valid(q_star):
        p = float(np.clip(p_star, 0.0, 1.0))
        q = float(np.clip(q_star, 0.0, 1.0))
        x = np.array([p, 1-p])
        y = np.array([q, 1-q])
        if best_responses_row(A, y).any() and best_responses_col(B, x).any():
            mixed = (x, y)
    return {"pure": pures, "mixed": mixed}

def fictitious_play(A: np.ndarray, B: np.ndarray, iters: int = 20000, tol: float = 1e-6, seed: int | None = 0):
    rng = np.random.default_rng(seed)
    m, n = A.shape
    x_counts = np.ones(m)
    y_counts = np.ones(n)
    x = x_counts / x_counts.sum()
    y = y_counts / y_counts.sum()
    for t in range(1, iters + 1):
        br_row = best_responses_row(A, y)
        br_col = best_responses_col(B, x)
        i = rng.choice(np.flatnonzero(br_row))
        j = rng.choice(np.flatnonzero(br_col))
        x_counts[i] += 1
        y_counts[j] += 1
        x_prev, y_prev = x.copy(), y.copy()
        x = x_counts / x_counts.sum()
        y = y_counts / y_counts.sum()
        if np.max(np.abs(x - x_prev)) < tol and np.max(np.abs(y - y_prev)) < tol:
            break
    return x, y
