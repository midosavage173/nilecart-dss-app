"""Analytic Hierarchy Process (AHP) Weight Calculator & Consistency Check — Lecture 6."""

import numpy as np
import pandas as pd

# Random Consistency Index (RI) for n = 1 to 10 (Saaty, Lecture 6)
RI_TABLE = {
    1: 0.00,
    2: 0.00,
    3: 0.58,
    4: 0.90,
    5: 1.12,
    6: 1.24,
    7: 1.32,
    8: 1.41,
    9: 1.45,
    10: 1.49,
}


def compute_ahp_weights(pairwise_df: pd.DataFrame) -> dict:
    """
    Calculate priority weights and Consistency Ratio (CR < 0.10) from a pairwise matrix.
    Enforces reciprocal symmetry (a_ji = 1 / a_ij) from the upper triangle.
    """
    A = pairwise_df.to_numpy(dtype=float).copy()
    n = A.shape[0]
    for i in range(n):
        A[i, i] = 1.0
        for j in range(i + 1, n):
            val = max(float(A[i, j]), 1e-6)
            A[i, j] = val
            A[j, i] = 1.0 / val

    col_sums = A.sum(axis=0)
    norm_matrix = A / col_sums
    weights = norm_matrix.mean(axis=1)

    Aw = A @ weights
    lambda_max = float((Aw / weights).mean())

    if n <= 2:
        ci = 0.0
        ri = 0.0
        cr = 0.0
    else:
        ci = (lambda_max - n) / (n - 1)
        ri = RI_TABLE.get(n, 1.49)
        cr = ci / ri if ri > 0 else 0.0

    repaired_df = pd.DataFrame(A, index=pairwise_df.index, columns=pairwise_df.columns)
    norm_df = pd.DataFrame(norm_matrix, index=pairwise_df.index, columns=pairwise_df.columns)
    weights_series = pd.Series(weights, index=pairwise_df.index, name="AHP Weight")

    return {
        "pairwise_df": repaired_df,
        "normalized_df": norm_df,
        "weights": weights_series,
        "lambda_max": lambda_max,
        "CI": ci,
        "RI": ri,
        "CR": cr,
        "is_consistent": cr < 0.10,
    }
