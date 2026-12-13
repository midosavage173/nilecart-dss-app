"""TOPSIS (Technique for Order of Preference by Similarity to Ideal Solution) — Lecture 7."""

import numpy as np
import pandas as pd


def run_topsis(
    raw_df: pd.DataFrame,
    weights: np.ndarray,
    criteria_types: list[str],
) -> dict:
    """
    Execute TOPSIS step-by-step and return all intermediate matrices for manual verification.

    Steps (Lecture 7):
      1. Decision Matrix X = [x_ij]
      2. Vector Normalization: r_ij = x_ij / sqrt(sum_i x_ij^2)
      3. Weighted Normalized Matrix: v_ij = w_j * r_ij
      4. Ideal Best (A+) and Ideal Worst (A-):
           - Benefit: v_j+ = max_i v_ij, v_j- = min_i v_ij
           - Cost:    v_j+ = min_i v_ij, v_j- = max_i v_ij
      5. Euclidean Distances:
           S_i+ = sqrt(sum_j (v_ij - v_j+)^2)
           S_i- = sqrt(sum_j (v_ij - v_j-)^2)
      6. Relative Closeness Coefficient:
           C_i = S_i- / (S_i+ + S_i-)
      7. Rank alternatives descending by C_i.
    """
    X = raw_df.to_numpy(dtype=float)
    w = np.asarray(weights, dtype=float)
    if w.sum() <= 0:
        raise ValueError("Sum of criteria weights must be greater than zero.")
    w_norm = w / w.sum()

    # Step 2: Vector Normalization
    col_norms = np.sqrt((X ** 2).sum(axis=0))
    if np.any(col_norms == 0):
        raise ValueError("A criterion column cannot be all zeros in TOPSIS vector normalization.")
    R = X / col_norms

    # Step 3: Weighted Normalized Matrix
    V = R * w_norm

    # Step 4: Ideal Best (A+) and Ideal Worst (A-)
    n_criteria = X.shape[1]
    A_plus = np.zeros(n_criteria, dtype=float)
    A_minus = np.zeros(n_criteria, dtype=float)

    for j, ctype in enumerate(criteria_types):
        if str(ctype).strip().lower() == "benefit":
            A_plus[j] = V[:, j].max()
            A_minus[j] = V[:, j].min()
        else:
            A_plus[j] = V[:, j].min()
            A_minus[j] = V[:, j].max()

    # Step 5: Euclidean Separation Measures
    S_plus = np.sqrt(((V - A_plus) ** 2).sum(axis=1))
    S_minus = np.sqrt(((V - A_minus) ** 2).sum(axis=1))

    # Step 6: Relative Closeness to Ideal Solution
    denom = S_plus + S_minus
    C_i = np.where(denom > 0, S_minus / denom, 0.0)

    ranks = (
        pd.Series(C_i, index=raw_df.index)
        .rank(ascending=False, method="min")
        .astype(int)
    )

    norm_df = pd.DataFrame(R, index=raw_df.index, columns=raw_df.columns)
    weighted_norm_df = pd.DataFrame(V, index=raw_df.index, columns=raw_df.columns)
    ideal_df = pd.DataFrame(
        [A_plus, A_minus],
        index=["A+ (Ideal Best)", "A- (Ideal Worst)"],
        columns=raw_df.columns,
    )

    summary_df = pd.DataFrame(
        {
            "Alternative": raw_df.index,
            "S+ (Dist to Ideal)": np.round(S_plus, 4),
            "S- (Dist to Anti-Ideal)": np.round(S_minus, 4),
            "Closeness (Ci)": np.round(C_i, 4),
            "TOPSIS Rank": ranks.values,
        }
    ).sort_values(by=["TOPSIS Rank", "Closeness (Ci)"], ascending=[True, False])

    best_alt = summary_df.iloc[0]["Alternative"]
    best_ci = float(summary_df.iloc[0]["Closeness (Ci)"])

    return {
        "normalized_weights": w_norm,
        "col_norms": pd.Series(col_norms, index=raw_df.columns),
        "normalized_df": norm_df,
        "weighted_normalized_df": weighted_norm_df,
        "ideal_solutions_df": ideal_df,
        "S_plus": pd.Series(S_plus, index=raw_df.index),
        "S_minus": pd.Series(S_minus, index=raw_df.index),
        "closeness_by_alt": pd.Series(C_i, index=raw_df.index),
        "ranks_by_alt": ranks,
        "summary_df": summary_df.reset_index(drop=True),
        "best_alternative": best_alt,
        "best_closeness": best_ci,
    }
