"""Weighted Decision Matrix Implementation (Course Lecture 4)."""

import numpy as np
import pandas as pd


def run_weighted_decision_matrix(
    scores_df: pd.DataFrame,
    weights: np.ndarray,
) -> dict:
    """
    Compute Weighted Decision Matrix scores and rankings.

    Formula (Lecture 4):
        Weighted Score_i = sum_j (w_j * s_ij)
    where s_ij is the 1-5 rating of alternative i on criterion j (1=worst, 5=best)
    and w_j is the normalized criterion weight (sum w_j = 1).
    """
    w = np.asarray(weights, dtype=float)
    if w.sum() <= 0:
        raise ValueError("Sum of criteria weights must be greater than zero.")
    w_norm = w / w.sum()

    scores = scores_df.to_numpy(dtype=float)
    weighted_contributions = scores * w_norm
    total_scores = weighted_contributions.sum(axis=1)

    ranks = (
        pd.Series(total_scores, index=scores_df.index)
        .rank(ascending=False, method="min")
        .astype(int)
    )

    contrib_df = pd.DataFrame(
        weighted_contributions,
        index=scores_df.index,
        columns=scores_df.columns,
    )

    summary_df = pd.DataFrame(
        {
            "Alternative": scores_df.index,
            "Weighted Score (Max 5.00)": np.round(total_scores, 4),
            "Score (%)": np.round((total_scores / 5.0) * 100.0, 2),
            "DM Rank": ranks.values,
        }
    ).sort_values(by=["DM Rank", "Weighted Score (Max 5.00)"], ascending=[True, False])

    best_alt = summary_df.iloc[0]["Alternative"]
    best_score = float(summary_df.iloc[0]["Weighted Score (Max 5.00)"])

    return {
        "normalized_weights": w_norm,
        "raw_scores_df": scores_df.copy(),
        "weighted_contributions_df": contrib_df,
        "summary_df": summary_df.reset_index(drop=True),
        "totals_by_alt": pd.Series(total_scores, index=scores_df.index),
        "ranks_by_alt": ranks,
        "best_alternative": best_alt,
        "best_score": best_score,
    }
