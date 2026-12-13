"""Default Egyptian Business Case Study: NileCart Express 3PL Partner Selection."""

import numpy as np
import pandas as pd


def get_default_case_study():
    """Return all default inputs for NileCart Express (Egypt) 3PL partner selection."""
    company_name = "NileCart Express (نايل كارت إكسبريس) — Cairo & Alexandria, Egypt"
    problem_description = (
        "NileCart Express ships ~45,000 e-commerce orders per month across Greater Cairo, "
        "Alexandria, and the Nile Delta. Over the past two quarters, rising fuel surcharges, "
        "Cash-on-Delivery (COD) settlement delays, and transit damage on fragile items increased "
        "logistics costs by 22% and customer complaints by 18%. Management must select the optimal "
        "primary Third-Party Logistics (3PL) shipping partner across five weighted operational criteria."
    )

    alternatives = [
        "Bosta Logistics",
        "Aramex Egypt",
        "Mylerz Express",
        "R2S Logistics",
    ]

    criteria_meta = pd.DataFrame(
        {
            "Criterion": [
                "Shipping Cost (EGP)",
                "Delivery Time (Hours)",
                "On-Time Delivery (%)",
                "COD Remittance (1-5)",
                "Damage & Returns (1-5)",
            ],
            "Type": ["cost", "cost", "benefit", "benefit", "benefit"],
            "Weight": [0.30, 0.25, 0.20, 0.15, 0.10],
            "Description": [
                "Average last-mile shipping cost per order in EGP (Lower is better)",
                "Average door-to-door delivery time in hours (Lower is better)",
                "Percentage of orders delivered within SLA window (Higher is better)",
                "Speed & reliability of COD cash settlement to NileCart (1=Slow, 5=Fast)",
                "Parcel safety & reverse-logistics return handling quality (1=Poor, 5=Excellent)",
            ],
        }
    )

    # Raw quantitative & operational performance matrix (used by TOPSIS)
    raw_matrix = pd.DataFrame(
        [
            [38.0, 22.0, 92.0, 5.0, 2.0],  # Bosta Logistics
            [58.0, 30.0, 96.0, 4.0, 5.0],  # Aramex Egypt
            [42.0, 24.0, 94.0, 4.0, 4.0],  # Mylerz Express
            [40.0, 36.0, 85.0, 3.0, 3.0],  # R2S Logistics
        ],
        index=alternatives,
        columns=criteria_meta["Criterion"].tolist(),
    )

    # Standardized 1-5 rating scores (used by Weighted Decision Matrix, Lecture 4 scale: 1=worst, 5=best)
    # Note: Cost and Delivery Time are inversely rated so lower cost/time receives a higher score.
    dm_scores = pd.DataFrame(
        [
            [5.0, 5.0, 4.0, 5.0, 2.0],  # Bosta Logistics
            [2.0, 3.0, 5.0, 4.0, 5.0],  # Aramex Egypt
            [4.0, 4.0, 4.0, 4.0, 4.0],  # Mylerz Express
            [4.0, 2.0, 2.0, 3.0, 3.0],  # R2S Logistics
        ],
        index=alternatives,
        columns=criteria_meta["Criterion"].tolist(),
    )

    # Optional AHP 5x5 Pairwise Comparison Matrix (Saaty 1-9 scale, Lecture 6)
    ahp_pairwise = pd.DataFrame(
        [
            [1.0, 2.0, 2.0, 3.0, 4.0],
            [0.5, 1.0, 2.0, 2.0, 3.0],
            [0.5, 0.5, 1.0, 2.0, 3.0],
            [1 / 3, 0.5, 0.5, 1.0, 2.0],
            [0.25, 1 / 3, 1 / 3, 0.5, 1.0],
        ],
        index=criteria_meta["Criterion"].tolist(),
        columns=criteria_meta["Criterion"].tolist(),
    )

    return {
        "company_name": company_name,
        "problem_description": problem_description,
        "alternatives": alternatives,
        "criteria_meta": criteria_meta,
        "raw_matrix": raw_matrix,
        "dm_scores": dm_scores,
        "ahp_pairwise": ahp_pairwise,
    }
