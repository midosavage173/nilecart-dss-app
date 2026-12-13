"""
Decision Support System (DSS) Interactive Web Application
Course: Decision Support Systems (2026-2027)
Case Study: NileCart Express — 3PL Last-Mile Shipping Partner Selection (Egypt)
Techniques: Weighted Decision Matrix (Lec 4) + TOPSIS (Lec 7) + Optional AHP Weight Calculator (Lec 6)
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from algorithms.ahp import compute_ahp_weights
from algorithms.decision_matrix import run_weighted_decision_matrix
from algorithms.topsis import run_topsis
from data.case_study import get_default_case_study


st.set_page_config(
    page_title="NileCart DSS | Multi-Criteria Decision Support System",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom clean styling
st.markdown(
    """
    <style>
    .main-banner {
        background: linear-gradient(135deg, #0F2942 0%, #1B4965 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        color: #FFFFFF;
        margin-bottom: 1.2rem;
    }
    .main-banner h1 {
        color: #FFFFFF;
        margin: 0 0 0.3rem 0;
        font-size: 1.75rem;
    }
    .main-banner p {
        color: #DCE8F2;
        margin: 0;
        font-size: 0.98rem;
    }
    .section-header {
        background-color: #F0F4F8;
        border-left: 5px solid #1B4965;
        padding: 0.55rem 1rem;
        border-radius: 6px;
        margin: 1.2rem 0 0.8rem 0;
        font-weight: 700;
        color: #0F2942;
        font-size: 1.15rem;
    }
    .winner-card {
        background-color: #EDF7ED;
        border: 1px solid #81C784;
        border-left: 6px solid #2E7D32;
        padding: 1rem 1.2rem;
        border-radius: 8px;
        color: #1B3B1E;
    }
    .insight-card {
        background-color: #FFF8E7;
        border: 1px solid #FFD54F;
        border-left: 6px solid #F57C00;
        padding: 1rem 1.2rem;
        border-radius: 8px;
        color: #3E2723;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_state_from_defaults():
    defaults = get_default_case_study()
    st.session_state["company_name"] = defaults["company_name"]
    st.session_state["problem_description"] = defaults["problem_description"]
    st.session_state["alternatives"] = list(defaults["alternatives"])
    st.session_state["criteria_meta"] = defaults["criteria_meta"].copy()
    st.session_state["raw_matrix"] = defaults["raw_matrix"].copy()
    st.session_state["dm_scores"] = defaults["dm_scores"].copy()
    st.session_state["ahp_pairwise"] = defaults["ahp_pairwise"].copy()
    st.session_state["calculated"] = True


if "company_name" not in st.session_state:
    init_state_from_defaults()


# ------------------------------------------------------------------------------
# SIDEBAR: TEAM ROSTER, DEMO CONTROLS & COURSE METADATA
# ------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎓 DSS Project (2026–2027)")
    st.caption("Build Your Own Decision Support System")

    if st.button("🔄 Load NileCart Case Study Defaults", use_container_width=True):
        init_state_from_defaults()
        st.rerun()

    st.divider()
    st.markdown("### 👥 Project Team Members")
    team_df = pd.DataFrame(
        [
            {"Name": "Mohamed Mamdouh Mohamed Ahmed Ahmed Sabra", "Seat No.": "29682"},
            {"Name": "Fares Hesham Gaber Abdelmageed Ahmed", "Seat No.": "29666"},
            {"Name": "Mohamed Ahmed Abdelhameed Ahmed", "Seat No.": "29675"},
            {"Name": "Fares Mohamed Saeed Abdo", "Seat No.": "29665"},
            {"Name": "Ezzeldin Atef Zedan", "Seat No.": "29658"},
            {"Name": "Hana Amgad Alaa Eldin Ali Baleegh", "Seat No.": "29714"},
        ]
    )
    st.dataframe(team_df, hide_index=True, use_container_width=True)

    st.divider()
    st.markdown("### 🧮 Applied Course Techniques")
    st.markdown(
        """
        1. **Weighted Decision Matrix** *(Lecture 4)* — Linear weighted scoring on a 1–5 scale.
        2. **TOPSIS** *(Lecture 7)* — Euclidean closeness ($C_i$) to Ideal ($A^+$) & Anti-Ideal ($A^-$).
        3. **Optional AHP Calculator** *(Lecture 6)* — Pairwise weights with $CR < 0.10$ check.
        """
    )


# ------------------------------------------------------------------------------
# TOP BANNER
# ------------------------------------------------------------------------------
st.markdown(
    """
    <div class="main-banner">
        <h1>📦 Interactive Multi-Criteria Decision Support System (DSS)</h1>
        <p>From Business Problems to Intelligent Decisions — Comparing Weighted Decision Matrix &amp; TOPSIS</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# SECTION A: PROBLEM DEFINITION
# ==============================================================================
st.markdown('<div class="section-header">A. Problem Definition</div>', unsafe_allow_html=True)

col_a1, col_a2 = st.columns([1.3, 1.0])
with col_a1:
    company_name = st.text_input(
        "Company / Organization Name",
        value=st.session_state["company_name"],
    )
    st.session_state["company_name"] = company_name

    problem_description = st.text_area(
        "Business Problem Description",
        value=st.session_state["problem_description"],
        height=115,
    )
    st.session_state["problem_description"] = problem_description

with col_a2:
    current_alts = st.session_state["alternatives"]
    num_alts = st.number_input(
        "Number of Alternatives",
        min_value=2,
        max_value=8,
        value=len(current_alts),
        step=1,
    )

    updated_alts = []
    for idx in range(int(num_alts)):
        default_label = current_alts[idx] if idx < len(current_alts) else f"Alternative {idx + 1}"
        alt_name = st.text_input(
            f"Alternative {idx + 1} Name",
            value=default_label,
            key=f"alt_name_input_{idx}",
        )
        updated_alts.append(alt_name.strip() or f"Alternative {idx + 1}")

    # Synchronize matrices if alternative names or count changed
    if updated_alts != st.session_state["alternatives"]:
        old_raw = st.session_state["raw_matrix"]
        old_dm = st.session_state["dm_scores"]
        cols = st.session_state["criteria_meta"]["Criterion"].tolist()

        new_raw_rows = []
        new_dm_rows = []
        for idx, name in enumerate(updated_alts):
            if idx < len(old_raw):
                new_raw_rows.append(old_raw.iloc[idx].values)
                new_dm_rows.append(old_dm.iloc[idx].values)
            else:
                new_raw_rows.append(old_raw.mean(axis=0).round(2).values)
                new_dm_rows.append(np.full(len(cols), 3.0))

        st.session_state["alternatives"] = updated_alts
        st.session_state["raw_matrix"] = pd.DataFrame(new_raw_rows, index=updated_alts, columns=cols)
        st.session_state["dm_scores"] = pd.DataFrame(new_dm_rows, index=updated_alts, columns=cols)


# ==============================================================================
# SECTION B: DATA INPUT (CRITERIA, WEIGHTS, RAW METRICS & 1-5 SCORES)
# ==============================================================================
st.markdown('<div class="section-header">B. Data Input (Criteria, Weights &amp; Performance Data)</div>', unsafe_allow_html=True)

st.markdown("**1. Decision Criteria, Optimization Direction (`cost` vs. `benefit`), and Weights**")
edited_criteria = st.data_editor(
    st.session_state["criteria_meta"],
    num_rows="fixed",
    use_container_width=True,
    hide_index=True,
    column_config={
        "Criterion": st.column_config.TextColumn("Criterion Name", required=True),
        "Type": st.column_config.SelectboxColumn(
            "Direction (Cost / Benefit)",
            options=["cost", "benefit"],
            required=True,
        ),
        "Weight": st.column_config.NumberColumn(
            "Weight (w_j)",
            min_value=0.01,
            max_value=100.0,
            step=0.05,
            format="%.4f",
            required=True,
        ),
        "Description": st.column_config.TextColumn("Operational Meaning"),
    },
    key="criteria_editor",
)
st.session_state["criteria_meta"] = edited_criteria

raw_weights = edited_criteria["Weight"].to_numpy(dtype=float)
weight_sum = float(raw_weights.sum())
norm_weights = raw_weights / weight_sum if weight_sum > 0 else raw_weights
criteria_names = edited_criteria["Criterion"].tolist()
criteria_types = edited_criteria["Type"].tolist()

if abs(weight_sum - 1.0) > 1e-3:
    st.info(
        f"Current raw weight sum = **{weight_sum:.4f}**. The DSS automatically normalizes weights so $\sum w_j = 1.0000$: "
        + ", ".join([f"{c}: {w:.4f}" for c, w in zip(criteria_names, norm_weights)])
    )
else:
    st.success("Criteria weights sum cleanly to **1.0000** (100%).")

# Optional AHP Pairwise Weight Calculator (Lecture 6)
with st.expander("🧭 Optional: AHP Pairwise Weight Calculator & Consistency Ratio (CR < 0.10) Check (Lecture 6)"):
    st.markdown(
        "Enter pairwise importance comparisons using **Saaty's 1–9 Scale** (upper triangle is enforced symmetrically: $a_{ji} = 1/a_{ij}$)."
    )
    ahp_df = st.session_state["ahp_pairwise"].copy()
    if list(ahp_df.index) != criteria_names:
        ahp_df.index = criteria_names
        ahp_df.columns = criteria_names

    edited_ahp = st.data_editor(
        ahp_df,
        use_container_width=True,
        key="ahp_editor",
    )
    ahp_res = compute_ahp_weights(edited_ahp)
    st.session_state["ahp_pairwise"] = ahp_res["pairwise_df"]

    c_ahp1, c_ahp2, c_ahp3, c_ahp4 = st.columns(4)
    c_ahp1.metric("Principal Eigenvalue (λ_max)", f"{ahp_res['lambda_max']:.4f}")
    c_ahp2.metric("Consistency Index (CI)", f"{ahp_res['CI']:.4f}")
    c_ahp3.metric("Consistency Ratio (CR)", f"{ahp_res['CR']:.4f}")
    c_ahp4.metric("Consistency Status", "✅ Consistent (< 0.10)" if ahp_res["is_consistent"] else "⚠️ Inconsistent (≥ 0.10)")

    ahp_weights_table = pd.DataFrame(
        {
            "Criterion": criteria_names,
            "AHP Derived Weight": np.round(ahp_res["weights"].values, 4),
            "AHP Weight (%)": np.round(ahp_res["weights"].values * 100, 2),
        }
    )
    st.dataframe(ahp_weights_table, hide_index=True, use_container_width=True)

    if st.button("✅ Apply AHP Weights to Decision Matrix & TOPSIS", key="apply_ahp_btn"):
        updated_meta = st.session_state["criteria_meta"].copy()
        updated_meta["Weight"] = np.round(ahp_res["weights"].values, 4)
        st.session_state["criteria_meta"] = updated_meta
        st.rerun()

st.markdown("**2. Alternative Performance Data (Edit Any Value Below)**")
tab_raw, tab_dm = st.tabs(
    [
        "📊 Raw Operational Metrics (Input for TOPSIS)",
        "⭐ Standardized 1–5 Rating Scores (Input for Weighted Decision Matrix)",
    ]
)

with tab_raw:
    st.caption(
        "Enter actual quantitative/operational values (e.g., Cost in EGP, Time in Hours, On-Time %, 1–5 ratings). "
        "TOPSIS automatically handles 'cost' (lower is better) vs. 'benefit' (higher is better)."
    )
    raw_df_current = st.session_state["raw_matrix"].copy()
    raw_df_current.index = st.session_state["alternatives"]
    raw_df_current.columns = criteria_names
    edited_raw = st.data_editor(raw_df_current, use_container_width=True, key="raw_matrix_editor")
    st.session_state["raw_matrix"] = edited_raw

with tab_dm:
    st.caption(
        "Lecture 4 Weighted Decision Matrix scale: **1 = Worst** to **5 = Best**. "
        "For cost or delivery time criteria, cheaper/faster alternatives receive higher scores."
    )
    dm_df_current = st.session_state["dm_scores"].copy()
    dm_df_current.index = st.session_state["alternatives"]
    dm_df_current.columns = criteria_names
    edited_dm = st.data_editor(
        dm_df_current,
        use_container_width=True,
        column_config={
            col: st.column_config.NumberColumn(col, min_value=1.0, max_value=5.0, step=0.5)
            for col in criteria_names
        },
        key="dm_scores_editor",
    )
    st.session_state["dm_scores"] = edited_dm


# ==============================================================================
# SECTION C: APPLY DECISION TECHNIQUES
# ==============================================================================
st.markdown('<div class="section-header">C. Apply Decision Techniques</div>', unsafe_allow_html=True)

col_c1, col_c2, col_c3 = st.columns([1.2, 1.2, 1.0])
with col_c1:
    st.info("**Technique 1:** Weighted Decision Matrix *(Lecture 4 — Linear Additive Scoring)*")
with col_c2:
    st.info("**Technique 2:** TOPSIS *(Lecture 7 — Vector Normalization & Euclidean Distance to $A^+, A^-$)*")
with col_c3:
    if st.button("🚀 Calculate & Update Results", type="primary", use_container_width=True):
        st.session_state["calculated"] = True


# ==============================================================================
# SECTION D: RESULTS & RECOMMENDATION
# ==============================================================================
st.markdown('<div class="section-header">D. Results, Charts &amp; Strategic Recommendation</div>', unsafe_allow_html=True)

if st.session_state.get("calculated", True):
    try:
        dm_results = run_weighted_decision_matrix(
            scores_df=st.session_state["dm_scores"],
            weights=norm_weights,
        )
        topsis_results = run_topsis(
            raw_df=st.session_state["raw_matrix"],
            weights=norm_weights,
            criteria_types=criteria_types,
        )

        # Executive Summary KPI Cards
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        kpi1.metric(
            "Decision Matrix Winner",
            dm_results["best_alternative"],
            f"Score: {dm_results['best_score']:.4f} / 5.00",
        )
        kpi2.metric(
            "TOPSIS Winner",
            topsis_results["best_alternative"],
            f"Closeness Ci: {topsis_results['best_closeness']:.4f}",
        )
        agreement = dm_results["best_alternative"] == topsis_results["best_alternative"]
        kpi3.metric(
            "Top-Choice Consensus",
            "Agreement" if agreement else "Ranking Shift Detected",
            "Same #1 Winner" if agreement else "Linear vs. Euclidean Trade-off",
        )
        kpi4.metric(
            "Evaluated Alternatives",
            f"{len(st.session_state['alternatives'])} Options",
            f"{len(criteria_names)} Weighted Criteria",
        )

        # Side-by-Side Comparison Table
        st.markdown("### 1. Ranking Comparison Between the Two Techniques")
        alts = st.session_state["alternatives"]
        comparison_df = pd.DataFrame(
            {
                "Alternative": alts,
                "DM Weighted Score": [round(float(dm_results["totals_by_alt"][a]), 4) for a in alts],
                "DM Rank": [int(dm_results["ranks_by_alt"][a]) for a in alts],
                "TOPSIS S+ (to Ideal)": [round(float(topsis_results["S_plus"][a]), 4) for a in alts],
                "TOPSIS S- (to Worst)": [round(float(topsis_results["S_minus"][a]), 4) for a in alts],
                "TOPSIS Closeness (Ci)": [round(float(topsis_results["closeness_by_alt"][a]), 4) for a in alts],
                "TOPSIS Rank": [int(topsis_results["ranks_by_alt"][a]) for a in alts],
            }
        ).sort_values(by="TOPSIS Rank")

        st.dataframe(comparison_df, hide_index=True, use_container_width=True)

        # Visual Charts
        st.markdown("### 2. Visual Analysis & Trade-Off Charts")
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            # Normalized 0-100% comparison bar chart
            chart_data = pd.DataFrame(
                {
                    "Alternative": alts * 2,
                    "Method": ["Weighted Decision Matrix (% of Max)"] * len(alts)
                    + ["TOPSIS Closeness Coefficient (Ci %)"] * len(alts),
                    "Normalized Score (%)": [
                        round(float(dm_results["totals_by_alt"][a]) / 5.0 * 100, 2) for a in alts
                    ]
                    + [round(float(topsis_results["closeness_by_alt"][a]) * 100, 2) for a in alts],
                }
            )
            fig_bar = px.bar(
                chart_data,
                x="Alternative",
                y="Normalized Score (%)",
                color="Method",
                barmode="group",
                text="Normalized Score (%)",
                title="Decision Matrix (%) vs. TOPSIS Closeness (Ci %)",
                color_discrete_sequence=["#1B4965", "#2E7D32"],
            )
            fig_bar.update_traces(textposition="outside")
            fig_bar.update_layout(yaxis_range=[0, 108], legend_title_text="")
            st.plotly_chart(fig_bar, use_container_width=True)

        with chart_col2:
            # TOPSIS Separation Distances S+ vs S-
            dist_data = pd.DataFrame(
                {
                    "Alternative": alts * 2,
                    "Distance Type": ["S+ (Distance to Ideal Best — Lower is Better)"] * len(alts)
                    + ["S- (Distance to Anti-Ideal Worst — Higher is Better)"] * len(alts),
                    "Euclidean Distance": [round(float(topsis_results["S_plus"][a]), 4) for a in alts]
                    + [round(float(topsis_results["S_minus"][a]), 4) for a in alts],
                }
            )
            fig_dist = px.bar(
                dist_data,
                x="Alternative",
                y="Euclidean Distance",
                color="Distance Type",
                barmode="group",
                text="Euclidean Distance",
                title="TOPSIS Euclidean Separation Distances (S+ vs. S-)",
                color_discrete_sequence=["#C62828", "#0277BD"],
            )
            fig_dist.update_traces(textposition="outside")
            fig_dist.update_layout(legend_title_text="")
            st.plotly_chart(fig_dist, use_container_width=True)

        # Stacked Weighted Contribution Chart (Decision Matrix)
        contrib_reset = dm_results["weighted_contributions_df"].reset_index().rename(columns={"index": "Alternative"})
        contrib_melted = contrib_reset.melt(
            id_vars="Alternative",
            var_name="Criterion",
            value_name="Weighted Contribution",
        )
        fig_stack = px.bar(
            contrib_melted,
            x="Alternative",
            y="Weighted Contribution",
            color="Criterion",
            title="Weighted Decision Matrix — Criterion-by-Criterion Score Breakdown",
            barmode="stack",
        )
        st.plotly_chart(fig_stack, use_container_width=True)

        # Expandable Step-by-Step Manual Verification Tables
        st.markdown("### 3. Step-by-Step Manual Verification Tables (Code vs. Hand Calculation)")
        with st.expander("📐 Expand Technique 1 Step-by-Step Tables — Weighted Decision Matrix (Lecture 4)", expanded=False):
            st.markdown("**Step 1: Normalized Criteria Weights ($w_j$)**")
            w_df = pd.DataFrame([np.round(norm_weights, 4)], columns=criteria_names, index=["Normalized Weight (w_j)"])
            st.dataframe(w_df, use_container_width=True)

            st.markdown("**Step 2: Weighted Score Contributions ($w_j \times s_{ij}$)**")
            st.dataframe(dm_results["weighted_contributions_df"].round(4), use_container_width=True)

            st.markdown("**Step 3: Final Weighted Totals & Ranking**")
            st.dataframe(dm_results["summary_df"], hide_index=True, use_container_width=True)

        with st.expander("📐 Expand Technique 2 Step-by-Step Tables — TOPSIS (Lecture 7)", expanded=False):
            st.markdown("**Step 1: Vector Denominators $\sqrt{\sum x_{ij}^2}$**")
            st.dataframe(
                pd.DataFrame([topsis_results["col_norms"].round(4)], index=["Column Norm"]),
                use_container_width=True,
            )

            st.markdown("**Step 2: Normalized Decision Matrix ($r_{ij} = x_{ij} / \sqrt{\sum x_{ij}^2}$)**")
            st.dataframe(topsis_results["normalized_df"].round(4), use_container_width=True)

            st.markdown("**Step 3: Weighted Normalized Matrix ($v_{ij} = w_j \cdot r_{ij}$)**")
            st.dataframe(topsis_results["weighted_normalized_df"].round(4), use_container_width=True)

            st.markdown("**Step 4: Ideal Best ($A^+$) and Ideal Worst ($A^-$) Solutions**")
            st.dataframe(topsis_results["ideal_solutions_df"].round(4), use_container_width=True)

            st.markdown("**Step 5 & 6: Euclidean Separation Measures ($S_i^+, S_i^-$), Closeness ($C_i$), and Final Rank**")
            st.dataframe(topsis_results["summary_df"], hide_index=True, use_container_width=True)

        # Explanation & Managerial Recommendation
        st.markdown("### 4. Explanation of Results & Managerial Recommendation")
        dm_winner = dm_results["best_alternative"]
        topsis_winner = topsis_results["best_alternative"]

        if dm_winner != topsis_winner:
            st.markdown(
                f"""
                <div class="insight-card">
                    <strong>🔍 Why Did the Two Techniques Produce Different Rankings?</strong><br><br>
                    • <strong>Weighted Decision Matrix</strong> ranks <strong>{dm_winner}</strong> #1 (Score: <strong>{dm_results['best_score']:.4f}</strong>) because linear additive scoring is <em>fully compensatory</em>: top scores on high-weight criteria (Cost and Speed) linearly offset a sharp weakness on a lower-weight criterion (Damage &amp; Returns Handling).<br>
                    • <strong>TOPSIS</strong> ranks <strong>{topsis_winner}</strong> #1 (Closeness <em>C<sub>i</sub></em> = <strong>{topsis_results['best_closeness']:.4f}</strong>) because Euclidean distance squares criterion deviations from the Ideal Solution (<em>A<sup>+</sup></em>). Any severe single-criterion gap is penalized disproportionately, rewarding balanced, consistent performance across all five operational dimensions.
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write("")
            st.markdown(
                f"""
                <div class="winner-card">
                    <strong>✅ Recommended Managerial Decision for {company_name}:</strong><br><br>
                    Adopt <strong>{topsis_winner}</strong> as the <strong>primary nationwide 3PL partner</strong> (maximizing overall closeness to the ideal benchmark with balanced SLA reliability and low parcel damage), while optionally allocating standard, non-fragile Greater Cairo shipments to <strong>{dm_winner}</strong> to capture its lower unit shipping cost.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="winner-card">
                    <strong>✅ Consensus Recommendation for {company_name}:</strong><br><br>
                    Both the <strong>Weighted Decision Matrix</strong> (Score: <strong>{dm_results['best_score']:.4f}</strong>) and <strong>TOPSIS</strong> (Closeness <em>C<sub>i</sub></em> = <strong>{topsis_results['best_closeness']:.4f}</strong>) independently identify <strong>{topsis_winner}</strong> as the #1 optimal choice, confirming strong robustness across linear and Euclidean evaluation models.
                </div>
                """,
                unsafe_allow_html=True,
            )

    except Exception as exc:
        st.error(f"Calculation Error: {exc}")
