"""Interactive Streamlit Clinical Replay & Doctor-in-the-Loop Anesthesia Monitor."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from anesthesia_aml.config import load_config
from anesthesia_aml.explain import ModelExplainer
from anesthesia_aml.feedback import FeedbackStore
from anesthesia_aml.predict import load_clinical_bundle

st.set_page_config(page_title="Intraoperative Anesthesia Risk Monitor", layout="wide")

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "config.yaml"
FEEDBACK_LOG_PATH = ROOT / "reports" / "clinician_feedback_log.csv"


@st.cache_resource
def load_assets(design: str = "B"):
    config = load_config(CONFIG_PATH)
    processed_dir = ROOT / config["paths"]["processed"]
    df = pd.read_parquet(processed_dir / f"windows_design_{design.lower()}.parquet")

    val_df = df[df["split"] == "validation"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    models_dir = ROOT / "models" / f"design_{design.lower()}"
    bundle = load_clinical_bundle(models_dir, val_df, target_sensitivity=0.80)
    exp_hypo = ModelExplainer(models_dir / "xgboost_hypotension.joblib", bundle.feature_cols)
    exp_desat = ModelExplainer(models_dir / "xgboost_desaturation.joblib", bundle.feature_cols)

    return test_df, bundle, exp_hypo, exp_desat


def main() -> None:
    st.title("Intraoperative Anesthesia Event Forecasting — Clinical Replay")
    st.caption(
        "Calibrated XGBoost + Real-Time SHAP Drivers + Doctor-in-the-Loop Alert Feedback (Design B: New-Onset Prediction)"
    )

    if "feedback_store" not in st.session_state:
        st.session_state.feedback_store = FeedbackStore()

    test_df, bundle, exp_hypo, exp_desat = load_assets("B")

    event_cases = (
        test_df.groupby("case_id")[["hypotension", "desaturation"]]
        .max()
        .assign(any_event=lambda d: d["hypotension"] + d["desaturation"])
        .sort_values("any_event", ascending=False)
        .index.tolist()
    )

    with st.sidebar:
        st.header("Case & Alarm Controls")
        selected_case = st.selectbox("Select Test Surgery (case_id)", event_cases[:150])
        th_hypo = st.slider(
            "Hypotension Alert Threshold", 0.02, 0.80, float(round(bundle.threshold_hypo, 3)), 0.005
        )
        th_desat = st.slider(
            "Desaturation Alert Threshold", 0.001, 0.50, float(round(bundle.threshold_desat, 4)), 0.001
        )
        st.divider()
        st.markdown("**Clinical Definitions (5-min Horizon)**")
        st.markdown("- **Hypotension:** MAP < 65 mmHg for >= 60 s")
        st.markdown("- **Desaturation:** SpO2 < 90% for >= 30 s")

    raw_case = test_df[test_df["case_id"] == selected_case]
    case_df = bundle.score_case(raw_case)

    max_step = len(case_df) - 1
    step_idx = st.slider("Scrub Intraoperative Timeline (Window Index)", 0, max_step, min(15, max_step))
    current_row = case_df.iloc[[step_idx]]
    cur_min = float(current_row["minutes"].iloc[0])
    cur_rh = float(current_row["risk_hypo"].iloc[0])
    cur_rd = float(current_row["risk_desat"].iloc[0])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Elapsed Time", f"{cur_min:.1f} min")
    c2.metric(
        "Current MAP / SpO2",
        f"{current_row['MAP_last'].iloc[0]:.0f} mmHg / {current_row['SpO2_last'].iloc[0]:.0f}%",
    )
    c3.metric(
        "Hypotension Risk (5-min)",
        f"{cur_rh * 100:.1f}%",
        delta="ALERT" if cur_rh >= th_hypo else "Normal",
        delta_color="inverse" if cur_rh >= th_hypo else "normal",
    )
    c4.metric(
        "Desaturation Risk (5-min)",
        f"{cur_rd * 100:.1f}%",
        delta="ALERT" if cur_rd >= th_desat else "Normal",
        delta_color="inverse" if cur_rd >= th_desat else "normal",
    )

    fig, axes = plt.subplots(2, 1, figsize=(11, 5.2), sharex=True)
    vis_df = case_df.iloc[: step_idx + 1]

    ax1 = axes[0]
    ax1.plot(vis_df["minutes"], vis_df["MAP_last"], color="#1f77b4", label="MAP (mmHg)", linewidth=1.8)
    ax1.axhline(65, color="#1f77b4", linestyle="--", alpha=0.5)
    ax1.set_ylabel("MAP (mmHg)", color="#1f77b4")
    ax1_r = ax1.twinx()
    ax1_r.plot(vis_df["minutes"], vis_df["SpO2_last"], color="#2ca02c", label="SpO2 (%)", linewidth=1.8)
    ax1_r.axhline(90, color="#2ca02c", linestyle=":", alpha=0.5)
    ax1_r.set_ylabel("SpO2 (%)", color="#2ca02c")
    ax1_r.set_ylim(80, 102)
    ax1.set_title(f"Case {selected_case} — Physiological Signals & Calibrated 5-Min Forecast")

    ax2 = axes[1]
    ax2.plot(vis_df["minutes"], vis_df["risk_hypo"], color="#d62728", label="Hypotension Risk", linewidth=1.8)
    ax2.axhline(th_hypo, color="#d62728", linestyle="--", alpha=0.6, label="Hypo Alert Threshold")
    ax2.plot(vis_df["minutes"], vis_df["risk_desat"], color="#ff7f0e", label="Desaturation Risk", linewidth=1.8)
    ax2.axhline(th_desat, color="#ff7f0e", linestyle=":", alpha=0.6, label="Desat Alert Threshold")

    hypo_events = vis_df[vis_df["hypotension"] == 1]
    if not hypo_events.empty:
        ax2.scatter(hypo_events["minutes"], hypo_events["risk_hypo"], color="#d62728", s=25, zorder=5, label="True Hypo Onset")
    desat_events = vis_df[vis_df["desaturation"] == 1]
    if not desat_events.empty:
        ax2.scatter(desat_events["minutes"], desat_events["risk_desat"], color="#ff7f0e", s=25, zorder=5, label="True Desat Onset")

    ax2.set_ylabel("Calibrated Probability")
    ax2.set_xlabel("Surgery Time (minutes)")
    ax2.set_xlim(0, max(case_df["minutes"].max(), 5.0))
    ax2.legend(loc="upper left", ncol=3, fontsize=8)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    col_left, col_right = st.columns([1.4, 1.0])
    with col_left:
        st.subheader("Live SHAP Feature Drivers (Current Window)")
        tab_h, tab_d = st.tabs(["Hypotension Drivers", "Desaturation Drivers"])
        with tab_h:
            st.dataframe(exp_hypo.explain_single_row(current_row, top_k=6), use_container_width=True, hide_index=True)
        with tab_d:
            st.dataframe(exp_desat.explain_single_row(current_row, top_k=6), use_container_width=True, hide_index=True)

    with col_right:
        st.subheader("Doctor-in-the-Loop Feedback")
        fb_target = st.selectbox("Target Alert to Review", ["hypotension", "desaturation"])
        fb_score = cur_rh if fb_target == "hypotension" else cur_rd
        b1, b2 = st.columns(2)
        if b1.button("Confirm True Alert", use_container_width=True):
            st.session_state.feedback_store.record(
                selected_case, float(current_row["prediction_time_s"].iloc[0]), fb_target, fb_score, 1
            )
            st.session_state.feedback_store.to_dataframe().to_csv(FEEDBACK_LOG_PATH, index=False)
            st.success("Logged True Alert (label=1)")
        if b2.button("Dismiss False Alarm", use_container_width=True):
            st.session_state.feedback_store.record(
                selected_case, float(current_row["prediction_time_s"].iloc[0]), fb_target, fb_score, 0
            )
            st.session_state.feedback_store.to_dataframe().to_csv(FEEDBACK_LOG_PATH, index=False)
            st.warning("Logged False Alarm (label=0)")

        fb_df = st.session_state.feedback_store.to_dataframe()
        if not fb_df.empty:
            st.dataframe(fb_df.tail(5), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()