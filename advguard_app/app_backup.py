from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)

import streamlit as st

# --------------------------------------------------
# DATA CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_ROOT / "results"
MODEL_EVALUATION_DIR = RESULTS_DIR / "model_evaluation"

TEST_PREDICTIONS_PATH = (
    MODEL_EVALUATION_DIR / "test_predictions.csv"
)

THRESHOLD_ANALYSIS_PATH = (
    RESULTS_DIR / "threshold_analysis.csv"
)

OPERATING_THRESHOLD = 0.26


@st.cache_data
def load_detector_data():
    predictions = pd.read_csv(TEST_PREDICTIONS_PATH)
    threshold_data = pd.read_csv(THRESHOLD_ANALYSIS_PATH)

    return predictions, threshold_data

# --------------------------------------------------
# DETECTOR ANALYSIS FUNCTIONS
# --------------------------------------------------

def calculate_detector_metrics(predictions):

    y_true = predictions["binary_label"].astype(int)

    y_probability = predictions["detector_probability"]

    y_pred = (
        y_probability >= OPERATING_THRESHOLD
    ).astype(int)

    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1-Score": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(
            y_true, y_probability
        )
    }

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return metrics, tn, fp, fn, tp


def show_detector_metrics(metrics):

    st.markdown("### Detection Performance")

    columns = st.columns(5)

    for column, (name, value) in zip(
        columns, metrics.items()
    ):
        with column:
            st.metric(name, f"{value:.2%}")


def show_confusion_matrix(tn, fp, fn, tp):

    st.markdown("### Confusion Matrix")

    matrix = pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["Actual Clean", "Actual Adversarial"],
        columns=["Predicted Clean", "Predicted Adversarial"]
    )

    fig = px.imshow(
        matrix,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="Blues",
        labels={
            "x": "Predicted Class",
            "y": "Actual Class",
            "color": "Samples"
        }
    )

    fig.update_layout(
        template="plotly_dark",
        height=400
    )

    st.plotly_chart(fig, use_container_width=True)



def show_threshold_analysis(threshold_data):

    st.markdown("### Threshold Analysis")

    required = [
        "threshold", "accuracy", "precision",
        "recall", "f1", "youden_j"
    ]

    df = threshold_data.copy()

    # Ensure numeric values
    for column in required:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    df = (
        df.dropna(subset=required)
        .sort_values("threshold")
    )

    if df.empty:
        st.error("No valid threshold data available.")
        return

    st.caption(
        f"Displaying {len(df)} validation threshold observations."
    )

    fig = go.Figure()

    metrics = [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1-Score"),
        ("youden_j", "Youden's J")
    ]

    for column, label in metrics:

        fig.add_trace(
            go.Scatter(
                x=df["threshold"].tolist(),
                y=df[column].tolist(),
                mode="lines+markers",
                name=label,
                marker=dict(size=5),
                line=dict(width=2),
                hovertemplate=(
                    "Threshold: %{x:.2f}<br>"
                    + label + ": %{y:.3%}<extra></extra>"
                )
            )
        )

    fig.add_vline(
        x=OPERATING_THRESHOLD,
        line_dash="dash",
        line_color="#ff4b4b",
        line_width=2,
        annotation_text="Operating threshold: 0.26",
        annotation_position="top"
    )

    fig.update_layout(
        template="plotly_dark",
        title="Validation Performance Across Detection Thresholds",
        xaxis_title="Detection Threshold",
        yaxis_title="Metric Score",
        xaxis=dict(
            range=[0, 1],
            dtick=0.1
        ),
        yaxis=dict(
            range=[0, 1.05],
            tickformat=".0%"
        ),
        height=550,
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="threshold_analysis_chart"
    )




def show_roc_curve(predictions):

    st.markdown("### Detector ROC Curve")

    df = predictions.copy()

    y_true = pd.to_numeric(
        df["binary_label"], errors="coerce"
    )

    y_probability = pd.to_numeric(
        df["detector_probability"], errors="coerce"
    )

    valid = y_true.notna() & y_probability.notna()

    y_true = y_true[valid].astype(int)
    y_probability = y_probability[valid]

    if y_true.nunique() != 2:
        st.error("ROC curve requires both clean and adversarial samples.")
        return

    fpr, tpr, thresholds = roc_curve(
        y_true, y_probability
    )

    auc = roc_auc_score(y_true, y_probability)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=fpr.tolist(),
            y=tpr.tolist(),
            mode="lines",
            name=f"AdvGuard (AUC = {auc:.4f})",
            line=dict(width=3),
            hovertemplate=(
                "FPR: %{x:.3f}<br>"
                "TPR: %{y:.3f}<extra>AdvGuard</extra>"
            )
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Classifier",
            line=dict(
                dash="dash",
                color="#ff6b6b",
                width=2
            )
        )
    )

    fig.update_layout(
        template="plotly_dark",
        title=f"ROC Curve — Test Set (AUC: {auc:.4f})",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        xaxis=dict(
            range=[0, 1],
            dtick=0.1
        ),
        yaxis=dict(
            range=[0, 1],
            dtick=0.1
        ),
        height=550,
        hovermode="closest",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="detector_roc_chart"
    )


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AdvGuard | Adversarial Defense",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
    .stApp {
        background-color: #0b1120;
        color: #e5e7eb;
    }

    [data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #263244;
    }

    .main-title {
        font-size: 2.2rem;
        font-weight: 750;
        color: #f8fafc;
        margin-bottom: 0;
    }

    .subtitle {
        color: #94a3b8;
        font-size: 0.95rem;
        margin-top: 5px;
    }

    .section-title {
        color: #f1f5f9;
        font-size: 1.35rem;
        font-weight: 650;
        margin-top: 25px;
    }

    .metric-card {
        background: linear-gradient(145deg, #172338, #111b2d);
        border: 1px solid #293950;
        border-radius: 12px;
        padding: 20px;
        min-height: 120px;
    }

    .metric-label {
        color: #94a3b8;
        font-size: 0.85rem;
        margin-bottom: 10px;
    }

    .metric-value {
        color: #f8fafc;
        font-size: 1.8rem;
        font-weight: 700;
    }

    .info-card {
        background-color: #111c2e;
        border: 1px solid #293950;
        border-radius: 10px;
        padding: 18px;
        margin-bottom: 12px;
    }

    div[data-testid="stMetric"] {
        background-color: #172338;
        border: 1px solid #293950;
        padding: 15px;
        border-radius: 10px;
    }

    h1, h2, h3 {
        color: #f8fafc;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.markdown("# 🛡️ AdvGuard")
    st.caption("Adversarial Machine Learning Defense")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Detector Analysis",
            "Classifier Analysis",
            "Purification Analysis",
            "Combined Defense",
            "Research Comparison",
            "Results & Tables"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("### Experiment Configuration")

    st.caption("Dataset: CIFAR-10")
    st.caption("Victim Model: ResNet18")
    st.caption("Operating Threshold: 0.26")
    st.caption("Evaluation Samples: 2,000")

    st.divider()

    st.caption("AdvGuard | Research Project")
    st.caption("Computer Engineering")


# --------------------------------------------------
# REUSABLE COMPONENTS
# --------------------------------------------------

def page_header(title, description):
    st.markdown(
        f'<div class="main-title">{title}</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        f'<div class="subtitle">{description}</div>',
        unsafe_allow_html=True
    )
    st.divider()


def placeholder_section(title, description):
    st.markdown(f"### {title}")
    st.markdown(
        f'<div class="info-card">{description}</div>',
        unsafe_allow_html=True
    )


# --------------------------------------------------
# OVERVIEW PAGE
# --------------------------------------------------

if page == "Overview":

    page_header(
        "AdvGuard Overview",
        "An adversarial machine learning framework for detecting, "
        "protecting against and purifying adversarial inputs."
    )

    st.markdown("### System Overview")

    st.markdown("""
    AdvGuard integrates three major defense components:

    1. **Adversarial Detection** — identifies potentially adversarial inputs.
    2. **Protected Classification** — improves classification robustness.
    3. **Input Purification** — reconstructs inputs before classification.
    """)

    st.markdown("### Experiment Configuration")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Dataset", "CIFAR-10")

    with col2:
        st.metric("Victim Architecture", "ResNet18")

    with col3:
        st.metric("Test Samples", "2,000")

    with col4:
        st.metric("Operating Threshold", "0.26")

    st.markdown("### Defense Pipeline")

    pipeline_cols = st.columns(4)

    stages = [
        ("01", "Input Image", "Original or adversarial image"),
        ("02", "Detection", "Estimate adversarial probability"),
        ("03", "Purification", "Reconstruct the input"),
        ("04", "Classification", "Predict the image class")
    ]

    for column, (number, title, description) in zip(
        pipeline_cols, stages
    ):
        with column:
            st.markdown(f"""
            <div class="info-card">
                <h3>{number}</h3>
                <b>{title}</b>
                <p style="color:#94a3b8;font-size:0.85rem">
                    {description}
                </p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("### Project Modules")

    col1, col2 = st.columns(2)

    with col1:
        placeholder_section(
            "Adversarial Detector",
            "Binary classification of clean and adversarial inputs."
        )

        placeholder_section(
            "Protected Classifier",
            "Evaluation of classification robustness under adversarial attacks."
        )

    with col2:
        placeholder_section(
            "Purification Network",
            "Evaluation of reconstructed inputs and their classification performance."
        )

        placeholder_section(
            "Research Evaluation",
            "Comparison with baseline defense approaches and published research."
        )


# --------------------------------------------------
# DETECTOR ANALYSIS
# --------------------------------------------------

elif page == "Detector Analysis":

    page_header(
        "Detector Analysis",
        "Evaluate adversarial detection performance and operating thresholds."
    )

    try:
        predictions, threshold_data = load_detector_data()

        metrics, tn, fp, fn, tp = calculate_detector_metrics(
            predictions
        )

        st.info(
            f"Operating threshold: {OPERATING_THRESHOLD:.2f} "
            "| Test samples: {len(predictions)}"
        )

        # Performance metrics
        show_detector_metrics(metrics)

        st.divider()

        # Confusion matrix
        show_confusion_matrix(tn, fp, fn, tp)

        st.divider()

        # Threshold analysis
        show_threshold_analysis(threshold_data)
        st.markdown("### Operating Threshold")

        operating_row = threshold_data.iloc[
            (threshold_data["threshold"] - OPERATING_THRESHOLD)
            .abs()
            .argmin()
        ]

        summary = pd.DataFrame({
            "Metric": [
                "Threshold",
                "Validation Accuracy",
                "Validation Precision",
                "Validation Recall",
                "Validation F1-Score",
                "Validation Youden's J"
            ],
            "Value": [
                f"{operating_row['threshold']:.2f}",
                f"{operating_row['accuracy']:.2%}",
                f"{operating_row['precision']:.2%}",
                f"{operating_row['recall']:.2%}",
                f"{operating_row['f1']:.2%}",
                f"{operating_row['youden_j']:.4f}"
            ]
        })

        st.dataframe(summary, use_container_width=True, hide_index=True)

        st.divider()

        # ROC curve
        show_roc_curve(predictions)

        st.divider()

        # Detailed values
        st.markdown("### Confusion Matrix Values")

        confusion_data = pd.DataFrame({
            "Metric": [
                "True Negatives",
                "False Positives",
                "False Negatives",
                "True Positives"
            ],
            "Samples": [tn, fp, fn, tp]
        })

        st.dataframe(
            confusion_data,
            use_container_width=True,
            hide_index=True
        )

    except FileNotFoundError as error:

        st.error(f"Required result file not found: {error}")

    except Exception as error:

        st.error(f"Detector analysis failed: {error}")


# --------------------------------------------------
# CLASSIFIER ANALYSIS
# --------------------------------------------------

elif page == "Classifier Analysis":

    page_header(
        "Classifier Analysis",
        "Compare the original victim model with the protected classifier."
    )

    placeholder_section(
        "Victim vs Protected",
        "Compare clean and adversarial classification accuracy."
    )


# --------------------------------------------------
# PURIFICATION ANALYSIS
# --------------------------------------------------

elif page == "Purification Analysis":

    page_header(
        "Purification Analysis",
        "Measure the effect of input purification on classification."
    )

    placeholder_section(
        "Victim vs Purified",
        "Compare victim classifier performance before and after purification."
    )

    placeholder_section(
        "Reconstruction Quality",
        "Evaluate reconstruction errors and image quality."
    )


# --------------------------------------------------
# COMBINED DEFENSE
# --------------------------------------------------

elif page == "Combined Defense":

    page_header(
        "Combined Defense Analysis",
        "Evaluate the complete AdvGuard defense pipeline."
    )

    placeholder_section(
        "Four-Stage Comparison",
        "Compare victim, protected, victim-purified and protected-purified models."
    )


# --------------------------------------------------
# RESEARCH COMPARISON
# --------------------------------------------------

elif page == "Research Comparison":

    page_header(
        "Research Comparison",
        "Compare AdvGuard with reproducible baseline and published approaches."
    )

    placeholder_section(
        "Baseline Comparison",
        "Comparison with simple detector baselines under a matched evaluation protocol."
    )

    placeholder_section(
        "Visual Prompting Comparison",
        "Research comparison with documented datasets, metrics and evaluation protocols."
    )


# --------------------------------------------------
# RESULTS AND TABLES
# --------------------------------------------------

elif page == "Results & Tables":

    page_header(
        "Results & Tables",
        "Consolidated experimental results and evaluation metrics."
    )

    placeholder_section(
        "Detector Results",
        "Complete detector metrics and confusion matrix."
    )

    placeholder_section(
        "Classifier Results",
        "Classification accuracy across clean and adversarial samples."
    )

    placeholder_section(
        "Purification Results",
        "Reconstruction and classification results."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AdvGuard | Adversarial Detection, Classification and Purification"
)
