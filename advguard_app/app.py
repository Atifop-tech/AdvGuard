from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


# =============================================================================
# APPLICATION CONFIGURATION
# =============================================================================

st.set_page_config(
    page_title="AdvGuard | Adversarial Defense Research",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
MODEL_EVALUATION_DIR = RESULTS_DIR / "model_evaluation"

TEST_PREDICTIONS_PATH = MODEL_EVALUATION_DIR / "test_predictions.csv"
PURIFICATION_METRICS_PATH = MODEL_EVALUATION_DIR / "purification_metrics.csv"
THRESHOLD_ANALYSIS_PATH = RESULTS_DIR / "threshold_analysis.csv"

# User-selected operating point. Detector metrics and confusion matrix are
# recalculated from test_predictions.csv at this threshold.
OPERATING_THRESHOLD = 0.26

ATTACK_ORDER = ["clean", "FGSM", "PGD", "C&W"]

REQUIRED_PREDICTION_COLUMNS = {
    "attack",
    "true_class",
    "binary_label",
    "victim_prediction",
    "victim_correct",
    "protected_prediction",
    "protected_correct",
    "detector_probability",
    "purification_mae",
    "purification_mse",
}

REQUIRED_PURIFICATION_COLUMNS = {
    "subset",
    "samples",
    "victim_raw_accuracy",
    "victim_purified_accuracy",
    "protected_raw_accuracy",
    "protected_purified_accuracy",
}

REQUIRED_THRESHOLD_COLUMNS = {
    "threshold",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "youden_j",
}


# =============================================================================
# GLOBAL STYLING
# =============================================================================

st.markdown(
    """
    <style>
      .stApp { background: #0b1120; color: #e5e7eb; }
      [data-testid="stSidebar"] {
        background: #101a2b;
        border-right: 1px solid #26364d;
      }
      [data-testid="stHeader"] { background: rgba(11,17,32,0.88); }
      .block-container { padding-top: 2rem; padding-bottom: 2rem; }
      .adv-title {
        font-size: 2.15rem; line-height: 1.15; font-weight: 760;
        color: #f8fafc; margin: 0 0 .35rem 0;
      }
      .adv-subtitle { color: #9aabc2; margin-bottom: 1.1rem; }
      .adv-section { color: #f1f5f9; font-size: 1.28rem;
        font-weight: 680; margin: 1.25rem 0 .55rem 0; }
      .adv-muted { color: #94a3b8; font-size: .88rem; }
      .adv-panel {
        background: linear-gradient(145deg, #142238, #101a2b);
        border: 1px solid #2b3b52; border-radius: 12px;
        padding: 1rem 1.1rem; margin-bottom: .7rem;
      }
      .adv-panel-title { color: #f8fafc; font-weight: 650; margin-bottom: .35rem; }
      div[data-testid="stMetric"] {
        background: #142238; border: 1px solid #2b3b52;
        border-radius: 11px; padding: 13px 15px;
      }
      div[data-testid="stMetricLabel"] { color: #a8b6ca; }
      div[data-testid="stMetricValue"] { color: #f8fafc; }
      hr { border-color: #26364d; }
      footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# DATA LOADING AND VALIDATION
# =============================================================================

@st.cache_data(show_spinner="Loading AdvGuard experiment results...")
def load_experiment_data():
    required_paths = {
        "test_predictions": TEST_PREDICTIONS_PATH,
        "purification_metrics": PURIFICATION_METRICS_PATH,
        "threshold_analysis": THRESHOLD_ANALYSIS_PATH,
    }

    missing = [f"{name}: {path}" for name, path in required_paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required result file(s) are missing:\n- " + "\n- ".join(missing)
        )

    data = {
        "test_predictions": pd.read_csv(TEST_PREDICTIONS_PATH),
        "purification_metrics": pd.read_csv(PURIFICATION_METRICS_PATH),
        "threshold_analysis": pd.read_csv(THRESHOLD_ANALYSIS_PATH),
    }

    _validate_columns(
        data["test_predictions"], REQUIRED_PREDICTION_COLUMNS, "test_predictions.csv"
    )
    _validate_columns(
        data["purification_metrics"], REQUIRED_PURIFICATION_COLUMNS, "purification_metrics.csv"
    )
    _validate_columns(
        data["threshold_analysis"], REQUIRED_THRESHOLD_COLUMNS, "threshold_analysis.csv"
    )

    predictions = data["test_predictions"].copy()
    purification = data["purification_metrics"].copy()
    thresholds = data["threshold_analysis"].copy()

    if len(predictions) == 0:
        raise ValueError("test_predictions.csv contains no rows.")
    if len(thresholds) == 0:
        raise ValueError("threshold_analysis.csv contains no rows.")
    if len(purification) == 0:
        raise ValueError("purification_metrics.csv contains no rows.")

    predictions["attack"] = predictions["attack"].astype(str).str.strip()
    predictions["binary_label"] = pd.to_numeric(predictions["binary_label"], errors="coerce")
    predictions["detector_probability"] = pd.to_numeric(
        predictions["detector_probability"], errors="coerce"
    )

    for column in ["victim_correct", "protected_correct"]:
        predictions[column] = _to_bool_series(predictions[column], column)

    for column in ["purification_mae", "purification_mse"]:
        predictions[column] = pd.to_numeric(predictions[column], errors="coerce")

    if predictions[["binary_label", "detector_probability"]].isna().any().any():
        raise ValueError("Test predictions contain invalid binary labels or detector probabilities.")
    if not predictions["binary_label"].isin([0, 1]).all():
        raise ValueError("binary_label must contain only 0 (clean) and 1 (adversarial).")
    if not predictions["detector_probability"].between(0, 1).all():
        raise ValueError("detector_probability must be between 0 and 1.")
    if predictions["binary_label"].nunique() != 2:
        raise ValueError("Test predictions must contain both clean and adversarial samples.")

    threshold_numeric = ["threshold", "accuracy", "precision", "recall", "f1", "youden_j"]
    for column in threshold_numeric:
        thresholds[column] = pd.to_numeric(thresholds[column], errors="coerce")
    thresholds = thresholds.dropna(subset=threshold_numeric).sort_values("threshold")
    if thresholds.empty:
        raise ValueError("Threshold analysis has no valid numeric observations.")

    purification["subset"] = purification["subset"].astype(str).str.strip()
    purification["samples"] = pd.to_numeric(purification["samples"], errors="coerce")
    accuracy_columns = [
        "victim_raw_accuracy",
        "victim_purified_accuracy",
        "protected_raw_accuracy",
        "protected_purified_accuracy",
    ]
    for column in accuracy_columns:
        purification[column] = pd.to_numeric(purification[column], errors="coerce")
    if purification[accuracy_columns].isna().any().any():
        raise ValueError("Purification metrics contain missing or non-numeric accuracy values.")
    if purification["samples"].isna().any() or (purification["samples"] <= 0).any():
        raise ValueError("Purification sample counts must be positive numeric values.")

    data["test_predictions"] = predictions
    data["purification_metrics"] = purification
    data["threshold_analysis"] = thresholds
    return data


def _validate_columns(df, required, filename):
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"{filename} is missing required column(s): {missing}")


def _to_bool_series(series, column_name):
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    mapping = {
        "true": True, "false": False,
        "1": True, "0": False,
        "yes": True, "no": False,
    }
    converted = series.astype(str).str.strip().str.lower().map(mapping)
    if converted.isna().any():
        raise ValueError(f"Column {column_name} contains values that cannot be interpreted as booleans.")
    return converted.astype(bool)


def _normalise_accuracy_columns(df):
    """Convert percentage-style accuracies (e.g. 91.8) to fractions (0.918)."""
    result = df.copy()
    accuracy_columns = [
        "victim_raw_accuracy",
        "victim_purified_accuracy",
        "protected_raw_accuracy",
        "protected_purified_accuracy",
    ]
    for column in accuracy_columns:
        values = pd.to_numeric(result[column], errors="coerce")
        if values.max(skipna=True) > 1.0:
            values = values / 100.0
        result[column] = values
    return result


def _ordered_attack_labels(values):
    labels = [str(value) for value in values]
    canonical = [label for label in ATTACK_ORDER if label in labels]
    remaining = sorted([label for label in labels if label not in canonical])
    return canonical + remaining


def _ordered_purification_data(df):
    result = _normalise_accuracy_columns(df)
    result["subset"] = result["subset"].astype(str).str.strip()
    order = _ordered_attack_labels(result["subset"].unique())
    result["_order"] = result["subset"].map({name: i for i, name in enumerate(order)})
    return result.sort_values("_order").drop(columns="_order")


def _rate(series):
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return np.nan
    return float(values.mean())


# =============================================================================
# METRIC CALCULATIONS
# =============================================================================

def calculate_detector_metrics(predictions, threshold=OPERATING_THRESHOLD):
    y_true = predictions["binary_label"].astype(int)
    probabilities = predictions["detector_probability"].astype(float)
    y_pred = (probabilities >= float(threshold)).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, probabilities),
    }
    return metrics, int(tn), int(fp), int(fn), int(tp), y_pred


def detector_attack_summary(predictions, threshold=OPERATING_THRESHOLD):
    df = predictions.copy()
    df["detector_prediction_at_threshold"] = (
        df["detector_probability"] >= float(threshold)
    ).astype(int)
    rows = []
    for attack in _ordered_attack_labels(df["attack"].unique()):
        group = df[df["attack"] == attack]
        if group.empty:
            continue
        rate = float(group["detector_prediction_at_threshold"].mean())
        is_clean = attack.lower() == "clean"
        rows.append({
            "Attack": attack,
            "Samples": len(group),
            "Measure": "False-alarm rate" if is_clean else "Detection rate",
            "Rate": rate,
            "Detected": int(group["detector_prediction_at_threshold"].sum()),
        })
    return pd.DataFrame(rows)


def classifier_attack_summary(predictions):
    rows = []
    for attack in _ordered_attack_labels(predictions["attack"].unique()):
        group = predictions[predictions["attack"] == attack]
        if group.empty:
            continue
        rows.append({
            "Attack": attack,
            "Samples": len(group),
            "Victim Accuracy": float(group["victim_correct"].mean()),
            "Protected Accuracy": float(group["protected_correct"].mean()),
        })
    return pd.DataFrame(rows)


def weighted_purification_summary(purification):
    df = _normalise_accuracy_columns(purification)
    weights = df["samples"].astype(float)
    columns = [
        "victim_raw_accuracy",
        "victim_purified_accuracy",
        "protected_raw_accuracy",
        "protected_purified_accuracy",
    ]
    return {
        column: float(np.average(df[column], weights=weights))
        for column in columns
    }


def _metric_percent(value):
    return "—" if pd.isna(value) else f"{value:.2%}"


# =============================================================================
# COMMON LAYOUT / CHART HELPERS
# =============================================================================

def page_header(title, description):
    st.markdown(f'<div class="adv-title">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="adv-subtitle">{description}</div>', unsafe_allow_html=True)
    st.divider()


def section_title(title, caption=None):
    st.markdown(f'<div class="adv-section">{title}</div>', unsafe_allow_html=True)
    if caption:
        st.caption(caption)


def metric_cards(items, columns_per_row=None):
    count = columns_per_row or len(items)
    cols = st.columns(count)
    for index, (label, value, help_text) in enumerate(items):
        with cols[index % count]:
            st.metric(label, value, help=help_text)


def chart_layout(fig, height=430, title=None):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(l=35, r=25, t=65 if title else 35, b=45),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        title=title,
    )
    return fig


def show_dataframe(df, key, percent_columns=None):
    display_df = df.copy()
    for column in percent_columns or []:
        if column in display_df.columns:
            display_df[column] = display_df[column].map(_metric_percent)
    st.dataframe(display_df, use_container_width=True, hide_index=True, key=key)


# =============================================================================
# DETECTOR ANALYSIS CHARTS
# =============================================================================

def show_detector_confusion_matrix(tn, fp, fn, tp):
    section_title("Detector Confusion Matrix", "Calculated from held-out test predictions at operating threshold 0.26.")
    matrix = [[tn, fp], [fn, tp]]
    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=["Predicted Clean", "Predicted Adversarial"],
            y=["Actual Clean", "Actual Adversarial"],
            text=[[str(tn), str(fp)], [str(fn), str(tp)]],
            texttemplate="%{text}",
            textfont={"size": 22},
            colorscale="Blues",
            showscale=True,
            hovertemplate="%{y}<br>%{x}<br>Samples: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_dark", height=390,
        xaxis_title="Predicted label", yaxis_title="Actual label",
        margin=dict(l=25, r=20, t=25, b=45),
    )
    st.plotly_chart(fig, use_container_width=True, key="detector_confusion_matrix")

    confusion_df = pd.DataFrame({
        "Outcome": ["True Negative (TN)", "False Positive (FP)", "False Negative (FN)", "True Positive (TP)"],
        "Samples": [tn, fp, fn, tp],
        "Interpretation": [
            "Clean samples correctly classified as clean",
            "Clean samples incorrectly flagged as adversarial",
            "Adversarial samples missed by the detector",
            "Adversarial samples correctly detected",
        ],
    })
    st.dataframe(confusion_df, use_container_width=True, hide_index=True, key="detector_confusion_table")


def show_threshold_chart(thresholds):
    section_title(
        "Validation Threshold Analysis",
        "Each marker is a validation-set threshold observation. The red line marks the selected operating threshold.",
    )
    df = thresholds.copy()
    columns = ["threshold", "accuracy", "precision", "recall", "f1", "youden_j"]
    for column in columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=columns).sort_values("threshold")
    if df.empty:
        st.warning("No valid threshold observations are available to plot.")
        return

    fig = go.Figure()
    metric_specs = [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1-score"),
        ("youden_j", "Youden's J"),
    ]
    for column, label in metric_specs:
        fig.add_trace(go.Scatter(
            x=df["threshold"], y=df[column], mode="lines+markers", name=label,
            marker=dict(size=5), line=dict(width=2),
            hovertemplate=f"Threshold: %{{x:.2f}}<br>{label}: %{{y:.3%}}<extra></extra>",
        ))
    fig.add_vline(
        x=OPERATING_THRESHOLD, line_dash="dash", line_color="#ff5252", line_width=2,
        annotation_text=f"Selected = {OPERATING_THRESHOLD:.2f}", annotation_position="top",
    )
    fig.update_layout(
        template="plotly_dark", height=500,
        xaxis=dict(title="Detection threshold", range=[0, 1], tickformat=".2f"),
        yaxis=dict(title="Validation metric score", range=[0, 1.03], tickformat=".0%"),
        hovermode="x unified",
        margin=dict(l=35, r=25, t=55, b=45),
    )
    st.plotly_chart(fig, use_container_width=True, key="threshold_analysis_chart")

    exact = df[np.isclose(df["threshold"], OPERATING_THRESHOLD, atol=1e-8)]
    selected = exact.iloc[0] if not exact.empty else df.iloc[(df["threshold"] - OPERATING_THRESHOLD).abs().argmin()]
    selected_threshold = float(selected["threshold"])
    if not np.isclose(selected_threshold, OPERATING_THRESHOLD, atol=1e-8):
        st.warning(
            f"The validation CSV has no exact 0.26 row. Showing the nearest available threshold ({selected_threshold:.2f}) in this summary."
        )
    summary = pd.DataFrame({
        "Metric": ["Threshold", "Accuracy", "Precision", "Recall", "F1-score", "Youden's J"],
        "Validation value": [
            f"{selected_threshold:.2f}",
            _metric_percent(selected["accuracy"]),
            _metric_percent(selected["precision"]),
            _metric_percent(selected["recall"]),
            _metric_percent(selected["f1"]),
            f"{selected['youden_j']:.4f}",
        ],
    })
    st.dataframe(summary, use_container_width=True, hide_index=True, key="threshold_operating_point_table")


def show_roc_chart(predictions, auc):
    section_title("Detector ROC Curve", "ROC is threshold-independent and is calculated from the held-out test probabilities.")
    y_true = predictions["binary_label"].astype(int)
    y_score = predictions["detector_probability"].astype(float)
    fpr, tpr, _ = roc_curve(y_true, y_score)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr, mode="lines", name=f"AdvGuard (AUC = {auc:.4f})",
        line=dict(width=3), hovertemplate="FPR: %{x:.4f}<br>TPR: %{y:.4f}<extra>AdvGuard</extra>",
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Random classifier",
        line=dict(dash="dash", color="#ff6b6b", width=2),
    ))
    fig.update_layout(
        template="plotly_dark", height=500,
        xaxis=dict(title="False positive rate", range=[0, 1], dtick=0.1),
        yaxis=dict(title="True positive rate", range=[0, 1], dtick=0.1),
        margin=dict(l=35, r=25, t=45, b=45),
    )
    st.plotly_chart(fig, use_container_width=True, key="detector_roc_chart")


def show_attack_detection_chart(predictions):
    section_title("Detection Rate by Attack", "At threshold 0.26; for clean samples, the plotted rate is the false-alarm rate.")
    summary = detector_attack_summary(predictions)
    if summary.empty:
        st.info("No attack groups are available.")
        return
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=summary["Attack"], y=summary["Rate"],
        text=summary["Rate"].map(lambda value: f"{value:.1%}"),
        textposition="outside", name="Flagged by detector",
        customdata=np.column_stack([summary["Samples"], summary["Measure"]]),
        hovertemplate="Attack: %{x}<br>Rate: %{y:.2%}<br>Samples: %{customdata[0]}<br>Measure: %{customdata[1]}<extra></extra>",
    ))
    fig.update_layout(
        template="plotly_dark", height=420,
        xaxis_title="Test subset", yaxis=dict(title="Rate", range=[0, 1.12], tickformat=".0%"),
        showlegend=False, margin=dict(l=35, r=25, t=35, b=45),
    )
    st.plotly_chart(fig, use_container_width=True, key="attack_detection_chart")
    show_dataframe(summary, "attack_detection_table", ["Rate"])


def show_detector_probability_distribution(predictions):
    section_title("Detector Probability Distribution", "Distribution of adversarial probabilities, grouped by attack type.")
    df = predictions.copy()
    order = _ordered_attack_labels(df["attack"].unique())
    fig = px.box(
        df, x="attack", y="detector_probability", color="attack",
        category_orders={"attack": order}, points="outliers",
        labels={"attack": "Test subset", "detector_probability": "Adversarial probability"},
    )
    fig.update_layout(template="plotly_dark", height=430, showlegend=False, yaxis_range=[0, 1])
    st.plotly_chart(fig, use_container_width=True, key="detector_probability_boxplot")


# =============================================================================
# CLASSIFIER ANALYSIS CHARTS
# =============================================================================

def show_classifier_analysis(predictions):
    summary = classifier_attack_summary(predictions)
    section_title("Victim vs Protected Classifier", "Accuracy calculated from the true class and per-row correctness flags in the held-out test set.")

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=summary["Attack"], y=summary["Victim Accuracy"], name="Victim ResNet18",
        text=summary["Victim Accuracy"].map(lambda x: f"{x:.1%}"), textposition="outside",
    ))
    fig.add_trace(go.Bar(
        x=summary["Attack"], y=summary["Protected Accuracy"], name="Protected classifier",
        text=summary["Protected Accuracy"].map(lambda x: f"{x:.1%}"), textposition="outside",
    ))
    fig.update_layout(
        template="plotly_dark", barmode="group", height=490,
        xaxis_title="Test subset", yaxis=dict(title="Classification accuracy", range=[0, 1.15], tickformat=".0%"),
    )
    st.plotly_chart(fig, use_container_width=True, key="victim_protected_attack_accuracy")
    show_dataframe(summary, "classifier_attack_accuracy_table", ["Victim Accuracy", "Protected Accuracy"])

    # Overall and clean/adversarial summary, weighted by actual sample counts.
    rows = []
    for label, group in [
        ("All test samples", predictions),
        ("Clean", predictions[predictions["binary_label"] == 0]),
        ("Adversarial", predictions[predictions["binary_label"] == 1]),
    ]:
        if not group.empty:
            rows.append({
                "Subset": label,
                "Samples": len(group),
                "Victim accuracy": float(group["victim_correct"].mean()),
                "Protected accuracy": float(group["protected_correct"].mean()),
            })
    overall = pd.DataFrame(rows)
    section_title("Overall Classifier Summary")
    show_dataframe(overall, "classifier_overall_table", ["Victim accuracy", "Protected accuracy"])

    # A second chart makes the clean-versus-adversarial trade-off immediately visible.
    subset_summary = overall[overall["Subset"].isin(["Clean", "Adversarial"])]
    if not subset_summary.empty:
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(x=subset_summary["Subset"], y=subset_summary["Victim accuracy"], name="Victim"))
        fig2.add_trace(go.Bar(x=subset_summary["Subset"], y=subset_summary["Protected accuracy"], name="Protected"))
        fig2.update_layout(
            template="plotly_dark", barmode="group", height=390,
            xaxis_title="Sample type", yaxis=dict(title="Accuracy", range=[0, 1.12], tickformat=".0%"),
        )
        st.plotly_chart(fig2, use_container_width=True, key="classifier_clean_adversarial_summary")


def show_class_confusion_matrices(predictions):
    section_title("10-Class Classification Confusion Matrices", "Rows are true CIFAR-10 classes; columns are predicted classes.")
    classes = sorted(set(predictions["true_class"].astype(str)) | set(predictions["victim_prediction"].astype(str)) | set(predictions["protected_prediction"].astype(str)))
    if len(classes) > 20:
        st.warning("Too many class labels to render a readable confusion matrix.")
        return

    tabs = st.tabs(["Victim ResNet18", "Protected classifier"])
    for tab, prediction_column, key in [
        (tabs[0], "victim_prediction", "victim_class_confusion"),
        (tabs[1], "protected_prediction", "protected_class_confusion"),
    ]:
        with tab:
            cm = confusion_matrix(
                predictions["true_class"].astype(str),
                predictions[prediction_column].astype(str),
                labels=classes,
            )
            fig = go.Figure(go.Heatmap(
                z=cm, x=classes, y=classes, colorscale="Blues",
                hovertemplate="True: %{y}<br>Predicted: %{x}<br>Samples: %{z}<extra></extra>",
            ))
            fig.update_layout(
                template="plotly_dark", height=650,
                xaxis_title="Predicted class", yaxis_title="True class",
                xaxis_tickangle=-35,
            )
            st.plotly_chart(fig, use_container_width=True, key=key)


# =============================================================================
# PURIFICATION / COMBINED DEFENSE CHARTS
# =============================================================================

def show_purification_analysis(predictions, purification):
    df = _ordered_purification_data(purification)
    section_title("Classification Accuracy Before and After Purification", "Aggregate results from the canonical purification evaluation.")

    fig = go.Figure()
    series = [
        ("victim_raw_accuracy", "Victim — raw"),
        ("victim_purified_accuracy", "Victim — purified"),
        ("protected_raw_accuracy", "Protected — raw"),
        ("protected_purified_accuracy", "Protected — purified"),
    ]
    for column, label in series:
        fig.add_trace(go.Bar(
            x=df["subset"], y=df[column], name=label,
            text=df[column].map(lambda x: f"{x:.1%}"), textposition="outside",
        ))
    fig.update_layout(
        template="plotly_dark", barmode="group", height=520,
        xaxis_title="Test subset", yaxis=dict(title="Classification accuracy", range=[0, 1.18], tickformat=".0%"),
    )
    st.plotly_chart(fig, use_container_width=True, key="purification_accuracy_comparison")

    display_df = df[["subset", "samples"] + [column for column, _ in series]].rename(columns={
        "subset": "Subset", "samples": "Samples",
        "victim_raw_accuracy": "Victim raw",
        "victim_purified_accuracy": "Victim purified",
        "protected_raw_accuracy": "Protected raw",
        "protected_purified_accuracy": "Protected purified",
    })
    show_dataframe(
        display_df, "purification_accuracy_table",
        ["Victim raw", "Victim purified", "Protected raw", "Protected purified"],
    )

    section_title("Reconstruction Error by Attack", "Mean pixel-space MAE and MSE computed from row-level test predictions.")
    reconstruction = predictions.groupby("attack", as_index=False).agg(
        Samples=("purification_mae", "size"),
        Mean_MAE=("purification_mae", "mean"),
        Mean_MSE=("purification_mse", "mean"),
    )
    order = _ordered_attack_labels(reconstruction["attack"].unique())
    reconstruction["_order"] = reconstruction["attack"].map({name: i for i, name in enumerate(order)})
    reconstruction = reconstruction.sort_values("_order").drop(columns="_order")

    col1, col2 = st.columns(2)
    with col1:
        mae_fig = px.bar(reconstruction, x="attack", y="Mean_MAE", text_auto=".5f", labels={"attack": "Attack", "Mean_MAE": "Mean MAE"})
        mae_fig.update_layout(template="plotly_dark", height=380, showlegend=False)
        st.plotly_chart(mae_fig, use_container_width=True, key="purification_mae_chart")
    with col2:
        mse_fig = px.bar(reconstruction, x="attack", y="Mean_MSE", text_auto=".5f", labels={"attack": "Attack", "Mean_MSE": "Mean MSE"})
        mse_fig.update_layout(template="plotly_dark", height=380, showlegend=False)
        st.plotly_chart(mse_fig, use_container_width=True, key="purification_mse_chart")
    st.dataframe(reconstruction.drop(columns=[]), use_container_width=True, hide_index=True, key="reconstruction_error_table")


def show_combined_defense(purification):
    df = _ordered_purification_data(purification)
    section_title("Four-Stage Accuracy Comparison", "Victim raw, victim purified, protected raw and protected purified, evaluated on the same reported subsets.")

    fig = go.Figure()
    series = [
        ("victim_raw_accuracy", "Victim raw"),
        ("victim_purified_accuracy", "Victim + purification"),
        ("protected_raw_accuracy", "Protected raw"),
        ("protected_purified_accuracy", "Protected + purification"),
    ]
    for column, label in series:
        fig.add_trace(go.Bar(x=df["subset"], y=df[column], name=label))
    fig.update_layout(
        template="plotly_dark", barmode="group", height=540,
        xaxis_title="Attack subset", yaxis=dict(title="Classification accuracy", range=[0, 1.05], tickformat=".0%"),
    )
    st.plotly_chart(fig, use_container_width=True, key="combined_four_stage_chart")

    weighted = weighted_purification_summary(purification)
    weighted_rows = [
        {"Evaluation stage": "Victim raw", "Weighted accuracy": weighted["victim_raw_accuracy"]},
        {"Evaluation stage": "Victim + purification", "Weighted accuracy": weighted["victim_purified_accuracy"]},
        {"Evaluation stage": "Protected raw", "Weighted accuracy": weighted["protected_raw_accuracy"]},
        {"Evaluation stage": "Protected + purification", "Weighted accuracy": weighted["protected_purified_accuracy"]},
    ]
    summary = pd.DataFrame(weighted_rows)
    section_title("Sample-Weighted Summary Across Reported Subsets")
    show_dataframe(summary, "combined_weighted_summary", ["Weighted accuracy"])
    st.caption("Weighted summary uses the sample counts in purification_metrics.csv. It is an aggregation of the reported subset accuracies.")


# =============================================================================
# RESEARCH COMPARISON (NO FABRICATED BASELINES)
# =============================================================================

def show_research_comparison(predictions):
    section_title("AdvGuard Results Available for Research Comparison", "Measured results from the current held-out evaluation; external methods are not assigned invented scores.")
    attack_summary = detector_attack_summary(predictions)
    adversarial = attack_summary[attack_summary["Attack"].str.lower() != "clean"].copy()

    fig = go.Figure(go.Bar(
        x=adversarial["Attack"], y=adversarial["Rate"],
        text=adversarial["Rate"].map(lambda value: f"{value:.1%}"), textposition="outside",
        name="AdvGuard detection rate",
    ))
    fig.update_layout(
        template="plotly_dark", height=420, showlegend=False,
        xaxis_title="Adversarial attack", yaxis=dict(title="Detection rate", range=[0, 1.15], tickformat=".0%"),
    )
    st.plotly_chart(fig, use_container_width=True, key="research_advguard_attack_detection")

    status = pd.DataFrame([
        {"Method": "AdvGuard detector", "Status": "Measured on current held-out test predictions", "Comparable result available": "Yes"},
        {"Method": "Maximum Softmax Probability (MSP)", "Status": "Not evaluated on this test split", "Comparable result available": "No"},
        {"Method": "Predictive entropy", "Status": "Full class-probability outputs are not present in the current prediction CSV", "Comparable result available": "No"},
        {"Method": "Feature squeezing", "Status": "Baseline implementation and matched evaluation are not present", "Comparable result available": "No"},
        {"Method": "Visual prompting", "Status": "No matched CIFAR-10 evaluation results supplied", "Comparable result available": "No"},
    ])
    section_title("Baseline Evidence Status")
    st.dataframe(status, use_container_width=True, hide_index=True, key="research_baseline_status")
    st.info(
        "A fair numerical comparison requires running each baseline on the same held-out samples, with the same attack generation and clearly specified decision rules. "
        "The current test_predictions.csv contains the AdvGuard detector probability, not the full class-probability vectors needed to reproduce entropy-based detection. "
        "Visual-prompting results also need a matched protocol before a quantitative comparison is defensible."
    )


# =============================================================================
# RESULTS TABLES / DOWNLOADS
# =============================================================================

def show_results_tables(data, detector_metrics, tn, fp, fn, tp):
    predictions = data["test_predictions"]
    purification = _ordered_purification_data(data["purification_metrics"])
    thresholds = data["threshold_analysis"]
    section_title("Detector Test Metrics", "Recalculated from test_predictions.csv using threshold 0.26.")
    detector_table = pd.DataFrame([
        {"Metric": name, "Value": value}
        for name, value in detector_metrics.items()
    ])
    detector_table.loc[len(detector_table)] = {"Metric": "Operating threshold", "Value": OPERATING_THRESHOLD}
    detector_table.loc[len(detector_table)] = {"Metric": "Test samples", "Value": len(predictions)}
    st.dataframe(detector_table, use_container_width=True, hide_index=True, key="complete_detector_metrics")

    section_title("Detector Confusion Matrix Counts")
    st.dataframe(pd.DataFrame({
        "TN": [tn], "FP": [fp], "FN": [fn], "TP": [tp],
    }), use_container_width=True, hide_index=True, key="complete_confusion_counts")

    section_title("Attack-Wise Results")
    attack_table = detector_attack_summary(predictions)
    show_dataframe(attack_table, "complete_attack_table", ["Rate"])

    section_title("Classifier Results")
    classifier_table = classifier_attack_summary(predictions)
    show_dataframe(classifier_table, "complete_classifier_table", ["Victim Accuracy", "Protected Accuracy"])

    section_title("Purification Results")
    pur_table = purification.rename(columns={
        "subset": "Subset", "samples": "Samples",
        "victim_raw_accuracy": "Victim raw",
        "victim_purified_accuracy": "Victim purified",
        "protected_raw_accuracy": "Protected raw",
        "protected_purified_accuracy": "Protected purified",
    })
    show_dataframe(pur_table, "complete_purification_table", ["Victim raw", "Victim purified", "Protected raw", "Protected purified"])

    section_title("Validation Threshold Sweep")
    st.dataframe(thresholds, use_container_width=True, hide_index=True, key="complete_threshold_table")

    st.download_button(
        "Download recalculated detector metrics (CSV)",
        detector_table.to_csv(index=False).encode("utf-8"),
        file_name="advguard_detector_metrics_threshold_026.csv",
        mime="text/csv",
        key="download_detector_metrics",
    )
    st.download_button(
        "Download attack-wise results (CSV)",
        attack_table.to_csv(index=False).encode("utf-8"),
        file_name="advguard_attack_wise_results_threshold_026.csv",
        mime="text/csv",
        key="download_attack_results",
    )


# =============================================================================
# PAGE CONTENT
# =============================================================================

def render_overview(data, detector_metrics, purification):
    page_header(
        "AdvGuard Overview",
        "An adversarial machine-learning framework for detection, robust classification and input purification.",
    )
    predictions = data["test_predictions"]
    weighted = weighted_purification_summary(purification)

    section_title("Evaluation Snapshot")
    metric_cards([
        ("Test samples", f"{len(predictions):,}", "Held-out test predictions loaded from model_evaluation."),
        ("Detector accuracy", _metric_percent(detector_metrics["Accuracy"]), "Recalculated at threshold 0.26."),
        ("Detector ROC-AUC", f"{detector_metrics['ROC-AUC']:.4f}", "Calculated from test detector probabilities."),
        ("Protected + purified", _metric_percent(weighted["protected_purified_accuracy"]), "Sample-weighted across reported purification subsets."),
    ])

    section_title("AdvGuard Defense Workflow")
    cols = st.columns(4)
    stages = [
        ("01", "Input", "Original or potentially adversarial CIFAR-10 image"),
        ("02", "Detection", "Estimate adversarial probability and apply threshold 0.26"),
        ("03", "Purification", "Reconstruct the input before classification"),
        ("04", "Classification", "Evaluate victim or protected classifier output"),
    ]
    for col, (number, title, body) in zip(cols, stages):
        with col:
            st.markdown(
                f'<div class="adv-panel"><div class="adv-muted">STAGE {number}</div>'
                f'<div class="adv-panel-title">{title}</div><div class="adv-muted">{body}</div></div>',
                unsafe_allow_html=True,
            )

    section_title("Project Configuration")
    config = pd.DataFrame([
        {"Item": "Dataset", "Value": "CIFAR-10"},
        {"Item": "Victim architecture", "Value": "ResNet18"},
        {"Item": "Detector operating threshold", "Value": f"{OPERATING_THRESHOLD:.2f}"},
        {"Item": "Test prediction rows", "Value": f"{len(predictions):,}"},
        {"Item": "Attack groups", "Value": ", ".join(_ordered_attack_labels(predictions["attack"].unique()))},
    ])
    st.dataframe(config, use_container_width=True, hide_index=True, key="overview_configuration")

    st.caption(
        "Interpretation note: detector operating-point metrics use threshold 0.26. ROC-AUC is threshold-independent. "
        "Purification accuracy summaries are drawn from the canonical purification evaluation CSV."
    )


def render_detector_page(data, detector_metrics, tn, fp, fn, tp):
    page_header(
        "Detector Analysis",
        "Detection performance, validation threshold selection and held-out test ROC analysis.",
    )
    st.info(f"Operating threshold: {OPERATING_THRESHOLD:.2f} · Test samples: {len(data['test_predictions']):,} · Adversarial label = 1")

    metric_cards([
        ("Accuracy", _metric_percent(detector_metrics["Accuracy"]), "Test-set accuracy at threshold 0.26."),
        ("Precision", _metric_percent(detector_metrics["Precision"]), "Positive predictive value at threshold 0.26."),
        ("Recall", _metric_percent(detector_metrics["Recall"]), "Adversarial detection sensitivity at threshold 0.26."),
        ("F1-score", _metric_percent(detector_metrics["F1-Score"]), "Harmonic mean of precision and recall."),
        ("ROC-AUC", f"{detector_metrics['ROC-AUC']:.4f}", "Area under the test ROC curve."),
    ])

    left, right = st.columns(2)
    with left:
        show_detector_confusion_matrix(tn, fp, fn, tp)
    with right:
        show_attack_detection_chart(data["test_predictions"])

    st.divider()
    show_threshold_chart(data["threshold_analysis"])
    st.divider()
    show_roc_chart(data["test_predictions"], detector_metrics["ROC-AUC"])
    st.divider()
    show_detector_probability_distribution(data["test_predictions"])


def render_classifier_page(data):
    page_header(
        "Classifier Analysis",
        "Compare victim ResNet18 and protected classifier accuracy across clean and adversarial test subsets.",
    )
    show_classifier_analysis(data["test_predictions"])
    with st.expander("View 10-class confusion matrices"):
        show_class_confusion_matrices(data["test_predictions"])


def render_purification_page(data):
    page_header(
        "Purification Analysis",
        "Evaluate classification accuracy after purification and quantify reconstruction error.",
    )
    show_purification_analysis(data["test_predictions"], data["purification_metrics"])


def render_combined_page(data):
    page_header(
        "Combined Defense Analysis",
        "Compare all four classifier conditions on the same reported test subsets.",
    )
    show_combined_defense(data["purification_metrics"])


def render_research_page(data):
    page_header(
        "Research Comparison",
        "Review AdvGuard's measured attack-wise performance and the evidence available for external comparisons.",
    )
    show_research_comparison(data["test_predictions"])


def render_results_page(data, detector_metrics, tn, fp, fn, tp):
    page_header(
        "Results & Tables",
        "Consolidated numerical outputs from the canonical evaluation files.",
    )
    show_results_tables(data, detector_metrics, tn, fp, fn, tp)


# =============================================================================
# MAIN APPLICATION
# =============================================================================

def main():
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
                "Results & Tables",
            ],
            label_visibility="visible",
        )
        st.divider()
        st.markdown("### Experiment Configuration")
        st.caption("Dataset: CIFAR-10")
        st.caption("Victim model: ResNet18")
        st.caption(f"Operating threshold: {OPERATING_THRESHOLD:.2f}")
        st.caption("Evaluation: held-out test split")
        st.divider()
        st.caption("AdvGuard · Research Dashboard")

    try:
        data = load_experiment_data()
        detector_metrics, tn, fp, fn, tp, _ = calculate_detector_metrics(
            data["test_predictions"], OPERATING_THRESHOLD
        )

        if page == "Overview":
            render_overview(data, detector_metrics, data["purification_metrics"])
        elif page == "Detector Analysis":
            render_detector_page(data, detector_metrics, tn, fp, fn, tp)
        elif page == "Classifier Analysis":
            render_classifier_page(data)
        elif page == "Purification Analysis":
            render_purification_page(data)
        elif page == "Combined Defense":
            render_combined_page(data)
        elif page == "Research Comparison":
            render_research_page(data)
        elif page == "Results & Tables":
            render_results_page(data, detector_metrics, tn, fp, fn, tp)

        st.divider()
        st.caption("AdvGuard | Adversarial Detection, Classification and Purification")

    except FileNotFoundError as error:
        st.error(str(error))
        st.markdown(
            "Check that the following files exist relative to the project root: "
            "`results/model_evaluation/test_predictions.csv`, "
            "`results/model_evaluation/purification_metrics.csv`, and "
            "`results/threshold_analysis.csv`."
        )
    except (ValueError, KeyError) as error:
        st.error(f"AdvGuard data validation failed: {error}")
        st.caption("The application stopped rather than displaying potentially misleading or incomplete metrics.")


if __name__ == "__main__":
    main()
