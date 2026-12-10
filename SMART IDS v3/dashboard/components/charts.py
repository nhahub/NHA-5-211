"""Interactive Plotly visualizations for SOC Overview, Analytics, and Threat Map."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from dashboard.components.cards import apply_soc_plotly_theme
from src.detection.threat_scoring import THREAT_COLORS


def plot_attack_class_donut(df_logs: pd.DataFrame) -> go.Figure:
    """Donut chart (hole=0.45) of traffic breakdown by predicted attack class."""
    counts = df_logs["attack_class"].value_counts().reset_index()
    counts.columns = ["attack_class", "count"]
    fig = px.pie(
        counts,
        names="attack_class",
        values="count",
        hole=0.45,
        title="Traffic Distribution by Predicted Class",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return apply_soc_plotly_theme(fig, height=360)


def plot_threat_level_donut(df_logs: pd.DataFrame) -> go.Figure:
    """Donut chart (hole=0.55) of detections by threat severity tier."""
    counts = df_logs["threat_level"].value_counts().reset_index()
    counts.columns = ["threat_level", "count"]
    fig = px.pie(
        counts,
        names="threat_level",
        values="count",
        hole=0.55,
        title="Alert Distribution by Threat Tier",
        color="threat_level",
        color_discrete_map=THREAT_COLORS,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return apply_soc_plotly_theme(fig, height=360)


def plot_timeline_area(df_logs: pd.DataFrame) -> go.Figure:
    """1-minute bucketed time-series area chart grouped by threat level."""
    work = df_logs.copy()
    work["ts_parsed"] = pd.to_datetime(work["timestamp"], errors="coerce")
    work = work.dropna(subset=["ts_parsed"])
    if work.empty:
        fig = go.Figure()
        fig.update_layout(title="Detection Timeline (No parseable timestamps)")
        return apply_soc_plotly_theme(fig, height=350)

    work["minute"] = work["ts_parsed"].dt.floor("min")
    grouped = work.groupby(["minute", "threat_level"]).size().reset_index(name="count")
    fig = px.area(
        grouped,
        x="minute",
        y="count",
        color="threat_level",
        color_discrete_map=THREAT_COLORS,
        title="Detection Volume Over Time (1-Minute Buckets)",
    )
    return apply_soc_plotly_theme(fig, height=350)


def plot_confidence_histogram(df_logs: pd.DataFrame) -> go.Figure:
    """Stacked 40-bin histogram of prediction confidence partitioned by threat level."""
    fig = px.histogram(
        df_logs,
        x="confidence",
        color="threat_level",
        nbins=40,
        barmode="stack",
        color_discrete_map=THREAT_COLORS,
        title="Confidence Score Distribution by Threat Tier",
    )
    return apply_soc_plotly_theme(fig, height=350)


def plot_top_attacking_ips(df_logs: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of top-15 attacking source IPs colored by max confidence."""
    attacks = df_logs[df_logs["attack_class"].str.upper() != "BENIGN"].copy()
    if attacks.empty:
        fig = go.Figure()
        fig.update_layout(title="Top Attacking Source IPs (No attacks in view)")
        return apply_soc_plotly_theme(fig, height=380)

    agg = (
        attacks.groupby("src_ip")
        .agg(
            attack_count=("attack_class", "count"),
            max_confidence=("confidence", "max"),
        )
        .reset_index()
        .sort_values("attack_count", ascending=False)
        .head(15)
    )
    agg = agg.sort_values("attack_count", ascending=True)
    fig = px.bar(
        agg,
        x="attack_count",
        y="src_ip",
        orientation="h",
        color="max_confidence",
        color_continuous_scale="RdYlGn_r",
        range_color=[0.4, 1.0],
        title="Top 15 Attacking Source IPs (Length=Volume, Color=Max Confidence)",
    )
    return apply_soc_plotly_theme(fig, height=400)


def plot_top_destination_ports(df_logs: pd.DataFrame) -> go.Figure:
    """Bar chart of top-12 targeted destination ports across all flows."""
    ports = df_logs["dst_port"].astype(str).value_counts().head(12).reset_index()
    ports.columns = ["dst_port", "flows"]
    fig = px.bar(
        ports,
        x="dst_port",
        y="flows",
        color="flows",
        color_continuous_scale="Blues",
        title="Top 12 Targeted Destination Ports",
    )
    return apply_soc_plotly_theme(fig, height=400)


def plot_attack_port_heatmap(df_logs: pd.DataFrame) -> go.Figure:
    """Heatmap cross-tabulating attack classes against top-8 destination ports."""
    if df_logs.empty:
        return apply_soc_plotly_theme(go.Figure(), height=360)
    top_ports = df_logs["dst_port"].value_counts().head(8).index.tolist()
    sub = df_logs[df_logs["dst_port"].isin(top_ports)].copy()
    sub["dst_port_str"] = sub["dst_port"].astype(str)
    piv = pd.pivot_table(
        sub,
        index="attack_class",
        columns="dst_port_str",
        values="confidence",
        aggfunc="count",
        fill_value=0,
    )
    fig = px.imshow(
        piv,
        color_continuous_scale="Reds",
        aspect="auto",
        text_auto=True,
        title="Attack Category vs Top-8 Destination Ports Matrix",
    )
    return apply_soc_plotly_theme(fig, height=380)


def plot_model_confidence_bar(df_logs: pd.DataFrame) -> go.Figure:
    """Bar chart of average detection confidence (+/- 1 std) grouped by detecting model."""
    model_col = "model_used" if "model_used" in df_logs.columns else "model"
    if df_logs.empty or model_col not in df_logs.columns:
        fig = go.Figure()
        fig.update_layout(title="Avg Confidence by Model (No model column available)")
        return apply_soc_plotly_theme(fig, height=340)

    perf = df_logs.groupby(model_col, dropna=False)["confidence"].agg(["mean", "std"]).reset_index()
    perf["std"] = perf["std"].fillna(0.0)
    palette = ["#3b82f6", "#8b5cf6", "#ec4899", "#10b981", "#38bdf8"]
    colors = [palette[i % len(palette)] for i in range(len(perf))]
    fig = go.Figure(
        data=[
            go.Bar(
                x=perf[model_col].astype(str),
                y=perf["mean"],
                error_y=dict(type="data", array=perf["std"].tolist()),
                marker_color=colors,
                text=perf["mean"].map(lambda v: f"{v:.1%}"),
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title="Avg Confidence by Model (±1 std)",
        xaxis_title="Model",
        yaxis_title="Mean Confidence",
        yaxis=dict(range=[0.0, 1.15], tickformat=".0%"),
    )
    return apply_soc_plotly_theme(fig, height=340)


def plot_interactive_confusion_matrix(
    cm_norm: list[list[float]],
    class_names: list[str],
    title: str,
    cm_raw: list[list[int]] | None = None,
) -> go.Figure:
    """Interactive row-normalized confusion matrix heatmap with raw count hover details."""
    z = np.asarray(cm_norm, dtype=float)
    n = len(z)
    labels = list(class_names[:n]) if len(class_names) >= n else [f"Class {i}" for i in range(n)]
    text_grid = [[f"{val:.2f}" for val in row] for row in z]
    raw_arr = np.asarray(cm_raw, dtype=int) if cm_raw is not None else None

    customdata = []
    for i in range(n):
        row_meta = []
        for j in range(n):
            cnt = int(raw_arr[i, j]) if raw_arr is not None and i < len(raw_arr) else -1
            row_meta.append(cnt)
        customdata.append(row_meta)

    hover = (
        "True: <b>%{y}</b><br>Predicted: <b>%{x}</b><br>"
        "Normalized Rate: <b>%{z:.4f}</b>"
        + ("<br>Flow Count: <b>%{customdata:,}</b>" if raw_arr is not None else "")
        + "<extra></extra>"
    )
    fig = go.Figure(
        data=[
            go.Heatmap(
                z=z,
                x=labels,
                y=labels,
                colorscale="Blues",
                zmin=0.0,
                zmax=1.0,
                text=text_grid,
                texttemplate="%{text}",
                textfont=dict(size=10 if n <= 4 else 8),
                customdata=customdata,
                hovertemplate=hover,
            )
        ]
    )
    fig.update_layout(
        title=title,
        xaxis_title="Predicted Label",
        yaxis_title="True Label",
        yaxis=dict(autorange="reversed"),
        xaxis=dict(tickangle=-35),
    )
    return apply_soc_plotly_theme(fig, height=500 if n > 4 else 380)


def _plot_fallback_class_bars(
    per_class_scores: dict[str, float] | None,
    title: str,
    y_label: str,
) -> go.Figure:
    """Interactive bar fallback when curve arrays require unfetched LFS model binaries."""
    if not per_class_scores:
        fig = go.Figure()
        fig.update_layout(title=title)
        return apply_soc_plotly_theme(fig, height=420)
    df = pd.DataFrame(
        {"Class": list(per_class_scores.keys()), y_label: [float(v) for v in per_class_scores.values()]}
    ).sort_values(y_label, ascending=True)
    fig = px.bar(
        df,
        x=y_label,
        y="Class",
        orientation="h",
        color=y_label,
        color_continuous_scale="Blues",
        range_x=[0.0, 1.05],
        title=title,
    )
    fig.update_layout(coloraxis_showscale=False)
    return apply_soc_plotly_theme(fig, height=430)


def plot_interactive_roc_curves(
    curve_payload: dict[str, Any],
    target_key: str,
    fallback_per_class_auc: dict[str, float] | None = None,
    fallback_anomaly_rows: list[dict[str, Any]] | None = None,
) -> go.Figure:
    """Interactive Plotly One-vs-Rest ROC curves or Unsupervised Binary ROC curves."""
    if curve_payload.get("available"):
        fig = go.Figure()
        if target_key == "Unsupervised Anomaly":
            traces = curve_payload.get("anomaly_roc", [])
            for tr in traces:
                fig.add_trace(
                    go.Scatter(
                        x=tr["x"],
                        y=tr["y"],
                        mode="lines",
                        name=f"{tr['name']} (AUC={tr['auc']:.3f})",
                        line=dict(width=2.6 if tr["name"] == "Autoencoder" else 1.8),
                    )
                )
        else:
            entry = curve_payload.get("supervised", {}).get(target_key, {})
            for tr in entry.get("roc_traces", []):
                fig.add_trace(
                    go.Scatter(
                        x=tr["x"],
                        y=tr["y"],
                        mode="lines",
                        name=f"{tr['name']} (AUC={tr['auc']:.3f})",
                        line=dict(width=1.6),
                    )
                )
            macro = entry.get("macro_roc")
            if macro:
                fig.add_trace(
                    go.Scatter(
                        x=macro["x"],
                        y=macro["y"],
                        mode="lines",
                        name=f"Macro-avg (AUC={macro['auc']:.3f})",
                        line=dict(color="#f8fafc", width=2.8, dash="dash"),
                    )
                )
        if fig.data:
            fig.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Random Chance",
                    line=dict(color="#64748b", dash="dot", width=1.2),
                    showlegend=False,
                )
            )
            fig.update_layout(
                title=f"{target_key} — Interactive ROC Curves",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                xaxis=dict(range=[0.0, 1.0]),
                yaxis=dict(range=[0.0, 1.03]),
            )
            return apply_soc_plotly_theme(fig, height=450)

    if target_key == "Unsupervised Anomaly" and fallback_anomaly_rows:
        scores = {str(r["Detector"]): float(r.get("ROC_AUC", 0.0)) for r in fallback_anomaly_rows}
        return _plot_fallback_class_bars(
            scores, "Unsupervised Detectors — ROC-AUC (Stub Fallback)", "ROC_AUC"
        )
    return _plot_fallback_class_bars(
        fallback_per_class_auc, f"{target_key} — Per-Class ROC-AUC (Stub Fallback)", "ROC_AUC"
    )


def plot_interactive_pr_curves(
    curve_payload: dict[str, Any],
    target_key: str,
    fallback_per_class_ap: dict[str, float] | None = None,
    fallback_anomaly_rows: list[dict[str, Any]] | None = None,
) -> go.Figure:
    """Interactive Plotly Precision-Recall curves for supervised models or anomaly detectors."""
    if curve_payload.get("available"):
        fig = go.Figure()
        if target_key == "Unsupervised Anomaly":
            traces = curve_payload.get("anomaly_pr", [])
            for tr in traces:
                fig.add_trace(
                    go.Scatter(
                        x=tr["x"],
                        y=tr["y"],
                        mode="lines",
                        name=f"{tr['name']} (AP={tr['ap']:.3f})",
                        line=dict(width=2.6 if tr["name"] == "Autoencoder" else 1.8),
                    )
                )
        else:
            entry = curve_payload.get("supervised", {}).get(target_key, {})
            for tr in entry.get("pr_traces", []):
                fig.add_trace(
                    go.Scatter(
                        x=tr["x"],
                        y=tr["y"],
                        mode="lines",
                        name=f"{tr['name']} (AP={tr['ap']:.3f})",
                        line=dict(width=1.6),
                    )
                )
        if fig.data:
            fig.update_layout(
                title=f"{target_key} — Interactive Precision-Recall Curves",
                xaxis_title="Recall",
                yaxis_title="Precision",
                xaxis=dict(range=[0.0, 1.0]),
                yaxis=dict(range=[0.0, 1.03]),
            )
            return apply_soc_plotly_theme(fig, height=450)

    if target_key == "Unsupervised Anomaly" and fallback_anomaly_rows:
        scores = {str(r["Detector"]): float(r.get("PR_AUC", 0.0)) for r in fallback_anomaly_rows}
        return _plot_fallback_class_bars(scores, "Unsupervised Detectors — PR-AUC (Stub Fallback)", "PR_AUC")
    return _plot_fallback_class_bars(
        fallback_per_class_ap, f"{target_key} — Per-Class PR-AUC (Stub Fallback)", "PR_AUC"
    )


def plot_interactive_ae_percentile_tradeoff(percentile_sweep: list[dict[str, Any]]) -> go.Figure:
    """Interactive Plotly line chart of Autoencoder Precision/Recall/F1/FPR across percentiles."""
    fig = go.Figure()
    if percentile_sweep:
        df = pd.DataFrame(percentile_sweep).sort_values("percentile")
        for col, label, color in (
            ("precision", "Precision", "#3b82f6"),
            ("recall", "Recall", "#f97316"),
            ("f1", "F1 Score", "#22c55e"),
            ("fpr", "FPR", "#ef4444"),
        ):
            if col in df.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df["percentile"],
                        y=df[col],
                        mode="lines+markers",
                        name=label,
                        line=dict(color=color, width=2.4),
                        marker=dict(size=8),
                    )
                )
    fig.update_layout(
        title="Autoencoder Threshold Percentile Trade-Off",
        xaxis_title="Benign Calibration Percentile",
        yaxis_title="Score",
        yaxis=dict(range=[0.0, 1.03]),
    )
    return apply_soc_plotly_theme(fig, height=380)


def plot_interactive_ae_mse_distribution(
    curve_payload: dict[str, Any],
    ae_eval: dict[str, Any] | None = None,
) -> go.Figure:
    """Interactive Autoencoder log10 MSE separation histogram (with per-class fallback in stub mode)."""
    mse_info = curve_payload.get("ae_mse") or {}
    if mse_info.get("benign_log10") and mse_info.get("attack_log10"):
        fig = go.Figure()
        fig.add_trace(
            go.Histogram(
                x=mse_info["benign_log10"],
                name="Benign",
                histnorm="probability density",
                nbinsx=55,
                opacity=0.65,
                marker_color="#22c55e",
            )
        )
        fig.add_trace(
            go.Histogram(
                x=mse_info["attack_log10"],
                name="Attack",
                histnorm="probability density",
                nbinsx=55,
                opacity=0.65,
                marker_color="#ef4444",
            )
        )
        fig.add_vline(
            x=float(mse_info["threshold_log10"]),
            line_dash="dash",
            line_color="#f8fafc",
            annotation_text=f"Threshold={mse_info['threshold']:.4f}",
            annotation_position="top right",
        )
        fig.update_layout(
            barmode="overlay",
            title="Reconstruction MSE Distribution (log10 scale)",
            xaxis_title="log10(Reconstruction MSE)",
            yaxis_title="Density",
        )
        return apply_soc_plotly_theme(fig, height=380)

    per_cls = (ae_eval or {}).get("per_class_anomaly_detection_rate", {})
    scores = {str(k): float(v.get("flagged_rate", 0.0)) for k, v in per_cls.items()}
    return _plot_fallback_class_bars(
        scores, "Autoencoder Per-Class Anomaly Flagged Rate (Stub Fallback)", "Flagged_Rate"
    )
