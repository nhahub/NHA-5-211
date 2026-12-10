"""Tests for Streamlit dashboard components and graceful error handling."""

from __future__ import annotations

from pathlib import Path

from dashboard.components.cards import threat_badge_html, threat_badge_text
from dashboard.components.charts import (
    plot_attack_class_donut,
    plot_attack_port_heatmap,
    plot_confidence_histogram,
    plot_interactive_ae_mse_distribution,
    plot_interactive_ae_percentile_tradeoff,
    plot_interactive_confusion_matrix,
    plot_interactive_pr_curves,
    plot_interactive_roc_curves,
    plot_model_confidence_bar,
    plot_threat_level_donut,
    plot_timeline_area,
    plot_top_attacking_ips,
    plot_top_destination_ports,
)
from dashboard.data_access import generate_demo_logs
from dashboard.pages.overview import filter_detection_logs


def test_dashboard_charts_and_badges_render_cleanly() -> None:
    df_demo = generate_demo_logs(n_rows=80, seed=42)
    assert len(df_demo) == 80

    assert "threat-critical" in threat_badge_html("Critical")
    assert "Critical" in threat_badge_text("Critical")

    # Empty threat selection must keep every row; non-empty selection must filter cleanly.
    assert len(filter_detection_logs(df_demo, [], [], 0.0)) == len(df_demo)
    crit_only = filter_detection_logs(df_demo, ["Critical"], [], 0.0)
    assert set(crit_only["threat_level"].unique()).issubset({"Critical"})
    assert len(crit_only) < len(df_demo)

    for fig in (
        plot_attack_class_donut(df_demo),
        plot_threat_level_donut(df_demo),
        plot_timeline_area(df_demo),
        plot_confidence_histogram(df_demo),
        plot_model_confidence_bar(df_demo),
        plot_top_attacking_ips(df_demo),
        plot_top_destination_ports(df_demo),
        plot_attack_port_heatmap(df_demo),
        plot_interactive_confusion_matrix(
            [[0.9, 0.1], [0.2, 0.8]], ["BENIGN", "Attack"], "CM", cm_raw=[[90, 10], [20, 80]]
        ),
        plot_interactive_roc_curves(
            {"available": False},
            "XGBoost",
            fallback_per_class_auc={"BENIGN": 0.99, "Bot": 0.95},
        ),
        plot_interactive_pr_curves(
            {"available": False},
            "XGBoost",
            fallback_per_class_ap={"BENIGN": 0.99, "Bot": 0.88},
        ),
        plot_interactive_ae_percentile_tradeoff(
            [{"percentile": 90.0, "precision": 0.6, "recall": 0.7, "f1": 0.65, "fpr": 0.1}]
        ),
        plot_interactive_ae_mse_distribution(
            {
                "ae_mse": {
                    "benign_log10": [-2.0, -1.8],
                    "attack_log10": [-0.8, -0.5],
                    "threshold": 0.02,
                    "threshold_log10": -1.7,
                }
            }
        ),
    ):
        assert fig is not None
        assert len(fig.data) >= 1


def _rendered_markdown(at) -> str:
    parts = [str(m.value) for m in at.markdown]
    parts.extend(str(c.value) for c in at.caption)
    return " ".join(parts)


def _dataframe_columns(at) -> set[str]:
    cols: set[str] = set()
    for df_el in at.dataframe:
        value = getattr(df_el, "value", None)
        if value is None:
            continue
        try:
            cols.update(str(c) for c in value.columns)
        except AttributeError:
            continue
    return cols


def test_model_artifact_summary_counts_and_hybrid_readiness() -> None:
    from dashboard.pages.overview import model_artifact_summary
    from src.utils.model_registry import EXPECTED_MODEL_NAMES

    full = {name: object() for name in EXPECTED_MODEL_NAMES}
    assert model_artifact_summary(full) == ("6 / 6", "Hybrid Ensemble Ready")
    # One supervised model plus the autoencoder is enough for hybrid inference.
    assert model_artifact_summary({"XGBoost": object(), "Autoencoder": object()}) == (
        "2 / 6",
        "Hybrid Ensemble Ready",
    )
    # Anomaly-only variants do not make the hybrid ensemble usable.
    assert model_artifact_summary({"VAE": object(), "Autoencoder (Deep Reg)": object()}) == (
        "2 / 6",
        "Partial ensemble",
    )
    assert model_artifact_summary({}) == ("0 / 6", "Not Trained")


def test_streamlit_apptest_smoke_with_existing_artifacts() -> None:
    from streamlit.testing.v1 import AppTest

    from dashboard.data_access import load_cached_artifacts
    from dashboard.pages.overview import model_artifact_summary

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=90)
    at.run()
    assert not at.exception
    assert len(at.tabs) >= 7
    assert "System Settings" not in " ".join(str(t.label) for t in at.tabs)
    md = _rendered_markdown(at)
    assert "XGBoost Deployment Profiles" in md
    assert "class_weight" in md
    # Adapt to the artifact state: real binaries (6 / 6) or LFS stubs in CI (0 / 6).
    expected_value, expected_caption = model_artifact_summary(load_cached_artifacts().models)
    assert "Model Artifacts Online" in md
    assert expected_value in md
    assert expected_caption in md
    assert "Focus_Mean_Recall" in _dataframe_columns(at)


def test_streamlit_apptest_graceful_degradation_without_models(tmp_path: Path, monkeypatch) -> None:
    """Dashboard degrades cleanly with a clear banner when models/ is empty or LFS pointers."""
    from streamlit.testing.v1 import AppTest

    from dashboard.data_access import (
        build_test_detection_logs,
        load_cached_artifacts,
        load_diagnostic_eval_payload,
        load_model_metadata,
    )
    from src.config import get_app_config

    empty_models = tmp_path / "empty_models"
    empty_models.mkdir(parents=True, exist_ok=True)
    # Place an unfetched Git LFS pointer stub to simulate Docker/clone without git lfs pull
    (empty_models / "best_mlp.keras").write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:0000\nsize 1234\n",
        encoding="utf-8",
    )

    cfg_copy = get_app_config().model_copy(deep=True)
    cfg_copy.paths.models_dir = str(empty_models)
    monkeypatch.setattr("dashboard.data_access.get_app_config", lambda *args, **kwargs: cfg_copy)
    load_cached_artifacts.clear()
    build_test_detection_logs.clear()
    load_diagnostic_eval_payload.clear()
    load_model_metadata.clear()

    try:
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        at = AppTest.from_file(str(app_path), default_timeout=90)
        at.run()
        assert not at.exception
        assert len(at.tabs) >= 7
        warnings_text = " ".join(str(w.value) for w in at.warning)
        assert "Git LFS" in warnings_text or "Absent" in warnings_text
        # Deployment-profile and validation-only trade-off metadata still render in stub mode.
        md = _rendered_markdown(at)
        assert "XGBoost Deployment Profiles" in md
        assert "class_weight" in md
        assert "0 / 6" in md
        assert "Model Artifacts Online" in md
        assert "Not Trained" in md
        assert "Focus_Mean_Recall" in _dataframe_columns(at)
    finally:
        load_cached_artifacts.clear()
        build_test_detection_logs.clear()
        load_diagnostic_eval_payload.clear()
        load_model_metadata.clear()
