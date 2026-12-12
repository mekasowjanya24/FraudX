"""Verify app.dashboard imports cleanly without executing UI side effects."""

import importlib


def test_dashboard_module_imports():
    """Dashboard module must import cleanly and expose main() and chart builders."""
    dashboard = importlib.import_module("app.dashboard")
    assert callable(dashboard.main)
    assert callable(dashboard.build_probability_gauge)
    assert callable(dashboard.build_shap_bar_chart)
    assert callable(dashboard.build_confusion_heatmap)
    assert callable(dashboard.build_pr_curve_figure)
    assert callable(dashboard.build_cost_curve_figure)
    assert callable(dashboard.build_drift_replay_figure)
