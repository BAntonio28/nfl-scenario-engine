from __future__ import annotations

import numpy as np

from ui.charts import (
    PLOTLY_CLEAN_CONFIG,
    build_backtest_reliability_chart,
    build_head_to_head_distribution_chart,
    build_player_last5_trend_chart,
)
from ui.visual_assets import build_team_visual_catalog


def test_plotly_clean_config_disables_buttons_and_enables_wheel_zoom() -> None:
    assert PLOTLY_CLEAN_CONFIG["displayModeBar"] is False
    assert PLOTLY_CLEAN_CONFIG["displaylogo"] is False
    assert PLOTLY_CLEAN_CONFIG["scrollZoom"] is True
    assert PLOTLY_CLEAN_CONFIG["responsive"] is True

    cat = build_team_visual_catalog()
    fig_h2h = build_head_to_head_distribution_chart(
        np.linspace(25.0, 120.0, 100),
        "Jugador A",
        cat["HOU"].accent_color,
        np.linspace(20.0, 110.0, 100),
        "Jugador B",
        cat["PHI"].accent_color,
        "Yardas Totales",
    )
    assert fig_h2h.layout.dragmode is False
    assert fig_h2h.layout.xaxis.automargin is True
    assert fig_h2h.layout.yaxis.automargin is True

    fig_l5 = build_player_last5_trend_chart(
        recent_games=[
            {
                "short_x_label": "S15<br>vs MIA",
                "matchup_label": "Sem 15 vs MIA",
                "result_label": "G 20-12",
                "scrimmage_yards": 88.0,
                "snap_pct": 70.0,
            }
        ],
        full_name="Woody Marks",
        metric_col="scrimmage_yards",
        metric_label="Yardas Totales",
        proj_p10=45.0,
        proj_p50=90.0,
        proj_p90=140.0,
    )
    assert fig_l5.layout.dragmode is False

    fig_rel = build_backtest_reliability_chart({"scenario_predicted_freq": {}, "scenario_observed_freq": {}})
    assert fig_rel.layout.dragmode is False
