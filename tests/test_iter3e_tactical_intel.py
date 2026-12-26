from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from contracts.bundle import GameContextMeta
from models.m4_defense_context import DefensiveContextModifiers
from ui.charts import (
    PLOTLY_CLEAN_CONFIG,
    build_head_to_head_exceedance_chart,
    build_player_projection_waterfall_chart,
    build_tactical_matchup_heatmap,
)
from ui.tactical_insights import (
    compute_league_tactical_fingerprints,
    compute_player_opportunity_metrics,
    compute_player_projection_waterfall,
    find_historical_twin_games,
    inspect_matchup_environment,
)


def test_environment_detector_catches_rain_and_short_week() -> None:
    sched_row = {
        "away_rest": 4,
        "home_rest": 7,
        "surface": "grass",
        "weather": "61 deg F, Heavy Rain Showers, Humidity 92%",
    }
    alert = inspect_matchup_environment(sched_row, is_dome=False, wind_mph=8.0, temp_f=61.0)
    assert alert.is_short_week_away is True
    assert alert.is_short_week_home is False
    assert alert.rest_diff_home_minus_away == 3
    assert alert.precipitation_flag is True
    assert len(alert.alert_badges) >= 3


def test_tactical_fingerprints_wopr_and_twin_games_respect_point_in_time() -> None:
    sched_rows = [
        {
            "game_id": "2026_12_BUF_KC",
            "season": 2026,
            "week": 12,
            "home_team": "KC",
            "away_team": "BUF",
            "spread_line": 3.0,
            "total_line": 46.5,
            "roof": "outdoors",
            "home_score": 24,
            "away_score": 21,
        },
        {
            "game_id": "2026_14_HOU_PHI",
            "season": 2026,
            "week": 14,
            "home_team": "PHI",
            "away_team": "HOU",
            "spread_line": -6.5,
            "total_line": 37.5,
            "roof": "outdoors",
            "home_score": 16,
            "away_score": 20,
        },
        # Partido futuro (Semana 17) con marcador simulado: NO debe aparecer jamas como Partido Gemelo en Sem 16!
        {
            "game_id": "2026_17_FUTURE_LEAK",
            "season": 2026,
            "week": 17,
            "home_team": "PHI",
            "away_team": "HOU",
            "spread_line": -7.0,
            "total_line": 36.5,
            "roof": "outdoors",
            "home_score": 10,
            "away_score": 31,
        },
    ]
    schedules = pl.DataFrame(sched_rows)

    pbp_rows: list[dict[str, object]] = []
    pid = 1
    for wk in (13, 14, 15, 17):
        for i in range(10):
            pbp_rows.append({
                "game_id": f"2026_{wk:02d}_HOU_PHI",
                "play_id": pid,
                "season": 2026,
                "week": wk,
                "posteam": "HOU",
                "defteam": "PHI",
                "play_type": "pass" if i < 7 else "run",
                "qb_dropback": 1 if i < 7 else 0,
                "sack": 0,
                "qb_kneel": 0,
                "qb_spike": 0,
                "two_point_attempt": 0,
                "complete_pass": 1 if i < 5 else 0,
                "yards_gained": 22.0 if i == 0 else (11.0 if i < 5 else (5.0 if i >= 7 else 0.0)),
                "air_yards": (16.0 if i < 3 else 8.0) if i < 7 else None,
                "yards_after_catch": 6.5 if i < 5 else 0.0,
                "yardline_100": 8 if i == 7 else 50,
                "score_differential": 0,
                "receiver_player_id": "00-NICO" if (i < 5) else ("00-WR2" if i < 7 else None),
                "receiver_player_name": "N.Collins" if (i < 5) else ("X.Hutchinson" if i < 7 else None),
                "rusher_player_id": "00-MARKS" if i >= 7 else None,
                "rusher_player_name": "W.Marks" if i >= 7 else None,
            })
            pid += 1

    pbp = pl.DataFrame(pbp_rows, infer_schema_length=None)
    fp_df, has_ext = compute_league_tactical_fingerprints(pbp=pbp, season=2026, as_of_week=15)
    assert fp_df.height == 32
    assert has_ext is False  # Funciona sin fallar incluso antes de sincronizar shotgun/qb_hit

    opp_m = compute_player_opportunity_metrics(
        pbp=pbp, season=2026, as_of_week=15, away_abbr="HOU", home_abbr="PHI", window_weeks=4
    )
    assert opp_m["00-NICO"]["wopr"] > opp_m["00-WR2"]["wopr"]
    assert opp_m["00-MARKS"]["gz_share_pct"] > 50.0

    twins = find_historical_twin_games(
        pbp=pbp,
        schedules=schedules,
        fingerprints_df=fp_df,
        target_game_id="2026_16_HOU_PHI",
        target_season=2026,
        as_of_week=15,
        away_abbr="HOU",
        home_abbr="PHI",
        target_spread=-7.0,
        target_total=36.5,
        target_is_dome=False,
        top_k=3,
    )
    assert len(twins) == 2
    assert all("Sem 17" not in str(t["Antecedente"]) for t in twins)

    hou_fp = fp_df.filter(pl.col("team_abbr") == "HOU").to_dicts()[0]
    phi_fp = fp_df.filter(pl.col("team_abbr") == "PHI").to_dicts()[0]
    fig_hm = build_tactical_matchup_heatmap(hou_fp, phi_fp, "HOU", "PHI")
    assert fig_hm.layout.dragmode is False


def test_waterfall_identity_and_exceedance_curve() -> None:
    d_mods = DefensiveContextModifiers(
        opponent_abbr="PHI",
        def_sack_mult=1.0,
        def_catch_rate_mult=1.02,
        def_yards_per_catch_mult=1.05,
        def_yards_per_carry_mult=1.04,
        def_pos_catch_mult={"WR": 1.03, "TE": 1.0, "RB": 1.0},
        def_pos_ypc_mult={"WR": 1.06, "TE": 1.0, "RB": 1.0},
    )
    wf = compute_player_projection_waterfall(
        player_profile=None,
        def_mods=d_mods,
        recent_avg=61.4,
        has_recent_games=True,
        tied_scen_p50=70.2,
        overall_p50=74.8,
        metric_col="receiving_yards",
    )
    assert pytest.approx(sum(wf.steps_values[:-1]), abs=0.05) == 74.8

    fig_wf = build_player_projection_waterfall_chart(
        wf.steps_labels, wf.steps_values, wf.steps_measures, "Nico Collins", "Yardas Recepcion", 74.8
    )
    assert fig_wf.layout.dragmode is False

    s_a = np.linspace(30.0, 140.0, 200)
    s_b = np.linspace(15.0, 115.0, 200)
    fig_ex = build_head_to_head_exceedance_chart(s_a, "Marks", "#10B981", s_b, "Collins", "#F59E0B", "Yardas Totales")
    assert fig_ex.layout.dragmode is False
    assert PLOTLY_CLEAN_CONFIG["displayModeBar"] is False
    _ = GameContextMeta
