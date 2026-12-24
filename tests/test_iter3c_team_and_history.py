from __future__ import annotations

import polars as pl

from ui.team_player_history import (
    compute_league_team_profiles,
    extract_player_last_n_games,
)
from ui.visual_assets import (
    build_team_visual_catalog,
    perceptual_color_distance,
    relative_luminance,
    resolve_distinct_pair_colors,
)


def test_player_last5_and_team_rankings_respect_strict_point_in_time() -> None:
    # Semanas 11..15 ya jugadas + Semana 16 futura (con marcador para simular backtest sin fuga!)
    sched_rows: list[dict[str, object]] = []
    pbp_rows: list[dict[str, object]] = []
    pid = 1
    for wk in range(10, 17):
        hs = 17 if wk < 16 else 45
        as_ = 27 if wk < 16 else 3
        gid = f"2026_{wk:02d}_HOU_PHI"
        sched_rows.append({
            "game_id": gid,
            "season": 2026,
            "week": wk,
            "home_team": "PHI",
            "away_team": "HOU",
            "home_score": hs,
            "away_score": as_,
        })
        for tm, opp, rb_id, yds in [("HOU", "PHI", "00-MARKS", 18.0), ("PHI", "HOU", "00-SAQUON", 9.0)]:
            for i in range(6):
                pbp_rows.append({
                    "game_id": gid,
                    "play_id": pid,
                    "drive": 1,
                    "down": 1,
                    "ydstogo": 10,
                    "season": 2026,
                    "week": wk,
                    "posteam": tm,
                    "defteam": opp,
                    "play_type": "run",
                    "qb_dropback": 0,
                    "sack": 0,
                    "qb_scramble": 0,
                    "qb_kneel": 0,
                    "qb_spike": 0,
                    "two_point_attempt": 0,
                    "complete_pass": 0,
                    "yards_gained": yds if wk < 16 else 99.0,
                    "rushing_yards": yds if wk < 16 else 99.0,
                    "pass_touchdown": 0,
                    "rush_touchdown": 1 if i == 0 else 0,
                    "yardline_100": 15 if i == 0 else 55,
                    "passer_player_id": None,
                    "receiver_player_id": None,
                    "rusher_player_id": rb_id,
                })
                pid += 1

    schedules = pl.DataFrame(sched_rows)
    pbp = pl.DataFrame(pbp_rows, infer_schema_length=None)

    # Corte Point-in-Time en Semana 15: NO debe incluir Semana 16 y debe devolver exactamente las Semanas 11..15
    last5 = extract_player_last_n_games(
        pbp=pbp,
        schedules=schedules,
        snaps=None,
        gsis_id="00-MARKS",
        team_abbr="HOU",
        season=2026,
        as_of_week=15,
        limit=5,
    )
    assert len(last5) == 5
    assert [int(g["week"]) for g in last5] == [11, 12, 13, 14, 15]
    assert all(float(g["scrimmage_yards"]) == 108.0 for g in last5)

    league_df = compute_league_team_profiles(pbp=pbp, schedules=schedules, season=2026, as_of_week=15)
    assert league_df.height == 32

    hou_row = league_df.filter(pl.col("team_abbr") == "HOU").to_dicts()[0]
    phi_row = league_df.filter(pl.col("team_abbr") == "PHI").to_dicts()[0]

    # En Semanas 10..15 (6 juegos), HOU gano los 6 (27-17); Semana 16 (45-3 PHI) queda bloqueada por Point-in-Time
    assert hou_row["record_str"] == "6-0"
    assert hou_row["streak_str"] == "G6"
    assert hou_row["last5_str"] == "5-0"
    assert int(hou_row["off_pts_rank"]) == 1
    assert int(hou_row["power_rank"]) < int(phi_row["power_rank"])


def test_elevated_dark_contrast_and_distinct_pair_colors() -> None:
    cat = build_team_visual_catalog()
    for vis in cat.values():
        assert relative_luminance(vis.accent_color) >= 0.17

    c1, c2 = resolve_distinct_pair_colors("#E31837", "#D50A0A")
    assert perceptual_color_distance(c1, c2) >= 150.0
