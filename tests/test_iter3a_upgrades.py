from __future__ import annotations

import polars as pl

from contracts.regimes import ScoreRegime
from models.bundle_builder import build_game_parameter_bundle
from scenarios.aggregator import summarize_players_overall
from simulator.monte_carlo import run_monte_carlo_simulation
from ui.visual_assets import build_team_visual_catalog, relative_luminance


def test_dark_mode_accent_guarantees_high_contrast_for_dark_jerseys() -> None:
    cat = build_team_visual_catalog()
    for abbr in ("HOU", "PHI", "CHI", "BAL", "NE", "LV", "NYJ", "SEA"):
        vis = cat[abbr]
        assert relative_luminance(vis.accent_color) >= 0.11


def test_positional_funnel_role_breakout_and_exact_scrimmage_quantiles() -> None:
    schedules = pl.DataFrame({
        "game_id": ["2026_16_HOU_PHI"],
        "season": [2026],
        "week": [16],
        "home_team": ["PHI"],
        "away_team": ["HOU"],
        "home_qb_id": ["00-PHIQB"],
        "away_qb_id": ["00-HOUQB"],
        "roof": ["outdoors"],
        "wind": [5.0],
        "temp": [46.0],
        "spread_line": [-3.5],
        "total_line": [45.0],
    })

    rosters = pl.DataFrame({
        "season": [2026] * 10,
        "week": [15] * 10,
        "team": ["HOU", "HOU", "HOU", "HOU", "HOU", "PHI", "PHI", "PHI", "PHI", "PHI"],
        "gsis_id": [
            "00-HOUQB", "00-HOURB", "00-HOUWR_OLD", "00-HOUWR_NEW", "00-HOUTE",
            "00-PHIQB", "00-PHIRB", "00-PHIWR1", "00-PHIWR2", "00-PHITE",
        ],
        "full_name": [
            "HOU QB", "HOU Dual RB", "HOU Early WR", "HOU Breakout WR", "HOU TE",
            "PHI QB", "PHI RB", "PHI WR1", "PHI WR2", "PHI TE",
        ],
        "position": ["QB", "RB", "WR", "WR", "TE", "QB", "RB", "WR", "WR", "TE"],
        "status": ["ACT"] * 10,
    })

    rows: list[dict[str, object]] = []
    pid = 1
    for wk in (6, 7, 8, 9, 10, 11, 13, 14, 15):
        hou_wr = "00-HOUWR_NEW" if wk >= 13 else "00-HOUWR_OLD"
        air_y = 16.0 if wk >= 13 else 5.0
        for tm, opp, qb, rb, wr, te in [
            ("HOU", "PHI", "00-HOUQB", "00-HOURB", hou_wr, "00-HOUTE"),
            ("PHI", "HOU", "00-PHIQB", "00-PHIRB", "00-PHIWR1", "00-PHITE"),
        ]:
            for i in range(34):
                is_pass = i < 22
                is_comp = is_pass and (i % 3 != 0)
                rows.append({
                    "game_id": f"2026_{wk:02d}_{tm}",
                    "play_id": pid,
                    "drive": 1 + (i // 8),
                    "qtr": 2,
                    "down": 1 + (i % 3),
                    "ydstogo": 8,
                    "season": 2026,
                    "week": wk,
                    "posteam": tm,
                    "defteam": opp,
                    "play_type": "pass" if is_pass else "run",
                    "qb_dropback": 1 if is_pass else 0,
                    "sack": 0,
                    "qb_scramble": 0,
                    "qb_kneel": 0,
                    "qb_spike": 0,
                    "two_point_attempt": 0,
                    "complete_pass": 1 if is_comp else 0,
                    "air_yards": air_y if is_pass else None,
                    "yards_after_catch": 4.0 if is_comp else None,
                    "yards_gained": (14.5 if is_comp else 0.0) if is_pass else 4.5,
                    "pass_touchdown": 0,
                    "rush_touchdown": 0,
                    "score_differential": 0,
                    "roof": "outdoors",
                    "wind": 4.0,
                    "temp": 52.0,
                    "yardline_100": 55,
                    "game_seconds_remaining": 2400.0 - float(i) * 25.0,
                    "passer_player_id": qb if is_pass else None,
                    "receiver_player_id": (wr if i % 4 != 0 else rb) if is_pass else None,
                    "rusher_player_id": rb if not is_pass else None,
                })
                pid += 1

    pbp = pl.DataFrame(rows, infer_schema_length=None)
    bundle = build_game_parameter_bundle(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        game_id="2026_16_HOU_PHI",
        as_of_season=2026,
        as_of_week=15,
    )

    hou_map = {p.gsis_id: p for p in bundle.away.players}
    assert (
        hou_map["00-HOUWR_NEW"].target_share_by_regime[ScoreRegime.TIED]
        > hou_map["00-HOUWR_OLD"].target_share_by_regime[ScoreRegime.TIED]
    )
    assert (
        hou_map["00-HOUWR_NEW"].efficiency_by_regime[ScoreRegime.TIED].yards_per_catch_shape
        < hou_map["00-HOUWR_OLD"].efficiency_by_regime[ScoreRegime.TIED].yards_per_catch_shape
    )

    sim_out = run_monte_carlo_simulation(bundle, n_sims=800, seed=42)
    ov = summarize_players_overall(sim_out.ledger)
    rb_row = ov.filter(pl.col("gsis_id") == "00-HOURB").to_dicts()[0]
    assert float(rb_row["scrim_yds_p10"]) >= float(rb_row["rec_yds_p10"]) + float(rb_row["rush_yds_p10"]) - 0.2
    assert float(rb_row["scrim_yds_p90"]) <= float(rb_row["rec_yds_p90"]) + float(rb_row["rush_yds_p90"]) + 0.2
