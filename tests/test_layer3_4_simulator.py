from __future__ import annotations

import polars as pl
import pytest

from contracts.bundle import AvailabilityOverride
from contracts.regimes import ALL_REGIMES, ScoreRegime
from models.bundle_builder import build_game_parameter_bundle
from scenarios.aggregator import (
    summarize_matchup_macro,
    summarize_players_by_scenario,
    summarize_players_overall,
)
from simulator.monte_carlo import run_monte_carlo_simulation


def _build_mock_tables() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    schedules = pl.DataFrame({
        "game_id": ["2026_16_BUF_KC"],
        "season": [2026],
        "week": [16],
        "home_team": ["KC"],
        "away_team": ["BUF"],
        "roof": ["outdoors"],
        "wind": [6.0],
        "temp": [45.0],
        "spread_line": [3.5],
        "total_line": [47.5],
    })

    rosters = pl.DataFrame({
        "season": [2026] * 10,
        "week": [15] * 10,
        "team": ["KC", "KC", "KC", "KC", "KC", "BUF", "BUF", "BUF", "BUF", "BUF"],
        "gsis_id": [
            "00-KCQB1", "00-KCRB1", "00-KCRB2", "00-KCWR1", "00-KCTE1",
            "00-BFQB1", "00-BFRB1", "00-BFRB2", "00-BFWR1", "00-BFTE1",
        ],
        "full_name": [
            "KC Quarterback", "KC Lead Back", "KC Backup Back", "KC Alpha WR", "KC Tight End",
            "BUF Quarterback", "BUF Lead Back", "BUF Backup Back", "BUF Alpha WR", "BUF Tight End",
        ],
        "position": ["QB", "RB", "RB", "WR", "TE", "QB", "RB", "RB", "WR", "TE"],
        "status": ["ACT"] * 10,
    })

    rows: list[dict[str, object]] = []
    play_id = 1
    for team, opp, qb, rb1, rb2, wr1, te1 in [
        ("KC", "BUF", "00-KCQB1", "00-KCRB1", "00-KCRB2", "00-KCWR1", "00-KCTE1"),
        ("BUF", "KC", "00-BFQB1", "00-BFRB1", "00-BFRB2", "00-BFWR1", "00-BFTE1"),
    ]:
        for i in range(40):
            is_pass = i < 12
            rows.append({
                "game_id": "2026_15_MOCK",
                "play_id": play_id,
                "drive": 1,
                "season": 2026,
                "week": 15,
                "posteam": team,
                "defteam": opp,
                "play_type": "pass" if is_pass else "run",
                "qb_dropback": 1 if is_pass else 0,
                "sack": 0,
                "qb_scramble": 0,
                "qb_kneel": 0,
                "qb_spike": 0,
                "two_point_attempt": 0,
                "complete_pass": 1 if (is_pass and i % 3 != 0) else 0,
                "yards_gained": 10.0 if is_pass else 4.5,
                "pass_touchdown": 0,
                "rush_touchdown": 0,
                "score_differential": 14,
                "roof": "outdoors",
                "wind": 5.0,
                "yardline_100": 55,
                "game_seconds_remaining": 3600.0 - play_id * 27.0,
                "passer_player_id": qb if is_pass else None,
                "receiver_player_id": (wr1 if i % 2 == 0 else te1) if is_pass else None,
                "rusher_player_id": None if is_pass else (rb1 if i % 4 != 0 else rb2),
            })
            play_id += 1

        for i in range(40):
            is_pass = i < 32
            rows.append({
                "game_id": "2026_14_MOCK",
                "play_id": play_id,
                "drive": 2,
                "season": 2026,
                "week": 14,
                "posteam": team,
                "defteam": opp,
                "play_type": "pass" if is_pass else "run",
                "qb_dropback": 1 if is_pass else 0,
                "sack": 1 if (is_pass and i == 0) else 0,
                "qb_scramble": 0,
                "qb_kneel": 0,
                "qb_spike": 0,
                "two_point_attempt": 0,
                "complete_pass": 1 if (is_pass and i > 8) else 0,
                "yards_gained": 11.5 if is_pass else 4.0,
                "pass_touchdown": 1 if (is_pass and i == 10) else 0,
                "rush_touchdown": 0,
                "score_differential": -14,
                "roof": "outdoors",
                "wind": 5.0,
                "yardline_100": 15 if i == 10 else 60,
                "game_seconds_remaining": 3600.0 - play_id * 22.0,
                "passer_player_id": qb if is_pass else None,
                "receiver_player_id": (wr1 if i % 3 != 0 else te1) if (is_pass and i > 0) else None,
                "rusher_player_id": None if is_pass else rb1,
            })
            play_id += 1

    return pl.DataFrame(rows), schedules, rosters


def test_monte_carlo_and_scenario_slicer_end_to_end() -> None:
    pbp, schedules, rosters = _build_mock_tables()
    bundle = build_game_parameter_bundle(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        game_id="2026_16_BUF_KC",
        as_of_season=2026,
        as_of_week=15,
    )

    sim_out = run_monte_carlo_simulation(bundle, n_sims=1_200, seed=1234)
    macro = summarize_matchup_macro(sim_out, home_team="KC", away_team="BUF")

    assert pytest.approx(sum(macro.home_scenario_probs.values()), abs=1e-4) == 1.0
    assert pytest.approx(sum(macro.away_scenario_probs.values()), abs=1e-4) == 1.0
    assert 30.0 <= (macro.home_mean_pts + macro.away_mean_pts) <= 65.0

    overall = summarize_players_overall(sim_out.ledger)
    by_scen = summarize_players_by_scenario(sim_out.ledger)
    assert not overall.is_empty()
    assert not by_scen.is_empty()

    rb1_scen = {
        str(r["scenario_bucket"]): r
        for r in by_scen.filter(pl.col("gsis_id") == "00-KCRB1").to_dicts()
    }
    if ScoreRegime.BLOWOUT_WIN.value in rb1_scen and ScoreRegime.BLOWOUT_LOSS.value in rb1_scen:
        assert float(rb1_scen[ScoreRegime.BLOWOUT_WIN.value]["car_mean"]) > float(
            rb1_scen[ScoreRegime.BLOWOUT_LOSS.value]["car_mean"]
        )


def test_playoff_quarter_cap_reduces_starter_volume_in_simulation() -> None:
    pbp, schedules, rosters = _build_mock_tables()
    full_bundle = build_game_parameter_bundle(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        game_id="2026_16_BUF_KC",
        as_of_season=2026,
        as_of_week=15,
    )
    rest_bundle = build_game_parameter_bundle(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        game_id="2026_16_BUF_KC",
        as_of_season=2026,
        as_of_week=15,
        overrides={"00-KCRB1": AvailabilityOverride(is_active=True, max_quarter_active=2)},
    )

    sim_full = summarize_players_overall(run_monte_carlo_simulation(full_bundle, n_sims=800, seed=77).ledger)
    sim_rest = summarize_players_overall(run_monte_carlo_simulation(rest_bundle, n_sims=800, seed=77).ledger)

    car_full = float(sim_full.filter(pl.col("gsis_id") == "00-KCRB1").to_dicts()[0]["car_mean"])
    car_rest = float(sim_rest.filter(pl.col("gsis_id") == "00-KCRB1").to_dicts()[0]["car_mean"])
    car_rb2_full = float(sim_full.filter(pl.col("gsis_id") == "00-KCRB2").to_dicts()[0]["car_mean"])
    car_rb2_rest = float(sim_rest.filter(pl.col("gsis_id") == "00-KCRB2").to_dicts()[0]["car_mean"])

    assert car_rest < car_full * 0.70
    assert car_rb2_rest > car_rb2_full * 1.25
    assert len(ALL_REGIMES) == 5
