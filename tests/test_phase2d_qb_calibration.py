from __future__ import annotations

import polars as pl
import pytest

from contracts.bundle import AvailabilityOverride
from contracts.regimes import ScoreRegime
from models.bundle_builder import build_game_parameter_bundle
from scenarios.aggregator import summarize_players_overall
from simulator.monte_carlo import run_monte_carlo_simulation


def test_qb_throwaways_no_double_counting_and_spread_calibration() -> None:
    schedules = pl.DataFrame({
        "game_id": ["2026_16_BUF_KC"],
        "season": [2026],
        "week": [16],
        "home_team": ["KC"],
        "away_team": ["BUF"],
        "home_qb_id": ["00-KCQB1"],
        "away_qb_id": ["00-BFQB1"],
        "roof": ["outdoors"],
        "wind": [4.0],
        "temp": [50.0],
        "spread_line": [3.0],
        "total_line": [46.5],
    })

    rosters = pl.DataFrame({
        "season": [2026] * 10,
        "week": [15] * 10,
        "team": ["KC", "KC", "KC", "KC", "KC", "BUF", "BUF", "BUF", "BUF", "BUF"],
        "gsis_id": [
            "00-KCQB1", "00-KCQB2", "00-KCRB1", "00-KCWR1", "00-KCTE1",
            "00-BFQB1", "00-BFQB2", "00-BFRB1", "00-BFWR1", "00-BFTE1",
        ],
        "full_name": [
            "KC Elite QB1", "KC Weak QB2", "KC RB1", "KC WR1", "KC TE1",
            "BUF QB1", "BUF QB2", "BUF RB1", "BUF WR1", "BUF TE1",
        ],
        "position": ["QB", "QB", "RB", "WR", "TE", "QB", "QB", "RB", "WR", "TE"],
        "status": ["ACT"] * 10,
    })

    rows: list[dict[str, object]] = []
    pid = 1
    for wk in range(10, 16):
        for tm, opp, qb, rb, wr, te in [
            ("KC", "BUF", "00-KCQB1", "00-KCRB1", "00-KCWR1", "00-KCTE1"),
            ("BUF", "KC", "00-BFQB1", "00-BFRB1", "00-BFWR1", "00-BFTE1"),
        ]:
            for i in range(38):
                is_pass = i < 24
                is_comp = is_pass and ((i % 4 != 0) if tm == "KC" else (i % 3 != 0))
                yds = (13.8 if tm == "KC" else 11.0) if is_comp else (4.3 if not is_pass else 0.0)
                rows.append({
                    "game_id": f"2026_{wk:02d}_{tm}",
                    "play_id": pid,
                    "drive": 1 + (i // 8),
                    "qtr": 1 + (i // 10),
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
                    "yards_gained": yds,
                    "pass_touchdown": 1 if (is_comp and i == 5) else 0,
                    "rush_touchdown": 0,
                    "score_differential": 0,
                    "roof": "outdoors",
                    "wind": 4.0,
                    "temp": 52.0,
                    "yardline_100": 14 if i == 5 else 55,
                    "game_seconds_remaining": max(10.0, 3600.0 - float(i) * 26.0),
                    "passer_player_id": qb if is_pass else None,
                    "receiver_player_id": (wr if i % 2 == 0 else te) if is_pass else None,
                    "rusher_player_id": rb if not is_pass else None,
                })
                pid += 1

    pbp = pl.DataFrame(rows, infer_schema_length=None)
    bundle = build_game_parameter_bundle(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        game_id="2026_16_BUF_KC",
        as_of_season=2026,
        as_of_week=15,
    )

    kc_qbs = {p.gsis_id: p for p in bundle.home.players if p.position == "QB"}
    qb1_ypc = kc_qbs["00-KCQB1"].efficiency_by_regime[ScoreRegime.TIED].yards_per_catch_mean
    qb2_ypc = kc_qbs["00-KCQB2"].efficiency_by_regime[ScoreRegime.TIED].yards_per_catch_mean
    assert pytest.approx(qb1_ypc, abs=0.45) == 11.1
    assert qb2_ypc < qb1_ypc

    sim_out = run_monte_carlo_simulation(bundle, n_sims=1_000, seed=2026)
    kc_led = sim_out.ledger.filter(pl.col("team_abbr") == "KC")
    tot_qb_att = float(kc_led.filter(pl.col("position") == "QB")["pass_attempts"].sum())
    tot_rec_tgt = float(kc_led["targets"].sum())
    assert tot_qb_att > tot_rec_tgt * 1.03

    overall = summarize_players_overall(sim_out.ledger)
    qb1_row = overall.filter(pl.col("gsis_id") == "00-KCQB1").to_dicts()[0]
    spread_p90_p10 = float(qb1_row["pass_yds_p90"]) - float(qb1_row["pass_yds_p10"])
    assert spread_p90_p10 >= 145.0

    bundle_no_qb1 = build_game_parameter_bundle(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        game_id="2026_16_BUF_KC",
        as_of_season=2026,
        as_of_week=15,
        overrides={"00-KCQB1": AvailabilityOverride(is_active=False)},
    )
    ov_no_qb1 = summarize_players_overall(run_monte_carlo_simulation(bundle_no_qb1, n_sims=1_000, seed=2026).ledger)
    wr1_with_qb1 = float(overall.filter(pl.col("gsis_id") == "00-KCWR1").to_dicts()[0]["rec_yds_p50"])
    wr1_with_qb2 = float(ov_no_qb1.filter(pl.col("gsis_id") == "00-KCWR1").to_dicts()[0]["rec_yds_p50"])
    assert wr1_with_qb2 < wr1_with_qb1
