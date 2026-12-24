from __future__ import annotations

import polars as pl

from contracts.regimes import ScoreRegime
from models.bundle_builder import build_game_parameter_bundle
from scenarios.aggregator import summarize_players_overall
from simulator.monte_carlo import run_monte_carlo_simulation


def test_recent_qb_starter_beats_benched_veteran_from_prior_weeks() -> None:
    schedules = pl.DataFrame({
        "game_id": ["2026_15_NE_KC"],
        "season": [2026],
        "week": [15],
        "home_team": ["KC"],
        "away_team": ["NE"],
        "roof": ["outdoors"],
        "wind": [4.0],
        "temp": [50.0],
        "spread_line": [7.5],
        "total_line": [44.5],
    })

    rosters = pl.DataFrame({
        "season": [2026] * 9,
        "week": [14] * 9,
        "team": ["KC", "KC", "KC", "KC", "NE", "NE", "NE", "NE", "NE"],
        "gsis_id": [
            "00-KCQB1", "00-KCRB1", "00-KCWR1", "00-KCTE1",
            "00-NEQBOLD", "00-NEQBNEW", "00-NERB1", "00-NEWR1", "00-NETE1",
        ],
        "full_name": [
            "KC Starter QB", "KC RB1", "KC WR1", "KC TE1",
            "NE Benched Vet QB", "NE Current Starter QB", "NE RB1", "NE WR1", "NE TE1",
        ],
        "position": ["QB", "RB", "WR", "TE", "QB", "QB", "RB", "WR", "TE"],
        "status": ["ACT"] * 9,
    })

    rows: list[dict[str, object]] = []
    pid = 1
    for wk in range(1, 7):
        for i in range(30):
            rows.append({
                "game_id": f"2026_{wk:02d}_MOCK",
                "play_id": pid,
                "drive": 1,
                "season": 2026,
                "week": wk,
                "posteam": "NE",
                "defteam": "KC",
                "play_type": "pass",
                "qb_dropback": 1,
                "sack": 0,
                "qb_scramble": 0,
                "qb_kneel": 0,
                "qb_spike": 0,
                "two_point_attempt": 0,
                "complete_pass": 1 if i % 2 == 0 else 0,
                "yards_gained": 7.5 if i % 2 == 0 else 0.0,
                "pass_touchdown": 0,
                "rush_touchdown": 0,
                "score_differential": -3,
                "roof": "outdoors",
                "wind": 5.0,
                "yardline_100": 60,
                "game_seconds_remaining": 1800.0,
                "passer_player_id": "00-NEQBOLD",
                "receiver_player_id": "00-NEWR1",
                "rusher_player_id": None,
            })
            pid += 1

    for wk in (13, 14):
        for i in range(32):
            rows.append({
                "game_id": f"2026_{wk:02d}_MOCK_NE",
                "play_id": pid,
                "drive": 1,
                "season": 2026,
                "week": wk,
                "posteam": "NE",
                "defteam": "KC",
                "play_type": "pass" if i < 24 else "run",
                "qb_dropback": 1 if i < 24 else 0,
                "sack": 0,
                "qb_scramble": 0,
                "qb_kneel": 0,
                "qb_spike": 0,
                "two_point_attempt": 0,
                "complete_pass": 1 if (i < 24 and i % 3 != 0) else 0,
                "yards_gained": 12.5 if (i < 24 and i % 3 != 0) else (4.2 if i >= 24 else 0.0),
                "pass_touchdown": 1 if i == 5 else 0,
                "rush_touchdown": 0,
                "score_differential": 0,
                "roof": "outdoors",
                "wind": 4.0,
                "yardline_100": 15 if i == 5 else 55,
                "game_seconds_remaining": 2400.0 - float(i) * 26.0,
                "passer_player_id": "00-NEQBNEW" if i < 24 else None,
                "receiver_player_id": "00-NEWR1" if i < 24 else None,
                "rusher_player_id": "00-NERB1" if i >= 24 else None,
            })
            pid += 1

        for i in range(30):
            rows.append({
                "game_id": f"2026_{wk:02d}_MOCK_KC",
                "play_id": pid,
                "drive": 2,
                "season": 2026,
                "week": wk,
                "posteam": "KC",
                "defteam": "NE",
                "play_type": "pass" if i < 18 else "run",
                "qb_dropback": 1 if i < 18 else 0,
                "sack": 0,
                "qb_scramble": 0,
                "qb_kneel": 0,
                "qb_spike": 0,
                "two_point_attempt": 0,
                "complete_pass": 1 if (i < 18 and i % 3 != 0) else 0,
                "yards_gained": 11.5 if (i < 18 and i % 3 != 0) else (4.5 if i >= 18 else 0.0),
                "pass_touchdown": 0,
                "rush_touchdown": 0,
                "score_differential": 3,
                "roof": "outdoors",
                "wind": 4.0,
                "yardline_100": 50,
                "game_seconds_remaining": 2400.0 - float(i) * 27.0,
                "passer_player_id": "00-KCQB1" if i < 18 else None,
                "receiver_player_id": "00-KCWR1" if i < 18 else None,
                "rusher_player_id": "00-KCRB1" if i >= 18 else None,
            })
            pid += 1

    pbp = pl.DataFrame(rows, infer_schema_length=None)
    bundle = build_game_parameter_bundle(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        game_id="2026_15_NE_KC",
        as_of_season=2026,
        as_of_week=14,
    )

    ne_qbs = [p for p in bundle.away.players if p.position == "QB"]
    assert ne_qbs[0].gsis_id == "00-NEQBNEW"

    eff_new = ne_qbs[0].efficiency_by_regime[ScoreRegime.TIED]
    eff_old = ne_qbs[1].efficiency_by_regime[ScoreRegime.TIED]
    assert eff_new.yards_per_catch_mean > eff_old.yards_per_catch_mean + 1.0

    sim = summarize_players_overall(run_monte_carlo_simulation(bundle, n_sims=400, seed=11).ledger)
    att_new = float(sim.filter(pl.col("gsis_id") == "00-NEQBNEW").to_dicts()[0]["pass_att_mean"])
    att_old = float(sim.filter(pl.col("gsis_id") == "00-NEQBOLD").to_dicts()[0]["pass_att_mean"])
    assert att_new > 25.0
    assert att_old < 3.0 and att_new > att_old * 10.0
