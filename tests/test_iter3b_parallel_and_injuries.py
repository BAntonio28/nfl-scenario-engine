from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from contracts.bundle import AvailabilityOverride
from models.bundle_builder import build_game_parameter_bundle
from models.injury_report import (
    build_auto_injury_overrides,
    extract_game_injury_report,
    merge_injury_and_manual_overrides,
)
from simulator.monte_carlo import run_monte_carlo_simulation


def test_official_injury_report_translates_out_doubtful_questionable_and_veteran_rest() -> None:
    injuries = pl.DataFrame({
        "season": [2026, 2026, 2026, 2026, 2026, 2026],
        "week": [16, 16, 16, 16, 16, 17],
        "team": ["HOU", "HOU", "PHI", "PHI", "PHI", "HOU"],
        "gsis_id": ["00-HOUT", "00-HQDNP", "00-PDOUBT", "00-PREST", "00-PCLEAR", "00-HFUTURE"],
        "full_name": ["HOU Out WR", "HOU Q DNP RB", "PHI Doubt TE", "PHI Vet WR", "PHI Cleared RB", "HOU Future Out"],
        "position": ["WR", "RB", "TE", "WR", "RB", "WR"],
        "report_status": ["Out", "Questionable", "Doubtful", "Questionable", "", "Out"],
        "practice_status": [
            "Did Not Participate In Practice",
            "Did Not Participate In Practice",
            "Limited Participation in Practice",
            "Did Not Participate In Practice",
            "Full Participation in Practice",
            "Did Not Participate In Practice",
        ],
        "report_primary_injury": ["Hamstring", "Ankle", "Knee", "Not Injury Related - Rest", "Shoulder", "Knee"],
    })

    entries = extract_game_injury_report(injuries, season=2026, week=16, home_team="PHI", away_team="HOU")
    by_id = {e.gsis_id: e for e in entries}

    # Candado Point-in-Time: Semana 17 (00-HFUTURE) y jugadores dados de alta (00-PCLEAR) no entran
    assert "00-HFUTURE" not in by_id
    assert "00-PCLEAR" not in by_id

    assert not by_id["00-HOUT"].suggested_override.is_active
    assert not by_id["00-PDOUBT"].suggested_override.is_active
    assert by_id["00-HQDNP"].suggested_override.is_active
    assert pytest.approx(by_id["00-HQDNP"].suggested_override.snap_cap_share, abs=0.01) == 0.72
    # Descanso de veterano no recibe penalizacion
    assert pytest.approx(by_id["00-PREST"].suggested_override.snap_cap_share, abs=0.001) == 1.0

    auto_ov = build_auto_injury_overrides(entries)
    assert "00-PREST" not in auto_ov
    merged = merge_injury_and_manual_overrides(
        auto_ov,
        {"00-PDOUBT": AvailabilityOverride(is_active=True, snap_cap_share=0.60)},
    )
    assert merged["00-PDOUBT"].is_active
    assert pytest.approx(merged["00-PDOUBT"].snap_cap_share, abs=0.001) == 0.60


def test_parallel_monte_carlo_is_bit_exact_deterministic() -> None:
    schedules = pl.DataFrame({
        "game_id": ["2026_16_HOU_PHI"],
        "season": [2026],
        "week": [16],
        "home_team": ["PHI"],
        "away_team": ["HOU"],
        "roof": ["outdoors"],
        "wind": [6.0],
        "temp": [44.0],
        "spread_line": [3.5],
        "total_line": [43.5],
    })
    rosters = pl.DataFrame({
        "season": [2026] * 8,
        "week": [15] * 8,
        "team": ["HOU", "HOU", "HOU", "HOU", "PHI", "PHI", "PHI", "PHI"],
        "gsis_id": ["00-HQB", "00-HRB", "00-HWR", "00-HTE", "00-PQB", "00-PRB", "00-PWR", "00-PTE"],
        "full_name": ["H QB", "H RB", "H WR", "H TE", "P QB", "P RB", "P WR", "P TE"],
        "position": ["QB", "RB", "WR", "TE", "QB", "RB", "WR", "TE"],
        "status": ["ACT"] * 8,
    })

    rows: list[dict[str, object]] = []
    pid = 1
    for wk in (13, 14, 15):
        for tm, opp, qb, rb, wr, te in [
            ("HOU", "PHI", "00-HQB", "00-HRB", "00-HWR", "00-HTE"),
            ("PHI", "HOU", "00-PQB", "00-PRB", "00-PWR", "00-PTE"),
        ]:
            for i in range(28):
                is_p = i < 16
                rows.append({
                    "game_id": f"2026_{wk:02d}_{tm}",
                    "play_id": pid,
                    "drive": 1 + (i // 7),
                    "qtr": 2,
                    "down": 1 + (i % 3),
                    "ydstogo": 8,
                    "season": 2026,
                    "week": wk,
                    "posteam": tm,
                    "defteam": opp,
                    "play_type": "pass" if is_p else "run",
                    "qb_dropback": 1 if is_p else 0,
                    "sack": 0,
                    "qb_scramble": 0,
                    "qb_kneel": 0,
                    "qb_spike": 0,
                    "two_point_attempt": 0,
                    "complete_pass": 1 if (is_p and i % 3 != 0) else 0,
                    "air_yards": 9.5 if is_p else None,
                    "yards_gained": (11.5 if (is_p and i % 3 != 0) else 0.0) if is_p else 4.4,
                    "pass_touchdown": 0,
                    "rush_touchdown": 0,
                    "score_differential": 0,
                    "roof": "outdoors",
                    "wind": 5.0,
                    "temp": 48.0,
                    "yardline_100": 55,
                    "game_seconds_remaining": 2400.0 - float(i) * 26.0,
                    "passer_player_id": qb if is_p else None,
                    "receiver_player_id": (wr if i % 2 == 0 else te) if is_p else None,
                    "rusher_player_id": rb if not is_p else None,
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

    s1 = run_monte_carlo_simulation(bundle, n_sims=600, seed=2026)
    s2 = run_monte_carlo_simulation(bundle, n_sims=600, seed=2026)
    s3 = run_monte_carlo_simulation(bundle, n_sims=600, seed=7777)

    assert np.array_equal(s1.home_scores, s2.home_scores)
    assert np.array_equal(s1.away_scores, s2.away_scores)
    assert s1.ledger.equals(s2.ledger)
    assert not np.array_equal(s1.home_scores, s3.home_scores)
