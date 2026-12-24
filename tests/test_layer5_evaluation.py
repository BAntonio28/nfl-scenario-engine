from __future__ import annotations

from pathlib import Path
import numpy as np
import polars as pl
import pytest

from evaluation.metrics import (
    compute_batch_crps,
    compute_empirical_crps,
    compute_multiclass_brier,
    evaluate_validation_gate,
)
from evaluation.walk_forward import (
    check_report_against_saved_baseline,
    run_walk_forward_backtest,
)


def test_crps_exact_identities_and_batch_parity() -> None:
    det = np.full(500, 62.5, dtype=np.float64)
    assert pytest.approx(compute_empirical_crps(det, 80.0), abs=1e-9) == 17.5

    rng = np.random.default_rng(42)
    dist = np.asarray(rng.normal(62.5, 16.0, size=2_000), dtype=np.float64)
    assert compute_empirical_crps(dist, 80.0) < 17.5

    mat = np.asarray(rng.gamma(2.0, 15.0, size=(12, 400)), dtype=np.float64)
    obs = np.asarray(rng.gamma(2.0, 15.0, size=12), dtype=np.float64)
    batch_vals = compute_batch_crps(mat, obs)
    for idx in range(12):
        assert pytest.approx(float(batch_vals[idx]), abs=1e-11) == compute_empirical_crps(
            mat[idx], float(obs[idx])
        )


def test_validation_gate_rejects_degraded_model() -> None:
    ok_verdict = evaluate_validation_gate(
        candidate_crps=14.10,
        reference_crps=14.25,
        candidate_scenario_brier=0.610,
        reference_scenario_brier=0.615,
    )
    assert ok_verdict.approved

    bad_verdict = evaluate_validation_gate(
        candidate_crps=14.85,
        reference_crps=14.25,
        candidate_scenario_brier=0.612,
        reference_scenario_brier=0.615,
    )
    assert not bad_verdict.approved
    assert "RECHAZADO por CRPS" in bad_verdict.reasons[0]
    assert compute_multiclass_brier([1.0, 0.0, 0.0, 0.0, 0.0], 0) == 0.0


def test_walk_forward_backtest_end_to_end_and_json_gate(tmp_path: Path) -> None:
    schedules = pl.DataFrame({
        "game_id": ["2026_14_BUF_KC", "2026_15_BUF_KC"],
        "season": [2026, 2026],
        "week": [14, 15],
        "home_team": ["KC", "KC"],
        "away_team": ["BUF", "BUF"],
        "home_score": [27, 31],
        "away_score": [20, 17],
        "result": [7, 14],
        "overtime": [0, 0],
        "roof": ["outdoors", "outdoors"],
        "wind": [5.0, 8.0],
        "temp": [48.0, 42.0],
        "spread_line": [3.0, 6.5],
        "total_line": [47.5, 48.0],
    })

    rosters = pl.DataFrame({
        "season": [2026] * 20,
        "week": [14] * 10 + [15] * 10,
        "team": ["KC", "KC", "KC", "KC", "KC", "BUF", "BUF", "BUF", "BUF", "BUF"] * 2,
        "gsis_id": [
            "00-KCQB1", "00-KCRB1", "00-KCRB2", "00-KCWR1", "00-KCTE1",
            "00-BFQB1", "00-BFRB1", "00-BFRB2", "00-BFWR1", "00-BFTE1",
        ] * 2,
        "full_name": [
            "KC QB", "KC RB1", "KC RB2", "KC WR1", "KC TE1",
            "BUF QB", "BUF RB1", "BUF RB2", "BUF WR1", "BUF TE1",
        ] * 2,
        "position": ["QB", "RB", "RB", "WR", "TE", "QB", "RB", "RB", "WR", "TE"] * 2,
        "status": ["ACT"] * 20,
    })

    rows: list[dict[str, object]] = []
    play_id = 1
    for wk, gid in [(14, "2026_14_BUF_KC"), (15, "2026_15_BUF_KC")]:
        for team, opp, qb, rb1, rb2, wr1, te1, sdiff in [
            ("KC", "BUF", "00-KCQB1", "00-KCRB1", "00-KCRB2", "00-KCWR1", "00-KCTE1", 10),
            ("BUF", "KC", "00-BFQB1", "00-BFRB1", "00-BFRB2", "00-BFWR1", "00-BFTE1", -10),
        ]:
            for i in range(45):
                is_pass = i < (18 if sdiff > 0 else 30)
                rows.append({
                    "game_id": gid,
                    "play_id": play_id,
                    "drive": 1 + (i // 8),
                    "qtr": 1 + (i // 12),
                    "season": 2026,
                    "week": wk,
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
                    "yards_gained": 10.5 if (is_pass and i % 3 != 0) else (0.0 if is_pass else 4.4),
                    "pass_touchdown": 1 if (is_pass and i == 4) else 0,
                    "rush_touchdown": 1 if ((not is_pass) and i == 25) else 0,
                    "score_differential": sdiff,
                    "roof": "outdoors",
                    "wind": 6.0,
                    "yardline_100": 14 if i in {4, 25} else 55,
                    "game_seconds_remaining": max(10.0, 3600.0 - float(i) * 26.0),
                    "passer_player_id": qb if is_pass else None,
                    "receiver_player_id": (wr1 if i % 2 == 0 else te1) if is_pass else None,
                    "rusher_player_id": None if is_pass else (rb1 if i % 4 != 0 else rb2),
                })
                play_id += 1

    pbp = pl.DataFrame(rows)

    report = run_walk_forward_backtest(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        snap_counts=None,
        season=2026,
        start_week=15,
        end_week=15,
        n_sims=400,
        seed=99,
    )
    assert report.n_games == 1
    assert report.overall_player_crps > 0.0
    assert len(report.by_position) >= 3

    baseline_file = tmp_path / "baseline_v1.json"
    report.save_json(baseline_file)
    verdict = check_report_against_saved_baseline(report, baseline_file)
    assert verdict.approved
