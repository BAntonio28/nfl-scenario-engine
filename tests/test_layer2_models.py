from __future__ import annotations

import polars as pl
import pytest

from contracts.bundle import AvailabilityOverride
from contracts.regimes import ALL_REGIMES, ScoreRegime
from models.bundle_builder import build_game_parameter_bundle


def _synthetic_nfl_tables() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    schedules = pl.DataFrame({
        "game_id": ["2026_16_BUF_KC", "2026_16_MIA_CLE"],
        "season": [2026, 2026],
        "week": [16, 16],
        "home_team": ["KC", "CLE"],
        "away_team": ["BUF", "MIA"],
        "roof": ["outdoors", "outdoors"],
        "wind": [6.0, 24.0],
        "temp": [45.0, 22.0],
        "spread_line": [2.5, -1.5],
        "total_line": [48.5, 41.0],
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
            is_pass = i < 10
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
                "complete_pass": 1 if is_pass else 0,
                "yards_gained": 9.0 if is_pass else 4.5,
                "pass_touchdown": 0,
                "rush_touchdown": 0,
                "score_differential": 14,
                "roof": "outdoors",
                "wind": 5.0,
                "yardline_100": 55,
                "game_seconds_remaining": 3600.0 - play_id * 32.0,
                "passer_player_id": qb if is_pass else None,
                "receiver_player_id": (wr1 if i % 2 == 0 else te1) if is_pass else None,
                "rusher_player_id": None if is_pass else (rb1 if i % 5 != 0 else rb2),
            })
            play_id += 1

        for i in range(40):
            is_pass = i < 34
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
                "complete_pass": 1 if (is_pass and i > 5) else 0,
                "yards_gained": 11.0 if is_pass else 3.8,
                "pass_touchdown": 1 if (is_pass and i == 10) else 0,
                "rush_touchdown": 0,
                "score_differential": -14,
                "roof": "outdoors",
                "wind": 5.0,
                "yardline_100": 15 if i == 10 else 60,
                "game_seconds_remaining": 3600.0 - play_id * 21.0,
                "passer_player_id": qb if is_pass else None,
                "receiver_player_id": (wr1 if i % 3 != 0 else te1) if (is_pass and i > 0) else None,
                "rusher_player_id": None if is_pass else rb1,
            })
            play_id += 1

    pbp = pl.DataFrame(rows)
    return pbp, schedules, rosters


def test_layer2_builds_valid_bundle_and_learns_regime_tactics() -> None:
    pbp, schedules, rosters = _synthetic_nfl_tables()
    bundle = build_game_parameter_bundle(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        game_id="2026_16_BUF_KC",
        as_of_season=2026,
        as_of_week=15,
    )
    kc_s1 = bundle.home.tactics_by_regime[ScoreRegime.BLOWOUT_WIN]
    kc_s5 = bundle.home.tactics_by_regime[ScoreRegime.BLOWOUT_LOSS]
    assert kc_s5.pass_play_prob > kc_s1.pass_play_prob + 0.15


def test_positional_injury_redistribution_prioritizes_backup_rb() -> None:
    pbp, schedules, rosters = _synthetic_nfl_tables()

    healthy = build_game_parameter_bundle(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        game_id="2026_16_BUF_KC",
        as_of_season=2026,
        as_of_week=15,
    )
    injured = build_game_parameter_bundle(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        game_id="2026_16_BUF_KC",
        as_of_season=2026,
        as_of_week=15,
        overrides={"00-KCRB1": AvailabilityOverride(is_active=False)},
    )

    healthy_map = {p.gsis_id: p for p in healthy.home.players}
    injured_map = {p.gsis_id: p for p in injured.home.players}

    rb1_out = injured_map["00-KCRB1"]
    assert not rb1_out.override.is_active
    for r in ALL_REGIMES:
        assert rb1_out.carry_share_by_regime[r] == 0.0

    rb2_gain = (
        injured_map["00-KCRB2"].carry_share_by_regime[ScoreRegime.BLOWOUT_WIN]
        - healthy_map["00-KCRB2"].carry_share_by_regime[ScoreRegime.BLOWOUT_WIN]
    )
    wr1_gain = (
        injured_map["00-KCWR1"].carry_share_by_regime[ScoreRegime.BLOWOUT_WIN]
        - healthy_map["00-KCWR1"].carry_share_by_regime[ScoreRegime.BLOWOUT_WIN]
    )
    assert rb2_gain > wr1_gain * 3.0

    for r in ALL_REGIMES:
        tot_car = sum(
            p.carry_share_by_regime[r] for p in injured.home.players if p.override.is_active
        )
        tot_tgt = sum(
            p.target_share_by_regime[r] for p in injured.home.players if p.override.is_active
        )
        assert pytest.approx(tot_car, abs=1e-6) == 1.0
        assert pytest.approx(tot_tgt, abs=1e-6) == 1.0
