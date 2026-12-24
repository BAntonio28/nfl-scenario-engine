from __future__ import annotations

import polars as pl
import pytest
from pydantic import ValidationError

from contracts.bundle import (
    AvailabilityOverride,
    GameContextMeta,
    PlayerEfficiencyProfile,
    PlayerParameterSpec,
    RegimeTacticalProfile,
    TeamParameterBundle,
)
from contracts.regimes import ALL_REGIMES, ScoreRegime, classify_score_diff, polars_regime_expr
from features.point_in_time import build_point_in_time_pbp


def _dummy_eff() -> dict[ScoreRegime, PlayerEfficiencyProfile]:
    profile = PlayerEfficiencyProfile(
        catch_prob_given_target=0.66,
        yards_per_catch_mean=11.2,
        yards_per_catch_shape=2.0,
        yards_per_carry_mean=4.3,
        yards_per_carry_sd=2.9,
        td_prob_redzone_target=0.18,
        td_prob_redzone_carry=0.16,
    )
    return {r: profile for r in ALL_REGIMES}


def _dummy_tactics() -> dict[ScoreRegime, RegimeTacticalProfile]:
    return {
        r: RegimeTacticalProfile(
            seconds_per_play=26.5,
            pass_play_prob=0.58,
            sack_rate_given_dropback=0.06,
            qb_scramble_rate_given_dropback=0.05,
        )
        for r in ALL_REGIMES
    }


def test_polars_and_scalar_regime_parity() -> None:
    diffs = list(range(-25, 26))
    df = pl.DataFrame({"score_differential": diffs}).with_columns(
        polars_regime_expr("score_differential").alias("regime")
    )
    for d, r_polars in zip(diffs, df["regime"].to_list(), strict=True):
        assert classify_score_diff(d).value == r_polars


def test_point_in_time_blocks_future_leakage() -> None:
    with pytest.raises(ValidationError, match="FUGA TEMPORAL DETECTADA"):
        GameContextMeta(
            game_id="2026_16_BUF_KC",
            season=2026,
            week=16,
            as_of_season=2026,
            as_of_week=16,
            is_dome=False,
            nflverse_spread_line=2.5,
            market_total_line=48.5,
        )

    mock_pbp = pl.DataFrame({
        "season": [2026, 2026, 2026],
        "week": [15, 16, 17],
        "play_type": ["pass", "pass", "run"],
        "qb_kneel": [0, 0, 0],
        "qb_spike": [0, 0, 0],
        "two_point_attempt": [0, 0, 0],
        "posteam": ["KC", "KC", "KC"],
        "score_differential": [0, 7, -10],
        "roof": ["outdoors", "outdoors", "dome"],
        "wind": [18.0, 5.0, None],
        "yardline_100": [15, 50, 80],
    })
    clean = build_point_in_time_pbp(mock_pbp, as_of_season=2026, as_of_week=15)
    assert clean.height == 1
    assert clean["week"].to_list() == [15]
    assert clean["score_regime"].to_list() == [ScoreRegime.TIED.value]
    assert clean["high_wind_flag"].to_list() == [True]


def test_playoff_halftime_rest_renormalization() -> None:
    starter = PlayerParameterSpec(
        gsis_id="00-STARTER",
        full_name="WR1 Starter",
        position="WR",
        target_share_by_regime={r: 0.60 for r in ALL_REGIMES},
        carry_share_by_regime={r: 0.10 for r in ALL_REGIMES},
        efficiency_by_regime=_dummy_eff(),
        override=AvailabilityOverride(is_active=True, max_quarter_active=2),
    )
    backup = PlayerParameterSpec(
        gsis_id="00-BACKUP",
        full_name="RB1 / WR2 Depth",
        position="RB",
        target_share_by_regime={r: 0.40 for r in ALL_REGIMES},
        carry_share_by_regime={r: 0.90 for r in ALL_REGIMES},
        efficiency_by_regime=_dummy_eff(),
    )
    team = TeamParameterBundle(
        team_abbr="KC",
        tactics_by_regime=_dummy_tactics(),
        players=(starter, backup),
    )
    t_q2, _ = team.effective_shares(ScoreRegime.CLOSE_WIN, quarter=2)
    t_q3, _ = team.effective_shares(ScoreRegime.CLOSE_WIN, quarter=3)
    assert pytest.approx(t_q2["00-STARTER"]) == 0.60
    assert "00-STARTER" not in t_q3
    assert pytest.approx(t_q3["00-BACKUP"]) == 1.00
