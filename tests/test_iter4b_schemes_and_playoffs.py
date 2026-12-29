from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray
import polars as pl

from contracts.bundle import AvailabilityOverride
from contracts.regimes import ScoreRegime
from models.calibration_4a import apply_calibration_4a
from models.scheme_matchup_4b import (
    compute_and_register_scheme_context,
    get_registered_game_scheme_modifiers,
    set_playoff_mode_override,
)


@dataclass(frozen=True)
class _MockTactics:
    pass_play_prob: float = 0.56
    seconds_per_play: float = 27.5


@dataclass(frozen=True)
class _MockPlayerSpec:
    gsis_id: str
    full_name: str
    position: str
    override: AvailabilityOverride


@dataclass(frozen=True)
class _MockTeamSide:
    team_abbr: str
    players: tuple[_MockPlayerSpec, ...]
    tactics_by_regime: dict[ScoreRegime, _MockTactics]


@dataclass(frozen=True)
class _MockGameCtx:
    game_id: str = '2026_19_BUF_KC'
    season: int = 2026
    week: int = 19
    as_of_week: int = 18
    is_dome: bool = False
    temp_f: float = 48.0
    wind_mph: float = 8.0
    market_total_line: float = 47.5


@dataclass(frozen=True)
class _MockFullBundle:
    context: _MockGameCtx
    away: _MockTeamSide
    home: _MockTeamSide


@dataclass(frozen=True)
class _MockOutWithScores:
    ledger: pl.DataFrame
    home_scores: NDArray[np.int32]
    away_scores: NDArray[np.int32]


def test_scheme_matchup_4b_differentiates_deep_vs_yac_wr_and_playoff_mode() -> None:
    set_playoff_mode_override(None)
    pbp_rows: list[dict[str, object]] = []
    for i in range(40):
        is_deep = i % 2 == 0
        pbp_rows.append({
            'season': 2026,
            'week': 15,
            'game_id': '2026_15_BUF_KC',
            'play_type': 'pass',
            'posteam': 'BUF',
            'defteam': 'KC',
            'qb_dropback': 1,
            'sack': 1 if i < 10 else 0,
            'qb_hit': 1 if i < 24 else 0,
            'complete_pass': 0 if i < 10 else 1,
            'air_yards': 18.0 if is_deep else 3.0,
            'yards_after_catch': 1.0 if is_deep else 9.5,
            'yards_gained': 0.0 if i < 10 else (12.0 if is_deep else 11.5),
            'receiver_player_id': 'WR_DEEP' if is_deep else 'WR_SLOT',
        })
    pbp = pl.DataFrame(pbp_rows)

    base_tactics = {r: _MockTactics() for r in ScoreRegime}
    bundle = _MockFullBundle(
        context=_MockGameCtx(week=19),
        away=_MockTeamSide(
            team_abbr='BUF',
            players=(
                _MockPlayerSpec('WR_DEEP', 'Deep Threat', 'WR', AvailabilityOverride()),
                _MockPlayerSpec('WR_SLOT', 'Slot YAC', 'WR', AvailabilityOverride()),
            ),
            tactics_by_regime=base_tactics,
        ),
        home=_MockTeamSide(team_abbr='KC', players=(), tactics_by_regime=base_tactics),
    )

    adj_bundle = compute_and_register_scheme_context(
        pbp, bundle, as_of_season=2026, as_of_week=18  # type: ignore[arg-type]
    )
    mods = get_registered_game_scheme_modifiers('2026_19_BUF_KC')
    assert mods is not None
    assert mods.playoff_mode is True
    assert mods.player_rec_scheme_mult['WR_SLOT'] > mods.player_rec_scheme_mult['WR_DEEP']
    assert adj_bundle.away.tactics_by_regime[ScoreRegime.CLOSE_LOSS].pass_play_prob > 0.56

    n_s = 400
    h_sc = np.full(n_s, 27, dtype=np.int32)
    a_sc = np.full(n_s, 17, dtype=np.int32)
    led_rows: list[dict[str, object]] = []
    for s in range(n_s):
        led_rows.append({
            'sim_id': s,
            'gsis_id': 'WR_DEEP',
            'team_abbr': 'BUF',
            'position': 'WR',
            'passing_yards': 0.0,
            'receiving_yards': 75.0,
            'rushing_yards': 0.0,
        })
        led_rows.append({
            'sim_id': s,
            'gsis_id': 'WR_SLOT',
            'team_abbr': 'BUF',
            'position': 'WR',
            'passing_yards': 0.0,
            'receiving_yards': 0.0 if s < 300 else 28.0,
            'rushing_yards': 0.0,
        })

    out_cal = apply_calibration_4a(
        adj_bundle,
        _MockOutWithScores(pl.DataFrame(led_rows), h_sc, a_sc),
        seed=2026,
    )
    assert bool(np.all(out_cal.home_scores > out_cal.away_scores))
    assert int(np.sum((out_cal.home_scores - out_cal.away_scores) <= 8)) > 50

    slot_arr = out_cal.ledger.filter(pl.col('gsis_id') == 'WR_SLOT')['receiving_yards'].to_numpy()
    slot_p10 = float(np.quantile(slot_arr, 0.10))
    assert slot_p10 == 0.0
