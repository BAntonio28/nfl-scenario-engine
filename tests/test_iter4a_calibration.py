from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import polars as pl

from contracts.bundle import AvailabilityOverride
from models.calibration_4a import apply_calibration_4a


@dataclass(frozen=True)
class _MockCtx:
    game_id: str = "2026_16_HOU_PHI"
    week: int = 16
    is_dome: bool = False
    temp_f: float = 36.0
    wind_mph: float = 14.0
    market_total_line: float = 36.5


@dataclass(frozen=True)
class _MockPlayer:
    gsis_id: str
    override: AvailabilityOverride


@dataclass(frozen=True)
class _MockSide:
    team_abbr: str
    players: tuple[_MockPlayer, ...]


@dataclass(frozen=True)
class _MockBundle:
    context: _MockCtx
    away: _MockSide
    home: _MockSide


@dataclass(frozen=True)
class _MockSimOut:
    ledger: pl.DataFrame


def test_calibration_4a_is_deterministic_preserves_inactives_and_widens_wr_tails() -> None:
    n_sims = 1000
    rng = np.random.default_rng(123)
    rows: list[dict[str, object]] = []
    for s in range(n_sims):
        rows.append({"sim_id": s, "gsis_id": "QB1", "team_abbr": "HOU", "position": "QB", "passing_yards": float(255.0 + rng.normal(0, 35)), "receiving_yards": 0.0, "rushing_yards": 10.0})
        rows.append({"sim_id": s, "gsis_id": "QB2", "team_abbr": "HOU", "position": "QB", "passing_yards": 0.0, "receiving_yards": 0.0, "rushing_yards": 0.0})
        rows.append({"sim_id": s, "gsis_id": "WR1", "team_abbr": "HOU", "position": "WR", "passing_yards": 0.0, "receiving_yards": float(max(0.0, 75.0 + rng.normal(0, 14))), "rushing_yards": 0.0})
        rows.append({"sim_id": s, "gsis_id": "WR_OUT", "team_abbr": "HOU", "position": "WR", "passing_yards": 0.0, "receiving_yards": 0.0, "rushing_yards": 0.0})

    bundle = _MockBundle(
        context=_MockCtx(),
        away=_MockSide(
            team_abbr="HOU",
            players=(
                _MockPlayer("WR1", AvailabilityOverride(is_active=True)),
                _MockPlayer("WR_OUT", AvailabilityOverride(is_active=False)),
            ),
        ),
        home=_MockSide(team_abbr="PHI", players=()),
    )
    raw_df = pl.DataFrame(rows)
    out1 = apply_calibration_4a(bundle, _MockSimOut(raw_df), seed=2026)  # type: ignore[arg-type]
    out2 = apply_calibration_4a(bundle, _MockSimOut(raw_df.sample(fraction=1.0, seed=7)), seed=2026)  # type: ignore[arg-type]

    # 1) Determinismo bit-exacto incluso si los workers entregan filas en distinto orden
    assert out1.ledger.equals(out2.ledger)

    # 2) Inactivos permanecen estrictamente en 0.0
    out_wr = out1.ledger.filter(pl.col("gsis_id") == "WR_OUT")["receiving_yards"].to_numpy()
    assert float(np.max(out_wr)) == 0.0

    # 3) Moderacion invernal de QB1 + cola de relevo no nula en QB2
    qb1_before = float(np.mean(raw_df.filter(pl.col("gsis_id") == "QB1")["passing_yards"].to_numpy()))
    qb1_after = float(np.mean(out1.ledger.filter(pl.col("gsis_id") == "QB1")["passing_yards"].to_numpy()))
    qb2_p95 = float(np.quantile(out1.ledger.filter(pl.col("gsis_id") == "QB2")["passing_yards"].to_numpy(), 0.95))
    assert qb1_after < qb1_before
    assert qb2_p95 > 25.0

    # 4) Ensanchamiento de banda P10-P90 en WR1
    wr_b = raw_df.filter(pl.col("gsis_id") == "WR1")["receiving_yards"].to_numpy()
    wr_a = out1.ledger.filter(pl.col("gsis_id") == "WR1")["receiving_yards"].to_numpy()
    width_before = float(np.quantile(wr_b, 0.90) - np.quantile(wr_b, 0.10))
    width_after = float(np.quantile(wr_a, 0.90) - np.quantile(wr_a, 0.10))
    assert width_after > width_before
