from __future__ import annotations

from enum import Enum
import polars as pl


class ScoreRegime(str, Enum):
    BLOWOUT_WIN = "S1_BLOWOUT_WIN"    # Ventaja >= +9 pts (2+ posesiones)
    CLOSE_WIN = "S2_CLOSE_WIN"        # Ventaja de +1 a +8 pts (1 posesion)
    TIED = "S3_TIED"                  # Empate exacto (0 pts)
    CLOSE_LOSS = "S4_CLOSE_LOSS"      # Desventaja de -1 a -8 pts (1 posesion)
    BLOWOUT_LOSS = "S5_BLOWOUT_LOSS"  # Desventaja <= -9 pts (2+ posesiones)


ALL_REGIMES: tuple[ScoreRegime, ...] = tuple(ScoreRegime)


def classify_score_diff(score_diff: int | float) -> ScoreRegime:
    if score_diff >= 9:
        return ScoreRegime.BLOWOUT_WIN
    if score_diff >= 1:
        return ScoreRegime.CLOSE_WIN
    if score_diff == 0:
        return ScoreRegime.TIED
    if score_diff >= -8:
        return ScoreRegime.CLOSE_LOSS
    return ScoreRegime.BLOWOUT_LOSS


def polars_regime_expr(diff_col: str = "score_differential") -> pl.Expr:
    col = pl.col(diff_col)
    return (
        pl.when(col >= 9).then(pl.lit(ScoreRegime.BLOWOUT_WIN.value))
        .when(col >= 1).then(pl.lit(ScoreRegime.CLOSE_WIN.value))
        .when(col == 0).then(pl.lit(ScoreRegime.TIED.value))
        .when(col >= -8).then(pl.lit(ScoreRegime.CLOSE_LOSS.value))
        .otherwise(pl.lit(ScoreRegime.BLOWOUT_LOSS.value))
    )
