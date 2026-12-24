from __future__ import annotations

import math
from typing import Any
import polars as pl

TEAM_ALIAS_MAP: dict[str, str] = {
    "LAR": "LA",
    "STL": "LA",
    "SL": "LA",
    "WSH": "WAS",
    "OAK": "LV",
    "SD": "LAC",
    "JAC": "JAX",
    "CLV": "CLE",
    "BLT": "BAL",
    "ARZ": "ARI",
    "HST": "HOU",
}

SKILL_POSITIONS: set[str] = {"QB", "RB", "WR", "TE", "FB"}

INDICATOR_MARKER_COLS: set[str] = {
    "posteam_norm",
    "defteam_norm",
    "ind_dropback",
    "ind_sack",
    "ind_scramble",
    "ind_complete",
    "ind_pass_td",
    "ind_rush_td",
    "clean_rec_yards",
    "clean_rush_yards",
    "clean_passer_id",
    "clean_receiver_id",
    "clean_rusher_id",
    "ind_targeted_pass",
    "ind_designed_carry",
}


def normalize_team_abbr(abbr: str) -> str:
    clean = abbr.strip().upper()
    return TEAM_ALIAS_MAP.get(clean, clean)


def polars_norm_team_expr(col_name: str) -> pl.Expr:
    expr = pl.col(col_name).cast(pl.String, strict=False).str.strip_chars().str.to_uppercase()
    for old_abbr, new_abbr in TEAM_ALIAS_MAP.items():
        expr = pl.when(expr == old_abbr).then(pl.lit(new_abbr)).otherwise(expr)
    return expr


def safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(num) or math.isinf(num) else num


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def logit(p: float) -> float:
    p_c = clamp(p, 1e-4, 1.0 - 1e-4)
    return math.log(p_c / (1.0 - p_c))


def inv_logit(x: float) -> float:
    x_c = clamp(x, -12.0, 12.0)
    return 1.0 / (1.0 + math.exp(-x_c))


def hierarchical_prob_shrinkage(
    obs_success_w: float,
    obs_total_w: float,
    entity_all_prob: float,
    league_all_prob: float,
    league_regime_prob: float,
    prior_strength: float,
    logit_shift: float = 0.0,
) -> float:
    prior_logit = (
        logit(league_regime_prob)
        + (logit(entity_all_prob) - logit(league_all_prob))
        + logit_shift
    )
    shifted_prior_p = inv_logit(prior_logit)
    denom = obs_total_w + prior_strength
    if denom <= 0.0:
        return shifted_prior_p
    post = (obs_success_w + prior_strength * shifted_prior_p) / denom
    return clamp(post, 1e-4, 1.0 - 1e-4)


def hierarchical_mean_shrinkage(
    obs_sum_w: float,
    obs_total_w: float,
    entity_all_mean: float,
    league_all_mean: float,
    league_regime_mean: float,
    prior_strength: float,
) -> float:
    shifted_prior_mean = league_regime_mean + (entity_all_mean - league_all_mean)
    denom = obs_total_w + prior_strength
    if denom <= 0.0:
        return shifted_prior_mean
    return (obs_sum_w + prior_strength * shifted_prior_mean) / denom


def normalize_simplex(weights: dict[str, float]) -> dict[str, float]:
    if not weights:
        raise ValueError("No se puede normalizar un diccionario vacio.")
    clean = {k: max(0.0, float(v)) for k, v in weights.items()}
    total = sum(clean.values())
    if total <= 0.0:
        n = float(len(clean))
        norm = {k: 1.0 / n for k in clean}
    else:
        norm = {k: v / total for k, v in clean.items()}

    top_key = next(iter(norm))
    for k, v in norm.items():
        if v > norm[top_key]:
            top_key = k
    residual = 1.0 - sum(norm.values())
    norm[top_key] = clamp(norm[top_key] + residual, 0.0, 1.0)
    return norm


def ensure_pbp_indicators(pbp_pit: pl.DataFrame) -> pl.DataFrame:
    cols = set(pbp_pit.columns)
    if INDICATOR_MARKER_COLS.issubset(cols):
        return pbp_pit

    def _bin_col(name: str) -> pl.Expr:
        if name in cols:
            return pl.col(name).cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
        return pl.lit(0.0)

    sack_expr = _bin_col("sack")
    scramble_expr = _bin_col("qb_scramble")

    if "qb_dropback" in cols:
        dropback_expr = (
            pl.when(pl.col("qb_dropback").is_not_null())
            .then(pl.col("qb_dropback").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0))
            .otherwise(
                pl.when((pl.col("play_type") == "pass") | (scramble_expr > 0.0))
                .then(pl.lit(1.0))
                .otherwise(pl.lit(0.0))
            )
        )
    else:
        dropback_expr = (
            pl.when((pl.col("play_type") == "pass") | (scramble_expr > 0.0))
            .then(pl.lit(1.0))
            .otherwise(pl.lit(0.0))
        )

    yards_base = (
        pl.col("yards_gained").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
        if "yards_gained" in cols
        else pl.lit(0.0)
    )
    rec_yards_expr = (
        pl.col("receiving_yards").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(yards_base)
        if "receiving_yards" in cols
        else yards_base
    )
    rush_yards_expr = (
        pl.col("rushing_yards").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(yards_base)
        if "rushing_yards" in cols
        else yards_base
    )

    passer_id_expr = (
        pl.col("passer_player_id").cast(pl.String, strict=False)
        if "passer_player_id" in cols
        else pl.lit(None).cast(pl.String)
    )
    rec_id_expr = (
        pl.col("receiver_player_id").cast(pl.String, strict=False)
        if "receiver_player_id" in cols
        else pl.lit(None).cast(pl.String)
    )
    rush_id_expr = (
        pl.col("rusher_player_id").cast(pl.String, strict=False)
        if "rusher_player_id" in cols
        else pl.lit(None).cast(pl.String)
    )
    defteam_expr = (
        polars_norm_team_expr("defteam")
        if "defteam" in cols
        else pl.lit("UNK")
    )

    return pbp_pit.with_columns([
        polars_norm_team_expr("posteam").alias("posteam_norm"),
        defteam_expr.alias("defteam_norm"),
        dropback_expr.alias("ind_dropback"),
        sack_expr.alias("ind_sack"),
        scramble_expr.alias("ind_scramble"),
        _bin_col("complete_pass").alias("ind_complete"),
        _bin_col("pass_touchdown").alias("ind_pass_td"),
        _bin_col("rush_touchdown").alias("ind_rush_td"),
        rec_yards_expr.alias("clean_rec_yards"),
        rush_yards_expr.alias("clean_rush_yards"),
        passer_id_expr.alias("clean_passer_id"),
        rec_id_expr.alias("clean_receiver_id"),
        rush_id_expr.alias("clean_rusher_id"),
        (
            (dropback_expr > 0.0)
            & (sack_expr == 0.0)
            & (scramble_expr == 0.0)
            & rec_id_expr.is_not_null()
            & (rec_id_expr != "")
        ).cast(pl.Float64).alias("ind_targeted_pass"),
        (
            (dropback_expr == 0.0)
            & (pl.col("play_type") == "run")
            & rush_id_expr.is_not_null()
            & (rush_id_expr != "")
        ).cast(pl.Float64).alias("ind_designed_carry"),
    ])
