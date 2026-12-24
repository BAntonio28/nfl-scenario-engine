from __future__ import annotations

import math
from typing import Any
import polars as pl
from contracts.bundle import GameContextMeta
from contracts.regimes import polars_regime_expr

PBP_CANONICAL_COLUMNS: tuple[str, ...] = (
    "game_id",
    "play_id",
    "drive",
    "qtr",
    "down",
    "ydstogo",
    "season",
    "week",
    "posteam",
    "defteam",
    "play_type",
    "qb_dropback",
    "sack",
    "qb_scramble",
    "qb_kneel",
    "qb_spike",
    "two_point_attempt",
    "complete_pass",
    "yards_gained",
    "air_yards",
    "yards_after_catch",
    "passing_yards",
    "receiving_yards",
    "rushing_yards",
    "pass_touchdown",
    "rush_touchdown",
    "score_differential",
    "roof",
    "wind",
    "temp",
    "yardline_100",
    "game_seconds_remaining",
    "passer_player_id",
    "passer_player_name",
    "receiver_player_id",
    "receiver_player_name",
    "rusher_player_id",
    "rusher_player_name",
)


def _clean_float(val: Any, default: float) -> float:
    if val is None or val == "":
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(num) or math.isinf(num) else num


def build_point_in_time_pbp(
    pbp: pl.DataFrame,
    as_of_season: int,
    as_of_week: int,
    half_life_weeks: float = 8.0,
) -> pl.DataFrame:
    cols_set = set(pbp.columns)
    if {"_pit_as_of_season", "_pit_as_of_week", "score_regime", "recency_weight"}.issubset(cols_set):
        if not pbp.is_empty():
            first_meta = pbp.select(["_pit_as_of_season", "_pit_as_of_week"]).head(1).to_dicts()[0]
            if (
                int(first_meta["_pit_as_of_season"]) == as_of_season
                and int(first_meta["_pit_as_of_week"]) == as_of_week
            ):
                return pbp

    keep_cols = [c for c in PBP_CANONICAL_COLUMNS if c in cols_set]
    pruned = pbp.select(keep_cols) if len(keep_cols) < len(pbp.columns) else pbp

    decay_lambda = math.log(2.0) / half_life_weeks
    as_of_abs_week = as_of_season * 18 + as_of_week

    wind_clean = (
        pl.col("wind")
        .cast(pl.Float64, strict=False)
        .fill_nan(0.0)
        .fill_null(0.0)
        if "wind" in pruned.columns
        else pl.lit(0.0)
    )
    roof_clean = (
        pl.col("roof")
        .cast(pl.String, strict=False)
        .fill_null("outdoors")
        .str.to_lowercase()
        if "roof" in pruned.columns
        else pl.lit("outdoors")
    )
    yl_clean = (
        pl.col("yardline_100").cast(pl.Float64, strict=False).fill_nan(50.0).fill_null(50.0)
        if "yardline_100" in pruned.columns
        else pl.lit(50.0)
    )

    return (
        pruned
        .filter(
            (pl.col("season") < as_of_season)
            | ((pl.col("season") == as_of_season) & (pl.col("week") <= as_of_week))
        )
        .filter(
            pl.col("play_type").is_in(["pass", "run"])
            & (pl.col("qb_kneel").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) == 0.0)
            & (pl.col("qb_spike").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) == 0.0)
            & (pl.col("two_point_attempt").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) == 0.0)
            & pl.col("posteam").is_not_null()
            & pl.col("score_differential").is_not_null()
        )
        .with_columns([
            polars_regime_expr("score_differential").alias("score_regime"),
            roof_clean.is_in(["dome", "closed"]).alias("is_dome"),
            ((~roof_clean.is_in(["dome", "closed"])) & (wind_clean >= 15.0)).alias("high_wind_flag"),
            (yl_clean <= 20.0).alias("is_redzone"),
            (
                (-(decay_lambda) * (as_of_abs_week - (pl.col("season") * 18 + pl.col("week"))))
                .exp()
                .alias("recency_weight")
            ),
            pl.lit(as_of_season).cast(pl.Int32).alias("_pit_as_of_season"),
            pl.lit(as_of_week).cast(pl.Int32).alias("_pit_as_of_week"),
        ])
    )


def extract_game_context(
    schedules: pl.DataFrame,
    game_id: str,
    as_of_season: int,
    as_of_week: int,
) -> GameContextMeta:
    row_df = schedules.filter(pl.col("game_id") == game_id)
    if row_df.height != 1:
        raise ValueError(f"Se esperaba 1 partido para game_id={game_id}, encontrados={row_df.height}")

    row = row_df.to_dicts()[0]
    roof = str(row.get("roof") or "outdoors").strip().lower()
    is_dome = roof in {"dome", "closed"}

    wind_val = 0.0 if is_dome else max(0.0, _clean_float(row.get("wind"), 0.0))
    temp_val = 70.0 if is_dome else _clean_float(row.get("temp"), 65.0)
    spread_val = _clean_float(row.get("spread_line"), 0.0)
    total_val = max(20.0, _clean_float(row.get("total_line"), 44.5))

    return GameContextMeta(
        game_id=str(row["game_id"]),
        season=int(row["season"]),
        week=int(row["week"]),
        as_of_season=as_of_season,
        as_of_week=as_of_week,
        is_dome=is_dome,
        wind_mph=wind_val,
        temp_f=temp_val,
        nflverse_spread_line=spread_val,
        market_total_line=total_val,
    )
