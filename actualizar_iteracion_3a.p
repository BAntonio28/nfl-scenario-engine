# Archivo: actualizar_iteracion_3a.py
"""
Instalador automatico de la Iteracion 3A (Salto de Calidad Predictiva + Pulido Visual y Pestaña de Auditoria).
Mantiene 100% intactos los contratos en src/contracts/.
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

if sys.version_info < (3, 10):
    raise SystemExit(
        f"ERROR: Se requiere Python >= 3.10. Detectado: {sys.version.split()[0]}"
    )


def detect_project_root() -> Path:
    cwd = Path.cwd()
    if (cwd / "pyproject.toml").exists() and (cwd / "src" / "contracts").exists():
        return cwd
    if (cwd / "nfl_scenario_engine" / "pyproject.toml").exists():
        return cwd / "nfl_scenario_engine"
    raise SystemExit(
        "ERROR: Ejecuta este script dentro de la carpeta 'nfl_scenario_engine'."
    )


POINT_IN_TIME_V3A = """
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
"""


LGBM_MODELS_V3A = """
from __future__ import annotations

from dataclasses import dataclass, field
import importlib
from typing import Any
import numpy as np
from numpy.typing import NDArray
import polars as pl

from contracts.bundle import GameContextMeta
from contracts.regimes import ALL_REGIMES, ScoreRegime
from models.common import (
    clamp,
    ensure_pbp_indicators,
    inv_logit,
    logit,
    polars_norm_team_expr,
    safe_float,
)

CANONICAL_REGIME_SITUATIONS: dict[ScoreRegime, tuple[tuple[float, float, float, float, float, float, float], ...]] = {
    ScoreRegime.BLOWOUT_WIN: (
        (14.0, 1600.0, 3.0, 1.0, 10.0, 68.0, 0.42),
        (13.0, 1100.0, 3.0, 2.0, 6.0, 55.0, 0.33),
        (17.0, 550.0, 4.0, 3.0, 5.0, 45.0, 0.25),
    ),
    ScoreRegime.CLOSE_WIN: (
        (4.0, 2400.0, 2.0, 1.0, 10.0, 70.0, 0.40),
        (6.0, 1300.0, 3.0, 2.0, 7.0, 52.0, 0.35),
        (3.0, 500.0, 4.0, 3.0, 6.0, 42.0, 0.25),
    ),
    ScoreRegime.TIED: (
        (0.0, 3100.0, 1.0, 1.0, 10.0, 75.0, 0.42),
        (0.0, 2100.0, 2.0, 2.0, 7.0, 56.0, 0.33),
        (0.0, 1200.0, 3.0, 3.0, 6.0, 44.0, 0.25),
    ),
    ScoreRegime.CLOSE_LOSS: (
        (-4.0, 2300.0, 2.0, 1.0, 10.0, 72.0, 0.38),
        (-6.0, 1200.0, 3.0, 2.0, 7.0, 54.0, 0.34),
        (-5.0, 420.0, 4.0, 3.0, 7.0, 46.0, 0.28),
    ),
    ScoreRegime.BLOWOUT_LOSS: (
        (-14.0, 1600.0, 3.0, 1.0, 10.0, 74.0, 0.38),
        (-13.0, 950.0, 4.0, 2.0, 8.0, 58.0, 0.34),
        (-17.0, 420.0, 4.0, 3.0, 8.0, 48.0, 0.28),
    ),
}

POS_CODE_MAP: dict[str, float] = {
    "WR": 1.0,
    "TE": 2.0,
    "RB": 3.0,
    "FB": 3.0,
    "QB": 1.65,
}

ROSTER_SLIM_COLS: tuple[str, ...] = (
    "season",
    "week",
    "team",
    "gsis_id",
    "full_name",
    "player_name",
    "position",
    "status",
    "depth_chart_position",
)

SNAP_SLIM_COLS: tuple[str, ...] = (
    "game_id",
    "season",
    "week",
    "team",
    "gsis_id",
    "offense_snaps",
    "offense_pct",
)


def _norm_pos_bucket(raw_pos: str) -> str:
    p = raw_pos.strip().upper()
    if p in {"RB", "FB", "HB", "TB"}:
        return "RB"
    if p == "TE":
        return "TE"
    if p == "QB":
        return "QB"
    return "WR"


@dataclass(frozen=True)
class WeeklyModelContext:
    as_of_season: int
    as_of_week: int
    pbp_ready: pl.DataFrame
    lgbm_enabled: bool
    pass_call_booster: Any
    catch_prob_booster: Any
    yards_per_catch_booster: Any
    team_proe_all: dict[str, float]
    team_proe_by_regime: dict[tuple[str, str], tuple[float, float]]
    qb_cpoe_map: dict[str, tuple[float, float]]
    qb_yoe_map: dict[str, tuple[float, float]]
    rec_croe_map: dict[str, tuple[float, float]]
    rec_yoe_map: dict[str, tuple[float, float]]
    pbp_by_off_team: dict[str, pl.DataFrame] = field(default_factory=dict)
    pbp_by_def_team: dict[str, pl.DataFrame] = field(default_factory=dict)
    rosters_by_team: dict[str, pl.DataFrame] = field(default_factory=dict)
    snaps_by_team: dict[str, pl.DataFrame] = field(default_factory=dict)
    league_m1_all: dict[str, Any] = field(default_factory=dict)
    league_m1_by_reg: dict[str, dict[str, Any]] = field(default_factory=dict)
    league_m4_agg: dict[str, Any] = field(default_factory=dict)
    player_pos_bucket: dict[str, str] = field(default_factory=dict)
    league_pos_def_rates: dict[str, tuple[float, float, float]] = field(default_factory=dict)

    def predict_expected_pass_rate(self, regime: ScoreRegime, context: GameContextMeta) -> float:
        if not self.lgbm_enabled or self.pass_call_booster is None:
            defaults = {
                ScoreRegime.BLOWOUT_WIN: 0.45,
                ScoreRegime.CLOSE_WIN: 0.55,
                ScoreRegime.TIED: 0.57,
                ScoreRegime.CLOSE_LOSS: 0.65,
                ScoreRegime.BLOWOUT_LOSS: 0.74,
            }
            return defaults[regime]

        dome_f = 1.0 if context.is_dome else 0.0
        wind_f = 0.0 if context.is_dome else float(context.wind_mph)
        hw_f = 1.0 if ((not context.is_dome) and wind_f >= 15.0) else 0.0

        sits = CANONICAL_REGIME_SITUATIONS[regime]
        feats = np.zeros((len(sits), 9), dtype=np.float32)
        weights = np.zeros(len(sits), dtype=np.float64)
        for idx, (sdiff, srem, qtr, dn, ytg, yl, w) in enumerate(sits):
            feats[idx, 0] = sdiff
            feats[idx, 1] = srem
            feats[idx, 2] = qtr
            feats[idx, 3] = dn
            feats[idx, 4] = ytg
            feats[idx, 5] = yl
            feats[idx, 6] = dome_f
            feats[idx, 7] = wind_f
            feats[idx, 8] = hw_f
            weights[idx] = w

        raw_pred = np.asarray(self.pass_call_booster.predict(feats), dtype=np.float64)
        return clamp(float(np.sum(raw_pred * weights) / np.sum(weights)), 0.22, 0.86)

    def predict_contextual_catch_and_ypc(
        self,
        position: str,
        regime: ScoreRegime,
        context: GameContextMeta,
    ) -> tuple[float, float]:
        pos_defaults = {
            "WR": (0.625, 12.5),
            "TE": (0.685, 10.5),
            "RB": (0.765, 7.7),
            "FB": (0.750, 6.6),
            "QB": (0.648, 11.1),
        }
        def_c, def_y = pos_defaults.get(position, (0.625, 11.8))
        if position == "QB":
            return def_c, def_y
        if not self.lgbm_enabled or self.catch_prob_booster is None or self.yards_per_catch_booster is None:
            return def_c, def_y

        dome_f = 1.0 if context.is_dome else 0.0
        wind_f = 0.0 if context.is_dome else float(context.wind_mph)
        temp_f = 70.0 if context.is_dome else float(context.temp_f)
        pos_code = POS_CODE_MAP.get(position, 1.0)

        sits = CANONICAL_REGIME_SITUATIONS[regime]
        feats = np.zeros((len(sits), 8), dtype=np.float32)
        weights = np.zeros(len(sits), dtype=np.float64)
        for idx, (sdiff, _srem, _qtr, dn, ytg, yl, w) in enumerate(sits):
            feats[idx, 0] = sdiff
            feats[idx, 1] = dn
            feats[idx, 2] = ytg
            feats[idx, 3] = yl
            feats[idx, 4] = dome_f
            feats[idx, 5] = wind_f
            feats[idx, 6] = temp_f
            feats[idx, 7] = pos_code
            weights[idx] = w

        c_pred = np.asarray(self.catch_prob_booster.predict(feats), dtype=np.float64)
        y_pred = np.asarray(self.yards_per_catch_booster.predict(feats), dtype=np.float64)
        exp_c = clamp(float(np.sum(c_pred * weights) / np.sum(weights)), 0.35, 0.88)
        exp_y = clamp(float(np.sum(y_pred * weights) / np.sum(weights)), 4.5, 17.5)
        return exp_c, exp_y


def attach_pace_once(df: pl.DataFrame) -> pl.DataFrame:
    if "valid_pace_sec" in df.columns:
        return df
    cols = set(df.columns)
    if {"game_id", "game_seconds_remaining"}.issubset(cols):
        sort_cols = ["game_id"] + (["play_id"] if "play_id" in cols else [])
        part_cols = ["game_id", "posteam_norm"] + (
            ["drive"] if "drive" in cols else (["qtr"] if "qtr" in cols else [])
        )
        sec_col = pl.col("game_seconds_remaining").cast(pl.Float64, strict=False)
        ordered = df.sort(sort_cols) if "play_id" in cols else df
        with_dt = ordered.with_columns(
            (sec_col.shift(1).over(part_cols) - sec_col).alias("raw_dt")
        )
        return with_dt.with_columns(
            pl.when((pl.col("raw_dt") >= 2.0) & (pl.col("raw_dt") <= 45.0))
            .then(pl.col("raw_dt"))
            .otherwise(pl.lit(None).cast(pl.Float64))
            .alias("valid_pace_sec")
        )
    return df.with_columns(pl.lit(None).cast(pl.Float64).alias("valid_pace_sec"))


def _extract_play_call_matrix(df: pl.DataFrame) -> NDArray[np.float32]:
    cols = set(df.columns)

    def _arr(name: str, default: float) -> NDArray[np.float32]:
        if name not in cols:
            return np.full(df.height, default, dtype=np.float32)
        return np.asarray(
            df[name].cast(pl.Float32, strict=False).fill_nan(default).fill_null(default).to_numpy(),
            dtype=np.float32,
        )

    sdiff = _arr("score_differential", 0.0)
    srem = _arr("game_seconds_remaining", 1800.0)
    qtr = _arr("qtr", 2.0)
    down = _arr("down", 1.0)
    ytg = _arr("ydstogo", 10.0)
    yl = _arr("yardline_100", 55.0)
    dome = (
        np.asarray(df["is_dome"].cast(pl.Float32).to_numpy(), dtype=np.float32)
        if "is_dome" in cols
        else np.zeros(df.height, dtype=np.float32)
    )
    wind = _arr("wind", 0.0) * (1.0 - dome)
    hw = (
        np.asarray(df["high_wind_flag"].cast(pl.Float32).to_numpy(), dtype=np.float32)
        if "high_wind_flag" in cols
        else np.zeros(df.height, dtype=np.float32)
    )
    return np.asarray(
        np.column_stack([sdiff, srem, qtr, down, ytg, yl, dome, wind, hw]),
        dtype=np.float32,
    )


def _extract_pass_eff_matrix(df: pl.DataFrame, pos_lookup: dict[str, float]) -> NDArray[np.float32]:
    cols = set(df.columns)

    def _arr(name: str, default: float) -> NDArray[np.float32]:
        if name not in cols:
            return np.full(df.height, default, dtype=np.float32)
        return np.asarray(
            df[name].cast(pl.Float32, strict=False).fill_nan(default).fill_null(default).to_numpy(),
            dtype=np.float32,
        )

    sdiff = _arr("score_differential", 0.0)
    down = _arr("down", 1.0)
    ytg = _arr("ydstogo", 10.0)
    yl = _arr("yardline_100", 55.0)
    dome = (
        np.asarray(df["is_dome"].cast(pl.Float32).to_numpy(), dtype=np.float32)
        if "is_dome" in cols
        else np.zeros(df.height, dtype=np.float32)
    )
    wind = _arr("wind", 0.0) * (1.0 - dome)
    temp = np.asarray(np.where(dome > 0.5, np.float32(70.0), _arr("temp", 65.0)), dtype=np.float32)

    rec_ids = df["clean_receiver_id"].to_list()
    pos_codes = np.array([pos_lookup.get(str(rid or ""), 1.0) for rid in rec_ids], dtype=np.float32)
    return np.asarray(
        np.column_stack([sdiff, down, ytg, yl, dome, wind, temp, pos_codes]),
        dtype=np.float32,
    )


def _precompute_weekly_partitions(
    ready: pl.DataFrame,
    rosters_pit: pl.DataFrame,
    snaps_pit: pl.DataFrame | None,
) -> tuple[
    dict[str, pl.DataFrame],
    dict[str, pl.DataFrame],
    dict[str, pl.DataFrame],
    dict[str, pl.DataFrame],
    dict[str, Any],
    dict[str, dict[str, Any]],
    dict[str, Any],
    dict[str, str],
    dict[str, tuple[float, float, float]],
]:
    player_pos_bucket: dict[str, str] = {}
    if not rosters_pit.is_empty() and {"gsis_id", "position"}.issubset(set(rosters_pit.columns)):
        for r in rosters_pit.select(["gsis_id", "position"]).drop_nulls().unique(subset=["gsis_id"], keep="last").to_dicts():
            player_pos_bucket[str(r["gsis_id"])] = _norm_pos_bucket(str(r["position"]))

    if "rec_pos_bucket" not in ready.columns:
        if player_pos_bucket:
            pos_map_df = pl.DataFrame({
                "clean_receiver_id": list(player_pos_bucket.keys()),
                "rec_pos_bucket": list(player_pos_bucket.values()),
            })
            ready_aug = ready.join(pos_map_df, on="clean_receiver_id", how="left").with_columns(
                pl.col("rec_pos_bucket").fill_null("WR")
            )
        else:
            ready_aug = ready.with_columns(pl.lit("WR").alias("rec_pos_bucket"))
    else:
        ready_aug = ready

    off_map: dict[str, pl.DataFrame] = {
        str(k[0]): sub for k, sub in ready_aug.partition_by(["posteam_norm"], as_dict=True).items()
    }
    def_map: dict[str, pl.DataFrame] = {
        str(k[0]): sub for k, sub in ready_aug.partition_by(["defteam_norm"], as_dict=True).items()
    }

    rosters_map: dict[str, pl.DataFrame] = {}
    if not rosters_pit.is_empty() and "team" in rosters_pit.columns:
        r_cols = [c for c in ROSTER_SLIM_COLS if c in rosters_pit.columns]
        r_slim = rosters_pit.select(r_cols).with_columns(polars_norm_team_expr("team").alias("team_norm"))
        rosters_map = {
            str(k[0]): sub for k, sub in r_slim.partition_by(["team_norm"], as_dict=True).items()
        }

    snaps_map: dict[str, pl.DataFrame] = {}
    if snaps_pit is not None and not snaps_pit.is_empty() and "team" in snaps_pit.columns:
        s_cols = [c for c in SNAP_SLIM_COLS if c in snaps_pit.columns]
        s_slim = snaps_pit.select(s_cols).with_columns(polars_norm_team_expr("team").alias("team_norm"))
        snaps_map = {
            str(k[0]): sub for k, sub in s_slim.partition_by(["team_norm"], as_dict=True).items()
        }

    m1_exprs = [
        pl.col("recency_weight").sum().alias("w_plays"),
        (pl.col("recency_weight") * pl.col("ind_dropback")).sum().alias("w_db"),
        (pl.col("recency_weight") * pl.col("ind_sack")).sum().alias("w_sack"),
        (pl.col("recency_weight") * pl.col("ind_scramble")).sum().alias("w_scr"),
        (
            pl.when(pl.col("valid_pace_sec").is_not_null())
            .then(pl.col("recency_weight") * pl.col("valid_pace_sec"))
            .otherwise(0.0)
            .sum()
            .alias("w_pace_sum")
        ),
        (
            pl.when(pl.col("valid_pace_sec").is_not_null())
            .then(pl.col("recency_weight"))
            .otherwise(0.0)
            .sum()
            .alias("w_pace_den")
        ),
    ]
    lg_m1_all = ready_aug.select(m1_exprs).to_dicts()[0]
    lg_m1_reg: dict[str, dict[str, Any]] = {
        str(r["score_regime"]): r
        for r in ready_aug.group_by("score_regime").agg(m1_exprs).to_dicts()
    }

    m4_exprs = [
        (pl.col("recency_weight") * pl.col("ind_dropback")).sum().alias("w_db"),
        (pl.col("recency_weight") * pl.col("ind_sack")).sum().alias("w_sacks"),
        (pl.col("recency_weight") * pl.col("ind_targeted_pass")).sum().alias("w_tgt"),
        (pl.col("recency_weight") * pl.col("ind_targeted_pass") * pl.col("ind_complete")).sum().alias("w_comp"),
        (
            pl.col("recency_weight")
            * pl.col("ind_targeted_pass")
            * pl.col("ind_complete")
            * pl.col("clean_rec_yards")
        ).sum().alias("w_rec_yds"),
        (pl.col("recency_weight") * pl.col("ind_designed_carry")).sum().alias("w_car"),
        (pl.col("recency_weight") * pl.col("ind_designed_carry") * pl.col("clean_rush_yards")).sum().alias("w_rush_yds"),
        (
            pl.col("recency_weight")
            * pl.col("ind_targeted_pass")
            * pl.col("is_redzone").cast(pl.Float64)
        ).sum().alias("w_rz_tgt"),
        (
            pl.col("recency_weight")
            * pl.col("ind_targeted_pass")
            * pl.col("is_redzone").cast(pl.Float64)
            * pl.col("ind_pass_td")
        ).sum().alias("w_rz_ptd"),
        (
            pl.col("recency_weight")
            * pl.col("ind_designed_carry")
            * pl.col("is_redzone").cast(pl.Float64)
        ).sum().alias("w_rz_car"),
        (
            pl.col("recency_weight")
            * pl.col("ind_designed_carry")
            * pl.col("is_redzone").cast(pl.Float64)
            * pl.col("ind_rush_td")
        ).sum().alias("w_rz_rtd"),
    ]
    lg_m4_agg = ready_aug.select(m4_exprs).to_dicts()[0]

    tot_lg_tgt = max(1.0, safe_float(lg_m4_agg["w_tgt"]))
    pos_rows = (
        ready_aug
        .filter(pl.col("ind_targeted_pass") > 0.0)
        .group_by("rec_pos_bucket")
        .agg([
            pl.col("recency_weight").sum().alias("wt"),
            (pl.col("recency_weight") * pl.col("ind_complete")).sum().alias("wc"),
            (pl.col("recency_weight") * pl.col("ind_complete") * pl.col("clean_rec_yards")).sum().alias("wy"),
        ])
        .to_dicts()
    )
    league_pos_def_rates: dict[str, tuple[float, float, float]] = {
        "WR": (0.60, 0.625, 12.5),
        "TE": (0.21, 0.685, 10.5),
        "RB": (0.19, 0.765, 7.7),
    }
    for pr in pos_rows:
        pb = str(pr["rec_pos_bucket"])
        if pb in {"WR", "TE", "RB"}:
            wt = safe_float(pr["wt"])
            wc = safe_float(pr["wc"])
            wy = safe_float(pr["wy"])
            if wt >= 25.0 and wc >= 10.0:
                league_pos_def_rates[pb] = (wt / tot_lg_tgt, wc / wt, wy / wc)

    return (
        off_map,
        def_map,
        rosters_map,
        snaps_map,
        lg_m1_all,
        lg_m1_reg,
        lg_m4_agg,
        player_pos_bucket,
        league_pos_def_rates,
    )


def build_weekly_model_context(
    pbp_pit: pl.DataFrame,
    rosters_pit: pl.DataFrame,
    as_of_season: int,
    as_of_week: int,
    snaps_pit: pl.DataFrame | None = None,
    min_plays_for_lgbm: int = 800,
) -> WeeklyModelContext:
    ready_base = attach_pace_once(ensure_pbp_indicators(pbp_pit))
    (
        off_map,
        def_map,
        rosters_map,
        snaps_map,
        lg_m1_all,
        lg_m1_reg,
        lg_m4_agg,
        player_pos_bucket,
        league_pos_def_rates,
    ) = _precompute_weekly_partitions(ready_base, rosters_pit, snaps_pit)

    ready = pl.concat(list(off_map.values()), how="vertical") if off_map else ready_base

    if ready.height < min_plays_for_lgbm:
        return WeeklyModelContext(
            as_of_season=as_of_season,
            as_of_week=as_of_week,
            pbp_ready=ready,
            lgbm_enabled=False,
            pass_call_booster=None,
            catch_prob_booster=None,
            yards_per_catch_booster=None,
            team_proe_all={},
            team_proe_by_regime={},
            qb_cpoe_map={},
            qb_yoe_map={},
            rec_croe_map={},
            rec_yoe_map={},
            pbp_by_off_team=off_map,
            pbp_by_def_team=def_map,
            rosters_by_team=rosters_map,
            snaps_by_team=snaps_map,
            league_m1_all=lg_m1_all,
            league_m1_by_reg=lg_m1_reg,
            league_m4_agg=lg_m4_agg,
            player_pos_bucket=player_pos_bucket,
            league_pos_def_rates=league_pos_def_rates,
        )

    lgb: Any = importlib.import_module("lightgbm")

    x_play = _extract_play_call_matrix(ready)
    y_play = np.asarray(ready["ind_dropback"].to_numpy(), dtype=np.float32)
    w_play = np.asarray(ready["recency_weight"].to_numpy(), dtype=np.float32)

    dtrain_play = lgb.Dataset(x_play, label=y_play, weight=w_play, free_raw_data=True)
    params_play: dict[str, Any] = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.055,
        "num_leaves": 15,
        "min_data_in_leaf": 60,
        "feature_fraction": 0.90,
        "monotone_constraints": [-1, 0, 0, 1, 1, 0, 0, -1, -1],
        "verbose": -1,
        "n_jobs": -1,
        "seed": 2026,
    }
    pass_booster = lgb.train(params_play, dtrain_play, num_boost_round=65)
    exp_pass = np.clip(np.asarray(pass_booster.predict(x_play), dtype=np.float64), 0.05, 0.95)

    proe_df = ready.select(["posteam_norm", "score_regime", "recency_weight", "ind_dropback"]).with_columns(
        pl.Series("exp_pass", exp_pass)
    ).with_columns(
        (pl.col("ind_dropback") - pl.col("exp_pass")).alias("proe_diff")
    )

    team_proe_all: dict[str, float] = {}
    for r in (
        proe_df.group_by("posteam_norm")
        .agg([
            (pl.col("recency_weight") * pl.col("proe_diff")).sum().alias("w_proe"),
            pl.col("recency_weight").sum().alias("w_n"),
        ])
        .to_dicts()
    ):
        wn = safe_float(r["w_n"])
        team_proe_all[str(r["posteam_norm"])] = safe_float(r["w_proe"]) / (wn + 75.0)

    team_proe_by_regime: dict[tuple[str, str], tuple[float, float]] = {}
    for r in (
        proe_df.group_by(["posteam_norm", "score_regime"])
        .agg([
            (pl.col("recency_weight") * pl.col("proe_diff")).sum().alias("w_proe"),
            pl.col("recency_weight").sum().alias("w_n"),
        ])
        .to_dicts()
    ):
        team_proe_by_regime[(str(r["posteam_norm"]), str(r["score_regime"]))] = (
            safe_float(r["w_proe"]),
            safe_float(r["w_n"]),
        )

    pos_lookup: dict[str, float] = {
        gid: POS_CODE_MAP.get(pb, 1.0) for gid, pb in player_pos_bucket.items()
    }

    tgt_df = ready.filter(pl.col("ind_targeted_pass") > 0.0)
    x_tgt = _extract_pass_eff_matrix(tgt_df, pos_lookup)
    y_catch = np.asarray(tgt_df["ind_complete"].to_numpy(), dtype=np.float32)
    w_tgt = np.asarray(tgt_df["recency_weight"].to_numpy(), dtype=np.float32)

    dtrain_catch = lgb.Dataset(x_tgt, label=y_catch, weight=w_tgt, free_raw_data=True)
    params_catch: dict[str, Any] = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_data_in_leaf": 55,
        "monotone_constraints": [0, 0, -1, 0, 1, -1, 0, 1],
        "verbose": -1,
        "n_jobs": -1,
        "seed": 2026,
    }
    catch_booster = lgb.train(params_catch, dtrain_catch, num_boost_round=60)
    exp_catch = np.clip(np.asarray(catch_booster.predict(x_tgt), dtype=np.float64), 0.15, 0.92)

    comp_mask = y_catch > 0.5
    x_comp = x_tgt[comp_mask]
    y_yds = np.clip(
        np.asarray(
            tgt_df.filter(pl.col("ind_complete") > 0.5)["clean_rec_yards"].to_numpy(),
            dtype=np.float32,
        ),
        -5.0,
        65.0,
    )
    w_comp = w_tgt[comp_mask]
    dtrain_yds = lgb.Dataset(x_comp, label=y_yds, weight=w_comp, free_raw_data=True)
    params_yds: dict[str, Any] = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_data_in_leaf": 45,
        "monotone_constraints": [0, 0, 1, 1, 0, -1, 0, -1],
        "verbose": -1,
        "n_jobs": -1,
        "seed": 2026,
    }
    yds_booster = lgb.train(params_yds, dtrain_yds, num_boost_round=55)
    exp_ypc_all = np.clip(np.asarray(yds_booster.predict(x_tgt), dtype=np.float64), 3.5, 22.0)

    eff_res_df = tgt_df.select([
        "clean_passer_id",
        "clean_receiver_id",
        "recency_weight",
        "ind_complete",
        "clean_rec_yards",
    ]).with_columns([
        pl.Series("exp_catch", exp_catch),
        pl.Series("exp_ypc", exp_ypc_all),
    ]).with_columns([
        (pl.col("ind_complete") - pl.col("exp_catch")).alias("cpoe"),
        (pl.col("clean_rec_yards") - pl.col("exp_ypc")).alias("yoe"),
    ])

    qb_cpoe_map: dict[str, tuple[float, float]] = {}
    for r in (
        eff_res_df.filter(pl.col("clean_passer_id").is_not_null())
        .group_by("clean_passer_id")
        .agg([
            (pl.col("recency_weight") * pl.col("cpoe")).sum().alias("w_cpoe"),
            pl.col("recency_weight").sum().alias("w_n"),
        ])
        .to_dicts()
    ):
        qb_cpoe_map[str(r["clean_passer_id"])] = (safe_float(r["w_cpoe"]), safe_float(r["w_n"]))

    qb_yoe_map: dict[str, tuple[float, float]] = {}
    for r in (
        eff_res_df.filter((pl.col("ind_complete") > 0.5) & pl.col("clean_passer_id").is_not_null())
        .group_by("clean_passer_id")
        .agg([
            (pl.col("recency_weight") * pl.col("yoe")).sum().alias("w_yoe"),
            pl.col("recency_weight").sum().alias("w_n"),
        ])
        .to_dicts()
    ):
        qb_yoe_map[str(r["clean_passer_id"])] = (safe_float(r["w_yoe"]), safe_float(r["w_n"]))

    rec_croe_map: dict[str, tuple[float, float]] = {}
    for r in (
        eff_res_df.filter(pl.col("clean_receiver_id").is_not_null())
        .group_by("clean_receiver_id")
        .agg([
            (pl.col("recency_weight") * pl.col("cpoe")).sum().alias("w_croe"),
            pl.col("recency_weight").sum().alias("w_n"),
        ])
        .to_dicts()
    ):
        rec_croe_map[str(r["clean_receiver_id"])] = (safe_float(r["w_croe"]), safe_float(r["w_n"]))

    rec_yoe_map: dict[str, tuple[float, float]] = {}
    for r in (
        eff_res_df.filter((pl.col("ind_complete") > 0.5) & pl.col("clean_receiver_id").is_not_null())
        .group_by("clean_receiver_id")
        .agg([
            (pl.col("recency_weight") * pl.col("yoe")).sum().alias("w_yoe"),
            pl.col("recency_weight").sum().alias("w_n"),
        ])
        .to_dicts()
    ):
        rec_yoe_map[str(r["clean_receiver_id"])] = (safe_float(r["w_yoe"]), safe_float(r["w_n"]))

    _ = inv_logit(logit(0.5))

    return WeeklyModelContext(
        as_of_season=as_of_season,
        as_of_week=as_of_week,
        pbp_ready=ready,
        lgbm_enabled=True,
        pass_call_booster=pass_booster,
        catch_prob_booster=catch_booster,
        yards_per_catch_booster=yds_booster,
        team_proe_all=team_proe_all,
        team_proe_by_regime=team_proe_by_regime,
        qb_cpoe_map=qb_cpoe_map,
        qb_yoe_map=qb_yoe_map,
        rec_croe_map=rec_croe_map,
        rec_yoe_map=rec_yoe_map,
        pbp_by_off_team=off_map,
        pbp_by_def_team=def_map,
        rosters_by_team=rosters_map,
        snaps_by_team=snaps_map,
        league_m1_all=lg_m1_all,
        league_m1_by_reg=lg_m1_reg,
        league_m4_agg=lg_m4_agg,
        player_pos_bucket=player_pos_bucket,
        league_pos_def_rates=league_pos_def_rates,
    )
"""


M4_DEFENSE_V3A = """
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field
import polars as pl

from contracts.bundle import GameContextMeta
from models.common import clamp, ensure_pbp_indicators, normalize_team_abbr, safe_float
from models.lgbm_models import WeeklyModelContext


class DefensiveContextModifiers(BaseModel):
    model_config = ConfigDict(frozen=True)

    opponent_abbr: str
    def_sack_mult: float = 1.0
    def_catch_rate_mult: float = 1.0
    def_yards_per_catch_mult: float = 1.0
    def_yards_per_carry_mult: float = 1.0
    def_rz_pass_td_mult: float = 1.0
    def_rz_rush_td_mult: float = 1.0
    wind_pass_logit_shift: float = 0.0
    weather_catch_mult: float = 1.0
    weather_ypc_pass_mult: float = 1.0
    def_pos_target_mult: dict[str, float] = Field(
        default_factory=lambda: {"WR": 1.0, "TE": 1.0, "RB": 1.0}
    )
    def_pos_catch_mult: dict[str, float] = Field(
        default_factory=lambda: {"WR": 1.0, "TE": 1.0, "RB": 1.0}
    )
    def_pos_ypc_mult: dict[str, float] = Field(
        default_factory=lambda: {"WR": 1.0, "TE": 1.0, "RB": 1.0}
    )


def _shrunk_multiplier(
    opp_num: float,
    opp_den: float,
    lg_rate: float,
    prior_den: float,
    lo: float,
    hi: float,
) -> float:
    if lg_rate <= 1e-6 or (opp_den + prior_den) <= 0.0:
        return 1.0
    shrunk_rate = (opp_num + prior_den * lg_rate) / (opp_den + prior_den)
    return clamp(shrunk_rate / lg_rate, lo, hi)


def estimate_defensive_and_weather_modifiers(
    pbp_pit: pl.DataFrame,
    opponent_abbr: str,
    context: GameContextMeta,
    prior_plays: float = 160.0,
    weekly_ctx: WeeklyModelContext | None = None,
) -> DefensiveContextModifiers:
    opp = normalize_team_abbr(opponent_abbr)

    agg_exprs = [
        (pl.col("recency_weight") * pl.col("ind_dropback")).sum().alias("w_db"),
        (pl.col("recency_weight") * pl.col("ind_sack")).sum().alias("w_sacks"),
        (pl.col("recency_weight") * pl.col("ind_targeted_pass")).sum().alias("w_tgt"),
        (
            pl.col("recency_weight")
            * pl.col("ind_targeted_pass")
            * pl.col("ind_complete")
        ).sum().alias("w_comp"),
        (
            pl.col("recency_weight")
            * pl.col("ind_targeted_pass")
            * pl.col("ind_complete")
            * pl.col("clean_rec_yards")
        ).sum().alias("w_rec_yds"),
        (pl.col("recency_weight") * pl.col("ind_designed_carry")).sum().alias("w_car"),
        (
            pl.col("recency_weight")
            * pl.col("ind_designed_carry")
            * pl.col("clean_rush_yards")
        ).sum().alias("w_rush_yds"),
        (
            pl.col("recency_weight")
            * pl.col("ind_targeted_pass")
            * pl.col("is_redzone").cast(pl.Float64)
        ).sum().alias("w_rz_tgt"),
        (
            pl.col("recency_weight")
            * pl.col("ind_targeted_pass")
            * pl.col("is_redzone").cast(pl.Float64)
            * pl.col("ind_pass_td")
        ).sum().alias("w_rz_ptd"),
        (
            pl.col("recency_weight")
            * pl.col("ind_designed_carry")
            * pl.col("is_redzone").cast(pl.Float64)
        ).sum().alias("w_rz_car"),
        (
            pl.col("recency_weight")
            * pl.col("ind_designed_carry")
            * pl.col("is_redzone").cast(pl.Float64)
            * pl.col("ind_rush_td")
        ).sum().alias("w_rz_rtd"),
    ]

    if weekly_ctx is not None and weekly_ctx.league_m4_agg:
        lg_row = weekly_ctx.league_m4_agg
        opp_df = weekly_ctx.pbp_by_def_team.get(opp, pl.DataFrame())
    else:
        df = ensure_pbp_indicators(pbp_pit)
        lg_row = df.select(agg_exprs).to_dicts()[0]
        opp_df = df.filter(pl.col("defteam_norm") == opp)

    opp_row = opp_df.select(agg_exprs).to_dicts()[0] if not opp_df.is_empty() else {k: 0.0 for k in lg_row}

    lg_sack_rate = safe_float(lg_row["w_sacks"]) / max(1.0, safe_float(lg_row["w_db"]))
    lg_catch_rate = safe_float(lg_row["w_comp"]) / max(1.0, safe_float(lg_row["w_tgt"]))
    lg_ypc_pass = safe_float(lg_row["w_rec_yds"]) / max(1.0, safe_float(lg_row["w_comp"]))
    lg_ypc_rush = safe_float(lg_row["w_rush_yds"]) / max(1.0, safe_float(lg_row["w_car"]))
    lg_rz_ptd = safe_float(lg_row["w_rz_ptd"]) / max(1.0, safe_float(lg_row["w_rz_tgt"]))
    lg_rz_rtd = safe_float(lg_row["w_rz_rtd"]) / max(1.0, safe_float(lg_row["w_rz_car"]))

    sack_mult = _shrunk_multiplier(
        safe_float(opp_row["w_sacks"]), safe_float(opp_row["w_db"]), lg_sack_rate, prior_plays * 0.6, 0.72, 1.38
    )
    catch_mult = _shrunk_multiplier(
        safe_float(opp_row["w_comp"]), safe_float(opp_row["w_tgt"]), lg_catch_rate, prior_plays * 0.6, 0.86, 1.14
    )
    ypc_pass_mult = _shrunk_multiplier(
        safe_float(opp_row["w_rec_yds"]), safe_float(opp_row["w_comp"]), lg_ypc_pass, prior_plays * 0.4, 0.84, 1.20
    )
    ypc_rush_mult = _shrunk_multiplier(
        safe_float(opp_row["w_rush_yds"]), safe_float(opp_row["w_car"]), lg_ypc_rush, prior_plays * 0.5, 0.82, 1.22
    )
    rz_ptd_mult = _shrunk_multiplier(
        safe_float(opp_row["w_rz_ptd"]), safe_float(opp_row["w_rz_tgt"]), lg_rz_ptd, 25.0, 0.78, 1.26
    )
    rz_rtd_mult = _shrunk_multiplier(
        safe_float(opp_row["w_rz_rtd"]), safe_float(opp_row["w_rz_car"]), lg_rz_rtd, 25.0, 0.78, 1.26
    )

    pos_tgt_mult: dict[str, float] = {"WR": 1.0, "TE": 1.0, "RB": 1.0}
    pos_cat_mult: dict[str, float] = {"WR": catch_mult, "TE": catch_mult, "RB": catch_mult}
    pos_ypc_mult: dict[str, float] = {"WR": ypc_pass_mult, "TE": ypc_pass_mult, "RB": ypc_pass_mult}

    if (
        not opp_df.is_empty()
        and "rec_pos_bucket" in opp_df.columns
        and weekly_ctx is not None
        and weekly_ctx.league_pos_def_rates
    ):
        opp_tot_tgt = safe_float(opp_row["w_tgt"])
        opp_pos_rows = (
            opp_df
            .filter(pl.col("ind_targeted_pass") > 0.0)
            .group_by("rec_pos_bucket")
            .agg([
                pl.col("recency_weight").sum().alias("wt"),
                (pl.col("recency_weight") * pl.col("ind_complete")).sum().alias("wc"),
                (pl.col("recency_weight") * pl.col("ind_complete") * pl.col("clean_rec_yards")).sum().alias("wy"),
            ])
            .to_dicts()
        )
        opp_pos_map = {str(r["rec_pos_bucket"]): r for r in opp_pos_rows}
        for pb in ("WR", "TE", "RB"):
            lg_t_share, lg_c_rate, lg_y_rate = weekly_ctx.league_pos_def_rates.get(pb, (0.33, lg_catch_rate, lg_ypc_pass))
            pr_dict = opp_pos_map.get(pb, {})
            wt = safe_float(pr_dict.get("wt"))
            wc = safe_float(pr_dict.get("wc"))
            wy = safe_float(pr_dict.get("wy"))

            pos_tgt_mult[pb] = _shrunk_multiplier(wt, opp_tot_tgt, lg_t_share, 150.0, 0.88, 1.14)
            raw_p_cat = _shrunk_multiplier(wc, wt, lg_c_rate, 75.0, 0.88, 1.12)
            raw_p_ypc = _shrunk_multiplier(wy, wc, lg_y_rate, 55.0, 0.86, 1.16)
            pos_cat_mult[pb] = clamp(0.60 * raw_p_cat + 0.40 * catch_mult, 0.86, 1.14)
            pos_ypc_mult[pb] = clamp(0.60 * raw_p_ypc + 0.40 * ypc_pass_mult, 0.84, 1.20)

    wind_pass_logit_shift = 0.0
    weather_catch_mult = 1.0
    weather_ypc_pass_mult = 1.0

    if not context.is_dome:
        if context.wind_mph >= 15.0:
            excess_wind = min(context.wind_mph - 14.0, 22.0)
            wind_pass_logit_shift = -0.022 * excess_wind
            weather_catch_mult *= clamp(1.0 - 0.0055 * excess_wind, 0.85, 1.0)
            weather_ypc_pass_mult *= clamp(1.0 - 0.0085 * excess_wind, 0.80, 1.0)
        if context.temp_f <= 25.0:
            weather_catch_mult *= 0.975

    return DefensiveContextModifiers(
        opponent_abbr=opp,
        def_sack_mult=sack_mult,
        def_catch_rate_mult=catch_mult,
        def_yards_per_catch_mult=ypc_pass_mult,
        def_yards_per_carry_mult=ypc_rush_mult,
        def_rz_pass_td_mult=rz_ptd_mult,
        def_rz_rush_td_mult=rz_rtd_mult,
        wind_pass_logit_shift=wind_pass_logit_shift,
        weather_catch_mult=weather_catch_mult,
        weather_ypc_pass_mult=weather_ypc_pass_mult,
        def_pos_target_mult=pos_tgt_mult,
        def_pos_catch_mult=pos_cat_mult,
        def_pos_ypc_mult=pos_ypc_mult,
    )
"""


M2_USAGE_SHARES_V3A = """
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import polars as pl

from contracts.bundle import AvailabilityOverride
from contracts.regimes import ALL_REGIMES, ScoreRegime
from models.common import (
    SKILL_POSITIONS,
    ensure_pbp_indicators,
    normalize_simplex,
    normalize_team_abbr,
    polars_norm_team_expr,
    safe_float,
)
from models.lgbm_models import ROSTER_SLIM_COLS, WeeklyModelContext
from models.m4_defense_context import DefensiveContextModifiers

POSITION_QUOTAS: dict[str, int] = {
    "QB": 2,
    "RB": 4,
    "FB": 1,
    "WR": 6,
    "TE": 3,
}

INACTIVE_ROSTER_CODES: set[str] = {
    "INA", "RES", "IR", "CUT", "RET", "DEV", "TRC", "TRD", "SUS", "PUP", "NFI", "EXE",
}

TARGET_WITHIN_POS_RETENTION: dict[str, float] = {
    "WR": 0.55,
    "TE": 0.30,
    "RB": 0.35,
    "FB": 0.20,
    "QB": 0.05,
}

CARRY_WITHIN_POS_RETENTION: dict[str, float] = {
    "RB": 0.78,
    "QB": 0.25,
    "FB": 0.35,
    "WR": 0.20,
    "TE": 0.10,
}

BASE_TARGET_ROLE_FLOOR: dict[str, float] = {
    "WR": 0.030,
    "TE": 0.025,
    "RB": 0.018,
    "FB": 0.006,
    "QB": 0.0002,
}

BASE_CARRY_ROLE_FLOOR: dict[str, float] = {
    "RB": 0.045,
    "QB": 0.012,
    "FB": 0.012,
    "WR": 0.005,
    "TE": 0.001,
}

POS_TARGET_REGIME_TILT: dict[str, dict[ScoreRegime, float]] = {
    "WR": {
        ScoreRegime.BLOWOUT_WIN: 0.94,
        ScoreRegime.CLOSE_WIN: 0.99,
        ScoreRegime.TIED: 1.00,
        ScoreRegime.CLOSE_LOSS: 1.03,
        ScoreRegime.BLOWOUT_LOSS: 1.05,
    },
    "TE": {
        ScoreRegime.BLOWOUT_WIN: 1.05,
        ScoreRegime.CLOSE_WIN: 1.02,
        ScoreRegime.TIED: 1.00,
        ScoreRegime.CLOSE_LOSS: 0.99,
        ScoreRegime.BLOWOUT_LOSS: 0.97,
    },
    "RB": {
        ScoreRegime.BLOWOUT_WIN: 1.08,
        ScoreRegime.CLOSE_WIN: 1.00,
        ScoreRegime.TIED: 1.00,
        ScoreRegime.CLOSE_LOSS: 0.96,
        ScoreRegime.BLOWOUT_LOSS: 1.04,
    },
}

POS_CARRY_REGIME_TILT: dict[str, dict[ScoreRegime, float]] = {
    "RB": {
        ScoreRegime.BLOWOUT_WIN: 1.08,
        ScoreRegime.CLOSE_WIN: 1.02,
        ScoreRegime.TIED: 1.00,
        ScoreRegime.CLOSE_LOSS: 0.96,
        ScoreRegime.BLOWOUT_LOSS: 0.90,
    },
    "QB": {
        ScoreRegime.BLOWOUT_WIN: 0.75,
        ScoreRegime.CLOSE_WIN: 0.95,
        ScoreRegime.TIED: 1.00,
        ScoreRegime.CLOSE_LOSS: 1.12,
        ScoreRegime.BLOWOUT_LOSS: 1.20,
    },
}


@dataclass(frozen=True)
class RosterPlayerUsage:
    gsis_id: str
    full_name: str
    position: str
    override: AvailabilityOverride
    snap_fraction: float
    target_share_by_regime: dict[ScoreRegime, float]
    carry_share_by_regime: dict[ScoreRegime, float]


def _clean_position(raw_pos: Any) -> str:
    pos = str(raw_pos or "").strip().upper()
    if pos in {"HB", "TB"}:
        return "RB"
    return pos


def _compute_qb_starter_scores(
    tm_pbp: pl.DataFrame,
    rw_pit: pl.DataFrame,
    as_of_season: int,
) -> dict[str, float]:
    if tm_pbp.is_empty() or "clean_passer_id" not in tm_pbp.columns:
        return {}

    curr_pbp = tm_pbp.filter(pl.col("season") == as_of_season)
    if curr_pbp.is_empty():
        curr_pbp = tm_pbp

    team_weeks = sorted(int(w) for w in curr_pbp["week"].drop_nulls().unique().to_list())
    if not team_weeks:
        return {}
    last_wk = team_weeks[-1]
    prev_wk = team_weeks[-2] if len(team_weeks) >= 2 else -1

    qb_wk_rows = (
        curr_pbp
        .filter(pl.col("clean_passer_id").is_not_null() & (pl.col("clean_passer_id") != ""))
        .group_by(["week", "clean_passer_id"])
        .agg(pl.col("ind_dropback").sum().alias("db"))
        .to_dicts()
    )

    db_by_qb_wk: dict[tuple[str, int], float] = {}
    starts_count: dict[str, int] = {}
    starts_db_sum: dict[str, float] = {}
    all_qbs: set[str] = set()

    for r in qb_wk_rows:
        qid = str(r["clean_passer_id"])
        wk = int(r["week"])
        db = safe_float(r["db"])
        all_qbs.add(qid)
        db_by_qb_wk[(qid, wk)] = db
        if db >= 14.0:
            starts_count[qid] = starts_count.get(qid, 0) + 1
            starts_db_sum[qid] = starts_db_sum.get(qid, 0.0) + db

    active_in_last_wk: set[str] = set()
    if not rw_pit.is_empty() and {"season", "week", "gsis_id", "status"}.issubset(set(rw_pit.columns)):
        rw_last = rw_pit.filter((pl.col("season") == as_of_season) & (pl.col("week") == last_wk))
        for r in rw_last.to_dicts():
            st = str(r.get("status") or "ACT").strip().upper()
            if st not in INACTIVE_ROSTER_CODES:
                active_in_last_wk.add(str(r["gsis_id"]))

    scores: dict[str, float] = {}
    for qid in all_qbs:
        last_db = db_by_qb_wk.get((qid, last_wk), 0.0)
        prev_db = db_by_qb_wk.get((qid, prev_wk), 0.0) if prev_wk > 0 else 0.0
        n_starts = starts_count.get(qid, 0)
        avg_db_per_start = (starts_db_sum.get(qid, 0.0) / float(n_starts)) if n_starts > 0 else 0.0

        was_healthy_backup_last_wk = (qid in active_in_last_wk) and (last_db < 6.0)
        if was_healthy_backup_last_wk:
            scores[qid] = 15.0 * last_db + 8.0 * prev_db + 2.0 * float(n_starts)
        elif last_db >= 14.0:
            scores[qid] = 100.0 * last_db + 35.0 * prev_db + 22.0 * float(n_starts) + 15.0 * avg_db_per_start
        else:
            if n_starts >= 3 and avg_db_per_start >= 18.0:
                scores[qid] = 115.0 * avg_db_per_start + 30.0 * float(n_starts)
            else:
                scores[qid] = 20.0 * prev_db + 10.0 * avg_db_per_start + 5.0 * float(n_starts)

    return scores


def _discover_skill_roster(
    tm_pbp: pl.DataFrame,
    rw_team_pit: pl.DataFrame,
    sc_team_pit: pl.DataFrame | None,
    as_of_season: int,
    overrides: dict[str, AvailabilityOverride],
    pregame_team_roster: pl.DataFrame | None,
    announced_qb_id: str | None,
) -> list[dict[str, Any]]:
    snap_map: dict[str, float] = {}
    recent2_snap_map: dict[str, float] = {}

    if sc_team_pit is not None and not sc_team_pit.is_empty() and "gsis_id" in sc_team_pit.columns:
        if {"season", "week", "offense_pct"}.issubset(set(sc_team_pit.columns)):
            sc_valid = sc_team_pit.filter(pl.col("gsis_id").is_not_null() & (pl.col("gsis_id") != ""))
            if not sc_valid.is_empty():
                sc_sorted = sc_valid.sort(["season", "week"], descending=[True, True])
                sc_agg = sc_sorted.group_by("gsis_id").agg([
                    pl.col("offense_pct").cast(pl.Float64, strict=False).head(4).mean().alias("avg4"),
                    pl.col("offense_pct").cast(pl.Float64, strict=False).head(2).mean().alias("avg2"),
                ])
                for r in sc_agg.to_dicts():
                    gid = str(r["gsis_id"])
                    s4 = safe_float(r["avg4"], 0.15)
                    s2 = safe_float(r["avg2"], 0.0)
                    norm4 = max(0.0, min(1.0, s4 / 100.0 if s4 > 1.0 else s4))
                    norm2 = max(0.0, min(1.0, s2 / 100.0 if s2 > 1.0 else s2))
                    snap_map[gid] = 0.60 * norm2 + 0.40 * norm4 if norm2 > 0.0 else norm4
                    recent2_snap_map[gid] = norm2

    opp_score: dict[str, float] = {}
    if not tm_pbp.is_empty():
        for id_col, ind_col in [
            ("clean_receiver_id", "ind_targeted_pass"),
            ("clean_rusher_id", "ind_designed_carry"),
        ]:
            sub = (
                tm_pbp
                .filter(pl.col(id_col).is_not_null() & (pl.col(id_col) != ""))
                .group_by(id_col)
                .agg((pl.col("recency_weight") * pl.col(ind_col)).sum().alias("w_opp"))
            )
            for r in sub.to_dicts():
                pid = str(r[id_col])
                opp_score[pid] = opp_score.get(pid, 0.0) + safe_float(r["w_opp"])

        if "clean_passer_id" in tm_pbp.columns:
            qb_sub = (
                tm_pbp
                .filter(pl.col("clean_passer_id").is_not_null() & (pl.col("clean_passer_id") != ""))
                .group_by("clean_passer_id")
                .agg((pl.col("recency_weight") * pl.col("ind_dropback")).sum().alias("w_db"))
            )
            for r in qb_sub.to_dicts():
                pid = str(r["clean_passer_id"])
                opp_score[pid] = opp_score.get(pid, 0.0) + safe_float(r["w_db"])

    qb_hierarchy_scores = _compute_qb_starter_scores(tm_pbp, rw_team_pit, as_of_season)

    roster_source = pl.DataFrame()
    if pregame_team_roster is not None and not pregame_team_roster.is_empty():
        roster_source = pregame_team_roster.unique(subset=["gsis_id"], keep="first")
    elif not rw_team_pit.is_empty():
        latest_pair = (
            rw_team_pit.select(["season", "week"])
            .sort(["season", "week"], descending=[True, True])
            .head(1)
            .to_dicts()[0]
        )
        roster_source = (
            rw_team_pit
            .filter(
                (pl.col("season") == int(latest_pair["season"]))
                & (pl.col("week") == int(latest_pair["week"]))
            )
            .unique(subset=["gsis_id"], keep="first")
        )

    candidates: list[dict[str, Any]] = []
    if not roster_source.is_empty():
        has_depth = "depth_chart_position" in roster_source.columns
        for r in roster_source.to_dicts():
            gid = str(r["gsis_id"])
            if len(gid) < 4:
                continue
            pos = _clean_position(r.get("position"))
            if pos not in SKILL_POSITIONS:
                continue
            status = str(r.get("status") or "ACT").strip().upper()
            ov = overrides.get(gid)
            if ov is not None:
                active_flag = ov.is_active
            else:
                active_flag = status not in INACTIVE_ROSTER_CODES

            if not active_flag and gid not in overrides:
                continue

            fname = str(r.get("full_name") or r.get("player_name") or gid).strip()
            if pos == "QB":
                announced_bonus = 50_000.0 if (announced_qb_id is not None and gid == announced_qb_id) else 0.0
                depth_bonus = 0.0
                if has_depth and str(r.get("depth_chart_position") or "").strip() in {"1", "QB1"}:
                    depth_bonus = 120.0
                r_score = (
                    announced_bonus
                    + qb_hierarchy_scores.get(gid, 0.0)
                    + depth_bonus
                    + 0.25 * opp_score.get(gid, 0.0)
                )
            else:
                r_score = (
                    opp_score.get(gid, 0.0)
                    + 16.0 * recent2_snap_map.get(gid, 0.0)
                    + 5.0 * snap_map.get(gid, 0.05)
                )

            candidates.append({
                "gsis_id": gid,
                "full_name": fname,
                "position": pos,
                "override": ov if ov is not None else AvailabilityOverride(is_active=active_flag),
                "snap_fraction": snap_map.get(gid, 0.15),
                "rank_score": r_score,
            })

    if not candidates and not tm_pbp.is_empty():
        seen_ids: dict[str, tuple[str, str]] = {}
        for id_c, name_c, default_pos in [
            ("clean_passer_id", "passer_player_name", "QB"),
            ("clean_rusher_id", "rusher_player_name", "RB"),
            ("clean_receiver_id", "receiver_player_name", "WR"),
        ]:
            if id_c in tm_pbp.columns:
                cols_sel = [id_c] + ([name_c] if name_c in tm_pbp.columns else [])
                for r in tm_pbp.select(cols_sel).drop_nulls(subset=[id_c]).unique(subset=[id_c]).to_dicts():
                    gid = str(r[id_c])
                    if len(gid) >= 4 and gid not in seen_ids:
                        seen_ids[gid] = (str(r.get(name_c) or gid), default_pos)
        for gid, (fname, pos) in seen_ids.items():
            ov = overrides.get(gid, AvailabilityOverride(is_active=True))
            announced_bonus = 50_000.0 if (announced_qb_id is not None and gid == announced_qb_id) else 0.0
            candidates.append({
                "gsis_id": gid,
                "full_name": fname,
                "position": pos,
                "override": ov,
                "snap_fraction": snap_map.get(gid, 0.25),
                "rank_score": announced_bonus + qb_hierarchy_scores.get(gid, 0.0) + opp_score.get(gid, 1.0),
            })

    selected: list[dict[str, Any]] = []
    for pos in ("QB", "RB", "WR", "TE", "FB"):
        group = [c for c in candidates if str(c["position"]) == pos]
        group_sorted = sorted(group, key=lambda x: float(x["rank_score"]), reverse=True)
        quota = POSITION_QUOTAS.get(pos, 2)
        active_kept = 0
        for item in group_sorted:
            gid = str(item["gsis_id"])
            is_act = bool(item["override"].is_active)
            if gid in overrides or (is_act and active_kept < quota):
                item["depth_rank_in_pos"] = active_kept if is_act else 99
                selected.append(item)
                if is_act:
                    active_kept += 1

    return selected


def _redistribute_with_positional_priority(
    raw_props: dict[str, float],
    players_by_id: dict[str, dict[str, Any]],
    retention_by_pos: dict[str, float],
) -> dict[str, float]:
    total_raw = sum(raw_props.values())
    if total_raw <= 0.0:
        active_ids = [gid for gid, meta in players_by_id.items() if meta["override"].is_active]
        return normalize_simplex({gid: 1.0 for gid in active_ids})

    base_shares = {gid: val / total_raw for gid, val in raw_props.items()}
    retained_active: dict[str, float] = {}
    vacated_by_pos: dict[str, float] = {}

    for gid, share in base_shares.items():
        ov: AvailabilityOverride = players_by_id[gid]["override"]
        pos = str(players_by_id[gid]["position"])
        if not ov.is_active:
            retained_active[gid] = 0.0
            vacated_by_pos[pos] = vacated_by_pos.get(pos, 0.0) + share
        else:
            eff_share = share * ov.snap_cap_share
            retained_active[gid] = eff_share
            vacated = share - eff_share
            if vacated > 0.0:
                vacated_by_pos[pos] = vacated_by_pos.get(pos, 0.0) + vacated

    active_ids = [gid for gid, meta in players_by_id.items() if meta["override"].is_active]
    if not active_ids:
        raise ValueError("No quedaron jugadores activos tras aplicar overrides.")

    global_pool = 0.0
    for pos, vac_mass in vacated_by_pos.items():
        if vac_mass <= 0.0:
            continue
        retention = retention_by_pos.get(pos, 0.40)
        same_pos_active = [
            gid for gid in active_ids if str(players_by_id[gid]["position"]) == pos
        ]
        if same_pos_active:
            pos_mass = vac_mass * retention
            global_pool += vac_mass * (1.0 - retention)
            pos_denom = sum(retained_active[gid] for gid in same_pos_active)
            for gid in same_pos_active:
                w = (
                    (retained_active[gid] / pos_denom)
                    if pos_denom > 0.0
                    else (1.0 / float(len(same_pos_active)))
                )
                retained_active[gid] += pos_mass * w
        else:
            global_pool += vac_mass

    if global_pool > 0.0:
        act_denom = sum(retained_active[gid] for gid in active_ids)
        for gid in active_ids:
            w = (
                (retained_active[gid] / act_denom)
                if act_denom > 0.0
                else (1.0 / float(len(active_ids)))
            )
            retained_active[gid] += global_pool * w

    norm_active = normalize_simplex({gid: retained_active[gid] for gid in active_ids})
    return {gid: norm_active.get(gid, 0.0) for gid in players_by_id}


def estimate_team_usage_shares(
    pbp_pit: pl.DataFrame,
    rosters_weekly: pl.DataFrame,
    snap_counts: pl.DataFrame | None,
    team_abbr: str,
    as_of_season: int,
    as_of_week: int,
    overrides: dict[str, AvailabilityOverride] | None = None,
    dirichlet_prior_strength: float = 20.0,
    weekly_ctx: WeeklyModelContext | None = None,
    pregame_team_roster: pl.DataFrame | None = None,
    announced_qb_id: str | None = None,
    def_mods: DefensiveContextModifiers | None = None,
) -> list[RosterPlayerUsage]:
    team = normalize_team_abbr(team_abbr)
    ov_map = overrides or {}

    if weekly_ctx is not None and weekly_ctx.pbp_by_off_team:
        tm_df = weekly_ctx.pbp_by_off_team.get(team, pl.DataFrame())
    else:
        tm_df = ensure_pbp_indicators(pbp_pit).filter(pl.col("posteam_norm") == team)

    if weekly_ctx is not None and weekly_ctx.rosters_by_team:
        rw_team_pit = weekly_ctx.rosters_by_team.get(team, pl.DataFrame())
    elif not rosters_weekly.is_empty() and {"season", "week", "team", "gsis_id", "position"}.issubset(
        set(rosters_weekly.columns)
    ):
        r_cols = [c for c in ROSTER_SLIM_COLS if c in rosters_weekly.columns]
        rw_team_pit = (
            rosters_weekly
            .select(r_cols)
            .filter(
                (pl.col("season") < as_of_season)
                | ((pl.col("season") == as_of_season) & (pl.col("week") <= as_of_week))
            )
            .with_columns(polars_norm_team_expr("team").alias("team_norm"))
            .filter((pl.col("team_norm") == team) & pl.col("gsis_id").is_not_null())
        )
    else:
        rw_team_pit = pl.DataFrame()

    if weekly_ctx is not None and weekly_ctx.snaps_by_team:
        sc_team_pit: pl.DataFrame | None = weekly_ctx.snaps_by_team.get(team, pl.DataFrame())
    elif snap_counts is not None and not snap_counts.is_empty() and {"season", "week", "team"}.issubset(
        set(snap_counts.columns)
    ):
        sc_team_pit = (
            snap_counts
            .filter(
                (pl.col("season") < as_of_season)
                | ((pl.col("season") == as_of_season) & (pl.col("week") <= as_of_week))
            )
            .with_columns(polars_norm_team_expr("team").alias("team_norm"))
            .filter(pl.col("team_norm") == team)
        )
    else:
        sc_team_pit = snap_counts

    roster_items = _discover_skill_roster(
        tm_pbp=tm_df,
        rw_team_pit=rw_team_pit,
        sc_team_pit=sc_team_pit,
        as_of_season=as_of_season,
        overrides=ov_map,
        pregame_team_roster=pregame_team_roster,
        announced_qb_id=announced_qb_id,
    )
    if not roster_items:
        raise ValueError(f"No se encontraron jugadores ofensivos elegibles para {team}.")

    players_by_id = {str(item["gsis_id"]): item for item in roster_items}
    tracked_ids = list(players_by_id.keys())

    tgt_all: dict[str, float] = {gid: 0.0 for gid in tracked_ids}
    car_all: dict[str, float] = {gid: 0.0 for gid in tracked_ids}
    tgt_reg: dict[ScoreRegime, dict[str, float]] = {r: {gid: 0.0 for gid in tracked_ids} for r in ALL_REGIMES}
    car_reg: dict[ScoreRegime, dict[str, float]] = {r: {gid: 0.0 for gid in tracked_ids} for r in ALL_REGIMES}

    rec3_tgt: dict[str, float] = {gid: 0.0 for gid in tracked_ids}
    rec3_car: dict[str, float] = {gid: 0.0 for gid in tracked_ids}
    has_rec3_window = False

    if not tm_df.is_empty():
        t_rows = (
            tm_df
            .filter((pl.col("ind_targeted_pass") > 0.0) & pl.col("clean_receiver_id").is_in(tracked_ids))
            .group_by(["score_regime", "clean_receiver_id"])
            .agg(pl.col("recency_weight").sum().alias("w"))
            .to_dicts()
        )
        for r in t_rows:
            gid = str(r["clean_receiver_id"])
            reg = ScoreRegime(str(r["score_regime"]))
            w = safe_float(r["w"])
            tgt_all[gid] += w
            tgt_reg[reg][gid] += w

        c_rows = (
            tm_df
            .filter((pl.col("ind_designed_carry") > 0.0) & pl.col("clean_rusher_id").is_in(tracked_ids))
            .group_by(["score_regime", "clean_rusher_id"])
            .agg(pl.col("recency_weight").sum().alias("w"))
            .to_dicts()
        )
        for r in c_rows:
            gid = str(r["clean_rusher_id"])
            reg = ScoreRegime(str(r["score_regime"]))
            w = safe_float(r["w"])
            car_all[gid] += w
            car_reg[reg][gid] += w

        curr_tm = tm_df.filter(pl.col("season") == as_of_season)
        if not curr_tm.is_empty():
            last3_wks = sorted(
                [int(x) for x in curr_tm["week"].drop_nulls().unique().to_list()],
                reverse=True,
            )[:3]
            if len(last3_wks) >= 2:
                has_rec3_window = True
                rec_sub = curr_tm.filter(pl.col("week").is_in(last3_wks))
                for r in (
                    rec_sub.filter((pl.col("ind_targeted_pass") > 0.0) & pl.col("clean_receiver_id").is_in(tracked_ids))
                    .group_by("clean_receiver_id")
                    .agg(pl.len().alias("cnt"))
                    .to_dicts()
                ):
                    rec3_tgt[str(r["clean_receiver_id"])] = safe_float(r["cnt"])
                for r in (
                    rec_sub.filter((pl.col("ind_designed_carry") > 0.0) & pl.col("clean_rusher_id").is_in(tracked_ids))
                    .group_by("clean_rusher_id")
                    .agg(pl.len().alias("cnt"))
                    .to_dicts()
                ):
                    rec3_car[str(r["clean_rusher_id"])] = safe_float(r["cnt"])

    raw_base_tgt: dict[str, float] = {}
    raw_base_car: dict[str, float] = {}
    for gid, meta in players_by_id.items():
        pos = str(meta["position"])
        snap_f = max(0.05, float(meta["snap_fraction"]))
        if pos == "QB" and int(meta.get("depth_rank_in_pos", 0)) >= 1:
            raw_base_tgt[gid] = 0.0001
            raw_base_car[gid] = 0.0010
        else:
            raw_base_tgt[gid] = tgt_all[gid] + 6.0 * BASE_TARGET_ROLE_FLOOR.get(pos, 0.005) * (0.5 + snap_f)
            raw_base_car[gid] = car_all[gid] + 6.0 * BASE_CARRY_ROLE_FLOOR.get(pos, 0.002) * (0.5 + snap_f)

    long_tgt_share = normalize_simplex(raw_base_tgt)
    long_car_share = normalize_simplex(raw_base_car)

    if has_rec3_window and sum(rec3_tgt.values()) >= 20.0:
        rec_t_props = {
            gid: (
                0.0001
                if (str(players_by_id[gid]["position"]) == "QB" and int(players_by_id[gid].get("depth_rank_in_pos", 0)) >= 1)
                else rec3_tgt[gid] + 18.0 * long_tgt_share[gid]
            )
            for gid in tracked_ids
        }
        short_tgt_share = normalize_simplex(rec_t_props)
        base_tgt_share = normalize_simplex({
            gid: 0.52 * short_tgt_share[gid] + 0.48 * long_tgt_share[gid] for gid in tracked_ids
        })
    else:
        base_tgt_share = long_tgt_share

    if has_rec3_window and sum(rec3_car.values()) >= 18.0:
        rec_c_props = {
            gid: (
                0.0010
                if (str(players_by_id[gid]["position"]) == "QB" and int(players_by_id[gid].get("depth_rank_in_pos", 0)) >= 1)
                else rec3_car[gid] + 16.0 * long_car_share[gid]
            )
            for gid in tracked_ids
        }
        short_car_share = normalize_simplex(rec_c_props)
        base_car_share = normalize_simplex({
            gid: 0.52 * short_car_share[gid] + 0.48 * long_car_share[gid] for gid in tracked_ids
        })
    else:
        base_car_share = long_car_share

    final_tgt_by_reg: dict[ScoreRegime, dict[str, float]] = {}
    final_car_by_reg: dict[ScoreRegime, dict[str, float]] = {}

    for regime in ALL_REGIMES:
        reg_tgt_props: dict[str, float] = {}
        reg_car_props: dict[str, float] = {}
        for gid, meta in players_by_id.items():
            pos = str(meta["position"])
            if pos == "QB" and int(meta.get("depth_rank_in_pos", 0)) >= 1:
                reg_tgt_props[gid] = 0.0001
                reg_car_props[gid] = 0.0010
                continue
            t_tilt = POS_TARGET_REGIME_TILT.get(pos, {}).get(regime, 1.0)
            c_tilt = POS_CARRY_REGIME_TILT.get(pos, {}).get(regime, 1.0)

            pos_bucket = "RB" if pos in {"RB", "FB"} else pos
            funnel_mult = 1.0
            if def_mods is not None:
                funnel_mult = float(def_mods.def_pos_target_mult.get(pos_bucket, 1.0)) ** 0.55

            reg_tgt_props[gid] = (
                tgt_reg[regime][gid] + dirichlet_prior_strength * (base_tgt_share[gid] * t_tilt)
            ) * funnel_mult
            reg_car_props[gid] = car_reg[regime][gid] + dirichlet_prior_strength * (base_car_share[gid] * c_tilt)

        final_tgt_by_reg[regime] = _redistribute_with_positional_priority(
            reg_tgt_props, players_by_id, TARGET_WITHIN_POS_RETENTION
        )
        final_car_by_reg[regime] = _redistribute_with_positional_priority(
            reg_car_props, players_by_id, CARRY_WITHIN_POS_RETENTION
        )

    results: list[RosterPlayerUsage] = []
    for item in roster_items:
        gid = str(item["gsis_id"])
        results.append(
            RosterPlayerUsage(
                gsis_id=gid,
                full_name=str(item["full_name"]),
                position=str(item["position"]),
                override=item["override"],
                snap_fraction=float(item["snap_fraction"]),
                target_share_by_regime={r: final_tgt_by_reg[r][gid] for r in ALL_REGIMES},
                carry_share_by_regime={r: final_car_by_reg[r][gid] for r in ALL_REGIMES},
            )
        )
    return results
"""


M3_EFFICIENCY_V3A = """
from __future__ import annotations

import math
from typing import Any
import polars as pl

from contracts.bundle import AvailabilityOverride, GameContextMeta, PlayerEfficiencyProfile
from contracts.regimes import ALL_REGIMES, ScoreRegime
from models.common import clamp, ensure_pbp_indicators, normalize_team_abbr, safe_float
from models.lgbm_models import WeeklyModelContext
from models.m2_usage_shares import RosterPlayerUsage
from models.m4_defense_context import DefensiveContextModifiers

POS_DEFAULT_PRIORS: dict[str, dict[str, float]] = {
    "WR": {"catch": 0.625, "ypc_pass": 12.6, "shape": 1.60, "ypc_rush": 5.2, "rush_sd": 4.5, "rz_ptd": 0.21, "rz_rtd": 0.14, "adot": 11.2},
    "TE": {"catch": 0.685, "ypc_pass": 10.5, "shape": 2.05, "ypc_rush": 3.5, "rush_sd": 2.2, "rz_ptd": 0.24, "rz_rtd": 0.18, "adot": 7.6},
    "RB": {"catch": 0.765, "ypc_pass": 7.8, "shape": 1.90, "ypc_rush": 4.35, "rush_sd": 3.6, "rz_ptd": 0.15, "rz_rtd": 0.18, "adot": 1.8},
    "FB": {"catch": 0.750, "ypc_pass": 6.6, "shape": 2.35, "ypc_rush": 3.3, "rush_sd": 2.0, "rz_ptd": 0.18, "rz_rtd": 0.22, "adot": 1.5},
    "QB": {"catch": 0.648, "ypc_pass": 11.1, "shape": 1.95, "ypc_rush": 4.7, "rush_sd": 3.8, "rz_ptd": 0.19, "rz_rtd": 0.19, "adot": 8.2},
}

REGIME_PASS_EFF_ADJUST: dict[ScoreRegime, tuple[float, float]] = {
    ScoreRegime.BLOWOUT_WIN: (1.01, 0.97),
    ScoreRegime.CLOSE_WIN: (1.00, 1.00),
    ScoreRegime.TIED: (1.00, 1.00),
    ScoreRegime.CLOSE_LOSS: (0.99, 1.02),
    ScoreRegime.BLOWOUT_LOSS: (1.03, 0.95),
}


def estimate_players_efficiency(
    pbp_pit: pl.DataFrame,
    usage_players: list[RosterPlayerUsage],
    def_mods: DefensiveContextModifiers,
    context_meta: GameContextMeta | None = None,
    weekly_ctx: WeeklyModelContext | None = None,
    team_abbr: str | None = None,
) -> dict[str, dict[ScoreRegime, PlayerEfficiencyProfile]]:
    df = weekly_ctx.pbp_ready if weekly_ctx is not None else ensure_pbp_indicators(pbp_pit)
    player_ids = [p.gsis_id for p in usage_players]
    qb_ids = [p.gsis_id for p in usage_players if p.position == "QB"]
    has_air_yards = "air_yards" in df.columns

    air_exprs = (
        [
            (
                pl.when(pl.col("air_yards").is_not_null())
                .then(
                    pl.col("recency_weight")
                    * pl.col("air_yards").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
                )
                .otherwise(0.0)
                .sum()
                .alias("w_air_yds")
            ),
            (
                pl.when(pl.col("air_yards").is_not_null())
                .then(pl.col("recency_weight"))
                .otherwise(0.0)
                .sum()
                .alias("w_air_den")
            ),
        ]
        if has_air_yards
        else [
            pl.lit(0.0).alias("w_air_yds"),
            pl.lit(0.0).alias("w_air_den"),
        ]
    )

    rec_df = (
        df
        .filter((pl.col("ind_targeted_pass") > 0.0) & pl.col("clean_receiver_id").is_in(player_ids))
        .group_by("clean_receiver_id")
        .agg([
            pl.col("recency_weight").sum().alias("w_tgt"),
            (pl.col("recency_weight") * pl.col("ind_complete")).sum().alias("w_comp"),
            (pl.col("recency_weight") * pl.col("ind_complete") * pl.col("clean_rec_yards")).sum().alias("w_yds"),
            (
                pl.col("recency_weight")
                * pl.col("ind_complete")
                * (pl.col("clean_rec_yards") ** 2)
            ).sum().alias("w_yds_sq"),
            (pl.col("recency_weight") * pl.col("is_redzone").cast(pl.Float64)).sum().alias("w_rz_tgt"),
            (
                pl.col("recency_weight")
                * pl.col("is_redzone").cast(pl.Float64)
                * pl.col("ind_pass_td")
            ).sum().alias("w_rz_td"),
            *air_exprs,
        ])
    )
    rec_stats: dict[str, dict[str, Any]] = {str(r["clean_receiver_id"]): r for r in rec_df.to_dicts()}

    pass_yds_col = (
        pl.col("passing_yards").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(pl.col("clean_rec_yards"))
        if "passing_yards" in df.columns
        else pl.col("clean_rec_yards")
    )

    qb_pass_stats: dict[str, dict[str, Any]] = {}
    if qb_ids and "clean_passer_id" in df.columns:
        qb_df = (
            df
            .filter((pl.col("ind_targeted_pass") > 0.0) & pl.col("clean_passer_id").is_in(qb_ids))
            .group_by("clean_passer_id")
            .agg([
                pl.col("recency_weight").sum().alias("w_tgt"),
                (pl.col("recency_weight") * pl.col("ind_complete")).sum().alias("w_comp"),
                (pl.col("recency_weight") * pl.col("ind_complete") * pass_yds_col).sum().alias("w_yds"),
                (pl.col("recency_weight") * pl.col("ind_complete") * (pass_yds_col ** 2)).sum().alias("w_yds_sq"),
                (pl.col("recency_weight") * pl.col("is_redzone").cast(pl.Float64)).sum().alias("w_rz_tgt"),
                (
                    pl.col("recency_weight")
                    * pl.col("is_redzone").cast(pl.Float64)
                    * pl.col("ind_pass_td")
                ).sum().alias("w_rz_td"),
            ])
        )
        qb_pass_stats = {str(r["clean_passer_id"]): r for r in qb_df.to_dicts()}

    team_hist_qb_catch = 0.648
    team_hist_qb_ypc = 11.1
    team_hist_qb_rz = 0.19
    norm_tm: str | None = normalize_team_abbr(team_abbr) if team_abbr else None
    if norm_tm is None and qb_ids and "posteam_norm" in df.columns:
        tm_cand = (
            df.filter(pl.col("clean_passer_id").is_in(qb_ids))
            .group_by("posteam_norm")
            .agg(pl.col("recency_weight").sum().alias("w"))
            .sort("w", descending=True)
        )
        if not tm_cand.is_empty():
            norm_tm = str(tm_cand.to_dicts()[0]["posteam_norm"])

    if norm_tm is not None:
        if weekly_ctx is not None and norm_tm in weekly_ctx.pbp_by_off_team:
            tm_off_df = weekly_ctx.pbp_by_off_team[norm_tm]
        else:
            tm_off_df = df.filter(pl.col("posteam_norm") == norm_tm)
        tm_pass_sub = tm_off_df.filter(pl.col("ind_targeted_pass") > 0.0)
        if not tm_pass_sub.is_empty():
            tm_agg = tm_pass_sub.select([
                pl.col("recency_weight").sum().alias("wt"),
                (pl.col("recency_weight") * pl.col("ind_complete")).sum().alias("wc"),
                (pl.col("recency_weight") * pl.col("ind_complete") * pass_yds_col).sum().alias("wy"),
                (pl.col("recency_weight") * pl.col("is_redzone").cast(pl.Float64)).sum().alias("wrz"),
                (
                    pl.col("recency_weight")
                    * pl.col("is_redzone").cast(pl.Float64)
                    * pl.col("ind_pass_td")
                ).sum().alias("wtd"),
            ]).to_dicts()[0]
            wt = safe_float(tm_agg["wt"])
            wc = safe_float(tm_agg["wc"])
            wy = safe_float(tm_agg["wy"])
            wrz = safe_float(tm_agg["wrz"])
            wtd = safe_float(tm_agg["wtd"])
            team_hist_qb_catch = (wc + 55.0 * 0.648) / (wt + 55.0)
            team_hist_qb_ypc = max(6.0, (wy + 45.0 * 11.1) / (wc + 45.0))
            team_hist_qb_rz = (wtd + 22.0 * 0.19) / (wrz + 22.0)

    rush_df = (
        df
        .filter((pl.col("ind_designed_carry") > 0.0) & pl.col("clean_rusher_id").is_in(player_ids))
        .group_by("clean_rusher_id")
        .agg([
            pl.col("recency_weight").sum().alias("w_car"),
            (pl.col("recency_weight") * pl.col("clean_rush_yards")).sum().alias("w_yds"),
            (pl.col("recency_weight") * (pl.col("clean_rush_yards") ** 2)).sum().alias("w_yds_sq"),
            (pl.col("recency_weight") * pl.col("is_redzone").cast(pl.Float64)).sum().alias("w_rz_car"),
            (
                pl.col("recency_weight")
                * pl.col("is_redzone").cast(pl.Float64)
                * pl.col("ind_rush_td")
            ).sum().alias("w_rz_td"),
        ])
    )
    rush_stats: dict[str, dict[str, Any]] = {str(r["clean_rusher_id"]): r for r in rush_df.to_dicts()}

    use_lgbm = bool(weekly_ctx is not None and weekly_ctx.lgbm_enabled and context_meta is not None)
    out: dict[str, dict[ScoreRegime, PlayerEfficiencyProfile]] = {}

    for p in usage_players:
        pri = POS_DEFAULT_PRIORS.get(p.position, POS_DEFAULT_PRIORS["WR"])
        rs = qb_pass_stats.get(p.gsis_id, {}) if p.position == "QB" else rec_stats.get(p.gsis_id, {})
        ru = rush_stats.get(p.gsis_id, {})
        ov: AvailabilityOverride = p.override

        w_tgt = safe_float(rs.get("w_tgt"))
        w_comp = safe_float(rs.get("w_comp"))
        w_rec_yds = safe_float(rs.get("w_yds"))
        w_rec_sq = safe_float(rs.get("w_yds_sq"))
        w_rz_tgt = safe_float(rs.get("w_rz_tgt"))
        w_rz_ptd = safe_float(rs.get("w_rz_td"))

        catch_prior_w = 55.0 if p.position == "QB" else 22.0
        ypc_prior_w = 45.0 if p.position == "QB" else 18.0
        rz_prior_w = 22.0 if p.position == "QB" else 12.0

        emp_base_catch = (w_comp + catch_prior_w * pri["catch"]) / (w_tgt + catch_prior_w)
        emp_base_ypc = max(2.0, (w_rec_yds + ypc_prior_w * pri["ypc_pass"]) / (w_comp + ypc_prior_w))

        w_air_yds = safe_float(rs.get("w_air_yds"))
        w_air_den = safe_float(rs.get("w_air_den"))
        player_adot = (w_air_yds + 14.0 * pri["adot"]) / (w_air_den + 14.0) if p.position != "QB" else pri["adot"]
        adot_implied_shape = clamp(2.25 - 0.058 * max(0.0, player_adot), 1.22, 2.45)

        if w_comp >= 10.0:
            emp_mean = w_rec_yds / w_comp
            emp_var = max(9.0, (w_rec_sq / w_comp) - (emp_mean ** 2))
            emp_shape = clamp((emp_mean ** 2) / emp_var, 0.85, 5.0)
            shape_pass = 0.55 * ((w_comp * emp_shape + 12.0 * pri["shape"]) / (w_comp + 12.0)) + 0.45 * adot_implied_shape
        else:
            shape_pass = 0.50 * pri["shape"] + 0.50 * adot_implied_shape

        base_rz_ptd = (w_rz_ptd + rz_prior_w * pri["rz_ptd"]) / (w_rz_tgt + rz_prior_w)

        shrunk_cpoe = 0.0
        shrunk_yoe = 0.0
        if use_lgbm and weekly_ctx is not None:
            if p.position == "QB":
                wc, wn_c = weekly_ctx.qb_cpoe_map.get(p.gsis_id, (0.0, 0.0))
                wy, wn_y = weekly_ctx.qb_yoe_map.get(p.gsis_id, (0.0, 0.0))
                shrunk_cpoe = wc / (wn_c + 65.0)
                shrunk_yoe = wy / (wn_y + 55.0)
            else:
                wc, wn_c = weekly_ctx.rec_croe_map.get(p.gsis_id, (0.0, 0.0))
                wy, wn_y = weekly_ctx.rec_yoe_map.get(p.gsis_id, (0.0, 0.0))
                shrunk_cpoe = wc / (wn_c + 26.0)
                shrunk_yoe = wy / (wn_y + 22.0)

        w_car = safe_float(ru.get("w_car"))
        w_rush_yds = safe_float(ru.get("w_yds"))
        w_rush_sq = safe_float(ru.get("w_yds_sq"))
        w_rz_car = safe_float(ru.get("w_rz_car"))
        w_rz_rtd = safe_float(ru.get("w_rz_td"))

        base_ypc_rush = (w_rush_yds + 28.0 * pri["ypc_rush"]) / (w_car + 28.0)
        if w_car >= 12.0:
            r_mean = w_rush_yds / w_car
            r_sd = math.sqrt(max(2.25, (w_rush_sq / w_car) - (r_mean ** 2)))
            rush_sd = (w_car * r_sd + 20.0 * pri["rush_sd"]) / (w_car + 20.0)
        else:
            rush_sd = pri["rush_sd"]

        base_rz_rtd = (w_rz_rtd + 14.0 * pri["rz_rtd"]) / (w_rz_car + 14.0)

        pos_bucket = "RB" if p.position in {"RB", "FB"} else p.position
        def_cat_m = float(def_mods.def_pos_catch_mult.get(pos_bucket, def_mods.def_catch_rate_mult))
        def_ypc_m = float(def_mods.def_pos_ypc_mult.get(pos_bucket, def_mods.def_yards_per_catch_mult))

        reg_map: dict[ScoreRegime, PlayerEfficiencyProfile] = {}
        for regime in ALL_REGIMES:
            reg_catch_adj, reg_ypc_adj = REGIME_PASS_EFF_ADJUST[regime]

            if p.position == "QB":
                if use_lgbm:
                    raw_qb_c = 0.55 * (0.648 + shrunk_cpoe) + 0.45 * emp_base_catch
                    raw_qb_y = 0.55 * (11.1 + shrunk_yoe) + 0.45 * emp_base_ypc
                else:
                    raw_qb_c = emp_base_catch
                    raw_qb_y = emp_base_ypc

                rel_catch = 0.648 * (raw_qb_c / max(0.40, team_hist_qb_catch))
                rel_ypc = 11.1 * (raw_qb_y / max(6.5, team_hist_qb_ypc))
                rel_rz = 0.19 * (base_rz_ptd / max(0.06, team_hist_qb_rz))

                eff_catch = clamp(rel_catch * ov.efficiency_multiplier, 0.35, 0.88)
                eff_ypc_pass = clamp(rel_ypc * ov.efficiency_multiplier, 5.5, 17.0)
                eff_rz_ptd = clamp(rel_rz * ov.efficiency_multiplier, 0.02, 0.65)
            else:
                adot_wind_factor = 1.0
                if context_meta is not None and (not context_meta.is_dome) and context_meta.wind_mph >= 15.0 and player_adot > 10.0:
                    adot_wind_factor = clamp(1.0 - 0.004 * (player_adot - 10.0), 0.92, 1.0)

                emp_catch = (
                    emp_base_catch
                    * reg_catch_adj
                    * def_cat_m
                    * def_mods.weather_catch_mult
                    * adot_wind_factor
                    * ov.efficiency_multiplier
                )
                emp_ypc = (
                    emp_base_ypc
                    * reg_ypc_adj
                    * def_ypc_m
                    * def_mods.weather_ypc_pass_mult
                    * ov.efficiency_multiplier
                )
                if use_lgbm and weekly_ctx is not None and context_meta is not None:
                    ctx_c, ctx_y = weekly_ctx.predict_contextual_catch_and_ypc(p.position, regime, context_meta)
                    lgbm_catch = (ctx_c + shrunk_cpoe) * def_cat_m * adot_wind_factor * ov.efficiency_multiplier
                    lgbm_ypc = max(2.0, (ctx_y + shrunk_yoe) * def_ypc_m * ov.efficiency_multiplier)
                    eff_catch = clamp(0.55 * lgbm_catch + 0.45 * emp_catch, 0.05, 0.95)
                    eff_ypc_pass = max(1.5, 0.55 * lgbm_ypc + 0.45 * emp_ypc)
                else:
                    eff_catch = clamp(emp_catch, 0.05, 0.95)
                    eff_ypc_pass = max(1.5, emp_ypc)

                eff_ypc_pass = 0.91 * eff_ypc_pass + 0.09 * pri["ypc_pass"]
                eff_rz_ptd = clamp(
                    base_rz_ptd * def_mods.def_rz_pass_td_mult * def_mods.weather_catch_mult * ov.efficiency_multiplier,
                    0.01,
                    0.75,
                )

            eff_ypc_rush = clamp(
                base_ypc_rush * def_mods.def_yards_per_carry_mult * ov.efficiency_multiplier,
                0.5,
                9.5,
            )
            eff_rz_rtd = clamp(
                base_rz_rtd * def_mods.def_rz_rush_td_mult * ov.efficiency_multiplier,
                0.01,
                0.75,
            )

            reg_map[regime] = PlayerEfficiencyProfile(
                catch_prob_given_target=round(eff_catch, 5),
                yards_per_catch_mean=round(eff_ypc_pass, 3),
                yards_per_catch_shape=round(clamp(shape_pass, 0.80, 5.50), 3),
                yards_per_carry_mean=round(eff_ypc_rush, 3),
                yards_per_carry_sd=round(clamp(rush_sd, 1.2, 8.5), 3),
                td_prob_redzone_target=round(eff_rz_ptd, 5),
                td_prob_redzone_carry=round(eff_rz_rtd, 5),
            )

        out[p.gsis_id] = reg_map

    return out
"""


BUNDLE_BUILDER_V3A = """
from __future__ import annotations

import polars as pl

from contracts.bundle import (
    AvailabilityOverride,
    GameContextMeta,
    GameParameterBundle,
    PlayerParameterSpec,
    TeamParameterBundle,
)
from features.point_in_time import build_point_in_time_pbp, extract_game_context
from models.common import ensure_pbp_indicators, normalize_team_abbr, polars_norm_team_expr
from models.lgbm_models import ROSTER_SLIM_COLS, WeeklyModelContext, build_weekly_model_context
from models.m1_pace_tactics import estimate_team_tactics
from models.m2_usage_shares import estimate_team_usage_shares
from models.m3_efficiency import estimate_players_efficiency
from models.m4_defense_context import estimate_defensive_and_weather_modifiers


def _extract_announced_qbs_and_pregame_rosters(
    schedules: pl.DataFrame,
    rosters_weekly: pl.DataFrame,
    game_id: str,
    season: int,
    week: int,
    home_abbr: str,
    away_abbr: str,
    use_pregame_lineup: bool,
) -> tuple[str | None, str | None, pl.DataFrame | None, pl.DataFrame | None]:
    if not use_pregame_lineup:
        return None, None, None, None

    sched_row = schedules.filter(pl.col("game_id") == game_id).to_dicts()[0]
    h_qb_raw = sched_row.get("home_qb_id")
    a_qb_raw = sched_row.get("away_qb_id")
    h_qb = str(h_qb_raw).strip() if (h_qb_raw is not None and len(str(h_qb_raw).strip()) >= 4) else None
    a_qb = str(a_qb_raw).strip() if (a_qb_raw is not None and len(str(a_qb_raw).strip()) >= 4) else None

    h_rost: pl.DataFrame | None = None
    a_rost: pl.DataFrame | None = None
    if not rosters_weekly.is_empty() and {"season", "week", "team", "gsis_id", "position"}.issubset(
        set(rosters_weekly.columns)
    ):
        r_cols = [c for c in ROSTER_SLIM_COLS if c in rosters_weekly.columns]
        wk_rost = (
            rosters_weekly
            .select(r_cols)
            .filter((pl.col("season") == season) & (pl.col("week") == week))
            .with_columns(polars_norm_team_expr("team").alias("team_norm"))
        )
        if not wk_rost.is_empty():
            hr = wk_rost.filter(pl.col("team_norm") == home_abbr)
            ar = wk_rost.filter(pl.col("team_norm") == away_abbr)
            if not hr.is_empty():
                h_rost = hr
            if not ar.is_empty():
                a_rost = ar

    return h_qb, a_qb, h_rost, a_rost


def _build_single_team_bundle(
    pbp_pit: pl.DataFrame,
    rosters_weekly: pl.DataFrame,
    snap_counts: pl.DataFrame | None,
    team_abbr: str,
    opponent_abbr: str,
    context_meta: GameContextMeta,
    as_of_season: int,
    as_of_week: int,
    overrides: dict[str, AvailabilityOverride] | None,
    weekly_ctx: WeeklyModelContext,
    pregame_team_roster: pl.DataFrame | None,
    announced_qb_id: str | None,
) -> TeamParameterBundle:
    norm_team = normalize_team_abbr(team_abbr)
    norm_opp = normalize_team_abbr(opponent_abbr)

    def_mods = estimate_defensive_and_weather_modifiers(
        pbp_pit=weekly_ctx.pbp_ready,
        opponent_abbr=norm_opp,
        context=context_meta,
        weekly_ctx=weekly_ctx,
    )
    tactics = estimate_team_tactics(
        pbp_pit=weekly_ctx.pbp_ready,
        team_abbr=norm_team,
        def_mods=def_mods,
        context_meta=context_meta,
        weekly_ctx=weekly_ctx,
    )
    usage_list = estimate_team_usage_shares(
        pbp_pit=weekly_ctx.pbp_ready,
        rosters_weekly=rosters_weekly,
        snap_counts=snap_counts,
        team_abbr=norm_team,
        as_of_season=as_of_season,
        as_of_week=as_of_week,
        overrides=overrides,
        weekly_ctx=weekly_ctx,
        pregame_team_roster=pregame_team_roster,
        announced_qb_id=announced_qb_id,
        def_mods=def_mods,
    )
    eff_map = estimate_players_efficiency(
        pbp_pit=weekly_ctx.pbp_ready,
        usage_players=usage_list,
        def_mods=def_mods,
        context_meta=context_meta,
        weekly_ctx=weekly_ctx,
        team_abbr=norm_team,
    )

    _ = pbp_pit

    player_specs = tuple(
        PlayerParameterSpec(
            gsis_id=u.gsis_id,
            full_name=u.full_name,
            position=u.position,
            target_share_by_regime=u.target_share_by_regime,
            carry_share_by_regime=u.carry_share_by_regime,
            efficiency_by_regime=eff_map[u.gsis_id],
            override=u.override,
        )
        for u in usage_list
    )

    return TeamParameterBundle(
        team_abbr=norm_team,
        tactics_by_regime=tactics,
        players=player_specs,
    )


def build_game_parameter_bundle(
    pbp: pl.DataFrame,
    schedules: pl.DataFrame,
    rosters_weekly: pl.DataFrame,
    game_id: str,
    as_of_season: int,
    as_of_week: int,
    snap_counts: pl.DataFrame | None = None,
    overrides: dict[str, AvailabilityOverride] | None = None,
    half_life_weeks: float = 8.0,
    weekly_ctx: WeeklyModelContext | None = None,
    use_pregame_lineup: bool = True,
) -> GameParameterBundle:
    context = extract_game_context(
        schedules=schedules,
        game_id=game_id,
        as_of_season=as_of_season,
        as_of_week=as_of_week,
    )

    if weekly_ctx is not None and (
        weekly_ctx.as_of_season == as_of_season and weekly_ctx.as_of_week == as_of_week
    ):
        w_ctx = weekly_ctx
        pbp_pit = w_ctx.pbp_ready
    else:
        pbp_pit = ensure_pbp_indicators(
            build_point_in_time_pbp(
                pbp=pbp,
                as_of_season=as_of_season,
                as_of_week=as_of_week,
                half_life_weeks=half_life_weeks,
            )
        )
        if pbp_pit.is_empty():
            raise ValueError(
                f"Dataset Point-in-Time vacio para corte ({as_of_season}, W{as_of_week})."
            )
        rosters_pit = (
            rosters_weekly.filter(
                (pl.col("season") < as_of_season)
                | ((pl.col("season") == as_of_season) & (pl.col("week") <= as_of_week))
            )
            if not rosters_weekly.is_empty() and {"season", "week"}.issubset(set(rosters_weekly.columns))
            else rosters_weekly
        )
        snaps_pit = (
            snap_counts.filter(
                (pl.col("season") < as_of_season)
                | ((pl.col("season") == as_of_season) & (pl.col("week") <= as_of_week))
            )
            if snap_counts is not None and not snap_counts.is_empty() and {"season", "week"}.issubset(set(snap_counts.columns))
            else snap_counts
        )
        w_ctx = build_weekly_model_context(
            pbp_pit=pbp_pit,
            rosters_pit=rosters_pit,
            as_of_season=as_of_season,
            as_of_week=as_of_week,
            snaps_pit=snaps_pit,
        )

    sched_row = schedules.filter(pl.col("game_id") == game_id).to_dicts()[0]
    home_abbr = normalize_team_abbr(str(sched_row["home_team"]))
    away_abbr = normalize_team_abbr(str(sched_row["away_team"]))

    h_qb, a_qb, h_rost, a_rost = _extract_announced_qbs_and_pregame_rosters(
        schedules=schedules,
        rosters_weekly=rosters_weekly,
        game_id=game_id,
        season=context.season,
        week=context.week,
        home_abbr=home_abbr,
        away_abbr=away_abbr,
        use_pregame_lineup=use_pregame_lineup,
    )

    home_bundle = _build_single_team_bundle(
        pbp_pit=pbp_pit,
        rosters_weekly=rosters_weekly,
        snap_counts=snap_counts,
        team_abbr=home_abbr,
        opponent_abbr=away_abbr,
        context_meta=context,
        as_of_season=as_of_season,
        as_of_week=as_of_week,
        overrides=overrides,
        weekly_ctx=w_ctx,
        pregame_team_roster=h_rost,
        announced_qb_id=h_qb,
    )
    away_bundle = _build_single_team_bundle(
        pbp_pit=pbp_pit,
        rosters_weekly=rosters_weekly,
        snap_counts=snap_counts,
        team_abbr=away_abbr,
        opponent_abbr=home_abbr,
        context_meta=context,
        as_of_season=as_of_season,
        as_of_week=as_of_week,
        overrides=overrides,
        weekly_ctx=w_ctx,
        pregame_team_roster=a_rost,
        announced_qb_id=a_qb,
    )

    return GameParameterBundle(
        context=context,
        home=home_bundle,
        away=away_bundle,
    )
"""


SCENARIO_AGGREGATOR_V3A = """
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import polars as pl

from contracts.ledger import validate_simulation_ledger
from contracts.regimes import ScoreRegime
from simulator.monte_carlo import SimulationOutput


@dataclass(frozen=True)
class MatchupMacroSummary:
    home_team: str
    away_team: str
    n_sims: int
    home_mean_pts: float
    away_mean_pts: float
    home_win_prob: float
    away_win_prob: float
    overtime_prob: float
    home_scenario_probs: dict[ScoreRegime, float]
    away_scenario_probs: dict[ScoreRegime, float]


def _compute_team_scenario_probs(team_sim_df: pl.DataFrame, n_sims: int) -> dict[ScoreRegime, float]:
    probs: dict[ScoreRegime, float] = {}
    reg_tied = team_sim_df.filter(pl.col("regulation_end_regime") == ScoreRegime.TIED.value)
    probs[ScoreRegime.TIED] = float(reg_tied.height) / float(max(1, n_sims))

    non_ot = team_sim_df.filter(pl.col("regulation_end_regime") != ScoreRegime.TIED.value)
    for r in (
        ScoreRegime.BLOWOUT_WIN,
        ScoreRegime.CLOSE_WIN,
        ScoreRegime.CLOSE_LOSS,
        ScoreRegime.BLOWOUT_LOSS,
    ):
        cnt = non_ot.filter(pl.col("final_regime") == r.value).height
        probs[r] = float(cnt) / float(max(1, n_sims))
    return probs


def attach_exclusive_scenario_bucket(ledger: pl.DataFrame) -> pl.DataFrame:
    return ledger.with_columns(
        pl.when(pl.col("regulation_end_regime") == ScoreRegime.TIED.value)
        .then(pl.lit(ScoreRegime.TIED.value))
        .otherwise(pl.col("final_regime"))
        .alias("scenario_bucket")
    )


def summarize_matchup_macro(sim_out: SimulationOutput, home_team: str, away_team: str) -> MatchupMacroSummary:
    df = validate_simulation_ledger(sim_out.ledger)
    n_sims = int(sim_out.home_scores.shape[0])

    h_pts = float(np.mean(sim_out.home_scores))
    a_pts = float(np.mean(sim_out.away_scores))
    h_win = float(np.mean(sim_out.home_scores > sim_out.away_scores))
    a_win = float(np.mean(sim_out.away_scores > sim_out.home_scores))
    ot_p = float(np.mean(sim_out.went_to_ot))

    home_unique = df.filter(pl.col("team_abbr") == home_team).unique(subset=["sim_id"])
    away_unique = df.filter(pl.col("team_abbr") == away_team).unique(subset=["sim_id"])

    return MatchupMacroSummary(
        home_team=home_team,
        away_team=away_team,
        n_sims=n_sims,
        home_mean_pts=round(h_pts, 2),
        away_mean_pts=round(a_pts, 2),
        home_win_prob=round(h_win, 4),
        away_win_prob=round(a_win, 4),
        overtime_prob=round(ot_p, 4),
        home_scenario_probs=_compute_team_scenario_probs(home_unique, n_sims),
        away_scenario_probs=_compute_team_scenario_probs(away_unique, n_sims),
    )


def summarize_players_overall(ledger: pl.DataFrame) -> pl.DataFrame:
    df = validate_simulation_ledger(ledger).with_columns([
        (pl.col("receiving_yards") + pl.col("rushing_yards")).alias("scrimmage_yards"),
        (pl.col("receiving_tds") + pl.col("rushing_tds")).alias("total_tds"),
    ])

    return (
        df
        .group_by(["team_abbr", "gsis_id", "full_name", "position"])
        .agg([
            pl.col("pass_attempts").mean().round(1).alias("pass_att_mean"),
            pl.col("completions").mean().round(1).alias("pass_comp_mean"),
            pl.col("passing_yards").quantile(0.10).round(1).alias("pass_yds_p10"),
            pl.col("passing_yards").quantile(0.50).round(1).alias("pass_yds_p50"),
            pl.col("passing_yards").quantile(0.90).round(1).alias("pass_yds_p90"),
            pl.col("passing_tds").mean().round(2).alias("pass_tds_mean"),
            pl.col("targets").mean().round(1).alias("tgt_mean"),
            pl.col("receptions").mean().round(1).alias("rec_mean"),
            pl.col("receiving_yards").quantile(0.10).round(1).alias("rec_yds_p10"),
            pl.col("receiving_yards").quantile(0.50).round(1).alias("rec_yds_p50"),
            pl.col("receiving_yards").quantile(0.90).round(1).alias("rec_yds_p90"),
            pl.col("carries").mean().round(1).alias("car_mean"),
            pl.col("rushing_yards").quantile(0.10).round(1).alias("rush_yds_p10"),
            pl.col("rushing_yards").quantile(0.50).round(1).alias("rush_yds_p50"),
            pl.col("rushing_yards").quantile(0.90).round(1).alias("rush_yds_p90"),
            pl.col("scrimmage_yards").quantile(0.10).round(1).alias("scrim_yds_p10"),
            pl.col("scrimmage_yards").quantile(0.50).round(1).alias("scrim_yds_p50"),
            pl.col("scrimmage_yards").quantile(0.90).round(1).alias("scrim_yds_p90"),
            ((pl.col("total_tds") >= 1).cast(pl.Float64).mean() * 100.0).round(1).alias("anytime_td_pct"),
        ])
        .sort(["team_abbr", "scrim_yds_p50", "pass_yds_p50"], descending=[False, True, True])
    )


def summarize_players_by_scenario(ledger: pl.DataFrame) -> pl.DataFrame:
    df = attach_exclusive_scenario_bucket(validate_simulation_ledger(ledger)).with_columns([
        (pl.col("receiving_yards") + pl.col("rushing_yards")).alias("scrimmage_yards"),
        (pl.col("receiving_tds") + pl.col("rushing_tds")).alias("total_tds"),
    ])

    agg = (
        df
        .group_by(["team_abbr", "gsis_id", "full_name", "position", "scenario_bucket"])
        .agg([
            pl.len().alias("n_scenario_sims"),
            pl.col("pass_attempts").mean().round(1).alias("pass_att_mean"),
            pl.col("passing_yards").quantile(0.50).round(1).alias("pass_yds_p50"),
            pl.col("passing_tds").mean().round(2).alias("pass_tds_mean"),
            pl.col("targets").mean().round(1).alias("tgt_mean"),
            pl.col("receptions").mean().round(1).alias("rec_mean"),
            pl.col("receiving_yards").quantile(0.50).round(1).alias("rec_yds_p50"),
            pl.col("carries").mean().round(1).alias("car_mean"),
            pl.col("rushing_yards").quantile(0.50).round(1).alias("rush_yds_p50"),
            pl.col("scrimmage_yards").quantile(0.50).round(1).alias("scrim_yds_p50"),
            ((pl.col("total_tds") >= 1).cast(pl.Float64).mean() * 100.0).round(1).alias("anytime_td_pct"),
        ])
    )

    ord_expr = (
        pl.when(pl.col("scenario_bucket") == ScoreRegime.BLOWOUT_WIN.value).then(0)
        .when(pl.col("scenario_bucket") == ScoreRegime.CLOSE_WIN.value).then(1)
        .when(pl.col("scenario_bucket") == ScoreRegime.TIED.value).then(2)
        .when(pl.col("scenario_bucket") == ScoreRegime.CLOSE_LOSS.value).then(3)
        .otherwise(4)
    )
    return agg.with_columns(ord_expr.alias("_ord")).sort(["team_abbr", "gsis_id", "_ord"]).drop("_ord")
"""


UI_VISUAL_ASSETS_V3A = """
from __future__ import annotations

from dataclasses import dataclass
import re
from urllib.parse import quote
import polars as pl

from models.common import normalize_team_abbr


@dataclass(frozen=True)
class TeamVisualIdentity:
    team_abbr: str
    team_name: str
    primary_color: str
    secondary_color: str
    accent_color: str
    logo_url: str
    wordmark_url: str
    conference: str
    division: str


DEFAULT_NFL_TEAMS: dict[str, tuple[str, str, str, str, str]] = {
    "ARI": ("Arizona Cardinals", "#97233F", "#000000", "NFC", "NFC West"),
    "ATL": ("Atlanta Falcons", "#A71930", "#000000", "NFC", "NFC South"),
    "BAL": ("Baltimore Ravens", "#241773", "#9E7C0C", "AFC", "AFC North"),
    "BUF": ("Buffalo Bills", "#00338D", "#C60C30", "AFC", "AFC East"),
    "CAR": ("Carolina Panthers", "#0085CA", "#101820", "NFC", "NFC South"),
    "CHI": ("Chicago Bears", "#0B162A", "#C83803", "NFC", "NFC North"),
    "CIN": ("Cincinnati Bengals", "#FB4F14", "#000000", "AFC", "AFC North"),
    "CLE": ("Cleveland Browns", "#311D00", "#FF3C00", "AFC", "AFC North"),
    "DAL": ("Dallas Cowboys", "#003594", "#869397", "NFC", "NFC East"),
    "DEN": ("Denver Broncos", "#FB4F14", "#002244", "AFC", "AFC West"),
    "DET": ("Detroit Lions", "#0076B6", "#B0B7BC", "NFC", "NFC North"),
    "GB": ("Green Bay Packers", "#203731", "#FFB612", "NFC", "NFC North"),
    "HOU": ("Houston Texans", "#03202F", "#A71930", "AFC", "AFC South"),
    "IND": ("Indianapolis Colts", "#002C5F", "#A2AAAD", "AFC", "AFC South"),
    "JAX": ("Jacksonville Jaguars", "#006778", "#D7A22A", "AFC", "AFC South"),
    "KC": ("Kansas City Chiefs", "#E31837", "#FFB81C", "AFC", "AFC West"),
    "LA": ("Los Angeles Rams", "#003594", "#FFA300", "NFC", "NFC West"),
    "LAC": ("Los Angeles Chargers", "#0080C6", "#FFC20E", "AFC", "AFC West"),
    "LV": ("Las Vegas Raiders", "#000000", "#A5ACAF", "AFC", "AFC West"),
    "MIA": ("Miami Dolphins", "#008E97", "#FC4C02", "AFC", "AFC East"),
    "MIN": ("Minnesota Vikings", "#4F2683", "#FFC62F", "NFC", "NFC North"),
    "NE": ("New England Patriots", "#002244", "#C60C30", "AFC", "AFC East"),
    "NO": ("New Orleans Saints", "#D3BC8D", "#101820", "NFC", "NFC South"),
    "NYG": ("New York Giants", "#0B2265", "#A71930", "NFC", "NFC East"),
    "NYJ": ("New York Jets", "#125740", "#000000", "AFC", "AFC East"),
    "PHI": ("Philadelphia Eagles", "#004C54", "#A5ACAF", "NFC", "NFC East"),
    "PIT": ("Pittsburgh Steelers", "#FFB612", "#101820", "AFC", "AFC North"),
    "SEA": ("Seattle Seahawks", "#002244", "#69BE28", "NFC", "NFC West"),
    "SF": ("San Francisco 49ers", "#AA0000", "#B3995D", "NFC", "NFC West"),
    "TB": ("Tampa Bay Buccaneers", "#D50A0A", "#34302B", "NFC", "NFC South"),
    "TEN": ("Tennessee Titans", "#0C2340", "#4B92DB", "AFC", "AFC South"),
    "WAS": ("Washington Commanders", "#5A1414", "#FFB612", "NFC", "NFC East"),
}

ESPN_SLUG_MAP: dict[str, str] = {
    "LA": "lar",
    "WAS": "wsh",
}

_HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


def sanitize_hex_color(raw_color: str | None, fallback: str = "#1E293B") -> str:
    if not raw_color:
        return fallback
    clean = raw_color.strip()
    if not clean.startswith("#"):
        clean = f"#{clean}"
    return clean.upper() if _HEX_RE.match(clean) else fallback


def relative_luminance(hex_color: str) -> float:
    c = sanitize_hex_color(hex_color).lstrip("#")
    rgb = [int(c[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    lin = [(v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4) for v in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def lighten_hex_color(hex_color: str, factor: float = 0.28) -> str:
    c = sanitize_hex_color(hex_color).lstrip("#")
    r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    f = max(0.0, min(1.0, float(factor)))
    nr = min(255, int(round(r + (255 - r) * f)))
    ng = min(255, int(round(g + (255 - g) * f)))
    nb = min(255, int(round(b + (255 - b) * f)))
    return f"#{nr:02X}{ng:02X}{nb:02X}"


def compute_dark_mode_accent(primary_hex: str, secondary_hex: str, min_lum: float = 0.11) -> str:
    p = sanitize_hex_color(primary_hex)
    s = sanitize_hex_color(secondary_hex)
    lp = relative_luminance(p)
    if lp >= min_lum:
        return p
    ls = relative_luminance(s)
    if ls >= min_lum:
        return s
    base = s if ls > lp else p
    return lighten_hex_color(base, 0.28)


def hex_to_rgba(hex_color: str, alpha: float = 0.25) -> str:
    c = sanitize_hex_color(hex_color).lstrip("#")
    r = int(c[0:2], 16)
    g = int(c[2:4], 16)
    b = int(c[4:6], 16)
    a = max(0.0, min(1.0, float(alpha)))
    return f"rgba({r}, {g}, {b}, {a:.3f})"


def build_svg_avatar_data_uri(full_name: str, bg_hex: str = "#1E293B", accent_hex: str = "#E2E8F0") -> str:
    parts = [p for p in full_name.replace(".", " ").split() if p]
    if not parts:
        initials = "NFL"
    elif len(parts) == 1:
        initials = parts[0][:2].upper()
    else:
        initials = (parts[0][0] + parts[-1][0]).upper()

    bg = sanitize_hex_color(bg_hex)
    fg = sanitize_hex_color(accent_hex, "#FFFFFF")
    svg = (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='120' height='120' viewBox='0 0 120 120'>"
        f"<circle cx='60' cy='60' r='57' fill='{bg}' stroke='{fg}' stroke-width='4'/>"
        f"<text x='50%' y='53%' dominant-baseline='middle' text-anchor='middle' "
        f"fill='#FFFFFF' font-family='Arial, sans-serif' font-size='40' font-weight='bold'>{initials}</text>"
        f"</svg>"
    )
    return f"data:image/svg+xml;utf8,{quote(svg)}"


def build_svg_shield_data_uri(team_abbr: str, bg_hex: str = "#0F172A", border_hex: str = "#94A3B8") -> str:
    abbr = team_abbr.strip().upper()[:3] or "NFL"
    bg = sanitize_hex_color(bg_hex)
    bd = sanitize_hex_color(border_hex, "#FFFFFF")
    svg = (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='120' height='120' viewBox='0 0 120 120'>"
        f"<path d='M60 8 L106 26 L106 64 C106 90 85 108 60 114 C35 108 14 90 14 64 L14 26 Z' "
        f"fill='{bg}' stroke='{bd}' stroke-width='5'/>"
        f"<text x='50%' y='56%' dominant-baseline='middle' text-anchor='middle' "
        f"fill='#FFFFFF' font-family='Arial, sans-serif' font-size='32' font-weight='bold'>{abbr}</text>"
        f"</svg>"
    )
    return f"data:image/svg+xml;utf8,{quote(svg)}"


def build_team_visual_catalog(teams_df: pl.DataFrame | None = None) -> dict[str, TeamVisualIdentity]:
    catalog: dict[str, TeamVisualIdentity] = {}
    for abbr, (t_name, c1, c2, conf, div) in DEFAULT_NFL_TEAMS.items():
        slug = ESPN_SLUG_MAP.get(abbr, abbr.lower())
        logo = f"https://a.espncdn.com/i/teamlogos/nfl/500/{slug}.png"
        catalog[abbr] = TeamVisualIdentity(
            team_abbr=abbr,
            team_name=t_name,
            primary_color=c1,
            secondary_color=c2,
            accent_color=compute_dark_mode_accent(c1, c2),
            logo_url=logo,
            wordmark_url="",
            conference=conf,
            division=div,
        )

    if teams_df is None or teams_df.is_empty() or "team_abbr" not in teams_df.columns:
        return catalog

    exact_matches: set[str] = set()
    for row in teams_df.to_dicts():
        raw_abbr = str(row.get("team_abbr") or "").strip().upper()
        if not raw_abbr:
            continue
        norm_abbr = normalize_team_abbr(raw_abbr)
        is_exact = raw_abbr == norm_abbr
        if (not is_exact) and (norm_abbr in exact_matches):
            continue

        base = catalog.get(norm_abbr)
        t_name = str(row.get("team_name") or (base.team_name if base else norm_abbr)).strip()
        c1 = sanitize_hex_color(
            str(row.get("team_color") or ""),
            base.primary_color if base else "#1E293B",
        )
        c2 = sanitize_hex_color(
            str(row.get("team_color2") or ""),
            base.secondary_color if base else "#94A3B8",
        )
        logo_raw = str(row.get("team_logo_espn") or row.get("team_logo_wikipedia") or "").strip()
        logo_url = (
            logo_raw
            if logo_raw.startswith("http")
            else (base.logo_url if base else build_svg_shield_data_uri(norm_abbr, c1, c2))
        )
        wordmark_raw = str(row.get("team_wordmark") or "").strip()
        conf = str(row.get("team_conf") or (base.conference if base else "")).strip()
        div = str(row.get("team_division") or (base.division if base else "")).strip()

        catalog[norm_abbr] = TeamVisualIdentity(
            team_abbr=norm_abbr,
            team_name=t_name,
            primary_color=c1,
            secondary_color=c2,
            accent_color=compute_dark_mode_accent(c1, c2),
            logo_url=logo_url,
            wordmark_url=wordmark_raw if wordmark_raw.startswith("http") else "",
            conference=conf,
            division=div,
        )
        if is_exact:
            exact_matches.add(norm_abbr)

    return catalog


def build_player_headshot_lookup(
    players_df: pl.DataFrame | None,
    rosters_df: pl.DataFrame | None = None,
) -> dict[str, str]:
    lookup: dict[str, str] = {}

    for source_df in (rosters_df, players_df):
        if source_df is None or source_df.is_empty() or "gsis_id" not in source_df.columns:
            continue
        url_col = (
            "headshot"
            if "headshot" in source_df.columns
            else ("headshot_url" if "headshot_url" in source_df.columns else "")
        )
        if not url_col:
            continue

        sub = (
            source_df
            .select(["gsis_id", url_col])
            .filter(
                pl.col("gsis_id").is_not_null()
                & (pl.col("gsis_id") != "")
                & pl.col(url_col).is_not_null()
                & (pl.col(url_col) != "")
            )
            .unique(subset=["gsis_id"], keep="last")
        )
        for r in sub.to_dicts():
            url = str(r[url_col]).strip()
            if url.startswith("http"):
                lookup[str(r["gsis_id"])] = url

    return lookup


def resolve_player_photo(
    gsis_id: str,
    full_name: str,
    team_identity: TeamVisualIdentity,
    headshot_lookup: dict[str, str],
) -> str:
    url = headshot_lookup.get(gsis_id, "")
    if url.startswith("http"):
        return url
    return build_svg_avatar_data_uri(
        full_name=full_name,
        bg_hex=team_identity.primary_color,
        accent_hex=team_identity.accent_color,
    )
"""


UI_CHARTS_V3A = """
from __future__ import annotations

from typing import Any
import numpy as np
from numpy.typing import NDArray
import plotly.graph_objects as go
import polars as pl

from contracts.regimes import ALL_REGIMES, ScoreRegime
from scenarios.aggregator import MatchupMacroSummary, attach_exclusive_scenario_bucket
from ui.visual_assets import TeamVisualIdentity, hex_to_rgba

SCENARIO_UI_NAMES: dict[ScoreRegime, str] = {
    ScoreRegime.BLOWOUT_WIN: "S1: Victoria Amplia (>=+9)",
    ScoreRegime.CLOSE_WIN: "S2: Victoria Cerrada (+1 a +8)",
    ScoreRegime.TIED: "S3: Empate Reg. / Tiempo Extra",
    ScoreRegime.CLOSE_LOSS: "S4: Derrota Cerrada (-1 a -8)",
    ScoreRegime.BLOWOUT_LOSS: "S5: Derrota Amplia (<=-9)",
}

SCENARIO_SHORT_AXIS: dict[ScoreRegime, str] = {
    ScoreRegime.BLOWOUT_WIN: "S1: Gan >=+9",
    ScoreRegime.CLOSE_WIN: "S2: Gan 1..8",
    ScoreRegime.TIED: "S3: Emp / OT",
    ScoreRegime.CLOSE_LOSS: "S4: Per 1..8",
    ScoreRegime.BLOWOUT_LOSS: "S5: Per <=-9",
}

SCENARIO_PALETTE: dict[ScoreRegime, str] = {
    ScoreRegime.BLOWOUT_WIN: "#15803D",
    ScoreRegime.CLOSE_WIN: "#4ADE80",
    ScoreRegime.TIED: "#94A3B8",
    ScoreRegime.CLOSE_LOSS: "#FB923C",
    ScoreRegime.BLOWOUT_LOSS: "#DC2626",
}


def build_scenario_probability_bar(
    macro: MatchupMacroSummary,
    home_vis: TeamVisualIdentity,
    away_vis: TeamVisualIdentity,
) -> Any:
    fig = go.Figure()
    y_labels = [f"{away_vis.team_abbr} (Visitante)", f"{home_vis.team_abbr} (Local)"]

    for reg in ALL_REGIMES:
        p_away = macro.away_scenario_probs.get(reg, 0.0) * 100.0
        p_home = macro.home_scenario_probs.get(reg, 0.0) * 100.0
        vals = [p_away, p_home]
        txt = [f"{v:.1f}%" if v >= 5.0 else "" for v in vals]
        fig.add_trace(
            go.Bar(
                y=y_labels,
                x=vals,
                name=SCENARIO_UI_NAMES[reg],
                orientation="h",
                marker={"color": SCENARIO_PALETTE[reg]},
                text=txt,
                textposition="inside",
                insidetextanchor="middle",
                hovertemplate="%{y}<br>" + SCENARIO_UI_NAMES[reg] + ": <b>%{x:.1f}%</b><extra></extra>",
            )
        )

    fig.update_layout(
        barmode="stack",
        height=235,
        margin={"l": 10, "r": 10, "t": 40, "b": 15},
        xaxis={"title": "Probabilidad (%)", "range": [0, 100], "ticksuffix": "%"},
        yaxis={"title": ""},
        legend={
            "orientation": "h",
            "traceorder": "normal",
            "yanchor": "bottom",
            "y": 1.04,
            "xanchor": "left",
            "x": 0.0,
        },
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_team_volume_comparison_chart(
    overall_df: pl.DataFrame,
    home_vis: TeamVisualIdentity,
    away_vis: TeamVisualIdentity,
    top_n_per_team: int = 5,
) -> Any:
    skills = overall_df.filter(pl.col("position") != "QB")
    h_top = skills.filter(pl.col("team_abbr") == home_vis.team_abbr).sort("scrim_yds_p50", descending=True).head(top_n_per_team)
    a_top = skills.filter(pl.col("team_abbr") == away_vis.team_abbr).sort("scrim_yds_p50", descending=True).head(top_n_per_team)

    combined = pl.concat([a_top, h_top], how="vertical").sort("scrim_yds_p50", descending=False)
    fig = go.Figure()
    has_exact_scrim_q = {"scrim_yds_p10", "scrim_yds_p90"}.issubset(set(combined.columns))

    for r in combined.to_dicts():
        tm = str(r["team_abbr"])
        vis = home_vis if tm == home_vis.team_abbr else away_vis
        bar_color = vis.accent_color
        label = f"{r['full_name']} ({tm} - {r['position']})"

        if has_exact_scrim_q:
            p10 = float(r["scrim_yds_p10"])
            p90 = float(r["scrim_yds_p90"])
        else:
            p10 = float(r["rec_yds_p10"]) + float(r["rush_yds_p10"])
            p90 = float(r["rec_yds_p90"]) + float(r["rush_yds_p90"])
        p50 = float(r["scrim_yds_p50"])

        fig.add_trace(
            go.Scatter(
                x=[p10, p90],
                y=[label, label],
                mode="lines",
                line={"color": bar_color, "width": 8},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[p50],
                y=[label],
                mode="markers+text",
                marker={
                    "color": "#FFFFFF",
                    "size": 12,
                    "line": {"color": bar_color, "width": 3},
                },
                text=[f"  {p50:.0f}y"],
                textposition="middle right",
                showlegend=False,
                hovertemplate=(
                    f"<b>{label}</b><br>"
                    f"Piso Exacto (P10): {p10:.0f} yds<br>"
                    f"Mediana (P50): <b>{p50:.0f} yds</b><br>"
                    f"Techo Exacto (P90): {p90:.0f} yds<br>"
                    f"Prob. 1+ TD: {float(r['anytime_td_pct']):.1f}%<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title="Rango Proyectado Exacto de Yardas Totales (Piso P10 — Mediana P50 — Techo P90)",
        height=max(320, 44 * combined.height + 80),
        margin={"l": 10, "r": 45, "t": 45, "b": 25},
        xaxis={"title": "Yardas Totales de Scrimmage (Recepcion + Acarreo)", "zeroline": True},
        yaxis={"title": ""},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_player_scenario_violin(
    ledger: pl.DataFrame,
    gsis_id: str,
    full_name: str,
    metric_col: str,
    metric_label: str,
    team_vis: TeamVisualIdentity,
    team_scen_probs: dict[ScoreRegime, float],
) -> Any:
    p_df = attach_exclusive_scenario_bucket(ledger.filter(pl.col("gsis_id") == gsis_id)).with_columns(
        (pl.col("receiving_yards") + pl.col("rushing_yards")).alias("scrimmage_yards")
    )

    fig = go.Figure()
    stroke = team_vis.accent_color
    fill_rgba = hex_to_rgba(stroke, 0.34)

    for reg in ALL_REGIMES:
        sub = p_df.filter(pl.col("scenario_bucket") == reg.value)
        prob_pct = team_scen_probs.get(reg, 0.0) * 100.0
        x_lbl = f"{SCENARIO_SHORT_AXIS[reg]}<br>({prob_pct:.1f}%)"
        if sub.is_empty():
            continue
        vals = sub[metric_col].to_numpy().astype(np.float64)
        if vals.shape[0] > 1_200:
            vals = vals[:1_200]

        fig.add_trace(
            go.Violin(
                x=[x_lbl] * int(vals.shape[0]),
                y=vals.tolist(),
                name=SCENARIO_SHORT_AXIS[reg],
                box_visible=True,
                meanline_visible=True,
                points=False,
                line_color=stroke,
                fillcolor=fill_rgba,
                showlegend=False,
            )
        )

    fig.update_layout(
        title=f"Distribucion Condicional por Escenario — {full_name} ({metric_label})",
        height=430,
        margin={"l": 15, "r": 15, "t": 50, "b": 25},
        xaxis={"title": "Escenario del Partido (% Probabilidad de Ocurrencia)"},
        yaxis={"title": metric_label},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_head_to_head_distribution_chart(
    samples_a: NDArray[np.float64],
    label_a: str,
    color_a: str,
    samples_b: NDArray[np.float64],
    label_b: str,
    color_b: str,
    metric_label: str,
) -> Any:
    c_a = color_a
    c_b = "#F59E0B" if color_b.upper() == color_a.upper() else color_b

    p50_a = float(np.quantile(samples_a, 0.50)) if samples_a.shape[0] > 0 else 0.0
    p50_b = float(np.quantile(samples_b, 0.50)) if samples_b.shape[0] > 0 else 0.0

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=samples_a.tolist(),
            name=f"{label_a} (Mediana: {p50_a:.1f})",
            histnorm="probability density",
            nbinsx=40,
            marker_color=c_a,
            opacity=0.58,
        )
    )
    fig.add_trace(
        go.Histogram(
            x=samples_b.tolist(),
            name=f"{label_b} (Mediana: {p50_b:.1f})",
            histnorm="probability density",
            nbinsx=40,
            marker_color=c_b,
            opacity=0.58,
        )
    )

    fig.add_vline(x=p50_a, line_width=2.5, line_dash="dash", line_color=c_a)
    fig.add_vline(x=p50_b, line_width=2.5, line_dash="dot", line_color=c_b)

    fig.update_layout(
        barmode="overlay",
        title=f"Comparativa de Distribuciones Completas — {metric_label}",
        height=410,
        margin={"l": 15, "r": 15, "t": 50, "b": 25},
        xaxis={"title": metric_label},
        yaxis={"title": "Densidad de Probabilidad"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_backtest_reliability_chart(report_data: dict[str, Any]) -> Any:
    pred_map = report_data.get("scenario_predicted_freq", {})
    obs_map = report_data.get("scenario_observed_freq", {})
    x_names = [SCENARIO_SHORT_AXIS[r] for r in ALL_REGIMES]
    y_pred = [float(pred_map.get(r.value, 0.0)) for r in ALL_REGIMES]
    y_obs = [float(obs_map.get(r.value, 0.0)) for r in ALL_REGIMES]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=x_names,
            y=y_pred,
            name="% Proyectado por Modelo",
            marker_color="#38BDF8",
            text=[f"{v:.1f}%" for v in y_pred],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            x=x_names,
            y=y_obs,
            name="% Observado Real NFL",
            marker_color="#4ADE80",
            text=[f"{v:.1f}%" for v in y_obs],
            textposition="outside",
        )
    )
    fig.update_layout(
        barmode="group",
        title="Confiabilidad Fuera de Muestra de los 5 Escenarios (% Proyectado vs % Real)",
        height=360,
        margin={"l": 15, "r": 15, "t": 50, "b": 25},
        yaxis={"title": "Frecuencia (%)", "ticksuffix": "%"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig
"""


APP_DASHBOARD_V3A = """
# Archivo: app_dashboard.py
\"\"\"
Interfaz Grafica Analitica v3A (Solo Lectura sobre Capas 0 a 5) — NFL Scenario Engine.
Incluye contraste automatico Modo Oscuro (WCAG), cuantiles conjuntos exactos y Pestaña 5 de Auditoria Walk-Forward.
Ejecutar con: python -m streamlit run app_dashboard.py
\"\"\"
from __future__ import annotations

import sys
from pathlib import Path as _Path

_SRC = str(_Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import json
from pathlib import Path
from typing import Any
import numpy as np
import polars as pl
import streamlit as st

from contracts.bundle import AvailabilityOverride, GameParameterBundle
from contracts.regimes import ALL_REGIMES, ScoreRegime
from evaluation.actuals import ActualGameOutcome, extract_game_actual_player_stats
from features.point_in_time import PBP_CANONICAL_COLUMNS, build_point_in_time_pbp
from ingestion.canonical_store import sync_canonical_store
from models.bundle_builder import build_game_parameter_bundle
from models.common import ensure_pbp_indicators, normalize_team_abbr, safe_float
from models.lgbm_models import ROSTER_SLIM_COLS, SNAP_SLIM_COLS, WeeklyModelContext, build_weekly_model_context
from scenarios.aggregator import (
    summarize_matchup_macro,
    summarize_players_by_scenario,
    summarize_players_overall,
)
from simulator.monte_carlo import SimulationOutput, run_monte_carlo_simulation
from ui.charts import (
    SCENARIO_SHORT_AXIS,
    build_backtest_reliability_chart,
    build_head_to_head_distribution_chart,
    build_player_scenario_violin,
    build_scenario_probability_bar,
    build_team_volume_comparison_chart,
)
from ui.visual_assets import (
    TeamVisualIdentity,
    build_player_headshot_lookup,
    build_team_visual_catalog,
    resolve_player_photo,
)

st.set_page_config(
    page_title="NFL Scenario Engine — Proyecciones Monte Carlo",
    page_icon="🏈",
    layout="wide",
)


@st.cache_data(show_spinner="Cargando almacen canonico Parquet en memoria...")
def load_canonical_tables(refresh_token: int) -> dict[str, pl.DataFrame]:
    _ = refresh_token
    c_dir = Path("data") / "canonical"
    req = ["pbp.parquet", "schedules.parquet", "rosters_weekly.parquet", "snap_counts.parquet", "players.parquet"]
    if not all((c_dir / f).exists() for f in req):
        sync_canonical_store(seasons=[2025, 2026], base_data_dir=Path("data"))

    pbp_raw = pl.read_parquet(c_dir / "pbp.parquet")
    avail_pbp = [c for c in PBP_CANONICAL_COLUMNS if c in pbp_raw.columns]
    pbp = pbp_raw.select(avail_pbp)

    schedules = pl.read_parquet(c_dir / "schedules.parquet")
    rosters_raw = pl.read_parquet(c_dir / "rosters_weekly.parquet")
    r_cols = [c for c in ROSTER_SLIM_COLS if c in rosters_raw.columns]
    extra_r = [c for c in ("headshot", "headshot_url") if c in rosters_raw.columns]
    rosters = rosters_raw.select(r_cols + extra_r)

    snaps_raw = pl.read_parquet(c_dir / "snap_counts.parquet")
    s_cols = [c for c in SNAP_SLIM_COLS if c in snaps_raw.columns]
    snaps = snaps_raw.select(s_cols)

    players = pl.read_parquet(c_dir / "players.parquet")
    teams = pl.read_parquet(c_dir / "teams.parquet") if (c_dir / "teams.parquet").exists() else pl.DataFrame()

    return {
        "pbp": pbp,
        "schedules": schedules,
        "rosters": rosters,
        "snaps": snaps,
        "players": players,
        "teams": teams,
    }


@st.cache_resource(show_spinner="Entrenando contexto semanal LightGBM Point-in-Time...")
def get_cached_weekly_context(
    as_of_season: int,
    as_of_week: int,
    refresh_token: int,
) -> WeeklyModelContext:
    tables = load_canonical_tables(refresh_token)
    pbp_pit = ensure_pbp_indicators(
        build_point_in_time_pbp(tables["pbp"], as_of_season=as_of_season, as_of_week=as_of_week)
    )
    rosters_pit = tables["rosters"].filter(
        (pl.col("season") < as_of_season)
        | ((pl.col("season") == as_of_season) & (pl.col("week") <= as_of_week))
    )
    snaps_pit = tables["snaps"].filter(
        (pl.col("season") < as_of_season)
        | ((pl.col("season") == as_of_season) & (pl.col("week") <= as_of_week))
    )
    return build_weekly_model_context(
        pbp_pit=pbp_pit,
        rosters_pit=rosters_pit,
        as_of_season=as_of_season,
        as_of_week=as_of_week,
        snaps_pit=snaps_pit,
    )


def _run_simulation_pipeline(
    tables: dict[str, pl.DataFrame],
    weekly_ctx: WeeklyModelContext,
    game_id: str,
    as_of_s: int,
    as_of_w: int,
    overrides: dict[str, AvailabilityOverride],
    n_sims: int,
) -> tuple[GameParameterBundle, SimulationOutput]:
    bundle = build_game_parameter_bundle(
        pbp=weekly_ctx.pbp_ready,
        schedules=tables["schedules"],
        rosters_weekly=tables["rosters"],
        snap_counts=tables["snaps"],
        game_id=game_id,
        as_of_season=as_of_s,
        as_of_week=as_of_w,
        overrides=overrides,
        weekly_ctx=weekly_ctx,
        use_pregame_lineup=True,
    )
    sim_out = run_monte_carlo_simulation(bundle, n_sims=n_sims, seed=2026)
    return bundle, sim_out


def _render_matchup_header(
    bundle: GameParameterBundle,
    sim_out: SimulationOutput,
    away_vis: TeamVisualIdentity,
    home_vis: TeamVisualIdentity,
    sched_row: dict[str, Any],
) -> None:
    macro = summarize_matchup_macro(sim_out, home_team=home_vis.team_abbr, away_team=away_vis.team_abbr)
    ctx = bundle.context
    weather_txt = (
        "Estadio Techado / Domo (70 °F)"
        if ctx.is_dome
        else f"Exterior | Viento: {ctx.wind_mph:.0f} mph | Temp: {ctx.temp_f:.0f} °F"
    )
    fav_txt = (
        f"{home_vis.team_abbr} -{abs(ctx.nflverse_spread_line):.1f}"
        if ctx.nflverse_spread_line >= 0
        else f"{away_vis.team_abbr} -{abs(ctx.nflverse_spread_line):.1f}"
    )

    col_a, col_mid, col_h = st.columns([3, 4, 3])
    with col_a:
        st.markdown(
            f"<div style='background: linear-gradient(135deg, {away_vis.primary_color}44, #0F172A55); "
            f"border-left: 6px solid {away_vis.accent_color}; padding: 14px; border-radius: 10px; text-align: center;'>"
            f"<img src='{away_vis.logo_url}' width='78' style='margin-bottom:6px;'/><br/>"
            f"<span style='font-size:1.25rem; font-weight:800; color:#F8FAFC;'>{away_vis.team_name}</span><br/>"
            f"<span style='font-size:2.15rem; font-weight:900; color:{away_vis.accent_color};'>{macro.away_mean_pts:.1f} pts</span><br/>"
            f"<span style='font-size:0.95rem; color:#E2E8F0;'>Prob. Victoria: <b>{macro.away_win_prob * 100:.1f}%</b></span>"
            f"</div>",
            unsafe_allow_html=True,
        )

    with col_mid:
        st.markdown(
            f"<div style='padding: 12px; border-radius: 10px; text-align: center; border: 1px solid #47556966;'>"
            f"<span style='font-size:0.85rem; text-transform:uppercase; letter-spacing:1px; color:#94A3B8;'>"
            f"Temporada {ctx.season} • Semana {ctx.week} • Corte Point-in-Time: Sem {ctx.as_of_week}</span><br/>"
            f"<span style='font-size:1.55rem; font-weight:800;'>{away_vis.team_abbr} @ {home_vis.team_abbr}</span><br/>"
            f"<span style='font-size:0.92rem;'>Favorito Linea: <b>{fav_txt}</b> | Total: <b>{ctx.market_total_line:.1f}</b></span><br/>"
            f"<span style='font-size:0.88rem;'>{weather_txt}</span><br/>"
            f"<span style='font-size:0.88rem;'>Simulaciones: <b>{macro.n_sims:,}</b> | Tiempo Extra (OT): <b>{macro.overtime_prob * 100:.1f}%</b></span>"
            f"</div>",
            unsafe_allow_html=True,
        )
        if sched_row.get("home_score") is not None and sched_row.get("away_score") is not None:
            with st.expander("Ver Resultado Real Observado (Auditoria Post-Partido)"):
                hs_real = int(round(safe_float(sched_row.get("home_score"))))
                as_real = int(round(safe_float(sched_row.get("away_score"))))
                st.info(
                    f"Marcador Final Real: **{away_vis.team_abbr} {as_real} - {hs_real} {home_vis.team_abbr}** "
                    f"(Proyectado pre-partido sin fuga temporal: {away_vis.team_abbr} {macro.away_mean_pts:.1f} - "
                    f"{macro.home_mean_pts:.1f} {home_vis.team_abbr})"
                )

    with col_h:
        st.markdown(
            f"<div style='background: linear-gradient(225deg, {home_vis.primary_color}44, #0F172A55); "
            f"border-right: 6px solid {home_vis.accent_color}; padding: 14px; border-radius: 10px; text-align: center;'>"
            f"<img src='{home_vis.logo_url}' width='78' style='margin-bottom:6px;'/><br/>"
            f"<span style='font-size:1.25rem; font-weight:800; color:#F8FAFC;'>{home_vis.team_name}</span><br/>"
            f"<span style='font-size:2.15rem; font-weight:900; color:{home_vis.accent_color};'>{macro.home_mean_pts:.1f} pts</span><br/>"
            f"<span style='font-size:0.95rem; color:#E2E8F0;'>Prob. Victoria: <b>{macro.home_win_prob * 100:.1f}%</b></span>"
            f"</div>",
            unsafe_allow_html=True,
        )


def _render_walk_forward_audit_tab() -> None:
    eval_dir = Path("data") / "evaluations"
    json_files = sorted(eval_dir.glob("*.json"), reverse=True) if eval_dir.exists() else []
    if not json_files:
        st.info(
            "Aun no hay reportes JSON guardados en `data/evaluations/`. "
            "Ejecuta `python evaluar_walk_forward.py --start-week 10 --end-week 15 --save-baseline` para poblar esta vista."
        )
        return

    sel_file = st.selectbox(
        "Reporte Oficial Walk-Forward Guardado",
        options=json_files,
        format_func=lambda p: p.name,
    )
    rep = json.loads(sel_file.read_text(encoding="utf-8"))

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Partidos Auditados (Fuera de Muestra)",
        f"{int(rep['n_games'])} juegos",
        f"Sem {rep['start_week']} a {rep['end_week']} ({rep['season']})",
    )
    k2.metric(
        "CRPS Global Jugadores",
        f"{float(rep['overall_player_crps']):.2f} yds",
        f"Skill: {float(rep['overall_crps_skill']) * 100:+.1f}% vs Base ({float(rep['overall_baseline_crps']):.2f})",
    )
    k3.metric(
        "Cobertura Intervalo P10–P90",
        f"{float(rep['overall_coverage_80']):.1f}%",
        "Meta nominal: 80.0%",
    )
    k4.metric(
        "Brier 5 Escenarios (BSS)",
        f"{float(rep['scenario_brier_model']):.4f}",
        f"Skill: {float(rep['scenario_brier_skill']) * 100:+.2f}% | Ganador: {float(rep['winner_accuracy']):.1f}%",
    )

    c_chart, c_table = st.columns([5, 5])
    with c_chart:
        st.plotly_chart(build_backtest_reliability_chart(rep), use_container_width=True)
    with c_table:
        st.markdown("#### Calibracion Auditada por Posicion (`Capa 5`)")
        pos_rows: list[dict[str, Any]] = []
        for pm in rep.get("by_position", []):
            pos_rows.append({
                "Pos": pm["position_group"],
                "N": int(pm["n_player_games"]),
                "CRPS Modelo": float(pm["crps_model"]),
                "CRPS Base": float(pm["crps_baseline"]),
                "Skill %": f"{float(pm['crps_skill_score']) * 100:+.1f}%",
                "MAE P50": float(pm["mae_p50_model"]),
                "Sesgo P50": f"{float(pm['bias_p50']):+.2f}",
                "Cob P10-90": f"{float(pm['coverage_p10_p90']):.1f}%",
            })
        st.dataframe(pos_rows, hide_index=True, use_container_width=True)


def main() -> None:
    if "refresh_token" not in st.session_state:
        st.session_state["refresh_token"] = 0

    tables = load_canonical_tables(int(st.session_state["refresh_token"]))
    team_catalog = build_team_visual_catalog(tables["teams"])
    headshot_lookup = build_player_headshot_lookup(tables["players"], tables["rosters"])

    schedules = tables["schedules"]
    pbp = tables["pbp"]

    with st.sidebar:
        st.markdown("## 🏈 Panel de Control NFL")
        if st.button("🔄 Actualizar datos desde nflverse", use_container_width=True):
            with st.spinner("Sincronizando tablas Parquet y logos desde nflverse..."):
                sync_canonical_store(seasons=[2025, 2026], base_data_dir=Path("data"))
                st.session_state["refresh_token"] = int(st.session_state["refresh_token"]) + 1
                st.rerun()

        seasons_avail = sorted([int(x) for x in schedules["season"].drop_nulls().unique().to_list()], reverse=True)
        sel_season = st.selectbox("Temporada", seasons_avail, index=0)

        weeks_avail = sorted(
            [
                int(x)
                for x in schedules.filter((pl.col("season") == sel_season) & (pl.col("week") >= 2))["week"]
                .drop_nulls()
                .unique()
                .to_list()
            ]
        )
        default_wk_idx = weeks_avail.index(16) if 16 in weeks_avail else (len(weeks_avail) - 1)
        sel_week = st.selectbox("Semana a Proyectar", weeks_avail, index=default_wk_idx)

        wk_games_df = schedules.filter((pl.col("season") == sel_season) & (pl.col("week") == sel_week)).sort("game_id")
        game_rows = wk_games_df.to_dicts()
        game_options = [str(r["game_id"]) for r in game_rows]

        def _fmt_game(gid: str) -> str:
            r = next(x for x in game_rows if str(x["game_id"]) == gid)
            aw = normalize_team_abbr(str(r["away_team"]))
            hm = normalize_team_abbr(str(r["home_team"]))
            sp = safe_float(r.get("spread_line"), 0.0)
            tag = "FINAL" if r.get("home_score") is not None else "PROX"
            return f"{aw} @ {hm} (Spread Loc {sp:+.1f}) [{tag}]"

        sel_game_id = st.selectbox("Partido", game_options, format_func=_fmt_game)
        n_sims = st.select_slider("Simulaciones Monte Carlo", options=[2_000, 5_000, 10_000], value=5_000)

        as_of_s = sel_season
        max_pbp_w = int(
            pbp.filter(pl.col("season") == sel_season).select(pl.col("week").max().alias("m")).to_dicts()[0]["m"]
        )
        as_of_w = min(sel_week - 1, max_pbp_w)
        st.info(f"🔒 Candado Point-in-Time: entrena solo hasta **Temporada {as_of_s}, Semana {as_of_w}**.")

        weekly_ctx = get_cached_weekly_context(as_of_s, as_of_w, int(st.session_state["refresh_token"]))

        base_bundle_preview = build_game_parameter_bundle(
            pbp=weekly_ctx.pbp_ready,
            schedules=schedules,
            rosters_weekly=tables["rosters"],
            snap_counts=tables["snaps"],
            game_id=sel_game_id,
            as_of_season=as_of_s,
            as_of_week=as_of_w,
            weekly_ctx=weekly_ctx,
            use_pregame_lineup=True,
        )
        roster_preview = [
            p for p in (list(base_bundle_preview.away.players) + list(base_bundle_preview.home.players))
            if p.override.is_active
        ]
        label_to_id = {
            f"{p.full_name} ({base_bundle_preview.away.team_abbr if p in base_bundle_preview.away.players else base_bundle_preview.home.team_abbr} - {p.position})": p.gsis_id
            for p in roster_preview
        }
        player_labels = list(label_to_id.keys())

        st.markdown("---")
        st.markdown("### 🩺 Simulador de Bajas y Playoffs")
        out_selected = st.multiselect("Marcar Jugadores BAJA (OUT)", options=player_labels)
        rest_q2_selected = st.multiselect(
            "Descanso Playoffs tras 2do Cuarto (Q2)",
            options=[x for x in player_labels if x not in out_selected],
        )
        limited_selected = st.multiselect(
            "Jugador Tocado / Limitado",
            options=[x for x in player_labels if x not in out_selected and x not in rest_q2_selected],
        )
        lim_snap_pct = 70
        lim_eff_pct = 90
        if limited_selected:
            lim_snap_pct = st.slider("Tope de Cuota (% Snap Cap)", min_value=25, max_value=95, value=70, step=5)
            lim_eff_pct = st.slider("Multiplicador de Eficiencia (%)", min_value=65, max_value=100, value=90, step=5)

    user_overrides: dict[str, AvailabilityOverride] = {}
    for lbl in out_selected:
        user_overrides[label_to_id[lbl]] = AvailabilityOverride(is_active=False)
    for lbl in rest_q2_selected:
        user_overrides[label_to_id[lbl]] = AvailabilityOverride(is_active=True, max_quarter_active=2)
    for lbl in limited_selected:
        user_overrides[label_to_id[lbl]] = AvailabilityOverride(
            is_active=True,
            snap_cap_share=float(lim_snap_pct) / 100.0,
            efficiency_multiplier=float(lim_eff_pct) / 100.0,
        )

    bundle, sim_out = _run_simulation_pipeline(
        tables=tables,
        weekly_ctx=weekly_ctx,
        game_id=sel_game_id,
        as_of_s=as_of_s,
        as_of_w=as_of_w,
        overrides=user_overrides,
        n_sims=n_sims,
    )

    home_abbr = bundle.home.team_abbr
    away_abbr = bundle.away.team_abbr
    home_vis = team_catalog[home_abbr]
    away_vis = team_catalog[away_abbr]
    sched_row = next(x for x in game_rows if str(x["game_id"]) == sel_game_id)

    _render_matchup_header(bundle, sim_out, away_vis, home_vis, sched_row)

    macro = summarize_matchup_macro(sim_out, home_team=home_abbr, away_team=away_abbr)
    overall_df = summarize_players_overall(sim_out.ledger)
    by_scen_df = summarize_players_by_scenario(sim_out.ledger)

    tab_macro, tab_rosters, tab_player, tab_compare, tab_audit = st.tabs([
        "📊 1. Escenarios y Panorama Macro",
        "📋 2. Plantillas, Fotos y Tablas",
        "🎯 3. Curvas por Jugador y Escenario",
        "⚔️ 4. Comparador Cara a Cara / Lesiones",
        "🛡️ 5. Auditoria Walk-Forward (Capa 5)",
    ])

    with tab_macro:
        st.plotly_chart(build_scenario_probability_bar(macro, home_vis, away_vis), use_container_width=True)
        c_left, c_right = st.columns([6, 4])
        with c_left:
            st.plotly_chart(
                build_team_volume_comparison_chart(overall_df, home_vis, away_vis, top_n_per_team=5),
                use_container_width=True,
            )
        with c_right:
            st.markdown("#### Perfil Tactico por Escenario (`M1 LightGBM PROE`)")
            tact_rows: list[dict[str, Any]] = []
            for reg in ALL_REGIMES:
                ta = bundle.away.tactics_by_regime[reg]
                th = bundle.home.tactics_by_regime[reg]
                tact_rows.append({
                    "Escenario": SCENARIO_SHORT_AXIS[reg],
                    f"{away_abbr} %Pase": f"{ta.pass_play_prob * 100:.1f}%",
                    f"{away_abbr} Ritmo": f"{ta.seconds_per_play:.1f}s",
                    f"{home_abbr} %Pase": f"{th.pass_play_prob * 100:.1f}%",
                    f"{home_abbr} Ritmo": f"{th.seconds_per_play:.1f}s",
                })
            st.dataframe(pl.DataFrame(tact_rows).to_pandas(), hide_index=True, use_container_width=True)

    with tab_rosters:
        f_col1, f_col2 = st.columns([3, 3])
        with f_col1:
            team_filter = st.radio(
                "Filtrar Equipo",
                options=["Ambos", away_abbr, home_abbr],
                horizontal=True,
            )
        with f_col2:
            pos_filter = st.multiselect(
                "Filtrar Posicion",
                options=["QB", "RB", "WR", "TE", "FB"],
                default=["QB", "RB", "WR", "TE"],
            )

        filt_ov = overall_df.filter(pl.col("position").is_in(pos_filter))
        if team_filter != "Ambos":
            filt_ov = filt_ov.filter(pl.col("team_abbr") == team_filter)

        qbs_df = filt_ov.filter((pl.col("position") == "QB") & (pl.col("pass_att_mean") >= 1.5))
        if not qbs_df.is_empty():
            st.markdown("#### Quarterbacks (`QB`)")
            qb_table_rows: list[dict[str, Any]] = []
            for r in qbs_df.to_dicts():
                tm = str(r["team_abbr"])
                vis = home_vis if tm == home_abbr else away_vis
                qb_table_rows.append({
                    "Foto": resolve_player_photo(str(r["gsis_id"]), str(r["full_name"]), vis, headshot_lookup),
                    "Logo": vis.logo_url,
                    "Jugador": str(r["full_name"]),
                    "Equipo": tm,
                    "Att / Comp": f"{float(r['pass_att_mean']):.1f} / {float(r['pass_comp_mean']):.1f}",
                    "Piso P10 (Yds)": float(r["pass_yds_p10"]),
                    "Mediana P50 (Yds)": float(r["pass_yds_p50"]),
                    "Techo P90 (Yds)": float(r["pass_yds_p90"]),
                    "Pass TDs (Media)": float(r["pass_tds_mean"]),
                    "Rush Yds P50": float(r["rush_yds_p50"]),
                })
            st.dataframe(
                qb_table_rows,
                column_config={
                    "Foto": st.column_config.ImageColumn("Foto", width="small"),
                    "Logo": st.column_config.ImageColumn("Club", width="small"),
                    "Mediana P50 (Yds)": st.column_config.NumberColumn("Mediana P50", format="%.0f yds"),
                    "Piso P10 (Yds)": st.column_config.NumberColumn("Piso P10", format="%.0f yds"),
                    "Techo P90 (Yds)": st.column_config.NumberColumn("Techo P90", format="%.0f yds"),
                },
                hide_index=True,
                use_container_width=True,
            )

        skill_df = filt_ov.filter(pl.col("position") != "QB").sort("scrim_yds_p50", descending=True)
        if not skill_df.is_empty():
            st.markdown("#### Receptores y Corredores (`RB / WR / TE`)")
            sk_rows: list[dict[str, Any]] = []
            for r in skill_df.to_dicts():
                tm = str(r["team_abbr"])
                vis = home_vis if tm == home_abbr else away_vis
                sk_rows.append({
                    "Foto": resolve_player_photo(str(r["gsis_id"]), str(r["full_name"]), vis, headshot_lookup),
                    "Logo": vis.logo_url,
                    "Jugador": str(r["full_name"]),
                    "Equipo": tm,
                    "Pos": str(r["position"]),
                    "Tgt / Rec": f"{float(r['tgt_mean']):.1f} / {float(r['rec_mean']):.1f}",
                    "Rec P10/P50/P90": f"{float(r['rec_yds_p10']):.0f} / {float(r['rec_yds_p50']):.0f} / {float(r['rec_yds_p90']):.0f}",
                    "Carries": float(r["car_mean"]),
                    "Rush P10/P50/P90": f"{float(r['rush_yds_p10']):.0f} / {float(r['rush_yds_p50']):.0f} / {float(r['rush_yds_p90']):.0f}",
                    "Total P10/P50/P90": f"{float(r['scrim_yds_p10']):.0f} / {float(r['scrim_yds_p50']):.0f} / {float(r['scrim_yds_p90']):.0f}",
                    "Total Yds P50": float(r["scrim_yds_p50"]),
                    "Prob 1+ TD": float(r["anytime_td_pct"]),
                })
            st.dataframe(
                sk_rows,
                column_config={
                    "Foto": st.column_config.ImageColumn("Foto", width="small"),
                    "Logo": st.column_config.ImageColumn("Club", width="small"),
                    "Total Yds P50": st.column_config.NumberColumn("Total P50", format="%.0f yds"),
                    "Prob 1+ TD": st.column_config.ProgressColumn(
                        "Prob. 1+ TD",
                        format="%.1f%%",
                        min_value=0.0,
                        max_value=100.0,
                    ),
                },
                hide_index=True,
                use_container_width=True,
            )

        csv_bytes = filt_ov.write_csv().encode("utf-8")
        st.download_button(
            "⬇️ Descargar Tabla de Proyecciones (CSV)",
            data=csv_bytes,
            file_name=f"proyecciones_{sel_game_id}.csv",
            mime="text/csv",
        )

    ov_dicts = overall_df.to_dicts()
    p_selector_map = {
        f"{r['full_name']} ({r['team_abbr']} - {r['position']})": r for r in ov_dicts
    }

    with tab_player:
        chosen_lbl = st.selectbox("Selecciona un Jugador para inspeccionar sus 5 Escenarios", list(p_selector_map.keys()))
        p_info = p_selector_map[chosen_lbl]
        p_gid = str(p_info["gsis_id"])
        p_tm = str(p_info["team_abbr"])
        p_pos = str(p_info["position"])
        p_vis = home_vis if p_tm == home_abbr else away_vis
        p_scen_probs = macro.home_scenario_probs if p_tm == home_abbr else macro.away_scenario_probs
        photo_url = resolve_player_photo(p_gid, str(p_info["full_name"]), p_vis, headshot_lookup)

        default_metric_idx = 0 if p_pos == "QB" else (2 if p_pos == "RB" else 1)
        metric_options = [
            ("passing_yards", "Yardas por Pase (QB)"),
            ("receiving_yards", "Yardas por Recepcion"),
            ("scrimmage_yards", "Yardas Totales (Acarreo + Recepcion)"),
            ("rushing_yards", "Yardas por Acarreo"),
            ("receptions", "Recepciones"),
            ("carries", "Acarreos"),
        ]
        sel_m_col, sel_m_lbl = st.selectbox(
            "Metrica a Graficar",
            options=metric_options,
            index=default_metric_idx,
            format_func=lambda x: x[1],
        )

        card_c, chart_c = st.columns([3, 7])
        with card_c:
            st.markdown(
                f"<div style='border: 2px solid {p_vis.accent_color}; border-radius: 12px; padding: 16px; text-align: center;'>"
                f"<img src='{p_vis.logo_url}' width='38' style='float:right;'/>"
                f"<img src='{photo_url}' width='115' style='border-radius:50%; border:3px solid {p_vis.accent_color}; margin-bottom:8px;'/><br/>"
                f"<span style='font-size:1.2rem; font-weight:800;'>{p_info['full_name']}</span><br/>"
                f"<span style='font-size:0.95rem; color:#94A3B8;'>{p_vis.team_name} • {p_pos}</span><hr/>"
                f"<b>Mediana Global:</b> {float(p_info['pass_yds_p50'] if p_pos == 'QB' else p_info['scrim_yds_p50']):.1f} yds<br/>"
                f"<b>Prob. 1+ TD (Rush/Rec):</b> {float(p_info['anytime_td_pct']):.1f}%"
                f"</div>",
                unsafe_allow_html=True,
            )

            p_sc_rows = by_scen_df.filter(pl.col("gsis_id") == p_gid).to_dicts()
            mini_table: list[dict[str, Any]] = []
            for sr in p_sc_rows:
                reg_enum = ScoreRegime(str(sr["scenario_bucket"]))
                mini_table.append({
                    "Escenario": SCENARIO_SHORT_AXIS[reg_enum],
                    "Prob.": f"{p_scen_probs[reg_enum] * 100:.1f}%",
                    "Pass P50" if p_pos == "QB" else "Total P50": (
                        f"{float(sr['pass_yds_p50']):.0f}y ({float(sr['pass_att_mean']):.1f}a)"
                        if p_pos == "QB"
                        else f"{float(sr['scrim_yds_p50']):.0f}y ({float(sr['car_mean']):.1f}c/{float(sr['tgt_mean']):.1f}t)"
                    ),
                })
            st.dataframe(mini_table, hide_index=True, use_container_width=True)

        with chart_c:
            st.plotly_chart(
                build_player_scenario_violin(
                    ledger=sim_out.ledger,
                    gsis_id=p_gid,
                    full_name=str(p_info["full_name"]),
                    metric_col=sel_m_col,
                    metric_label=sel_m_lbl,
                    team_vis=p_vis,
                    team_scen_probs=p_scen_probs,
                ),
                use_container_width=True,
            )

        if sched_row.get("home_score") is not None:
            with st.expander("Comparar Jugador contra Box-Score Real del Partido"):
                dummy_out = ActualGameOutcome(
                    game_id=sel_game_id,
                    season=sel_season,
                    week=sel_week,
                    home_team=home_abbr,
                    away_team=away_abbr,
                    home_score=int(round(safe_float(sched_row.get("home_score")))),
                    away_score=int(round(safe_float(sched_row.get("away_score")))),
                    went_to_ot=False,
                    home_scenario_bucket=ScoreRegime.TIED,
                    away_scenario_bucket=ScoreRegime.TIED,
                )
                act_df, _ = extract_game_actual_player_stats(pbp, tables["snaps"], dummy_out)
                p_act = act_df.filter(pl.col("gsis_id") == p_gid)
                if not p_act.is_empty():
                    ar = p_act.to_dicts()[0]
                    st.write(
                        f"**Real observado:** Pase: `{ar['actual_completions']}/{ar['actual_pass_att']}` para "
                        f"`{ar['actual_passing_yards']:.0f}` yds ({ar['actual_passing_tds']} TD) | "
                        f"Recepcion: `{ar['actual_receptions']}/{ar['actual_targets']}` para `{ar['actual_receiving_yards']:.0f}` yds | "
                        f"Acarreo: `{ar['actual_carries']}` car para `{ar['actual_rushing_yards']:.0f}` yds."
                    )

    with tab_compare:
        comp_mode = st.radio(
            "Modo de Comparacion",
            options=[
                "⚔️ Jugador A vs. Jugador B (Cara a Cara)",
                "🩺 Impacto de Bajas / Playoffs (Plantilla Sana vs. Escenario Modificado)",
            ],
            horizontal=True,
        )

        led_aug = sim_out.ledger.with_columns(
            (pl.col("receiving_yards") + pl.col("rushing_yards")).alias("scrimmage_yards")
        )

        if comp_mode.startswith("⚔️"):
            all_p_labels = list(p_selector_map.keys())
            idx_b = min(1, len(all_p_labels) - 1)
            ca, cb, cm = st.columns([4, 4, 4])
            with ca:
                lbl_a = st.selectbox("Jugador A", all_p_labels, index=0)
            with cb:
                lbl_b = st.selectbox("Jugador B", all_p_labels, index=idx_b)
            with cm:
                h2h_col, h2h_lbl = st.selectbox(
                    "Metrica Comparativa",
                    options=[
                        ("scrimmage_yards", "Yardas Totales (Rush + Rec)"),
                        ("receiving_yards", "Yardas por Recepcion"),
                        ("rushing_yards", "Yardas por Acarreo"),
                        ("passing_yards", "Yardas por Pase (QB)"),
                        ("receptions", "Recepciones"),
                    ],
                    format_func=lambda x: x[1],
                )

            pa = p_selector_map[lbl_a]
            pb = p_selector_map[lbl_b]
            vis_a = home_vis if str(pa["team_abbr"]) == home_abbr else away_vis
            vis_b = home_vis if str(pb["team_abbr"]) == home_abbr else away_vis

            arr_a = led_aug.filter(pl.col("gsis_id") == str(pa["gsis_id"]))[h2h_col].to_numpy().astype(np.float64)
            arr_b = led_aug.filter(pl.col("gsis_id") == str(pb["gsis_id"]))[h2h_col].to_numpy().astype(np.float64)

            min_len = min(int(arr_a.shape[0]), int(arr_b.shape[0]))
            prob_a_wins = float(np.mean(arr_a[:min_len] > arr_b[:min_len])) * 100.0 if min_len > 0 else 50.0

            ha1, ha_mid, ha2 = st.columns([4, 2, 4])
            with ha1:
                ph_a = resolve_player_photo(str(pa["gsis_id"]), str(pa["full_name"]), vis_a, headshot_lookup)
                st.markdown(
                    f"<div style='text-align:center; padding:10px; border:2px solid {vis_a.accent_color}; border-radius:10px;'>"
                    f"<img src='{ph_a}' width='85' style='border-radius:50%;'/><br/>"
                    f"<b>{pa['full_name']}</b> ({pa['team_abbr']} - {pa['position']})<br/>"
                    f"P10 / P50 / P90: <b>{np.quantile(arr_a, 0.10):.0f} / {np.quantile(arr_a, 0.50):.0f} / {np.quantile(arr_a, 0.90):.0f}</b>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            with ha_mid:
                st.metric(
                    f"P({str(pa['full_name']).split()[-1]} > {str(pb['full_name']).split()[-1]})",
                    f"{prob_a_wins:.1f}%",
                )
            with ha2:
                ph_b = resolve_player_photo(str(pb["gsis_id"]), str(pb["full_name"]), vis_b, headshot_lookup)
                st.markdown(
                    f"<div style='text-align:center; padding:10px; border:2px solid {vis_b.accent_color}; border-radius:10px;'>"
                    f"<img src='{ph_b}' width='85' style='border-radius:50%;'/><br/>"
                    f"<b>{pb['full_name']}</b> ({pb['team_abbr']} - {pb['position']})<br/>"
                    f"P10 / P50 / P90: <b>{np.quantile(arr_b, 0.10):.0f} / {np.quantile(arr_b, 0.50):.0f} / {np.quantile(arr_b, 0.90):.0f}</b>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            st.plotly_chart(
                build_head_to_head_distribution_chart(
                    samples_a=arr_a,
                    label_a=f"{pa['full_name']} ({pa['team_abbr']})",
                    color_a=vis_a.accent_color,
                    samples_b=arr_b,
                    label_b=f"{pb['full_name']} ({pb['team_abbr']})",
                    color_b=vis_b.accent_color,
                    metric_label=h2h_lbl,
                ),
                use_container_width=True,
            )
        else:
            if not user_overrides:
                st.info(
                    "👈 Marca al menos un jugador como **BAJA (OUT)**, **Descanso Q2** o **Tocado** en el panel "
                    "izquierdo para ver automaticamente que companeros absorben su volumen y como cambian sus curvas."
                )
            else:
                _, base_sim = _run_simulation_pipeline(
                    tables=tables,
                    weekly_ctx=weekly_ctx,
                    game_id=sel_game_id,
                    as_of_s=as_of_s,
                    as_of_w=as_of_w,
                    overrides={},
                    n_sims=n_sims,
                )
                base_ov = summarize_players_overall(base_sim.ledger)
                diff_df = (
                    overall_df.select(["gsis_id", "full_name", "team_abbr", "position", "tgt_mean", "car_mean", "scrim_yds_p50", "anytime_td_pct"])
                    .join(
                        base_ov.select([
                            "gsis_id",
                            pl.col("tgt_mean").alias("base_tgt"),
                            pl.col("car_mean").alias("base_car"),
                            pl.col("scrim_yds_p50").alias("base_yds"),
                            pl.col("anytime_td_pct").alias("base_td"),
                        ]),
                        on="gsis_id",
                        how="inner",
                    )
                    .filter(pl.col("position") != "QB")
                    .with_columns([
                        (pl.col("tgt_mean") - pl.col("base_tgt")).round(1).alias("Delta Targets"),
                        (pl.col("car_mean") - pl.col("base_car")).round(1).alias("Delta Carries"),
                        (pl.col("scrim_yds_p50") - pl.col("base_yds")).round(1).alias("Delta Yds P50"),
                        (pl.col("anytime_td_pct") - pl.col("base_td")).round(1).alias("Delta %TD"),
                    ])
                    .sort("Delta Yds P50", descending=True)
                )
                st.markdown("#### Mayor Beneficio / Impacto por Redistribucion de Oportunidad")
                st.dataframe(diff_df.to_pandas(), hide_index=True, use_container_width=True)

    with tab_audit:
        _render_walk_forward_audit_tab()


if __name__ == "__main__":
    main()
"""


TEST_ITER3A_PY = """
from __future__ import annotations

import polars as pl

from contracts.regimes import ScoreRegime
from models.bundle_builder import build_game_parameter_bundle
from scenarios.aggregator import summarize_players_overall
from simulator.monte_carlo import run_monte_carlo_simulation
from ui.visual_assets import build_team_visual_catalog, relative_luminance


def test_dark_mode_accent_guarantees_high_contrast_for_dark_jerseys() -> None:
    cat = build_team_visual_catalog()
    for abbr in ("HOU", "PHI", "CHI", "BAL", "NE", "LV", "NYJ", "SEA"):
        vis = cat[abbr]
        assert relative_luminance(vis.accent_color) >= 0.11


def test_positional_funnel_role_breakout_and_exact_scrimmage_quantiles() -> None:
    schedules = pl.DataFrame({
        "game_id": ["2026_16_HOU_PHI"],
        "season": [2026],
        "week": [16],
        "home_team": ["PHI"],
        "away_team": ["HOU"],
        "home_qb_id": ["00-PHIQB"],
        "away_qb_id": ["00-HOUQB"],
        "roof": ["outdoors"],
        "wind": [5.0],
        "temp": [46.0],
        "spread_line": [-3.5],
        "total_line": [45.0],
    })

    rosters = pl.DataFrame({
        "season": [2026] * 10,
        "week": [15] * 10,
        "team": ["HOU", "HOU", "HOU", "HOU", "HOU", "PHI", "PHI", "PHI", "PHI", "PHI"],
        "gsis_id": [
            "00-HOUQB", "00-HOURB", "00-HOUWR_OLD", "00-HOUWR_NEW", "00-HOUTE",
            "00-PHIQB", "00-PHIRB", "00-PHIWR1", "00-PHIWR2", "00-PHITE",
        ],
        "full_name": [
            "HOU QB", "HOU Dual RB", "HOU Early WR", "HOU Breakout WR", "HOU TE",
            "PHI QB", "PHI RB", "PHI WR1", "PHI WR2", "PHI TE",
        ],
        "position": ["QB", "RB", "WR", "WR", "TE", "QB", "RB", "WR", "WR", "TE"],
        "status": ["ACT"] * 10,
    })

    rows: list[dict[str, object]] = []
    pid = 1
    for wk in (6, 7, 8, 9, 10, 11, 13, 14, 15):
        hou_wr = "00-HOUWR_NEW" if wk >= 13 else "00-HOUWR_OLD"
        air_y = 16.0 if wk >= 13 else 5.0
        for tm, opp, qb, rb, wr, te in [
            ("HOU", "PHI", "00-HOUQB", "00-HOURB", hou_wr, "00-HOUTE"),
            ("PHI", "HOU", "00-PHIQB", "00-PHIRB", "00-PHIWR1", "00-PHITE"),
        ]:
            for i in range(34):
                is_pass = i < 22
                is_comp = is_pass and (i % 3 != 0)
                rows.append({
                    "game_id": f"2026_{wk:02d}_{tm}",
                    "play_id": pid,
                    "drive": 1 + (i // 8),
                    "qtr": 2,
                    "down": 1 + (i % 3),
                    "ydstogo": 8,
                    "season": 2026,
                    "week": wk,
                    "posteam": tm,
                    "defteam": opp,
                    "play_type": "pass" if is_pass else "run",
                    "qb_dropback": 1 if is_pass else 0,
                    "sack": 0,
                    "qb_scramble": 0,
                    "qb_kneel": 0,
                    "qb_spike": 0,
                    "two_point_attempt": 0,
                    "complete_pass": 1 if is_comp else 0,
                    "air_yards": air_y if is_pass else None,
                    "yards_after_catch": 4.0 if is_comp else None,
                    "yards_gained": (14.5 if is_comp else 0.0) if is_pass else 4.5,
                    "pass_touchdown": 0,
                    "rush_touchdown": 0,
                    "score_differential": 0,
                    "roof": "outdoors",
                    "wind": 4.0,
                    "temp": 52.0,
                    "yardline_100": 55,
                    "game_seconds_remaining": 2400.0 - float(i) * 25.0,
                    "passer_player_id": qb if is_pass else None,
                    "receiver_player_id": (wr if i % 4 != 0 else rb) if is_pass else None,
                    "rusher_player_id": rb if not is_pass else None,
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

    hou_map = {p.gsis_id: p for p in bundle.away.players}
    assert (
        hou_map["00-HOUWR_NEW"].target_share_by_regime[ScoreRegime.TIED]
        > hou_map["00-HOUWR_OLD"].target_share_by_regime[ScoreRegime.TIED]
    )
    assert (
        hou_map["00-HOUWR_NEW"].efficiency_by_regime[ScoreRegime.TIED].yards_per_catch_shape
        < hou_map["00-HOUWR_OLD"].efficiency_by_regime[ScoreRegime.TIED].yards_per_catch_shape
    )

    sim_out = run_monte_carlo_simulation(bundle, n_sims=800, seed=42)
    ov = summarize_players_overall(sim_out.ledger)
    rb_row = ov.filter(pl.col("gsis_id") == "00-HOURB").to_dicts()[0]
    assert float(rb_row["scrim_yds_p10"]) >= float(rb_row["rec_yds_p10"]) + float(rb_row["rush_yds_p10"]) - 0.2
    assert float(rb_row["scrim_yds_p90"]) <= float(rb_row["rec_yds_p90"]) + float(rb_row["rush_yds_p90"]) + 0.2
"""


FILES_TO_WRITE: dict[str, str] = {
    "src/features/point_in_time.py": POINT_IN_TIME_V3A,
    "src/models/lgbm_models.py": LGBM_MODELS_V3A,
    "src/models/m4_defense_context.py": M4_DEFENSE_V3A,
    "src/models/m2_usage_shares.py": M2_USAGE_SHARES_V3A,
    "src/models/m3_efficiency.py": M3_EFFICIENCY_V3A,
    "src/models/bundle_builder.py": BUNDLE_BUILDER_V3A,
    "src/scenarios/aggregator.py": SCENARIO_AGGREGATOR_V3A,
    "src/ui/visual_assets.py": UI_VISUAL_ASSETS_V3A,
    "src/ui/charts.py": UI_CHARTS_V3A,
    "app_dashboard.py": APP_DASHBOARD_V3A,
    "tests/test_iter3a_upgrades.py": TEST_ITER3A_PY,
}


def _patch_monte_carlo_rush_and_rec_calibration(mc_path: Path) -> None:
    if not mc_path.exists():
        return
    txt = mc_path.read_text(encoding="utf-8")
    txt = txt.replace("raw_rec_yds = np.random.gamma(ypc_shape, theta) - 0.15", "raw_rec_yds = np.random.gamma(ypc_shape, theta)")
    txt = txt.replace("rd_val = np.random.normal(1.0, 0.125)", "rd_val = np.random.normal(1.0, 0.145)")
    txt = txt.replace("rush_day_mult[t] = min(1.38, max(0.68, rd_val))", "rush_day_mult[t] = min(1.44, max(0.64, rd_val))")
    txt = txt.replace("pc_val = np.random.normal(1.0, 0.18)", "pc_val = np.random.normal(1.0, 0.22)")
    txt = txt.replace(
        "raw_rush = np.random.normal(ypr_mean * 0.82, max(1.4, ypr_sd * 0.76))",
        "raw_rush = np.random.normal(ypr_mean * 0.855, max(1.4, ypr_sd * 0.78))",
    )
    mc_path.write_text(txt, encoding="utf-8")
    print("  [CALIBRADO]   src/simulator/monte_carlo.py (mezcla sin sesgo en acarreos y recepciones)")


def main() -> None:
    root = detect_project_root()
    for rel_path, content in FILES_TO_WRITE.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        clean_text = textwrap.dedent(content).lstrip("\n")
        target.write_text(clean_text, encoding="utf-8")
        print(f"  [ACTUALIZADO] {target.relative_to(root)}")

    _patch_monte_carlo_rush_and_rec_calibration(root / "src" / "simulator" / "monte_carlo.py")
    print(f"\n[EXITO] Iteracion 3A instalada correctamente (src/contracts/ intacto) en: {root}")


if __name__ == "__main__":
    main()