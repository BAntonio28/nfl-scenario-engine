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
    # Cache semanal O(1) de estadisticas individuales para M3 (evita 528 escaneos completos en backtest)
    rec_stats_by_player: dict[str, dict[str, Any]] = field(default_factory=dict)
    qb_stats_by_player: dict[str, dict[str, Any]] = field(default_factory=dict)
    rush_stats_by_player: dict[str, dict[str, Any]] = field(default_factory=dict)
    team_hist_qb_pass_agg: dict[str, dict[str, Any]] = field(default_factory=dict)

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


def _precompute_m3_player_caches(
    ready_aug: pl.DataFrame,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    has_air = "air_yards" in ready_aug.columns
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
        if has_air
        else [
            pl.lit(0.0).alias("w_air_yds"),
            pl.lit(0.0).alias("w_air_den"),
        ]
    )

    tgt_sub = ready_aug.filter(pl.col("ind_targeted_pass") > 0.0)

    rec_rows = (
        tgt_sub
        .filter(pl.col("clean_receiver_id").is_not_null())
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
        .to_dicts()
    )
    rec_cache: dict[str, dict[str, Any]] = {str(r["clean_receiver_id"]): r for r in rec_rows}

    pass_yds_col = (
        pl.col("passing_yards").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(pl.col("clean_rec_yards"))
        if "passing_yards" in ready_aug.columns
        else pl.col("clean_rec_yards")
    )

    qb_cache: dict[str, dict[str, Any]] = {}
    if "clean_passer_id" in tgt_sub.columns:
        qb_rows = (
            tgt_sub
            .filter(pl.col("clean_passer_id").is_not_null())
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
            .to_dicts()
        )
        qb_cache = {str(r["clean_passer_id"]): r for r in qb_rows}

    tm_qb_rows = (
        tgt_sub
        .group_by("posteam_norm")
        .agg([
            pl.col("recency_weight").sum().alias("wt"),
            (pl.col("recency_weight") * pl.col("ind_complete")).sum().alias("wc"),
            (pl.col("recency_weight") * pl.col("ind_complete") * pass_yds_col).sum().alias("wy"),
            (pl.col("recency_weight") * pl.col("is_redzone").cast(pl.Float64)).sum().alias("wrz"),
            (
                pl.col("recency_weight")
                * pl.col("is_redzone").cast(pl.Float64)
                * pl.col("ind_pass_td")
            ).sum().alias("wtd"),
        ])
        .to_dicts()
    )
    tm_qb_cache: dict[str, dict[str, Any]] = {str(r["posteam_norm"]): r for r in tm_qb_rows}

    rush_rows = (
        ready_aug
        .filter((pl.col("ind_designed_carry") > 0.0) & pl.col("clean_rusher_id").is_not_null())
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
        .to_dicts()
    )
    rush_cache: dict[str, dict[str, Any]] = {str(r["clean_rusher_id"]): r for r in rush_rows}
    return rec_cache, qb_cache, rush_cache, tm_qb_cache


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
    rec_cache, qb_cache, rush_cache, tm_qb_cache = _precompute_m3_player_caches(ready)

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
            rec_stats_by_player=rec_cache,
            qb_stats_by_player=qb_cache,
            rush_stats_by_player=rush_cache,
            team_hist_qb_pass_agg=tm_qb_cache,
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
        rec_stats_by_player=rec_cache,
        qb_stats_by_player=qb_cache,
        rush_stats_by_player=rush_cache,
        team_hist_qb_pass_agg=tm_qb_cache,
    )
