# Archivo: actualizar_fase_1b.py
"""
Instalador automatico de la Fase 1B:
- Refuerzo anti-NaN en Capa 1 (src/features/point_in_time.py)
- Capa 2 completa (src/models/: common, M1, M2, M3, M4 y bundle_builder)
- Pruebas automaticas de Capa 2 (tests/test_layer2_models.py)
- Diagnostico real con datos NFL 2025-2026 (diagnosticar_partido_real.py)
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

if sys.version_info < (3, 10):
    raise SystemExit(
        f"ERROR: Se requiere Python 3.10 o superior. Detectado: {sys.version.split()[0]}"
    )


def detect_project_root() -> Path:
    cwd = Path.cwd()
    if (cwd / "pyproject.toml").exists() and (cwd / "src" / "contracts").exists():
        return cwd
    if (cwd / "nfl_scenario_engine" / "pyproject.toml").exists():
        return cwd / "nfl_scenario_engine"
    raise SystemExit(
        "ERROR: Ejecuta este script dentro de la carpeta 'nfl_scenario_engine' "
        "(o en la carpeta padre que contiene 'nfl_scenario_engine')."
    )


POINT_IN_TIME_PY = """
from __future__ import annotations

import math
from typing import Any
import polars as pl
from contracts.bundle import GameContextMeta
from contracts.regimes import polars_regime_expr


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
    decay_lambda = math.log(2.0) / half_life_weeks
    as_of_abs_week = as_of_season * 18 + as_of_week

    wind_clean = (
        pl.col("wind")
        .cast(pl.Float64, strict=False)
        .fill_nan(0.0)
        .fill_null(0.0)
    )
    roof_clean = (
        pl.col("roof")
        .cast(pl.String, strict=False)
        .fill_null("outdoors")
        .str.to_lowercase()
    )

    return (
        pbp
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
            (
                pl.col("yardline_100")
                .cast(pl.Float64, strict=False)
                .fill_nan(50.0)
                .fill_null(50.0)
                <= 20.0
            ).alias("is_redzone"),
            (
                (-(decay_lambda) * (as_of_abs_week - (pl.col("season") * 18 + pl.col("week"))))
                .exp()
                .alias("recency_weight")
            ),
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


MODELS_COMMON_PY = """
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
"""


M4_DEFENSE_CONTEXT_PY = """
from __future__ import annotations

from pydantic import BaseModel, ConfigDict
import polars as pl

from contracts.bundle import GameContextMeta
from models.common import clamp, ensure_pbp_indicators, normalize_team_abbr, safe_float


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
) -> DefensiveContextModifiers:
    df = ensure_pbp_indicators(pbp_pit)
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
    )
"""


M1_PACE_TACTICS_PY = """
from __future__ import annotations

import math
from typing import Any
import polars as pl

from contracts.bundle import RegimeTacticalProfile
from contracts.regimes import ALL_REGIMES, ScoreRegime
from models.common import (
    clamp,
    ensure_pbp_indicators,
    hierarchical_mean_shrinkage,
    hierarchical_prob_shrinkage,
    normalize_team_abbr,
    safe_float,
)
from models.m4_defense_context import DefensiveContextModifiers

DEFAULT_PACE_BY_REGIME: dict[ScoreRegime, float] = {
    ScoreRegime.BLOWOUT_WIN: 30.8,
    ScoreRegime.CLOSE_WIN: 28.2,
    ScoreRegime.TIED: 26.8,
    ScoreRegime.CLOSE_LOSS: 24.8,
    ScoreRegime.BLOWOUT_LOSS: 23.2,
}

DEFAULT_PASS_PROB_BY_REGIME: dict[ScoreRegime, float] = {
    ScoreRegime.BLOWOUT_WIN: 0.44,
    ScoreRegime.CLOSE_WIN: 0.54,
    ScoreRegime.TIED: 0.57,
    ScoreRegime.CLOSE_LOSS: 0.64,
    ScoreRegime.BLOWOUT_LOSS: 0.73,
}


def _attach_pace_column(df: pl.DataFrame) -> pl.DataFrame:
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
            pl.when((pl.col("raw_dt") >= 8.0) & (pl.col("raw_dt") <= 45.0))
            .then(pl.col("raw_dt"))
            .otherwise(pl.lit(None).cast(pl.Float64))
            .alias("valid_pace_sec")
        )
    return df.with_columns(pl.lit(None).cast(pl.Float64).alias("valid_pace_sec"))


def estimate_team_tactics(
    pbp_pit: pl.DataFrame,
    team_abbr: str,
    def_mods: DefensiveContextModifiers,
    prior_plays_regime: float = 45.0,
) -> dict[ScoreRegime, RegimeTacticalProfile]:
    df = _attach_pace_column(ensure_pbp_indicators(pbp_pit))
    team = normalize_team_abbr(team_abbr)

    agg_exprs = [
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

    lg_all = df.select(agg_exprs).to_dicts()[0]
    lg_by_reg: dict[str, dict[str, Any]] = {
        str(r["score_regime"]): r
        for r in df.group_by("score_regime").agg(agg_exprs).to_dicts()
    }

    tm_df = df.filter(pl.col("posteam_norm") == team)
    tm_all = tm_df.select(agg_exprs).to_dicts()[0] if not tm_df.is_empty() else {k: 0.0 for k in lg_all}
    tm_by_reg: dict[str, dict[str, Any]] = (
        {
            str(r["score_regime"]): r
            for r in tm_df.group_by("score_regime").agg(agg_exprs).to_dicts()
        }
        if not tm_df.is_empty()
        else {}
    )

    lg_all_plays = max(1.0, safe_float(lg_all["w_plays"]))
    lg_all_db = max(1.0, safe_float(lg_all["w_db"]))
    lg_pass_all = clamp(safe_float(lg_all["w_db"]) / lg_all_plays, 0.30, 0.80)
    lg_sack_all = clamp(safe_float(lg_all["w_sack"]) / lg_all_db, 0.02, 0.18)
    lg_scr_all = clamp(safe_float(lg_all["w_scr"]) / lg_all_db, 0.01, 0.18)
    lg_pace_all = (
        safe_float(lg_all["w_pace_sum"]) / safe_float(lg_all["w_pace_den"])
        if safe_float(lg_all["w_pace_den"]) > 5.0
        else 27.0
    )

    tm_w_plays = safe_float(tm_all["w_plays"])
    tm_w_db = safe_float(tm_all["w_db"])
    tm_pass_all = (safe_float(tm_all["w_db"]) + 60.0 * lg_pass_all) / (tm_w_plays + 60.0)
    tm_sack_all = (safe_float(tm_all["w_sack"]) + 45.0 * lg_sack_all) / (tm_w_db + 45.0)
    tm_scr_all = (safe_float(tm_all["w_scr"]) + 45.0 * lg_scr_all) / (tm_w_db + 45.0)
    tm_pace_den = safe_float(tm_all["w_pace_den"])
    tm_pace_all = (safe_float(tm_all["w_pace_sum"]) + 50.0 * lg_pace_all) / (tm_pace_den + 50.0)

    funnel_logit = clamp(
        0.25 * math.log(max(0.5, def_mods.def_yards_per_catch_mult) / max(0.5, def_mods.def_yards_per_carry_mult)),
        -0.12,
        0.12,
    )
    total_pass_shift = def_mods.wind_pass_logit_shift + funnel_logit
    sack_logit_shift = math.log(max(0.5, def_mods.def_sack_mult))

    profiles: dict[ScoreRegime, RegimeTacticalProfile] = {}
    for regime in ALL_REGIMES:
        lg_r = lg_by_reg.get(regime.value, {})
        tm_r = tm_by_reg.get(regime.value, {})

        lg_r_plays = safe_float(lg_r.get("w_plays"), 0.0)
        lg_r_pass = (
            clamp(safe_float(lg_r.get("w_db")) / lg_r_plays, 0.25, 0.85)
            if lg_r_plays >= 20.0
            else DEFAULT_PASS_PROB_BY_REGIME[regime]
        )
        lg_r_db = safe_float(lg_r.get("w_db"), 0.0)
        lg_r_sack = (
            clamp(safe_float(lg_r.get("w_sack")) / lg_r_db, 0.02, 0.20)
            if lg_r_db >= 20.0
            else lg_sack_all
        )
        lg_r_scr = (
            clamp(safe_float(lg_r.get("w_scr")) / lg_r_db, 0.01, 0.20)
            if lg_r_db >= 20.0
            else lg_scr_all
        )
        lg_r_pace_den = safe_float(lg_r.get("w_pace_den"), 0.0)
        lg_r_pace = (
            safe_float(lg_r.get("w_pace_sum")) / lg_r_pace_den
            if lg_r_pace_den >= 20.0
            else DEFAULT_PACE_BY_REGIME[regime]
        )

        pass_prob = hierarchical_prob_shrinkage(
            obs_success_w=safe_float(tm_r.get("w_db"), 0.0),
            obs_total_w=safe_float(tm_r.get("w_plays"), 0.0),
            entity_all_prob=tm_pass_all,
            league_all_prob=lg_pass_all,
            league_regime_prob=lg_r_pass,
            prior_strength=prior_plays_regime,
            logit_shift=total_pass_shift,
        )

        sack_prob = hierarchical_prob_shrinkage(
            obs_success_w=safe_float(tm_r.get("w_sack"), 0.0),
            obs_total_w=safe_float(tm_r.get("w_db"), 0.0),
            entity_all_prob=tm_sack_all,
            league_all_prob=lg_sack_all,
            league_regime_prob=lg_r_sack,
            prior_strength=35.0,
            logit_shift=sack_logit_shift,
        )

        scr_prob = hierarchical_prob_shrinkage(
            obs_success_w=safe_float(tm_r.get("w_scr"), 0.0),
            obs_total_w=safe_float(tm_r.get("w_db"), 0.0),
            entity_all_prob=tm_scr_all,
            league_all_prob=lg_scr_all,
            league_regime_prob=lg_r_scr,
            prior_strength=35.0,
        )

        if sack_prob + scr_prob > 0.45:
            scale = 0.45 / (sack_prob + scr_prob)
            sack_prob *= scale
            scr_prob *= scale

        sec_per_play = clamp(
            hierarchical_mean_shrinkage(
                obs_sum_w=safe_float(tm_r.get("w_pace_sum"), 0.0),
                obs_total_w=safe_float(tm_r.get("w_pace_den"), 0.0),
                entity_all_mean=tm_pace_all,
                league_all_mean=lg_pace_all,
                league_regime_mean=lg_r_pace,
                prior_strength=30.0,
            ),
            15.0,
            40.0,
        )

        profiles[regime] = RegimeTacticalProfile(
            seconds_per_play=round(sec_per_play, 3),
            pass_play_prob=round(clamp(pass_prob, 0.15, 0.90), 5),
            sack_rate_given_dropback=round(clamp(sack_prob, 0.01, 0.25), 5),
            qb_scramble_rate_given_dropback=round(clamp(scr_prob, 0.005, 0.22), 5),
        )

    return profiles
"""


M2_USAGE_SHARES_PY = """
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

BASE_TARGET_ROLE_FLOOR: dict[str, float] = {
    "WR": 0.030,
    "TE": 0.025,
    "RB": 0.018,
    "FB": 0.006,
    "QB": 0.0005,
}

BASE_CARRY_ROLE_FLOOR: dict[str, float] = {
    "RB": 0.045,
    "QB": 0.018,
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


def _discover_skill_roster(
    pbp_df: pl.DataFrame,
    rosters_weekly: pl.DataFrame,
    snap_counts: pl.DataFrame | None,
    team: str,
    as_of_season: int,
    as_of_week: int,
    overrides: dict[str, AvailabilityOverride],
) -> list[dict[str, Any]]:
    snap_map: dict[str, float] = {}
    if snap_counts is not None and not snap_counts.is_empty() and "gsis_id" in snap_counts.columns:
        sc_cols = set(snap_counts.columns)
        if {"season", "week", "offense_pct"}.issubset(sc_cols):
            sc_pit = (
                snap_counts
                .filter(
                    (pl.col("season") < as_of_season)
                    | ((pl.col("season") == as_of_season) & (pl.col("week") <= as_of_week))
                )
                .filter(pl.col("gsis_id").is_not_null() & (pl.col("gsis_id") != ""))
            )
            if "team" in sc_cols:
                sc_pit = sc_pit.with_columns(polars_norm_team_expr("team").alias("team_norm")).filter(
                    pl.col("team_norm") == team
                )
            if not sc_pit.is_empty():
                sc_agg = (
                    sc_pit
                    .sort(["season", "week"], descending=[True, True])
                    .group_by("gsis_id")
                    .agg(pl.col("offense_pct").cast(pl.Float64, strict=False).head(4).mean().alias("avg_snap"))
                )
                for r in sc_agg.to_dicts():
                    raw_s = safe_float(r["avg_snap"], 0.15)
                    norm_s = raw_s / 100.0 if raw_s > 1.0 else raw_s
                    snap_map[str(r["gsis_id"])] = max(0.0, min(1.0, norm_s))

    tm_pbp = pbp_df.filter(pl.col("posteam_norm") == team)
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

        if "passer_player_id" in tm_pbp.columns:
            qb_sub = (
                tm_pbp
                .filter(pl.col("passer_player_id").is_not_null())
                .group_by("passer_player_id")
                .agg((pl.col("recency_weight") * pl.col("ind_dropback")).sum().alias("w_db"))
            )
            for r in qb_sub.to_dicts():
                pid = str(r["passer_player_id"])
                opp_score[pid] = opp_score.get(pid, 0.0) + safe_float(r["w_db"])

    candidates: list[dict[str, Any]] = []
    if not rosters_weekly.is_empty() and {"season", "week", "team", "gsis_id", "position"}.issubset(
        set(rosters_weekly.columns)
    ):
        rw_pit = (
            rosters_weekly
            .filter(
                (pl.col("season") < as_of_season)
                | ((pl.col("season") == as_of_season) & (pl.col("week") <= as_of_week))
            )
            .with_columns(polars_norm_team_expr("team").alias("team_norm"))
            .filter(
                (pl.col("team_norm") == team)
                & pl.col("gsis_id").is_not_null()
                & (pl.col("gsis_id").cast(pl.String).str.len_chars() >= 4)
            )
        )
        if not rw_pit.is_empty():
            latest_pair = (
                rw_pit.select(["season", "week"])
                .sort(["season", "week"], descending=[True, True])
                .head(1)
                .to_dicts()[0]
            )
            rw_latest = (
                rw_pit
                .filter(
                    (pl.col("season") == int(latest_pair["season"]))
                    & (pl.col("week") == int(latest_pair["week"]))
                )
                .unique(subset=["gsis_id"], keep="first")
            )
            for r in rw_latest.to_dicts():
                gid = str(r["gsis_id"])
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
                candidates.append({
                    "gsis_id": gid,
                    "full_name": fname,
                    "position": pos,
                    "override": ov if ov is not None else AvailabilityOverride(is_active=active_flag),
                    "snap_fraction": snap_map.get(gid, 0.15),
                    "rank_score": opp_score.get(gid, 0.0) + 5.0 * snap_map.get(gid, 0.05),
                })

    if not candidates and not tm_pbp.is_empty():
        seen_ids: dict[str, tuple[str, str]] = {}
        for id_c, name_c, default_pos in [
            ("passer_player_id", "passer_player_name", "QB"),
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
            candidates.append({
                "gsis_id": gid,
                "full_name": fname,
                "position": pos,
                "override": ov,
                "snap_fraction": snap_map.get(gid, 0.25),
                "rank_score": opp_score.get(gid, 1.0),
            })

    selected: list[dict[str, Any]] = []
    by_pos: dict[str, list[dict[str, Any]]] = {p: [] for p in SKILL_POSITIONS}
    for c in candidates:
        by_pos[str(c["position"])].append(c)

    for pos, group in by_pos.items():
        group_sorted = sorted(group, key=lambda x: float(x["rank_score"]), reverse=True)
        quota = POSITION_QUOTAS.get(pos, 2)
        active_kept = 0
        for item in group_sorted:
            gid = str(item["gsis_id"])
            is_act = bool(item["override"].is_active)
            if gid in overrides or (is_act and active_kept < quota):
                selected.append(item)
                if is_act:
                    active_kept += 1

    return selected


def _redistribute_with_positional_priority(
    raw_props: dict[str, float],
    players_by_id: dict[str, dict[str, Any]],
    within_pos_retention: float = 0.75,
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
        same_pos_active = [
            gid for gid in active_ids if str(players_by_id[gid]["position"]) == pos
        ]
        if same_pos_active:
            pos_mass = vac_mass * within_pos_retention
            global_pool += vac_mass * (1.0 - within_pos_retention)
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
    dirichlet_prior_strength: float = 22.0,
) -> list[RosterPlayerUsage]:
    df = ensure_pbp_indicators(pbp_pit)
    team = normalize_team_abbr(team_abbr)
    ov_map = overrides or {}

    roster_items = _discover_skill_roster(
        pbp_df=df,
        rosters_weekly=rosters_weekly,
        snap_counts=snap_counts,
        team=team,
        as_of_season=as_of_season,
        as_of_week=as_of_week,
        overrides=ov_map,
    )
    if not roster_items:
        raise ValueError(f"No se encontraron jugadores ofensivos elegibles para {team}.")

    players_by_id = {str(item["gsis_id"]): item for item in roster_items}
    tracked_ids = list(players_by_id.keys())
    tm_df = df.filter(pl.col("posteam_norm") == team)

    tgt_all: dict[str, float] = {gid: 0.0 for gid in tracked_ids}
    car_all: dict[str, float] = {gid: 0.0 for gid in tracked_ids}
    tgt_reg: dict[ScoreRegime, dict[str, float]] = {r: {gid: 0.0 for gid in tracked_ids} for r in ALL_REGIMES}
    car_reg: dict[ScoreRegime, dict[str, float]] = {r: {gid: 0.0 for gid in tracked_ids} for r in ALL_REGIMES}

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

    raw_base_tgt: dict[str, float] = {}
    raw_base_car: dict[str, float] = {}
    for gid, meta in players_by_id.items():
        pos = str(meta["position"])
        snap_f = max(0.05, float(meta["snap_fraction"]))
        raw_base_tgt[gid] = tgt_all[gid] + 6.0 * BASE_TARGET_ROLE_FLOOR.get(pos, 0.005) * (0.5 + snap_f)
        raw_base_car[gid] = car_all[gid] + 6.0 * BASE_CARRY_ROLE_FLOOR.get(pos, 0.002) * (0.5 + snap_f)

    base_tgt_share = normalize_simplex(raw_base_tgt)
    base_car_share = normalize_simplex(raw_base_car)

    final_tgt_by_reg: dict[ScoreRegime, dict[str, float]] = {}
    final_car_by_reg: dict[ScoreRegime, dict[str, float]] = {}

    for regime in ALL_REGIMES:
        reg_tgt_props: dict[str, float] = {}
        reg_car_props: dict[str, float] = {}
        for gid, meta in players_by_id.items():
            pos = str(meta["position"])
            t_tilt = POS_TARGET_REGIME_TILT.get(pos, {}).get(regime, 1.0)
            c_tilt = POS_CARRY_REGIME_TILT.get(pos, {}).get(regime, 1.0)
            reg_tgt_props[gid] = tgt_reg[regime][gid] + dirichlet_prior_strength * (base_tgt_share[gid] * t_tilt)
            reg_car_props[gid] = car_reg[regime][gid] + dirichlet_prior_strength * (base_car_share[gid] * c_tilt)

        final_tgt_by_reg[regime] = _redistribute_with_positional_priority(reg_tgt_props, players_by_id)
        final_car_by_reg[regime] = _redistribute_with_positional_priority(reg_car_props, players_by_id)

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


M3_EFFICIENCY_PY = """
from __future__ import annotations

import math
from typing import Any
import polars as pl

from contracts.bundle import AvailabilityOverride, PlayerEfficiencyProfile
from contracts.regimes import ALL_REGIMES, ScoreRegime
from models.common import clamp, ensure_pbp_indicators, safe_float
from models.m2_usage_shares import RosterPlayerUsage
from models.m4_defense_context import DefensiveContextModifiers

POS_DEFAULT_PRIORS: dict[str, dict[str, float]] = {
    "WR": {"catch": 0.62, "ypc_pass": 12.6, "shape": 1.65, "ypc_rush": 5.2, "rush_sd": 4.5, "rz_ptd": 0.21, "rz_rtd": 0.14},
    "TE": {"catch": 0.68, "ypc_pass": 10.4, "shape": 2.10, "ypc_rush": 3.5, "rush_sd": 2.2, "rz_ptd": 0.24, "rz_rtd": 0.18},
    "RB": {"catch": 0.76, "ypc_pass": 7.6, "shape": 1.90, "ypc_rush": 4.3, "rush_sd": 3.4, "rz_ptd": 0.15, "rz_rtd": 0.18},
    "FB": {"catch": 0.75, "ypc_pass": 6.5, "shape": 2.40, "ypc_rush": 3.3, "rush_sd": 2.0, "rz_ptd": 0.18, "rz_rtd": 0.22},
    "QB": {"catch": 0.55, "ypc_pass": 8.0, "shape": 2.00, "ypc_rush": 4.6, "rush_sd": 3.8, "rz_ptd": 0.15, "rz_rtd": 0.19},
}

REGIME_PASS_EFF_ADJUST: dict[ScoreRegime, tuple[float, float]] = {
    ScoreRegime.BLOWOUT_WIN: (1.01, 0.96),
    ScoreRegime.CLOSE_WIN: (1.00, 1.00),
    ScoreRegime.TIED: (1.00, 1.00),
    ScoreRegime.CLOSE_LOSS: (0.99, 1.02),
    ScoreRegime.BLOWOUT_LOSS: (1.04, 0.93),
}


def estimate_players_efficiency(
    pbp_pit: pl.DataFrame,
    usage_players: list[RosterPlayerUsage],
    def_mods: DefensiveContextModifiers,
) -> dict[str, dict[ScoreRegime, PlayerEfficiencyProfile]]:
    df = ensure_pbp_indicators(pbp_pit)
    player_ids = [p.gsis_id for p in usage_players]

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
        ])
    )
    rec_stats: dict[str, dict[str, Any]] = {str(r["clean_receiver_id"]): r for r in rec_df.to_dicts()}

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

    out: dict[str, dict[ScoreRegime, PlayerEfficiencyProfile]] = {}

    for p in usage_players:
        pri = POS_DEFAULT_PRIORS.get(p.position, POS_DEFAULT_PRIORS["WR"])
        rs = rec_stats.get(p.gsis_id, {})
        ru = rush_stats.get(p.gsis_id, {})
        ov: AvailabilityOverride = p.override

        w_tgt = safe_float(rs.get("w_tgt"))
        w_comp = safe_float(rs.get("w_comp"))
        w_rec_yds = safe_float(rs.get("w_yds"))
        w_rec_sq = safe_float(rs.get("w_yds_sq"))
        w_rz_tgt = safe_float(rs.get("w_rz_tgt"))
        w_rz_ptd = safe_float(rs.get("w_rz_td"))

        base_catch = (w_comp + 22.0 * pri["catch"]) / (w_tgt + 22.0)
        base_ypc_pass = max(2.0, (w_rec_yds + 18.0 * pri["ypc_pass"]) / (w_comp + 18.0))

        if w_comp >= 10.0:
            emp_mean = w_rec_yds / w_comp
            emp_var = max(9.0, (w_rec_sq / w_comp) - (emp_mean ** 2))
            emp_shape = clamp((emp_mean ** 2) / emp_var, 0.85, 5.0)
            shape_pass = (w_comp * emp_shape + 15.0 * pri["shape"]) / (w_comp + 15.0)
        else:
            shape_pass = pri["shape"]

        base_rz_ptd = (w_rz_ptd + 12.0 * pri["rz_ptd"]) / (w_rz_tgt + 12.0)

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

        reg_map: dict[ScoreRegime, PlayerEfficiencyProfile] = {}
        for regime in ALL_REGIMES:
            reg_catch_adj, reg_ypc_adj = REGIME_PASS_EFF_ADJUST[regime]

            eff_catch = clamp(
                base_catch
                * reg_catch_adj
                * def_mods.def_catch_rate_mult
                * def_mods.weather_catch_mult
                * ov.efficiency_multiplier,
                0.05,
                0.95,
            )
            eff_ypc_pass = max(
                1.5,
                base_ypc_pass
                * reg_ypc_adj
                * def_mods.def_yards_per_catch_mult
                * def_mods.weather_ypc_pass_mult
                * ov.efficiency_multiplier,
            )
            eff_ypc_rush = clamp(
                base_ypc_rush * def_mods.def_yards_per_carry_mult * ov.efficiency_multiplier,
                0.5,
                9.5,
            )
            eff_rz_ptd = clamp(
                base_rz_ptd * def_mods.def_rz_pass_td_mult * def_mods.weather_catch_mult * ov.efficiency_multiplier,
                0.01,
                0.75,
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


BUNDLE_BUILDER_PY = """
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
from models.common import normalize_team_abbr
from models.m1_pace_tactics import estimate_team_tactics
from models.m2_usage_shares import estimate_team_usage_shares
from models.m3_efficiency import estimate_players_efficiency
from models.m4_defense_context import estimate_defensive_and_weather_modifiers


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
) -> TeamParameterBundle:
    norm_team = normalize_team_abbr(team_abbr)
    norm_opp = normalize_team_abbr(opponent_abbr)

    def_mods = estimate_defensive_and_weather_modifiers(
        pbp_pit=pbp_pit,
        opponent_abbr=norm_opp,
        context=context_meta,
    )
    tactics = estimate_team_tactics(
        pbp_pit=pbp_pit,
        team_abbr=norm_team,
        def_mods=def_mods,
    )
    usage_list = estimate_team_usage_shares(
        pbp_pit=pbp_pit,
        rosters_weekly=rosters_weekly,
        snap_counts=snap_counts,
        team_abbr=norm_team,
        as_of_season=as_of_season,
        as_of_week=as_of_week,
        overrides=overrides,
    )
    eff_map = estimate_players_efficiency(
        pbp_pit=pbp_pit,
        usage_players=usage_list,
        def_mods=def_mods,
    )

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
) -> GameParameterBundle:
    context = extract_game_context(
        schedules=schedules,
        game_id=game_id,
        as_of_season=as_of_season,
        as_of_week=as_of_week,
    )
    pbp_pit = build_point_in_time_pbp(
        pbp=pbp,
        as_of_season=as_of_season,
        as_of_week=as_of_week,
        half_life_weeks=half_life_weeks,
    )
    if pbp_pit.is_empty():
        raise ValueError(
            f"Dataset Point-in-Time vacio para corte ({as_of_season}, W{as_of_week})."
        )

    sched_row = schedules.filter(pl.col("game_id") == game_id).to_dicts()[0]
    home_abbr = normalize_team_abbr(str(sched_row["home_team"]))
    away_abbr = normalize_team_abbr(str(sched_row["away_team"]))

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
    )

    return GameParameterBundle(
        context=context,
        home=home_bundle,
        away=away_bundle,
    )
"""


TEST_LAYER2_PY = """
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
"""


DIAGNOSTICO_REAL_PY = """
# Archivo: diagnosticar_partido_real.py
\"\"\"
Ejecuta Capa 0 -> Capa 1 -> Capa 2 sobre datos reales de nflverse (2025-2026).
Construye y audita en consola el GameParameterBundle real de un partido NFL a traves de los 5 escenarios.
\"\"\"
from __future__ import annotations

import argparse
from pathlib import Path
import polars as pl

from contracts.bundle import AvailabilityOverride, TeamParameterBundle
from contracts.regimes import ALL_REGIMES, ScoreRegime
from ingestion.canonical_store import sync_canonical_store
from models.bundle_builder import build_game_parameter_bundle


def _pick_target_game(schedules: pl.DataFrame, requested_game_id: str | None) -> tuple[str, int, int]:
    if requested_game_id:
        sub = schedules.filter(pl.col("game_id") == requested_game_id)
        if sub.is_empty():
            raise SystemExit(f"No se encontro game_id='{requested_game_id}' en schedules.parquet.")
        row = sub.to_dicts()[0]
        s, w = int(row["season"]), int(row["week"])
        target_id = requested_game_id
    else:
        max_s_row = schedules.select(pl.col("season").max().alias("max_s")).to_dicts()[0]
        max_season = int(max_s_row["max_s"])
        s_df = schedules.filter((pl.col("season") == max_season) & (pl.col("week") >= 2))
        unplayed = s_df.filter(pl.col("result").is_null()).sort(["week", "game_id"])
        if not unplayed.is_empty():
            row = unplayed.to_dicts()[0]
        else:
            row = s_df.sort(["week", "game_id"], descending=[True, False]).to_dicts()[0]
        s, w = int(row["season"]), int(row["week"])
        target_id = str(row["game_id"])

    if w > 1:
        as_of_s, as_of_w = s, w - 1
    else:
        as_of_s, as_of_w = s - 1, 18
    return target_id, as_of_s, as_of_w


def _print_team_report(team: TeamParameterBundle) -> None:
    print(f"\\n{'=' * 80}")
    print(f" EQUIPO: {team.team_abbr} | PERFIL TACTICO POR ESCENARIO (Submodelos M1 + M4)")
    print(f"{'=' * 80}")
    print(f"{'Escenario':<18} | {'Seg/Jugada':>10} | {'% Pase':>8} | {'% Sack/DB':>10} | {'% Scram/DB':>10}")
    print("-" * 80)
    for r in ALL_REGIMES:
        t = team.tactics_by_regime[r]
        print(
            f"{r.value:<18} | {t.seconds_per_play:>9.2f}s | "
            f"{t.pass_play_prob * 100:>7.1f}% | "
            f"{t.sack_rate_given_dropback * 100:>9.1f}% | "
            f"{t.qb_scramble_rate_given_dropback * 100:>9.1f}%"
        )

    print(f"\\n TOP JUGADORES ACTIVOS ({team.team_abbr}) — CUOTA DE TARGETS Y CARRIES (S1 vs S3 vs S5)")
    print("-" * 80)
    print(
        f"{'Jugador':<22} {'Pos':<3} | {'Tgt S1(Gan+9)':>13} {'Tgt S3(Emp)':>11} {'Tgt S5(Per-9)':>13} | "
        f"{'Car S1':>7} {'Car S5':>7}"
    )
    print("-" * 80)
    active_sorted = sorted(
        [p for p in team.players if p.override.is_active],
        key=lambda x: (
            x.target_share_by_regime[ScoreRegime.TIED] + x.carry_share_by_regime[ScoreRegime.TIED]
        ),
        reverse=True,
    )
    for p in active_sorted[:8]:
        ts1 = p.target_share_by_regime[ScoreRegime.BLOWOUT_WIN] * 100
        ts3 = p.target_share_by_regime[ScoreRegime.TIED] * 100
        ts5 = p.target_share_by_regime[ScoreRegime.BLOWOUT_LOSS] * 100
        cs1 = p.carry_share_by_regime[ScoreRegime.BLOWOUT_WIN] * 100
        cs5 = p.carry_share_by_regime[ScoreRegime.BLOWOUT_LOSS] * 100
        print(
            f"{p.full_name[:22]:<22} {p.position:<3} | "
            f"{ts1:>12.1f}% {ts3:>10.1f}% {ts5:>12.1f}% | "
            f"{cs1:>6.1f}% {cs5:>6.1f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnostico real de Capa 2 (GameParameterBundle)")
    parser.add_argument("--game-id", type=str, default=None, help="Ej. 2026_16_BUF_KC (opcional)")
    parser.add_argument("--refresh", action="store_true", help="Forzar redescarga desde nflverse")
    args = parser.parse_args()

    canonical_dir = Path("data") / "canonical"
    req_files = ["pbp.parquet", "schedules.parquet", "rosters_weekly.parquet", "snap_counts.parquet"]
    if args.refresh or not all((canonical_dir / f).exists() for f in req_files):
        print("[1/3] Descargando y sincronizando almacen canonico 2025-2026 desde nflverse...")
        sync_canonical_store(seasons=[2025, 2026], base_data_dir=Path("data"))
    else:
        print("[1/3] Leyendo almacen canonico local en data/canonical/...")

    pbp = pl.read_parquet(canonical_dir / "pbp.parquet")
    schedules = pl.read_parquet(canonical_dir / "schedules.parquet")
    rosters = pl.read_parquet(canonical_dir / "rosters_weekly.parquet")
    snaps = pl.read_parquet(canonical_dir / "snap_counts.parquet")

    game_id, as_of_s, as_of_w = _pick_target_game(schedules, args.game_id)
    print(
        f"[2/3] Construyendo GameParameterBundle para {game_id} "
        f"(Corte Point-in-Time estricto: Temporada {as_of_s}, Semana {as_of_w})..."
    )

    bundle = build_game_parameter_bundle(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        snap_counts=snaps,
        game_id=game_id,
        as_of_season=as_of_s,
        as_of_week=as_of_w,
    )

    ctx = bundle.context
    print(f"\\n[3/3] CONTRATO GameParameterBundle VALIDADO CON EXITO")
    print(
        f"Partido: {bundle.away.team_abbr} @ {bundle.home.team_abbr} (Sem {ctx.week}, {ctx.season}) | "
        f"Domo: {ctx.is_dome} | Viento: {ctx.wind_mph:.1f} mph | Temp: {ctx.temp_f:.1f} F | "
        f"Spread Local (nflverse): {ctx.nflverse_spread_line:+.1f} | Total: {ctx.market_total_line:.1f}"
    )

    _print_team_report(bundle.home)
    _print_team_report(bundle.away)

    top_receiver = max(
        [p for p in bundle.home.players if p.override.is_active],
        key=lambda x: x.target_share_by_regime[ScoreRegime.TIED],
    )
    stressed = build_game_parameter_bundle(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        snap_counts=snaps,
        game_id=game_id,
        as_of_season=as_of_s,
        as_of_week=as_of_w,
        overrides={top_receiver.gsis_id: AvailabilityOverride(is_active=False)},
    )
    print(f"\\n[PRUEBA DE ESTRES DE LESION] Si {top_receiver.full_name} ({top_receiver.position}) es BAJA:")
    before_map = {p.gsis_id: p for p in bundle.home.players}
    for p in sorted(
        [x for x in stressed.home.players if x.override.is_active],
        key=lambda x: x.target_share_by_regime[ScoreRegime.TIED],
        reverse=True,
    )[:4]:
        old_t = before_map[p.gsis_id].target_share_by_regime[ScoreRegime.TIED] * 100
        new_t = p.target_share_by_regime[ScoreRegime.TIED] * 100
        print(f"  -> {p.full_name:<22} ({p.position}): Targets en S3 pasan de {old_t:5.1f}% a {new_t:5.1f}%")


if __name__ == "__main__":
    main()
"""


FILES_TO_WRITE: dict[str, str] = {
    "src/features/point_in_time.py": POINT_IN_TIME_PY,
    "src/models/common.py": MODELS_COMMON_PY,
    "src/models/m4_defense_context.py": M4_DEFENSE_CONTEXT_PY,
    "src/models/m1_pace_tactics.py": M1_PACE_TACTICS_PY,
    "src/models/m2_usage_shares.py": M2_USAGE_SHARES_PY,
    "src/models/m3_efficiency.py": M3_EFFICIENCY_PY,
    "src/models/bundle_builder.py": BUNDLE_BUILDER_PY,
    "tests/test_layer2_models.py": TEST_LAYER2_PY,
    "diagnosticar_partido_real.py": DIAGNOSTICO_REAL_PY,
}


def main() -> None:
    root = detect_project_root()
    for rel_path, content in FILES_TO_WRITE.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        clean_text = textwrap.dedent(content).lstrip("\n")
        target.write_text(clean_text, encoding="utf-8")
        print(f"  [ACTUALIZADO] {target.relative_to(root)}")

    print(f"\n[EXITO] Fase 1B instalada correctamente en: {root}")


if __name__ == "__main__":
    main()