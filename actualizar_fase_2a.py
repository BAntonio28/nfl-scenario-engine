# Archivo: actualizar_fase_2a.py
"""
Instalador automatico de la Fase 2A (Calibracion Estructural Basada en Auditoria + Aceleracion ~50x).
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


POINT_IN_TIME_V2 = """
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


MODELS_COMMON_V2 = """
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
"""


M2_USAGE_SHARES_V2 = """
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
    recent2_snap_map: dict[str, float] = {}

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
                sc_sorted = sc_pit.sort(["season", "week"], descending=[True, True])
                sc_agg = sc_sorted.group_by("gsis_id").agg([
                    pl.col("offense_pct").cast(pl.Float64, strict=False).head(4).mean().alias("avg4"),
                    pl.col("offense_pct").cast(pl.Float64, strict=False).head(2).mean().alias("avg2"),
                ])
                for r in sc_agg.to_dicts():
                    gid = str(r["gsis_id"])
                    s4 = safe_float(r["avg4"], 0.15)
                    s2 = safe_float(r["avg2"], 0.0)
                    snap_map[gid] = max(0.0, min(1.0, s4 / 100.0 if s4 > 1.0 else s4))
                    recent2_snap_map[gid] = max(0.0, min(1.0, s2 / 100.0 if s2 > 1.0 else s2))

    tm_pbp = pbp_df.filter(pl.col("posteam_norm") == team)
    opp_score: dict[str, float] = {}
    recent_qb_db: dict[str, float] = {}
    last_game_qb_db: dict[str, float] = {}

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

            recent_games = (
                tm_pbp.select(["season", "week"])
                .unique()
                .sort(["season", "week"], descending=[True, True])
                .head(2)
                .to_dicts()
            )
            if recent_games:
                g1_s, g1_w = int(recent_games[0]["season"]), int(recent_games[0]["week"])
                g1_qbs = (
                    tm_pbp
                    .filter(
                        (pl.col("season") == g1_s)
                        & (pl.col("week") == g1_w)
                        & pl.col("clean_passer_id").is_not_null()
                    )
                    .group_by("clean_passer_id")
                    .agg(pl.col("ind_dropback").sum().alias("db"))
                    .to_dicts()
                )
                for r in g1_qbs:
                    pid = str(r["clean_passer_id"])
                    last_game_qb_db[pid] = safe_float(r["db"])
                    recent_qb_db[pid] = recent_qb_db.get(pid, 0.0) + safe_float(r["db"])

                if len(recent_games) >= 2:
                    g2_s, g2_w = int(recent_games[1]["season"]), int(recent_games[1]["week"])
                    g2_qbs = (
                        tm_pbp
                        .filter(
                            (pl.col("season") == g2_s)
                            & (pl.col("week") == g2_w)
                            & pl.col("clean_passer_id").is_not_null()
                        )
                        .group_by("clean_passer_id")
                        .agg(pl.col("ind_dropback").sum().alias("db"))
                        .to_dicts()
                    )
                    for r in g2_qbs:
                        pid = str(r["clean_passer_id"])
                        recent_qb_db[pid] = recent_qb_db.get(pid, 0.0) + 0.65 * safe_float(r["db"])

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
            has_depth = "depth_chart_position" in rw_latest.columns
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
                if pos == "QB":
                    depth_bonus = 0.0
                    if has_depth and str(r.get("depth_chart_position") or "").strip() in {"1", "QB1"}:
                        depth_bonus = 25.0
                    r_score = (
                        120.0 * last_game_qb_db.get(gid, 0.0)
                        + 45.0 * recent_qb_db.get(gid, 0.0)
                        + 150.0 * recent2_snap_map.get(gid, 0.0)
                        + depth_bonus
                        + 0.35 * opp_score.get(gid, 0.0)
                    )
                else:
                    r_score = (
                        opp_score.get(gid, 0.0)
                        + 12.0 * recent2_snap_map.get(gid, 0.0)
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
            candidates.append({
                "gsis_id": gid,
                "full_name": fname,
                "position": pos,
                "override": ov,
                "snap_fraction": snap_map.get(gid, 0.25),
                "rank_score": 100.0 * last_game_qb_db.get(gid, 0.0) + opp_score.get(gid, 1.0),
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
        if pos == "QB" and int(meta.get("depth_rank_in_pos", 0)) >= 1:
            raw_base_tgt[gid] = 0.0001
            raw_base_car[gid] = 0.0010
        else:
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
            if pos == "QB" and int(meta.get("depth_rank_in_pos", 0)) >= 1:
                reg_tgt_props[gid] = 0.0001
                reg_car_props[gid] = 0.0010
                continue
            t_tilt = POS_TARGET_REGIME_TILT.get(pos, {}).get(regime, 1.0)
            c_tilt = POS_CARRY_REGIME_TILT.get(pos, {}).get(regime, 1.0)
            reg_tgt_props[gid] = tgt_reg[regime][gid] + dirichlet_prior_strength * (base_tgt_share[gid] * t_tilt)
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


M3_EFFICIENCY_V2 = """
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
    "WR": {"catch": 0.625, "ypc_pass": 12.8, "shape": 1.65, "ypc_rush": 5.2, "rush_sd": 4.5, "rz_ptd": 0.21, "rz_rtd": 0.14},
    "TE": {"catch": 0.685, "ypc_pass": 10.6, "shape": 2.10, "ypc_rush": 3.5, "rush_sd": 2.2, "rz_ptd": 0.24, "rz_rtd": 0.18},
    "RB": {"catch": 0.765, "ypc_pass": 7.8, "shape": 1.90, "ypc_rush": 4.3, "rush_sd": 3.4, "rz_ptd": 0.15, "rz_rtd": 0.18},
    "FB": {"catch": 0.750, "ypc_pass": 6.6, "shape": 2.40, "ypc_rush": 3.3, "rush_sd": 2.0, "rz_ptd": 0.18, "rz_rtd": 0.22},
    "QB": {"catch": 0.648, "ypc_pass": 11.3, "shape": 1.95, "ypc_rush": 4.7, "rush_sd": 3.8, "rz_ptd": 0.19, "rz_rtd": 0.19},
}

REGIME_PASS_EFF_ADJUST: dict[ScoreRegime, tuple[float, float]] = {
    ScoreRegime.BLOWOUT_WIN: (1.01, 0.97),
    ScoreRegime.CLOSE_WIN: (1.00, 1.00),
    ScoreRegime.TIED: (1.00, 1.00),
    ScoreRegime.CLOSE_LOSS: (0.99, 1.02),
    ScoreRegime.BLOWOUT_LOSS: (1.04, 0.95),
}


def estimate_players_efficiency(
    pbp_pit: pl.DataFrame,
    usage_players: list[RosterPlayerUsage],
    def_mods: DefensiveContextModifiers,
) -> dict[str, dict[ScoreRegime, PlayerEfficiencyProfile]]:
    df = ensure_pbp_indicators(pbp_pit)
    player_ids = [p.gsis_id for p in usage_players]
    qb_ids = [p.gsis_id for p in usage_players if p.position == "QB"]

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

    qb_pass_stats: dict[str, dict[str, Any]] = {}
    if qb_ids and "clean_passer_id" in df.columns:
        pass_yds_col = (
            pl.col("passing_yards").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(pl.col("clean_rec_yards"))
            if "passing_yards" in df.columns
            else pl.col("clean_rec_yards")
        )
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

        base_catch = (w_comp + catch_prior_w * pri["catch"]) / (w_tgt + catch_prior_w)
        base_ypc_pass = max(2.0, (w_rec_yds + ypc_prior_w * pri["ypc_pass"]) / (w_comp + ypc_prior_w))

        if w_comp >= 10.0:
            emp_mean = w_rec_yds / w_comp
            emp_var = max(9.0, (w_rec_sq / w_comp) - (emp_mean ** 2))
            emp_shape = clamp((emp_mean ** 2) / emp_var, 0.85, 5.0)
            shape_pass = (w_comp * emp_shape + 15.0 * pri["shape"]) / (w_comp + 15.0)
        else:
            shape_pass = pri["shape"]

        base_rz_ptd = (w_rz_ptd + rz_prior_w * pri["rz_ptd"]) / (w_rz_tgt + rz_prior_w)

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


BUNDLE_BUILDER_V2 = """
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
from models.common import ensure_pbp_indicators, normalize_team_abbr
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


MONTE_CARLO_V2 = """
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, TypeVar, cast
import numba
import numpy as np
from numpy.typing import NDArray
import polars as pl

from contracts.bundle import GameParameterBundle, TeamParameterBundle
from contracts.ledger import validate_simulation_ledger
from contracts.regimes import ALL_REGIMES, classify_score_diff

_F = TypeVar("_F", bound=Callable[..., Any])


def _typed_njit(func: _F) -> _F:
    compiled: Any = numba.njit(fastmath=False)(func)
    return cast(_F, compiled)


@dataclass(frozen=True)
class SimulationOutput:
    ledger: pl.DataFrame
    home_scores: NDArray[np.int16]
    away_scores: NDArray[np.int16]
    regulation_home_diffs: NDArray[np.int16]
    went_to_ot: NDArray[np.bool_]
    calibrated_scales: tuple[float, float]


@_typed_njit
def _simulate_batch_kernel(
    n_sims: int,
    seed: int,
    tactics: NDArray[np.float64],
    tgt_shares: NDArray[np.float64],
    car_shares: NDArray[np.float64],
    eff: NDArray[np.float64],
    is_active: NDArray[np.bool_],
    max_qtr: NDArray[np.int32],
    is_qb: NDArray[np.bool_],
    n_team_players: NDArray[np.int32],
    off_scale: NDArray[np.float64],
) -> tuple[
    NDArray[np.int16],
    NDArray[np.int16],
    NDArray[np.bool_],
    NDArray[np.float32],
    NDArray[np.int16],
]:
    np.random.seed(seed)
    max_p = tgt_shares.shape[2]

    out_scores = np.zeros((n_sims, 2), dtype=np.int16)
    out_reg_diff_home = np.zeros(n_sims, dtype=np.int16)
    out_ot = np.zeros(n_sims, dtype=np.bool_)
    out_stats = np.zeros((n_sims, 2, max_p, 12), dtype=np.float32)
    out_regime_snaps = np.zeros((n_sims, 2, 5), dtype=np.int16)

    pass_day_mult = np.ones(2, dtype=np.float64)
    rush_day_mult = np.ones(2, dtype=np.float64)
    player_tgt_tilt = np.ones((2, max_p), dtype=np.float64)
    player_car_tilt = np.ones((2, max_p), dtype=np.float64)

    for sim in range(n_sims):
        for t in range(2):
            pd_val = np.random.normal(1.0, 0.145)
            rd_val = np.random.normal(1.0, 0.165)
            pass_day_mult[t] = min(1.45, max(0.62, pd_val))
            rush_day_mult[t] = min(1.48, max(0.60, rd_val))
            for i in range(n_team_players[t]):
                pt_val = np.random.normal(1.0, 0.17)
                pc_val = np.random.normal(1.0, 0.16)
                player_tgt_tilt[t, i] = min(1.55, max(0.52, pt_val))
                player_car_tilt[t, i] = min(1.50, max(0.55, pc_val))

        score_0 = 0
        score_1 = 0
        pos = 0 if np.random.random() < 0.5 else 1
        first_half_starter = pos
        second_half_kicked = False

        sec_rem = 3600.0
        yardline = 75.0
        down = 1
        ydstogo = 10.0
        is_ot = False
        reg_diff_home = 0

        while True:
            if not is_ot:
                if sec_rem <= 0.0:
                    reg_diff_home = score_0 - score_1
                    if score_0 == score_1:
                        is_ot = True
                        out_ot[sim] = True
                        sec_rem = 600.0
                        pos = 0 if np.random.random() < 0.5 else 1
                        yardline = 75.0
                        down = 1
                        ydstogo = 10.0
                    else:
                        break
            else:
                if sec_rem <= 0.0:
                    break

            if is_ot:
                qtr = 5
            else:
                qtr = 4 - int((sec_rem - 0.001) // 900.0)
                if qtr < 1:
                    qtr = 1
                elif qtr > 4:
                    qtr = 4

                if (not second_half_kicked) and sec_rem <= 1800.0:
                    second_half_kicked = True
                    sec_rem = 1800.0
                    qtr = 3
                    pos = 1 - first_half_starter
                    yardline = 75.0
                    down = 1
                    ydstogo = 10.0

            diff = (score_0 - score_1) if pos == 0 else (score_1 - score_0)
            if diff >= 9:
                reg = 0
            elif diff >= 1:
                reg = 1
            elif diff == 0:
                reg = 2
            elif diff >= -8:
                reg = 3
            else:
                reg = 4

            if down == 4:
                go_for_it = False
                if ydstogo <= 1.5 and yardline <= 55.0 and yardline > 3.0:
                    if np.random.random() < 0.54:
                        go_for_it = True
                if (not is_ot) and sec_rem < 420.0 and diff <= -9 and ydstogo <= 6.0 and yardline <= 65.0:
                    go_for_it = True
                if (not is_ot) and sec_rem < 270.0 and diff < 0:
                    if diff < -3 or yardline > 38.0 or ydstogo <= 4.0:
                        go_for_it = True

                if not go_for_it:
                    if yardline <= 38.0:
                        fg_dist = yardline + 17.0
                        fg_prob = max(0.35, min(0.97, 1.05 - 0.011 * max(0.0, fg_dist - 25.0)))
                        sec_rem -= 11.0
                        if np.random.random() < fg_prob:
                            if pos == 0:
                                score_0 += 3
                            else:
                                score_1 += 3
                            if is_ot and abs(score_0 - score_1) > 0 and sec_rem < 420.0:
                                break
                            pos = 1 - pos
                            yardline = 75.0
                        else:
                            pos = 1 - pos
                            yardline = min(80.0, 100.0 - max(20.0, yardline + 7.0))
                    else:
                        sec_rem -= 13.0
                        net_punt = np.random.normal(41.5, 6.0)
                        new_opp_yl = 100.0 - max(5.0, yardline - net_punt)
                        if new_opp_yl > 95.0:
                            new_opp_yl = 80.0
                        pos = 1 - pos
                        yardline = max(20.0, min(95.0, new_opp_yl))
                    down = 1
                    ydstogo = min(10.0, yardline)
                    continue

            out_regime_snaps[sim, pos, reg] += 1
            base_pace = tactics[pos, reg, 0]
            pass_prob = tactics[pos, reg, 1]
            sack_prob = tactics[pos, reg, 2]
            scr_prob = tactics[pos, reg, 3]

            pace_mult = 1.18
            oob_bonus = 0.0
            prevent_catch_boost = 1.0
            prevent_ypc_adj = 1.0
            sit_pass = pass_prob

            if not is_ot:
                elapsed_frac = (3600.0 - sec_rem) / 3600.0
                if diff <= -9:
                    pace_mult = 1.06 - 0.30 * elapsed_frac
                    oob_bonus = 0.16 * elapsed_frac
                    sit_pass = min(0.91, sit_pass + 0.15 * elapsed_frac)
                    if sec_rem < 1800.0:
                        prevent_catch_boost = 1.07 + 0.05 * elapsed_frac
                        prevent_ypc_adj = 0.97
                elif diff <= -1 and sec_rem < 900.0:
                    late_u = (900.0 - sec_rem) / 900.0
                    pace_mult = 1.08 - 0.24 * late_u
                    oob_bonus = 0.12 * late_u
                    sit_pass = min(0.89, sit_pass + 0.11 * late_u)
                    prevent_catch_boost = 1.03
                elif diff >= 9:
                    pace_mult = 1.18 + 0.26 * elapsed_frac
                    sit_pass = max(0.16, sit_pass - 0.20 * elapsed_frac)
                elif diff >= 1 and sec_rem < 420.0:
                    pace_mult = 1.35
                    sit_pass = max(0.18, sit_pass - 0.16)

            inbounds_clock = base_pace * pace_mult

            if down == 3 and ydstogo >= 5.0:
                sit_pass = min(0.93, sit_pass + 0.18)
            elif down == 1 and abs(ydstogo - 10.0) < 0.5:
                sit_pass = max(0.15, sit_pass - 0.05)
            elif down >= 3 and ydstogo <= 2.0:
                sit_pass = max(0.15, sit_pass - 0.12)

            team_n = n_team_players[pos]
            qb_idx = -1
            for i in range(team_n):
                if is_active[pos, i] and max_qtr[pos, i] >= qtr and is_qb[pos, i]:
                    qb_idx = i
                    break

            scale_tm = off_scale[pos]
            eff_pass_scale = scale_tm * pass_day_mult[pos]
            eff_rush_scale = scale_tm * rush_day_mult[pos]

            qb_cp_mult = 1.0
            qb_ypc_mult = 1.0
            qb_rz_mult = 1.0
            if qb_idx >= 0:
                qb_cp_mult = (max(0.40, eff[pos, reg, qb_idx, 0]) / 0.648) ** 0.65
                qb_ypc_mult = (max(6.5, eff[pos, reg, qb_idx, 1]) / 11.3) ** 0.60
                qb_rz_mult = (max(0.06, eff[pos, reg, qb_idx, 5]) / 0.19) ** 0.50

            is_rz = yardline <= 20.0
            yds_gained = 0.0
            clock_run = inbounds_clock
            turnover = False
            scored_td = False

            if np.random.random() < sit_pass:
                u_db = np.random.random()
                if u_db < sack_prob:
                    yds_gained = -max(1.0, np.random.normal(6.8, 2.5))
                    clock_run = inbounds_clock * np.random.uniform(0.92, 1.12)
                    if np.random.random() < (0.025 / max(0.70, scale_tm)):
                        turnover = True
                elif u_db < sack_prob + scr_prob:
                    yds_gained = max(-1.0, np.random.normal(6.6 * (eff_rush_scale ** 0.60), 4.0))
                    clock_run = inbounds_clock * np.random.uniform(0.85, 1.08)
                    if qb_idx >= 0:
                        out_stats[sim, pos, qb_idx, 4] += 1.0
                        actual_yds = min(yardline, yds_gained)
                        if actual_yds >= yardline - 0.01 or (
                            is_rz and yardline <= 10.0 and np.random.random() < 0.08 * eff_rush_scale
                        ):
                            actual_yds = yardline
                            scored_td = True
                        out_stats[sim, pos, qb_idx, 5] += np.float32(actual_yds)
                        if scored_td:
                            out_stats[sim, pos, qb_idx, 6] += 1.0
                else:
                    t_sum = 0.0
                    for i in range(team_n):
                        if is_active[pos, i] and max_qtr[pos, i] >= qtr:
                            t_sum += tgt_shares[pos, reg, i] * player_tgt_tilt[pos, i]
                    u_t = np.random.random() * t_sum
                    cum = 0.0
                    rec_idx = 0
                    for i in range(team_n):
                        if is_active[pos, i] and max_qtr[pos, i] >= qtr:
                            cum += tgt_shares[pos, reg, i] * player_tgt_tilt[pos, i]
                            if u_t <= cum:
                                rec_idx = i
                                break

                    out_stats[sim, pos, rec_idx, 0] += 1.0
                    if qb_idx >= 0:
                        out_stats[sim, pos, qb_idx, 7] += 1.0

                    if np.random.random() < (0.023 / max(0.65, scale_tm * qb_cp_mult)):
                        turnover = True
                        clock_run = 8.0
                        if qb_idx >= 0:
                            out_stats[sim, pos, qb_idx, 11] += 1.0
                    else:
                        catch_p = min(
                            0.93,
                            eff[pos, reg, rec_idx, 0]
                            * qb_cp_mult
                            * prevent_catch_boost
                            * (eff_pass_scale ** 0.25),
                        )
                        if np.random.random() < catch_p:
                            ypc_mean = (
                                eff[pos, reg, rec_idx, 1]
                                * qb_ypc_mult
                                * prevent_ypc_adj
                                * (eff_pass_scale ** 0.65)
                            )
                            ypc_shape = eff[pos, reg, rec_idx, 2]
                            theta = max(0.5, ypc_mean / max(0.5, ypc_shape))
                            raw_rec_yds = np.random.gamma(ypc_shape, theta)
                            if raw_rec_yds < -2.0:
                                raw_rec_yds = -2.0

                            actual_yds = min(yardline, raw_rec_yds)
                            rz_td_p = eff[pos, reg, rec_idx, 5] * qb_rz_mult * eff_pass_scale
                            if actual_yds >= yardline - 0.01 or (
                                is_rz and yardline <= 14.0 and np.random.random() < rz_td_p * 0.42
                            ):
                                actual_yds = yardline
                                scored_td = True

                            out_stats[sim, pos, rec_idx, 1] += 1.0
                            out_stats[sim, pos, rec_idx, 2] += np.float32(actual_yds)
                            if qb_idx >= 0:
                                out_stats[sim, pos, qb_idx, 8] += 1.0
                                out_stats[sim, pos, qb_idx, 9] += np.float32(actual_yds)

                            if scored_td:
                                out_stats[sim, pos, rec_idx, 3] += 1.0
                                if qb_idx >= 0:
                                    out_stats[sim, pos, qb_idx, 10] += 1.0
                            elif np.random.random() < (0.008 / max(0.70, scale_tm)):
                                turnover = True

                            yds_gained = actual_yds
                            if np.random.random() < (0.18 + oob_bonus):
                                clock_run = np.random.uniform(7.5, 13.0)
                            else:
                                clock_run = inbounds_clock * np.random.uniform(0.92, 1.15)
                        else:
                            yds_gained = 0.0
                            clock_run = np.random.uniform(5.0, 8.2)
            else:
                c_sum = 0.0
                for i in range(team_n):
                    if is_active[pos, i] and max_qtr[pos, i] >= qtr:
                        c_sum += car_shares[pos, reg, i] * player_car_tilt[pos, i]
                u_c = np.random.random() * c_sum
                cum = 0.0
                rus_idx = 0
                for i in range(team_n):
                    if is_active[pos, i] and max_qtr[pos, i] >= qtr:
                        cum += car_shares[pos, reg, i] * player_car_tilt[pos, i]
                        if u_c <= cum:
                            rus_idx = i
                            break

                ypr_mean = eff[pos, reg, rus_idx, 3] * (eff_rush_scale ** 0.72)
                ypr_sd = eff[pos, reg, rus_idx, 4]
                if np.random.random() < 0.08:
                    raw_rush = ypr_mean + np.random.exponential(max(2.8, ypr_sd * 1.5))
                else:
                    raw_rush = np.random.normal(ypr_mean * 0.83, max(1.4, ypr_sd * 0.76))
                if raw_rush < -4.0:
                    raw_rush = -4.0

                actual_yds = min(yardline, raw_rush)
                rz_rtd_p = eff[pos, reg, rus_idx, 6] * eff_rush_scale
                if actual_yds >= yardline - 0.01 or (
                    is_rz and yardline <= 10.0 and np.random.random() < rz_rtd_p * 0.45
                ):
                    actual_yds = yardline
                    scored_td = True

                out_stats[sim, pos, rus_idx, 4] += 1.0
                out_stats[sim, pos, rus_idx, 5] += np.float32(actual_yds)
                if scored_td:
                    out_stats[sim, pos, rus_idx, 6] += 1.0
                elif np.random.random() < (0.009 / max(0.70, scale_tm)):
                    turnover = True

                yds_gained = actual_yds
                if np.random.random() < (0.10 + 0.5 * oob_bonus):
                    clock_run = np.random.uniform(8.5, 13.8)
                else:
                    clock_run = inbounds_clock * np.random.uniform(0.96, 1.18)

            sec_rem -= clock_run

            if scored_td:
                if is_ot:
                    pts = 6
                else:
                    pts = 7 if np.random.random() < 0.94 else (8 if np.random.random() < 0.45 else 6)
                if pos == 0:
                    score_0 += pts
                else:
                    score_1 += pts
                if is_ot:
                    break
                sec_rem -= 6.0
                pos = 1 - pos
                yardline = 75.0
                down = 1
                ydstogo = 10.0
                continue

            if turnover:
                new_yl = 100.0 - max(5.0, min(95.0, yardline - yds_gained))
                pos = 1 - pos
                yardline = max(15.0, min(95.0, new_yl))
                down = 1
                ydstogo = min(10.0, yardline)
                continue

            yardline -= yds_gained
            if yardline >= 100.0:
                if pos == 0:
                    score_1 += 2
                else:
                    score_0 += 2
                if is_ot:
                    break
                pos = 1 - pos
                yardline = 65.0
                down = 1
                ydstogo = 10.0
                continue

            if yds_gained >= ydstogo - 0.01:
                down = 1
                ydstogo = min(10.0, yardline)
            else:
                down += 1
                ydstogo -= yds_gained
                if down > 4:
                    pos = 1 - pos
                    yardline = max(5.0, min(95.0, 100.0 - yardline))
                    down = 1
                    ydstogo = min(10.0, yardline)

        out_scores[sim, 0] = score_0
        out_scores[sim, 1] = score_1
        out_reg_diff_home[sim] = reg_diff_home

    return out_scores, out_reg_diff_home, out_ot, out_stats, out_regime_snaps


def _pack_bundle_tensors(
    bundle: GameParameterBundle,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.bool_],
    NDArray[np.int32],
    NDArray[np.bool_],
    NDArray[np.int32],
]:
    teams: tuple[TeamParameterBundle, TeamParameterBundle] = (bundle.home, bundle.away)
    max_p = max(len(bundle.home.players), len(bundle.away.players))

    tactics = np.zeros((2, 5, 4), dtype=np.float64)
    tgt_shares = np.zeros((2, 5, max_p), dtype=np.float64)
    car_shares = np.zeros((2, 5, max_p), dtype=np.float64)
    eff = np.zeros((2, 5, max_p, 7), dtype=np.float64)
    is_active = np.zeros((2, max_p), dtype=np.bool_)
    max_qtr = np.zeros((2, max_p), dtype=np.int32)
    is_qb = np.zeros((2, max_p), dtype=np.bool_)
    n_team_players = np.array([len(bundle.home.players), len(bundle.away.players)], dtype=np.int32)

    for t_idx, tm in enumerate(teams):
        for r_idx, reg in enumerate(ALL_REGIMES):
            tp = tm.tactics_by_regime[reg]
            tactics[t_idx, r_idx, 0] = tp.seconds_per_play
            tactics[t_idx, r_idx, 1] = tp.pass_play_prob
            tactics[t_idx, r_idx, 2] = tp.sack_rate_given_dropback
            tactics[t_idx, r_idx, 3] = tp.qb_scramble_rate_given_dropback

        for p_idx, p in enumerate(tm.players):
            is_active[t_idx, p_idx] = p.override.is_active
            max_qtr[t_idx, p_idx] = p.override.max_quarter_active
            is_qb[t_idx, p_idx] = p.position == "QB"
            for r_idx, reg in enumerate(ALL_REGIMES):
                tgt_shares[t_idx, r_idx, p_idx] = p.target_share_by_regime[reg]
                car_shares[t_idx, r_idx, p_idx] = p.carry_share_by_regime[reg]
                ep = p.efficiency_by_regime[reg]
                eff[t_idx, r_idx, p_idx, 0] = ep.catch_prob_given_target
                eff[t_idx, r_idx, p_idx, 1] = ep.yards_per_catch_mean
                eff[t_idx, r_idx, p_idx, 2] = ep.yards_per_catch_shape
                eff[t_idx, r_idx, p_idx, 3] = ep.yards_per_carry_mean
                eff[t_idx, r_idx, p_idx, 4] = ep.yards_per_carry_sd
                eff[t_idx, r_idx, p_idx, 5] = ep.td_prob_redzone_target
                eff[t_idx, r_idx, p_idx, 6] = ep.td_prob_redzone_carry

    return tactics, tgt_shares, car_shares, eff, is_active, max_qtr, is_qb, n_team_players


def _vectorized_regime_strings(diffs: NDArray[np.int16]) -> NDArray[Any]:
    out = np.full(diffs.shape[0], ALL_REGIMES[4].value, dtype=object)
    out[diffs >= -8] = ALL_REGIMES[3].value
    out[diffs == 0] = ALL_REGIMES[2].value
    out[diffs >= 1] = ALL_REGIMES[1].value
    out[diffs >= 9] = ALL_REGIMES[0].value
    return out


def run_monte_carlo_simulation(
    bundle: GameParameterBundle,
    n_sims: int = 10_000,
    seed: int = 2026,
    market_anchor_weight: float = 0.78,
) -> SimulationOutput:
    if n_sims < 50:
        raise ValueError("n_sims debe ser al menos 50.")

    tactics, tgt_shares, car_shares, eff, is_active, max_qtr, is_qb, n_team_players = _pack_bundle_tensors(bundle)

    implied_home = max(7.0, 0.5 * (bundle.context.market_total_line + bundle.context.nflverse_spread_line))
    implied_away = max(7.0, 0.5 * (bundle.context.market_total_line - bundle.context.nflverse_spread_line))

    warmup_n = min(1_000, max(300, n_sims // 5))
    neutral_scale = np.array([1.0, 1.0], dtype=np.float64)
    raw_scores, _, _, _, _ = _simulate_batch_kernel(
        warmup_n,
        seed + 99991,
        tactics,
        tgt_shares,
        car_shares,
        eff,
        is_active,
        max_qtr,
        is_qb,
        n_team_players,
        neutral_scale,
    )
    raw_h = max(6.0, float(np.mean(raw_scores[:, 0])))
    raw_a = max(6.0, float(np.mean(raw_scores[:, 1])))

    w_mkt = max(0.0, min(1.0, market_anchor_weight))
    target_h = w_mkt * implied_home + (1.0 - w_mkt) * raw_h
    target_a = w_mkt * implied_away + (1.0 - w_mkt) * raw_a

    cal_scale = np.array(
        [
            min(1.42, max(0.60, (target_h / raw_h) ** 0.54)),
            min(1.42, max(0.60, (target_a / raw_a) ** 0.54)),
        ],
        dtype=np.float64,
    )

    scores, reg_diff_home, ot_flags, stats, regime_snaps = _simulate_batch_kernel(
        n_sims,
        seed,
        tactics,
        tgt_shares,
        car_shares,
        eff,
        is_active,
        max_qtr,
        is_qb,
        n_team_players,
        cal_scale,
    )

    regime_labels_arr = np.array([r.value for r in ALL_REGIMES], dtype=object)
    sim_ids = np.arange(n_sims, dtype=np.int32)
    teams_tuple: tuple[TeamParameterBundle, TeamParameterBundle] = (bundle.home, bundle.away)

    frames: list[pl.DataFrame] = []
    for t_idx, tm in enumerate(teams_tuple):
        sign = 1 if t_idx == 0 else -1
        team_final_diff: NDArray[np.int16] = (sign * (scores[:, 0] - scores[:, 1])).astype(np.int16)
        team_reg_diff: NDArray[np.int16] = (sign * reg_diff_home).astype(np.int16)

        final_reg_arr = _vectorized_regime_strings(team_final_diff)
        reg_end_arr = _vectorized_regime_strings(team_reg_diff)
        dom_idx = np.argmax(regime_snaps[:, t_idx, :], axis=1)
        dom_reg_arr = regime_labels_arr[dom_idx]

        s_sim = pl.Series("sim_id", sim_ids)
        s_diff = pl.Series("team_final_diff", team_final_diff)
        s_reg_end = pl.Series("regulation_end_regime", reg_end_arr.tolist(), dtype=pl.String)
        s_final = pl.Series("final_regime", final_reg_arr.tolist(), dtype=pl.String)
        s_dom = pl.Series("dominant_regime", dom_reg_arr.tolist(), dtype=pl.String)
        s_ot = pl.Series("went_to_ot", ot_flags)

        for p_idx, p in enumerate(tm.players):
            if not p.override.is_active:
                continue
            p_st = stats[:, t_idx, p_idx, :]
            frames.append(
                pl.DataFrame([
                    s_sim,
                    pl.Series("gsis_id", [p.gsis_id] * n_sims, dtype=pl.String),
                    pl.Series("full_name", [p.full_name] * n_sims, dtype=pl.String),
                    pl.Series("team_abbr", [tm.team_abbr] * n_sims, dtype=pl.String),
                    pl.Series("position", [p.position] * n_sims, dtype=pl.String),
                    pl.Series("targets", p_st[:, 0].astype(np.int16)),
                    pl.Series("receptions", p_st[:, 1].astype(np.int16)),
                    pl.Series("receiving_yards", p_st[:, 2].astype(np.float32)),
                    pl.Series("receiving_tds", p_st[:, 3].astype(np.int16)),
                    pl.Series("carries", p_st[:, 4].astype(np.int16)),
                    pl.Series("rushing_yards", p_st[:, 5].astype(np.float32)),
                    pl.Series("rushing_tds", p_st[:, 6].astype(np.int16)),
                    pl.Series("pass_attempts", p_st[:, 7].astype(np.int16)),
                    pl.Series("completions", p_st[:, 8].astype(np.int16)),
                    pl.Series("passing_yards", p_st[:, 9].astype(np.float32)),
                    pl.Series("passing_tds", p_st[:, 10].astype(np.int16)),
                    pl.Series("interceptions", p_st[:, 11].astype(np.int16)),
                    s_diff,
                    s_reg_end,
                    s_final,
                    s_dom,
                    s_ot,
                ])
            )

    _ = classify_score_diff(0)
    ledger = validate_simulation_ledger(pl.concat(frames, how="vertical"))
    return SimulationOutput(
        ledger=ledger,
        home_scores=scores[:, 0],
        away_scores=scores[:, 1],
        regulation_home_diffs=reg_diff_home,
        went_to_ot=ot_flags,
        calibrated_scales=(float(cal_scale[0]), float(cal_scale[1])),
    )
"""


EVAL_WALK_FORWARD_V2 = """
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any
import numpy as np
from numpy.typing import NDArray
import polars as pl

from contracts.regimes import ALL_REGIMES, ScoreRegime, classify_score_diff
from evaluation.actuals import (
    extract_game_actual_player_stats,
    extract_pregame_inactive_overrides,
    list_completed_games,
)
from evaluation.metrics import (
    GateVerdict,
    compute_binary_brier,
    compute_binary_logloss,
    compute_empirical_crps,
    compute_multiclass_brier,
    compute_multiclass_logloss,
    compute_skill_score,
    evaluate_validation_gate,
)
from features.point_in_time import PBP_CANONICAL_COLUMNS, build_point_in_time_pbp
from models.bundle_builder import build_game_parameter_bundle
from models.common import ensure_pbp_indicators, safe_float
from scenarios.aggregator import attach_exclusive_scenario_bucket, summarize_matchup_macro
from simulator.monte_carlo import run_monte_carlo_simulation


@dataclass(frozen=True)
class PositionCalibrationMetrics:
    position_group: str
    metric_name: str
    n_player_games: int
    crps_model: float
    crps_baseline: float
    crps_skill_score: float
    mae_p50_model: float
    mae_p50_baseline: float
    bias_p50: float
    coverage_p10_p90: float
    exceed_p90_rate: float
    td_brier_model: float


@dataclass(frozen=True)
class ScenarioConditionalGain:
    n_qualified_player_games: int
    unconditional_crps: float
    oracle_scenario_crps: float
    crps_gain_yards: float
    unconditional_mae: float
    oracle_scenario_mae: float


@dataclass(frozen=True)
class WalkForwardReport:
    season: int
    start_week: int
    end_week: int
    n_games: int
    n_sims_per_game: int
    apply_pregame_inactives: bool
    winner_accuracy: float
    winner_brier: float
    winner_logloss: float
    scenario_brier_model: float
    scenario_brier_baseline: float
    scenario_brier_skill: float
    scenario_logloss_model: float
    scenario_logloss_baseline: float
    scenario_predicted_freq: dict[str, float]
    scenario_observed_freq: dict[str, float]
    overall_player_crps: float
    overall_baseline_crps: float
    overall_crps_skill: float
    overall_mae_p50: float
    overall_coverage_80: float
    by_position: tuple[PositionCalibrationMetrics, ...]
    conditional_gain: ScenarioConditionalGain

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json_dict(), indent=2), encoding="utf-8")


def load_saved_report_metrics(path: Path) -> tuple[float, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return float(data["overall_player_crps"]), float(data["scenario_brier_model"])


def _compute_historical_scenario_climatology(
    schedules_pit: pl.DataFrame,
) -> list[float]:
    counts: dict[ScoreRegime, float] = {
        ScoreRegime.BLOWOUT_WIN: 4.0,
        ScoreRegime.CLOSE_WIN: 5.0,
        ScoreRegime.TIED: 1.2,
        ScoreRegime.CLOSE_LOSS: 5.0,
        ScoreRegime.BLOWOUT_LOSS: 4.0,
    }
    if not schedules_pit.is_empty() and {"home_score", "away_score"}.issubset(set(schedules_pit.columns)):
        done = schedules_pit.filter(
            pl.col("home_score").is_not_null() & pl.col("away_score").is_not_null()
        )
        for r in done.to_dicts():
            hs = int(round(safe_float(r.get("home_score"), 0.0)))
            as_ = int(round(safe_float(r.get("away_score"), 0.0)))
            ot = safe_float(r.get("overtime"), 0.0) >= 1.0 or (hs == as_)
            if ot:
                counts[ScoreRegime.TIED] += 2.0
            else:
                counts[classify_score_diff(hs - as_)] += 1.0
                counts[classify_score_diff(as_ - hs)] += 1.0
    tot = sum(counts.values())
    return [counts[reg] / tot for reg in ALL_REGIMES]


def _build_naive_player_distributions(
    pbp_pit_ready: pl.DataFrame,
    rosters_pit: pl.DataFrame,
) -> tuple[dict[tuple[str, str], NDArray[np.float64]], dict[tuple[str, str], NDArray[np.float64]]]:
    if pbp_pit_ready.is_empty():
        return {}, {}

    ind = ensure_pbp_indicators(pbp_pit_ready)
    cols = set(ind.columns)

    pos_map: dict[str, str] = {}
    if not rosters_pit.is_empty() and {"gsis_id", "position"}.issubset(set(rosters_pit.columns)):
        for r in rosters_pit.select(["gsis_id", "position"]).drop_nulls().unique(subset=["gsis_id"]).to_dicts():
            p_raw = str(r["position"]).strip().upper()
            pos_map[str(r["gsis_id"])] = "RB" if p_raw in {"HB", "TB", "FB"} else p_raw

    player_hist: dict[tuple[str, str], list[float]] = {}
    pos_pool: dict[tuple[str, str], list[float]] = {}

    if "clean_passer_id" in cols:
        p_yds_col = (
            pl.col("passing_yards").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(pl.col("clean_rec_yards"))
            if "passing_yards" in cols
            else pl.col("clean_rec_yards")
        )
        qb_games = (
            ind
            .filter(
                (pl.col("ind_dropback") > 0.0)
                & (pl.col("ind_sack") == 0.0)
                & (pl.col("ind_scramble") == 0.0)
                & pl.col("clean_passer_id").is_not_null()
                & (pl.col("clean_passer_id") != "")
            )
            .group_by(["game_id", pl.col("clean_passer_id").alias("gsis_id")])
            .agg([
                pl.len().alias("att"),
                (pl.col("ind_complete") * p_yds_col).sum().alias("yds"),
            ])
            .filter(pl.col("att") >= 5)
        )
        for r in qb_games.to_dicts():
            gid = str(r["gsis_id"])
            val = safe_float(r["yds"], 0.0)
            player_hist.setdefault((gid, "passing_yards"), []).append(val)
            pos_pool.setdefault(("QB", "passing_yards"), []).append(val)

    rec_games = (
        ind
        .filter(pl.col("ind_targeted_pass") > 0.0)
        .group_by(["game_id", pl.col("clean_receiver_id").alias("gsis_id")])
        .agg((pl.col("ind_complete") * pl.col("clean_rec_yards")).sum().alias("rec_yds"))
    )
    rush_games = (
        ind
        .filter(
            (pl.col("play_type") == "run")
            & pl.col("clean_rusher_id").is_not_null()
            & (pl.col("clean_rusher_id") != "")
        )
        .group_by(["game_id", pl.col("clean_rusher_id").alias("gsis_id")])
        .agg(pl.col("clean_rush_yards").sum().alias("rush_yds"))
    )

    all_keys = pl.concat(
        [
            rec_games.select(["game_id", "gsis_id"]),
            rush_games.select(["game_id", "gsis_id"]),
        ],
        how="vertical",
    ).unique()

    skill_games = (
        all_keys
        .join(rec_games, on=["game_id", "gsis_id"], how="left")
        .join(rush_games, on=["game_id", "gsis_id"], how="left")
        .with_columns([
            pl.col("rec_yds").fill_null(0.0),
            pl.col("rush_yds").fill_null(0.0),
        ])
    )

    for r in skill_games.to_dicts():
        gid = str(r["gsis_id"])
        rec_y = safe_float(r["rec_yds"], 0.0)
        scrim_y = rec_y + safe_float(r["rush_yds"], 0.0)
        pos = pos_map.get(gid, "WR")
        player_hist.setdefault((gid, "receiving_yards"), []).append(rec_y)
        player_hist.setdefault((gid, "scrimmage_yards"), []).append(scrim_y)
        pos_pool.setdefault((pos, "receiving_yards"), []).append(rec_y)
        pos_pool.setdefault((pos, "scrimmage_yards"), []).append(scrim_y)

    player_arr: dict[tuple[str, str], NDArray[np.float64]] = {
        k: np.array(v, dtype=np.float64) for k, v in player_hist.items()
    }
    rng = np.random.default_rng(2026)
    pos_arr: dict[tuple[str, str], NDArray[np.float64]] = {}
    for k, v in pos_pool.items():
        arr = np.array(v, dtype=np.float64)
        if arr.shape[0] > 400:
            arr = np.asarray(rng.choice(arr, size=400, replace=False), dtype=np.float64)
        pos_arr[k] = arr
    return player_arr, pos_arr


def _get_baseline_ensemble(
    gsis_id: str,
    pos_group: str,
    metric_name: str,
    player_arr: dict[tuple[str, str], NDArray[np.float64]],
    pos_arr: dict[tuple[str, str], NDArray[np.float64]],
) -> NDArray[np.float64]:
    p_hist = player_arr.get((gsis_id, metric_name))
    pool = pos_arr.get((pos_group, metric_name))
    if pool is None or pool.shape[0] == 0:
        fallback = 215.0 if metric_name == "passing_yards" else 35.0
        pool = np.array([fallback * 0.5, fallback, fallback * 1.5], dtype=np.float64)

    if p_hist is None or p_hist.shape[0] == 0:
        return pool
    if p_hist.shape[0] >= 6:
        return p_hist
    weight_rep = max(1, 30 // max(1, int(p_hist.shape[0])))
    tiled_player = np.repeat(p_hist, weight_rep)
    sub_pool = pool[: min(60, int(pool.shape[0]))]
    return np.asarray(np.concatenate([tiled_player, sub_pool]), dtype=np.float64)


def run_walk_forward_backtest(
    pbp: pl.DataFrame,
    schedules: pl.DataFrame,
    rosters_weekly: pl.DataFrame,
    snap_counts: pl.DataFrame | None,
    season: int,
    start_week: int,
    end_week: int,
    n_sims: int = 2_000,
    apply_pregame_inactives: bool = True,
    seed: int = 2026,
) -> WalkForwardReport:
    avail_cols = [c for c in PBP_CANONICAL_COLUMNS if c in pbp.columns]
    pbp_slim = pbp.select(avail_cols) if len(avail_cols) < len(pbp.columns) else pbp

    outcomes = list_completed_games(schedules, pbp_slim, season, start_week, end_week)
    if not outcomes:
        raise ValueError(
            f"No hay partidos finalizados con PBP disponible en temporada {season}, semanas {start_week}..{end_week}."
        )

    weeks_present = sorted({g.week for g in outcomes})

    win_hits: list[float] = []
    win_briers: list[float] = []
    win_loglosses: list[float] = []
    scen_briers_mod: list[float] = []
    scen_briers_base: list[float] = []
    scen_ll_mod: list[float] = []
    scen_ll_base: list[float] = []

    pred_scen_sum: dict[ScoreRegime, float] = {r: 0.0 for r in ALL_REGIMES}
    obs_scen_cnt: dict[ScoreRegime, int] = {r: 0 for r in ALL_REGIMES}
    regime_to_idx = {r: idx for idx, r in enumerate(ALL_REGIMES)}

    records: list[dict[str, Any]] = []
    cond_uncond_crps: list[float] = []
    cond_oracle_crps: list[float] = []
    cond_uncond_mae: list[float] = []
    cond_oracle_mae: list[float] = []

    eval_game_ids = [g.game_id for g in outcomes]
    pbp_eval_by_gid: dict[str, pl.DataFrame] = {
        str(k[0]): sub_df
        for k, sub_df in pbp_slim.filter(pl.col("game_id").is_in(eval_game_ids))
        .partition_by(["game_id"], as_dict=True)
        .items()
    }

    for wk in weeks_present:
        t_wk = time.perf_counter()
        as_of_s, as_of_w = (season, wk - 1) if wk > 1 else (season - 1, 18)

        pbp_pit_ready = ensure_pbp_indicators(
            build_point_in_time_pbp(pbp_slim, as_of_season=as_of_s, as_of_week=as_of_w)
        )
        sched_pit = schedules.filter(
            (pl.col("season") < as_of_s)
            | ((pl.col("season") == as_of_s) & (pl.col("week") <= as_of_w))
        )
        rosters_pit = rosters_weekly.filter(
            (pl.col("season") < as_of_s)
            | ((pl.col("season") == as_of_s) & (pl.col("week") <= as_of_w))
        )

        clim_probs = _compute_historical_scenario_climatology(sched_pit)
        naive_player_arr, naive_pos_arr = _build_naive_player_distributions(pbp_pit_ready, rosters_pit)

        week_games = [g for g in outcomes if g.week == wk]
        for g_idx, game in enumerate(week_games):
            overrides = (
                extract_pregame_inactive_overrides(
                    rosters_weekly, game.season, game.week, game.home_team, game.away_team
                )
                if apply_pregame_inactives
                else {}
            )

            bundle = build_game_parameter_bundle(
                pbp=pbp_pit_ready,
                schedules=schedules,
                rosters_weekly=rosters_pit,
                snap_counts=snap_counts,
                game_id=game.game_id,
                as_of_season=as_of_s,
                as_of_week=as_of_w,
                overrides=overrides,
            )

            sim_out = run_monte_carlo_simulation(
                bundle=bundle,
                n_sims=n_sims,
                seed=seed + wk * 100 + g_idx,
            )
            macro = summarize_matchup_macro(
                sim_out,
                home_team=bundle.home.team_abbr,
                away_team=bundle.away.team_abbr,
            )

            if game.home_score != game.away_score:
                home_won = game.home_score > game.away_score
                denom_no_tie = max(1e-6, macro.home_win_prob + macro.away_win_prob)
                p_home_cond = macro.home_win_prob / denom_no_tie
                pred_home_win = p_home_cond >= 0.5
                win_hits.append(1.0 if (pred_home_win == home_won) else 0.0)
                win_briers.append(compute_binary_brier(p_home_cond, home_won))
                win_loglosses.append(compute_binary_logloss(p_home_cond, home_won))

            for tm_probs, actual_bucket in [
                (macro.home_scenario_probs, game.home_scenario_bucket),
                (macro.away_scenario_probs, game.away_scenario_bucket),
            ]:
                p_vec = [tm_probs[r] for r in ALL_REGIMES]
                act_idx = regime_to_idx[actual_bucket]
                scen_briers_mod.append(compute_multiclass_brier(p_vec, act_idx))
                scen_briers_base.append(compute_multiclass_brier(clim_probs, act_idx))
                scen_ll_mod.append(compute_multiclass_logloss(p_vec, act_idx))
                scen_ll_base.append(compute_multiclass_logloss(clim_probs, act_idx))
                for r in ALL_REGIMES:
                    pred_scen_sum[r] += tm_probs[r]
                obs_scen_cnt[actual_bucket] += 1

            g_pbp_single = pbp_eval_by_gid.get(game.game_id, pbp_slim.head(0))
            actual_df, participants = extract_game_actual_player_stats(g_pbp_single, snap_counts, game)
            act_map: dict[str, dict[str, Any]] = {
                str(r["gsis_id"]): r for r in actual_df.to_dicts()
            }

            ledger_with_bucket = attach_exclusive_scenario_bucket(sim_out.ledger).with_columns([
                (pl.col("receiving_yards") + pl.col("rushing_yards")).alias("scrimmage_yards"),
                (pl.col("receiving_tds") + pl.col("rushing_tds")).alias("skill_tds"),
            ])
            ledger_by_pid: dict[str, pl.DataFrame] = {
                str(k[0]): sub_df
                for k, sub_df in ledger_with_bucket.partition_by(["gsis_id"], as_dict=True).items()
            }

            for tm_bundle, actual_bucket in [
                (bundle.home, game.home_scenario_bucket),
                (bundle.away, game.away_scenario_bucket),
            ]:
                for p_spec in tm_bundle.players:
                    if not p_spec.override.is_active:
                        continue
                    if participants and (p_spec.gsis_id not in participants):
                        continue

                    p_led = ledger_by_pid.get(p_spec.gsis_id)
                    if p_led is None or p_led.is_empty():
                        continue

                    act_row = act_map.get(p_spec.gsis_id, {})
                    pos_grp = "RB" if p_spec.position in {"RB", "FB"} else p_spec.position

                    if pos_grp == "QB":
                        metric_col = "passing_yards"
                        obs_val = safe_float(act_row.get("actual_passing_yards"), 0.0)
                        att_arr = p_led["pass_attempts"].to_numpy().astype(np.float64)
                        mean_att = float(np.mean(att_arr))
                        act_att = int(act_row.get("actual_pass_att") or 0)
                        if mean_att < 5.0 and act_att < 5:
                            continue
                        ptd_arr = p_led["passing_tds"].to_numpy().astype(np.float64)
                        sim_td_prob = float(np.mean(ptd_arr >= 1.0))
                        obs_any_td = int(act_row.get("actual_passing_tds") or 0) >= 1
                    elif pos_grp == "RB":
                        metric_col = "scrimmage_yards"
                        obs_val = safe_float(act_row.get("actual_receiving_yards"), 0.0) + safe_float(
                            act_row.get("actual_rushing_yards"), 0.0
                        )
                        std_arr = p_led["skill_tds"].to_numpy().astype(np.float64)
                        sim_td_prob = float(np.mean(std_arr >= 1.0))
                        obs_any_td = (
                            int(act_row.get("actual_receiving_tds") or 0)
                            + int(act_row.get("actual_rushing_tds") or 0)
                        ) >= 1
                    else:
                        metric_col = "receiving_yards"
                        obs_val = safe_float(act_row.get("actual_receiving_yards"), 0.0)
                        std_arr = p_led["skill_tds"].to_numpy().astype(np.float64)
                        sim_td_prob = float(np.mean(std_arr >= 1.0))
                        obs_any_td = (
                            int(act_row.get("actual_receiving_tds") or 0)
                            + int(act_row.get("actual_rushing_tds") or 0)
                        ) >= 1

                    samples = p_led[metric_col].to_numpy().astype(np.float64)
                    base_samples = _get_baseline_ensemble(
                        p_spec.gsis_id, pos_grp, metric_col, naive_player_arr, naive_pos_arr
                    )

                    crps_m = compute_empirical_crps(samples, obs_val)
                    crps_b = compute_empirical_crps(base_samples, obs_val)
                    p10 = float(np.quantile(samples, 0.10))
                    p50 = float(np.quantile(samples, 0.50))
                    p90 = float(np.quantile(samples, 0.90))
                    base_p50 = float(np.quantile(base_samples, 0.50))

                    records.append({
                        "pos_group": pos_grp,
                        "metric_name": metric_col,
                        "crps_m": crps_m,
                        "crps_b": crps_b,
                        "mae_m": abs(p50 - obs_val),
                        "mae_b": abs(base_p50 - obs_val),
                        "bias": p50 - obs_val,
                        "in_80": 1.0 if (p10 <= obs_val <= p90) else 0.0,
                        "gt_p90": 1.0 if (obs_val > p90) else 0.0,
                        "td_brier": compute_binary_brier(sim_td_prob, obs_any_td),
                    })

                    scen_arr = p_led["scenario_bucket"].to_numpy()
                    mask_cond = scen_arr == actual_bucket.value
                    if int(np.sum(mask_cond)) >= 25:
                        c_samples = samples[mask_cond]
                        c_p50 = float(np.quantile(c_samples, 0.50))
                        cond_uncond_crps.append(crps_m)
                        cond_oracle_crps.append(compute_empirical_crps(c_samples, obs_val))
                        cond_uncond_mae.append(abs(p50 - obs_val))
                        cond_oracle_mae.append(abs(c_p50 - obs_val))

        if len(outcomes) >= 4:
            print(
                f"  -> Semana {wk} auditada ({len(week_games)} partidos) en {time.perf_counter() - t_wk:.2f}s"
            )

    if not records:
        raise ValueError("No se pudieron emparejar jugadores activos con estadisticas reales.")

    pos_summaries: list[PositionCalibrationMetrics] = []
    metric_by_pos = {
        "QB": "passing_yards",
        "RB": "scrimmage_yards",
        "WR": "receiving_yards",
        "TE": "receiving_yards",
    }
    for pg in ("QB", "RB", "WR", "TE"):
        sub_recs = [r for r in records if r["pos_group"] == pg]
        if not sub_recs:
            continue
        cm = float(np.mean([float(r["crps_m"]) for r in sub_recs]))
        cb = float(np.mean([float(r["crps_b"]) for r in sub_recs]))
        pos_summaries.append(
            PositionCalibrationMetrics(
                position_group=pg,
                metric_name=metric_by_pos[pg],
                n_player_games=len(sub_recs),
                crps_model=round(cm, 3),
                crps_baseline=round(cb, 3),
                crps_skill_score=round(compute_skill_score(cm, cb), 4),
                mae_p50_model=round(float(np.mean([float(r["mae_m"]) for r in sub_recs])), 3),
                mae_p50_baseline=round(float(np.mean([float(r["mae_b"]) for r in sub_recs])), 3),
                bias_p50=round(float(np.mean([float(r["bias"]) for r in sub_recs])), 3),
                coverage_p10_p90=round(float(np.mean([float(r["in_80"]) for r in sub_recs])) * 100.0, 2),
                exceed_p90_rate=round(float(np.mean([float(r["gt_p90"]) for r in sub_recs])) * 100.0, 2),
                td_brier_model=round(float(np.mean([float(r["td_brier"]) for r in sub_recs])), 4),
            )
        )

    ov_crps_m = float(np.mean([float(r["crps_m"]) for r in records]))
    ov_crps_b = float(np.mean([float(r["crps_b"]) for r in records]))
    sc_brier_m = float(np.mean(scen_briers_mod))
    sc_brier_b = float(np.mean(scen_briers_base))
    n_team_games = float(max(1, 2 * len(outcomes)))

    u_c = float(np.mean(cond_uncond_crps)) if cond_uncond_crps else ov_crps_m
    o_c = float(np.mean(cond_oracle_crps)) if cond_oracle_crps else ov_crps_m
    u_m = float(np.mean(cond_uncond_mae)) if cond_uncond_mae else 0.0
    o_m = float(np.mean(cond_oracle_mae)) if cond_oracle_mae else 0.0

    return WalkForwardReport(
        season=season,
        start_week=start_week,
        end_week=end_week,
        n_games=len(outcomes),
        n_sims_per_game=n_sims,
        apply_pregame_inactives=apply_pregame_inactives,
        winner_accuracy=round(float(np.mean(win_hits)) * 100.0, 2) if win_hits else 0.0,
        winner_brier=round(float(np.mean(win_briers)), 4) if win_briers else 0.25,
        winner_logloss=round(float(np.mean(win_loglosses)), 4) if win_loglosses else 0.693,
        scenario_brier_model=round(sc_brier_m, 4),
        scenario_brier_baseline=round(sc_brier_b, 4),
        scenario_brier_skill=round(compute_skill_score(sc_brier_m, sc_brier_b), 4),
        scenario_logloss_model=round(float(np.mean(scen_ll_mod)), 4),
        scenario_logloss_baseline=round(float(np.mean(scen_ll_base)), 4),
        scenario_predicted_freq={
            r.value: round((pred_scen_sum[r] / n_team_games) * 100.0, 2) for r in ALL_REGIMES
        },
        scenario_observed_freq={
            r.value: round((float(obs_scen_cnt[r]) / n_team_games) * 100.0, 2) for r in ALL_REGIMES
        },
        overall_player_crps=round(ov_crps_m, 3),
        overall_baseline_crps=round(ov_crps_b, 3),
        overall_crps_skill=round(compute_skill_score(ov_crps_m, ov_crps_b), 4),
        overall_mae_p50=round(float(np.mean([float(r["mae_m"]) for r in records])), 3),
        overall_coverage_80=round(float(np.mean([float(r["in_80"]) for r in records])) * 100.0, 2),
        by_position=tuple(pos_summaries),
        conditional_gain=ScenarioConditionalGain(
            n_qualified_player_games=len(cond_uncond_crps),
            unconditional_crps=round(u_c, 3),
            oracle_scenario_crps=round(o_c, 3),
            crps_gain_yards=round(u_c - o_c, 3),
            unconditional_mae=round(u_m, 3),
            oracle_scenario_mae=round(o_m, 3),
        ),
    )


def check_report_against_saved_baseline(
    report: WalkForwardReport,
    baseline_json_path: Path,
    crps_tolerance: float = 0.05,
    brier_tolerance: float = 0.003,
) -> GateVerdict:
    ref_crps, ref_brier = load_saved_report_metrics(baseline_json_path)
    return evaluate_validation_gate(
        candidate_crps=report.overall_player_crps,
        reference_crps=ref_crps,
        candidate_scenario_brier=report.scenario_brier_model,
        reference_scenario_brier=ref_brier,
        crps_tolerance=crps_tolerance,
        brier_tolerance=brier_tolerance,
    )
"""


TEST_PHASE2A_PY = """
from __future__ import annotations

import polars as pl

from contracts.regimes import ScoreRegime
from models.bundle_builder import build_game_parameter_bundle
from scenarios.aggregator import summarize_players_overall
from simulator.monte_carlo import run_monte_carlo_simulation


def test_recent_qb_starter_beats_benched_veteran_from_prior_weeks() -> None:
    schedules = pl.DataFrame({
        "game_id": ["2026_15_NE_KC"],
        "season": [2026],
        "week": [15],
        "home_team": ["KC"],
        "away_team": ["NE"],
        "roof": ["outdoors"],
        "wind": [4.0],
        "temp": [50.0],
        "spread_line": [7.5],
        "total_line": [44.5],
    })

    rosters = pl.DataFrame({
        "season": [2026] * 9,
        "week": [14] * 9,
        "team": ["KC", "KC", "KC", "KC", "NE", "NE", "NE", "NE", "NE"],
        "gsis_id": [
            "00-KCQB1", "00-KCRB1", "00-KCWR1", "00-KCTE1",
            "00-NEQBOLD", "00-NEQBNEW", "00-NERB1", "00-NEWR1", "00-NETE1",
        ],
        "full_name": [
            "KC Starter QB", "KC RB1", "KC WR1", "KC TE1",
            "NE Benched Vet QB", "NE Current Starter QB", "NE RB1", "NE WR1", "NE TE1",
        ],
        "position": ["QB", "RB", "WR", "TE", "QB", "QB", "RB", "WR", "TE"],
        "status": ["ACT"] * 9,
    })

    rows: list[dict[str, object]] = []
    pid = 1
    for wk in range(1, 7):
        for i in range(30):
            rows.append({
                "game_id": f"2026_{wk:02d}_MOCK",
                "play_id": pid,
                "drive": 1,
                "season": 2026,
                "week": wk,
                "posteam": "NE",
                "defteam": "KC",
                "play_type": "pass",
                "qb_dropback": 1,
                "sack": 0,
                "qb_scramble": 0,
                "qb_kneel": 0,
                "qb_spike": 0,
                "two_point_attempt": 0,
                "complete_pass": 1 if i % 2 == 0 else 0,
                "yards_gained": 7.5 if i % 2 == 0 else 0.0,
                "pass_touchdown": 0,
                "rush_touchdown": 0,
                "score_differential": -3,
                "roof": "outdoors",
                "wind": 5.0,
                "yardline_100": 60,
                "game_seconds_remaining": 1800.0,
                "passer_player_id": "00-NEQBOLD",
                "receiver_player_id": "00-NEWR1",
                "rusher_player_id": None,
            })
            pid += 1

    for wk in (13, 14):
        for i in range(32):
            rows.append({
                "game_id": f"2026_{wk:02d}_MOCK_NE",
                "play_id": pid,
                "drive": 1,
                "season": 2026,
                "week": wk,
                "posteam": "NE",
                "defteam": "KC",
                "play_type": "pass" if i < 24 else "run",
                "qb_dropback": 1 if i < 24 else 0,
                "sack": 0,
                "qb_scramble": 0,
                "qb_kneel": 0,
                "qb_spike": 0,
                "two_point_attempt": 0,
                "complete_pass": 1 if (i < 24 and i % 3 != 0) else 0,
                "yards_gained": 12.5 if (i < 24 and i % 3 != 0) else (4.2 if i >= 24 else 0.0),
                "pass_touchdown": 1 if i == 5 else 0,
                "rush_touchdown": 0,
                "score_differential": 0,
                "roof": "outdoors",
                "wind": 4.0,
                "yardline_100": 15 if i == 5 else 55,
                "game_seconds_remaining": 2400.0 - float(i) * 26.0,
                "passer_player_id": "00-NEQBNEW" if i < 24 else None,
                "receiver_player_id": "00-NEWR1" if i < 24 else None,
                "rusher_player_id": "00-NERB1" if i >= 24 else None,
            })
            pid += 1

        for i in range(30):
            rows.append({
                "game_id": f"2026_{wk:02d}_MOCK_KC",
                "play_id": pid,
                "drive": 2,
                "season": 2026,
                "week": wk,
                "posteam": "KC",
                "defteam": "NE",
                "play_type": "pass" if i < 18 else "run",
                "qb_dropback": 1 if i < 18 else 0,
                "sack": 0,
                "qb_scramble": 0,
                "qb_kneel": 0,
                "qb_spike": 0,
                "two_point_attempt": 0,
                "complete_pass": 1 if (i < 18 and i % 3 != 0) else 0,
                "yards_gained": 11.5 if (i < 18 and i % 3 != 0) else (4.5 if i >= 18 else 0.0),
                "pass_touchdown": 0,
                "rush_touchdown": 0,
                "score_differential": 3,
                "roof": "outdoors",
                "wind": 4.0,
                "yardline_100": 50,
                "game_seconds_remaining": 2400.0 - float(i) * 27.0,
                "passer_player_id": "00-KCQB1" if i < 18 else None,
                "receiver_player_id": "00-KCWR1" if i < 18 else None,
                "rusher_player_id": "00-KCRB1" if i >= 18 else None,
            })
            pid += 1

    pbp = pl.DataFrame(rows)
    bundle = build_game_parameter_bundle(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        game_id="2026_15_NE_KC",
        as_of_season=2026,
        as_of_week=14,
    )

    ne_qbs = [p for p in bundle.away.players if p.position == "QB"]
    assert ne_qbs[0].gsis_id == "00-NEQBNEW"

    eff_new = ne_qbs[0].efficiency_by_regime[ScoreRegime.TIED]
    eff_old = ne_qbs[1].efficiency_by_regime[ScoreRegime.TIED]
    assert eff_new.yards_per_catch_mean > eff_old.yards_per_catch_mean + 1.0

    sim = summarize_players_overall(run_monte_carlo_simulation(bundle, n_sims=400, seed=11).ledger)
    att_new = float(sim.filter(pl.col("gsis_id") == "00-NEQBNEW").to_dicts()[0]["pass_att_mean"])
    att_old = float(sim.filter(pl.col("gsis_id") == "00-NEQBOLD").to_dicts()[0]["pass_att_mean"])
    assert att_new > 25.0
    assert att_old == 0.0
"""


FILES_TO_WRITE: dict[str, str] = {
    "src/features/point_in_time.py": POINT_IN_TIME_V2,
    "src/models/common.py": MODELS_COMMON_V2,
    "src/models/m2_usage_shares.py": M2_USAGE_SHARES_V2,
    "src/models/m3_efficiency.py": M3_EFFICIENCY_V2,
    "src/models/bundle_builder.py": BUNDLE_BUILDER_V2,
    "src/simulator/monte_carlo.py": MONTE_CARLO_V2,
    "src/evaluation/walk_forward.py": EVAL_WALK_FORWARD_V2,
    "tests/test_phase2a_calibration.py": TEST_PHASE2A_PY,
}


def main() -> None:
    root = detect_project_root()
    for rel_path, content in FILES_TO_WRITE.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        clean_text = textwrap.dedent(content).lstrip("\n")
        target.write_text(clean_text, encoding="utf-8")
        print(f"  [ACTUALIZADO] {target.relative_to(root)}")

    print(f"\n[EXITO] Fase 2A instalada correctamente (src/contracts/ intacto) en: {root}")


if __name__ == "__main__":
    main()