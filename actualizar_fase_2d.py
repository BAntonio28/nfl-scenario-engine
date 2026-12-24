# Archivo: actualizar_fase_2d.py
"""
Instalador automatico de la Fase 2D (Calibracion Quirurgica de QB: Throwaways + Sin Doble Conteo + Game-Plan Tilt).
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


M3_EFFICIENCY_V2D = """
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
    "WR": {"catch": 0.625, "ypc_pass": 12.5, "shape": 1.65, "ypc_rush": 5.2, "rush_sd": 4.5, "rz_ptd": 0.21, "rz_rtd": 0.14},
    "TE": {"catch": 0.685, "ypc_pass": 10.5, "shape": 2.10, "ypc_rush": 3.5, "rush_sd": 2.2, "rz_ptd": 0.24, "rz_rtd": 0.18},
    "RB": {"catch": 0.765, "ypc_pass": 7.7, "shape": 1.90, "ypc_rush": 4.3, "rush_sd": 3.4, "rz_ptd": 0.15, "rz_rtd": 0.18},
    "FB": {"catch": 0.750, "ypc_pass": 6.6, "shape": 2.40, "ypc_rush": 3.3, "rush_sd": 2.0, "rz_ptd": 0.18, "rz_rtd": 0.22},
    "QB": {"catch": 0.648, "ypc_pass": 11.1, "shape": 1.95, "ypc_rush": 4.7, "rush_sd": 3.8, "rz_ptd": 0.19, "rz_rtd": 0.19},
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

    # Linea base historica de pasadores del propio equipo para evitar doble conteo QB * Receptor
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

        if w_comp >= 10.0:
            emp_mean = w_rec_yds / w_comp
            emp_var = max(9.0, (w_rec_sq / w_comp) - (emp_mean ** 2))
            emp_shape = clamp((emp_mean ** 2) / emp_var, 0.85, 5.0)
            shape_pass = (w_comp * emp_shape + 15.0 * pri["shape"]) / (w_comp + 15.0)
        else:
            shape_pass = pri["shape"]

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
                emp_catch = (
                    emp_base_catch
                    * reg_catch_adj
                    * def_mods.def_catch_rate_mult
                    * def_mods.weather_catch_mult
                    * ov.efficiency_multiplier
                )
                emp_ypc = (
                    emp_base_ypc
                    * reg_ypc_adj
                    * def_mods.def_yards_per_catch_mult
                    * def_mods.weather_ypc_pass_mult
                    * ov.efficiency_multiplier
                )
                if use_lgbm and weekly_ctx is not None and context_meta is not None:
                    ctx_c, ctx_y = weekly_ctx.predict_contextual_catch_and_ypc(p.position, regime, context_meta)
                    lgbm_catch = (ctx_c + shrunk_cpoe) * def_mods.def_catch_rate_mult * ov.efficiency_multiplier
                    lgbm_ypc = max(2.0, (ctx_y + shrunk_yoe) * def_mods.def_yards_per_catch_mult * ov.efficiency_multiplier)
                    eff_catch = clamp(0.55 * lgbm_catch + 0.45 * emp_catch, 0.05, 0.95)
                    eff_ypc_pass = max(1.5, 0.55 * lgbm_ypc + 0.45 * emp_ypc)
                else:
                    eff_catch = clamp(emp_catch, 0.05, 0.95)
                    eff_ypc_pass = max(1.5, emp_ypc)

                eff_ypc_pass = 0.88 * eff_ypc_pass + 0.12 * pri["ypc_pass"]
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


BUNDLE_BUILDER_V2D = """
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


MONTE_CARLO_V2D = """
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

    gp_pass_tilt = np.zeros(2, dtype=np.float64)
    pass_day_mult = np.ones(2, dtype=np.float64)
    rush_day_mult = np.ones(2, dtype=np.float64)
    rz_finish_mult = np.ones(2, dtype=np.float64)
    qb_exit_sec = np.zeros(2, dtype=np.float64)
    player_tgt_tilt = np.ones((2, max_p), dtype=np.float64)
    player_car_tilt = np.ones((2, max_p), dtype=np.float64)

    for sim in range(n_sims):
        for t in range(2):
            gp_val = np.random.normal(0.0, 0.065)
            gp_pass_tilt[t] = min(0.15, max(-0.15, gp_val))

            pd_val = np.random.normal(1.0, 0.115)
            rd_val = np.random.normal(1.0, 0.125)
            rz_val = np.random.normal(1.0, 0.145)
            pass_day_mult[t] = min(1.36, max(0.70, pd_val))
            rush_day_mult[t] = min(1.38, max(0.68, rd_val))
            rz_finish_mult[t] = min(1.40, max(0.66, rz_val))

            if np.random.random() < 0.028:
                qb_exit_sec[t] = np.random.uniform(700.0, 2900.0)
            else:
                qb_exit_sec[t] = -1.0

            for i in range(n_team_players[t]):
                pt_val = np.random.normal(1.0, 0.20)
                pc_val = np.random.normal(1.0, 0.18)
                player_tgt_tilt[t, i] = min(1.62, max(0.48, pt_val))
                player_car_tilt[t, i] = min(1.55, max(0.50, pc_val))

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
                if (not is_ot) and sec_rem < 540.0 and diff <= -9 and ydstogo <= 7.0 and yardline <= 68.0:
                    go_for_it = True
                if (not is_ot) and sec_rem < 300.0 and diff < 0:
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
            pass_prob = min(0.90, max(0.14, tactics[pos, reg, 1] + gp_pass_tilt[pos]))
            sack_prob = tactics[pos, reg, 2]
            scr_prob = tactics[pos, reg, 3]

            pace_mult = 1.22
            oob_bonus = 0.0
            shell_catch_boost = 1.0
            sit_pass = pass_prob

            if not is_ot:
                elapsed_frac = (3600.0 - sec_rem) / 3600.0
                if diff <= -9:
                    pace_mult = 0.98 - 0.28 * elapsed_frac
                    oob_bonus = 0.17 * elapsed_frac
                    sit_pass = min(0.91, sit_pass + 0.15 * elapsed_frac)
                    if yardline > 20.0 and sec_rem < 2400.0:
                        shell_catch_boost = 1.08
                elif diff <= -1 and sec_rem < 1150.0:
                    late_u = (1150.0 - sec_rem) / 1150.0
                    pace_mult = 1.08 - 0.25 * late_u
                    oob_bonus = 0.13 * late_u
                    sit_pass = min(0.89, sit_pass + 0.12 * late_u)
                    if yardline > 24.0:
                        shell_catch_boost = 1.04
                elif diff >= 9:
                    pace_mult = 1.24 + 0.30 * elapsed_frac
                    sit_pass = max(0.14, sit_pass - 0.25 * elapsed_frac)
                elif diff >= 1 and sec_rem < 450.0:
                    pace_mult = 1.37
                    sit_pass = max(0.18, sit_pass - 0.18)

            inbounds_clock = base_pace * pace_mult

            if down == 3 and ydstogo >= 5.0:
                sit_pass = min(0.93, sit_pass + 0.18)
            elif down == 1 and abs(ydstogo - 10.0) < 0.5:
                sit_pass = max(0.15, sit_pass - 0.05)
            elif down >= 3 and ydstogo <= 2.0:
                sit_pass = max(0.15, sit_pass - 0.12)

            team_n = n_team_players[pos]
            first_qb = -1
            second_qb = -1
            for i in range(team_n):
                if is_active[pos, i] and max_qtr[pos, i] >= qtr and is_qb[pos, i]:
                    if first_qb < 0:
                        first_qb = i
                    elif second_qb < 0:
                        second_qb = i
                        break

            qb_idx = first_qb
            if second_qb >= 0 and (not is_ot):
                if (qb_exit_sec[pos] > 0.0 and sec_rem <= qb_exit_sec[pos]) or (
                    sec_rem < 300.0 and abs(diff) >= 25
                ):
                    qb_idx = second_qb

            scale_tm = off_scale[pos]
            pd_tm = pass_day_mult[pos]
            rd_tm = rush_day_mult[pos]

            qb_cp_mult = 1.0
            qb_ypc_mult = 1.0
            qb_rz_mult = 1.0
            if qb_idx >= 0:
                qb_cp_mult = (max(0.42, eff[pos, reg, qb_idx, 0]) / 0.648) ** 0.75
                qb_ypc_mult = (max(6.5, eff[pos, reg, qb_idx, 1]) / 11.1) ** 0.75
                qb_rz_mult = (max(0.06, eff[pos, reg, qb_idx, 5]) / 0.19) ** 0.60

            is_rz = yardline <= 20.0
            yds_gained = 0.0
            clock_run = inbounds_clock
            turnover = False
            scored_td = False

            if np.random.random() < sit_pass:
                u_db = np.random.random()
                eff_sack_p = min(0.26, sack_prob / max(0.65, scale_tm ** 0.35))
                if u_db < eff_sack_p:
                    yds_gained = -max(1.0, np.random.normal(6.8, 2.5))
                    clock_run = inbounds_clock * np.random.uniform(0.92, 1.12)
                    if np.random.random() < (0.025 / max(0.70, scale_tm)):
                        turnover = True
                elif u_db < eff_sack_p + scr_prob:
                    yds_gained = max(-1.0, np.random.normal(6.5 * ((scale_tm * rd_tm) ** 0.50), 4.0))
                    clock_run = inbounds_clock * np.random.uniform(0.85, 1.08)
                    if qb_idx >= 0:
                        out_stats[sim, pos, qb_idx, 4] += 1.0
                        actual_yds = min(yardline, yds_gained)
                        if actual_yds >= yardline - 0.01 or (
                            is_rz
                            and yardline <= 10.0
                            and np.random.random() < 0.08 * (scale_tm ** 1.10) * rd_tm * rz_finish_mult[pos]
                        ):
                            actual_yds = yardline
                            scored_td = True
                        out_stats[sim, pos, qb_idx, 5] += np.float32(actual_yds)
                        if scored_td:
                            out_stats[sim, pos, qb_idx, 6] += 1.0
                else:
                    if qb_idx >= 0:
                        out_stats[sim, pos, qb_idx, 7] += 1.0

                    throwaway_p = min(0.14, max(0.035, 0.044 + 0.32 * eff_sack_p))
                    if np.random.random() < throwaway_p:
                        yds_gained = 0.0
                        clock_run = np.random.uniform(4.8, 7.6)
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

                        if np.random.random() < (0.024 / max(0.62, (scale_tm ** 0.55) * qb_cp_mult)):
                            if qb_idx >= 0:
                                out_stats[sim, pos, qb_idx, 11] += 1.0
                            if (not is_ot) and np.random.random() < 0.07:
                                pts_def = 7 if np.random.random() < 0.94 else 6
                                if pos == 0:
                                    score_1 += pts_def
                                else:
                                    score_0 += pts_def
                                sec_rem -= 10.0
                                yardline = 75.0
                                down = 1
                                ydstogo = 10.0
                                continue
                            turnover = True
                            clock_run = 8.0
                        else:
                            catch_p = min(
                                0.93,
                                eff[pos, reg, rec_idx, 0]
                                * qb_cp_mult
                                * shell_catch_boost
                                * (scale_tm ** 0.14)
                                * (pd_tm ** 0.30),
                            )
                            if np.random.random() < catch_p:
                                ypc_mean = (
                                    eff[pos, reg, rec_idx, 1]
                                    * qb_ypc_mult
                                    * (scale_tm ** 0.32)
                                    * (pd_tm ** 0.76)
                                )
                                ypc_shape = eff[pos, reg, rec_idx, 2]
                                theta = max(0.5, ypc_mean / max(0.5, ypc_shape))
                                raw_rec_yds = np.random.gamma(ypc_shape, theta) - 0.15
                                if raw_rec_yds < -2.0:
                                    raw_rec_yds = -2.0

                                actual_yds = min(yardline, raw_rec_yds)
                                rz_td_p = (
                                    eff[pos, reg, rec_idx, 5]
                                    * qb_rz_mult
                                    * (scale_tm ** 1.15)
                                    * (pd_tm ** 0.50)
                                    * rz_finish_mult[pos]
                                )
                                if actual_yds >= yardline - 0.01 or (
                                    is_rz and yardline <= 14.0 and np.random.random() < rz_td_p * 0.45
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
                                    clock_run = np.random.uniform(7.2, 12.8)
                                else:
                                    clock_run = inbounds_clock * np.random.uniform(0.92, 1.15)
                            else:
                                yds_gained = 0.0
                                clock_run = np.random.uniform(4.8, 8.0)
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

                ypr_mean = eff[pos, reg, rus_idx, 3] * (scale_tm ** 0.50) * (rd_tm ** 0.72)
                ypr_sd = eff[pos, reg, rus_idx, 4]
                if np.random.random() < 0.08:
                    raw_rush = ypr_mean + np.random.exponential(max(2.8, ypr_sd * 1.5))
                else:
                    raw_rush = np.random.normal(ypr_mean * 0.82, max(1.4, ypr_sd * 0.76))
                if raw_rush < -4.0:
                    raw_rush = -4.0

                actual_yds = min(yardline, raw_rush)
                rz_rtd_p = (
                    eff[pos, reg, rus_idx, 6]
                    * (scale_tm ** 1.15)
                    * (rd_tm ** 0.50)
                    * rz_finish_mult[pos]
                )
                if actual_yds >= yardline - 0.01 or (
                    is_rz and yardline <= 10.0 and np.random.random() < rz_rtd_p * 0.47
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

    warmup_n = min(1_200, max(500, n_sims // 4))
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
            min(1.48, max(0.58, (target_h / raw_h) ** 0.70)),
            min(1.48, max(0.58, (target_a / raw_a) ** 0.70)),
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


TEST_PHASE2D_PY = """
from __future__ import annotations

import polars as pl
import pytest

from contracts.bundle import AvailabilityOverride
from contracts.regimes import ScoreRegime
from models.bundle_builder import build_game_parameter_bundle
from scenarios.aggregator import summarize_players_overall
from simulator.monte_carlo import run_monte_carlo_simulation


def test_qb_throwaways_no_double_counting_and_spread_calibration() -> None:
    schedules = pl.DataFrame({
        "game_id": ["2026_16_BUF_KC"],
        "season": [2026],
        "week": [16],
        "home_team": ["KC"],
        "away_team": ["BUF"],
        "home_qb_id": ["00-KCQB1"],
        "away_qb_id": ["00-BFQB1"],
        "roof": ["outdoors"],
        "wind": [4.0],
        "temp": [50.0],
        "spread_line": [3.0],
        "total_line": [46.5],
    })

    rosters = pl.DataFrame({
        "season": [2026] * 10,
        "week": [15] * 10,
        "team": ["KC", "KC", "KC", "KC", "KC", "BUF", "BUF", "BUF", "BUF", "BUF"],
        "gsis_id": [
            "00-KCQB1", "00-KCQB2", "00-KCRB1", "00-KCWR1", "00-KCTE1",
            "00-BFQB1", "00-BFQB2", "00-BFRB1", "00-BFWR1", "00-BFTE1",
        ],
        "full_name": [
            "KC Elite QB1", "KC Weak QB2", "KC RB1", "KC WR1", "KC TE1",
            "BUF QB1", "BUF QB2", "BUF RB1", "BUF WR1", "BUF TE1",
        ],
        "position": ["QB", "QB", "RB", "WR", "TE", "QB", "QB", "RB", "WR", "TE"],
        "status": ["ACT"] * 10,
    })

    rows: list[dict[str, object]] = []
    pid = 1
    for wk in range(10, 16):
        for tm, opp, qb, rb, wr, te in [
            ("KC", "BUF", "00-KCQB1", "00-KCRB1", "00-KCWR1", "00-KCTE1"),
            ("BUF", "KC", "00-BFQB1", "00-BFRB1", "00-BFWR1", "00-BFTE1"),
        ]:
            for i in range(38):
                is_pass = i < 24
                is_comp = is_pass and ((i % 4 != 0) if tm == "KC" else (i % 3 != 0))
                yds = (13.8 if tm == "KC" else 11.0) if is_comp else (4.3 if not is_pass else 0.0)
                rows.append({
                    "game_id": f"2026_{wk:02d}_{tm}",
                    "play_id": pid,
                    "drive": 1 + (i // 8),
                    "qtr": 1 + (i // 10),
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
                    "yards_gained": yds,
                    "pass_touchdown": 1 if (is_comp and i == 5) else 0,
                    "rush_touchdown": 0,
                    "score_differential": 0,
                    "roof": "outdoors",
                    "wind": 4.0,
                    "temp": 52.0,
                    "yardline_100": 14 if i == 5 else 55,
                    "game_seconds_remaining": max(10.0, 3600.0 - float(i) * 26.0),
                    "passer_player_id": qb if is_pass else None,
                    "receiver_player_id": (wr if i % 2 == 0 else te) if is_pass else None,
                    "rusher_player_id": rb if not is_pass else None,
                })
                pid += 1

    pbp = pl.DataFrame(rows, infer_schema_length=None)
    bundle = build_game_parameter_bundle(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        game_id="2026_16_BUF_KC",
        as_of_season=2026,
        as_of_week=15,
    )

    kc_qbs = {p.gsis_id: p for p in bundle.home.players if p.position == "QB"}
    qb1_ypc = kc_qbs["00-KCQB1"].efficiency_by_regime[ScoreRegime.TIED].yards_per_catch_mean
    qb2_ypc = kc_qbs["00-KCQB2"].efficiency_by_regime[ScoreRegime.TIED].yards_per_catch_mean
    assert pytest.approx(qb1_ypc, abs=0.45) == 11.1
    assert qb2_ypc < qb1_ypc

    sim_out = run_monte_carlo_simulation(bundle, n_sims=1_000, seed=2026)
    kc_led = sim_out.ledger.filter(pl.col("team_abbr") == "KC")
    tot_qb_att = float(kc_led.filter(pl.col("position") == "QB")["pass_attempts"].sum())
    tot_rec_tgt = float(kc_led["targets"].sum())
    assert tot_qb_att > tot_rec_tgt * 1.03

    overall = summarize_players_overall(sim_out.ledger)
    qb1_row = overall.filter(pl.col("gsis_id") == "00-KCQB1").to_dicts()[0]
    spread_p90_p10 = float(qb1_row["pass_yds_p90"]) - float(qb1_row["pass_yds_p10"])
    assert spread_p90_p10 >= 145.0

    bundle_no_qb1 = build_game_parameter_bundle(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        game_id="2026_16_BUF_KC",
        as_of_season=2026,
        as_of_week=15,
        overrides={"00-KCQB1": AvailabilityOverride(is_active=False)},
    )
    ov_no_qb1 = summarize_players_overall(run_monte_carlo_simulation(bundle_no_qb1, n_sims=1_000, seed=2026).ledger)
    wr1_with_qb1 = float(overall.filter(pl.col("gsis_id") == "00-KCWR1").to_dicts()[0]["rec_yds_p50"])
    wr1_with_qb2 = float(ov_no_qb1.filter(pl.col("gsis_id") == "00-KCWR1").to_dicts()[0]["rec_yds_p50"])
    assert wr1_with_qb2 < wr1_with_qb1
"""


FILES_TO_WRITE: dict[str, str] = {
    "src/models/m3_efficiency.py": M3_EFFICIENCY_V2D,
    "src/models/bundle_builder.py": BUNDLE_BUILDER_V2D,
    "src/simulator/monte_carlo.py": MONTE_CARLO_V2D,
    "tests/test_phase2d_qb_calibration.py": TEST_PHASE2D_PY,
}


def main() -> None:
    root = detect_project_root()
    for rel_path, content in FILES_TO_WRITE.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        clean_text = textwrap.dedent(content).lstrip("\n")
        target.write_text(clean_text, encoding="utf-8")
        print(f"  [ACTUALIZADO] {target.relative_to(root)}")

    print(f"\n[EXITO] Fase 2D (Calibracion Quirurgica de QB) instalada en: {root}")


if __name__ == "__main__":
    main()