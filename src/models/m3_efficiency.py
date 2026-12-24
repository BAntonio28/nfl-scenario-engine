from __future__ import annotations

import math
from typing import Any
import polars as pl

from contracts.bundle import AvailabilityOverride, GameContextMeta, PlayerEfficiencyProfile
from contracts.regimes import ALL_REGIMES, ScoreRegime
from models.common import clamp, ensure_pbp_indicators, normalize_team_abbr, safe_float
from models.lgbm_models import WeeklyModelContext, _precompute_m3_player_caches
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
    if weekly_ctx is not None and (weekly_ctx.rec_stats_by_player or weekly_ctx.qb_stats_by_player or weekly_ctx.rush_stats_by_player):
        rec_stats = weekly_ctx.rec_stats_by_player
        qb_pass_stats = weekly_ctx.qb_stats_by_player
        rush_stats = weekly_ctx.rush_stats_by_player
        tm_qb_map = weekly_ctx.team_hist_qb_pass_agg
        df_fallback: pl.DataFrame | None = None
    else:
        df_fallback = weekly_ctx.pbp_ready if weekly_ctx is not None else ensure_pbp_indicators(pbp_pit)
        rec_stats, qb_pass_stats, rush_stats, tm_qb_map = _precompute_m3_player_caches(df_fallback)

    qb_ids = [p.gsis_id for p in usage_players if p.position == "QB"]
    team_hist_qb_catch = 0.648
    team_hist_qb_ypc = 11.1
    team_hist_qb_rz = 0.19

    norm_tm: str | None = normalize_team_abbr(team_abbr) if team_abbr else None
    if norm_tm is None and qb_ids:
        src_df = weekly_ctx.pbp_ready if weekly_ctx is not None else (df_fallback if df_fallback is not None else ensure_pbp_indicators(pbp_pit))
        if "posteam_norm" in src_df.columns and "clean_passer_id" in src_df.columns:
            tm_cand = (
                src_df.filter(pl.col("clean_passer_id").is_in(qb_ids))
                .group_by("posteam_norm")
                .agg(pl.col("recency_weight").sum().alias("w"))
                .sort("w", descending=True)
            )
            if not tm_cand.is_empty():
                norm_tm = str(tm_cand.to_dicts()[0]["posteam_norm"])

    if norm_tm is not None and norm_tm in tm_qb_map:
        tm_agg = tm_qb_map[norm_tm]
        wt = safe_float(tm_agg.get("wt"))
        wc = safe_float(tm_agg.get("wc"))
        wy = safe_float(tm_agg.get("wy"))
        wrz = safe_float(tm_agg.get("wrz"))
        wtd = safe_float(tm_agg.get("wtd"))
        team_hist_qb_catch = (wc + 55.0 * 0.648) / (wt + 55.0)
        team_hist_qb_ypc = max(6.0, (wy + 45.0 * 11.1) / (wc + 45.0))
        team_hist_qb_rz = (wtd + 22.0 * 0.19) / (wrz + 22.0)

    use_lgbm = bool(weekly_ctx is not None and weekly_ctx.lgbm_enabled and context_meta is not None)
    out: dict[str, dict[ScoreRegime, PlayerEfficiencyProfile]] = {}

    for p in usage_players:
        pri = POS_DEFAULT_PRIORS.get(p.position, POS_DEFAULT_PRIORS["WR"])
        rs: dict[str, Any] = qb_pass_stats.get(p.gsis_id, {}) if p.position == "QB" else rec_stats.get(p.gsis_id, {})
        ru: dict[str, Any] = rush_stats.get(p.gsis_id, {})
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
                wc_q, wn_c = weekly_ctx.qb_cpoe_map.get(p.gsis_id, (0.0, 0.0))
                wy_q, wn_y = weekly_ctx.qb_yoe_map.get(p.gsis_id, (0.0, 0.0))
                shrunk_cpoe = wc_q / (wn_c + 65.0)
                shrunk_yoe = wy_q / (wn_y + 55.0)
            else:
                wc_r, wn_c = weekly_ctx.rec_croe_map.get(p.gsis_id, (0.0, 0.0))
                wy_r, wn_y = weekly_ctx.rec_yoe_map.get(p.gsis_id, (0.0, 0.0))
                shrunk_cpoe = wc_r / (wn_c + 26.0)
                shrunk_yoe = wy_r / (wn_y + 22.0)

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
