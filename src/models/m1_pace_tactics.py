from __future__ import annotations

import math
from typing import Any
import polars as pl

from contracts.bundle import GameContextMeta, RegimeTacticalProfile
from contracts.regimes import ALL_REGIMES, ScoreRegime
from models.common import (
    clamp,
    ensure_pbp_indicators,
    hierarchical_mean_shrinkage,
    hierarchical_prob_shrinkage,
    normalize_team_abbr,
    safe_float,
)
from models.lgbm_models import WeeklyModelContext, attach_pace_once
from models.m4_defense_context import DefensiveContextModifiers

DEFAULT_PACE_BY_REGIME: dict[ScoreRegime, float] = {
    ScoreRegime.BLOWOUT_WIN: 30.8,
    ScoreRegime.CLOSE_WIN: 28.2,
    ScoreRegime.TIED: 26.8,
    ScoreRegime.CLOSE_LOSS: 24.8,
    ScoreRegime.BLOWOUT_LOSS: 23.0,
}

DEFAULT_PASS_PROB_BY_REGIME: dict[ScoreRegime, float] = {
    ScoreRegime.BLOWOUT_WIN: 0.44,
    ScoreRegime.CLOSE_WIN: 0.54,
    ScoreRegime.TIED: 0.57,
    ScoreRegime.CLOSE_LOSS: 0.64,
    ScoreRegime.BLOWOUT_LOSS: 0.73,
}


def estimate_team_tactics(
    pbp_pit: pl.DataFrame,
    team_abbr: str,
    def_mods: DefensiveContextModifiers,
    prior_plays_regime: float = 45.0,
    context_meta: GameContextMeta | None = None,
    weekly_ctx: WeeklyModelContext | None = None,
) -> dict[ScoreRegime, RegimeTacticalProfile]:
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

    if weekly_ctx is not None and weekly_ctx.league_m1_all:
        lg_all = weekly_ctx.league_m1_all
        lg_by_reg = weekly_ctx.league_m1_by_reg
        tm_df = weekly_ctx.pbp_by_off_team.get(team, pl.DataFrame())
    else:
        df = attach_pace_once(ensure_pbp_indicators(pbp_pit))
        lg_all = df.select(agg_exprs).to_dicts()[0]
        lg_by_reg = {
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
        else 26.8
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

        emp_pass_prob = hierarchical_prob_shrinkage(
            obs_success_w=safe_float(tm_r.get("w_db"), 0.0),
            obs_total_w=safe_float(tm_r.get("w_plays"), 0.0),
            entity_all_prob=tm_pass_all,
            league_all_prob=lg_pass_all,
            league_regime_prob=lg_r_pass,
            prior_strength=prior_plays_regime,
            logit_shift=def_mods.wind_pass_logit_shift + funnel_logit,
        )

        if weekly_ctx is not None and weekly_ctx.lgbm_enabled and context_meta is not None:
            exp_lgbm = weekly_ctx.predict_expected_pass_rate(regime, context_meta)
            base_proe = weekly_ctx.team_proe_all.get(team, 0.0)
            reg_w_proe, reg_w_n = weekly_ctx.team_proe_by_regime.get((team, regime.value), (0.0, 0.0))
            shrunk_reg_proe = (reg_w_proe + 45.0 * base_proe) / (reg_w_n + 45.0)
            funnel_p_shift = 0.22 * (def_mods.def_yards_per_catch_mult - def_mods.def_yards_per_carry_mult)
            lgbm_pass_prob = clamp(exp_lgbm + shrunk_reg_proe + funnel_p_shift, 0.18, 0.88)
            pass_prob = 0.65 * lgbm_pass_prob + 0.35 * emp_pass_prob
        else:
            pass_prob = emp_pass_prob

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
