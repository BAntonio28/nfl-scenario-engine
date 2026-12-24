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
