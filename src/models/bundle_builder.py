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


def _raw_build_game_parameter_bundle(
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

from models.scheme_matchup_4b import compute_and_register_scheme_context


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
    _raw_bundle = _raw_build_game_parameter_bundle(pbp, schedules, rosters_weekly, game_id, as_of_season, as_of_week, snap_counts, overrides, half_life_weeks, weekly_ctx, use_pregame_lineup)
    return compute_and_register_scheme_context(
        pbp,
        _raw_bundle,
        as_of_season=as_of_season,
        as_of_week=as_of_week,
    )
