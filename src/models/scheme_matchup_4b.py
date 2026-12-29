from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, TypeVar, cast
import polars as pl

from contracts.bundle import GameParameterBundle
from contracts.regimes import ScoreRegime
from models.common import clamp, normalize_team_abbr, polars_norm_team_expr, safe_float

_T = TypeVar('_T')

_PLAYOFF_UI_OVERRIDE: bool | None = None


def set_playoff_mode_override(enabled: bool | None) -> None:
    global _PLAYOFF_UI_OVERRIDE
    _PLAYOFF_UI_OVERRIDE = enabled


def is_playoff_mode_active(week: int) -> bool:
    if _PLAYOFF_UI_OVERRIDE is not None:
        return _PLAYOFF_UI_OVERRIDE
    return int(week) >= 19


@dataclass(frozen=True)
class TeamSchemeVector:
    team_abbr: str
    off_pressure_allowed: float
    def_pressure_forced: float
    def_explosive_pass_allowed: float
    def_yac_per_rec_allowed: float
    off_stuff_rate: float
    def_stuff_forced: float
    coach_4th_go_rate: float


@dataclass(frozen=True)
class PlayerRouteGeometry:
    gsis_id: str
    targets: float
    adot: float
    yac_share: float


@dataclass(frozen=True)
class GameSchemeModifiers:
    game_id: str
    playoff_mode: bool
    away_qb_scheme_mult: float
    home_qb_scheme_mult: float
    away_pressure_mismatch: float
    home_pressure_mismatch: float
    player_rec_scheme_mult: dict[str, float]
    player_rush_scheme_mult: dict[str, float]


_WEEKLY_SCHEME_CACHE: dict[
    tuple[int, int, int],
    tuple[dict[str, TeamSchemeVector], dict[str, PlayerRouteGeometry]],
] = {}
_GAME_MODIFIERS_REGISTRY: dict[str, GameSchemeModifiers] = {}


def get_registered_game_scheme_modifiers(game_id: str) -> GameSchemeModifiers | None:
    return _GAME_MODIFIERS_REGISTRY.get(game_id)


def _replace_obj(obj: _T, **changes: Any) -> _T:
    raw: object = obj
    copy_fn = getattr(raw, 'model_copy', None)
    if callable(copy_fn):
        return cast(_T, copy_fn(update=changes))
    if dataclasses.is_dataclass(raw) and not isinstance(raw, type):
        return cast(_T, dataclasses.replace(raw, **changes))
    return obj


def _compute_weekly_pit_vectors(
    pbp: pl.DataFrame,
    as_of_season: int,
    as_of_week: int,
) -> tuple[dict[str, TeamSchemeVector], dict[str, PlayerRouteGeometry]]:
    cache_key = (int(as_of_season), int(as_of_week), int(pbp.height))
    cached = _WEEKLY_SCHEME_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if pbp.is_empty() or as_of_week < 1:
        return ({}, {})

    cols = set(pbp.columns)
    scrim = pbp.filter(
        (pl.col('season') == as_of_season)
        & (pl.col('week') <= as_of_week)
        & pl.col('play_type').is_in(['pass', 'run'])
        & pl.col('posteam').is_not_null()
    )
    if scrim.is_empty():
        return ({}, {})

    def_expr = (
        polars_norm_team_expr('defteam').alias('_def_tm')
        if 'defteam' in cols
        else pl.lit('').alias('_def_tm')
    )
    scrim = scrim.with_columns([
        polars_norm_team_expr('posteam').alias('_pos_tm'),
        def_expr,
    ])

    yg = (
        pl.col('yards_gained').cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
        if 'yards_gained' in cols
        else pl.lit(0.0)
    )
    ay = (
        pl.col('air_yards').cast(pl.Float64, strict=False)
        if 'air_yards' in cols
        else pl.lit(None).cast(pl.Float64)
    )
    yac = (
        pl.col('yards_after_catch').cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
        if 'yards_after_catch' in cols
        else pl.lit(0.0)
    )
    cp = (
        pl.col('complete_pass').cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
        if 'complete_pass' in cols
        else pl.lit(0.0)
    )
    sk = (
        pl.col('sack').cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
        if 'sack' in cols
        else pl.lit(0.0)
    )
    qbh = (
        pl.col('qb_hit').cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
        if 'qb_hit' in cols
        else sk
    )
    db = (
        pl.col('qb_dropback').cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
        if 'qb_dropback' in cols
        else (pl.col('play_type') == 'pass').cast(pl.Float64)
    )

    agg_exprs = [
        pl.when(db > 0.5)
        .then(((sk > 0.5) | (qbh > 0.5)).cast(pl.Float64))
        .otherwise(None)
        .mean()
        .alias('press_rate'),
        pl.when(pl.col('play_type') == 'pass')
        .then((yg >= 20.0).cast(pl.Float64))
        .otherwise(None)
        .mean()
        .alias('exp_pass'),
        pl.when((pl.col('play_type') == 'pass') & (cp > 0.5))
        .then(yac)
        .otherwise(None)
        .mean()
        .alias('yac_rec'),
        pl.when(pl.col('play_type') == 'run')
        .then((yg <= 0.0).cast(pl.Float64))
        .otherwise(None)
        .mean()
        .alias('stuff_rate'),
    ]

    off_rows = {
        str(r['_pos_tm']): r
        for r in scrim.group_by('_pos_tm').agg(agg_exprs).to_dicts()
    }
    def_rows = {
        str(r['_def_tm']): r
        for r in scrim.filter(pl.col('_def_tm') != '').group_by('_def_tm').agg(agg_exprs).to_dicts()
    }

    d4_map: dict[str, float] = {}
    if {'down', 'ydstogo'}.issubset(cols):
        d4_df = pbp.filter(
            (pl.col('season') == as_of_season)
            & (pl.col('week') <= as_of_week)
            & pl.col('posteam').is_not_null()
            & (pl.col('down').cast(pl.Float64, strict=False) == 4.0)
            & (pl.col('ydstogo').cast(pl.Float64, strict=False) <= 3.0)
        ).with_columns(polars_norm_team_expr('posteam').alias('_pos_tm'))
        if not d4_df.is_empty():
            for r in (
                d4_df.group_by('_pos_tm')
                .agg([
                    pl.col('play_type').is_in(['pass', 'run']).cast(pl.Float64).sum().alias('go_n'),
                    pl.len().cast(pl.Float64).alias('tot_n'),
                ])
                .to_dicts()
            ):
                tot_n = safe_float(r['tot_n'])
                d4_map[str(r['_pos_tm'])] = (safe_float(r['go_n']) + 2.0 * 0.34) / (tot_n + 2.0)

    all_teams = set(off_rows.keys()) | set(def_rows.keys())
    team_vecs: dict[str, TeamSchemeVector] = {}
    for tm in all_teams:
        oa = off_rows.get(tm, {})
        da = def_rows.get(tm, {})
        team_vecs[tm] = TeamSchemeVector(
            team_abbr=tm,
            off_pressure_allowed=safe_float(oa.get('press_rate'), 0.145),
            def_pressure_forced=safe_float(da.get('press_rate'), 0.145),
            def_explosive_pass_allowed=safe_float(da.get('exp_pass'), 0.085),
            def_yac_per_rec_allowed=safe_float(da.get('yac_rec'), 5.10),
            off_stuff_rate=safe_float(oa.get('stuff_rate'), 0.185),
            def_stuff_forced=safe_float(da.get('stuff_rate'), 0.185),
            coach_4th_go_rate=d4_map.get(tm, 0.34),
        )

    player_geos: dict[str, PlayerRouteGeometry] = {}
    if 'receiver_player_id' in cols:
        p_pass = scrim.filter(
            (pl.col('play_type') == 'pass')
            & (sk == 0.0)
            & pl.col('receiver_player_id').is_not_null()
        )
        if not p_pass.is_empty():
            for r in (
                p_pass.group_by('receiver_player_id')
                .agg([
                    pl.len().cast(pl.Float64).alias('tgt'),
                    ay.mean().alias('adot'),
                    pl.when(cp > 0.5).then(yac).otherwise(0.0).sum().alias('yac_sum'),
                    pl.when(cp > 0.5).then(yg).otherwise(0.0).sum().alias('yds_sum'),
                ])
                .to_dicts()
            ):
                gid = str(r['receiver_player_id'])
                tgt = safe_float(r['tgt'])
                raw_adot = safe_float(r.get('adot'), 8.2)
                yds_s = max(1.0, safe_float(r['yds_sum']))
                raw_yac_sh = clamp(safe_float(r['yac_sum']) / yds_s, 0.08, 0.92)
                player_geos[gid] = PlayerRouteGeometry(
                    gsis_id=gid,
                    targets=tgt,
                    adot=raw_adot,
                    yac_share=raw_yac_sh,
                )

    if len(_WEEKLY_SCHEME_CACHE) > 24:
        _WEEKLY_SCHEME_CACHE.clear()
    _WEEKLY_SCHEME_CACHE[cache_key] = (team_vecs, player_geos)
    return team_vecs, player_geos


def compute_and_register_scheme_context(
    pbp: pl.DataFrame,
    bundle: GameParameterBundle,
    as_of_season: int,
    as_of_week: int,
) -> GameParameterBundle:
    team_vecs, player_geos = _compute_weekly_pit_vectors(
        pbp,
        as_of_season=as_of_season,
        as_of_week=as_of_week,
    )
    playoff_flag = is_playoff_mode_active(bundle.context.week)

    aw_abbr = normalize_team_abbr(bundle.away.team_abbr)
    hm_abbr = normalize_team_abbr(bundle.home.team_abbr)

    default_tv = TeamSchemeVector(
        team_abbr='NFL',
        off_pressure_allowed=0.145,
        def_pressure_forced=0.145,
        def_explosive_pass_allowed=0.085,
        def_yac_per_rec_allowed=5.10,
        off_stuff_rate=0.185,
        def_stuff_forced=0.185,
        coach_4th_go_rate=0.34,
    )
    aw_tv = team_vecs.get(aw_abbr, default_tv)
    hm_tv = team_vecs.get(hm_abbr, default_tv)

    aw_press_diff = (hm_tv.def_pressure_forced - 0.145) + (aw_tv.off_pressure_allowed - 0.145)
    hm_press_diff = (aw_tv.def_pressure_forced - 0.145) + (hm_tv.off_pressure_allowed - 0.145)

    # Evitar doble conteo sobre el QB (M4 ya modela defensa aerea global); solo penalizar
    # ligeramente cuando existe colapso severo de proteccion en trincheras (> +0.045).
    aw_qb_mult = clamp(1.0 - 0.25 * max(0.0, aw_press_diff - 0.035), 0.94, 1.00)
    hm_qb_mult = clamp(1.0 - 0.25 * max(0.0, hm_press_diff - 0.035), 0.94, 1.00)

    rec_mults: dict[str, float] = {}
    rush_mults: dict[str, float] = {}

    for side_obj, own_tv, opp_tv, press_diff in (
        (bundle.away, aw_tv, hm_tv, aw_press_diff),
        (bundle.home, hm_tv, aw_tv, hm_press_diff),
    ):
        opp_shell_index = (
            (0.085 - opp_tv.def_explosive_pass_allowed) * 4.5
            + (opp_tv.def_yac_per_rec_allowed - 5.10) * 0.04
        )
        stuff_mismatch = (
            (opp_tv.def_stuff_forced - 0.185)
            + 0.5 * (own_tv.off_stuff_rate - 0.185)
        )

        raw_side_rec: dict[str, float] = {}
        side_weights: dict[str, float] = {}
        for p in side_obj.players:
            pos = p.position.strip().upper()
            prior_adot = 10.6 if pos == 'WR' else (7.3 if pos == 'TE' else 1.4)
            prior_yac = 0.35 if pos == 'WR' else (0.47 if pos == 'TE' else 0.86)

            geo = player_geos.get(p.gsis_id)
            if geo is not None:
                w = geo.targets / (geo.targets + 12.0)
                p_adot = w * geo.adot + (1.0 - w) * prior_adot
                p_yac = w * geo.yac_share + (1.0 - w) * prior_yac
                wt = geo.targets + 4.0
            else:
                p_adot = prior_adot
                p_yac = prior_yac
                wt = 4.0

            is_deep_threat = (p_adot - 8.5) / 5.0
            is_yac_outlet = (p_yac - 0.42) * 1.2

            press_shift = -0.32 * press_diff * is_deep_threat + 0.26 * press_diff * is_yac_outlet
            shell_shift = (
                -0.20 * opp_shell_index * is_deep_threat
                + 0.22 * opp_shell_index * is_yac_outlet
            )

            raw_side_rec[p.gsis_id] = clamp(1.0 + press_shift + shell_shift, 0.92, 1.09)
            side_weights[p.gsis_id] = wt if p.override.is_active else 0.0

            if pos in {'RB', 'FB'}:
                ru_m = clamp(1.0 - 0.38 * stuff_mismatch, 0.95, 1.05)
                rush_mults[p.gsis_id] = round(ru_m, 4)
            else:
                rush_mults[p.gsis_id] = 1.0

        # Normalizar suma ponderada a 1.0 dentro de cada equipo (redistribucion pura Slot/YAC vs Profundo)
        tot_w = sum(side_weights.values())
        if tot_w > 0.0:
            w_avg = sum(raw_side_rec[k] * side_weights[k] for k in raw_side_rec) / tot_w
        else:
            w_avg = 1.0
        norm_den = w_avg if w_avg > 0.5 else 1.0
        for gid_k, r_val in raw_side_rec.items():
            rec_mults[gid_k] = round(clamp(r_val / norm_den, 0.92, 1.09), 4)

    _GAME_MODIFIERS_REGISTRY[bundle.context.game_id] = GameSchemeModifiers(
        game_id=bundle.context.game_id,
        playoff_mode=playoff_flag,
        away_qb_scheme_mult=round(aw_qb_mult, 4),
        home_qb_scheme_mult=round(hm_qb_mult, 4),
        away_pressure_mismatch=round(aw_press_diff, 4),
        home_pressure_mismatch=round(hm_press_diff, 4),
        player_rec_scheme_mult=rec_mults,
        player_rush_scheme_mult=rush_mults,
    )

    updated_sides: list[Any] = []
    for side_obj, own_tv in ((bundle.away, aw_tv), (bundle.home, hm_tv)):
        coach_delta = clamp((own_tv.coach_4th_go_rate - 0.34) * 0.08, -0.015, 0.020)
        new_tactics: dict[ScoreRegime, Any] = {}
        side_changed = False
        for reg, tac in side_obj.tactics_by_regime.items():
            p_pass = float(tac.pass_play_prob)
            sec_play = float(tac.seconds_per_play)
            reg_changed = False
            if playoff_flag:
                if reg in {ScoreRegime.CLOSE_LOSS, ScoreRegime.BLOWOUT_LOSS}:
                    p_pass = clamp(p_pass + 0.024 + coach_delta, 0.35, 0.86)
                    sec_play = clamp(sec_play * 0.965, 20.0, 36.0)
                    reg_changed = True
                elif reg in {ScoreRegime.CLOSE_WIN, ScoreRegime.TIED}:
                    p_pass = clamp(p_pass + 0.012 + 0.5 * coach_delta, 0.30, 0.80)
                    reg_changed = True
            elif abs(coach_delta) >= 0.004 and reg in {ScoreRegime.CLOSE_LOSS, ScoreRegime.TIED}:
                p_pass = clamp(p_pass + coach_delta, 0.30, 0.84)
                reg_changed = True

            if reg_changed:
                side_changed = True
                new_tactics[reg] = _replace_obj(
                    tac,
                    pass_play_prob=p_pass,
                    seconds_per_play=sec_play,
                )
            else:
                new_tactics[reg] = tac

        if side_changed:
            updated_sides.append(_replace_obj(side_obj, tactics_by_regime=new_tactics))
        else:
            updated_sides.append(side_obj)

    if updated_sides[0] is not bundle.away or updated_sides[1] is not bundle.home:
        return _replace_obj(bundle, away=updated_sides[0], home=updated_sides[1])
    return bundle
