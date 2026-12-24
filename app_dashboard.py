# Archivo: app_dashboard.py
"""
Interfaz Grafica Analitica v3C (Solo Lectura sobre Capas 0 a 5) - NFL Scenario Engine.
Incluye:
- Pestana 3 renovada: Grafica de Rangos P10-P50-P90 por Escenario (reemplaza Boxplot/Violin) + Ultimos 5 Juegos Reales.
- Nueva Pestana 5: Estadisticas Generales por Equipo, Rankings Ofensivos/Defensivos (#1 a #32) y Clasificaciones NFL.
- Tipografia ampliada, paleta de alto contraste y selectores con estado persistente y cache instantanea.
Ejecutar con: python -m streamlit run app_dashboard.py
"""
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
from models.injury_report import (
    InjuryReportEntry,
    build_auto_injury_overrides,
    extract_game_injury_report,
    merge_injury_and_manual_overrides,
)
from models.lgbm_models import ROSTER_SLIM_COLS, SNAP_SLIM_COLS, WeeklyModelContext, build_weekly_model_context
from models.m4_defense_context import estimate_defensive_and_weather_modifiers
from scenarios.aggregator import (
    summarize_matchup_macro,
    summarize_players_by_scenario,
    summarize_players_overall,
)
from simulator.monte_carlo import SimulationOutput, run_monte_carlo_simulation
from ui.charts import (
    PLOTLY_CLEAN_CONFIG,
    SCENARIO_SHORT_AXIS,
    build_backtest_reliability_chart,
    build_head_to_head_distribution_chart,
    build_league_power_quadrant_chart,
    build_player_last5_trend_chart,
    build_player_scenario_range_chart,
    build_scenario_probability_bar,
    build_team_unit_strength_chart,
    build_team_volume_comparison_chart,
)
from ui.team_player_history import (
    compute_league_team_profiles,
    extract_player_last_n_games,
)
from ui.visual_assets import (
    TeamVisualIdentity,
    build_player_headshot_lookup,
    build_team_visual_catalog,
    resolve_player_photo,
)

st.set_page_config(
    page_title="NFL Scenario Engine - Proyecciones Monte Carlo",
    page_icon="🏈",
    layout="wide",
    initial_sidebar_state="auto",
)

EXTRA_UI_PBP_COLUMNS: tuple[str, ...] = ("epa", "interception", "fumble_lost", "first_down")


def _rank_badge_color(rk: int) -> str:
    if rk <= 10:
        return "#10B981"
    if rk <= 22:
        return "#F59E0B"
    return "#F87171"


@st.cache_data(show_spinner="Cargando almacen canonico Parquet en memoria...")
def load_canonical_tables(refresh_token: int) -> dict[str, pl.DataFrame]:
    _ = refresh_token
    c_dir = Path("data") / "canonical"
    req = ["pbp.parquet", "schedules.parquet", "rosters_weekly.parquet", "snap_counts.parquet", "players.parquet"]
    if not all((c_dir / f).exists() for f in req):
        sync_canonical_store(seasons=[2025, 2026], base_data_dir=Path("data"))

    pbp_raw = pl.read_parquet(c_dir / "pbp.parquet")
    wanted_pbp = list(PBP_CANONICAL_COLUMNS) + [c for c in EXTRA_UI_PBP_COLUMNS if c not in PBP_CANONICAL_COLUMNS]
    avail_pbp = [c for c in wanted_pbp if c in pbp_raw.columns]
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
    injuries = pl.read_parquet(c_dir / "injuries.parquet") if (c_dir / "injuries.parquet").exists() else pl.DataFrame()

    return {
        "pbp": pbp,
        "schedules": schedules,
        "rosters": rosters,
        "snaps": snaps,
        "players": players,
        "teams": teams,
        "injuries": injuries,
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


@st.cache_data(show_spinner="Calculando Rankings y Clasificaciones NFL Point-in-Time...")
def get_cached_league_profiles(
    season: int,
    as_of_week: int,
    refresh_token: int,
) -> pl.DataFrame:
    tables = load_canonical_tables(refresh_token)
    return compute_league_team_profiles(
        pbp=tables["pbp"],
        schedules=tables["schedules"],
        season=season,
        as_of_week=as_of_week,
    )


@st.cache_resource(show_spinner="Ejecutando simulacion Monte Carlo...")
def _cached_simulation_run(
    game_id: str,
    as_of_s: int,
    as_of_w: int,
    overrides_sig: tuple[tuple[str, bool, float, float, int], ...],
    n_sims: int,
    refresh_token: int,
) -> tuple[GameParameterBundle, SimulationOutput]:
    tables = load_canonical_tables(refresh_token)
    weekly_ctx = get_cached_weekly_context(as_of_s, as_of_w, refresh_token)
    ov_dict: dict[str, AvailabilityOverride] = {
        gid: AvailabilityOverride(
            is_active=act,
            snap_cap_share=scap,
            efficiency_multiplier=emult,
            max_quarter_active=mqtr,
        )
        for gid, act, scap, emult, mqtr in overrides_sig
    }
    bundle = build_game_parameter_bundle(
        pbp=weekly_ctx.pbp_ready,
        schedules=tables["schedules"],
        rosters_weekly=tables["rosters"],
        snap_counts=tables["snaps"],
        game_id=game_id,
        as_of_season=as_of_s,
        as_of_week=as_of_w,
        overrides=ov_dict,
        weekly_ctx=weekly_ctx,
        use_pregame_lineup=True,
    )
    sim_out = run_monte_carlo_simulation(bundle, n_sims=n_sims, seed=2026)
    return bundle, sim_out


def _run_simulation_pipeline(
    tables: dict[str, pl.DataFrame],
    weekly_ctx: WeeklyModelContext,
    game_id: str,
    as_of_s: int,
    as_of_w: int,
    overrides: dict[str, AvailabilityOverride],
    n_sims: int,
) -> tuple[GameParameterBundle, SimulationOutput]:
    _ = (tables, weekly_ctx)
    sig = tuple(
        sorted(
            (
                gid,
                bool(ov.is_active),
                round(float(ov.snap_cap_share), 4),
                round(float(ov.efficiency_multiplier), 4),
                int(ov.max_quarter_active),
            )
            for gid, ov in overrides.items()
        )
    )
    tok = int(st.session_state.get("refresh_token", 0))
    return _cached_simulation_run(game_id, as_of_s, as_of_w, sig, n_sims, tok)


def _render_matchup_header(
    bundle: GameParameterBundle,
    sim_out: SimulationOutput,
    away_vis: TeamVisualIdentity,
    home_vis: TeamVisualIdentity,
    sched_row: dict[str, Any],
    away_prof: dict[str, Any] | None = None,
    home_prof: dict[str, Any] | None = None,
) -> None:
    macro = summarize_matchup_macro(sim_out, home_team=home_vis.team_abbr, away_team=away_vis.team_abbr)
    ctx = bundle.context
    weather_txt = (
        "Estadio Techado / Domo (70 F)"
        if ctx.is_dome
        else f"Exterior | Viento: {ctx.wind_mph:.0f} mph | Temp: {ctx.temp_f:.0f} F"
    )
    fav_txt = (
        f"{home_vis.team_abbr} -{abs(ctx.nflverse_spread_line):.1f}"
        if ctx.nflverse_spread_line >= 0
        else f"{away_vis.team_abbr} -{abs(ctx.nflverse_spread_line):.1f}"
    )

    aw_rec_badge = (
        f"<span style='font-size:0.92rem; color:#CBD5E1;'>Record: <b>{away_prof['record_str']}</b> • "
        f"{away_prof['div_rank']}° {away_prof['division']} • Off #{away_prof['off_pts_rank']} / Def #{away_prof['def_pts_rank']}</span><br/>"
        if away_prof is not None
        else ""
    )
    hm_rec_badge = (
        f"<span style='font-size:0.92rem; color:#CBD5E1;'>Record: <b>{home_prof['record_str']}</b> • "
        f"{home_prof['div_rank']}° {home_prof['division']} • Off #{home_prof['off_pts_rank']} / Def #{home_prof['def_pts_rank']}</span><br/>"
        if home_prof is not None
        else ""
    )

    col_a, col_mid, col_h = st.columns([3, 4, 3])
    with col_a:
        st.markdown(
            f"<div class='nfl-team-card' style='background: linear-gradient(135deg, {away_vis.primary_color}55, #0F172A77); "
            f"border-left: 6px solid {away_vis.accent_color}; padding: 15px; border-radius: 10px; text-align: center;'>"
            f"<img src='{away_vis.logo_url}' width='78' style='margin-bottom:6px;'/><br/>"
            f"<span class='nfl-team-title' style='font-size:1.30rem; font-weight:800; color:#F8FAFC;'>{away_vis.team_name}</span><br/>"
            f"{aw_rec_badge}"
            f"<span class='nfl-team-pts' style='font-size:2.25rem; font-weight:900; color:{away_vis.accent_color};'>{macro.away_mean_pts:.1f} pts</span><br/>"
            f"<span style='font-size:1.0rem; color:#F1F5F9;'>Prob. Victoria: <b>{macro.away_win_prob * 100:.1f}%</b></span>"
            f"</div>",
            unsafe_allow_html=True,
        )

    with col_mid:
        st.markdown(
            f"<div class='nfl-mid-card' style='padding: 14px; border-radius: 10px; text-align: center; border: 1px solid #47556988; background:#0F172A44;'>"
            f"<span style='font-size:0.88rem; text-transform:uppercase; letter-spacing:1px; color:#94A3B8;'>"
            f"Temporada {ctx.season} • Semana {ctx.week} • Corte Point-in-Time: Sem {ctx.as_of_week}</span><br/>"
            f"<span style='font-size:1.65rem; font-weight:800; color:#F8FAFC;'>{away_vis.team_abbr} @ {home_vis.team_abbr}</span><br/>"
            f"<span style='font-size:0.98rem; color:#E2E8F0;'>Favorito Linea: <b>{fav_txt}</b> | Total: <b>{ctx.market_total_line:.1f}</b></span><br/>"
            f"<span style='font-size:0.92rem; color:#CBD5E1;'>{weather_txt}</span><br/>"
            f"<span style='font-size:0.92rem; color:#CBD5E1;'>Simulaciones: <b>{macro.n_sims:,}</b> | Tiempo Extra (OT): <b>{macro.overtime_prob * 100:.1f}%</b></span>"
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
            f"<div class='nfl-team-card' style='background: linear-gradient(225deg, {home_vis.primary_color}55, #0F172A77); "
            f"border-right: 6px solid {home_vis.accent_color}; padding: 15px; border-radius: 10px; text-align: center;'>"
            f"<img src='{home_vis.logo_url}' width='78' style='margin-bottom:6px;'/><br/>"
            f"<span class='nfl-team-title' style='font-size:1.30rem; font-weight:800; color:#F8FAFC;'>{home_vis.team_name}</span><br/>"
            f"{hm_rec_badge}"
            f"<span class='nfl-team-pts' style='font-size:2.25rem; font-weight:900; color:{home_vis.accent_color};'>{macro.home_mean_pts:.1f} pts</span><br/>"
            f"<span style='font-size:1.0rem; color:#F1F5F9;'>Prob. Victoria: <b>{macro.home_win_prob * 100:.1f}%</b></span>"
            f"</div>",
            unsafe_allow_html=True,
        )


def _render_teams_and_standings_tab(
    league_df: pl.DataFrame,
    bundle: GameParameterBundle,
    weekly_ctx: WeeklyModelContext,
    away_vis: TeamVisualIdentity,
    home_vis: TeamVisualIdentity,
    team_catalog: dict[str, TeamVisualIdentity],
    as_of_week: int,
) -> None:
    away_abbr = away_vis.team_abbr
    home_abbr = home_vis.team_abbr

    aw_list = league_df.filter(pl.col("team_abbr") == away_abbr).to_dicts()
    hm_list = league_df.filter(pl.col("team_abbr") == home_abbr).to_dicts()
    if not aw_list or not hm_list:
        st.warning("No hay suficientes datos de temporada para construir los rankings de equipo.")
        return

    aw_r = aw_list[0]
    hm_r = hm_list[0]

    st.markdown(
        f"#### Radiografia General y Clasificacion NFL (Corte Point-in-Time: hasta **Semana {as_of_week}**)"
    )

    c_aw, c_hm = st.columns(2)
    for col_box, prof, vis in [(c_aw, aw_r, away_vis), (c_hm, hm_r, home_vis)]:
        with col_box:
            p_col = _rank_badge_color(int(prof["power_rank"]))
            o_col = _rank_badge_color(int(prof["off_pts_rank"]))
            d_col = _rank_badge_color(int(prof["def_pts_rank"]))
            st.markdown(
                f"<div style='border:2px solid {vis.accent_color}; border-radius:12px; padding:16px; background:#0F172A66;'>"
                f"<img src='{vis.logo_url}' width='54' style='float:right;'/>"
                f"<span style='font-size:1.28rem; font-weight:800; color:#F8FAFC;'>{vis.team_name} ({prof['record_str']})</span><br/>"
                f"<span style='font-size:0.96rem; color:#CBD5E1;'>"
                f"<b>{prof['div_rank']}° en {prof['division']}</b> • Semilla <b>#{prof['conf_seed']} {prof['conference']}</b> • "
                f"Ultimos 5: <b>{prof['last5_str']}</b> (Racha: <b>{prof['streak_str']}</b>)</span><br/>"
                f"<span style='font-size:0.90rem; color:#94A3B8;'>Local: {prof['home_record_str']} | "
                f"Visitante: {prof['away_record_str']} | Divisional: {prof['div_record_str']}</span>"
                f"<hr style='border-color:#334155; margin:10px 0;'/>"
                f"<div class='nfl-unit-grid' style='display:flex; justify-content:space-around; text-align:center;'>"
                f"<div><span style='font-size:0.82rem; color:#94A3B8;'>PODER NETO</span><br/>"
                f"<span style='font-size:1.22rem; font-weight:800; color:{p_col};'>#{prof['power_rank']} NFL</span><br/>"
                f"<span style='font-size:0.88rem;'>{float(prof['net_pts_pg']):+.1f} pts/j</span></div>"
                f"<div><span style='font-size:0.82rem; color:#94A3B8;'>NIVEL OFENSIVO</span><br/>"
                f"<span style='font-size:1.22rem; font-weight:800; color:{o_col};'>#{prof['off_pts_rank']} NFL</span><br/>"
                f"<span style='font-size:0.88rem;'>{float(prof['off_pts_pg']):.1f} pts/j</span></div>"
                f"<div><span style='font-size:0.82rem; color:#94A3B8;'>NIVEL DEFENSIVO</span><br/>"
                f"<span style='font-size:1.22rem; font-weight:800; color:{d_col};'>#{prof['def_pts_rank']} NFL</span><br/>"
                f"<span style='font-size:0.88rem;'>{float(prof['def_pts_pg']):.1f} pts/j</span></div>"
                f"</div></div>",
                unsafe_allow_html=True,
            )

    ch_col, tb_col = st.columns([5.6, 4.4])
    with ch_col:
        st.plotly_chart(
            build_team_unit_strength_chart(aw_r, hm_r, away_vis, home_vis),
            use_container_width=True,
                config=PLOTLY_CLEAN_CONFIG,
                config=PLOTLY_CLEAN_CONFIG,
        )

    with tb_col:
        st.markdown("#### Duelo Directo de Unidades y Embudo Posicional")
        def_mods_home = estimate_defensive_and_weather_modifiers(
            pbp_pit=weekly_ctx.pbp_ready,
            opponent_abbr=home_abbr,
            context=bundle.context,
            weekly_ctx=weekly_ctx,
        )
        def_mods_away = estimate_defensive_and_weather_modifiers(
            pbp_pit=weekly_ctx.pbp_ready,
            opponent_abbr=away_abbr,
            context=bundle.context,
            weekly_ctx=weekly_ctx,
        )

        comp_rows: list[dict[str, str]] = [
            {
                "Metrica": "Puntos Anotados / J (Off)",
                f"{away_abbr}": f"{aw_r['off_pts_pg']} (#{aw_r['off_pts_rank']})",
                f"{home_abbr}": f"{hm_r['off_pts_pg']} (#{hm_r['off_pts_rank']})",
            },
            {
                "Metrica": "Yardas Totales / J (Off)",
                f"{away_abbr}": f"{aw_r['off_yds_pg']} (#{aw_r['off_yds_rank']})",
                f"{home_abbr}": f"{hm_r['off_yds_pg']} (#{hm_r['off_yds_rank']})",
            },
            {
                "Metrica": "Yardas por Jugada / EPA Off",
                f"{away_abbr}": f"{aw_r['off_ypp']}y | {float(aw_r['off_epa']):+.2f} (#{aw_r['off_epa_rank']})",
                f"{home_abbr}": f"{hm_r['off_ypp']}y | {float(hm_r['off_epa']):+.2f} (#{hm_r['off_epa_rank']})",
            },
            {
                "Metrica": "3ra Oportunidad / Zona Roja Off",
                f"{away_abbr}": f"{aw_r['off_3d_pct']}% (#{aw_r['off_3d_rank']}) | RZ {aw_r['off_rz_td_pct']}%",
                f"{home_abbr}": f"{hm_r['off_3d_pct']}% (#{hm_r['off_3d_rank']}) | RZ {hm_r['off_rz_td_pct']}%",
            },
            {
                "Metrica": "Capturas Permitidas % (Off)",
                f"{away_abbr}": f"{aw_r['off_sack_pct']}% (#{aw_r['off_sack_rank']})",
                f"{home_abbr}": f"{hm_r['off_sack_pct']}% (#{hm_r['off_sack_rank']})",
            },
            {
                "Metrica": "Puntos Permitidos / J (Def)",
                f"{away_abbr}": f"{aw_r['def_pts_pg']} (#{aw_r['def_pts_rank']})",
                f"{home_abbr}": f"{hm_r['def_pts_pg']} (#{hm_r['def_pts_rank']})",
            },
            {
                "Metrica": "Defensa Pase / Carrera (Yds/J)",
                f"{away_abbr}": f"{aw_r['def_pass_pg']} (#{aw_r['def_pass_rank']}) | {aw_r['def_rush_pg']} (#{aw_r['def_rush_rank']})",
                f"{home_abbr}": f"{hm_r['def_pass_pg']} (#{hm_r['def_pass_rank']}) | {hm_r['def_rush_pg']} (#{hm_r['def_rush_rank']})",
            },
            {
                "Metrica": "Presion Defensiva (% Capturas)",
                f"{away_abbr}": f"{aw_r['def_sack_pct']}% (#{aw_r['def_sack_rank']})",
                f"{home_abbr}": f"{hm_r['def_sack_pct']}% (#{hm_r['def_sack_rank']})",
            },
            {
                "Metrica": "Embudo Def. Rival vs WR / TE / RB",
                f"{away_abbr}": (
                    f"WR {def_mods_away.def_pos_ypc_mult['WR']:.2f}x | "
                    f"TE {def_mods_away.def_pos_ypc_mult['TE']:.2f}x | "
                    f"RB {def_mods_away.def_pos_ypc_mult['RB']:.2f}x"
                ),
                f"{home_abbr}": (
                    f"WR {def_mods_home.def_pos_ypc_mult['WR']:.2f}x | "
                    f"TE {def_mods_home.def_pos_ypc_mult['TE']:.2f}x | "
                    f"RB {def_mods_home.def_pos_ypc_mult['RB']:.2f}x"
                ),
            },
        ]
        st.dataframe(comp_rows, hide_index=True, use_container_width=True)
        st.caption(
            "💡 **Lectura del Embudo Defensivo (`> 1.00x`):** indica que esa defensa concede mas yardas por recepcion "
            "que el promedio NFL a esa posicion especifica."
        )

    st.plotly_chart(
        build_league_power_quadrant_chart(league_df, away_abbr, home_abbr, away_vis, home_vis),
        use_container_width=True,
                config=PLOTLY_CLEAN_CONFIG,
                config=PLOTLY_CLEAN_CONFIG,
    )

    st.markdown("#### Clasificacion Oficial y Rankings Completos de las 32 Franquicias NFL")
    fc1, fc2 = st.columns([5, 5])
    with fc1:
        scope_filter = st.radio(
            "Alcance de Clasificacion",
            options=[
                "Toda la NFL (32 Equipos)",
                "Conferencia AFC",
                "Conferencia NFC",
                f"Divisiones del Partido ({aw_r['division']} & {hm_r['division']})",
            ],
            horizontal=True,
            key=f"tab5_scope_{bundle.context.game_id}",
        )
    with fc2:
        sort_choice = st.selectbox(
            "Ordenar Tabla Por",
            options=[
                ("power_rank", "Ranking de Poder Neto (#1 a #32)"),
                ("conf_seed", "Semilla de Playoffs en Conferencia (#1 a #16)"),
                ("off_pts_rank", "Mejor Ofensiva en Puntos (#1 a #32)"),
                ("def_pts_rank", "Mejor Defensiva en Puntos (#1 a #32)"),
                ("off_yds_rank", "Mejor Ofensiva en Yardas (#1 a #32)"),
                ("def_yds_rank", "Mejor Defensiva en Yardas (#1 a #32)"),
            ],
            format_func=lambda x: x[1],
            key=f"tab5_sort_{bundle.context.game_id}",
        )

    sub_lg = league_df
    if scope_filter == "Conferencia AFC":
        sub_lg = sub_lg.filter(pl.col("conference") == "AFC")
    elif scope_filter == "Conferencia NFC":
        sub_lg = sub_lg.filter(pl.col("conference") == "NFC")
    elif scope_filter.startswith("Divisiones"):
        sub_lg = sub_lg.filter(pl.col("division").is_in([str(aw_r["division"]), str(hm_r["division"])]))

    sort_col = sort_choice[0]
    sub_lg = sub_lg.sort([sort_col, "conference", "team_abbr"])

    standings_rows: list[dict[str, Any]] = []
    for r in sub_lg.to_dicts():
        tm_c = str(r["team_abbr"])
        vis_t = team_catalog.get(tm_c, home_vis)
        standings_rows.append({
            "Logo": vis_t.logo_url,
            "Rank Poder": int(r["power_rank"]),
            "Equipo": f"{r['team_name']} ({tm_c})",
            "Conf / Div": f"#{r['conf_seed']} {r['conference']} • {r['div_rank']}° {r['division'].split()[-1]}",
            "Record": str(r["record_str"]),
            "% Vic": round(float(r["win_pct"]) * 100.0, 1),
            "Ult. 5 / Racha": f"{r['last5_str']} ({r['streak_str']})",
            "Off Pts/J (#Rk)": f"{float(r['off_pts_pg']):.1f} (#{r['off_pts_rank']})",
            "Def Pts/J (#Rk)": f"{float(r['def_pts_pg']):.1f} (#{r['def_pts_rank']})",
            "Dif/J": float(r["net_pts_pg"]),
            "Off Yds/J (#Rk)": f"{float(r['off_yds_pg']):.0f} (#{r['off_yds_rank']})",
            "Def Yds/J (#Rk)": f"{float(r['def_yds_pg']):.0f} (#{r['def_yds_rank']})",
            "3ra Op Off": f"{float(r['off_3d_pct']):.1f}%",
            "Zona Roja Off": f"{float(r['off_rz_td_pct']):.1f}%",
        })

    st.dataframe(
        standings_rows,
        column_config={
            "Logo": st.column_config.ImageColumn("Club", width="small"),
            "Rank Poder": st.column_config.NumberColumn("Poder", format="#%d"),
            "% Vic": st.column_config.ProgressColumn("% Victoria", format="%.1f%%", min_value=0.0, max_value=100.0),
            "Dif/J": st.column_config.NumberColumn("Dif Pts/J", format="%+.1f"),
        },
        hide_index=True,
        use_container_width=True,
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
        "Cobertura Intervalo P10-P90",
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
        st.plotly_chart(build_backtest_reliability_chart(rep), use_container_width=True, config=PLOTLY_CLEAN_CONFIG)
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


def _enforce_optional_cloud_password() -> None:
    """
    Solicita clave si APP_PASSWORD esta definida en Streamlit Secrets o en variables de entorno.
    En PC local (sin APP_PASSWORD configurada) entra directo sin pedir nada.
    """
    import hmac
    import os

    expected_pwd = os.environ.get("APP_PASSWORD", "").strip()
    if not expected_pwd:
        try:
            if "APP_PASSWORD" in st.secrets:
                expected_pwd = str(st.secrets["APP_PASSWORD"]).strip()
        except Exception:
            expected_pwd = ""

    if not expected_pwd:
        return

    if bool(st.session_state.get("_auth_ok", False)):
        return

    st.markdown("## 🔒 Acceso Protegido — NFL Scenario Engine")
    st.caption("Ingresa tu clave personal (`APP_PASSWORD`) para abrir el simulador.")
    entered = st.text_input("Clave de acceso", type="password", key="_pwd_input")
    if st.button("Entrar al Dashboard", type="primary"):
        if hmac.compare_digest(entered.strip(), expected_pwd):
            st.session_state["_auth_ok"] = True
            st.rerun()
        else:
            st.error("Clave incorrecta.")
    st.stop()


def _inject_responsive_mobile_and_chart_css() -> None:
    """
    Estilos responsivos para celular y escritorio:
    - Oculta botones flotantes de Plotly y de pantalla completa de Streamlit sobre las graficas.
    - Habilita scroll tactil natural + expandir con dos dedos (pinch-to-zoom) en telefono.
    - Adapta pestañas en carrusel tactil deslizable, margenes compactos y tipografia fluida en movil.
    """
    st.markdown(
        """
        <style>
        /* 1. Ocultar todos los botones superpuestos en graficas (Plotly modebar + Streamlit fullscreen) */
        .modebar, .modebar-container,
        [data-testid="StyledFullScreenButton"],
        [data-testid="stElementToolbar"],
        button[title="View fullscreen"] {
            display: none !important;
            visibility: hidden !important;
        }

        /* 2. Permitir scroll vertical suave y zoom pellizcando (pinch-zoom) en pantallas tactiles */
        .js-plotly-plot,
        .js-plotly-plot .plot-container,
        .js-plotly-plot .svg-container,
        .js-plotly-plot .nsewdrag {
            touch-action: pan-x pan-y pinch-zoom !important;
        }

        /* 3. Pestañas deslizables horizontalmente tipo app movil con excelente contraste */
        div[data-testid="stTabs"] [data-baseweb="tab-list"] {
            overflow-x: auto !important;
            overflow-y: hidden !important;
            flex-wrap: nowrap !important;
            -webkit-overflow-scrolling: touch !important;
            scrollbar-width: none !important;
            gap: 0.45rem !important;
            padding-bottom: 4px !important;
        }
        div[data-testid="stTabs"] [data-baseweb="tab-list"]::-webkit-scrollbar {
            display: none !important;
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"] {
            white-space: nowrap !important;
            padding: 0.55rem 0.90rem !important;
            border-radius: 8px 8px 0 0 !important;
            font-size: 0.95rem !important;
            font-weight: 600 !important;
        }

        /* 4. Tarjetas KPI legibles sin truncar cifras */
        [data-testid="stMetricValue"] {
            font-size: clamp(1.25rem, 3.8vw, 1.75rem) !important;
            line-height: 1.2 !important;
        }
        [data-testid="stMetricLabel"] {
            font-size: clamp(0.82rem, 2.5vw, 0.95rem) !important;
        }

        /* 5. Adaptacion especifica para celulares y tablets verticales (<= 768px) */
        @media (max-width: 768px) {
            .block-container {
                padding-left: 0.65rem !important;
                padding-right: 0.65rem !important;
                padding-top: 2.4rem !important;
                padding-bottom: 2.0rem !important;
            }
            .nfl-team-card {
                padding: 11px !important;
                margin-bottom: 8px !important;
            }
            .nfl-team-card img {
                width: 58px !important;
            }
            .nfl-team-title {
                font-size: 1.12rem !important;
            }
            .nfl-team-pts {
                font-size: 1.85rem !important;
            }
            .nfl-mid-card {
                padding: 10px !important;
                margin-bottom: 8px !important;
            }
            .nfl-unit-grid {
                flex-wrap: wrap !important;
                gap: 10px !important;
            }
            .nfl-unit-grid > div {
                min-width: 92px !important;
            }
            div[data-testid="stTabs"] button[data-baseweb="tab"] {
                padding: 0.48rem 0.72rem !important;
                font-size: 0.86rem !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    _inject_responsive_mobile_and_chart_css()
    _enforce_optional_cloud_password()
    if "refresh_token" not in st.session_state:
        st.session_state["refresh_token"] = 0

    tok = int(st.session_state["refresh_token"])
    tables = load_canonical_tables(tok)
    team_catalog = build_team_visual_catalog(tables["teams"])
    headshot_lookup = build_player_headshot_lookup(tables["players"], tables["rosters"])

    schedules = tables["schedules"]
    pbp = tables["pbp"]

    with st.sidebar:
        st.markdown("## 🏈 Panel de Control NFL")
        if st.button("🔄 Actualizar datos y lesiones (nflverse)", use_container_width=True):
            with st.spinner("Sincronizando tablas Parquet, logos y reporte de lesiones desde nflverse..."):
                sync_canonical_store(seasons=[2025, 2026], base_data_dir=Path("data"))
                st.session_state["refresh_token"] = tok + 1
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

        sched_row = next(x for x in game_rows if str(x["game_id"]) == sel_game_id)
        is_upcoming_game = sched_row.get("home_score") is None
        sel_away_norm = normalize_team_abbr(str(sched_row["away_team"]))
        sel_home_norm = normalize_team_abbr(str(sched_row["home_team"]))

        as_of_s = sel_season
        max_pbp_w = int(
            pbp.filter(pl.col("season") == sel_season).select(pl.col("week").max().alias("m")).to_dicts()[0]["m"]
        )
        as_of_w = min(sel_week - 1, max_pbp_w)
        st.info(f"🔒 Candado Point-in-Time: entrena y clasifica solo hasta **Temporada {as_of_s}, Semana {as_of_w}**.")

        weekly_ctx = get_cached_weekly_context(as_of_s, as_of_w, tok)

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
        tracked_skill_ids = {
            p.gsis_id for p in (list(base_bundle_preview.away.players) + list(base_bundle_preview.home.players))
        }

        all_inj_entries: list[InjuryReportEntry] = [
            e
            for e in extract_game_injury_report(
                injuries_df=tables["injuries"],
                season=sel_season,
                week=sel_week,
                home_team=sel_home_norm,
                away_team=sel_away_norm,
            )
            if e.gsis_id in tracked_skill_ids
        ]

        st.markdown("---")
        st.markdown("### 🩺 Lesiones Oficiales y Playoffs")
        use_official_injuries = st.checkbox(
            f"Aplicar reporte oficial NFL ({len(all_inj_entries)} detectados)",
            value=is_upcoming_game and (len(all_inj_entries) > 0),
            help="Traduce automaticamente Out, Doubtful y Questionable (DNP/Limited) desde injuries.parquet.",
        )
        auto_inj_overrides = (
            build_auto_injury_overrides(all_inj_entries, include_questionable=True)
            if use_official_injuries
            else {}
        )
        if all_inj_entries and use_official_injuries:
            with st.expander(f"Ver {len(all_inj_entries)} jugadores en reporte oficial"):
                for ie in all_inj_entries:
                    st.caption(
                        f"**{ie.full_name}** ({ie.team_abbr} - {ie.position}) • `{ie.report_status}` "
                        f"({ie.primary_injury}) → {ie.summary_note}"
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

        out_selected = st.multiselect("Marcar BAJA Manual (OUT)", options=player_labels)
        rest_q2_selected = st.multiselect(
            "Descanso Playoffs tras 2do Cuarto (Q2)",
            options=[x for x in player_labels if x not in out_selected],
        )
        limited_selected = st.multiselect(
            "Jugador Tocado / Limitado Manual",
            options=[x for x in player_labels if x not in out_selected and x not in rest_q2_selected],
        )
        lim_snap_pct = 70
        lim_eff_pct = 90
        if limited_selected:
            lim_snap_pct = st.slider("Tope de Cuota (% Snap Cap)", min_value=25, max_value=95, value=70, step=5)
            lim_eff_pct = st.slider("Multiplicador de Eficiencia (%)", min_value=65, max_value=100, value=90, step=5)

    manual_overrides: dict[str, AvailabilityOverride] = {}
    for lbl in out_selected:
        manual_overrides[label_to_id[lbl]] = AvailabilityOverride(is_active=False)
    for lbl in rest_q2_selected:
        manual_overrides[label_to_id[lbl]] = AvailabilityOverride(is_active=True, max_quarter_active=2)
    for lbl in limited_selected:
        manual_overrides[label_to_id[lbl]] = AvailabilityOverride(
            is_active=True,
            snap_cap_share=float(lim_snap_pct) / 100.0,
            efficiency_multiplier=float(lim_eff_pct) / 100.0,
        )

    effective_overrides = merge_injury_and_manual_overrides(auto_inj_overrides, manual_overrides)

    bundle, sim_out = _run_simulation_pipeline(
        tables=tables,
        weekly_ctx=weekly_ctx,
        game_id=sel_game_id,
        as_of_s=as_of_s,
        as_of_w=as_of_w,
        overrides=effective_overrides,
        n_sims=n_sims,
    )

    home_abbr = bundle.home.team_abbr
    away_abbr = bundle.away.team_abbr
    home_vis = team_catalog[home_abbr]
    away_vis = team_catalog[away_abbr]

    league_profiles_df = get_cached_league_profiles(as_of_s, as_of_w, tok)
    aw_p_list = league_profiles_df.filter(pl.col("team_abbr") == away_abbr).to_dicts()
    hm_p_list = league_profiles_df.filter(pl.col("team_abbr") == home_abbr).to_dicts()

    _render_matchup_header(
        bundle,
        sim_out,
        away_vis,
        home_vis,
        sched_row,
        away_prof=aw_p_list[0] if aw_p_list else None,
        home_prof=hm_p_list[0] if hm_p_list else None,
    )

    macro = summarize_matchup_macro(sim_out, home_team=home_abbr, away_team=away_abbr)
    overall_df = summarize_players_overall(sim_out.ledger)
    by_scen_df = summarize_players_by_scenario(sim_out.ledger)

    tab_macro, tab_rosters, tab_player, tab_compare, tab_teams, tab_audit = st.tabs([
        "📊 1. Escenarios y Panorama Macro",
        "📋 2. Plantillas, Fotos y Tablas",
        "🎯 3. Jugador: Escenarios y Ultimos 5",
        "⚔️ 4. Comparador Cara a Cara / Lesiones",
        "🏟️ 5. Equipos, Rankings y Clasificacion NFL",
        "🛡️ 6. Auditoria Walk-Forward (Capa 5)",
    ])

    with tab_macro:
        st.plotly_chart(build_scenario_probability_bar(macro, home_vis, away_vis), use_container_width=True, config=PLOTLY_CLEAN_CONFIG)
        c_left, c_right = st.columns([6.2, 3.8])
        with c_left:
            st.plotly_chart(
                build_team_volume_comparison_chart(overall_df, home_vis, away_vis, top_n_per_team=5),
                use_container_width=True,
                config=PLOTLY_CLEAN_CONFIG,
                config=PLOTLY_CLEAN_CONFIG,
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
        sel_c1, sel_c2 = st.columns([6, 4])
        with sel_c1:
            chosen_lbl = st.selectbox(
                "Selecciona un Jugador para analizar Escenarios y Ultimos 5 Juegos",
                list(p_selector_map.keys()),
                key=f"tab3_player_{sel_game_id}",
            )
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
        with sel_c2:
            sel_m_col, sel_m_lbl = st.selectbox(
                "Metrica a Analizar",
                options=metric_options,
                index=default_metric_idx,
                format_func=lambda x: x[1],
                key=f"tab3_metric_{sel_game_id}_{p_gid}",
            )

        p_led_sub = sim_out.ledger.filter(pl.col("gsis_id") == p_gid).with_columns(
            (pl.col("receiving_yards") + pl.col("rushing_yards")).alias("scrimmage_yards")
        )
        m_arr = p_led_sub[sel_m_col].to_numpy().astype(np.float64)
        proj_p10 = float(np.quantile(m_arr, 0.10)) if m_arr.shape[0] > 0 else 0.0
        proj_p50 = float(np.quantile(m_arr, 0.50)) if m_arr.shape[0] > 0 else 0.0
        proj_p90 = float(np.quantile(m_arr, 0.90)) if m_arr.shape[0] > 0 else 0.0

        recent5 = extract_player_last_n_games(
            pbp=pbp,
            schedules=schedules,
            snaps=tables["snaps"],
            gsis_id=p_gid,
            team_abbr=p_tm,
            season=as_of_s,
            as_of_week=as_of_w,
            limit=5,
        )
        rec_vals = [float(g.get(sel_m_col, 0.0)) for g in recent5]
        avg_last5 = float(np.mean(rec_vals)) if rec_vals else 0.0
        hits_p50 = sum(1 for v in rec_vals if v >= proj_p50)

        # Banda superior con Ficha Fotografica + 4 KPIs ejecutivos de lectura rapida
        hdr_card, kpi_box = st.columns([3.4, 6.6])
        with hdr_card:
            st.markdown(
                f"<div style='border: 2px solid {p_vis.accent_color}; border-radius: 12px; padding: 12px 16px; "
                f"display:flex; align-items:center; gap:14px; background:#0F172A66;'>"
                f"<img src='{photo_url}' width='84' style='border-radius:50%; border:3px solid {p_vis.accent_color};'/>"
                f"<div style='flex:1;'>"
                f"<span style='font-size:1.22rem; font-weight:800; color:#F8FAFC;'>{p_info['full_name']}</span><br/>"
                f"<span style='font-size:0.95rem; color:#CBD5E1;'>{p_vis.team_name} • <b>{p_pos}</b></span>"
                f"</div>"
                f"<img src='{p_vis.logo_url}' width='42'/>"
                f"</div>",
                unsafe_allow_html=True,
            )
        with kpi_box:
            kc1, kc2, kc3, kc4 = st.columns(4)
            kc1.metric(
                f"Mediana Hoy (P50)",
                f"{proj_p50:.1f}",
                f"Rango P10-P90: {proj_p10:.0f} – {proj_p90:.0f}",
            )
            kc2.metric(
                f"Promedio Ultimos {len(recent5) or 5}",
                f"{avg_last5:.1f}" if recent5 else "S/D",
                f"{proj_p50 - avg_last5:+.1f} hoy vs U{len(recent5)}" if recent5 else "Sin juegos previos",
            )
            kc3.metric(
                f"Supero P50 Hoy (Ult. {len(recent5) or 5})",
                f"{hits_p50} / {len(recent5)}" if recent5 else "S/D",
                f"{(hits_p50 / len(recent5) * 100.0):.0f}% frecuencia" if recent5 else "N/D",
            )
            kc4.metric(
                "Probabilidad 1+ TD",
                f"{float(p_info['anytime_td_pct']):.1f}%" if p_pos != "QB" else f"{float(p_info['pass_tds_mean']):.2f} Pass TD",
                "Acarreo / Recepcion" if p_pos != "QB" else f"Rush P50: {float(p_info['rush_yds_p50']):.0f}y",
            )

        g_left, g_right = st.columns([5.3, 4.7])
        with g_left:
            st.plotly_chart(
                build_player_scenario_range_chart(
                    ledger=sim_out.ledger,
                    gsis_id=p_gid,
                    full_name=str(p_info["full_name"]),
                    metric_col=sel_m_col,
                    metric_label=sel_m_lbl,
                    team_scen_probs=p_scen_probs,
                    overall_p50=proj_p50,
                ),
                use_container_width=True,
                config=PLOTLY_CLEAN_CONFIG,
                config=PLOTLY_CLEAN_CONFIG,
            )
        with g_right:
            st.plotly_chart(
                build_player_last5_trend_chart(
                    recent_games=recent5,
                    full_name=str(p_info["full_name"]),
                    metric_col=sel_m_col,
                    metric_label=sel_m_lbl,
                    proj_p10=proj_p10,
                    proj_p50=proj_p50,
                    proj_p90=proj_p90,
                ),
                use_container_width=True,
                config=PLOTLY_CLEAN_CONFIG,
                config=PLOTLY_CLEAN_CONFIG,
            )

        t_left, t_right = st.columns([6.0, 4.0])
        with t_left:
            st.markdown(f"#### Bitacora Real — Ultimos {len(recent5)} Partidos Jugados (Corte Sem {as_of_w})")
            if not recent5:
                st.info("No se encontraron actuaciones previas registradas en la temporada actual antes de esta semana.")
            else:
                log_rows: list[dict[str, Any]] = []
                for g in reversed(recent5):
                    val_g = float(g.get(sel_m_col, 0.0))
                    sn_txt = f"{float(g['snap_pct']):.0f}%" if g.get("snap_pct") is not None else "N/D"
                    if p_pos == "QB":
                        att_i = int(g["pass_attempts"])
                        cmp_i = int(g["completions"])
                        cp_pct = f"{(cmp_i / att_i * 100.0):.0f}%" if att_i > 0 else "0%"
                        log_rows.append({
                            "Partido": str(g["matchup_label"]),
                            "Resultado": str(g["result_label"]),
                            "Snaps": sn_txt,
                            "Comp/Att": f"{cmp_i}/{att_i} ({cp_pct})",
                            "Pass Yds": float(g["passing_yards"]),
                            "Pass TD / INT": f"{g['passing_tds']} / {g['interceptions']}",
                            "Car / Rush Yds": f"{g['carries']} / {float(g['rushing_yards']):.0f}y",
                            "Vs P50 Hoy": "✅ Supero" if val_g >= proj_p50 else "➖ Debajo",
                        })
                    else:
                        log_rows.append({
                            "Partido": str(g["matchup_label"]),
                            "Resultado": str(g["result_label"]),
                            "Snaps": sn_txt,
                            "Tgt / Rec": f"{g['targets']} / {g['receptions']}",
                            "Rec Yds": float(g["receiving_yards"]),
                            "Car / Rush Yds": f"{g['carries']} / {float(g['rushing_yards']):.0f}y",
                            "Total Yds": float(g["scrimmage_yards"]),
                            "TDs": int(g["total_tds"]),
                            "Vs P50 Hoy": "✅ Supero" if val_g >= proj_p50 else "➖ Debajo",
                        })
                st.dataframe(log_rows, hide_index=True, use_container_width=True)

        with t_right:
            st.markdown("#### Desglose Proyectado en los 5 Escenarios")
            p_sc_rows = by_scen_df.filter(pl.col("gsis_id") == p_gid).to_dicts()
            mini_table: list[dict[str, Any]] = []
            for sr in p_sc_rows:
                reg_enum = ScoreRegime(str(sr["scenario_bucket"]))
                mini_table.append({
                    "Escenario": SCENARIO_SHORT_AXIS[reg_enum],
                    "Prob.": f"{p_scen_probs[reg_enum] * 100:.1f}%",
                    "Volumen Medio": (
                        f"{float(sr['pass_att_mean']):.1f} att"
                        if p_pos == "QB"
                        else f"{float(sr['car_mean']):.1f} car | {float(sr['tgt_mean']):.1f} tgt"
                    ),
                    "Mediana P50": (
                        f"{float(sr['pass_yds_p50']):.0f} yds"
                        if p_pos == "QB"
                        else f"{float(sr['scrim_yds_p50']):.0f} yds"
                    ),
                    "1+ TD": (
                        f"{float(sr['pass_tds_mean']):.2f} TD"
                        if p_pos == "QB"
                        else f"{float(sr['anytime_td_pct']):.1f}%"
                    ),
                })
            st.dataframe(mini_table, hide_index=True, use_container_width=True)

        if sched_row.get("home_score") is not None:
            with st.expander("Comparar Jugador contra Box-Score Real de Este Partido"):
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
                "🩺 Impacto de Bajas / Reporte Oficial NFL (Plantilla Sana vs. Escenario Activo)",
            ],
            horizontal=True,
            key=f"tab4_mode_{sel_game_id}",
        )

        led_aug = sim_out.ledger.with_columns(
            (pl.col("receiving_yards") + pl.col("rushing_yards")).alias("scrimmage_yards")
        )

        if comp_mode.startswith("⚔️"):
            all_p_labels = list(p_selector_map.keys())
            idx_b = min(1, len(all_p_labels) - 1)
            ca, cb, cm = st.columns([4, 4, 4])
            with ca:
                lbl_a = st.selectbox("Jugador A", all_p_labels, index=0, key=f"tab4_pa_{sel_game_id}")
            with cb:
                lbl_b = st.selectbox("Jugador B", all_p_labels, index=idx_b, key=f"tab4_pb_{sel_game_id}")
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
                    key=f"tab4_metric_{sel_game_id}",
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
                    f"<div style='text-align:center; padding:12px; border:2px solid {vis_a.accent_color}; border-radius:10px; background:#0F172A55;'>"
                    f"<img src='{ph_a}' width='85' style='border-radius:50%;'/><br/>"
                    f"<span style='font-size:1.1rem; font-weight:800;'>{pa['full_name']}</span> ({pa['team_abbr']} - {pa['position']})<br/>"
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
                    f"<div style='text-align:center; padding:12px; border:2px solid {vis_b.accent_color}; border-radius:10px; background:#0F172A55;'>"
                    f"<img src='{ph_b}' width='85' style='border-radius:50%;'/><br/>"
                    f"<span style='font-size:1.1rem; font-weight:800;'>{pb['full_name']}</span> ({pb['team_abbr']} - {pb['position']})<br/>"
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
                config=PLOTLY_CLEAN_CONFIG,
                config=PLOTLY_CLEAN_CONFIG,
            )
        else:
            if all_inj_entries:
                st.markdown("#### Reporte Oficial de Lesiones NFL Detectado (`injuries.parquet`)")
                inj_tbl = [
                    {
                        "Equipo": ie.team_abbr,
                        "Jugador": ie.full_name,
                        "Pos": ie.position,
                        "Estatus Oficial": ie.report_status,
                        "Practica": ie.practice_status,
                        "Lesion": ie.primary_injury,
                        "Traduccion Motor": ie.summary_note,
                    }
                    for ie in all_inj_entries
                ]
                st.dataframe(inj_tbl, hide_index=True, use_container_width=True)

            if not effective_overrides:
                st.info(
                    "👈 Activa el **Reporte oficial NFL** o marca jugadores manualmente como **BAJA (OUT)**, "
                    "**Descanso Q2** o **Tocado** en el panel izquierdo para cuantificar la redistribucion de volumen."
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

    with tab_teams:
        _render_teams_and_standings_tab(
            league_df=league_profiles_df,
            bundle=bundle,
            weekly_ctx=weekly_ctx,
            away_vis=away_vis,
            home_vis=home_vis,
            team_catalog=team_catalog,
            as_of_week=as_of_w,
        )

    with tab_audit:
        _render_walk_forward_audit_tab()


if __name__ == "__main__":
    main()
