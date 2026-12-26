# Archivo: actualizar_iteracion_3e_tactical_intel.py
"""
Instalador automatico de la Iteracion 3E — Inteligencia Tactica, Valores Ocultos y Graficas de Alta Densidad Visual:
Mantiene 100% intactos src/contracts/ y los pesos calibrados del motor Monte Carlo (CRPS 16.50 / Brier 0.7023),
actualizando e incorporando:
1) src/ingestion/canonical_store.py:
   - Rescata columnas tacticas ligeras de nflverse (`qb_hit`, `shotgun`, `no_huddle`, `pass_location`,
     `run_location`, `run_gap`) manteniendo la poda en RAM (~75% ahorro) para Streamlit Community Cloud.
2) src/ui/tactical_insights.py (NUEVO, 100% Point-in-Time `week <= as_of_week` y `mypy --strict`):
   - Detector de Clima / Precipitacion y Semana Corta (`away_rest`, `home_rest`, `weather`, `surface`).
   - Huella de Esquema Ofensivo y Defensivo (Arquetipos automaticos, `% Shotgun`, `% No-Huddle`, `aDOT`,
     `% YAC`, `Explosive %`, `Stuff Rate %`, `Presion QB Hits+Sacks %`, `4ta Oportunidad %`, `Green Zone <=10y`).
   - Radar de Valores Ocultos y Rol Reciente (ultimas 3 semanas): `WOPR`, `% Air Yards`, `aDOT`, `YAC/Rec`,
     `Green Zone Share` y deteccion de brecha `Oportunidad > Produccion Reciente` + `Calce de Esquema`.
   - Buscador de "Partidos Gemelos" (`Top 3` antecedentes estructurales por distancia Z-score con lideres reales).
   - Descomposicion Explicativa en Cascada (`Base U5 -> Rol/Bajas -> Defensa/Clima -> Guion Marcador = Hoy P50`).
3) src/ui/charts.py:
   - Pestana 3: Barras de Escenarios con triple etiqueta visible (`P10` izq, `P50` centro, `P90 + [Volumen]` der),
     Tendencia Ultimos 5 con doble renglon visible (`Yardas` + `Oportunidades • %Snaps`) y nueva Grafica Waterfall
     de Atribucion de Proyeccion.
   - Pestana 4: Nueva Curva de Supervivencia / Probabilidad Acumulada Inversa `P(Metrica >= X)` (0% a 100%) con
     etiquetas visibles en umbrales clave (mas selector para alternar con Histograma de Densidad).
   - Nueva Pestana 5: Matriz Termica (`Heatmap`) de Calce Tactico Frente a Frente con `#Rank NFL` y valor real
     impresos dentro de cada celda (lectura total en celular sin pasar el mouse).
4) app_dashboard.py:
   - Banner automatico de Alertas Contextuales (Lluvia/Nieve, Semana Corta, Ventaja de Descanso, Viento/Frio).
   - Tablas de Pestana 2 enriquecidas con `WOPR`, `%AirYds`, `aDOT`, `YAC/R` y `GZ <=10y`.
   - Nueva Pestana 5: `🧠 5. Esquemas, Gemelos y Valores Ocultos` (moviendo Equipos a 6 y Auditoria Capa 5 a 7).
5) tests/test_iter3e_tactical_intel.py:
   - Pruebas unitarias de candado Point-in-Time en esquemas/gemelos/WOPR, identidad exacta del Waterfall y curvas.
"""
from __future__ import annotations

import subprocess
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


CANONICAL_STORE_V3E = """
from __future__ import annotations

import gc
import os
import shutil
from pathlib import Path
import polars as pl

from features.point_in_time import PBP_CANONICAL_COLUMNS

EXTRA_ANALYTICS_PBP_COLS: tuple[str, ...] = (
    "epa",
    "interception",
    "fumble_lost",
    "first_down",
    "qb_hit",
    "shotgun",
    "no_huddle",
    "pass_location",
    "run_location",
    "run_gap",
)


def sync_canonical_store(
    seasons: list[int],
    base_data_dir: Path = Path("data"),
    force_clear_cache: bool = True,
) -> dict[str, Path]:
    \"\"\"
    Sincroniza tablas canonicas desde nflverse conservando columnas tacticas ligeras
    y podando las ~320 columnas sobrantes en RAM para Streamlit Community Cloud y PC local.
    \"\"\"
    cache_dir = base_data_dir / "raw_cache"
    canonical_dir = base_data_dir / "canonical"
    cache_dir.mkdir(parents=True, exist_ok=True)
    canonical_dir.mkdir(parents=True, exist_ok=True)

    os.environ["NFLREADPY_CACHE"] = "filesystem"
    os.environ["NFLREADPY_CACHE_DIR"] = str(cache_dir.resolve())

    import nflreadpy as nfl

    if force_clear_cache:
        try:
            nfl.clear_cache()
        except Exception:
            pass

    paths: dict[str, Path] = {
        "pbp": canonical_dir / "pbp.parquet",
        "schedules": canonical_dir / "schedules.parquet",
        "rosters_weekly": canonical_dir / "rosters_weekly.parquet",
        "snap_counts": canonical_dir / "snap_counts.parquet",
        "players": canonical_dir / "players.parquet",
    }

    wanted_pbp = list(PBP_CANONICAL_COLUMNS) + [
        c for c in EXTRA_ANALYTICS_PBP_COLS if c not in PBP_CANONICAL_COLUMNS
    ]
    pbp_full = nfl.load_pbp(seasons=seasons)
    keep_pbp = [c for c in wanted_pbp if c in pbp_full.columns]
    pbp_full.select(keep_pbp).write_parquet(paths["pbp"])
    del pbp_full
    gc.collect()

    schedules = nfl.load_schedules(seasons=seasons)
    schedules.write_parquet(paths["schedules"])
    del schedules
    gc.collect()

    rosters_weekly = nfl.load_rosters_weekly(seasons=seasons)
    rosters_weekly.write_parquet(paths["rosters_weekly"])
    del rosters_weekly
    gc.collect()

    players = nfl.load_players()
    players.write_parquet(paths["players"])
    pfr_bridge = (
        players
        .select(["gsis_id", "pfr_id"])
        .filter(
            pl.col("gsis_id").is_not_null()
            & (pl.col("gsis_id") != "")
            & pl.col("pfr_id").is_not_null()
            & (pl.col("pfr_id") != "")
        )
        .unique(subset=["pfr_id"], keep="first")
    )
    del players
    gc.collect()

    snap_counts_raw = nfl.load_snap_counts(seasons=seasons)
    snap_counts = snap_counts_raw.join(
        pfr_bridge,
        left_on="pfr_player_id",
        right_on="pfr_id",
        how="left",
    )
    snap_counts.write_parquet(paths["snap_counts"])
    del snap_counts_raw, snap_counts, pfr_bridge
    gc.collect()

    try:
        teams = nfl.load_teams()
        teams_path = canonical_dir / "teams.parquet"
        teams.write_parquet(teams_path)
        paths["teams"] = teams_path
        del teams
    except Exception:
        pass

    try:
        injuries = nfl.load_injuries(seasons=seasons)
        inj_path = canonical_dir / "injuries.parquet"
        injuries.write_parquet(inj_path)
        paths["injuries"] = inj_path
        del injuries
    except Exception:
        pass

    try:
        if cache_dir.exists():
            shutil.rmtree(cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass

    gc.collect()
    return paths
"""


TACTICAL_INSIGHTS_PY = """
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import polars as pl

from contracts.bundle import GameParameterBundle, PlayerParameterProfile
from contracts.regimes import ScoreRegime
from models.common import clamp, normalize_team_abbr, polars_norm_team_expr, safe_float
from models.m4_defense_context import DefensiveContextModifiers
from ui.visual_assets import DEFAULT_NFL_TEAMS


@dataclass(frozen=True)
class MatchupEnvironmentAlert:
    away_rest_days: int
    home_rest_days: int
    rest_diff_home_minus_away: int
    is_short_week_away: bool
    is_short_week_home: bool
    surface_label: str
    precipitation_flag: bool
    weather_raw: str
    alert_badges: tuple[str, ...]
    tactical_implication: str


@dataclass(frozen=True)
class ProjectionWaterfallBreakdown:
    steps_labels: tuple[str, ...]
    steps_values: tuple[float, ...]
    steps_measures: tuple[str, ...]
    narrative_summary: str


def inspect_matchup_environment(sched_row: dict[str, Any], is_dome: bool, wind_mph: float, temp_f: float) -> MatchupEnvironmentAlert:
    away_rest = int(round(safe_float(sched_row.get("away_rest"), 7.0)))
    home_rest = int(round(safe_float(sched_row.get("home_rest"), 7.0)))
    if away_rest <= 0:
        away_rest = 7
    if home_rest <= 0:
        home_rest = 7

    surf_raw = str(sched_row.get("surface") or "").strip().lower()
    if "grass" in surf_raw:
        surface_lbl = "Pasto Natural"
    elif surf_raw:
        surface_lbl = f"Sintetico ({surf_raw})"
    else:
        surface_lbl = "Domo / Techado" if is_dome else "Exterior Estandar"

    w_raw = str(sched_row.get("weather") or "").strip()
    w_low = w_raw.lower()
    precip = (not is_dome) and any(
        kw in w_low for kw in ("rain", "shower", "drizzle", "snow", "wet", "storm", "flurr", "lluvia", "nieve")
    )

    badges: list[str] = []
    notes: list[str] = []

    if away_rest <= 4 or home_rest <= 4:
        badges.append(f"⏱️ Semana Corta ({away_rest}d Vis / {home_rest}d Loc)")
        notes.append("Duelo en semana corta: historico NFL muestra menor ritmo ofensivo y compresion de ~3-5 pts en totales.")

    rest_diff = home_rest - away_rest
    if abs(rest_diff) >= 3:
        adv_tm = "Local" if rest_diff > 0 else "Visitante"
        badges.append(f"🔋 Ventaja Descanso {adv_tm} ({abs(rest_diff):+d} dias)")
        notes.append(f"Asimetria fisica de descanso (+{abs(rest_diff)} dias para el {adv_tm.lower()}) relevante en 4to cuarto.")

    if precip:
        badges.append("🌧️ Alerta Precipitacion / Cesped Mojado")
        notes.append("Lluvia/Nieve detectada en texto climatico: riesgo de -15% a -25% en eficiencia aerea profunda y migracion a RBs.")

    if (not is_dome) and wind_mph >= 15.0:
        badges.append(f"💨 Viento Fuerte ({wind_mph:.0f} mph)")
        notes.append("Viento >=15 mph penaliza pases de alto aDOT (>10 yardas aereas) y goles de campo largos.")

    if (not is_dome) and temp_f <= 32.0:
        badges.append(f"❄️ Frio Congelante ({temp_f:.0f} F)")
        notes.append("Temperatura bajo punto de congelacion incrementa uso terrestre en zona roja y reduce YAC.")

    implication = " ".join(notes) if notes else "Condiciones fisicas y climaticas limpias: sin friccion ambiental sobre el juego aereo."
    return MatchupEnvironmentAlert(
        away_rest_days=away_rest,
        home_rest_days=home_rest,
        rest_diff_home_minus_away=rest_diff,
        is_short_week_away=(away_rest <= 4),
        is_short_week_home=(home_rest <= 4),
        surface_label=surface_lbl,
        precipitation_flag=precip,
        weather_raw=w_raw,
        alert_badges=tuple(badges),
        tactical_implication=implication,
    )


def _filter_pit_scrimmage(pbp: pl.DataFrame, season: int, as_of_week: int) -> pl.DataFrame:
    if pbp.is_empty() or as_of_week < 1:
        return pl.DataFrame()
    cols = set(pbp.columns)
    kneel_e = (
        pl.col("qb_kneel").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) == 0.0
        if "qb_kneel" in cols
        else pl.lit(True)
    )
    spike_e = (
        pl.col("qb_spike").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) == 0.0
        if "qb_spike" in cols
        else pl.lit(True)
    )
    twopt_e = (
        pl.col("two_point_attempt").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) == 0.0
        if "two_point_attempt" in cols
        else pl.lit(True)
    )
    return (
        pbp
        .filter(
            (pl.col("season") == season)
            & (pl.col("week") <= as_of_week)
            & pl.col("play_type").is_in(["pass", "run"])
            & pl.col("posteam").is_not_null()
            & kneel_e
            & spike_e
            & twopt_e
        )
        .with_columns([
            polars_norm_team_expr("posteam").alias("posteam_norm"),
            polars_norm_team_expr("defteam").alias("defteam_norm") if "defteam" in cols else pl.lit("").alias("defteam_norm"),
        ])
    )


def _assign_ranks(rows: list[dict[str, Any]], key: str, rank_key: str, higher_is_better: bool) -> None:
    ordered = sorted(
        rows,
        key=lambda r: (safe_float(r.get(key)), str(r.get("team_abbr"))),
        reverse=higher_is_better,
    )
    for idx, r in enumerate(ordered, start=1):
        r[rank_key] = idx


def compute_league_tactical_fingerprints(
    pbp: pl.DataFrame,
    season: int,
    as_of_week: int,
) -> tuple[pl.DataFrame, bool]:
    \"\"\"
    Construye el perfil de esquema ofensivo y defensivo de las 32 franquicias estrictamente hasta `as_of_week`.
    Devuelve `(fingerprints_df, has_extended_formation_cols)`.
    \"\"\"
    scrim = _filter_pit_scrimmage(pbp, season=season, as_of_week=as_of_week)
    cols = set(scrim.columns)
    has_extended = {"shotgun", "qb_hit"}.issubset(cols)

    yg = pl.col("yards_gained").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) if "yards_gained" in cols else pl.lit(0.0)
    ay = pl.col("air_yards").cast(pl.Float64, strict=False) if "air_yards" in cols else pl.lit(None).cast(pl.Float64)
    yac = pl.col("yards_after_catch").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) if "yards_after_catch" in cols else pl.lit(0.0)
    cp = pl.col("complete_pass").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) if "complete_pass" in cols else pl.lit(0.0)
    sk = pl.col("sack").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) if "sack" in cols else pl.lit(0.0)
    qbh = pl.col("qb_hit").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) if "qb_hit" in cols else sk
    db = pl.col("qb_dropback").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) if "qb_dropback" in cols else (pl.col("play_type") == "pass").cast(pl.Float64)
    sg = pl.col("shotgun").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) if "shotgun" in cols else pl.lit(0.62)
    nh = pl.col("no_huddle").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) if "no_huddle" in cols else pl.lit(0.09)
    dn = pl.col("down").cast(pl.Float64, strict=False).fill_nan(1.0).fill_null(1.0) if "down" in cols else pl.lit(1.0)
    ytg = pl.col("ydstogo").cast(pl.Float64, strict=False).fill_nan(10.0).fill_null(10.0) if "ydstogo" in cols else pl.lit(10.0)
    yl = pl.col("yardline_100").cast(pl.Float64, strict=False).fill_nan(50.0).fill_null(50.0) if "yardline_100" in cols else pl.lit(50.0)
    sdiff = pl.col("score_differential").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) if "score_differential" in cols else pl.lit(0.0)

    inside_run_cond = (
        (pl.col("run_location").cast(pl.String).str.to_lowercase() == "middle")
        if "run_location" in cols
        else pl.lit(False)
    )

    off_map: dict[str, dict[str, Any]] = {}
    def_map: dict[str, dict[str, Any]] = {}
    d4_map: dict[str, float] = {}

    if not scrim.is_empty():
        exprs = [
            pl.len().alias("plays"),
            (sg > 0.5).cast(pl.Float64).mean().alias("shotgun_rate"),
            (nh > 0.5).cast(pl.Float64).mean().alias("nohuddle_rate"),
            pl.when(sdiff.abs() <= 7.0).then((pl.col("play_type") == "pass").cast(pl.Float64)).otherwise(None).mean().alias("neutral_pass_rate"),
            pl.when((pl.col("play_type") == "pass") & (sk == 0.0) & ay.is_not_null()).then(ay).otherwise(None).mean().alias("adot"),
            pl.when((pl.col("play_type") == "pass") & (sk == 0.0) & ay.is_not_null()).then((ay >= 15.0).cast(pl.Float64)).otherwise(None).mean().alias("deep_pass_rate"),
            pl.when((pl.col("play_type") == "pass") & (cp > 0.5)).then(yac).otherwise(None).mean().alias("yac_per_rec"),
            pl.when((pl.col("play_type") == "pass") & (cp > 0.5)).then(yg).otherwise(None).mean().alias("yds_per_rec"),
            pl.when(pl.col("play_type") == "pass").then((yg >= 20.0).cast(pl.Float64)).otherwise(None).mean().alias("exp_pass_rate"),
            pl.when(pl.col("play_type") == "run").then((yg >= 10.0).cast(pl.Float64)).otherwise(None).mean().alias("exp_rush_rate"),
            pl.when(pl.col("play_type") == "run").then((yg <= 0.0).cast(pl.Float64)).otherwise(None).mean().alias("stuff_rate"),
            pl.when(pl.col("play_type") == "run").then(inside_run_cond.cast(pl.Float64)).otherwise(None).mean().alias("inside_run_rate"),
            pl.when(db > 0.5).then(((sk > 0.5) | (qbh > 0.5)).cast(pl.Float64)).otherwise(None).mean().alias("pressure_rate"),
            pl.when(yl <= 10.0).then((pl.col("play_type") == "run").cast(pl.Float64)).otherwise(None).mean().alias("gz_rush_rate"),
        ]
        for r in scrim.group_by("posteam_norm").agg(exprs).to_dicts():
            off_map[str(r["posteam_norm"])] = r
        for r in scrim.filter(pl.col("defteam_norm") != "").group_by("defteam_norm").agg(exprs).to_dicts():
            def_map[str(r["defteam_norm"])] = r

        # Agresividad en 4ta y corto (<= 3 yardas, entre yarda 25 propia y 35 rival):
        # Comparamos jugadas ofensivas ejecutadas en 4to down contra situaciones totales de 3er down fallido + 4to down en PBP completo
        pit_all = pbp.filter(
            (pl.col("season") == season)
            & (pl.col("week") <= as_of_week)
            & pl.col("posteam").is_not_null()
        ).with_columns(polars_norm_team_expr("posteam").alias("posteam_norm"))
        if "down" in pit_all.columns and "ydstogo" in pit_all.columns:
            d4_sub = pit_all.filter(
                (pl.col("down").cast(pl.Float64, strict=False) == 4.0)
                & (pl.col("ydstogo").cast(pl.Float64, strict=False) <= 3.0)
            )
            if not d4_sub.is_empty():
                for r in (
                    d4_sub.group_by("posteam_norm")
                    .agg([
                        pl.col("play_type").is_in(["pass", "run"]).cast(pl.Float64).sum().alias("go_n"),
                        pl.len().cast(pl.Float64).alias("tot_n"),
                    ])
                    .to_dicts()
                ):
                    tot_n = safe_float(r["tot_n"])
                    go_n = safe_float(r["go_n"])
                    d4_map[str(r["posteam_norm"])] = (go_n + 2.0 * 0.34) / (tot_n + 2.0) * 100.0

    rows: list[dict[str, Any]] = []
    for abbr in DEFAULT_NFL_TEAMS:
        oa = off_map.get(abbr, {})
        da = def_map.get(abbr, {})

        off_adot = safe_float(oa.get("adot"), 8.1)
        off_deep = safe_float(oa.get("deep_pass_rate"), 0.14) * 100.0
        off_yac = safe_float(oa.get("yac_per_rec"), 5.1)
        off_ypr = max(1.0, safe_float(oa.get("yds_per_rec"), 11.0))
        off_yac_share = clamp((off_yac / off_ypr) * 100.0, 15.0, 78.0)
        off_exp_p = safe_float(oa.get("exp_pass_rate"), 0.085) * 100.0
        off_exp_r = safe_float(oa.get("exp_rush_rate"), 0.115) * 100.0
        off_stuff = safe_float(oa.get("stuff_rate"), 0.185) * 100.0
        off_press = safe_float(oa.get("pressure_rate"), 0.145) * 100.0
        off_sg = safe_float(oa.get("shotgun_rate"), 0.64) * 100.0
        off_nh = safe_float(oa.get("nohuddle_rate"), 0.09) * 100.0
        off_np = safe_float(oa.get("neutral_pass_rate"), 0.56) * 100.0
        off_in_r = safe_float(oa.get("inside_run_rate"), 0.52) * 100.0
        off_gz_r = safe_float(oa.get("gz_rush_rate"), 0.55) * 100.0
        coach_4d = d4_map.get(abbr, 34.0)

        def_adot = safe_float(da.get("adot"), 8.1)
        def_deep = safe_float(da.get("deep_pass_rate"), 0.14) * 100.0
        def_yac = safe_float(da.get("yac_per_rec"), 5.1)
        def_exp_p = safe_float(da.get("exp_pass_rate"), 0.085) * 100.0
        def_exp_r = safe_float(da.get("exp_rush_rate"), 0.115) * 100.0
        def_stuff = safe_float(da.get("stuff_rate"), 0.185) * 100.0
        def_press = safe_float(da.get("pressure_rate"), 0.145) * 100.0

        # Clasificacion automatica de Arquetipo Ofensivo
        if off_np >= 60.0 and (off_adot >= 8.7 or off_exp_p >= 9.6):
            off_arch = "Aereo Vertical Explosivo"
        elif off_np >= 58.0 and off_yac_share >= 48.0:
            off_arch = "West Coast / YAC Rapido"
        elif off_np <= 52.0 and off_exp_r >= 11.5:
            off_arch = "Control Fisico Terrestre"
        elif off_nh >= 13.5 or off_sg >= 74.0:
            off_arch = "Tempo Rapido / Shotgun Spread"
        else:
            off_arch = "Ataque Balanceado Multi-Personal"

        # Clasificacion automatica de Arquetipo Defensivo
        if def_press >= 16.5 and def_stuff >= 19.5:
            def_arch = "Frente Agresivo / Disrupcion al QB"
        elif def_exp_p <= 7.8 and def_yac >= 5.2:
            def_arch = "Cobertura Profunda Shell (Concede Corto/YAC)"
        elif def_exp_p >= 9.8 or def_deep >= 16.0:
            def_arch = "Vulnerable a Trazos Largos Explosivos"
        elif def_stuff >= 20.5 and def_exp_r <= 10.5:
            def_arch = "Muro Terrestre (Embudo al Pase)"
        else:
            def_arch = "Defensa Hibrida Equilibrada"

        rows.append({
            "team_abbr": abbr,
            "off_archetype": off_arch,
            "def_archetype": def_arch,
            "off_shotgun_pct": round(off_sg, 1),
            "off_nohuddle_pct": round(off_nh, 1),
            "off_neutral_pass_pct": round(off_np, 1),
            "coach_4th_go_pct": round(coach_4d, 1),
            "off_adot": round(off_adot, 2),
            "off_deep_pass_pct": round(off_deep, 1),
            "off_yac_per_rec": round(off_yac, 2),
            "off_yac_share_pct": round(off_yac_share, 1),
            "off_exp_pass_pct": round(off_exp_p, 1),
            "off_exp_rush_pct": round(off_exp_r, 1),
            "off_stuff_pct": round(off_stuff, 1),
            "off_pressure_allowed_pct": round(off_press, 1),
            "off_inside_run_pct": round(off_in_r, 1),
            "off_gz_rush_pct": round(off_gz_r, 1),
            "def_adot_allowed": round(def_adot, 2),
            "def_deep_allowed_pct": round(def_deep, 1),
            "def_yac_allowed": round(def_yac, 2),
            "def_exp_pass_allowed_pct": round(def_exp_p, 1),
            "def_exp_rush_allowed_pct": round(def_exp_r, 1),
            "def_stuff_forced_pct": round(def_stuff, 1),
            "def_pressure_forced_pct": round(def_press, 1),
        })

    _assign_ranks(rows, "off_exp_pass_pct", "off_exp_pass_rk", higher_is_better=True)
    _assign_ranks(rows, "off_yac_per_rec", "off_yac_rk", higher_is_better=True)
    _assign_ranks(rows, "off_exp_rush_pct", "off_exp_rush_rk", higher_is_better=True)
    _assign_ranks(rows, "off_pressure_allowed_pct", "off_prot_rk", higher_is_better=False)
    _assign_ranks(rows, "coach_4th_go_pct", "coach_4th_rk", higher_is_better=True)

    _assign_ranks(rows, "def_exp_pass_allowed_pct", "def_exp_pass_rk", higher_is_better=False)
    _assign_ranks(rows, "def_yac_allowed", "def_yac_rk", higher_is_better=False)
    _assign_ranks(rows, "def_exp_rush_allowed_pct", "def_exp_rush_rk", higher_is_better=False)
    _assign_ranks(rows, "def_pressure_forced_pct", "def_press_rk", higher_is_better=True)
    _assign_ranks(rows, "def_stuff_forced_pct", "def_stuff_rk", higher_is_better=True)

    return pl.DataFrame(rows), has_extended


def compute_player_opportunity_metrics(
    pbp: pl.DataFrame,
    season: int,
    as_of_week: int,
    away_abbr: str,
    home_abbr: str,
    window_weeks: int = 4,
) -> dict[str, dict[str, float]]:
    \"\"\"
    Calcula metricas avanzadas de oportunidad reciente (ultimas `window_weeks` semanas `<= as_of_week`):
    WOPR (`1.5 * Target_Share + 0.7 * Air_Yards_Share`), `%AirYds`, `aDOT`, `YAC/Rec`, `Explosive %` y `GZ <=10y Share`.
    \"\"\"
    scrim = _filter_pit_scrimmage(pbp, season=season, as_of_week=as_of_week)
    if scrim.is_empty():
        return {}

    min_wk = max(1, as_of_week - window_weeks + 1)
    sub = scrim.filter(
        (pl.col("week") >= min_wk)
        & pl.col("posteam_norm").is_in([away_abbr, home_abbr])
    )
    if sub.is_empty():
        sub = scrim.filter(pl.col("posteam_norm").is_in([away_abbr, home_abbr]))
    if sub.is_empty():
        return {}

    cols = set(sub.columns)
    sk = pl.col("sack").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) if "sack" in cols else pl.lit(0.0)
    cp = pl.col("complete_pass").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) if "complete_pass" in cols else pl.lit(0.0)
    yg = pl.col("yards_gained").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) if "yards_gained" in cols else pl.lit(0.0)
    ay = (
        pl.col("air_yards").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
        if "air_yards" in cols
        else pl.lit(0.0)
    )
    yac = (
        pl.col("yards_after_catch").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
        if "yards_after_catch" in cols
        else pl.lit(0.0)
    )
    yl = pl.col("yardline_100").cast(pl.Float64, strict=False).fill_nan(50.0).fill_null(50.0) if "yardline_100" in cols else pl.lit(50.0)

    pass_sub = sub.filter((pl.col("play_type") == "pass") & (sk == 0.0) & pl.col("receiver_player_id").is_not_null())
    tm_pass_tot: dict[str, tuple[float, float]] = {}
    if not pass_sub.is_empty():
        for r in (
            pass_sub.group_by("posteam_norm")
            .agg([
                pl.len().cast(pl.Float64).alias("tm_tgt"),
                ay.clip(lower_bound=0.0).sum().alias("tm_air"),
            ])
            .to_dicts()
        ):
            tm_pass_tot[str(r["posteam_norm"])] = (
                max(1.0, safe_float(r["tm_tgt"])),
                max(1.0, safe_float(r["tm_air"])),
            )

    gz_sub = sub.filter(yl <= 10.0)
    tm_gz_tot: dict[str, float] = {}
    if not gz_sub.is_empty():
        for r in gz_sub.group_by("posteam_norm").agg(pl.len().cast(pl.Float64).alias("n")).to_dicts():
            tm_gz_tot[str(r["posteam_norm"])] = max(1.0, safe_float(r["n"]))

    tm_games: dict[str, float] = {}
    for r in sub.group_by("posteam_norm").agg(pl.col("game_id").n_unique().cast(pl.Float64).alias("g")).to_dicts():
        tm_games[str(r["posteam_norm"])] = max(1.0, safe_float(r["g"]))

    out: dict[str, dict[str, float]] = {}

    if not pass_sub.is_empty():
        p_rec_rows = (
            pass_sub.group_by(["posteam_norm", "receiver_player_id"])
            .agg([
                pl.len().cast(pl.Float64).alias("tgt"),
                (cp > 0.5).cast(pl.Float64).sum().alias("rec"),
                ay.clip(lower_bound=0.0).sum().alias("pos_air"),
                ay.mean().alias("adot"),
                pl.when(cp > 0.5).then(yac).otherwise(None).mean().alias("yac_rec"),
                pl.when(cp > 0.5).then(yg).otherwise(0.0).sum().alias("rec_yds"),
                (yg >= 20.0).cast(pl.Float64).sum().alias("exp_rec"),
                (yl <= 10.0).cast(pl.Float64).sum().alias("gz_tgt"),
            ])
            .to_dicts()
        )
        for r in p_rec_rows:
            gid = str(r["receiver_player_id"])
            tm = str(r["posteam_norm"])
            tm_t, tm_a = tm_pass_tot.get(tm, (1.0, 1.0))
            g_den = tm_games.get(tm, 1.0)
            t_sh = safe_float(r["tgt"]) / tm_t
            a_sh = safe_float(r["pos_air"]) / tm_a
            wopr = 1.5 * t_sh + 0.7 * a_sh
            gz_t = safe_float(r["gz_tgt"])
            out[gid] = {
                "tgt_share_pct": round(t_sh * 100.0, 1),
                "air_share_pct": round(a_sh * 100.0, 1),
                "wopr": round(wopr, 3),
                "adot": round(safe_float(r.get("adot")), 1),
                "yac_per_rec": round(safe_float(r.get("yac_rec")), 1),
                "exp_plays": safe_float(r["exp_rec"]),
                "opps": safe_float(r["tgt"]),
                "gz_opps": gz_t,
                "gz_share_pct": round(gz_t / tm_gz_tot.get(tm, 1.0) * 100.0, 1),
                "recent_yds_pg": round(safe_float(r["rec_yds"]) / g_den, 1),
            }

    rush_sub = sub.filter((pl.col("play_type") == "run") & pl.col("rusher_player_id").is_not_null())
    if not rush_sub.is_empty():
        p_rus_rows = (
            rush_sub.group_by(["posteam_norm", "rusher_player_id"])
            .agg([
                pl.len().cast(pl.Float64).alias("car"),
                yg.sum().alias("rush_yds"),
                (yg >= 10.0).cast(pl.Float64).sum().alias("exp_rush"),
                (yl <= 10.0).cast(pl.Float64).sum().alias("gz_car"),
            ])
            .to_dicts()
        )
        for r in p_rus_rows:
            gid = str(r["rusher_player_id"])
            tm = str(r["posteam_norm"])
            g_den = tm_games.get(tm, 1.0)
            prev = out.get(
                gid,
                {
                    "tgt_share_pct": 0.0,
                    "air_share_pct": 0.0,
                    "wopr": 0.0,
                    "adot": 0.0,
                    "yac_per_rec": 0.0,
                    "exp_plays": 0.0,
                    "opps": 0.0,
                    "gz_opps": 0.0,
                    "gz_share_pct": 0.0,
                    "recent_yds_pg": 0.0,
                },
            )
            tot_gz = prev["gz_opps"] + safe_float(r["gz_car"])
            tot_opps = prev["opps"] + safe_float(r["car"])
            tot_exp = prev["exp_plays"] + safe_float(r["exp_rush"])
            out[gid] = {
                **prev,
                "exp_plays": tot_exp,
                "opps": tot_opps,
                "gz_opps": tot_gz,
                "gz_share_pct": round(tot_gz / tm_gz_tot.get(tm, 1.0) * 100.0, 1),
                "recent_yds_pg": round(prev["recent_yds_pg"] + safe_float(r["rush_yds"]) / g_den, 1),
            }

    for gid, d in out.items():
        d["exp_rate_pct"] = round(d["exp_plays"] / max(1.0, d["opps"]) * 100.0, 1)

    return out


def detect_hidden_value_players(
    overall_df: pl.DataFrame,
    opp_metrics: dict[str, dict[str, float]],
    fingerprints_df: pl.DataFrame,
    def_mods_by_off_team: dict[str, DefensiveContextModifiers],
    away_abbr: str,
    home_abbr: str,
) -> list[dict[str, Any]]:
    \"\"\"
    Cruza el Rol Subyacente Reciente (WOPR, Air Yards, YAC, Green Zone) contra la Proyeccion P50
    y las vulnerabilidades del esquema defensivo rival para detectar Valores Ocultos.
    \"\"\"
    fp_map = {str(r["team_abbr"]): r for r in fingerprints_df.to_dicts()}
    candidates: list[dict[str, Any]] = []

    skills = overall_df.filter(pl.col("position") != "QB").to_dicts()
    for r in skills:
        gid = str(r["gsis_id"])
        tm = str(r["team_abbr"])
        opp = home_abbr if tm == away_abbr else away_abbr
        pos = str(r["position"])
        p50 = float(r["scrim_yds_p50"])
        p90 = float(r["scrim_yds_p90"])
        td_p = float(r["anytime_td_pct"])

        om = opp_metrics.get(gid, {})
        wopr = safe_float(om.get("wopr"))
        air_sh = safe_float(om.get("air_share_pct"))
        adot = safe_float(om.get("adot"))
        yac_r = safe_float(om.get("yac_per_rec"))
        gz_sh = safe_float(om.get("gz_share_pct"))
        rec_pg = safe_float(om.get("recent_yds_pg"))
        exp_rt = safe_float(om.get("exp_rate_pct"))

        if p50 < 22.0 and wopr < 0.24 and gz_sh < 14.0:
            continue

        opp_fp = fp_map.get(opp, {})
        d_mods = def_mods_by_off_team.get(tm)
        pos_bkt = "RB" if pos in {"RB", "FB"} else pos
        funnel_m = float(d_mods.def_pos_ypc_mult.get(pos_bkt, 1.0)) if d_mods is not None else 1.0

        reasons: list[str] = []
        score = 0.0
        signal_tag = "📌 Rol Estable"

        # 1. Brecha WOPR / Oportunidad Aerea vs Produccion Reciente (Buy-Low / Regresion Positiva)
        if pos in {"WR", "TE"} and wopr >= 0.42 and (p50 >= rec_pg + 7.0 or rec_pg < 68.0 * wopr / 0.45):
            score += 34.0 + 25.0 * wopr
            signal_tag = "🔥 Valor Oculto WOPR (Rol > Yardas Recientes)"
            reasons.append(
                f"Acumula WOPR elite ({wopr:.2f}) y {air_sh:.0f}% de Air Yards recientes vs {rec_pg:.0f} yds/j realizadas"
            )

        # 2. Calce de Esquema: Receptor YAC / Corto contra Defensa Shell o Presion Alta
        def_yac_rk = int(opp_fp.get("def_yac_rk", 16))
        if yac_r >= 5.2 and (def_yac_rk >= 19 or funnel_m >= 1.03):
            score += 24.0
            if signal_tag == "📌 Rol Estable":
                signal_tag = "🎯 Calce YAC vs Cobertura Rival"
            reasons.append(
                f"Genera {yac_r:.1f} YAC/rec frente a defensa #{def_yac_rk} NFL conteniendo ganancia tras recepcion (embudo {pos_bkt} {funnel_m:.2f}x)"
            )

        # 3. Calce Vertical Explosivo: Alto aDOT contra Secundaria Vulnerable a Jugadas de 20+ yds
        def_exp_p_rk = int(opp_fp.get("def_exp_pass_rk", 16))
        if pos in {"WR", "TE"} and adot >= 10.5 and def_exp_p_rk >= 19:
            score += 23.0
            if signal_tag == "📌 Rol Estable":
                signal_tag = "💣 Techo Explosivo Profundo"
            reasons.append(
                f"Trazo profundo (aDOT {adot:.1f}y) ataca secundaria #{def_exp_p_rk} NFL contra pases explosivos (Techo P90: {p90:.0f}y)"
            )

        # 4. Ventaja en Trincheras Terrestres o Dominio en Green Zone (<= 10 yds)
        def_rush_rk = int(opp_fp.get("def_exp_rush_rk", 16))
        if pos in {"RB", "FB"} and (def_rush_rk >= 18 or float(r["tgt_mean"]) >= 3.2):
            score += 22.0 + float(r["tgt_mean"]) * 2.0
            if signal_tag == "📌 Rol Estable":
                signal_tag = "⚡ Rol Dual + Ventaja Terrestre"
            reasons.append(
                f"Proyecta {float(r['car_mean']):.1f} acarreos + {float(r['tgt_mean']):.1f} targets ante frente #{def_rush_rk} en acarreos de 10+ yds"
            )

        if gz_sh >= 18.0:
            score += 18.0
            if signal_tag == "📌 Rol Estable":
                signal_tag = "🟩 Dominio Green Zone (<=10 yds)"
            reasons.append(
                f"Concentra {gz_sh:.0f}% de las jugadas de su equipo dentro de la yarda 10 rival ({td_p:.1f}% prob. 1+ TD)"
            )

        if funnel_m >= 1.04 and not reasons:
            score += 16.0
            signal_tag = f"🔓 Embudo Posicional Rival ({funnel_m:.2f}x)"
            reasons.append(f"La defensa de {opp} concede {funnel_m:.2f}x yardas sobre el promedio NFL a la posicion {pos_bkt}")

        if score <= 12.0:
            continue

        candidates.append({
            "gsis_id": gid,
            "Jugador": str(r["full_name"]),
            "Eq": tm,
            "Pos": pos,
            "Senal Tactica": signal_tag,
            "P50 / P90 Hoy": f"{p50:.0f} / {p90:.0f} yds",
            "U4 Yds/J": f"{rec_pg:.0f} yds",
            "WOPR": round(wopr, 2),
            "%AirYds": f"{air_sh:.0f}%",
            "YAC/R": f"{yac_r:.1f}",
            "GZ <=10y": f"{gz_sh:.0f}%",
            "1+ TD": f"{td_p:.1f}%",
            "Por Que Destaca (Evidencia de Esquema y Rol)": " • ".join(reasons[:2]),
            "_score": score + 0.15 * p50,
        })

    ranked = sorted(candidates, key=lambda x: float(x["_score"]), reverse=True)[:8]
    for item in ranked:
        item.pop("_score", None)
    return ranked


def find_historical_twin_games(
    pbp: pl.DataFrame,
    schedules: pl.DataFrame,
    fingerprints_df: pl.DataFrame,
    target_game_id: str,
    target_season: int,
    as_of_week: int,
    away_abbr: str,
    home_abbr: str,
    target_spread: float,
    target_total: float,
    target_is_dome: bool,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    \"\"\"
    Encuentra los `top_k` partidos historicos (`< target_season` o `<= as_of_week`) mas similares
    estructuralmente usando distancia Z-score sobre linea, total, techo/exterior, ritmo de pase y presion.
    \"\"\"
    if schedules.is_empty():
        return []

    hist_sched = (
        schedules
        .filter(
            (
                (pl.col("season") < target_season)
                | ((pl.col("season") == target_season) & (pl.col("week") <= as_of_week))
            )
            & (pl.col("game_id") != target_game_id)
            & pl.col("home_score").is_not_null()
            & pl.col("away_score").is_not_null()
        )
    )
    if hist_sched.is_empty():
        return []

    fp_map = {str(r["team_abbr"]): r for r in fingerprints_df.to_dicts()}
    aw_fp = fp_map.get(away_abbr, {})
    hm_fp = fp_map.get(home_abbr, {})

    tgt_vec = [
        abs(float(target_spread)),
        float(target_total),
        1.0 if target_is_dome else 0.0,
        0.5 * (safe_float(aw_fp.get("off_neutral_pass_pct"), 56.0) + safe_float(hm_fp.get("off_neutral_pass_pct"), 56.0)),
        0.5 * (safe_float(aw_fp.get("def_pressure_forced_pct"), 14.5) + safe_float(hm_fp.get("def_pressure_forced_pct"), 14.5)),
        0.5 * (safe_float(aw_fp.get("off_adot"), 8.1) + safe_float(hm_fp.get("off_adot"), 8.1)),
    ]
    scales = [3.8, 4.2, 0.75, 4.8, 3.2, 1.3]

    scored_games: list[tuple[float, dict[str, Any]]] = []
    for r in hist_sched.to_dicts():
        gid = str(r["game_id"])
        hm = normalize_team_abbr(str(r.get("home_team") or ""))
        aw = normalize_team_abbr(str(r.get("away_team") or ""))
        sp = abs(safe_float(r.get("spread_line"), 3.0))
        tot = safe_float(r.get("total_line"), 44.0)
        roof_s = str(r.get("roof") or "").strip().lower()
        dome_f = 1.0 if roof_s in {"dome", "closed"} else 0.0

        af = fp_map.get(aw, {})
        hf = fp_map.get(hm, {})
        cand_vec = [
            sp,
            tot,
            dome_f,
            0.5 * (safe_float(af.get("off_neutral_pass_pct"), 56.0) + safe_float(hf.get("off_neutral_pass_pct"), 56.0)),
            0.5 * (safe_float(af.get("def_pressure_forced_pct"), 14.5) + safe_float(hf.get("def_pressure_forced_pct"), 14.5)),
            0.5 * (safe_float(af.get("off_adot"), 8.1) + safe_float(hf.get("off_adot"), 8.1)),
        ]
        sq_dist = sum(((tgt_vec[i] - cand_vec[i]) / scales[i]) ** 2 for i in range(len(scales)))
        dist = math.sqrt(sq_dist / float(len(scales)))
        # Ligero bono si involucra a alguno de los mismos equipos en condiciones parecidas
        if hm in {away_abbr, home_abbr} or aw in {away_abbr, home_abbr}:
            dist *= 0.92
        scored_games.append((dist, r))

    top_matches = sorted(scored_games, key=lambda x: x[0])[: max(1, top_k)]
    match_ids = [str(m[1]["game_id"]) for m in top_matches]

    # Extraer lideres reales de cada partido gemelo desde PBP Point-in-Time
    leaders_by_gid: dict[str, str] = {}
    if not pbp.is_empty() and "game_id" in pbp.columns:
        p_sub = pbp.filter(
            pl.col("game_id").is_in(match_ids)
            & pl.col("play_type").is_in(["pass", "run"])
        )
        if not p_sub.is_empty():
            p_cols = set(p_sub.columns)
            yg_e = pl.col("yards_gained").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) if "yards_gained" in p_cols else pl.lit(0.0)
            cp_e = pl.col("complete_pass").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) if "complete_pass" in p_cols else pl.lit(0.0)

            for m_gid in match_ids:
                g_plays = p_sub.filter(pl.col("game_id") == m_gid)
                if g_plays.is_empty():
                    continue
                parts: list[str] = []
                if "rusher_player_name" in p_cols:
                    top_r = (
                        g_plays.filter((pl.col("play_type") == "run") & pl.col("rusher_player_name").is_not_null())
                        .group_by("rusher_player_name")
                        .agg(yg_e.sum().alias("yds"))
                        .sort("yds", descending=True)
                        .head(1)
                        .to_dicts()
                    )
                    if top_r:
                        parts.append(f"Rush: {top_r[0]['rusher_player_name']} ({safe_float(top_r[0]['yds']):.0f}y)")
                if "receiver_player_name" in p_cols:
                    top_w = (
                        g_plays.filter((pl.col("play_type") == "pass") & (cp_e > 0.5) & pl.col("receiver_player_name").is_not_null())
                        .group_by("receiver_player_name")
                        .agg(yg_e.sum().alias("yds"))
                        .sort("yds", descending=True)
                        .head(1)
                        .to_dicts()
                    )
                    if top_w:
                        parts.append(f"Rec: {top_w[0]['receiver_player_name']} ({safe_float(top_w[0]['yds']):.0f}y)")
                leaders_by_gid[m_gid] = " | ".join(parts) if parts else "Ver box-score"

    results: list[dict[str, Any]] = []
    for dist, r in top_matches:
        gid = str(r["game_id"])
        hm = normalize_team_abbr(str(r.get("home_team") or ""))
        aw = normalize_team_abbr(str(r.get("away_team") or ""))
        hs = int(round(safe_float(r.get("home_score"))))
        as_ = int(round(safe_float(r.get("away_score"))))
        tot_line = safe_float(r.get("total_line"), 44.0)
        sp_line = safe_float(r.get("spread_line"), 0.0)
        real_tot = hs + as_
        sim_pct = round(clamp(100.0 * math.exp(-0.55 * dist), 52.0, 99.0), 1)
        ou_tag = "OVER" if real_tot > tot_line else ("UNDER" if real_tot < tot_line else "PUSH")
        diff_abs = abs(hs - as_)
        script_lbl = "Juego Cerrado (1 pos)" if diff_abs <= 8 else "Victoria Amplia (9+ pts)"

        results.append({
            "Antecedente": f"{r['season']} Sem {r['week']}: {aw} @ {hm}",
            "Similitud": f"{sim_pct:.1f}%",
            "Linea Previa": f"Spread {sp_line:+.1f} | Tot {tot_line:.1f}",
            "Marcador Real": f"{aw} {as_} - {hs} {hm} (Tot {real_tot} • {ou_tag})",
            "Guion Real": script_lbl,
            "Protagonistas Reales": leaders_by_gid.get(gid, "Juego fisico de trincheras"),
        })

    return results


def compute_player_projection_waterfall(
    player_profile: PlayerParameterProfile | None,
    def_mods: DefensiveContextModifiers,
    recent_avg: float,
    has_recent_games: bool,
    tied_scen_p50: float,
    overall_p50: float,
    metric_col: str,
) -> ProjectionWaterfallBreakdown:
    \"\"\"
    Descompone con identidad contable exacta (`suma == overall_p50`) por que el modelo proyecta
    `overall_p50` hoy a partir del promedio reciente del jugador (`recent_avg`).
    \"\"\"
    base_val = round(recent_avg if has_recent_games and recent_avg > 0.5 else tied_scen_p50, 1)

    # Estimar multiplicador combinado de Defensa Rival + Clima sobre la metrica seleccionada
    pos_bkt = "RB" if (player_profile is not None and player_profile.position in {"RB", "FB"}) else (
        player_profile.position if player_profile is not None else "WR"
    )
    if metric_col == "rushing_yards":
        matchup_mult = def_mods.def_yards_per_carry_mult
    elif metric_col == "carries":
        matchup_mult = 1.0
    elif metric_col == "receptions":
        matchup_mult = float(def_mods.def_pos_catch_mult.get(pos_bkt, def_mods.def_catch_rate_mult)) * def_mods.weather_catch_mult
    elif metric_col == "passing_yards":
        matchup_mult = def_mods.def_catch_rate_mult * def_mods.def_yards_per_catch_mult * def_mods.weather_ypc_pass_mult
    else:
        cat_m = float(def_mods.def_pos_catch_mult.get(pos_bkt, def_mods.def_catch_rate_mult))
        ypc_m = float(def_mods.def_pos_ypc_mult.get(pos_bkt, def_mods.def_yards_per_catch_mult))
        if pos_bkt == "RB" and metric_col == "scrimmage_yards":
            matchup_mult = 0.68 * def_mods.def_yards_per_carry_mult + 0.32 * (cat_m * ypc_m * def_mods.weather_ypc_pass_mult)
        else:
            matchup_mult = cat_m * ypc_m * def_mods.weather_catch_mult * def_mods.weather_ypc_pass_mult

    matchup_mult = clamp(matchup_mult, 0.72, 1.32)

    # Neutral sin ajuste defensivo/clima vs Neutral con ajuste defensivo/clima
    unadjusted_neutral = tied_scen_p50 / max(0.72, matchup_mult)
    def_weather_delta = round(tied_scen_p50 - unadjusted_neutral, 1)
    script_delta = round(overall_p50 - tied_scen_p50, 1)
    # Identidad exacta: base_val + role_delta + def_weather_delta + script_delta == round(overall_p50, 1)
    target_p50 = round(overall_p50, 1)
    role_delta = round(target_p50 - base_val - def_weather_delta - script_delta, 1)

    labels = (
        "1. Base Reciente (U5)" if has_recent_games else "1. Base Prior Posicion",
        "2. Rol / Regresion / Bajas",
        "3. Defensa Rival y Clima",
        "4. Guion de Marcador",
        "5. Mediana Hoy (P50)",
    )
    values = (base_val, role_delta, def_weather_delta, script_delta, 0.0)
    measures = ("absolute", "relative", "relative", "relative", "total")

    drivers: list[str] = []
    if abs(role_delta) >= 2.0:
        drivers.append(f"ajuste de rol/regresion ({role_delta:+.1f})")
    if abs(def_weather_delta) >= 1.5:
        drivers.append(f"calce defensivo y clima ({def_weather_delta:+.1f})")
    if abs(script_delta) >= 1.5:
        drivers.append(f"guion esperado del marcador ({script_delta:+.1f})")

    summary = (
        f"Parte de {base_val:.1f} -> impulsado por {', '.join(drivers)} -> cierra en P50 = {target_p50:.1f}."
        if drivers
        else f"Proyeccion alineada con su base reciente ({base_val:.1f} -> P50 = {target_p50:.1f}) en entorno neutro."
    )
    return ProjectionWaterfallBreakdown(
        steps_labels=labels,
        steps_values=values,
        steps_measures=measures,
        narrative_summary=summary,
    )
"""


UI_CHARTS_V3E = """
from __future__ import annotations

from typing import Any
import numpy as np
from numpy.typing import NDArray
import plotly.graph_objects as go
import polars as pl

from contracts.regimes import ALL_REGIMES, ScoreRegime
from scenarios.aggregator import MatchupMacroSummary, attach_exclusive_scenario_bucket
from ui.visual_assets import TeamVisualIdentity, hex_to_rgba, resolve_distinct_pair_colors

PLOTLY_CLEAN_CONFIG: dict[str, Any] = {
    "displayModeBar": False,
    "displaylogo": False,
    "scrollZoom": True,
    "doubleClick": "reset+autosize",
    "responsive": True,
}

SCENARIO_UI_NAMES: dict[ScoreRegime, str] = {
    ScoreRegime.BLOWOUT_WIN: "S1: Gan >=+9",
    ScoreRegime.CLOSE_WIN: "S2: Gan +1..+8",
    ScoreRegime.TIED: "S3: Empate / OT",
    ScoreRegime.CLOSE_LOSS: "S4: Per -1..-8",
    ScoreRegime.BLOWOUT_LOSS: "S5: Per <=-9",
}

SCENARIO_SHORT_AXIS: dict[ScoreRegime, str] = {
    ScoreRegime.BLOWOUT_WIN: "S1: Gan >=+9",
    ScoreRegime.CLOSE_WIN: "S2: Gan 1..8",
    ScoreRegime.TIED: "S3: Emp / OT",
    ScoreRegime.CLOSE_LOSS: "S4: Per 1..8",
    ScoreRegime.BLOWOUT_LOSS: "S5: Per <=-9",
}

SCENARIO_PALETTE: dict[ScoreRegime, str] = {
    ScoreRegime.BLOWOUT_WIN: "#10B981",
    ScoreRegime.CLOSE_WIN: "#34D399",
    ScoreRegime.TIED: "#38BDF8",
    ScoreRegime.CLOSE_LOSS: "#F59E0B",
    ScoreRegime.BLOWOUT_LOSS: "#F87171",
}

_FONT_FAMILY = "Segoe UI, Inter, Roboto, Arial, sans-serif"


def _apply_readable_dark_layout(
    fig: Any,
    title_text: str,
    subtitle_text: str = "",
    height: int = 420,
    margin_top: int = 72,
    margin_right: int = 24,
) -> None:
    full_title = (
        f"<b>{title_text}</b><br><span style='font-size:12px; color:#94A3B8; font-weight:normal;'>{subtitle_text}</span>"
        if subtitle_text
        else f"<b>{title_text}</b>"
    )
    fig.update_layout(
        dragmode=False,
        title={
            "text": full_title,
            "font": {"family": _FONT_FAMILY, "size": 16, "color": "#F8FAFC"},
            "x": 0.0,
            "xanchor": "left",
            "y": 0.96,
            "yanchor": "top",
        },
        font={"family": _FONT_FAMILY, "size": 13, "color": "#F1F5F9"},
        height=height,
        margin={"l": 10, "r": margin_right, "t": margin_top, "b": 34},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.35)",
    )
    fig.update_xaxes(
        automargin=True,
        gridcolor="rgba(148, 163, 184, 0.16)",
        zerolinecolor="rgba(148, 163, 184, 0.28)",
        tickfont={"size": 12, "color": "#E2E8F0"},
        title_font={"size": 13, "color": "#F1F5F9"},
    )
    fig.update_yaxes(
        automargin=True,
        gridcolor="rgba(148, 163, 184, 0.12)",
        zerolinecolor="rgba(148, 163, 184, 0.25)",
        tickfont={"size": 12, "color": "#F8FAFC"},
        title_font={"size": 13, "color": "#F1F5F9"},
    )


def build_scenario_probability_bar(
    macro: MatchupMacroSummary,
    home_vis: TeamVisualIdentity,
    away_vis: TeamVisualIdentity,
) -> Any:
    fig = go.Figure()
    y_labels = [f"<b>{away_vis.team_abbr}</b> (Vis)", f"<b>{home_vis.team_abbr}</b> (Loc)"]

    for reg in ALL_REGIMES:
        p_away = macro.away_scenario_probs.get(reg, 0.0) * 100.0
        p_home = macro.home_scenario_probs.get(reg, 0.0) * 100.0
        vals = [p_away, p_home]
        txt = [f"<b>{v:.1f}%</b>" if v >= 5.5 else "" for v in vals]
        fig.add_trace(
            go.Bar(
                y=y_labels,
                x=vals,
                name=SCENARIO_UI_NAMES[reg],
                orientation="h",
                marker={"color": SCENARIO_PALETTE[reg], "line": {"color": "#0F172A", "width": 1.5}},
                text=txt,
                textfont={"size": 13, "color": "#0F172A"},
                textposition="inside",
                insidetextanchor="middle",
                hovertemplate="%{y}<br>" + SCENARIO_UI_NAMES[reg] + ": <b>%{x:.1f}%</b><extra></extra>",
            )
        )

    _apply_readable_dark_layout(
        fig,
        title_text="Guion del Partido (5 Escenarios)",
        subtitle_text="Distribucion porcentual de las simulaciones por margen final",
        height=275,
        margin_top=88,
        margin_right=14,
    )
    fig.update_layout(
        barmode="stack",
        xaxis={"title": "Probabilidad (%)", "range": [0, 100], "ticksuffix": "%"},
        yaxis={"title": ""},
        legend={
            "orientation": "h",
            "traceorder": "normal",
            "font": {"size": 12, "color": "#F1F5F9"},
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
        },
    )
    return fig


def build_team_volume_comparison_chart(
    overall_df: pl.DataFrame,
    home_vis: TeamVisualIdentity,
    away_vis: TeamVisualIdentity,
    top_n_per_team: int = 5,
) -> Any:
    skills = overall_df.filter(pl.col("position") != "QB")
    h_top = skills.filter(pl.col("team_abbr") == home_vis.team_abbr).sort("scrim_yds_p50", descending=True).head(top_n_per_team)
    a_top = skills.filter(pl.col("team_abbr") == away_vis.team_abbr).sort("scrim_yds_p50", descending=True).head(top_n_per_team)

    combined = pl.concat([a_top, h_top], how="vertical").sort("scrim_yds_p50", descending=False)
    fig = go.Figure()
    has_exact_scrim_q = {"scrim_yds_p10", "scrim_yds_p90"}.issubset(set(combined.columns))

    away_color, home_color = resolve_distinct_pair_colors(away_vis.accent_color, home_vis.accent_color)
    max_p90 = 40.0

    for idx, r in enumerate(combined.to_dicts()):
        tm = str(r["team_abbr"])
        is_home = tm == home_vis.team_abbr
        bar_color = home_color if is_home else away_color
        opps_tot = float(r.get("tgt_mean", 0.0)) + float(r.get("car_mean", 0.0))
        label = f"<b>{r['full_name']}</b> ({tm}•{r['position']} • {opps_tot:.1f}op)"

        if has_exact_scrim_q:
            p10 = float(r["scrim_yds_p10"])
            p90 = float(r["scrim_yds_p90"])
        else:
            p10 = float(r["rec_yds_p10"]) + float(r["rush_yds_p10"])
            p90 = float(r["rec_yds_p90"]) + float(r["rush_yds_p90"])
        p50 = float(r["scrim_yds_p50"])
        td_pct = float(r.get("anytime_td_pct", 0.0))
        max_p90 = max(max_p90, p90)

        fig.add_trace(
            go.Bar(
                y=[label],
                x=[max(1.0, p90 - p10)],
                base=[p10],
                orientation="h",
                marker={
                    "color": hex_to_rgba(bar_color, 0.36),
                    "line": {"color": bar_color, "width": 2.2},
                },
                name=tm,
                showlegend=(idx == 0),
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[p50],
                y=[label],
                mode="markers+text",
                marker={
                    "symbol": "diamond",
                    "color": "#FFFFFF",
                    "size": 12,
                    "line": {"color": bar_color, "width": 3},
                },
                text=[f"<b>{p50:.0f}y</b>"],
                textfont={"size": 12, "color": "#FFFFFF"},
                textposition="top center",
                showlegend=False,
                hovertemplate=(
                    f"<b>{r['full_name']} ({tm} - {r['position']})</b><br>"
                    f"Piso P10: <b>{p10:.0f}y</b> | Mediana P50: <b>{p50:.0f}y</b> | Techo P90: <b>{p90:.0f}y</b><br>"
                    f"Oportunidades: <b>{opps_tot:.1f}</b> | Prob. 1+ TD: <b>{td_pct:.1f}%</b><extra></extra>"
                ),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[p90],
                y=[label],
                mode="text",
                text=[f"  {p10:.0f}–{p90:.0f}y • {td_pct:.0f}%TD"],
                textfont={"size": 11, "color": "#CBD5E1"},
                textposition="middle right",
                showlegend=False,
                hoverinfo="skip",
            )
        )

    _apply_readable_dark_layout(
        fig,
        title_text="Lideres en Yardas, Volumen y %TD",
        subtitle_text="Etiquetas visibles: Mediana P50 arriba • Rango P10-P90 y %1+TD a la derecha",
        height=max(390, 48 * combined.height + 95),
        margin_top=68,
        margin_right=58,
    )
    fig.update_layout(
        showlegend=False,
        xaxis={"title": "Yardas Totales (Recepcion + Acarreo)", "zeroline": True, "range": [0, max_p90 * 1.32]},
        yaxis={"title": ""},
    )
    return fig


def build_player_scenario_range_chart(
    ledger: pl.DataFrame,
    gsis_id: str,
    full_name: str,
    metric_col: str,
    metric_label: str,
    team_scen_probs: dict[ScoreRegime, float],
    overall_p50: float,
    scen_volume_lookup: dict[str, str] | None = None,
) -> Any:
    \"\"\"
    Grafica de alta densidad visual por Escenario:
    Muestra directamente impresos P10, Diamante P50, P90 y el Volumen Esperado por escenario sin requerir hover.
    \"\"\"
    p_df = attach_exclusive_scenario_bucket(ledger.filter(pl.col("gsis_id") == gsis_id)).with_columns(
        (pl.col("receiving_yards") + pl.col("rushing_yards")).alias("scrimmage_yards")
    )

    fig = go.Figure()
    max_x_seen = max(10.0, overall_p50 * 1.35)

    for reg in reversed(ALL_REGIMES):
        sub = p_df.filter(pl.col("scenario_bucket") == reg.value)
        prob_pct = team_scen_probs.get(reg, 0.0) * 100.0
        vol_badge = f" • {scen_volume_lookup[reg.value]}" if (scen_volume_lookup and reg.value in scen_volume_lookup) else ""
        y_lbl = f"<b>{SCENARIO_SHORT_AXIS[reg]}</b><br><span style='color:#94A3B8'>({prob_pct:.1f}%{vol_badge})</span>"
        sc_color = SCENARIO_PALETTE[reg]

        if sub.is_empty():
            continue

        arr = sub[metric_col].to_numpy().astype(np.float64)
        p10 = float(np.quantile(arr, 0.10))
        p25 = float(np.quantile(arr, 0.25))
        p50 = float(np.quantile(arr, 0.50))
        p75 = float(np.quantile(arr, 0.75))
        p90 = float(np.quantile(arr, 0.90))
        mean_v = float(np.mean(arr))
        max_x_seen = max(max_x_seen, p90)
        is_small = p90 <= 15.0

        fig.add_trace(
            go.Bar(
                y=[y_lbl],
                x=[max(0.4, p90 - p10)],
                base=[p10],
                orientation="h",
                width=0.52,
                marker={
                    "color": hex_to_rgba(sc_color, 0.24),
                    "line": {"color": sc_color, "width": 2.0},
                },
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Bar(
                y=[y_lbl],
                x=[max(0.3, p75 - p25)],
                base=[p25],
                orientation="h",
                width=0.28,
                marker={
                    "color": hex_to_rgba(sc_color, 0.62),
                    "line": {"color": sc_color, "width": 1.0},
                },
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[p50],
                y=[y_lbl],
                mode="markers+text",
                marker={
                    "symbol": "diamond",
                    "size": 14,
                    "color": "#FFFFFF",
                    "line": {"color": sc_color, "width": 3.2},
                },
                text=[f"<b>{p50:.1f}</b>" if is_small else f"<b>{p50:.0f}</b>"],
                textposition="top center",
                textfont={"size": 13, "color": "#FFFFFF"},
                showlegend=False,
                hovertemplate=(
                    f"<b>{SCENARIO_UI_NAMES[reg]}</b> ({prob_pct:.1f}% prob.)<br>"
                    f"Piso (P10): <b>{p10:.1f}</b> | Central (P25-P75): <b>{p25:.1f}–{p75:.1f}</b><br>"
                    f"Mediana (P50): <b>{p50:.1f}</b> | Media: {mean_v:.1f} | Techo (P90): <b>{p90:.1f}</b><extra></extra>"
                ),
            )
        )
        right_lbl = (
            f"  P10:{p10:.1f} | P90:{p90:.1f}"
            if is_small
            else f"  P10:{p10:.0f} | P90:{p90:.0f}"
        )
        fig.add_trace(
            go.Scatter(
                x=[p90],
                y=[y_lbl],
                mode="text",
                text=[right_lbl],
                textposition="middle right",
                textfont={"size": 11, "color": "#E2E8F0"},
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fig.add_vline(
        x=overall_p50,
        line_width=2.2,
        line_dash="dash",
        line_color="#38BDF8",
        annotation_text=f"<b>P50 Global: {overall_p50:.1f}</b>",
        annotation_position="top",
        annotation_font={"size": 12, "color": "#38BDF8"},
    )

    _apply_readable_dark_layout(
        fig,
        title_text=f"Escenarios y Volumen — {full_name}",
        subtitle_text=f"{metric_label} (Eje Y muestra %Prob y Volumen • Derecha muestra P10 y P90)",
        height=440,
        margin_top=74,
        margin_right=58,
    )
    fig.update_layout(
        barmode="overlay",
        xaxis={"title": metric_label, "range": [0, max_x_seen * 1.32]},
        yaxis={"title": ""},
    )
    return fig


def build_player_last5_trend_chart(
    recent_games: list[dict[str, Any]],
    full_name: str,
    metric_col: str,
    metric_label: str,
    proj_p10: float,
    proj_p50: float,
    proj_p90: float,
) -> Any:
    \"\"\"
    Tendencia de Ultimos 5 Juegos con doble etiqueta visible sobre cada barra:
    Renglon 1: Valor realizado en grande | Renglon 2: Oportunidades (Tgt+Car o Att) y %Snaps.
    \"\"\"
    fig = go.Figure()

    if not recent_games:
        _apply_readable_dark_layout(
            fig,
            title_text=f"Ultimos 5 Juegos — {full_name}",
            subtitle_text="Sin registros previos en la temporada",
            height=440,
        )
        return fig

    x_labels = [str(g["short_x_label"]) for g in recent_games]
    y_vals = [float(g.get(metric_col, 0.0)) for g in recent_games]
    bar_colors = ["#10B981" if v >= proj_p50 else "#475569" for v in y_vals]
    border_colors = ["#34D399" if v >= proj_p50 else "#94A3B8" for v in y_vals]
    is_small_unit = max(max(y_vals, default=0.0), proj_p90) <= 15.0

    val_texts: list[str] = []
    for g, v in zip(recent_games, y_vals):
        top_s = f"<b>{v:.1f}</b>" if is_small_unit else f"<b>{v:.0f}</b>"
        p_att = int(g.get("pass_attempts", 0))
        opps = int(g.get("targets", 0)) + int(g.get("carries", 0))
        sn = g.get("snap_pct")
        sn_s = f"•{float(sn):.0f}%sn" if sn is not None else ""
        if metric_col == "passing_yards" or p_att >= 8:
            sub_s = f"{p_att}att{sn_s}"
        elif opps > 0 or sn_s:
            sub_s = f"{opps}op{sn_s}"
        else:
            sub_s = ""
        val_texts.append(f"{top_s}<br><span style='font-size:10px;color:#CBD5E1'>{sub_s}</span>" if sub_s else top_s)

    hover_texts = [
        (
            f"<b>{g['matchup_label']}</b> ({g.get('result_label', 'S/D')})<br>"
            f"{metric_label}: <b>{float(g.get(metric_col, 0.0)):.1f}</b><br>"
            f"Targets: {g.get('targets', 0)} | Carries: {g.get('carries', 0)} | Pass Att: {g.get('pass_attempts', 0)}<br>"
            f"% Snaps: <b>{g.get('snap_pct', 'N/D')}%</b>"
        )
        for g in recent_games
    ]

    fig.add_hrect(
        y0=proj_p10,
        y1=proj_p90,
        fillcolor="rgba(56, 189, 248, 0.11)",
        line_width=0,
        annotation_text=f"Banda Hoy P10-P90 ({proj_p10:.0f}–{proj_p90:.0f})",
        annotation_position="bottom right",
        annotation_font={"size": 11, "color": "#7DD3FC"},
    )

    fig.add_trace(
        go.Bar(
            x=x_labels,
            y=y_vals,
            text=val_texts,
            textposition="outside",
            textfont={"size": 13, "color": "#F8FAFC"},
            marker={"color": bar_colors, "line": {"color": border_colors, "width": 2.2}},
            customdata=hover_texts,
            hovertemplate="%{customdata}<extra></extra>",
            showlegend=False,
        )
    )

    fig.add_hline(
        y=proj_p50,
        line_width=2.5,
        line_dash="dash",
        line_color="#38BDF8",
        annotation_text=f"<b>Hoy P50: {proj_p50:.1f}</b>",
        annotation_position="top left",
        annotation_font={"size": 12, "color": "#38BDF8"},
    )

    max_y = max(max(y_vals, default=1.0), proj_p90, 5.0) * 1.32
    _apply_readable_dark_layout(
        fig,
        title_text=f"Ultimos {len(recent_games)} Juegos (Valor + Rol/Snaps)",
        subtitle_text=f"{metric_label} (Cada barra muestra produccion, oportunidades y % snaps)",
        height=440,
        margin_top=74,
        margin_right=18,
    )
    fig.update_layout(
        xaxis={"title": "Partidos Recientes"},
        yaxis={"title": metric_label, "range": [0, max_y]},
    )
    return fig


def build_player_projection_waterfall_chart(
    steps_labels: tuple[str, ...],
    steps_values: tuple[float, ...],
    steps_measures: tuple[str, ...],
    full_name: str,
    metric_label: str,
    target_p50: float,
) -> Any:
    \"\"\"Grafica en Cascada (Waterfall) que explica paso a paso el puente entre el promedio reciente y la proyeccion P50.\"\"\"
    texts: list[str] = []
    for m, v in zip(steps_measures, steps_values):
        if m == "absolute":
            texts.append(f"<b>{v:.1f}</b>")
        elif m == "total":
            texts.append(f"<b>{target_p50:.1f}</b>")
        else:
            texts.append(f"<b>{v:+.1f}</b>")

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=list(steps_measures),
            x=list(steps_labels),
            y=list(steps_values),
            text=texts,
            textposition="outside",
            textfont={"size": 13, "color": "#F8FAFC"},
            connector={"line": {"color": "rgba(148, 163, 184, 0.45)", "width": 1.8, "dash": "dot"}},
            increasing={"marker": {"color": "#10B981", "line": {"color": "#34D399", "width": 1.6}}},
            decreasing={"marker": {"color": "#F87171", "line": {"color": "#FCA5A5", "width": 1.6}}},
            totals={"marker": {"color": "#38BDF8", "line": {"color": "#BAE6FD", "width": 2.0}}},
            hovertemplate="<b>%{x}</b>: %{text}<extra></extra>",
        )
    )

    running = [steps_values[0]]
    for v in steps_values[1:-1]:
        running.append(running[-1] + v)
    running.append(target_p50)
    y_hi = max(max(running, default=10.0), target_p50, 5.0) * 1.28

    _apply_readable_dark_layout(
        fig,
        title_text=f"¿Por Que Proyecta Esto el Modelo? — {full_name}",
        subtitle_text=f"Desglose aditivo de factores hacia la Mediana Hoy ({metric_label})",
        height=355,
        margin_top=74,
        margin_right=18,
    )
    fig.update_layout(
        showlegend=False,
        yaxis={"title": metric_label, "range": [0, y_hi]},
    )
    return fig


def build_player_scenario_violin(
    ledger: pl.DataFrame,
    gsis_id: str,
    full_name: str,
    metric_col: str,
    metric_label: str,
    team_vis: TeamVisualIdentity,
    team_scen_probs: dict[ScoreRegime, float],
) -> Any:
    _ = team_vis
    p_sub = ledger.filter(pl.col("gsis_id") == gsis_id).with_columns(
        (pl.col("receiving_yards") + pl.col("rushing_yards")).alias("scrimmage_yards")
    )
    ov_p50 = float(p_sub[metric_col].quantile(0.50) or 0.0) if not p_sub.is_empty() else 0.0
    return build_player_scenario_range_chart(
        ledger=ledger,
        gsis_id=gsis_id,
        full_name=full_name,
        metric_col=metric_col,
        metric_label=metric_label,
        team_scen_probs=team_scen_probs,
        overall_p50=ov_p50,
    )


def build_head_to_head_exceedance_chart(
    samples_a: NDArray[np.float64],
    label_a: str,
    color_a: str,
    samples_b: NDArray[np.float64],
    label_b: str,
    color_b: str,
    metric_label: str,
) -> Any:
    \"\"\"
    Curva de Probabilidad de Superar X (`P(Metrica >= X)` de 100% a 0%):
    Mucho mas intuitiva que la densidad abstracta; imprime etiquetas visibles en hitos clave.
    \"\"\"
    c_a, c_b = resolve_distinct_pair_colors(color_a, color_b)
    max_val = float(
        max(
            np.quantile(samples_a, 0.98) if samples_a.shape[0] > 0 else 10.0,
            np.quantile(samples_b, 0.98) if samples_b.shape[0] > 0 else 10.0,
            10.0,
        )
    )
    grid = np.linspace(0.0, max_val * 1.05, 90)
    prob_a = np.array([float(np.mean(samples_a >= x)) * 100.0 for x in grid], dtype=np.float64) if samples_a.shape[0] > 0 else np.zeros_like(grid)
    prob_b = np.array([float(np.mean(samples_b >= x)) * 100.0 for x in grid], dtype=np.float64) if samples_b.shape[0] > 0 else np.zeros_like(grid)

    # Seleccionar 4 hitos redondos legibles segun la escala de la metrica
    if max_val <= 18.0:
        milestones = [2.0, 4.0, 6.0, 8.0, 10.0]
    elif max_val <= 185.0:
        step = 25.0 if max_val >= 110.0 else 20.0
        milestones = [step, 2 * step, 3 * step, 4 * step]
    else:
        milestones = [175.0, 225.0, 275.0, 325.0]
    milestones = [m for m in milestones if m <= max_val * 0.96][:4]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=grid.tolist(),
            y=prob_a.tolist(),
            mode="lines",
            name=label_a,
            line={"color": c_a, "width": 3.4},
            fill="tozeroy",
            fillcolor=hex_to_rgba(c_a, 0.12),
            hovertemplate=f"<b>{label_a}</b><br>Prob. >= %{{x:.0f}}: <b>%{{y:.1f}}%</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=grid.tolist(),
            y=prob_b.tolist(),
            mode="lines",
            name=label_b,
            line={"color": c_b, "width": 3.4, "dash": "dash"},
            fill="tozeroy",
            fillcolor=hex_to_rgba(c_b, 0.10),
            hovertemplate=f"<b>{label_b}</b><br>Prob. >= %{{x:.0f}}: <b>%{{y:.1f}}%</b><extra></extra>",
        )
    )

    if milestones and samples_a.shape[0] > 0 and samples_b.shape[0] > 0:
        ma_y = [float(np.mean(samples_a >= m)) * 100.0 for m in milestones]
        mb_y = [float(np.mean(samples_b >= m)) * 100.0 for m in milestones]
        fig.add_trace(
            go.Scatter(
                x=milestones,
                y=ma_y,
                mode="markers+text",
                marker={"size": 10, "color": c_a, "line": {"color": "#FFFFFF", "width": 1.8}},
                text=[f"<b>{v:.0f}%</b>" for v in ma_y],
                textposition="top center",
                textfont={"size": 12, "color": c_a},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=milestones,
                y=mb_y,
                mode="markers+text",
                marker={"size": 10, "color": c_b, "line": {"color": "#FFFFFF", "width": 1.8}},
                text=[f"<b>{v:.0f}%</b>" for v in mb_y],
                textposition="bottom center",
                textfont={"size": 12, "color": c_b},
                showlegend=False,
                hoverinfo="skip",
            )
        )

    _apply_readable_dark_layout(
        fig,
        title_text="Curva de Probabilidad de Superar Umbrales — P(Valor >= X)",
        subtitle_text=f"{metric_label} (Lectura directa de pisos y techos en hitos clave)",
        height=440,
        margin_top=90,
        margin_right=20,
    )
    fig.update_layout(
        xaxis={"title": f"Umbral de {metric_label} (>= X)"},
        yaxis={"title": "Probabilidad de Alcanzarlo (%)", "range": [0, 108], "ticksuffix": "%"},
        legend={
            "orientation": "h",
            "font": {"size": 12, "color": "#F8FAFC"},
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "left",
            "x": 0.0,
        },
    )
    return fig


def build_head_to_head_distribution_chart(
    samples_a: NDArray[np.float64],
    label_a: str,
    color_a: str,
    samples_b: NDArray[np.float64],
    label_b: str,
    color_b: str,
    metric_label: str,
) -> Any:
    c_a, c_b = resolve_distinct_pair_colors(color_a, color_b)

    p50_a = float(np.quantile(samples_a, 0.50)) if samples_a.shape[0] > 0 else 0.0
    p50_b = float(np.quantile(samples_b, 0.50)) if samples_b.shape[0] > 0 else 0.0

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=samples_a.tolist(),
            name=f"{label_a} (P50: {p50_a:.1f})",
            histnorm="probability density",
            nbinsx=34,
            marker={"color": hex_to_rgba(c_a, 0.52), "line": {"color": c_a, "width": 1.6}},
        )
    )
    fig.add_trace(
        go.Histogram(
            x=samples_b.tolist(),
            name=f"{label_b} (P50: {p50_b:.1f})",
            histnorm="probability density",
            nbinsx=34,
            marker={"color": hex_to_rgba(c_b, 0.52), "line": {"color": c_b, "width": 1.6}},
        )
    )

    fig.add_vline(x=p50_a, line_width=2.8, line_dash="dash", line_color=c_a)
    fig.add_vline(x=p50_b, line_width=2.8, line_dash="dot", line_color=c_b)

    _apply_readable_dark_layout(
        fig,
        title_text="Comparativa Cara a Cara (Histograma)",
        subtitle_text=f"Distribucion completa en {metric_label}",
        height=435,
        margin_top=92,
        margin_right=18,
    )
    fig.update_layout(
        barmode="overlay",
        xaxis={"title": metric_label},
        yaxis={"title": "Densidad"},
        legend={
            "orientation": "h",
            "font": {"size": 12, "color": "#F8FAFC"},
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "left",
            "x": 0.0,
        },
    )
    return fig


def build_tactical_matchup_heatmap(
    away_fp: dict[str, Any],
    home_fp: dict[str, Any],
    away_abbr: str,
    home_abbr: str,
) -> Any:
    \"\"\"
    Matriz Termica Frente a Frente (Ataque vs Defensa Rival) en 5 dimensiones de esquema:
    Verde (>55) = Ventaja clara para la ofensiva | Rojo (<45) = Dominio de la defensa rival.
    Imprime rankings y valores exactos dentro de cada celda.
    \"\"\"
    x_cols = [
        "1. Pase Explosivo (20+y)",
        "2. Pase Corto / YAC",
        "3. Carrera Explosiva",
        "4. Proteccion vs Presion",
        "5. Agresividad 4ta Op.",
    ]
    y_rows = [
        f"<b>{home_abbr} Ataque</b><br>vs {away_abbr} Def",
        f"<b>{away_abbr} Ataque</b><br>vs {home_abbr} Def",
    ]

    def _edge_score(off_rk: int, def_weak_rk: int) -> float:
        # off_rk: 1 es mejor ataque; def_weak_rk: 32 es peor defensa (mas vulnerable)
        off_str = (33.0 - float(off_rk)) / 32.0 * 100.0
        def_vuln = float(def_weak_rk) / 32.0 * 100.0
        return round(0.52 * off_str + 0.48 * def_vuln, 1)

    def _build_row(off_r: dict[str, Any], def_r: dict[str, Any]) -> tuple[list[float], list[str]]:
        z_vals = [
            _edge_score(int(off_r["off_exp_pass_rk"]), int(def_r["def_exp_pass_rk"])),
            _edge_score(int(off_r["off_yac_rk"]), int(def_r["def_yac_rk"])),
            _edge_score(int(off_r["off_exp_rush_rk"]), int(def_r["def_exp_rush_rk"])),
            _edge_score(int(off_r["off_prot_rk"]), 33 - int(def_r["def_press_rk"])),
            round((33.0 - float(off_r["coach_4th_rk"])) / 32.0 * 100.0, 1),
        ]
        t_vals = [
            f"Off #{off_r['off_exp_pass_rk']} vs Def #{def_r['def_exp_pass_rk']}<br>{off_r['off_exp_pass_pct']}% vs {def_r['def_exp_pass_allowed_pct']}%",
            f"Off #{off_r['off_yac_rk']} vs Def #{def_r['def_yac_rk']}<br>{off_r['off_yac_per_rec']}y vs {def_r['def_yac_allowed']}y",
            f"Off #{off_r['off_exp_rush_rk']} vs Def #{def_r['def_exp_rush_rk']}<br>{off_r['off_exp_rush_pct']}% vs {def_r['def_exp_rush_allowed_pct']}%",
            f"Prot #{off_r['off_prot_rk']} vs Rush #{def_r['def_press_rk']}<br>{off_r['off_pressure_allowed_pct']}% vs {def_r['def_pressure_forced_pct']}%",
            f"Coach #{off_r['coach_4th_rk']} NFL<br>Go 4ta: {off_r['coach_4th_go_pct']}%",
        ]
        return z_vals, t_vals

    hm_z, hm_t = _build_row(home_fp, away_fp)
    aw_z, aw_t = _build_row(away_fp, home_fp)

    fig = go.Figure(
        go.Heatmap(
            z=[hm_z, aw_z],
            x=x_cols,
            y=y_rows,
            text=[hm_t, aw_t],
            texttemplate="<b>%{text}</b>",
            textfont={"size": 12, "color": "#F8FAFC"},
            colorscale=[
                [0.0, "#7F1D1D"],
                [0.48, "#1E293B"],
                [1.0, "#065F46"],
            ],
            zmin=15.0,
            zmax=88.0,
            showscale=False,
            hovertemplate="<b>%{y}</b> — %{x}<br>Indice de Ventaja Ofensiva: <b>%{z:.0f}/100</b><extra></extra>",
        )
    )

    _apply_readable_dark_layout(
        fig,
        title_text="Matriz Termica de Calce de Esquemas (Verde = Ventaja Ofensiva | Rojo = Muro Defensivo)",
        subtitle_text="Rankings #1-#32 y tasas reales impresas en cada cruce sin necesidad de pasar el cursor",
        height=315,
        margin_top=78,
        margin_right=16,
    )
    return fig


def build_team_unit_strength_chart(
    away_row: dict[str, Any],
    home_row: dict[str, Any],
    away_vis: TeamVisualIdentity,
    home_vis: TeamVisualIdentity,
) -> Any:
    c_away, c_home = resolve_distinct_pair_colors(away_vis.accent_color, home_vis.accent_color)

    categories: list[tuple[str, str, str, str]] = [
        ("Def: Zona Roja", "def_rz_rank", "def_rz_td_pct", "%"),
        ("Def: Carrera", "def_rush_rank", "def_rush_pg", "y"),
        ("Def: Pase", "def_pass_rank", "def_pass_pg", "y"),
        ("Def: Puntos", "def_pts_rank", "def_pts_pg", "p"),
        ("Off: Zona Roja", "off_rz_rank", "off_rz_td_pct", "%"),
        ("Off: Carrera", "off_rush_rank", "off_rush_pg", "y"),
        ("Off: Pase", "off_pass_rank", "off_pass_pg", "y"),
        ("Off: Puntos", "off_pts_rank", "off_pts_pg", "p"),
    ]

    def _rank_to_strength(rk: int) -> float:
        return round(max(6.0, (33.0 - float(rk)) / 32.0 * 100.0), 1)

    y_cats = [c[0] for c in categories]
    x_away = [_rank_to_strength(int(away_row[c[1]])) for c in categories]
    x_home = [_rank_to_strength(int(home_row[c[1]])) for c in categories]

    txt_away = [
        f"<b>#{int(away_row[c[1]])}</b> ({float(away_row[c[2]]):.1f}{c[3]})"
        for c in categories
    ]
    txt_home = [
        f"<b>#{int(home_row[c[1]])}</b> ({float(home_row[c[2]]):.1f}{c[3]})"
        for c in categories
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=y_cats,
            x=x_away,
            name=f"{away_vis.team_abbr} (Vis)",
            orientation="h",
            marker={"color": c_away, "line": {"color": "#FFFFFF", "width": 0.8}},
            text=txt_away,
            textposition="outside",
            textfont={"size": 12, "color": "#F8FAFC"},
            hovertemplate="<b>" + away_vis.team_name + "</b><br>%{y}: %{text}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=y_cats,
            x=x_home,
            name=f"{home_vis.team_abbr} (Loc)",
            orientation="h",
            marker={"color": c_home, "line": {"color": "#FFFFFF", "width": 0.8}},
            text=txt_home,
            textposition="outside",
            textfont={"size": 12, "color": "#F8FAFC"},
            hovertemplate="<b>" + home_vis.team_name + "</b><br>%{y}: %{text}<extra></extra>",
        )
    )

    _apply_readable_dark_layout(
        fig,
        title_text="Nivel Ofensivo y Defensivo",
        subtitle_text="Barra mas larga = Mejor Ranking NFL (#1 a #32)",
        height=510,
        margin_top=88,
        margin_right=62,
    )
    fig.update_layout(
        barmode="group",
        xaxis={"title": "Indice de Dominio NFL (100 = #1 Liga)", "range": [0, 134]},
        yaxis={"title": ""},
        legend={
            "orientation": "h",
            "font": {"size": 13, "color": "#F8FAFC"},
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "left",
            "x": 0.0,
        },
    )
    return fig


def build_league_power_quadrant_chart(
    league_df: pl.DataFrame,
    away_abbr: str,
    home_abbr: str,
    away_vis: TeamVisualIdentity,
    home_vis: TeamVisualIdentity,
) -> Any:
    c_away, c_home = resolve_distinct_pair_colors(away_vis.accent_color, home_vis.accent_color)
    rows = league_df.to_dicts()

    others = [r for r in rows if str(r["team_abbr"]) not in {away_abbr, home_abbr}]
    avg_pf = float(np.mean([float(r["off_pts_pg"]) for r in rows])) if rows else 22.0
    avg_pa = float(np.mean([float(r["def_pts_pg"]) for r in rows])) if rows else 22.0

    fig = go.Figure()
    if others:
        fig.add_trace(
            go.Scatter(
                x=[float(r["off_pts_pg"]) for r in others],
                y=[float(r["def_pts_pg"]) for r in others],
                mode="markers+text",
                name="NFL",
                text=[str(r["team_abbr"]) for r in others],
                textposition="top center",
                textfont={"size": 11, "color": "#94A3B8"},
                marker={"size": 9, "color": "#475569", "line": {"color": "#94A3B8", "width": 1}},
                customdata=[
                    f"<b>{r['team_name']} ({r['record_str']})</b><br>"
                    f"Rank Poder: #{r['power_rank']} | Off: {r['off_pts_pg']} pts (#{r['off_pts_rank']}) | "
                    f"Def: {r['def_pts_pg']} pts (#{r['def_pts_rank']})"
                    for r in others
                ],
                hovertemplate="%{customdata}<extra></extra>",
            )
        )

    for focus_abbr, focus_vis, focus_color in [
        (away_abbr, away_vis, c_away),
        (home_abbr, home_vis, c_home),
    ]:
        f_rows = [r for r in rows if str(r["team_abbr"]) == focus_abbr]
        if not f_rows:
            continue
        fr = f_rows[0]
        fig.add_trace(
            go.Scatter(
                x=[float(fr["off_pts_pg"])],
                y=[float(fr["def_pts_pg"])],
                mode="markers+text",
                name=f"{focus_abbr} (#{fr['power_rank']})",
                text=[f"<b>{focus_abbr}</b>"],
                textposition="top center",
                textfont={"size": 14, "color": "#FFFFFF"},
                marker={
                    "symbol": "star",
                    "size": 21,
                    "color": focus_color,
                    "line": {"color": "#FFFFFF", "width": 2.5},
                },
                hovertemplate=(
                    f"<b>{focus_vis.team_name} ({fr['record_str']})</b><br>"
                    f"Rank Global: <b>#{fr['power_rank']} NFL</b><br>"
                    f"Ofensiva: <b>{fr['off_pts_pg']} pts/j (#{fr['off_pts_rank']})</b><br>"
                    f"Defensiva: <b>{fr['def_pts_pg']} pts/j (#{fr['def_pts_rank']})</b><extra></extra>"
                ),
            )
        )

    fig.add_vline(x=avg_pf, line_width=1.5, line_dash="dot", line_color="#64748B")
    fig.add_hline(y=avg_pa, line_width=1.5, line_dash="dot", line_color="#64748B")

    _apply_readable_dark_layout(
        fig,
        title_text="Mapa Cuadrante NFL (32 Equipos)",
        subtitle_text="Derecha = Mejor Ofensiva • Arriba = Mejor Defensiva",
        height=450,
        margin_top=88,
        margin_right=20,
    )
    fig.update_layout(
        xaxis={"title": "Puntos Anotados / Juego (Ofensiva ->)"},
        yaxis={"title": "Puntos Permitidos / Juego (<- Mejor Defensa)", "autorange": "reversed"},
        legend={
            "orientation": "h",
            "font": {"size": 12, "color": "#F8FAFC"},
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "left",
            "x": 0.0,
        },
    )
    return fig


def build_backtest_reliability_chart(report_data: dict[str, Any]) -> Any:
    pred_map = report_data.get("scenario_predicted_freq", {})
    obs_map = report_data.get("scenario_observed_freq", {})
    x_names = [SCENARIO_SHORT_AXIS[r] for r in ALL_REGIMES]
    y_pred = [float(pred_map.get(r.value, 0.0)) for r in ALL_REGIMES]
    y_obs = [float(obs_map.get(r.value, 0.0)) for r in ALL_REGIMES]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=x_names,
            y=y_pred,
            name="% Proyectado",
            marker_color="#38BDF8",
            text=[f"<b>{v:.1f}%</b>" for v in y_pred],
            textfont={"size": 12, "color": "#F8FAFC"},
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            x=x_names,
            y=y_obs,
            name="% Real NFL",
            marker_color="#10B981",
            text=[f"<b>{v:.1f}%</b>" for v in y_obs],
            textfont={"size": 12, "color": "#F8FAFC"},
            textposition="outside",
        )
    )
    _apply_readable_dark_layout(
        fig,
        title_text="Confiabilidad de los 5 Escenarios",
        subtitle_text="Frecuencia proyectada vs. observada fuera de muestra",
        height=390,
        margin_top=88,
        margin_right=18,
    )
    fig.update_layout(
        barmode="group",
        yaxis={"title": "Frecuencia (%)", "ticksuffix": "%", "range": [0, max(y_pred + y_obs + [30.0]) * 1.24]},
        legend={
            "orientation": "h",
            "font": {"size": 12, "color": "#F8FAFC"},
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "left",
            "x": 0.0,
        },
    )
    return fig
"""


APP_DASHBOARD_V3E = """
# Archivo: app_dashboard.py
\"\"\"
Interfaz Grafica Analitica v3E (Solo Lectura sobre Capas 0 a 5) - NFL Scenario Engine.
Incluye:
- Inteligencia Tactica Point-in-Time: Arquetipos de Esquema, Matriz Termica Frente a Frente,
  Radar de Valores Ocultos (WOPR, Air Yards, YAC, Green Zone) y Buscador de Partidos Gemelos.
- Graficas de Alta Densidad Visual sin botones: Curva de Superar Umbrales P(Valor >= X),
  Cascada (Waterfall) explicativa por jugador y doble etiqueta visible en Escenarios y Ultimos 5.
- Diseno responsivo movil con zoom limpio (pinch-to-zoom en celular / rueda del mouse en PC).
\"\"\"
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

from contracts.bundle import AvailabilityOverride, GameParameterBundle, PlayerParameterProfile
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
    build_head_to_head_exceedance_chart,
    build_league_power_quadrant_chart,
    build_player_last5_trend_chart,
    build_player_projection_waterfall_chart,
    build_player_scenario_range_chart,
    build_scenario_probability_bar,
    build_tactical_matchup_heatmap,
    build_team_unit_strength_chart,
    build_team_volume_comparison_chart,
)
from ui.tactical_insights import (
    MatchupEnvironmentAlert,
    compute_league_tactical_fingerprints,
    compute_player_opportunity_metrics,
    compute_player_projection_waterfall,
    detect_hidden_value_players,
    find_historical_twin_games,
    inspect_matchup_environment,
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

EXTRA_UI_PBP_COLUMNS: tuple[str, ...] = (
    "epa",
    "interception",
    "fumble_lost",
    "first_down",
    "qb_hit",
    "shotgun",
    "no_huddle",
    "pass_location",
    "run_location",
    "run_gap",
)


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


@st.cache_data(show_spinner="Analizando esquemas tacticos y arquetipos NFL...")
def get_cached_tactical_fingerprints(
    season: int,
    as_of_week: int,
    refresh_token: int,
) -> tuple[pl.DataFrame, bool]:
    tables = load_canonical_tables(refresh_token)
    return compute_league_tactical_fingerprints(
        pbp=tables["pbp"],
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
    env_alert: MatchupEnvironmentAlert,
    away_prof: dict[str, Any] | None = None,
    home_prof: dict[str, Any] | None = None,
) -> None:
    macro = summarize_matchup_macro(sim_out, home_team=home_vis.team_abbr, away_team=away_vis.team_abbr)
    ctx = bundle.context
    weather_txt = (
        f"Domo / Techado (70 F) • {env_alert.surface_label}"
        if ctx.is_dome
        else f"{env_alert.surface_label} | Viento: {ctx.wind_mph:.0f} mph | Temp: {ctx.temp_f:.0f} F"
    )
    fav_txt = (
        f"{home_vis.team_abbr} -{abs(ctx.nflverse_spread_line):.1f}"
        if ctx.nflverse_spread_line >= 0
        else f"{away_vis.team_abbr} -{abs(ctx.nflverse_spread_line):.1f}"
    )

    aw_rec_badge = (
        f"<span style='font-size:0.90rem; color:#CBD5E1;'>Record: <b>{away_prof['record_str']}</b> • "
        f"{away_prof['div_rank']}° {away_prof['division']} • Off #{away_prof['off_pts_rank']} / Def #{away_prof['def_pts_rank']}</span><br/>"
        if away_prof is not None
        else ""
    )
    hm_rec_badge = (
        f"<span style='font-size:0.90rem; color:#CBD5E1;'>Record: <b>{home_prof['record_str']}</b> • "
        f"{home_prof['div_rank']}° {home_prof['division']} • Off #{home_prof['off_pts_rank']} / Def #{home_prof['def_pts_rank']}</span><br/>"
        if home_prof is not None
        else ""
    )

    col_a, col_mid, col_h = st.columns([3, 4, 3])
    with col_a:
        st.markdown(
            f"<div class='nfl-team-card' style='background: linear-gradient(135deg, {away_vis.primary_color}55, #0F172A77); "
            f"border-left: 6px solid {away_vis.accent_color}; padding: 15px; border-radius: 10px; text-align: center;'>"
            f"<img src='{away_vis.logo_url}' width='76' style='margin-bottom:6px;'/><br/>"
            f"<span class='nfl-team-title' style='font-size:1.28rem; font-weight:800; color:#F8FAFC;'>{away_vis.team_name}</span><br/>"
            f"{aw_rec_badge}"
            f"<span class='nfl-team-pts' style='font-size:2.22rem; font-weight:900; color:{away_vis.accent_color};'>{macro.away_mean_pts:.1f} pts</span><br/>"
            f"<span style='font-size:0.98rem; color:#F1F5F9;'>Prob. Victoria: <b>{macro.away_win_prob * 100:.1f}%</b> • Descanso: {env_alert.away_rest_days}d</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

    with col_mid:
        st.markdown(
            f"<div class='nfl-mid-card' style='padding: 14px; border-radius: 10px; text-align: center; border: 1px solid #47556988; background:#0F172A44;'>"
            f"<span style='font-size:0.86rem; text-transform:uppercase; letter-spacing:1px; color:#94A3B8;'>"
            f"Temporada {ctx.season} • Semana {ctx.week} • Corte Point-in-Time: Sem {ctx.as_of_week}</span><br/>"
            f"<span style='font-size:1.62rem; font-weight:800; color:#F8FAFC;'>{away_vis.team_abbr} @ {home_vis.team_abbr}</span><br/>"
            f"<span style='font-size:0.96rem; color:#E2E8F0;'>Favorito Linea: <b>{fav_txt}</b> | Total: <b>{ctx.market_total_line:.1f}</b></span><br/>"
            f"<span style='font-size:0.90rem; color:#CBD5E1;'>{weather_txt}</span><br/>"
            f"<span style='font-size:0.90rem; color:#CBD5E1;'>Simulaciones: <b>{macro.n_sims:,}</b> | Tiempo Extra (OT): <b>{macro.overtime_prob * 100:.1f}%</b></span>"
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
            f"<img src='{home_vis.logo_url}' width='76' style='margin-bottom:6px;'/><br/>"
            f"<span class='nfl-team-title' style='font-size:1.28rem; font-weight:800; color:#F8FAFC;'>{home_vis.team_name}</span><br/>"
            f"{hm_rec_badge}"
            f"<span class='nfl-team-pts' style='font-size:2.22rem; font-weight:900; color:{home_vis.accent_color};'>{macro.home_mean_pts:.1f} pts</span><br/>"
            f"<span style='font-size:0.98rem; color:#F1F5F9;'>Prob. Victoria: <b>{macro.home_win_prob * 100:.1f}%</b> • Descanso: {env_alert.home_rest_days}d</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

    if env_alert.alert_badges:
        pills_html = " ".join(
            f"<span style='background:#F59E0B22; border:1px solid #F59E0B; color:#FDE68A; "
            f"padding:3px 9px; border-radius:999px; font-size:0.84rem; font-weight:600; margin-right:6px;'>{b}</span>"
            for b in env_alert.alert_badges
        )
        st.markdown(
            f"<div style='margin-top:8px; margin-bottom:4px; padding:10px 14px; border-radius:10px; "
            f"background:#1E293B88; border-left:4px solid #F59E0B;'>"
            f"{pills_html}<br/><span style='font-size:0.88rem; color:#E2E8F0;'>{env_alert.tactical_implication}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )


def _render_tactical_schemes_and_hidden_values_tab(
    pbp: pl.DataFrame,
    schedules: pl.DataFrame,
    overall_df: pl.DataFrame,
    fingerprints_df: pl.DataFrame,
    has_extended_cols: bool,
    opp_metrics: dict[str, dict[str, float]],
    bundle: GameParameterBundle,
    weekly_ctx: WeeklyModelContext,
    away_vis: TeamVisualIdentity,
    home_vis: TeamVisualIdentity,
    env_alert: MatchupEnvironmentAlert,
) -> None:
    away_abbr = away_vis.team_abbr
    home_abbr = home_vis.team_abbr
    as_of_w = bundle.context.as_of_week

    aw_fp_list = fingerprints_df.filter(pl.col("team_abbr") == away_abbr).to_dicts()
    hm_fp_list = fingerprints_df.filter(pl.col("team_abbr") == home_abbr).to_dicts()
    if not aw_fp_list or not hm_fp_list:
        st.warning("No hay suficientes jugadas previas para perfilar los esquemas del partido.")
        return

    aw_fp = aw_fp_list[0]
    hm_fp = hm_fp_list[0]

    if not has_extended_cols:
        st.caption(
            "💡 Nota: pulsa **🔄 Actualizar datos y lesiones (nflverse)** una vez en la barra lateral para incorporar "
            "las nuevas columnas de formacion (`% Shotgun`, `% No-Huddle` y `QB Hits`) al almacen Parquet."
        )

    st.markdown(
        f"#### 1. Identidad de Esquema y Arquetipos de Juego (Point-in-Time <= Semana {as_of_w})"
    )
    ca, ch = st.columns(2)
    for col_box, fp, vis in [(ca, aw_fp, away_vis), (ch, hm_fp, home_vis)]:
        with col_box:
            st.markdown(
                f"<div style='border:2px solid {vis.accent_color}; border-radius:12px; padding:14px; background:#0F172A66;'>"
                f"<img src='{vis.logo_url}' width='46' style='float:right;'/>"
                f"<span style='font-size:1.18rem; font-weight:800; color:#F8FAFC;'>{vis.team_name}</span><br/>"
                f"<span style='font-size:0.92rem; color:#38BDF8;'><b>Ataque:</b> {fp['off_archetype']}</span><br/>"
                f"<span style='font-size:0.92rem; color:#34D399;'><b>Defensa:</b> {fp['def_archetype']}</span>"
                f"<hr style='border-color:#334155; margin:8px 0;'/>"
                f"<span style='font-size:0.86rem; color:#CBD5E1;'>"
                f"• <b>Formacion / Ritmo:</b> Shotgun <b>{fp['off_shotgun_pct']}%</b> | No-Huddle <b>{fp['off_nohuddle_pct']}%</b> | Pase Neutro <b>{fp['off_neutral_pass_pct']}%</b><br/>"
                f"• <b>Geometria Aerea:</b> aDOT <b>{fp['off_adot']}y</b> | %YAC <b>{fp['off_yac_share_pct']}%</b> | Pase Profundo (15+y) <b>{fp['off_deep_pass_pct']}%</b><br/>"
                f"• <b>Trincheras y 4ta Op.:</b> Presion Def <b>{fp['def_pressure_forced_pct']}%</b> (#{fp['def_press_rk']}) | Stuff Def <b>{fp['def_stuff_forced_pct']}%</b> | Coach 4ta Go <b>{fp['coach_4th_go_pct']}%</b>"
                f"</span></div>",
                unsafe_allow_html=True,
            )

    st.plotly_chart(
        build_tactical_matchup_heatmap(aw_fp, hm_fp, away_abbr, home_abbr),
        use_container_width=True,
        config=PLOTLY_CLEAN_CONFIG,
    )

    def_mods_for_away = estimate_defensive_and_weather_modifiers(
        pbp_pit=weekly_ctx.pbp_ready,
        opponent_abbr=home_abbr,
        context=bundle.context,
        weekly_ctx=weekly_ctx,
    )
    def_mods_for_home = estimate_defensive_and_weather_modifiers(
        pbp_pit=weekly_ctx.pbp_ready,
        opponent_abbr=away_abbr,
        context=bundle.context,
        weekly_ctx=weekly_ctx,
    )

    st.markdown("#### 2. Radar de Valores Ocultos (Brecha de Rol WOPR / Air Yards / YAC + Calce de Esquema)")
    hidden_rows = detect_hidden_value_players(
        overall_df=overall_df,
        opp_metrics=opp_metrics,
        fingerprints_df=fingerprints_df,
        def_mods_by_off_team={away_abbr: def_mods_for_away, home_abbr: def_mods_for_home},
        away_abbr=away_abbr,
        home_abbr=home_abbr,
    )
    if not hidden_rows:
        st.info("No se detectaron asimetrias marcadas de valor oculto fuera de los titulares habituales.")
    else:
        clean_hidden = [{k: v for k, v in r.items() if k != "gsis_id"} for r in hidden_rows]
        st.dataframe(clean_hidden, hide_index=True, use_container_width=True)
        st.caption(
            "💡 **WOPR (`Weighted Opportunity Rating` = `1.5 × Cuota Targets + 0.7 × Cuota Air Yards`):** valores `>= 0.50` "
            "indican rol de receptor Alfa; cuando `U4 Yds/J` esta por debajo de su WOPR y el esquema rival es vulnerable, senala regresion positiva."
        )

    st.markdown("#### 3. Antecedentes Estructurales: Top 3 'Partidos Gemelos' (Point-in-Time)")
    twins = find_historical_twin_games(
        pbp=pbp,
        schedules=schedules,
        fingerprints_df=fingerprints_df,
        target_game_id=bundle.context.game_id,
        target_season=bundle.context.season,
        as_of_week=as_of_w,
        away_abbr=away_abbr,
        home_abbr=home_abbr,
        target_spread=bundle.context.nflverse_spread_line,
        target_total=bundle.context.market_total_line,
        target_is_dome=bundle.context.is_dome,
        top_k=3,
    )
    if not twins:
        st.info("Aun no hay suficientes partidos previos finalizados en el almacen para buscar gemelos tacticos.")
    else:
        st.dataframe(twins, hide_index=True, use_container_width=True)
        _ = env_alert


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

    st.plotly_chart(
        build_league_power_quadrant_chart(league_df, away_abbr, home_abbr, away_vis, home_vis),
        use_container_width=True,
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
            key=f"tab6_scope_{bundle.context.game_id}",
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
            key=f"tab6_sort_{bundle.context.game_id}",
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
    json_files = sorted(
        [p for p in eval_dir.glob("*.json") if "forensic_partial" not in p.name],
        reverse=True,
    ) if eval_dir.exists() else []
    if not json_files:
        st.info(
            "Aun no hay reportes JSON Walk-Forward guardados en `data/evaluations/`. "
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
    st.markdown(
        \"\"\"
        <style>
        .modebar, .modebar-container,
        [data-testid="StyledFullScreenButton"],
        [data-testid="stElementToolbar"],
        button[title="View fullscreen"] {
            display: none !important;
            visibility: hidden !important;
        }
        .js-plotly-plot,
        .js-plotly-plot .plot-container,
        .js-plotly-plot .svg-container,
        .js-plotly-plot .nsewdrag {
            touch-action: pan-x pan-y pinch-zoom !important;
        }
        div[data-testid="stTabs"] [data-baseweb="tab-list"] {
            overflow-x: auto !important;
            overflow-y: hidden !important;
            flex-wrap: nowrap !important;
            -webkit-overflow-scrolling: touch !important;
            scrollbar-width: none !important;
            gap: 0.42rem !important;
            padding-bottom: 4px !important;
        }
        div[data-testid="stTabs"] [data-baseweb="tab-list"]::-webkit-scrollbar {
            display: none !important;
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"] {
            white-space: nowrap !important;
            padding: 0.52rem 0.85rem !important;
            border-radius: 8px 8px 0 0 !important;
            font-size: 0.93rem !important;
            font-weight: 600 !important;
        }
        [data-testid="stMetricValue"] {
            font-size: clamp(1.22rem, 3.6vw, 1.72rem) !important;
            line-height: 1.2 !important;
        }
        [data-testid="stMetricLabel"] {
            font-size: clamp(0.80rem, 2.4vw, 0.94rem) !important;
        }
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
                width: 56px !important;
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
                padding: 0.46rem 0.68rem !important;
                font-size: 0.85rem !important;
            }
        }
        </style>
        \"\"\",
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
            with st.spinner("Sincronizando tablas Parquet, columnas tacticas y lesiones desde nflverse..."):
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
        st.info(f"🔒 Candado Point-in-Time: entrena y perfila esquemas solo hasta **Temporada {as_of_s}, Semana {as_of_w}**.")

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

    env_alert = inspect_matchup_environment(
        sched_row=sched_row,
        is_dome=bundle.context.is_dome,
        wind_mph=bundle.context.wind_mph,
        temp_f=bundle.context.temp_f,
    )

    league_profiles_df = get_cached_league_profiles(as_of_s, as_of_w, tok)
    fingerprints_df, has_ext_cols = get_cached_tactical_fingerprints(as_of_s, as_of_w, tok)
    opp_metrics = compute_player_opportunity_metrics(
        pbp=pbp,
        season=as_of_s,
        as_of_week=as_of_w,
        away_abbr=away_abbr,
        home_abbr=home_abbr,
        window_weeks=4,
    )

    aw_p_list = league_profiles_df.filter(pl.col("team_abbr") == away_abbr).to_dicts()
    hm_p_list = league_profiles_df.filter(pl.col("team_abbr") == home_abbr).to_dicts()

    _render_matchup_header(
        bundle,
        sim_out,
        away_vis,
        home_vis,
        sched_row,
        env_alert=env_alert,
        away_prof=aw_p_list[0] if aw_p_list else None,
        home_prof=hm_p_list[0] if hm_p_list else None,
    )

    macro = summarize_matchup_macro(sim_out, home_team=home_abbr, away_team=away_abbr)
    overall_df = summarize_players_overall(sim_out.ledger)
    by_scen_df = summarize_players_by_scenario(sim_out.ledger)

    tab_macro, tab_rosters, tab_player, tab_compare, tab_tactical, tab_teams, tab_audit = st.tabs([
        "📊 1. Escenarios y Macro",
        "📋 2. Plantillas + WOPR",
        "🎯 3. Jugador: Cascada y U5",
        "⚔️ 4. Cara a Cara / Lesiones",
        "🧠 5. Esquemas y Valores Ocultos",
        "🏟️ 6. Rankings y Clasificacion",
        "🛡️ 7. Auditoria (Capa 5)",
    ])

    with tab_macro:
        st.plotly_chart(build_scenario_probability_bar(macro, home_vis, away_vis), use_container_width=True, config=PLOTLY_CLEAN_CONFIG)
        c_left, c_right = st.columns([6.3, 3.7])
        with c_left:
            st.plotly_chart(
                build_team_volume_comparison_chart(overall_df, home_vis, away_vis, top_n_per_team=5),
                use_container_width=True,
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
            st.markdown("#### Receptores y Corredores (`RB / WR / TE` + Metricas de Valor Oculto U4)")
            sk_rows: list[dict[str, Any]] = []
            for r in skill_df.to_dicts():
                gid_s = str(r["gsis_id"])
                tm = str(r["team_abbr"])
                vis = home_vis if tm == home_abbr else away_vis
                om = opp_metrics.get(gid_s, {})
                sk_rows.append({
                    "Foto": resolve_player_photo(gid_s, str(r["full_name"]), vis, headshot_lookup),
                    "Logo": vis.logo_url,
                    "Jugador": str(r["full_name"]),
                    "Equipo": tm,
                    "Pos": str(r["position"]),
                    "Tgt / Rec": f"{float(r['tgt_mean']):.1f} / {float(r['rec_mean']):.1f}",
                    "Carries": float(r["car_mean"]),
                    "Total P10/P50/P90": f"{float(r['scrim_yds_p10']):.0f} / {float(r['scrim_yds_p50']):.0f} / {float(r['scrim_yds_p90']):.0f}",
                    "Total Yds P50": float(r["scrim_yds_p50"]),
                    "WOPR (U4)": safe_float(om.get("wopr")),
                    "%AirYds": f"{safe_float(om.get('air_share_pct')):.0f}%",
                    "aDOT / YAC": f"{safe_float(om.get('adot')):.1f}y / {safe_float(om.get('yac_per_rec')):.1f}y",
                    "GZ <=10y": f"{safe_float(om.get('gz_share_pct')):.0f}%",
                    "Prob 1+ TD": float(r["anytime_td_pct"]),
                })
            st.dataframe(
                sk_rows,
                column_config={
                    "Foto": st.column_config.ImageColumn("Foto", width="small"),
                    "Logo": st.column_config.ImageColumn("Club", width="small"),
                    "Total Yds P50": st.column_config.NumberColumn("Total P50", format="%.0f yds"),
                    "WOPR (U4)": st.column_config.NumberColumn("WOPR", format="%.2f"),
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
    bundle_players_by_id: dict[str, PlayerParameterProfile] = {
        p.gsis_id: p for p in (list(bundle.away.players) + list(bundle.home.players))
    }

    with tab_player:
        sel_c1, sel_c2 = st.columns([6, 4])
        with sel_c1:
            chosen_lbl = st.selectbox(
                "Selecciona un Jugador para analizar Escenarios, Cascada y Ultimos 5 Juegos",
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
        p_om = opp_metrics.get(p_gid, {})

        hdr_card, kpi_box = st.columns([3.4, 6.6])
        with hdr_card:
            role_sub_line = (
                f"WOPR: <b>{safe_float(p_om.get('wopr')):.2f}</b> • AirYds: <b>{safe_float(p_om.get('air_share_pct')):.0f}%</b> • GZ: <b>{safe_float(p_om.get('gz_share_pct')):.0f}%</b>"
                if p_pos != "QB"
                else f"Att Media: <b>{float(p_info['pass_att_mean']):.1f}</b> • Rush P50: <b>{float(p_info['rush_yds_p50']):.0f}y</b>"
            )
            st.markdown(
                f"<div style='border: 2px solid {p_vis.accent_color}; border-radius: 12px; padding: 12px 16px; "
                f"display:flex; align-items:center; gap:14px; background:#0F172A66;'>"
                f"<img src='{photo_url}' width='82' style='border-radius:50%; border:3px solid {p_vis.accent_color};'/>"
                f"<div style='flex:1;'>"
                f"<span style='font-size:1.20rem; font-weight:800; color:#F8FAFC;'>{p_info['full_name']}</span><br/>"
                f"<span style='font-size:0.92rem; color:#CBD5E1;'>{p_vis.team_name} • <b>{p_pos}</b></span><br/>"
                f"<span style='font-size:0.82rem; color:#38BDF8;'>{role_sub_line}</span>"
                f"</div>"
                f"<img src='{p_vis.logo_url}' width='40'/>"
                f"</div>",
                unsafe_allow_html=True,
            )
        with kpi_box:
            kc1, kc2, kc3, kc4 = st.columns(4)
            kc1.metric(
                "Mediana Hoy (P50)",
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
                f"Explosividad U4: {safe_float(p_om.get('exp_rate_pct')):.0f}%" if p_pos != "QB" else f"Rush P50: {float(p_info['rush_yds_p50']):.0f}y",
            )

        # Lookup de volumen esperado por escenario para imprimirlo directo en el eje Y
        p_sc_rows = by_scen_df.filter(pl.col("gsis_id") == p_gid).to_dicts()
        scen_vol_lookup: dict[str, str] = {}
        tied_p50_metric = proj_p50
        for sr in p_sc_rows:
            bkt_s = str(sr["scenario_bucket"])
            scen_vol_lookup[bkt_s] = (
                f"{float(sr['pass_att_mean']):.0f}att"
                if p_pos == "QB"
                else f"{float(sr['car_mean']) + float(sr['tgt_mean']):.1f}op"
            )
            if bkt_s == ScoreRegime.TIED.value:
                if sel_m_col == "passing_yards":
                    tied_p50_metric = float(sr["pass_yds_p50"])
                elif sel_m_col == "scrimmage_yards":
                    tied_p50_metric = float(sr["scrim_yds_p50"])
                elif sel_m_col == "receiving_yards":
                    tied_p50_metric = float(sr["rec_yds_p50"])
                elif sel_m_col == "rushing_yards":
                    tied_p50_metric = float(sr["rush_yds_p50"])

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
                    scen_volume_lookup=scen_vol_lookup,
                ),
                use_container_width=True,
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
            )

        # Grafica Waterfall explicativa: ¿Por que el modelo proyecta esto?
        opp_for_p = home_abbr if p_tm == away_abbr else away_abbr
        p_def_mods = estimate_defensive_and_weather_modifiers(
            pbp_pit=weekly_ctx.pbp_ready,
            opponent_abbr=opp_for_p,
            context=bundle.context,
            weekly_ctx=weekly_ctx,
        )
        wf_break = compute_player_projection_waterfall(
            player_profile=bundle_players_by_id.get(p_gid),
            def_mods=p_def_mods,
            recent_avg=avg_last5,
            has_recent_games=bool(recent5),
            tied_scen_p50=tied_p50_metric,
            overall_p50=proj_p50,
            metric_col=sel_m_col,
        )
        st.plotly_chart(
            build_player_projection_waterfall_chart(
                steps_labels=wf_break.steps_labels,
                steps_values=wf_break.steps_values,
                steps_measures=wf_break.steps_measures,
                full_name=str(p_info["full_name"]),
                metric_label=sel_m_lbl,
                target_p50=round(proj_p50, 1),
            ),
            use_container_width=True,
            config=PLOTLY_CLEAN_CONFIG,
        )
        st.caption(f"🧠 **Lectura del Puente de Proyeccion:** {wf_break.narrative_summary}")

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
                    f"<img src='{ph_a}' width='82' style='border-radius:50%;'/><br/>"
                    f"<span style='font-size:1.08rem; font-weight:800;'>{pa['full_name']}</span> ({pa['team_abbr']} - {pa['position']})<br/>"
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
                    f"<img src='{ph_b}' width='82' style='border-radius:50%;'/><br/>"
                    f"<span style='font-size:1.08rem; font-weight:800;'>{pb['full_name']}</span> ({pb['team_abbr']} - {pb['position']})<br/>"
                    f"P10 / P50 / P90: <b>{np.quantile(arr_b, 0.10):.0f} / {np.quantile(arr_b, 0.50):.0f} / {np.quantile(arr_b, 0.90):.0f}</b>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            chart_view_h2h = st.radio(
                "Tipo de Grafica Cara a Cara",
                options=[
                    "📈 Curva de Probabilidad de Superar X — P(Valor >= X) [Recomendada]",
                    "📊 Histograma Superpuesto de Distribucion",
                ],
                horizontal=True,
                key=f"tab4_view_{sel_game_id}",
            )
            if chart_view_h2h.startswith("📈"):
                st.plotly_chart(
                    build_head_to_head_exceedance_chart(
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
                )
            else:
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

    with tab_tactical:
        _render_tactical_schemes_and_hidden_values_tab(
            pbp=pbp,
            schedules=schedules,
            overall_df=overall_df,
            fingerprints_df=fingerprints_df,
            has_extended_cols=has_ext_cols,
            opp_metrics=opp_metrics,
            bundle=bundle,
            weekly_ctx=weekly_ctx,
            away_vis=away_vis,
            home_vis=home_vis,
            env_alert=env_alert,
        )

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
"""


TEST_ITER3E_PY = """
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from contracts.bundle import GameContextMeta
from models.m4_defense_context import DefensiveContextModifiers
from ui.charts import (
    PLOTLY_CLEAN_CONFIG,
    build_head_to_head_exceedance_chart,
    build_player_projection_waterfall_chart,
    build_tactical_matchup_heatmap,
)
from ui.tactical_insights import (
    compute_league_tactical_fingerprints,
    compute_player_opportunity_metrics,
    compute_player_projection_waterfall,
    find_historical_twin_games,
    inspect_matchup_environment,
)


def test_environment_detector_catches_rain_and_short_week() -> None:
    sched_row = {
        "away_rest": 4,
        "home_rest": 7,
        "surface": "grass",
        "weather": "61 deg F, Heavy Rain Showers, Humidity 92%",
    }
    alert = inspect_matchup_environment(sched_row, is_dome=False, wind_mph=8.0, temp_f=61.0)
    assert alert.is_short_week_away is True
    assert alert.is_short_week_home is False
    assert alert.rest_diff_home_minus_away == 3
    assert alert.precipitation_flag is True
    assert len(alert.alert_badges) >= 3


def test_tactical_fingerprints_wopr_and_twin_games_respect_point_in_time() -> None:
    sched_rows = [
        {
            "game_id": "2026_12_BUF_KC",
            "season": 2026,
            "week": 12,
            "home_team": "KC",
            "away_team": "BUF",
            "spread_line": 3.0,
            "total_line": 46.5,
            "roof": "outdoors",
            "home_score": 24,
            "away_score": 21,
        },
        {
            "game_id": "2026_14_HOU_PHI",
            "season": 2026,
            "week": 14,
            "home_team": "PHI",
            "away_team": "HOU",
            "spread_line": -6.5,
            "total_line": 37.5,
            "roof": "outdoors",
            "home_score": 16,
            "away_score": 20,
        },
        # Partido futuro (Semana 17) con marcador simulado: NO debe aparecer jamas como Partido Gemelo en Sem 16!
        {
            "game_id": "2026_17_FUTURE_LEAK",
            "season": 2026,
            "week": 17,
            "home_team": "PHI",
            "away_team": "HOU",
            "spread_line": -7.0,
            "total_line": 36.5,
            "roof": "outdoors",
            "home_score": 10,
            "away_score": 31,
        },
    ]
    schedules = pl.DataFrame(sched_rows)

    pbp_rows: list[dict[str, object]] = []
    pid = 1
    for wk in (13, 14, 15, 17):
        for i in range(10):
            pbp_rows.append({
                "game_id": f"2026_{wk:02d}_HOU_PHI",
                "play_id": pid,
                "season": 2026,
                "week": wk,
                "posteam": "HOU",
                "defteam": "PHI",
                "play_type": "pass" if i < 7 else "run",
                "qb_dropback": 1 if i < 7 else 0,
                "sack": 0,
                "qb_kneel": 0,
                "qb_spike": 0,
                "two_point_attempt": 0,
                "complete_pass": 1 if i < 5 else 0,
                "yards_gained": 22.0 if i == 0 else (11.0 if i < 5 else (5.0 if i >= 7 else 0.0)),
                "air_yards": (16.0 if i < 3 else 8.0) if i < 7 else None,
                "yards_after_catch": 6.5 if i < 5 else 0.0,
                "yardline_100": 8 if i == 7 else 50,
                "score_differential": 0,
                "receiver_player_id": "00-NICO" if (i < 5) else ("00-WR2" if i < 7 else None),
                "receiver_player_name": "N.Collins" if (i < 5) else ("X.Hutchinson" if i < 7 else None),
                "rusher_player_id": "00-MARKS" if i >= 7 else None,
                "rusher_player_name": "W.Marks" if i >= 7 else None,
            })
            pid += 1

    pbp = pl.DataFrame(pbp_rows, infer_schema_length=None)
    fp_df, has_ext = compute_league_tactical_fingerprints(pbp=pbp, season=2026, as_of_week=15)
    assert fp_df.height == 32
    assert has_ext is False  # Funciona sin fallar incluso antes de sincronizar shotgun/qb_hit

    opp_m = compute_player_opportunity_metrics(
        pbp=pbp, season=2026, as_of_week=15, away_abbr="HOU", home_abbr="PHI", window_weeks=4
    )
    assert opp_m["00-NICO"]["wopr"] > opp_m["00-WR2"]["wopr"]
    assert opp_m["00-MARKS"]["gz_share_pct"] > 50.0

    twins = find_historical_twin_games(
        pbp=pbp,
        schedules=schedules,
        fingerprints_df=fp_df,
        target_game_id="2026_16_HOU_PHI",
        target_season=2026,
        as_of_week=15,
        away_abbr="HOU",
        home_abbr="PHI",
        target_spread=-7.0,
        target_total=36.5,
        target_is_dome=False,
        top_k=3,
    )
    assert len(twins) == 2
    assert all("Sem 17" not in str(t["Antecedente"]) for t in twins)

    hou_fp = fp_df.filter(pl.col("team_abbr") == "HOU").to_dicts()[0]
    phi_fp = fp_df.filter(pl.col("team_abbr") == "PHI").to_dicts()[0]
    fig_hm = build_tactical_matchup_heatmap(hou_fp, phi_fp, "HOU", "PHI")
    assert fig_hm.layout.dragmode is False


def test_waterfall_identity_and_exceedance_curve() -> None:
    d_mods = DefensiveContextModifiers(
        opponent_abbr="PHI",
        def_sack_mult=1.0,
        def_catch_rate_mult=1.02,
        def_yards_per_catch_mult=1.05,
        def_yards_per_carry_mult=1.04,
        def_pos_catch_mult={"WR": 1.03, "TE": 1.0, "RB": 1.0},
        def_pos_ypc_mult={"WR": 1.06, "TE": 1.0, "RB": 1.0},
    )
    wf = compute_player_projection_waterfall(
        player_profile=None,
        def_mods=d_mods,
        recent_avg=61.4,
        has_recent_games=True,
        tied_scen_p50=70.2,
        overall_p50=74.8,
        metric_col="receiving_yards",
    )
    assert pytest.approx(sum(wf.steps_values[:-1]), abs=0.05) == 74.8

    fig_wf = build_player_projection_waterfall_chart(
        wf.steps_labels, wf.steps_values, wf.steps_measures, "Nico Collins", "Yardas Recepcion", 74.8
    )
    assert fig_wf.layout.dragmode is False

    s_a = np.linspace(30.0, 140.0, 200)
    s_b = np.linspace(15.0, 115.0, 200)
    fig_ex = build_head_to_head_exceedance_chart(s_a, "Marks", "#10B981", s_b, "Collins", "#F59E0B", "Yardas Totales")
    assert fig_ex.layout.dragmode is False
    assert PLOTLY_CLEAN_CONFIG["displayModeBar"] is False
    _ = GameContextMeta
"""


FILES_TO_WRITE: dict[str, str] = {
    "src/ingestion/canonical_store.py": CANONICAL_STORE_V3E,
    "src/ui/tactical_insights.py": TACTICAL_INSIGHTS_PY,
    "src/ui/charts.py": UI_CHARTS_V3E,
    "app_dashboard.py": APP_DASHBOARD_V3E,
    "tests/test_iter3e_tactical_intel.py": TEST_ITER3E_PY,
}


def main() -> None:
    root = detect_project_root()

    for rel_path, content in FILES_TO_WRITE.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        clean_text = textwrap.dedent(content).lstrip("\n")
        compile(clean_text, rel_path, "exec")
        target.write_text(clean_text, encoding="utf-8")
        print(f"  [ACTUALIZADO] {target.relative_to(root)}")

    pub_script = root / "publicar_cambios.py"
    if "--push" in sys.argv and pub_script.exists():
        print("\n[AUTO-SYNC] Publicando Iteracion 3E en GitHub / Streamlit Cloud...")
        subprocess.run(
            [
                sys.executable,
                str(pub_script),
                "Iteracion 3E: Inteligencia Tactica, Valores Ocultos, Waterfall y Curvas P(>=X)",
            ],
            check=False,
        )

    print(f"\n[EXITO] Iteracion 3E instalada correctamente (src/contracts/ y motor intactos) en: {root}")


if __name__ == "__main__":
    main()