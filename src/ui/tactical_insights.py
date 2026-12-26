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
    """
    Construye el perfil de esquema ofensivo y defensivo de las 32 franquicias estrictamente hasta `as_of_week`.
    Devuelve `(fingerprints_df, has_extended_formation_cols)`.
    """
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
    """
    Calcula metricas avanzadas de oportunidad reciente (ultimas `window_weeks` semanas `<= as_of_week`):
    WOPR (`1.5 * Target_Share + 0.7 * Air_Yards_Share`), `%AirYds`, `aDOT`, `YAC/Rec`, `Explosive %` y `GZ <=10y Share`.
    """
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
    """
    Cruza el Rol Subyacente Reciente (WOPR, Air Yards, YAC, Green Zone) contra la Proyeccion P50
    y las vulnerabilidades del esquema defensivo rival para detectar Valores Ocultos.
    """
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
    """
    Encuentra los `top_k` partidos historicos (`< target_season` o `<= as_of_week`) mas similares
    estructuralmente usando distancia Z-score sobre linea, total, techo/exterior, ritmo de pase y presion.
    """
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
    """
    Descompone con identidad contable exacta (`suma == overall_p50`) por que el modelo proyecta
    `overall_p50` hoy a partir del promedio reciente del jugador (`recent_avg`).
    """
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
