# Archivo: actualizar_iteracion_3c_analytics_ui.py
"""
Instalador automatico de la Iteracion 3C — Analitica Avanzada Visual (Solo Lectura sobre Capas 0-5):
Mantiene 100% intactos src/contracts/ y los modelos predictivos/simulacion, actualizando la capa visual:
1) src/ui/visual_assets.py:
   - Eleva el contraste minimo en Modo Oscuro (luminancia >= 0.17) y agrega `resolve_distinct_pair_colors`
     para que dos equipos o companeros nunca compartan colores parecidos en una misma grafica.
2) src/ui/team_player_history.py (NUEVO):
   - Bitacora Point-in-Time (<= as_of_week) de los Ultimos 5 Juegos Reales por jugador (con % Snaps, rival,
     marcador y box-score completo).
   - Motor Point-in-Time de Clasificaciones NFL (Standings, posicion divisional 1-4, semilla de conferencia 1-16,
     racha, ultimos 5) y Rankings Ofensivos y Defensivos (#1 a #32 NFL en Puntos, Yds/Jugada, EPA/Jugada,
     Pase, Carrera, 3ra Oportunidad, Zona Roja y Capturas).
3) src/ui/charts.py:
   - Tipografia ampliada (14px-18px), paleta semantica vibrante y margenes limpios sin textos encimados.
   - Reemplaza el Violin/Boxplot de la Pestana 3 por una Grafica de Barras de Rango y Mediana por Escenario
     (P10 - P50 - P90 con etiquetas directas) + Grafica de Tendencia de los Ultimos 5 Juegos vs Proyeccion Hoy.
   - Agrega Grafica de Fuerza de Unidades (Rankings Ofensiva/Defensiva #1-#32) y Mapa Cuadrante de Poder NFL.
4) app_dashboard.py:
   - Actualiza la Pestana 3 con KPIs de forma reciente, nueva grafica de escenarios, tendencia y tabla Ultimos 5.
   - Agrega la nueva Pestana 5: "Equipos, Rankings y Clasificacion NFL" (moviendo Auditoria Capa 5 a Pestana 6).
5) tests/test_iter3c_team_and_history.py:
   - Pruebas unitarias de bloqueo Point-in-Time en Ultimos 5 Juegos, rankings #1-#32, clasificaciones y graficas.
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


UI_VISUAL_ASSETS_V3C = """
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from urllib.parse import quote
import polars as pl

from models.common import normalize_team_abbr


@dataclass(frozen=True)
class TeamVisualIdentity:
    team_abbr: str
    team_name: str
    primary_color: str
    secondary_color: str
    accent_color: str
    logo_url: str
    wordmark_url: str
    conference: str
    division: str


DEFAULT_NFL_TEAMS: dict[str, tuple[str, str, str, str, str]] = {
    "ARI": ("Arizona Cardinals", "#97233F", "#FFB612", "NFC", "NFC West"),
    "ATL": ("Atlanta Falcons", "#A71930", "#A5ACAF", "NFC", "NFC South"),
    "BAL": ("Baltimore Ravens", "#241773", "#9E7C0C", "AFC", "AFC North"),
    "BUF": ("Buffalo Bills", "#00338D", "#C60C30", "AFC", "AFC East"),
    "CAR": ("Carolina Panthers", "#0085CA", "#BFC0BF", "NFC", "NFC South"),
    "CHI": ("Chicago Bears", "#0B162A", "#C83803", "NFC", "NFC North"),
    "CIN": ("Cincinnati Bengals", "#FB4F14", "#FFFFFF", "AFC", "AFC North"),
    "CLE": ("Cleveland Browns", "#311D00", "#FF3C00", "AFC", "AFC North"),
    "DAL": ("Dallas Cowboys", "#003594", "#869397", "NFC", "NFC East"),
    "DEN": ("Denver Broncos", "#FB4F14", "#002244", "AFC", "AFC West"),
    "DET": ("Detroit Lions", "#0076B6", "#B0B7BC", "NFC", "NFC North"),
    "GB": ("Green Bay Packers", "#203731", "#FFB612", "NFC", "NFC North"),
    "HOU": ("Houston Texans", "#03202F", "#A71930", "AFC", "AFC South"),
    "IND": ("Indianapolis Colts", "#002C5F", "#A2AAAD", "AFC", "AFC South"),
    "JAX": ("Jacksonville Jaguars", "#006778", "#D7A22A", "AFC", "AFC South"),
    "KC": ("Kansas City Chiefs", "#E31837", "#FFB81C", "AFC", "AFC West"),
    "LA": ("Los Angeles Rams", "#003594", "#FFA300", "NFC", "NFC West"),
    "LAC": ("Los Angeles Chargers", "#0080C6", "#FFC20E", "AFC", "AFC West"),
    "LV": ("Las Vegas Raiders", "#000000", "#A5ACAF", "AFC", "AFC West"),
    "MIA": ("Miami Dolphins", "#008E97", "#FC4C02", "AFC", "AFC East"),
    "MIN": ("Minnesota Vikings", "#4F2683", "#FFC62F", "NFC", "NFC North"),
    "NE": ("New England Patriots", "#002244", "#C60C30", "AFC", "AFC East"),
    "NO": ("New Orleans Saints", "#D3BC8D", "#101820", "NFC", "NFC South"),
    "NYG": ("New York Giants", "#0B2265", "#A71930", "NFC", "NFC East"),
    "NYJ": ("New York Jets", "#125740", "#FFFFFF", "AFC", "AFC East"),
    "PHI": ("Philadelphia Eagles", "#004C54", "#A5ACAF", "NFC", "NFC East"),
    "PIT": ("Pittsburgh Steelers", "#FFB612", "#101820", "AFC", "AFC North"),
    "SEA": ("Seattle Seahawks", "#002244", "#69BE28", "NFC", "NFC West"),
    "SF": ("San Francisco 49ers", "#AA0000", "#B3995D", "NFC", "NFC West"),
    "TB": ("Tampa Bay Buccaneers", "#D50A0A", "#FF7900", "NFC", "NFC South"),
    "TEN": ("Tennessee Titans", "#0C2340", "#4B92DB", "AFC", "AFC South"),
    "WAS": ("Washington Commanders", "#5A1414", "#FFB612", "NFC", "NFC East"),
}

ESPN_SLUG_MAP: dict[str, str] = {
    "LA": "lar",
    "WAS": "wsh",
}

_HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


def sanitize_hex_color(raw_color: str | None, fallback: str = "#38BDF8") -> str:
    if not raw_color:
        return fallback
    clean = raw_color.strip()
    if not clean.startswith("#"):
        clean = f"#{clean}"
    return clean.upper() if _HEX_RE.match(clean) else fallback


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    c = sanitize_hex_color(hex_color).lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def relative_luminance(hex_color: str) -> float:
    r_i, g_i, b_i = _hex_to_rgb(hex_color)
    rgb = [r_i / 255.0, g_i / 255.0, b_i / 255.0]
    lin = [(v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4) for v in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def lighten_hex_color(hex_color: str, factor: float = 0.32) -> str:
    r, g, b = _hex_to_rgb(hex_color)
    f = max(0.0, min(1.0, float(factor)))
    nr = min(255, int(round(r + (255 - r) * f)))
    ng = min(255, int(round(g + (255 - g) * f)))
    nb = min(255, int(round(b + (255 - b) * f)))
    return f"#{nr:02X}{ng:02X}{nb:02X}"


def compute_dark_mode_accent(primary_hex: str, secondary_hex: str, min_lum: float = 0.17) -> str:
    p = sanitize_hex_color(primary_hex)
    s = sanitize_hex_color(secondary_hex)
    lp = relative_luminance(p)
    if lp >= min_lum:
        return p
    ls = relative_luminance(s)
    if ls >= min_lum:
        return s
    base = s if ls > lp else p
    cand = lighten_hex_color(base, 0.32)
    if relative_luminance(cand) < min_lum:
        cand = lighten_hex_color(cand, 0.28)
    return cand


def perceptual_color_distance(hex_a: str, hex_b: str) -> float:
    r1, g1, b1 = _hex_to_rgb(hex_a)
    r2, g2, b2 = _hex_to_rgb(hex_b)
    dr = float(r1 - r2)
    dg = float(g1 - g2)
    db = float(b1 - b2)
    return math.sqrt(2.0 * dr * dr + 4.0 * dg * dg + 3.0 * db * db)


def resolve_distinct_pair_colors(color_a: str, color_b: str) -> tuple[str, str]:
    \"\"\"Garantiza que dos series comparadas tengan colores claramente distinguibles a simple vista.\"\"\"
    ca = sanitize_hex_color(color_a, "#38BDF8")
    cb = sanitize_hex_color(color_b, "#F59E0B")
    if perceptual_color_distance(ca, cb) >= 150.0:
        return ca, cb
    alternatives = ("#F59E0B", "#38BDF8", "#10B981", "#F472B6")
    best_alt = max(alternatives, key=lambda alt: perceptual_color_distance(ca, alt))
    return ca, best_alt


def hex_to_rgba(hex_color: str, alpha: float = 0.25) -> str:
    r, g, b = _hex_to_rgb(hex_color)
    a = max(0.0, min(1.0, float(alpha)))
    return f"rgba({r}, {g}, {b}, {a:.3f})"


def build_svg_avatar_data_uri(full_name: str, bg_hex: str = "#1E293B", accent_hex: str = "#E2E8F0") -> str:
    parts = [p for p in full_name.replace(".", " ").split() if p]
    if not parts:
        initials = "NFL"
    elif len(parts) == 1:
        initials = parts[0][:2].upper()
    else:
        initials = (parts[0][0] + parts[-1][0]).upper()

    bg = sanitize_hex_color(bg_hex, "#1E293B")
    fg = sanitize_hex_color(accent_hex, "#FFFFFF")
    svg = (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='120' height='120' viewBox='0 0 120 120'>"
        f"<circle cx='60' cy='60' r='57' fill='{bg}' stroke='{fg}' stroke-width='4'/>"
        f"<text x='50%' y='53%' dominant-baseline='middle' text-anchor='middle' "
        f"fill='#FFFFFF' font-family='Arial, sans-serif' font-size='40' font-weight='bold'>{initials}</text>"
        f"</svg>"
    )
    return f"data:image/svg+xml;utf8,{quote(svg)}"


def build_svg_shield_data_uri(team_abbr: str, bg_hex: str = "#0F172A", border_hex: str = "#94A3B8") -> str:
    abbr = team_abbr.strip().upper()[:3] or "NFL"
    bg = sanitize_hex_color(bg_hex, "#0F172A")
    bd = sanitize_hex_color(border_hex, "#FFFFFF")
    svg = (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='120' height='120' viewBox='0 0 120 120'>"
        f"<path d='M60 8 L106 26 L106 64 C106 90 85 108 60 114 C35 108 14 90 14 64 L14 26 Z' "
        f"fill='{bg}' stroke='{bd}' stroke-width='5'/>"
        f"<text x='50%' y='56%' dominant-baseline='middle' text-anchor='middle' "
        f"fill='#FFFFFF' font-family='Arial, sans-serif' font-size='32' font-weight='bold'>{abbr}</text>"
        f"</svg>"
    )
    return f"data:image/svg+xml;utf8,{quote(svg)}"


def build_team_visual_catalog(teams_df: pl.DataFrame | None = None) -> dict[str, TeamVisualIdentity]:
    catalog: dict[str, TeamVisualIdentity] = {}
    for abbr, (t_name, c1, c2, conf, div) in DEFAULT_NFL_TEAMS.items():
        slug = ESPN_SLUG_MAP.get(abbr, abbr.lower())
        logo = f"https://a.espncdn.com/i/teamlogos/nfl/500/{slug}.png"
        catalog[abbr] = TeamVisualIdentity(
            team_abbr=abbr,
            team_name=t_name,
            primary_color=c1,
            secondary_color=c2,
            accent_color=compute_dark_mode_accent(c1, c2),
            logo_url=logo,
            wordmark_url="",
            conference=conf,
            division=div,
        )

    if teams_df is None or teams_df.is_empty() or "team_abbr" not in teams_df.columns:
        return catalog

    exact_matches: set[str] = set()
    for row in teams_df.to_dicts():
        raw_abbr = str(row.get("team_abbr") or "").strip().upper()
        if not raw_abbr:
            continue
        norm_abbr = normalize_team_abbr(raw_abbr)
        is_exact = raw_abbr == norm_abbr
        if (not is_exact) and (norm_abbr in exact_matches):
            continue

        base = catalog.get(norm_abbr)
        t_name = str(row.get("team_name") or (base.team_name if base else norm_abbr)).strip()
        c1 = sanitize_hex_color(
            str(row.get("team_color") or ""),
            base.primary_color if base else "#1E293B",
        )
        c2 = sanitize_hex_color(
            str(row.get("team_color2") or ""),
            base.secondary_color if base else "#94A3B8",
        )
        logo_raw = str(row.get("team_logo_espn") or row.get("team_logo_wikipedia") or "").strip()
        logo_url = (
            logo_raw
            if logo_raw.startswith("http")
            else (base.logo_url if base else build_svg_shield_data_uri(norm_abbr, c1, c2))
        )
        wordmark_raw = str(row.get("team_wordmark") or "").strip()
        conf = str(row.get("team_conf") or (base.conference if base else "")).strip()
        div = str(row.get("team_division") or (base.division if base else "")).strip()

        catalog[norm_abbr] = TeamVisualIdentity(
            team_abbr=norm_abbr,
            team_name=t_name,
            primary_color=c1,
            secondary_color=c2,
            accent_color=compute_dark_mode_accent(c1, c2),
            logo_url=logo_url,
            wordmark_url=wordmark_raw if wordmark_raw.startswith("http") else "",
            conference=conf,
            division=div,
        )
        if is_exact:
            exact_matches.add(norm_abbr)

    return catalog


def build_player_headshot_lookup(
    players_df: pl.DataFrame | None,
    rosters_df: pl.DataFrame | None = None,
) -> dict[str, str]:
    lookup: dict[str, str] = {}

    for source_df in (rosters_df, players_df):
        if source_df is None or source_df.is_empty() or "gsis_id" not in source_df.columns:
            continue
        url_col = (
            "headshot"
            if "headshot" in source_df.columns
            else ("headshot_url" if "headshot_url" in source_df.columns else "")
        )
        if not url_col:
            continue

        sub = (
            source_df
            .select(["gsis_id", url_col])
            .filter(
                pl.col("gsis_id").is_not_null()
                & (pl.col("gsis_id") != "")
                & pl.col(url_col).is_not_null()
                & (pl.col(url_col) != "")
            )
            .unique(subset=["gsis_id"], keep="last")
        )
        for r in sub.to_dicts():
            url = str(r[url_col]).strip()
            if url.startswith("http"):
                lookup[str(r["gsis_id"])] = url

    return lookup


def resolve_player_photo(
    gsis_id: str,
    full_name: str,
    team_identity: TeamVisualIdentity,
    headshot_lookup: dict[str, str],
) -> str:
    url = headshot_lookup.get(gsis_id, "")
    if url.startswith("http"):
        return url
    return build_svg_avatar_data_uri(
        full_name=full_name,
        bg_hex=team_identity.primary_color,
        accent_hex=team_identity.accent_color,
    )
"""


TEAM_PLAYER_HISTORY_PY = """
from __future__ import annotations

from typing import Any
import polars as pl

from models.common import normalize_team_abbr, polars_norm_team_expr, safe_float
from ui.visual_assets import DEFAULT_NFL_TEAMS


def _filter_clean_scrimmage_pbp(
    pbp: pl.DataFrame,
    season: int,
    as_of_week: int,
) -> pl.DataFrame:
    if pbp.is_empty():
        return pbp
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


def extract_player_last_n_games(
    pbp: pl.DataFrame,
    schedules: pl.DataFrame,
    snaps: pl.DataFrame | None,
    gsis_id: str,
    team_abbr: str,
    season: int,
    as_of_week: int,
    limit: int = 5,
) -> list[dict[str, Any]]:
    \"\"\"
    Devuelve la bitacora cronologica de los ultimos `limit` juegos disputados por el jugador
    en `season` con corte estricto Point-in-Time (`week <= as_of_week`).
    \"\"\"
    if as_of_week < 1 or not gsis_id:
        return []

    clean_pbp = _filter_clean_scrimmage_pbp(pbp, season=season, as_of_week=as_of_week)
    cols = set(clean_pbp.columns)

    sack_num = (
        pl.col("sack").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
        if "sack" in cols
        else pl.lit(0.0)
    )
    scr_num = (
        pl.col("qb_scramble").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
        if "qb_scramble" in cols
        else pl.lit(0.0)
    )
    comp_num = (
        pl.col("complete_pass").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
        if "complete_pass" in cols
        else pl.lit(0.0)
    )
    yg_num = (
        pl.col("yards_gained").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
        if "yards_gained" in cols
        else pl.lit(0.0)
    )
    py_num = (
        pl.col("passing_yards").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(yg_num)
        if "passing_yards" in cols
        else yg_num
    )
    recy_num = (
        pl.col("receiving_yards").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(yg_num)
        if "receiving_yards" in cols
        else yg_num
    )
    rushy_num = (
        pl.col("rushing_yards").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(yg_num)
        if "rushing_yards" in cols
        else yg_num
    )
    ptd_num = (
        pl.col("pass_touchdown").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
        if "pass_touchdown" in cols
        else pl.lit(0.0)
    )
    rtd_num = (
        pl.col("rush_touchdown").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
        if "rush_touchdown" in cols
        else pl.lit(0.0)
    )
    int_num = (
        pl.col("interception").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
        if "interception" in cols
        else pl.lit(0.0)
    )

    stats_by_game: dict[str, dict[str, Any]] = {}

    def _ensure_slot(gid_str: str, wk_int: int, tm_str: str) -> dict[str, Any]:
        if gid_str not in stats_by_game:
            stats_by_game[gid_str] = {
                "game_id": gid_str,
                "week": wk_int,
                "team_abbr": tm_str,
                "snap_pct": None,
                "pass_attempts": 0,
                "completions": 0,
                "passing_yards": 0.0,
                "passing_tds": 0,
                "interceptions": 0,
                "targets": 0,
                "receptions": 0,
                "receiving_yards": 0.0,
                "receiving_tds": 0,
                "carries": 0,
                "rushing_yards": 0.0,
                "rushing_tds": 0,
            }
        return stats_by_game[gid_str]

    if not clean_pbp.is_empty():
        if "passer_player_id" in cols:
            p_rows = (
                clean_pbp
                .filter(
                    (pl.col("passer_player_id") == gsis_id)
                    & (pl.col("play_type") == "pass")
                    & (sack_num == 0.0)
                    & (scr_num == 0.0)
                )
                .group_by(["game_id", "week", "posteam_norm"])
                .agg([
                    pl.len().alias("att"),
                    (comp_num > 0.5).cast(pl.Int32).sum().alias("comp"),
                    pl.when(comp_num > 0.5).then(py_num).otherwise(0.0).sum().alias("pyds"),
                    (ptd_num > 0.5).cast(pl.Int32).sum().alias("ptds"),
                    (int_num > 0.5).cast(pl.Int32).sum().alias("ints"),
                ])
                .to_dicts()
            )
            for r in p_rows:
                slot = _ensure_slot(str(r["game_id"]), int(r["week"]), str(r["posteam_norm"]))
                slot["pass_attempts"] = int(r["att"])
                slot["completions"] = int(r["comp"])
                slot["passing_yards"] = round(safe_float(r["pyds"]), 1)
                slot["passing_tds"] = int(r["ptds"])
                slot["interceptions"] = int(r["ints"])

        if "receiver_player_id" in cols:
            rec_rows = (
                clean_pbp
                .filter(
                    (pl.col("receiver_player_id") == gsis_id)
                    & (pl.col("play_type") == "pass")
                    & (sack_num == 0.0)
                )
                .group_by(["game_id", "week", "posteam_norm"])
                .agg([
                    pl.len().alias("tgt"),
                    (comp_num > 0.5).cast(pl.Int32).sum().alias("rec"),
                    pl.when(comp_num > 0.5).then(recy_num).otherwise(0.0).sum().alias("ryds"),
                    pl.when(comp_num > 0.5).then((ptd_num > 0.5).cast(pl.Int32)).otherwise(0).sum().alias("rtds"),
                ])
                .to_dicts()
            )
            for r in rec_rows:
                slot = _ensure_slot(str(r["game_id"]), int(r["week"]), str(r["posteam_norm"]))
                slot["targets"] = int(r["tgt"])
                slot["receptions"] = int(r["rec"])
                slot["receiving_yards"] = round(safe_float(r["ryds"]), 1)
                slot["receiving_tds"] = int(r["rtds"])

        if "rusher_player_id" in cols:
            rus_rows = (
                clean_pbp
                .filter(
                    (pl.col("rusher_player_id") == gsis_id)
                    & ((pl.col("play_type") == "run") | (scr_num > 0.5))
                )
                .group_by(["game_id", "week", "posteam_norm"])
                .agg([
                    pl.len().alias("car"),
                    rushy_num.sum().alias("ruyds"),
                    (rtd_num > 0.5).cast(pl.Int32).sum().alias("rutds"),
                ])
                .to_dicts()
            )
            for r in rus_rows:
                slot = _ensure_slot(str(r["game_id"]), int(r["week"]), str(r["posteam_norm"]))
                slot["carries"] = int(r["car"])
                slot["rushing_yards"] = round(safe_float(r["ruyds"]), 1)
                slot["rushing_tds"] = int(r["rutds"])

    if snaps is not None and not snaps.is_empty():
        s_cols = set(snaps.columns)
        if {"season", "week", "gsis_id"}.issubset(s_cols):
            s_sub = snaps.filter(
                (pl.col("season") == season)
                & (pl.col("week") <= as_of_week)
                & (pl.col("gsis_id") == gsis_id)
            )
            if not s_sub.is_empty():
                for r in s_sub.to_dicts():
                    off_sn = safe_float(r.get("offense_snaps"), 0.0)
                    off_pc = safe_float(r.get("offense_pct"), 0.0)
                    if off_sn <= 0.0 and off_pc <= 0.0:
                        continue
                    pct_100 = off_pc * 100.0 if off_pc <= 1.0 else off_pc
                    gid_s = str(r.get("game_id") or "")
                    wk_s = int(r["week"])
                    tm_s = normalize_team_abbr(str(r.get("team") or team_abbr))
                    if gid_s:
                        slot = _ensure_slot(gid_s, wk_s, tm_s)
                        slot["snap_pct"] = round(pct_100, 1)

    if not stats_by_game:
        return []

    sched_map: dict[str, dict[str, Any]] = {}
    if not schedules.is_empty() and {"game_id", "season", "week"}.issubset(set(schedules.columns)):
        sc_sub = schedules.filter(
            (pl.col("season") == season) & (pl.col("week") <= as_of_week)
        )
        for r in sc_sub.to_dicts():
            sched_map[str(r["game_id"])] = r

    enriched: list[dict[str, Any]] = []
    norm_default_tm = normalize_team_abbr(team_abbr)

    for gid_key, item in stats_by_game.items():
        p_tm = str(item["team_abbr"] or norm_default_tm)
        sc_r = sched_map.get(gid_key)
        opp_abbr = "OPP"
        venue_prefix = "vs"
        res_str = "S/D"
        if sc_r is not None:
            hm = normalize_team_abbr(str(sc_r.get("home_team") or ""))
            aw = normalize_team_abbr(str(sc_r.get("away_team") or ""))
            hs = sc_r.get("home_score")
            as_ = sc_r.get("away_score")
            if p_tm == hm:
                opp_abbr = aw
                venue_prefix = "vs"
                tm_pts, op_pts = hs, as_
            else:
                opp_abbr = hm
                venue_prefix = "@"
                tm_pts, op_pts = as_, hs

            if tm_pts is not None and op_pts is not None:
                ti = int(round(safe_float(tm_pts)))
                oi = int(round(safe_float(op_pts)))
                outcome_ch = "G" if ti > oi else ("P" if ti < oi else "E")
                res_str = f"{outcome_ch} {ti}-{oi}"

        scrim = round(float(item["receiving_yards"]) + float(item["rushing_yards"]), 1)
        tot_td = int(item["receiving_tds"]) + int(item["rushing_tds"])
        wk_num = int(item["week"])

        enriched.append({
            **item,
            "opponent_abbr": opp_abbr,
            "matchup_label": f"Sem {wk_num} {venue_prefix} {opp_abbr}",
            "short_x_label": f"S{wk_num}<br>{venue_prefix} {opp_abbr}",
            "result_label": res_str,
            "scrimmage_yards": scrim,
            "total_tds": tot_td,
        })

    recent_desc = sorted(enriched, key=lambda x: (int(x["week"]), str(x["game_id"])), reverse=True)[: max(1, limit)]
    return list(reversed(recent_desc))


def _assign_ordinal_ranks(
    rows: list[dict[str, Any]],
    metric_key: str,
    rank_key: str,
    higher_is_better: bool,
) -> None:
    ordered = sorted(
        rows,
        key=lambda r: (
            safe_float(r.get(metric_key)),
            safe_float(r.get("net_pts_pg")),
            str(r.get("team_abbr")),
        ),
        reverse=higher_is_better,
    )
    for idx, r in enumerate(ordered, start=1):
        r[rank_key] = idx


def compute_league_team_profiles(
    pbp: pl.DataFrame,
    schedules: pl.DataFrame,
    season: int,
    as_of_week: int,
) -> pl.DataFrame:
    \"\"\"
    Calcula clasificaciones oficiales (Standings, division, semilla de conferencia, ultimos 5, racha)
    y rankings NFL #1 a #32 de Ofensiva y Defensiva con corte estricto Point-in-Time (`week <= as_of_week`).
    \"\"\"
    team_meta: dict[str, dict[str, Any]] = {}
    for abbr, (t_name, _c1, _c2, conf, div) in DEFAULT_NFL_TEAMS.items():
        team_meta[abbr] = {
            "team_abbr": abbr,
            "team_name": t_name,
            "conference": conf,
            "division": div,
            "games_played": 0,
            "wins": 0,
            "losses": 0,
            "ties": 0,
            "home_w": 0,
            "home_l": 0,
            "home_t": 0,
            "away_w": 0,
            "away_l": 0,
            "away_t": 0,
            "div_w": 0,
            "div_l": 0,
            "div_t": 0,
            "pf_total": 0.0,
            "pa_total": 0.0,
            "game_outcomes": [],
        }

    if not schedules.is_empty() and {"season", "week", "home_team", "away_team"}.issubset(set(schedules.columns)):
        sched_pit = (
            schedules
            .filter(
                (pl.col("season") == season)
                & (pl.col("week") <= as_of_week)
                & pl.col("home_score").is_not_null()
                & pl.col("away_score").is_not_null()
            )
            .sort(["week", "game_id"])
        )
        for r in sched_pit.to_dicts():
            hm = normalize_team_abbr(str(r["home_team"]))
            aw = normalize_team_abbr(str(r["away_team"]))
            if hm not in team_meta or aw not in team_meta:
                continue
            hs = safe_float(r.get("home_score"))
            as_ = safe_float(r.get("away_score"))
            same_div = team_meta[hm]["division"] == team_meta[aw]["division"]

            team_meta[hm]["games_played"] += 1
            team_meta[aw]["games_played"] += 1
            team_meta[hm]["pf_total"] += hs
            team_meta[hm]["pa_total"] += as_
            team_meta[aw]["pf_total"] += as_
            team_meta[aw]["pa_total"] += hs

            if hs > as_:
                team_meta[hm]["wins"] += 1
                team_meta[hm]["home_w"] += 1
                team_meta[hm]["game_outcomes"].append("G")
                team_meta[aw]["losses"] += 1
                team_meta[aw]["away_l"] += 1
                team_meta[aw]["game_outcomes"].append("P")
                if same_div:
                    team_meta[hm]["div_w"] += 1
                    team_meta[aw]["div_l"] += 1
            elif as_ > hs:
                team_meta[aw]["wins"] += 1
                team_meta[aw]["away_w"] += 1
                team_meta[aw]["game_outcomes"].append("G")
                team_meta[hm]["losses"] += 1
                team_meta[hm]["home_l"] += 1
                team_meta[hm]["game_outcomes"].append("P")
                if same_div:
                    team_meta[aw]["div_w"] += 1
                    team_meta[hm]["div_l"] += 1
            else:
                team_meta[hm]["ties"] += 1
                team_meta[hm]["home_t"] += 1
                team_meta[hm]["game_outcomes"].append("E")
                team_meta[aw]["ties"] += 1
                team_meta[aw]["away_t"] += 1
                team_meta[aw]["game_outcomes"].append("E")
                if same_div:
                    team_meta[hm]["div_t"] += 1
                    team_meta[aw]["div_t"] += 1

    clean_pbp = _filter_clean_scrimmage_pbp(pbp, season=season, as_of_week=as_of_week)
    p_cols = set(clean_pbp.columns)

    off_agg_map: dict[str, dict[str, Any]] = {}
    def_agg_map: dict[str, dict[str, Any]] = {}
    off_rz_map: dict[str, float] = {}
    def_rz_map: dict[str, float] = {}

    if not clean_pbp.is_empty():
        yg_e = (
            pl.col("yards_gained").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
            if "yards_gained" in p_cols
            else pl.lit(0.0)
        )
        db_e = (
            pl.col("qb_dropback").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
            if "qb_dropback" in p_cols
            else (pl.col("play_type") == "pass").cast(pl.Float64)
        )
        sk_e = (
            pl.col("sack").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
            if "sack" in p_cols
            else pl.lit(0.0)
        )
        dn_e = (
            pl.col("down").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
            if "down" in p_cols
            else pl.lit(1.0)
        )
        ytg_e = (
            pl.col("ydstogo").cast(pl.Float64, strict=False).fill_nan(10.0).fill_null(10.0)
            if "ydstogo" in p_cols
            else pl.lit(10.0)
        )
        fd_e = (
            (pl.col("first_down").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) > 0.5) | (yg_e >= ytg_e)
            if "first_down" in p_cols
            else (yg_e >= ytg_e)
        )
        yl_e = (
            pl.col("yardline_100").cast(pl.Float64, strict=False).fill_nan(50.0).fill_null(50.0)
            if "yardline_100" in p_cols
            else pl.lit(50.0)
        )
        td_e = (
            (
                (pl.col("pass_touchdown").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) > 0.5)
                if "pass_touchdown" in p_cols
                else pl.lit(False)
            )
            | (
                (pl.col("rush_touchdown").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) > 0.5)
                if "rush_touchdown" in p_cols
                else pl.lit(False)
            )
        )

        has_epa = "epa" in p_cols
        epa_e = (
            pl.col("epa").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
            if has_epa
            else ((yg_e - 5.35) * 0.14)
        )
        succ_e = (
            (epa_e > 0.0)
            if has_epa
            else (
                ((dn_e == 1.0) & (yg_e >= 0.45 * ytg_e))
                | ((dn_e == 2.0) & (yg_e >= 0.60 * ytg_e))
                | ((dn_e >= 3.0) & fd_e)
            )
        )

        unit_exprs = [
            pl.len().alias("plays"),
            yg_e.sum().alias("tot_yds"),
            pl.when(pl.col("play_type") == "pass").then(yg_e).otherwise(0.0).sum().alias("pass_yds"),
            pl.when(pl.col("play_type") == "run").then(yg_e).otherwise(0.0).sum().alias("rush_yds"),
            epa_e.mean().alias("epa_mean"),
            succ_e.cast(pl.Float64).mean().alias("succ_rate"),
            (dn_e == 3.0).cast(pl.Float64).sum().alias("d3_att"),
            ((dn_e == 3.0) & fd_e).cast(pl.Float64).sum().alias("d3_conv"),
            (db_e > 0.5).cast(pl.Float64).sum().alias("dbs"),
            (sk_e > 0.5).cast(pl.Float64).sum().alias("sacks"),
            (yl_e <= 20.0).cast(pl.Float64).sum().alias("rz_plays"),
            ((yl_e <= 20.0) & td_e).cast(pl.Float64).sum().alias("rz_tds"),
        ]

        for r in clean_pbp.group_by("posteam_norm").agg(unit_exprs).to_dicts():
            off_agg_map[str(r["posteam_norm"])] = r
        for r in clean_pbp.filter(pl.col("defteam_norm") != "").group_by("defteam_norm").agg(unit_exprs).to_dicts():
            def_agg_map[str(r["defteam_norm"])] = r

        if {"game_id", "drive"}.issubset(p_cols):
            rz_drives = (
                clean_pbp
                .with_columns([
                    (yl_e <= 20.0).alias("_is_rz"),
                    td_e.alias("_is_td"),
                ])
                .filter(pl.col("_is_rz"))
                .group_by(["game_id", "posteam_norm", "defteam_norm", "drive"])
                .agg(pl.col("_is_td").max().cast(pl.Float64).alias("drive_td"))
            )
            if not rz_drives.is_empty():
                for r in rz_drives.group_by("posteam_norm").agg(pl.col("drive_td").mean().alias("rz_pct")).to_dicts():
                    off_rz_map[str(r["posteam_norm"])] = safe_float(r["rz_pct"]) * 100.0
                for r in (
                    rz_drives.filter(pl.col("defteam_norm") != "")
                    .group_by("defteam_norm")
                    .agg(pl.col("drive_td").mean().alias("rz_pct"))
                    .to_dicts()
                ):
                    def_rz_map[str(r["defteam_norm"])] = safe_float(r["rz_pct"]) * 100.0

    rows_out: list[dict[str, Any]] = []
    for abbr, meta in team_meta.items():
        gp = int(meta["games_played"])
        gp_den = float(max(1, gp))
        w = int(meta["wins"])
        l_ = int(meta["losses"])
        t = int(meta["ties"])
        win_pct = (float(w) + 0.5 * float(t)) / gp_den if gp > 0 else 0.0

        div_gp = int(meta["div_w"]) + int(meta["div_l"]) + int(meta["div_t"])
        div_win_pct = (
            (float(meta["div_w"]) + 0.5 * float(meta["div_t"])) / float(max(1, div_gp))
            if div_gp > 0
            else 0.0
        )

        rec_str = f"{w}-{l_}" if t == 0 else f"{w}-{l_}-{t}"
        h_rec = f"{meta['home_w']}-{meta['home_l']}" + (f"-{meta['home_t']}" if meta["home_t"] > 0 else "")
        a_rec = f"{meta['away_w']}-{meta['away_l']}" + (f"-{meta['away_t']}" if meta["away_t"] > 0 else "")
        d_rec = f"{meta['div_w']}-{meta['div_l']}" + (f"-{meta['div_t']}" if meta["div_t"] > 0 else "")

        outcomes: list[str] = list(meta["game_outcomes"])
        last5 = outcomes[-5:]
        l5_w = sum(1 for x in last5 if x == "G")
        l5_l = sum(1 for x in last5 if x == "P")
        l5_t = sum(1 for x in last5 if x == "E")
        last5_str = f"{l5_w}-{l5_l}" + (f"-{l5_t}" if l5_t > 0 else "") if last5 else "0-0"

        if not outcomes:
            streak_str = "-"
        else:
            last_ch = outcomes[-1]
            cnt = 0
            for ch in reversed(outcomes):
                if ch == last_ch:
                    cnt += 1
                else:
                    break
            streak_str = f"{last_ch}{cnt}"

        oa = off_agg_map.get(abbr, {})
        da = def_agg_map.get(abbr, {})

        off_plays = max(1.0, safe_float(oa.get("plays")))
        def_plays = max(1.0, safe_float(da.get("plays")))

        # Si schedules no tenia marcadores pero PBP si tiene jugadas, estimar juegos por PBP
        pbp_gp_est = max(1.0, round(off_plays / 62.0)) if gp == 0 and safe_float(oa.get("plays")) > 0 else gp_den

        off_pts_pg = safe_float(meta["pf_total"]) / gp_den if gp > 0 else 0.0
        def_pts_pg = safe_float(meta["pa_total"]) / gp_den if gp > 0 else 0.0
        net_pts_pg = off_pts_pg - def_pts_pg

        off_yds_pg = safe_float(oa.get("tot_yds")) / pbp_gp_est
        off_pass_pg = safe_float(oa.get("pass_yds")) / pbp_gp_est
        off_rush_pg = safe_float(oa.get("rush_yds")) / pbp_gp_est
        off_ypp = safe_float(oa.get("tot_yds")) / off_plays
        off_epa = safe_float(oa.get("epa_mean"))
        off_succ = safe_float(oa.get("succ_rate")) * 100.0
        off_3d = safe_float(oa.get("d3_conv")) / max(1.0, safe_float(oa.get("d3_att"))) * 100.0
        off_sack = safe_float(oa.get("sacks")) / max(1.0, safe_float(oa.get("dbs"))) * 100.0
        off_rz = (
            off_rz_map[abbr]
            if abbr in off_rz_map
            else (safe_float(oa.get("rz_tds")) / max(1.0, safe_float(oa.get("rz_plays"))) * 100.0)
        )

        def_yds_pg = safe_float(da.get("tot_yds")) / pbp_gp_est
        def_pass_pg = safe_float(da.get("pass_yds")) / pbp_gp_est
        def_rush_pg = safe_float(da.get("rush_yds")) / pbp_gp_est
        def_ypp = safe_float(da.get("tot_yds")) / def_plays
        def_epa = safe_float(da.get("epa_mean"))
        def_succ = safe_float(da.get("succ_rate")) * 100.0
        def_3d = safe_float(da.get("d3_conv")) / max(1.0, safe_float(da.get("d3_att"))) * 100.0
        def_sack = safe_float(da.get("sacks")) / max(1.0, safe_float(da.get("dbs"))) * 100.0
        def_rz = (
            def_rz_map[abbr]
            if abbr in def_rz_map
            else (safe_float(da.get("rz_tds")) / max(1.0, safe_float(da.get("rz_plays"))) * 100.0)
        )

        rows_out.append({
            "team_abbr": abbr,
            "team_name": str(meta["team_name"]),
            "conference": str(meta["conference"]),
            "division": str(meta["division"]),
            "games_played": gp,
            "wins": w,
            "losses": l_,
            "ties": t,
            "win_pct": round(win_pct, 4),
            "div_win_pct": round(div_win_pct, 4),
            "record_str": rec_str,
            "home_record_str": h_rec,
            "away_record_str": a_rec,
            "div_record_str": d_rec,
            "last5_str": last5_str,
            "streak_str": streak_str,
            "off_pts_pg": round(off_pts_pg, 1),
            "def_pts_pg": round(def_pts_pg, 1),
            "net_pts_pg": round(net_pts_pg, 1),
            "off_yds_pg": round(off_yds_pg, 1),
            "off_pass_pg": round(off_pass_pg, 1),
            "off_rush_pg": round(off_rush_pg, 1),
            "off_ypp": round(off_ypp, 2),
            "off_epa": round(off_epa, 3),
            "off_succ_pct": round(off_succ, 1),
            "off_3d_pct": round(off_3d, 1),
            "off_rz_td_pct": round(off_rz, 1),
            "off_sack_pct": round(off_sack, 1),
            "def_yds_pg": round(def_yds_pg, 1),
            "def_pass_pg": round(def_pass_pg, 1),
            "def_rush_pg": round(def_rush_pg, 1),
            "def_ypp": round(def_ypp, 2),
            "def_epa": round(def_epa, 3),
            "def_succ_pct": round(def_succ, 1),
            "def_3d_pct": round(def_3d, 1),
            "def_rz_td_pct": round(def_rz, 1),
            "def_sack_pct": round(def_sack, 1),
        })

    # Clasificacion Divisional (1..4) y Semillas de Conferencia estilo Playoffs NFL (1..16)
    by_div: dict[str, list[dict[str, Any]]] = {}
    for r in rows_out:
        by_div.setdefault(str(r["division"]), []).append(r)

    for _div_name, d_list in by_div.items():
        d_sorted = sorted(
            d_list,
            key=lambda x: (float(x["win_pct"]), float(x["div_win_pct"]), float(x["net_pts_pg"])),
            reverse=True,
        )
        for idx, item in enumerate(d_sorted, start=1):
            item["div_rank"] = idx

    for conf_name in ("AFC", "NFC"):
        c_list = [r for r in rows_out if str(r["conference"]) == conf_name]
        div_winners = sorted(
            [r for r in c_list if int(r["div_rank"]) == 1],
            key=lambda x: (float(x["win_pct"]), float(x["net_pts_pg"])),
            reverse=True,
        )
        wildcards = sorted(
            [r for r in c_list if int(r["div_rank"]) > 1],
            key=lambda x: (float(x["win_pct"]), float(x["net_pts_pg"])),
            reverse=True,
        )
        for seed_idx, item in enumerate(div_winners + wildcards, start=1):
            item["conf_seed"] = seed_idx

    # Rankings NFL #1 a #32
    _assign_ordinal_ranks(rows_out, "net_pts_pg", "power_rank", higher_is_better=True)
    _assign_ordinal_ranks(rows_out, "off_pts_pg", "off_pts_rank", higher_is_better=True)
    _assign_ordinal_ranks(rows_out, "off_yds_pg", "off_yds_rank", higher_is_better=True)
    _assign_ordinal_ranks(rows_out, "off_pass_pg", "off_pass_rank", higher_is_better=True)
    _assign_ordinal_ranks(rows_out, "off_rush_pg", "off_rush_rank", higher_is_better=True)
    _assign_ordinal_ranks(rows_out, "off_ypp", "off_ypp_rank", higher_is_better=True)
    _assign_ordinal_ranks(rows_out, "off_epa", "off_epa_rank", higher_is_better=True)
    _assign_ordinal_ranks(rows_out, "off_3d_pct", "off_3d_rank", higher_is_better=True)
    _assign_ordinal_ranks(rows_out, "off_rz_td_pct", "off_rz_rank", higher_is_better=True)
    _assign_ordinal_ranks(rows_out, "off_sack_pct", "off_sack_rank", higher_is_better=False)

    _assign_ordinal_ranks(rows_out, "def_pts_pg", "def_pts_rank", higher_is_better=False)
    _assign_ordinal_ranks(rows_out, "def_yds_pg", "def_yds_rank", higher_is_better=False)
    _assign_ordinal_ranks(rows_out, "def_pass_pg", "def_pass_rank", higher_is_better=False)
    _assign_ordinal_ranks(rows_out, "def_rush_pg", "def_rush_rank", higher_is_better=False)
    _assign_ordinal_ranks(rows_out, "def_ypp", "def_ypp_rank", higher_is_better=False)
    _assign_ordinal_ranks(rows_out, "def_epa", "def_epa_rank", higher_is_better=False)
    _assign_ordinal_ranks(rows_out, "def_3d_pct", "def_3d_rank", higher_is_better=False)
    _assign_ordinal_ranks(rows_out, "def_rz_td_pct", "def_rz_rank", higher_is_better=False)
    _assign_ordinal_ranks(rows_out, "def_sack_pct", "def_sack_rank", higher_is_better=True)

    return pl.DataFrame(rows_out).sort(["power_rank", "team_abbr"])
"""


UI_CHARTS_V3C = """
from __future__ import annotations

from typing import Any
import numpy as np
from numpy.typing import NDArray
import plotly.graph_objects as go
import polars as pl

from contracts.regimes import ALL_REGIMES, ScoreRegime
from scenarios.aggregator import MatchupMacroSummary, attach_exclusive_scenario_bucket
from ui.visual_assets import TeamVisualIdentity, hex_to_rgba, resolve_distinct_pair_colors

SCENARIO_UI_NAMES: dict[ScoreRegime, str] = {
    ScoreRegime.BLOWOUT_WIN: "S1: Victoria Amplia (>=+9)",
    ScoreRegime.CLOSE_WIN: "S2: Victoria Cerrada (+1 a +8)",
    ScoreRegime.TIED: "S3: Empate Reg. / Tiempo Extra",
    ScoreRegime.CLOSE_LOSS: "S4: Derrota Cerrada (-1 a -8)",
    ScoreRegime.BLOWOUT_LOSS: "S5: Derrota Amplia (<=-9)",
}

SCENARIO_SHORT_AXIS: dict[ScoreRegime, str] = {
    ScoreRegime.BLOWOUT_WIN: "S1: Gan >=+9",
    ScoreRegime.CLOSE_WIN: "S2: Gan 1..8",
    ScoreRegime.TIED: "S3: Emp / OT",
    ScoreRegime.CLOSE_LOSS: "S4: Per 1..8",
    ScoreRegime.BLOWOUT_LOSS: "S5: Per <=-9",
}

# Paleta semantica vibrante de alto contraste sobre Modo Oscuro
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
    height: int,
    margin_top: int = 68,
    margin_right: int = 45,
) -> None:
    fig.update_layout(
        title={
            "text": f"<b>{title_text}</b>",
            "font": {"family": _FONT_FAMILY, "size": 18, "color": "#F8FAFC"},
            "x": 0.0,
            "xanchor": "left",
            "y": 0.96,
            "yanchor": "top",
        },
        font={"family": _FONT_FAMILY, "size": 14, "color": "#F1F5F9"},
        height=height,
        margin={"l": 16, "r": margin_right, "t": margin_top, "b": 34},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.35)",
    )
    fig.update_xaxes(
        gridcolor="rgba(148, 163, 184, 0.16)",
        zerolinecolor="rgba(148, 163, 184, 0.28)",
        tickfont={"size": 13, "color": "#E2E8F0"},
        title_font={"size": 14, "color": "#F1F5F9"},
    )
    fig.update_yaxes(
        gridcolor="rgba(148, 163, 184, 0.12)",
        zerolinecolor="rgba(148, 163, 184, 0.25)",
        tickfont={"size": 13, "color": "#F8FAFC"},
        title_font={"size": 14, "color": "#F1F5F9"},
    )


def build_scenario_probability_bar(
    macro: MatchupMacroSummary,
    home_vis: TeamVisualIdentity,
    away_vis: TeamVisualIdentity,
) -> Any:
    fig = go.Figure()
    y_labels = [f"<b>{away_vis.team_abbr}</b> (Visitante)", f"<b>{home_vis.team_abbr}</b> (Local)"]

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
                textfont={"size": 14, "color": "#0F172A"},
                textposition="inside",
                insidetextanchor="middle",
                hovertemplate="%{y}<br>" + SCENARIO_UI_NAMES[reg] + ": <b>%{x:.1f}%</b><extra></extra>",
            )
        )

    _apply_readable_dark_layout(
        fig,
        title_text="Probabilidad de Guion del Partido (5 Escenarios de Marcador)",
        height=265,
        margin_top=82,
        margin_right=20,
    )
    fig.update_layout(
        barmode="stack",
        xaxis={"title": "Probabilidad (%)", "range": [0, 100], "ticksuffix": "%"},
        yaxis={"title": ""},
        legend={
            "orientation": "h",
            "traceorder": "normal",
            "font": {"size": 13, "color": "#F1F5F9"},
            "yanchor": "bottom",
            "y": 1.03,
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

    for idx, r in enumerate(combined.to_dicts()):
        tm = str(r["team_abbr"])
        is_home = tm == home_vis.team_abbr
        bar_color = home_color if is_home else away_color
        label = f"<b>{r['full_name']}</b> ({tm} • {r['position']})"

        if has_exact_scrim_q:
            p10 = float(r["scrim_yds_p10"])
            p90 = float(r["scrim_yds_p90"])
        else:
            p10 = float(r["rec_yds_p10"]) + float(r["rush_yds_p10"])
            p90 = float(r["rec_yds_p90"]) + float(r["rush_yds_p90"])
        p50 = float(r["scrim_yds_p50"])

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
                    "size": 13,
                    "line": {"color": bar_color, "width": 3},
                },
                text=[f" <b>{p50:.0f}y</b>"],
                textfont={"size": 13, "color": "#F8FAFC"},
                textposition="middle right",
                showlegend=False,
                hovertemplate=(
                    f"<b>{r['full_name']} ({tm} - {r['position']})</b><br>"
                    f"Piso (P10): <b>{p10:.0f} yds</b><br>"
                    f"Mediana (P50): <b>{p50:.0f} yds</b><br>"
                    f"Techo (P90): <b>{p90:.0f} yds</b><br>"
                    f"Prob. 1+ TD: <b>{float(r['anytime_td_pct']):.1f}%</b><extra></extra>"
                ),
            )
        )

    _apply_readable_dark_layout(
        fig,
        title_text="Lideres en Yardas Totales: Banda P10-P90 y Mediana P50",
        height=max(370, 48 * combined.height + 95),
        margin_top=62,
        margin_right=55,
    )
    fig.update_layout(
        showlegend=False,
        xaxis={"title": "Yardas de Scrimmage (Recepcion + Acarreo)", "zeroline": True},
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
) -> Any:
    \"\"\"
    Reemplazo intuitivo del Violin/Boxplot: Barras Horizontales de Rango (P10 a P90) con Diamante
    en la Mediana (P50), colores semanticos vibrantes por escenario y etiquetas numericas grandes.
    \"\"\"
    p_df = attach_exclusive_scenario_bucket(ledger.filter(pl.col("gsis_id") == gsis_id)).with_columns(
        (pl.col("receiving_yards") + pl.col("rushing_yards")).alias("scrimmage_yards")
    )

    fig = go.Figure()
    max_x_seen = max(10.0, overall_p50 * 1.35)

    # Orden inverso en eje Y para que S1 (Victoria Amplia) aparezca arriba del todo
    for reg in reversed(ALL_REGIMES):
        sub = p_df.filter(pl.col("scenario_bucket") == reg.value)
        prob_pct = team_scen_probs.get(reg, 0.0) * 100.0
        y_lbl = f"<b>{SCENARIO_SHORT_AXIS[reg]}</b><br><span style='color:#94A3B8'>({prob_pct:.1f}% prob.)</span>"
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

        # Banda externa P10 - P90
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
        # Nucleo central P25 - P75 (50% mas probable)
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
        # Marcador Diamante P50 + etiquetas P10 y P90 limpias
        fig.add_trace(
            go.Scatter(
                x=[p50],
                y=[y_lbl],
                mode="markers+text",
                marker={
                    "symbol": "diamond",
                    "size": 15,
                    "color": "#FFFFFF",
                    "line": {"color": sc_color, "width": 3.2},
                },
                text=[f"<b>{p50:.1f}</b>" if p90 <= 15.0 else f"<b>{p50:.0f}</b>"],
                textposition="top center",
                textfont={"size": 14, "color": "#FFFFFF"},
                showlegend=False,
                hovertemplate=(
                    f"<b>{SCENARIO_UI_NAMES[reg]}</b> ({prob_pct:.1f}% prob.)<br>"
                    f"Piso (P10): <b>{p10:.1f}</b><br>"
                    f"Rango Central (P25-P75): <b>{p25:.1f} – {p75:.1f}</b><br>"
                    f"Mediana (P50): <b>{p50:.1f}</b> | Media: {mean_v:.1f}<br>"
                    f"Techo (P90): <b>{p90:.1f}</b><extra></extra>"
                ),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[p90],
                y=[y_lbl],
                mode="text",
                text=[f"  P90: {p90:.0f}" if p90 > 15.0 else f"  P90: {p90:.1f}"],
                textposition="middle right",
                textfont={"size": 12, "color": "#CBD5E1"},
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
        annotation_font={"size": 13, "color": "#38BDF8"},
    )

    _apply_readable_dark_layout(
        fig,
        title_text=f"Produccion por Escenario (P10 / Mediana P50 / P90) - {full_name}",
        height=435,
        margin_top=74,
        margin_right=70,
    )
    fig.update_layout(
        barmode="overlay",
        xaxis={"title": metric_label, "range": [0, max_x_seen * 1.18]},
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
    \"\"\"Barras verticales de los Ultimos 5 Juegos Reales comparadas contra la Mediana P50 y Banda P10-P90 de hoy.\"\"\"
    fig = go.Figure()

    if not recent_games:
        _apply_readable_dark_layout(
            fig,
            title_text=f"Ultimos 5 Juegos Reales - {full_name} (Sin registros previos)",
            height=435,
        )
        return fig

    x_labels = [str(g["short_x_label"]) for g in recent_games]
    y_vals = [float(g.get(metric_col, 0.0)) for g in recent_games]
    bar_colors = ["#10B981" if v >= proj_p50 else "#475569" for v in y_vals]
    border_colors = ["#34D399" if v >= proj_p50 else "#94A3B8" for v in y_vals]
    is_small_unit = max(max(y_vals, default=0.0), proj_p90) <= 15.0
    val_texts = [f"<b>{v:.1f}</b>" if is_small_unit else f"<b>{v:.0f}</b>" for v in y_vals]

    hover_texts = [
        (
            f"<b>{g['matchup_label']}</b> ({g['result_label']})<br>"
            f"{metric_label}: <b>{float(g.get(metric_col, 0.0)):.1f}</b><br>"
            f"% Snaps Ofensivos: <b>{g['snap_pct']}%</b>"
            if g.get("snap_pct") is not None
            else f"<b>{g['matchup_label']}</b> ({g['result_label']})<br>{metric_label}: <b>{float(g.get(metric_col, 0.0)):.1f}</b>"
        )
        for g in recent_games
    ]

    # Banda sombreada P10-P90 proyectada para hoy
    fig.add_hrect(
        y0=proj_p10,
        y1=proj_p90,
        fillcolor="rgba(56, 189, 248, 0.11)",
        line_width=0,
        annotation_text=f"Rango Hoy P10-P90 ({proj_p10:.0f}-{proj_p90:.0f})",
        annotation_position="bottom right",
        annotation_font={"size": 12, "color": "#7DD3FC"},
    )

    fig.add_trace(
        go.Bar(
            x=x_labels,
            y=y_vals,
            text=val_texts,
            textposition="outside",
            textfont={"size": 15, "color": "#F8FAFC"},
            marker={"color": bar_colors, "line": {"color": border_colors, "width": 2.2}},
            customdata=hover_texts,
            hovertemplate="%{customdata}<extra></extra>",
            showlegend=False,
        )
    )

    fig.add_hline(
        y=proj_p50,
        line_width=2.6,
        line_dash="dash",
        line_color="#38BDF8",
        annotation_text=f"<b>Proyeccion Hoy P50: {proj_p50:.1f}</b>",
        annotation_position="top left",
        annotation_font={"size": 13, "color": "#38BDF8"},
    )

    max_y = max(max(y_vals, default=1.0), proj_p90, 5.0) * 1.24
    _apply_readable_dark_layout(
        fig,
        title_text=f"Ultimos {len(recent_games)} Juegos Reales vs. Proyeccion Hoy ({metric_label})",
        height=435,
        margin_top=74,
        margin_right=28,
    )
    fig.update_layout(
        xaxis={"title": "Partidos Recientes (Verde = Supero P50 Proyectado Hoy)"},
        yaxis={"title": metric_label, "range": [0, max_y]},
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
    \"\"\"Mantiene compatibilidad hacia atras delegando a la nueva grafica de rangos P10-P50-P90.\"\"\"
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
            nbinsx=36,
            marker={"color": hex_to_rgba(c_a, 0.52), "line": {"color": c_a, "width": 1.6}},
        )
    )
    fig.add_trace(
        go.Histogram(
            x=samples_b.tolist(),
            name=f"{label_b} (P50: {p50_b:.1f})",
            histnorm="probability density",
            nbinsx=36,
            marker={"color": hex_to_rgba(c_b, 0.52), "line": {"color": c_b, "width": 1.6}},
        )
    )

    fig.add_vline(x=p50_a, line_width=2.8, line_dash="dash", line_color=c_a)
    fig.add_vline(x=p50_b, line_width=2.8, line_dash="dot", line_color=c_b)

    _apply_readable_dark_layout(
        fig,
        title_text=f"Comparativa Cara a Cara de Distribuciones - {metric_label}",
        height=440,
        margin_top=84,
        margin_right=25,
    )
    fig.update_layout(
        barmode="overlay",
        xaxis={"title": metric_label},
        yaxis={"title": "Densidad de Probabilidad"},
        legend={
            "orientation": "h",
            "font": {"size": 13, "color": "#F8FAFC"},
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
        },
    )
    return fig


def build_team_unit_strength_chart(
    away_row: dict[str, Any],
    home_row: dict[str, Any],
    away_vis: TeamVisualIdentity,
    home_vis: TeamVisualIdentity,
) -> Any:
    \"\"\"
    Compara el Nivel Ofensivo y Defensivo de ambos equipos en escala de Fuerza NFL (0 a 100, donde #1 NFL = 100).
    Imprime en cada barra el Rank exacto (#1..#32) y su promedio real para lectura inmediata.
    \"\"\"
    c_away, c_home = resolve_distinct_pair_colors(away_vis.accent_color, home_vis.accent_color)

    categories: list[tuple[str, str, str, str]] = [
        ("Defensa: Zona Roja (%TD)", "def_rz_rank", "def_rz_td_pct", "%"),
        ("Defensa: Contra Carrera", "def_rush_rank", "def_rush_pg", " yds"),
        ("Defensa: Contra Pase", "def_pass_rank", "def_pass_pg", " yds"),
        ("Defensa: Puntos Permitidos", "def_pts_rank", "def_pts_pg", " pts"),
        ("Ofensiva: Zona Roja (%TD)", "off_rz_rank", "off_rz_td_pct", "%"),
        ("Ofensiva: Ataque Terrestre", "off_rush_rank", "off_rush_pg", " yds"),
        ("Ofensiva: Ataque Aereo", "off_pass_rank", "off_pass_pg", " yds"),
        ("Ofensiva: Puntos Anotados", "off_pts_rank", "off_pts_pg", " pts"),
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
            name=f"{away_vis.team_abbr} (Visitante)",
            orientation="h",
            marker={"color": c_away, "line": {"color": "#FFFFFF", "width": 0.8}},
            text=txt_away,
            textposition="outside",
            textfont={"size": 13, "color": "#F8FAFC"},
            hovertemplate="<b>" + away_vis.team_name + "</b><br>%{y}: %{text}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=y_cats,
            x=x_home,
            name=f"{home_vis.team_abbr} (Local)",
            orientation="h",
            marker={"color": c_home, "line": {"color": "#FFFFFF", "width": 0.8}},
            text=txt_home,
            textposition="outside",
            textfont={"size": 13, "color": "#F8FAFC"},
            hovertemplate="<b>" + home_vis.team_name + "</b><br>%{y}: %{text}<extra></extra>",
        )
    )

    _apply_readable_dark_layout(
        fig,
        title_text="Comparativa de Nivel Ofensivo y Defensivo (Barra Mas Larga = Mejor Ranking NFL #1 a #32)",
        height=510,
        margin_top=84,
        margin_right=95,
    )
    fig.update_layout(
        barmode="group",
        xaxis={"title": "Indice de Dominio NFL (100 = #1 de la Liga)", "range": [0, 128]},
        yaxis={"title": ""},
        legend={
            "orientation": "h",
            "font": {"size": 14, "color": "#F8FAFC"},
            "yanchor": "bottom",
            "y": 1.02,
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
    \"\"\"Mapa Cuadrante de las 32 Franquicias NFL: Ofensiva (PF/J) vs Defensiva (PC/J invertido = arriba es mejor).\"\"\"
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
                name="Resto NFL",
                text=[str(r["team_abbr"]) for r in others],
                textposition="top center",
                textfont={"size": 11, "color": "#94A3B8"},
                marker={"size": 10, "color": "#475569", "line": {"color": "#94A3B8", "width": 1}},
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
                name=f"{focus_abbr} ({fr['record_str']} • #{fr['power_rank']} NFL)",
                text=[f"<b>{focus_abbr}</b>"],
                textposition="top center",
                textfont={"size": 15, "color": "#FFFFFF"},
                marker={
                    "symbol": "star",
                    "size": 22,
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
        title_text="Mapa Cuadrante NFL (32 Equipos: Derecha = Mejor Ofensiva | Arriba = Mejor Defensiva)",
        height=460,
        margin_top=84,
        margin_right=30,
    )
    fig.update_layout(
        xaxis={"title": "Puntos Anotados por Juego (Ofensiva ->)"},
        yaxis={"title": "Puntos Permitidos por Juego (<- Mejor Defensa Arriba)", "autorange": "reversed"},
        legend={
            "orientation": "h",
            "font": {"size": 13, "color": "#F8FAFC"},
            "yanchor": "bottom",
            "y": 1.02,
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
            name="% Proyectado por Modelo",
            marker_color="#38BDF8",
            text=[f"<b>{v:.1f}%</b>" for v in y_pred],
            textfont={"size": 13, "color": "#F8FAFC"},
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            x=x_names,
            y=y_obs,
            name="% Observado Real NFL",
            marker_color="#10B981",
            text=[f"<b>{v:.1f}%</b>" for v in y_obs],
            textfont={"size": 13, "color": "#F8FAFC"},
            textposition="outside",
        )
    )
    _apply_readable_dark_layout(
        fig,
        title_text="Confiabilidad Fuera de Muestra de los 5 Escenarios (% Proyectado vs % Real)",
        height=390,
        margin_top=80,
    )
    fig.update_layout(
        barmode="group",
        yaxis={"title": "Frecuencia (%)", "ticksuffix": "%", "range": [0, max(y_pred + y_obs + [30.0]) * 1.22]},
        legend={
            "orientation": "h",
            "font": {"size": 13, "color": "#F8FAFC"},
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
        },
    )
    return fig
"""


APP_DASHBOARD_V3C = """
# Archivo: app_dashboard.py
\"\"\"
Interfaz Grafica Analitica v3C (Solo Lectura sobre Capas 0 a 5) - NFL Scenario Engine.
Incluye:
- Pestana 3 renovada: Grafica de Rangos P10-P50-P90 por Escenario (reemplaza Boxplot/Violin) + Ultimos 5 Juegos Reales.
- Nueva Pestana 5: Estadisticas Generales por Equipo, Rankings Ofensivos/Defensivos (#1 a #32) y Clasificaciones NFL.
- Tipografia ampliada, paleta de alto contraste y selectores con estado persistente y cache instantanea.
Ejecutar con: python -m streamlit run app_dashboard.py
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
            f"<div style='background: linear-gradient(135deg, {away_vis.primary_color}55, #0F172A77); "
            f"border-left: 6px solid {away_vis.accent_color}; padding: 15px; border-radius: 10px; text-align: center;'>"
            f"<img src='{away_vis.logo_url}' width='78' style='margin-bottom:6px;'/><br/>"
            f"<span style='font-size:1.30rem; font-weight:800; color:#F8FAFC;'>{away_vis.team_name}</span><br/>"
            f"{aw_rec_badge}"
            f"<span style='font-size:2.25rem; font-weight:900; color:{away_vis.accent_color};'>{macro.away_mean_pts:.1f} pts</span><br/>"
            f"<span style='font-size:1.0rem; color:#F1F5F9;'>Prob. Victoria: <b>{macro.away_win_prob * 100:.1f}%</b></span>"
            f"</div>",
            unsafe_allow_html=True,
        )

    with col_mid:
        st.markdown(
            f"<div style='padding: 14px; border-radius: 10px; text-align: center; border: 1px solid #47556988; background:#0F172A44;'>"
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
            f"<div style='background: linear-gradient(225deg, {home_vis.primary_color}55, #0F172A77); "
            f"border-right: 6px solid {home_vis.accent_color}; padding: 15px; border-radius: 10px; text-align: center;'>"
            f"<img src='{home_vis.logo_url}' width='78' style='margin-bottom:6px;'/><br/>"
            f"<span style='font-size:1.30rem; font-weight:800; color:#F8FAFC;'>{home_vis.team_name}</span><br/>"
            f"{hm_rec_badge}"
            f"<span style='font-size:2.25rem; font-weight:900; color:{home_vis.accent_color};'>{macro.home_mean_pts:.1f} pts</span><br/>"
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
                f"<div style='display:flex; justify-content:space-around; text-align:center;'>"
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
        st.plotly_chart(build_backtest_reliability_chart(rep), use_container_width=True)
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


def main() -> None:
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
        st.plotly_chart(build_scenario_probability_bar(macro, home_vis, away_vis), use_container_width=True)
        c_left, c_right = st.columns([6.2, 3.8])
        with c_left:
            st.plotly_chart(
                build_team_volume_comparison_chart(overall_df, home_vis, away_vis, top_n_per_team=5),
                use_container_width=True,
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
"""


TEST_ITER3C_PY = """
from __future__ import annotations

import polars as pl

from ui.team_player_history import (
    compute_league_team_profiles,
    extract_player_last_n_games,
)
from ui.visual_assets import (
    build_team_visual_catalog,
    perceptual_color_distance,
    relative_luminance,
    resolve_distinct_pair_colors,
)


def test_player_last5_and_team_rankings_respect_strict_point_in_time() -> None:
    # Semanas 11..15 ya jugadas + Semana 16 futura (con marcador para simular backtest sin fuga!)
    sched_rows: list[dict[str, object]] = []
    pbp_rows: list[dict[str, object]] = []
    pid = 1
    for wk in range(10, 17):
        hs = 17 if wk < 16 else 45
        as_ = 27 if wk < 16 else 3
        gid = f"2026_{wk:02d}_HOU_PHI"
        sched_rows.append({
            "game_id": gid,
            "season": 2026,
            "week": wk,
            "home_team": "PHI",
            "away_team": "HOU",
            "home_score": hs,
            "away_score": as_,
        })
        for tm, opp, rb_id, yds in [("HOU", "PHI", "00-MARKS", 18.0), ("PHI", "HOU", "00-SAQUON", 9.0)]:
            for i in range(6):
                pbp_rows.append({
                    "game_id": gid,
                    "play_id": pid,
                    "drive": 1,
                    "down": 1,
                    "ydstogo": 10,
                    "season": 2026,
                    "week": wk,
                    "posteam": tm,
                    "defteam": opp,
                    "play_type": "run",
                    "qb_dropback": 0,
                    "sack": 0,
                    "qb_scramble": 0,
                    "qb_kneel": 0,
                    "qb_spike": 0,
                    "two_point_attempt": 0,
                    "complete_pass": 0,
                    "yards_gained": yds if wk < 16 else 99.0,
                    "rushing_yards": yds if wk < 16 else 99.0,
                    "pass_touchdown": 0,
                    "rush_touchdown": 1 if i == 0 else 0,
                    "yardline_100": 15 if i == 0 else 55,
                    "passer_player_id": None,
                    "receiver_player_id": None,
                    "rusher_player_id": rb_id,
                })
                pid += 1

    schedules = pl.DataFrame(sched_rows)
    pbp = pl.DataFrame(pbp_rows, infer_schema_length=None)

    # Corte Point-in-Time en Semana 15: NO debe incluir Semana 16 y debe devolver exactamente las Semanas 11..15
    last5 = extract_player_last_n_games(
        pbp=pbp,
        schedules=schedules,
        snaps=None,
        gsis_id="00-MARKS",
        team_abbr="HOU",
        season=2026,
        as_of_week=15,
        limit=5,
    )
    assert len(last5) == 5
    assert [int(g["week"]) for g in last5] == [11, 12, 13, 14, 15]
    assert all(float(g["scrimmage_yards"]) == 108.0 for g in last5)

    league_df = compute_league_team_profiles(pbp=pbp, schedules=schedules, season=2026, as_of_week=15)
    assert league_df.height == 32

    hou_row = league_df.filter(pl.col("team_abbr") == "HOU").to_dicts()[0]
    phi_row = league_df.filter(pl.col("team_abbr") == "PHI").to_dicts()[0]

    # En Semanas 10..15 (6 juegos), HOU gano los 6 (27-17); Semana 16 (45-3 PHI) queda bloqueada por Point-in-Time
    assert hou_row["record_str"] == "6-0"
    assert hou_row["streak_str"] == "G6"
    assert hou_row["last5_str"] == "5-0"
    assert int(hou_row["off_pts_rank"]) == 1
    assert int(hou_row["power_rank"]) < int(phi_row["power_rank"])


def test_elevated_dark_contrast_and_distinct_pair_colors() -> None:
    cat = build_team_visual_catalog()
    for vis in cat.values():
        assert relative_luminance(vis.accent_color) >= 0.17

    c1, c2 = resolve_distinct_pair_colors("#E31837", "#D50A0A")
    assert perceptual_color_distance(c1, c2) >= 150.0
"""


FILES_TO_WRITE: dict[str, str] = {
    "src/ui/visual_assets.py": UI_VISUAL_ASSETS_V3C,
    "src/ui/team_player_history.py": TEAM_PLAYER_HISTORY_PY,
    "src/ui/charts.py": UI_CHARTS_V3C,
    "app_dashboard.py": APP_DASHBOARD_V3C,
    "tests/test_iter3c_team_and_history.py": TEST_ITER3C_PY,
}


def main() -> None:
    root = detect_project_root()
    for rel_path, content in FILES_TO_WRITE.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        clean_text = textwrap.dedent(content).lstrip("\n")
        target.write_text(clean_text, encoding="utf-8")
        print(f"  [ACTUALIZADO] {target.relative_to(root)}")

    print(
        f"\n[EXITO] Iteracion 3C instalada correctamente (src/contracts/ y motor intactos) en: {root}"
    )


if __name__ == "__main__":
    main()