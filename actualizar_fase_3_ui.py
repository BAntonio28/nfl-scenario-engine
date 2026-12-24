# Archivo: actualizar_fase_3_ui.py
"""
Instalador automatico de la Fase 3 — Interfaz Grafica Analitica (Streamlit + Plotly + Fotos y Logos NFL):
Mantiene 100% intactos los contratos en src/contracts/ y los modelos matematicos, agregando:
1) pyproject.toml: registra streamlit y plotly en las dependencias del proyecto.
2) src/ingestion/canonical_store.py: incorpora descarga canonica de teams.parquet (logos y colores NFL).
3) src/ui/visual_assets.py: resolutor de escudos, colores hexadecimales, fotografias y respaldos SVG.
4) src/ui/charts.py: graficas interactivas en Plotly por escenario y comparativas Cara a Cara.
5) app_dashboard.py: aplicacion visual completa conectada a las Capas 0-5 (preseleccionada en Semana 16).
6) tests/test_ui_assets.py: pruebas unitarias de identidad visual y respaldos SVG.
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


CANONICAL_STORE_V3 = """
from __future__ import annotations

import os
from pathlib import Path
import polars as pl


def sync_canonical_store(
    seasons: list[int],
    base_data_dir: Path = Path("data"),
) -> dict[str, Path]:
    cache_dir = base_data_dir / "raw_cache"
    canonical_dir = base_data_dir / "canonical"
    cache_dir.mkdir(parents=True, exist_ok=True)
    canonical_dir.mkdir(parents=True, exist_ok=True)

    os.environ["NFLREADPY_CACHE"] = "filesystem"
    os.environ["NFLREADPY_CACHE_DIR"] = str(cache_dir.resolve())

    import nflreadpy as nfl

    pbp = nfl.load_pbp(seasons=seasons)
    schedules = nfl.load_schedules(seasons=seasons)
    rosters_weekly = nfl.load_rosters_weekly(seasons=seasons)
    snap_counts_raw = nfl.load_snap_counts(seasons=seasons)
    players = nfl.load_players()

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

    snap_counts = snap_counts_raw.join(
        pfr_bridge,
        left_on="pfr_player_id",
        right_on="pfr_id",
        how="left",
    )

    paths: dict[str, Path] = {
        "pbp": canonical_dir / "pbp.parquet",
        "schedules": canonical_dir / "schedules.parquet",
        "rosters_weekly": canonical_dir / "rosters_weekly.parquet",
        "snap_counts": canonical_dir / "snap_counts.parquet",
        "players": canonical_dir / "players.parquet",
    }

    pbp.write_parquet(paths["pbp"])
    schedules.write_parquet(paths["schedules"])
    rosters_weekly.write_parquet(paths["rosters_weekly"])
    snap_counts.write_parquet(paths["snap_counts"])
    players.write_parquet(paths["players"])

    try:
        teams = nfl.load_teams()
        teams_path = canonical_dir / "teams.parquet"
        teams.write_parquet(teams_path)
        paths["teams"] = teams_path
    except Exception:
        pass

    try:
        injuries = nfl.load_injuries(seasons=seasons)
        inj_path = canonical_dir / "injuries.parquet"
        injuries.write_parquet(inj_path)
        paths["injuries"] = inj_path
    except Exception:
        pass

    return paths
"""


UI_VISUAL_ASSETS_PY = """
from __future__ import annotations

from dataclasses import dataclass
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
    logo_url: str
    wordmark_url: str
    conference: str
    division: str


DEFAULT_NFL_TEAMS: dict[str, tuple[str, str, str, str, str]] = {
    "ARI": ("Arizona Cardinals", "#97233F", "#000000", "NFC", "NFC West"),
    "ATL": ("Atlanta Falcons", "#A71930", "#000000", "NFC", "NFC South"),
    "BAL": ("Baltimore Ravens", "#241773", "#9E7C0C", "AFC", "AFC North"),
    "BUF": ("Buffalo Bills", "#00338D", "#C60C30", "AFC", "AFC East"),
    "CAR": ("Carolina Panthers", "#0085CA", "#101820", "NFC", "NFC South"),
    "CHI": ("Chicago Bears", "#0B162A", "#C83803", "NFC", "NFC North"),
    "CIN": ("Cincinnati Bengals", "#FB4F14", "#000000", "AFC", "AFC North"),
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
    "NYJ": ("New York Jets", "#125740", "#000000", "AFC", "AFC East"),
    "PHI": ("Philadelphia Eagles", "#004C54", "#A5ACAF", "NFC", "NFC East"),
    "PIT": ("Pittsburgh Steelers", "#FFB612", "#101820", "AFC", "AFC North"),
    "SEA": ("Seattle Seahawks", "#002244", "#69BE28", "NFC", "NFC West"),
    "SF": ("San Francisco 49ers", "#AA0000", "#B3995D", "NFC", "NFC West"),
    "TB": ("Tampa Bay Buccaneers", "#D50A0A", "#34302B", "NFC", "NFC South"),
    "TEN": ("Tennessee Titans", "#0C2340", "#4B92DB", "AFC", "AFC South"),
    "WAS": ("Washington Commanders", "#5A1414", "#FFB612", "NFC", "NFC East"),
}

ESPN_SLUG_MAP: dict[str, str] = {
    "LA": "lar",
    "WAS": "wsh",
}

_HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


def sanitize_hex_color(raw_color: str | None, fallback: str = "#1E293B") -> str:
    if not raw_color:
        return fallback
    clean = raw_color.strip()
    if not clean.startswith("#"):
        clean = f"#{clean}"
    return clean.upper() if _HEX_RE.match(clean) else fallback


def hex_to_rgba(hex_color: str, alpha: float = 0.25) -> str:
    c = sanitize_hex_color(hex_color).lstrip("#")
    r = int(c[0:2], 16)
    g = int(c[2:4], 16)
    b = int(c[4:6], 16)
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

    bg = sanitize_hex_color(bg_hex)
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
    bg = sanitize_hex_color(bg_hex)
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
        accent_hex=team_identity.secondary_color,
    )
"""


UI_CHARTS_PY = """
from __future__ import annotations

from typing import Any
import numpy as np
from numpy.typing import NDArray
import plotly.graph_objects as go
import polars as pl

from contracts.regimes import ALL_REGIMES, ScoreRegime
from scenarios.aggregator import MatchupMacroSummary, attach_exclusive_scenario_bucket
from ui.visual_assets import TeamVisualIdentity, hex_to_rgba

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

SCENARIO_PALETTE: dict[ScoreRegime, str] = {
    ScoreRegime.BLOWOUT_WIN: "#15803D",
    ScoreRegime.CLOSE_WIN: "#4ADE80",
    ScoreRegime.TIED: "#94A3B8",
    ScoreRegime.CLOSE_LOSS: "#FB923C",
    ScoreRegime.BLOWOUT_LOSS: "#DC2626",
}


def build_scenario_probability_bar(
    macro: MatchupMacroSummary,
    home_vis: TeamVisualIdentity,
    away_vis: TeamVisualIdentity,
) -> Any:
    fig = go.Figure()
    y_labels = [f"{away_vis.team_abbr} (Visitante)", f"{home_vis.team_abbr} (Local)"]

    for reg in ALL_REGIMES:
        p_away = macro.away_scenario_probs.get(reg, 0.0) * 100.0
        p_home = macro.home_scenario_probs.get(reg, 0.0) * 100.0
        vals = [p_away, p_home]
        txt = [f"{v:.1f}%" if v >= 5.0 else "" for v in vals]
        fig.add_trace(
            go.Bar(
                y=y_labels,
                x=vals,
                name=SCENARIO_UI_NAMES[reg],
                orientation="h",
                marker={"color": SCENARIO_PALETTE[reg]},
                text=txt,
                textposition="inside",
                insidetextanchor="middle",
                hovertemplate="%{y}<br>" + SCENARIO_UI_NAMES[reg] + ": <b>%{x:.1f}%</b><extra></extra>",
            )
        )

    fig.update_layout(
        barmode="stack",
        height=230,
        margin={"l": 10, "r": 10, "t": 35, "b": 15},
        xaxis={"title": "Probabilidad (%)", "range": [0, 100], "ticksuffix": "%"},
        yaxis={"title": ""},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.04, "xanchor": "left", "x": 0.0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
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

    for r in combined.to_dicts():
        tm = str(r["team_abbr"])
        vis = home_vis if tm == home_vis.team_abbr else away_vis
        label = f"{r['full_name']} ({tm} - {r['position']})"
        p10 = float(r["rec_yds_p10"]) + float(r["rush_yds_p10"])
        p50 = float(r["scrim_yds_p50"])
        p90 = float(r["rec_yds_p90"]) + float(r["rush_yds_p90"])

        fig.add_trace(
            go.Scatter(
                x=[p10, p90],
                y=[label, label],
                mode="lines",
                line={"color": vis.primary_color, "width": 7},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[p50],
                y=[label],
                mode="markers+text",
                marker={
                    "color": "#FFFFFF",
                    "size": 12,
                    "line": {"color": vis.primary_color, "width": 3},
                },
                text=[f" {p50:.0f}y"],
                textposition="middle right",
                showlegend=False,
                hovertemplate=(
                    f"<b>{label}</b><br>"
                    f"Piso (P10): {p10:.0f} yds<br>"
                    f"Mediana (P50): <b>{p50:.0f} yds</b><br>"
                    f"Techo (P90): {p90:.0f} yds<br>"
                    f"Prob. 1+ TD: {float(r['anytime_td_pct']):.1f}%<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title="Rango Proyectado de Yardas Totales (Piso P10 — Mediana P50 — Techo P90)",
        height=max(320, 44 * combined.height + 80),
        margin={"l": 10, "r": 35, "t": 45, "b": 25},
        xaxis={"title": "Yardas Totales (Recepcion + Acarreo)", "zeroline": True},
        yaxis={"title": ""},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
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
    p_df = attach_exclusive_scenario_bucket(ledger.filter(pl.col("gsis_id") == gsis_id)).with_columns(
        (pl.col("receiving_yards") + pl.col("rushing_yards")).alias("scrimmage_yards")
    )

    fig = go.Figure()
    fill_rgba = hex_to_rgba(team_vis.primary_color, 0.32)

    for reg in ALL_REGIMES:
        sub = p_df.filter(pl.col("scenario_bucket") == reg.value)
        prob_pct = team_scen_probs.get(reg, 0.0) * 100.0
        x_lbl = f"{SCENARIO_SHORT_AXIS[reg]}<br>({prob_pct:.1f}%)"
        if sub.is_empty():
            continue
        vals = sub[metric_col].to_numpy().astype(np.float64)
        if vals.shape[0] > 1_200:
            vals = vals[:1_200]

        fig.add_trace(
            go.Violin(
                x=[x_lbl] * int(vals.shape[0]),
                y=vals.tolist(),
                name=SCENARIO_SHORT_AXIS[reg],
                box_visible=True,
                meanline_visible=True,
                points=False,
                line_color=team_vis.primary_color,
                fillcolor=fill_rgba,
                showlegend=False,
            )
        )

    fig.update_layout(
        title=f"Distribucion Condicional por Escenario — {full_name} ({metric_label})",
        height=430,
        margin={"l": 15, "r": 15, "t": 50, "b": 25},
        xaxis={"title": "Escenario del Partido (% Probabilidad de Ocurrencia)"},
        yaxis={"title": metric_label},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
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
    c_a = color_a
    c_b = "#F59E0B" if color_b.upper() == color_a.upper() else color_b

    p50_a = float(np.quantile(samples_a, 0.50)) if samples_a.shape[0] > 0 else 0.0
    p50_b = float(np.quantile(samples_b, 0.50)) if samples_b.shape[0] > 0 else 0.0

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=samples_a.tolist(),
            name=f"{label_a} (Mediana: {p50_a:.1f})",
            histnorm="probability density",
            nbinsx=40,
            marker_color=c_a,
            opacity=0.55,
        )
    )
    fig.add_trace(
        go.Histogram(
            x=samples_b.tolist(),
            name=f"{label_b} (Mediana: {p50_b:.1f})",
            histnorm="probability density",
            nbinsx=40,
            marker_color=c_b,
            opacity=0.55,
        )
    )

    fig.add_vline(x=p50_a, line_width=2.5, line_dash="dash", line_color=c_a)
    fig.add_vline(x=p50_b, line_width=2.5, line_dash="dot", line_color=c_b)

    fig.update_layout(
        barmode="overlay",
        title=f"Comparativa de Distribuciones Completas — {metric_label}",
        height=410,
        margin={"l": 15, "r": 15, "t": 50, "b": 25},
        xaxis={"title": metric_label},
        yaxis={"title": "Densidad de Probabilidad"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig
"""


APP_DASHBOARD_PY = """
# Archivo: app_dashboard.py
\"\"\"
Interfaz Grafica Analitica (Solo Lectura sobre Capas 0 a 5) — NFL Scenario Engine.
Ejecutar con: python -m streamlit run app_dashboard.py
\"\"\"
from __future__ import annotations

import sys
from pathlib import Path as _Path

_SRC = str(_Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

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
from models.lgbm_models import ROSTER_SLIM_COLS, SNAP_SLIM_COLS, WeeklyModelContext, build_weekly_model_context
from scenarios.aggregator import (
    summarize_matchup_macro,
    summarize_players_by_scenario,
    summarize_players_overall,
)
from simulator.monte_carlo import SimulationOutput, run_monte_carlo_simulation
from ui.charts import (
    SCENARIO_SHORT_AXIS,
    build_head_to_head_distribution_chart,
    build_player_scenario_violin,
    build_scenario_probability_bar,
    build_team_volume_comparison_chart,
)
from ui.visual_assets import (
    TeamVisualIdentity,
    build_player_headshot_lookup,
    build_team_visual_catalog,
    resolve_player_photo,
)

st.set_page_config(
    page_title="NFL Scenario Engine — Proyecciones Monte Carlo",
    page_icon="🏈",
    layout="wide",
)


@st.cache_data(show_spinner="Cargando almacen canonico Parquet en memoria...")
def load_canonical_tables(refresh_token: int) -> dict[str, pl.DataFrame]:
    _ = refresh_token
    c_dir = Path("data") / "canonical"
    req = ["pbp.parquet", "schedules.parquet", "rosters_weekly.parquet", "snap_counts.parquet", "players.parquet"]
    if not all((c_dir / f).exists() for f in req):
        sync_canonical_store(seasons=[2025, 2026], base_data_dir=Path("data"))

    pbp_raw = pl.read_parquet(c_dir / "pbp.parquet")
    avail_pbp = [c for c in PBP_CANONICAL_COLUMNS if c in pbp_raw.columns]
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

    return {
        "pbp": pbp,
        "schedules": schedules,
        "rosters": rosters,
        "snaps": snaps,
        "players": players,
        "teams": teams,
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


def _run_simulation_pipeline(
    tables: dict[str, pl.DataFrame],
    weekly_ctx: WeeklyModelContext,
    game_id: str,
    as_of_s: int,
    as_of_w: int,
    overrides: dict[str, AvailabilityOverride],
    n_sims: int,
) -> tuple[GameParameterBundle, SimulationOutput]:
    bundle = build_game_parameter_bundle(
        pbp=weekly_ctx.pbp_ready,
        schedules=tables["schedules"],
        rosters_weekly=tables["rosters"],
        snap_counts=tables["snaps"],
        game_id=game_id,
        as_of_season=as_of_s,
        as_of_week=as_of_w,
        overrides=overrides,
        weekly_ctx=weekly_ctx,
        use_pregame_lineup=True,
    )
    sim_out = run_monte_carlo_simulation(bundle, n_sims=n_sims, seed=2026)
    return bundle, sim_out


def _render_matchup_header(
    bundle: GameParameterBundle,
    sim_out: SimulationOutput,
    away_vis: TeamVisualIdentity,
    home_vis: TeamVisualIdentity,
    sched_row: dict[str, Any],
) -> None:
    macro = summarize_matchup_macro(sim_out, home_team=home_vis.team_abbr, away_team=away_vis.team_abbr)
    ctx = bundle.context
    weather_txt = (
        "Estadio Techado / Domo (70 °F)"
        if ctx.is_dome
        else f"Exterior | Viento: {ctx.wind_mph:.0f} mph | Temp: {ctx.temp_f:.0f} °F"
    )
    fav_txt = (
        f"{home_vis.team_abbr} -{abs(ctx.nflverse_spread_line):.1f}"
        if ctx.nflverse_spread_line >= 0
        else f"{away_vis.team_abbr} -{abs(ctx.nflverse_spread_line):.1f}"
    )

    col_a, col_mid, col_h = st.columns([3, 4, 3])
    with col_a:
        st.markdown(
            f"<div style='background: linear-gradient(135deg, {away_vis.primary_color}22, #0F172A11); "
            f"border-left: 6px solid {away_vis.primary_color}; padding: 14px; border-radius: 10px; text-align: center;'>"
            f"<img src='{away_vis.logo_url}' width='78' style='margin-bottom:6px;'/><br/>"
            f"<span style='font-size:1.25rem; font-weight:800;'>{away_vis.team_name}</span><br/>"
            f"<span style='font-size:2.0rem; font-weight:900; color:{away_vis.primary_color};'>{macro.away_mean_pts:.1f} pts</span><br/>"
            f"<span style='font-size:0.95rem;'>Prob. Victoria: <b>{macro.away_win_prob * 100:.1f}%</b></span>"
            f"</div>",
            unsafe_allow_html=True,
        )

    with col_mid:
        st.markdown(
            f"<div style='padding: 12px; border-radius: 10px; text-align: center; border: 1px solid #33415544;'>"
            f"<span style='font-size:0.85rem; text-transform:uppercase; letter-spacing:1px;'>"
            f"Temporada {ctx.season} • Semana {ctx.week} • Corte Point-in-Time: Sem {ctx.as_of_week}</span><br/>"
            f"<span style='font-size:1.55rem; font-weight:800;'>{away_vis.team_abbr} @ {home_vis.team_abbr}</span><br/>"
            f"<span style='font-size:0.92rem;'>Favorito Linea: <b>{fav_txt}</b> | Total: <b>{ctx.market_total_line:.1f}</b></span><br/>"
            f"<span style='font-size:0.88rem;'>{weather_txt}</span><br/>"
            f"<span style='font-size:0.88rem;'>Simulaciones: <b>{macro.n_sims:,}</b> | Tiempo Extra (OT): <b>{macro.overtime_prob * 100:.1f}%</b></span>"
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
            f"<div style='background: linear-gradient(225deg, {home_vis.primary_color}22, #0F172A11); "
            f"border-right: 6px solid {home_vis.primary_color}; padding: 14px; border-radius: 10px; text-align: center;'>"
            f"<img src='{home_vis.logo_url}' width='78' style='margin-bottom:6px;'/><br/>"
            f"<span style='font-size:1.25rem; font-weight:800;'>{home_vis.team_name}</span><br/>"
            f"<span style='font-size:2.0rem; font-weight:900; color:{home_vis.primary_color};'>{macro.home_mean_pts:.1f} pts</span><br/>"
            f"<span style='font-size:0.95rem;'>Prob. Victoria: <b>{macro.home_win_prob * 100:.1f}%</b></span>"
            f"</div>",
            unsafe_allow_html=True,
        )


def main() -> None:
    if "refresh_token" not in st.session_state:
        st.session_state["refresh_token"] = 0

    tables = load_canonical_tables(int(st.session_state["refresh_token"]))
    team_catalog = build_team_visual_catalog(tables["teams"])
    headshot_lookup = build_player_headshot_lookup(tables["players"], tables["rosters"])

    schedules = tables["schedules"]
    pbp = tables["pbp"]

    with st.sidebar:
        st.markdown("## 🏈 Panel de Control NFL")
        if st.button("🔄 Actualizar datos desde nflverse", use_container_width=True):
            with st.spinner("Sincronizando tablas Parquet y logos desde nflverse..."):
                sync_canonical_store(seasons=[2025, 2026], base_data_dir=Path("data"))
                st.session_state["refresh_token"] = int(st.session_state["refresh_token"]) + 1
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
            tag = "FINAL" if r.get("home_score") is not None else "PEND"
            return f"{aw} @ {hm} (Spread Loc {sp:+.1f}) [{tag}]"

        sel_game_id = st.selectbox("Partido", game_options, format_func=_fmt_game)
        n_sims = st.select_slider("Simulaciones Monte Carlo", options=[2_000, 5_000, 10_000], value=5_000)

        as_of_s = sel_season
        max_pbp_w = int(
            pbp.filter(pl.col("season") == sel_season).select(pl.col("week").max().alias("m")).to_dicts()[0]["m"]
        )
        as_of_w = min(sel_week - 1, max_pbp_w)
        st.caption(f"🔒 Candado Point-in-Time activo: entrena solo hasta **Temporada {as_of_s}, Semana {as_of_w}**.")

        weekly_ctx = get_cached_weekly_context(as_of_s, as_of_w, int(st.session_state["refresh_token"]))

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
        roster_preview = [
            p for p in (list(base_bundle_preview.away.players) + list(base_bundle_preview.home.players))
            if p.override.is_active
        ]
        label_to_id = {
            f"{p.full_name} ({base_bundle_preview.away.team_abbr if p in base_bundle_preview.away.players else base_bundle_preview.home.team_abbr} - {p.position})": p.gsis_id
            for p in roster_preview
        }
        player_labels = list(label_to_id.keys())

        st.markdown("---")
        st.markdown("### 🩺 Simulador de Bajas y Playoffs")
        out_selected = st.multiselect("Marcar Jugadores BAJA (OUT)", options=player_labels)
        rest_q2_selected = st.multiselect(
            "Descanso Playoffs tras 2do Cuarto (Q2)",
            options=[x for x in player_labels if x not in out_selected],
        )
        limited_selected = st.multiselect(
            "Jugador Tocado / Limitado",
            options=[x for x in player_labels if x not in out_selected and x not in rest_q2_selected],
        )
        lim_snap_pct = 70
        lim_eff_pct = 90
        if limited_selected:
            lim_snap_pct = st.slider("Tope de Cuota (% Snap Cap)", min_value=25, max_value=95, value=70, step=5)
            lim_eff_pct = st.slider("Multiplicador de Eficiencia (%)", min_value=65, max_value=100, value=90, step=5)

    user_overrides: dict[str, AvailabilityOverride] = {}
    for lbl in out_selected:
        user_overrides[label_to_id[lbl]] = AvailabilityOverride(is_active=False)
    for lbl in rest_q2_selected:
        user_overrides[label_to_id[lbl]] = AvailabilityOverride(is_active=True, max_quarter_active=2)
    for lbl in limited_selected:
        user_overrides[label_to_id[lbl]] = AvailabilityOverride(
            is_active=True,
            snap_cap_share=float(lim_snap_pct) / 100.0,
            efficiency_multiplier=float(lim_eff_pct) / 100.0,
        )

    bundle, sim_out = _run_simulation_pipeline(
        tables=tables,
        weekly_ctx=weekly_ctx,
        game_id=sel_game_id,
        as_of_s=as_of_s,
        as_of_w=as_of_w,
        overrides=user_overrides,
        n_sims=n_sims,
    )

    home_abbr = bundle.home.team_abbr
    away_abbr = bundle.away.team_abbr
    home_vis = team_catalog[home_abbr]
    away_vis = team_catalog[away_abbr]
    sched_row = next(x for x in game_rows if str(x["game_id"]) == sel_game_id)

    _render_matchup_header(bundle, sim_out, away_vis, home_vis, sched_row)

    macro = summarize_matchup_macro(sim_out, home_team=home_abbr, away_team=away_abbr)
    overall_df = summarize_players_overall(sim_out.ledger)
    by_scen_df = summarize_players_by_scenario(sim_out.ledger)

    tab_macro, tab_rosters, tab_player, tab_compare = st.tabs([
        "📊 1. Escenarios y Panorama Macro",
        "📋 2. Plantillas, Fotos y Tablas",
        "🎯 3. Curvas por Jugador y Escenario",
        "⚔️ 4. Comparador Cara a Cara / Lesiones",
    ])

    with tab_macro:
        st.plotly_chart(build_scenario_probability_bar(macro, home_vis, away_vis), use_container_width=True)
        c_left, c_right = st.columns([6, 4])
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
        chosen_lbl = st.selectbox("Selecciona un Jugador para inspeccionar sus 5 Escenarios", list(p_selector_map.keys()))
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
        sel_m_col, sel_m_lbl = st.selectbox(
            "Metrica a Graficar",
            options=metric_options,
            index=default_metric_idx,
            format_func=lambda x: x[1],
        )

        card_c, chart_c = st.columns([3, 7])
        with card_c:
            st.markdown(
                f"<div style='border: 2px solid {p_vis.primary_color}; border-radius: 12px; padding: 16px; text-align: center;'>"
                f"<img src='{p_vis.logo_url}' width='38' style='float:right;'/>"
                f"<img src='{photo_url}' width='115' style='border-radius:50%; border:3px solid {p_vis.primary_color}; margin-bottom:8px;'/><br/>"
                f"<span style='font-size:1.2rem; font-weight:800;'>{p_info['full_name']}</span><br/>"
                f"<span style='font-size:0.95rem; color:#94A3B8;'>{p_vis.team_name} • {p_pos}</span><hr/>"
                f"<b>Mediana Global:</b> {float(p_info['pass_yds_p50'] if p_pos == 'QB' else p_info['scrim_yds_p50']):.1f} yds<br/>"
                f"<b>Prob. 1+ TD (Rush/Rec):</b> {float(p_info['anytime_td_pct']):.1f}%"
                f"</div>",
                unsafe_allow_html=True,
            )

            p_sc_rows = by_scen_df.filter(pl.col("gsis_id") == p_gid).to_dicts()
            mini_table: list[dict[str, Any]] = []
            for sr in p_sc_rows:
                reg_enum = ScoreRegime(str(sr["scenario_bucket"]))
                mini_table.append({
                    "Escenario": SCENARIO_SHORT_AXIS[reg_enum],
                    "Prob.": f"{p_scen_probs[reg_enum] * 100:.1f}%",
                    "Pass P50" if p_pos == "QB" else "Total P50": (
                        f"{float(sr['pass_yds_p50']):.0f}y ({float(sr['pass_att_mean']):.1f}a)"
                        if p_pos == "QB"
                        else f"{float(sr['scrim_yds_p50']):.0f}y ({float(sr['car_mean']):.1f}c/{float(sr['tgt_mean']):.1f}t)"
                    ),
                })
            st.dataframe(mini_table, hide_index=True, use_container_width=True)

        with chart_c:
            st.plotly_chart(
                build_player_scenario_violin(
                    ledger=sim_out.ledger,
                    gsis_id=p_gid,
                    full_name=str(p_info["full_name"]),
                    metric_col=sel_m_col,
                    metric_label=sel_m_lbl,
                    team_vis=p_vis,
                    team_scen_probs=p_scen_probs,
                ),
                use_container_width=True,
            )

        if sched_row.get("home_score") is not None:
            with st.expander("Comparar Jugador contra Box-Score Real del Partido"):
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
                "🩺 Impacto de Bajas / Playoffs (Plantilla Sana vs. Escenario Modificado)",
            ],
            horizontal=True,
        )

        led_aug = sim_out.ledger.with_columns(
            (pl.col("receiving_yards") + pl.col("rushing_yards")).alias("scrimmage_yards")
        )

        if comp_mode.startswith("⚔️"):
            all_p_labels = list(p_selector_map.keys())
            idx_b = min(1, len(all_p_labels) - 1)
            ca, cb, cm = st.columns([4, 4, 4])
            with ca:
                lbl_a = st.selectbox("Jugador A", all_p_labels, index=0)
            with cb:
                lbl_b = st.selectbox("Jugador B", all_p_labels, index=idx_b)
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
                    f"<div style='text-align:center; padding:10px; border:2px solid {vis_a.primary_color}; border-radius:10px;'>"
                    f"<img src='{ph_a}' width='85' style='border-radius:50%;'/><br/>"
                    f"<b>{pa['full_name']}</b> ({pa['team_abbr']} - {pa['position']})<br/>"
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
                    f"<div style='text-align:center; padding:10px; border:2px solid {vis_b.primary_color}; border-radius:10px;'>"
                    f"<img src='{ph_b}' width='85' style='border-radius:50%;'/><br/>"
                    f"<b>{pb['full_name']}</b> ({pb['team_abbr']} - {pb['position']})<br/>"
                    f"P10 / P50 / P90: <b>{np.quantile(arr_b, 0.10):.0f} / {np.quantile(arr_b, 0.50):.0f} / {np.quantile(arr_b, 0.90):.0f}</b>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            st.plotly_chart(
                build_head_to_head_distribution_chart(
                    samples_a=arr_a,
                    label_a=f"{pa['full_name']} ({pa['team_abbr']})",
                    color_a=vis_a.primary_color,
                    samples_b=arr_b,
                    label_b=f"{pb['full_name']} ({pb['team_abbr']})",
                    color_b=vis_b.primary_color,
                    metric_label=h2h_lbl,
                ),
                use_container_width=True,
            )
        else:
            if not user_overrides:
                st.info(
                    "👈 Marca al menos un jugador como **BAJA (OUT)**, **Descanso Q2** o **Tocado** en el panel "
                    "izquierdo para ver automaticamente que companeros absorben su volumen y como cambian sus curvas."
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


if __name__ == "__main__":
    main()
"""


TEST_UI_ASSETS_PY = """
from __future__ import annotations

import polars as pl

from ui.visual_assets import (
    build_player_headshot_lookup,
    build_team_visual_catalog,
    hex_to_rgba,
    resolve_player_photo,
)


def test_team_visual_catalog_prioritizes_modern_franchises_over_historical_rows() -> None:
    mock_teams = pl.DataFrame({
        "team_abbr": ["STL", "LA", "OAK", "LV", "KC"],
        "team_name": [
            "St. Louis Rams",
            "Los Angeles Rams",
            "Oakland Raiders",
            "Las Vegas Raiders",
            "Kansas City Chiefs",
        ],
        "team_color": ["#002244", "#003594", "#000000", "#000000", "#E31837"],
        "team_color2": ["#B3995D", "#FFA300", "#A5ACAF", "#A5ACAF", "#FFB81C"],
        "team_logo_espn": [
            "https://example.com/stl.png",
            "https://example.com/la.png",
            "https://example.com/oak.png",
            "https://example.com/lv.png",
            "https://example.com/kc.png",
        ],
    })

    catalog = build_team_visual_catalog(mock_teams)
    assert len(catalog) >= 32
    assert catalog["LA"].team_name == "Los Angeles Rams"
    assert catalog["LA"].logo_url == "https://example.com/la.png"
    assert catalog["LV"].team_name == "Las Vegas Raiders"
    assert hex_to_rgba("#E31837", 0.5) == "rgba(227, 24, 55, 0.500)"


def test_player_photo_resolver_uses_headshot_and_svg_fallback() -> None:
    players_df = pl.DataFrame({
        "gsis_id": ["00-MAHOMES", "00-ROOKIE"],
        "headshot": ["https://static.www.nfl.com/mahomes.png", None],
    })
    lookup = build_player_headshot_lookup(players_df)
    catalog = build_team_visual_catalog()

    p_real = resolve_player_photo("00-MAHOMES", "Patrick Mahomes", catalog["KC"], lookup)
    p_fallback = resolve_player_photo("00-ROOKIE", "Xavier Worthy", catalog["KC"], lookup)

    assert p_real == "https://static.www.nfl.com/mahomes.png"
    assert p_fallback.startswith("data:image/svg+xml;utf8,")
    assert "XW" in p_fallback
"""


FILES_TO_WRITE: dict[str, str] = {
    "src/ingestion/canonical_store.py": CANONICAL_STORE_V3,
    "src/ui/__init__.py": "",
    "src/ui/visual_assets.py": UI_VISUAL_ASSETS_PY,
    "src/ui/charts.py": UI_CHARTS_PY,
    "app_dashboard.py": APP_DASHBOARD_PY,
    "tests/test_ui_assets.py": TEST_UI_ASSETS_PY,
}


def _update_pyproject_dependencies(pyproject_path: Path) -> None:
    txt = pyproject_path.read_text(encoding="utf-8")
    additions: list[str] = []
    if "streamlit" not in txt:
        additions.append('    "streamlit>=1.38.0",')
    if "plotly" not in txt:
        additions.append('    "plotly>=5.24.0",')
    if additions:
        anchor = '    "lightgbm>=4.4.0",'
        if anchor in txt:
            txt = txt.replace(anchor, anchor + "\n" + "\n".join(additions), 1)
            pyproject_path.write_text(txt, encoding="utf-8")
            print("  [ACTUALIZADO] pyproject.toml (agregados streamlit y plotly)")


def main() -> None:
    root = detect_project_root()
    _update_pyproject_dependencies(root / "pyproject.toml")

    for rel_path, content in FILES_TO_WRITE.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        clean_text = textwrap.dedent(content).lstrip("\n") if content else ""
        target.write_text(clean_text, encoding="utf-8")
        print(f"  [INSTALADO] {target.relative_to(root)}")

    print(f"\n[EXITO] Fase 3 (Dashboard Visual NFL con Fotos y Logos) instalada en: {root}")


if __name__ == "__main__":
    main()