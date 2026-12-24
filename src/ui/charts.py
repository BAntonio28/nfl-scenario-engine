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
    """
    Reemplazo intuitivo del Violin/Boxplot: Barras Horizontales de Rango (P10 a P90) con Diamante
    en la Mediana (P50), colores semanticos vibrantes por escenario y etiquetas numericas grandes.
    """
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
    """Barras verticales de los Ultimos 5 Juegos Reales comparadas contra la Mediana P50 y Banda P10-P90 de hoy."""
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
    """Mantiene compatibilidad hacia atras delegando a la nueva grafica de rangos P10-P50-P90."""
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
    """
    Compara el Nivel Ofensivo y Defensivo de ambos equipos en escala de Fuerza NFL (0 a 100, donde #1 NFL = 100).
    Imprime en cada barra el Rank exacto (#1..#32) y su promedio real para lectura inmediata.
    """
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
    """Mapa Cuadrante de las 32 Franquicias NFL: Ofensiva (PF/J) vs Defensiva (PC/J invertido = arriba es mejor)."""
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
