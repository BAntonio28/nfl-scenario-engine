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
    """
    Grafica de alta densidad visual por Escenario:
    Muestra directamente impresos P10, Diamante P50, P90 y el Volumen Esperado por escenario sin requerir hover.
    """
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
    """
    Tendencia de Ultimos 5 Juegos con doble etiqueta visible sobre cada barra:
    Renglon 1: Valor realizado en grande | Renglon 2: Oportunidades (Tgt+Car o Att) y %Snaps.
    """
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
    """Grafica en Cascada (Waterfall) que explica paso a paso el puente entre el promedio reciente y la proyeccion P50."""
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
    """
    Curva de Probabilidad de Superar X (`P(Metrica >= X)` de 100% a 0%):
    Mucho mas intuitiva que la densidad abstracta; imprime etiquetas visibles en hitos clave.
    """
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
    """
    Matriz Termica Frente a Frente (Ataque vs Defensa Rival) en 5 dimensiones de esquema:
    Verde (>55) = Ventaja clara para la ofensiva | Rojo (<45) = Dominio de la defensa rival.
    Imprime rankings y valores exactos dentro de cada celda.
    """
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
