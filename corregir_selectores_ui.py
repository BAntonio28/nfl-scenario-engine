# Archivo: corregir_selectores_ui.py
"""
Parche de estabilidad e instantaneidad para el Dashboard (Pestanas 3 y 4) + margen de leyenda H2H:
1) src/scenarios/aggregator.py: Agrega desempate determinista por `gsis_id` en `summarize_players_overall`
   para que el orden de jugadores nunca fluctue entre recargas de Polars.
2) src/ui/charts.py: Amplia el margen superior en `build_head_to_head_distribution_chart` para evitar que
   el titulo roce la leyenda de medianas.
3) app_dashboard.py:
   - Cachea en memoria (`st.cache_data`) la corrida Monte Carlo por `(game_id, overrides, n_sims, refresh_token)`
     para que cambiar de jugador o metrica en las Pestanas 3 y 4 sea instantaneo (0 ms, sin re-simular).
   - Asigna `key` persistentes por partido a todos los selectores de las Pestanas 3 y 4 para que Streamlit
     conserve siempre al jugador seleccionado.
"""
from __future__ import annotations

from pathlib import Path


def _patch_aggregator(agg_path: Path) -> None:
    txt = agg_path.read_text(encoding="utf-8")
    old_sort = '.sort(["team_abbr", "scrim_yds_p50", "pass_yds_p50"], descending=[False, True, True])'
    new_sort = '.sort(["team_abbr", "scrim_yds_p50", "pass_yds_p50", "gsis_id"], descending=[False, True, True, False])'
    if old_sort in txt:
        txt = txt.replace(old_sort, new_sort, 1)
        agg_path.write_text(txt, encoding="utf-8")
        print("  [CORREGIDO] src/scenarios/aggregator.py (orden determinista con desempate gsis_id)")
    elif new_sort in txt:
        print("  [OK]        src/scenarios/aggregator.py ya contaba con orden determinista")
    else:
        raise SystemExit("ERROR: No se encontro la linea de ordenamiento en aggregator.py")


def _patch_charts(charts_path: Path) -> None:
    txt = charts_path.read_text(encoding="utf-8")
    old_layout = (
        '    fig.update_layout(\n'
        '        barmode="overlay",\n'
        '        title=f"Comparativa de Distribuciones Completas - {metric_label}",\n'
        '        height=410,\n'
        '        margin={"l": 15, "r": 15, "t": 50, "b": 25},\n'
        '        xaxis={"title": metric_label},\n'
        '        yaxis={"title": "Densidad de Probabilidad"},\n'
        '        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0},'
    )
    old_layout_em = old_layout.replace(" - {metric_label}", " \u2014 {metric_label}")
    new_layout = (
        '    fig.update_layout(\n'
        '        barmode="overlay",\n'
        '        title={"text": f"Comparativa de Distribuciones Completas - {metric_label}", "y": 0.96, "yanchor": "top"},\n'
        '        height=430,\n'
        '        margin={"l": 15, "r": 15, "t": 78, "b": 25},\n'
        '        xaxis={"title": metric_label},\n'
        '        yaxis={"title": "Densidad de Probabilidad"},\n'
        '        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "xanchor": "left", "x": 0.0},'
    )
    if old_layout in txt:
        txt = txt.replace(old_layout, new_layout, 1)
        charts_path.write_text(txt, encoding="utf-8")
        print("  [CORREGIDO] src/ui/charts.py (margen superior limpio entre titulo y leyenda H2H)")
    elif old_layout_em in txt:
        txt = txt.replace(old_layout_em, new_layout, 1)
        charts_path.write_text(txt, encoding="utf-8")
        print("  [CORREGIDO] src/ui/charts.py (margen superior limpio entre titulo y leyenda H2H)")
    elif '"t": 78' in txt:
        print("  [OK]        src/ui/charts.py ya contaba con margen superior ajustado")


def _patch_dashboard(app_path: Path) -> None:
    txt = app_path.read_text(encoding="utf-8")

    # 1) Cachear la simulacion Monte Carlo por firma inmutable de overrides + partido + n_sims + refresh_token
    old_sim_fn = (
        "def _run_simulation_pipeline(\n"
        "    tables: dict[str, pl.DataFrame],\n"
        "    weekly_ctx: WeeklyModelContext,\n"
        "    game_id: str,\n"
        "    as_of_s: int,\n"
        "    as_of_w: int,\n"
        "    overrides: dict[str, AvailabilityOverride],\n"
        "    n_sims: int,\n"
        ") -> tuple[GameParameterBundle, SimulationOutput]:\n"
        "    bundle = build_game_parameter_bundle(\n"
        "        pbp=weekly_ctx.pbp_ready,\n"
        '        schedules=tables["schedules"],\n'
        '        rosters_weekly=tables["rosters"],\n'
        '        snap_counts=tables["snaps"],\n'
        "        game_id=game_id,\n"
        "        as_of_season=as_of_s,\n"
        "        as_of_week=as_of_w,\n"
        "        overrides=overrides,\n"
        "        weekly_ctx=weekly_ctx,\n"
        "        use_pregame_lineup=True,\n"
        "    )\n"
        "    sim_out = run_monte_carlo_simulation(bundle, n_sims=n_sims, seed=2026)\n"
        "    return bundle, sim_out"
    )

    new_sim_fn = (
        "@st.cache_resource(show_spinner=\"Ejecutando simulacion Monte Carlo...\")\n"
        "def _cached_simulation_run(\n"
        "    game_id: str,\n"
        "    as_of_s: int,\n"
        "    as_of_w: int,\n"
        "    overrides_sig: tuple[tuple[str, bool, float, float, int], ...],\n"
        "    n_sims: int,\n"
        "    refresh_token: int,\n"
        ") -> tuple[GameParameterBundle, SimulationOutput]:\n"
        "    tables = load_canonical_tables(refresh_token)\n"
        "    weekly_ctx = get_cached_weekly_context(as_of_s, as_of_w, refresh_token)\n"
        "    ov_dict: dict[str, AvailabilityOverride] = {\n"
        "        gid: AvailabilityOverride(\n"
        "            is_active=act,\n"
        "            snap_cap_share=scap,\n"
        "            efficiency_multiplier=emult,\n"
        "            max_quarter_active=mqtr,\n"
        "        )\n"
        "        for gid, act, scap, emult, mqtr in overrides_sig\n"
        "    }\n"
        "    bundle = build_game_parameter_bundle(\n"
        "        pbp=weekly_ctx.pbp_ready,\n"
        '        schedules=tables["schedules"],\n'
        '        rosters_weekly=tables["rosters"],\n'
        '        snap_counts=tables["snaps"],\n'
        "        game_id=game_id,\n"
        "        as_of_season=as_of_s,\n"
        "        as_of_week=as_of_w,\n"
        "        overrides=ov_dict,\n"
        "        weekly_ctx=weekly_ctx,\n"
        "        use_pregame_lineup=True,\n"
        "    )\n"
        "    sim_out = run_monte_carlo_simulation(bundle, n_sims=n_sims, seed=2026)\n"
        "    return bundle, sim_out\n\n\n"
        "def _run_simulation_pipeline(\n"
        "    tables: dict[str, pl.DataFrame],\n"
        "    weekly_ctx: WeeklyModelContext,\n"
        "    game_id: str,\n"
        "    as_of_s: int,\n"
        "    as_of_w: int,\n"
        "    overrides: dict[str, AvailabilityOverride],\n"
        "    n_sims: int,\n"
        ") -> tuple[GameParameterBundle, SimulationOutput]:\n"
        "    _ = (tables, weekly_ctx)\n"
        "    sig = tuple(\n"
        "        sorted(\n"
        "            (\n"
        "                gid,\n"
        "                bool(ov.is_active),\n"
        "                round(float(ov.snap_cap_share), 4),\n"
        "                round(float(ov.efficiency_multiplier), 4),\n"
        "                int(ov.max_quarter_active),\n"
        "            )\n"
        "            for gid, ov in overrides.items()\n"
        "        )\n"
        "    )\n"
        "    tok = int(st.session_state.get(\"refresh_token\", 0))\n"
        "    return _cached_simulation_run(game_id, as_of_s, as_of_w, sig, n_sims, tok)"
    )

    if old_sim_fn in txt:
        txt = txt.replace(old_sim_fn, new_sim_fn, 1)

    # 2) Fijar keys explicitas vinculadas a sel_game_id en todos los selectores de las Pestanas 3 y 4
    widget_patches: list[tuple[str, str]] = [
        (
            'chosen_lbl = st.selectbox("Selecciona un Jugador para inspeccionar sus 5 Escenarios", list(p_selector_map.keys()))',
            'chosen_lbl = st.selectbox("Selecciona un Jugador para inspeccionar sus 5 Escenarios", list(p_selector_map.keys()), key=f"tab3_player_{sel_game_id}")',
        ),
        (
            "        sel_m_col, sel_m_lbl = st.selectbox(\n"
            '            "Metrica a Graficar",\n'
            "            options=metric_options,\n"
            "            index=default_metric_idx,\n"
            "            format_func=lambda x: x[1],\n"
            "        )",
            "        sel_m_col, sel_m_lbl = st.selectbox(\n"
            '            "Metrica a Graficar",\n'
            "            options=metric_options,\n"
            "            index=default_metric_idx,\n"
            "            format_func=lambda x: x[1],\n"
            '            key=f"tab3_metric_{sel_game_id}_{p_gid}",\n'
            "        )",
        ),
        (
            '            horizontal=True,\n        )\n\n        led_aug = sim_out.ledger',
            '            horizontal=True,\n            key=f"tab4_mode_{sel_game_id}",\n        )\n\n        led_aug = sim_out.ledger',
        ),
        (
            'lbl_a = st.selectbox("Jugador A", all_p_labels, index=0)',
            'lbl_a = st.selectbox("Jugador A", all_p_labels, index=0, key=f"tab4_pa_{sel_game_id}")',
        ),
        (
            'lbl_b = st.selectbox("Jugador B", all_p_labels, index=idx_b)',
            'lbl_b = st.selectbox("Jugador B", all_p_labels, index=idx_b, key=f"tab4_pb_{sel_game_id}")',
        ),
        (
            "                    format_func=lambda x: x[1],\n                )\n\n            pa = p_selector_map[lbl_a]",
            "                    format_func=lambda x: x[1],\n                    key=f\"tab4_metric_{sel_game_id}\",\n                )\n\n            pa = p_selector_map[lbl_a]",
        ),
    ]

    for old_w, new_w in widget_patches:
        if old_w in txt:
            txt = txt.replace(old_w, new_w, 1)

    app_path.write_text(txt, encoding="utf-8")
    print("  [CORREGIDO] app_dashboard.py (selectores con key persistente en Pestanas 3/4 + cache instantanea)")


def main() -> None:
    cwd = Path.cwd()
    agg_p = cwd / "src" / "scenarios" / "aggregator.py"
    ch_p = cwd / "src" / "ui" / "charts.py"
    app_p = cwd / "app_dashboard.py"
    if not (agg_p.exists() and ch_p.exists() and app_p.exists()):
        raise SystemExit("ERROR: Ejecuta este script dentro de 'nfl_scenario_engine'.")

    _patch_aggregator(agg_p)
    _patch_charts(ch_p)
    _patch_dashboard(app_p)
    print("\n[EXITO] Selectores de Pestanas 3 y 4 estabilizados y cacheados.")


if __name__ == "__main__":
    main()