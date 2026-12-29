# Archivo: corregir_tab_auditoria.py
"""
Parche idempotente para `app_dashboard.py` (`_render_walk_forward_audit_tab`):
Corrige el `KeyError: 'n_games'` en Streamlit Cloud causado cuando `data/evaluations/`
contiene archivos de auditoria semanal (`strict_eval_*.json` o `forensic_partial_*.json`),
los cuales quedaban en la posicion 0 al ordenar alfabeticamente en reversa (`'s' > 'b'`).

Mejoras:
1) Prioriza siempre los reportes Walk-Forward (`baseline_*.json` con `n_games`) como opcion
   por defecto en la Pestana de Auditoria.
2) Soporta tambien visualizar `strict_eval_*.json` desde el mismo selector desplegable con
   su propio esquema (`n_completed_games`, `macro`, `players_overall`, `games`), e ignora
   cualquier JSON con esquema distinto sin romper la aplicacion.
3) Publica el arreglo automaticamente a GitHub / Streamlit Cloud (salvo `--no-push`).
"""
from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys


NEW_RENDER_AUDIT_LINES: tuple[str, ...] = (
    "def _render_walk_forward_audit_tab() -> None:",
    "    eval_dir = Path('data') / 'evaluations'",
    "    raw_files = sorted(eval_dir.glob('*.json'), reverse=True) if eval_dir.exists() else []",
    "    wf_files: list[Path] = []",
    "    strict_files: list[Path] = []",
    "    for jf in raw_files:",
    "        try:",
    "            payload = json.loads(jf.read_text(encoding='utf-8'))",
    "        except Exception:",
    "            continue",
    "        if not isinstance(payload, dict):",
    "            continue",
    "        if 'n_games' in payload and 'overall_player_crps' in payload:",
    "            wf_files.append(jf)",
    "        elif 'n_completed_games' in payload and 'players_overall' in payload:",
    "            strict_files.append(jf)",
    "",
    "    valid_files = wf_files + strict_files",
    "    if not valid_files:",
    "        st.info(",
    "            'Aun no hay reportes JSON compatibles en `data/evaluations/`. '",
    "            'Ejecuta `python evaluar_walk_forward.py --start-week 10 --end-week 16 --save-baseline` para poblar esta vista.'",
    "        )",
    "        return",
    "",
    "    sel_file = st.selectbox(",
    "        'Reporte Oficial de Auditoria Guardado',",
    "        options=valid_files,",
    "        index=0,",
    "        format_func=lambda p: p.name,",
    "    )",
    "    rep = json.loads(sel_file.read_text(encoding='utf-8'))",
    "",
    "    if 'n_games' in rep and 'overall_player_crps' in rep:",
    "        k1, k2, k3, k4 = st.columns(4)",
    "        k1.metric(",
    "            'Partidos Auditados (Fuera de Muestra)',",
    "            f\"{int(rep['n_games'])} juegos\",",
    "            f\"Sem {rep.get('start_week', '?')} a {rep.get('end_week', '?')} ({rep.get('season', '')})\",",
    "        )",
    "        k2.metric(",
    "            'CRPS Global Jugadores',",
    "            f\"{float(rep['overall_player_crps']):.2f} yds\",",
    "            f\"Skill: {float(rep.get('overall_crps_skill', 0.0)) * 100:+.1f}% vs Base ({float(rep.get('overall_baseline_crps', 0.0)):.2f})\",",
    "        )",
    "        k3.metric(",
    "            'Cobertura Intervalo P10-P90',",
    "            f\"{float(rep.get('overall_coverage_80', 0.0)):.1f}%\",",
    "            'Meta nominal: 80.0%',",
    "        )",
    "        k4.metric(",
    "            'Brier 5 Escenarios (BSS)',",
    "            f\"{float(rep.get('scenario_brier_model', 0.0)):.4f}\",",
    "            f\"Skill: {float(rep.get('scenario_brier_skill', 0.0)) * 100:+.2f}% | Ganador: {float(rep.get('winner_accuracy', 0.0)):.1f}%\",",
    "        )",
    "",
    "        c_chart, c_table = st.columns([5, 5])",
    "        with c_chart:",
    "            st.plotly_chart(build_backtest_reliability_chart(rep), use_container_width=True, config=PLOTLY_CLEAN_CONFIG)",
    "        with c_table:",
    "            st.markdown('#### Calibracion Auditada por Posicion (`Capa 5`)')",
    "            pos_rows: list[dict[str, Any]] = []",
    "            for pm in rep.get('by_position', []):",
    "                pos_rows.append({",
    "                    'Pos': pm.get('position_group', ''),",
    "                    'N': int(pm.get('n_player_games', 0)),",
    "                    'CRPS Modelo': float(pm.get('crps_model', 0.0)),",
    "                    'CRPS Base': float(pm.get('crps_baseline', 0.0)),",
    "                    'Skill %': f\"{float(pm.get('crps_skill_score', 0.0)) * 100:+.1f}%\",",
    "                    'MAE P50': float(pm.get('mae_p50_model', 0.0)),",
    "                    'Sesgo P50': f\"{float(pm.get('bias_p50', 0.0)):+.2f}\",",
    "                    'Cob P10-90': f\"{float(pm.get('coverage_p10_p90', 0.0)):.1f}%\",",
    "                })",
    "            st.dataframe(pos_rows, hide_index=True, use_container_width=True)",
    "        return",
    "",
    "    macro_d = rep.get('macro', {})",
    "    p_ov = rep.get('players_overall', {})",
    "    verdict_txt = str(rep.get('verdict', ''))",
    "    if verdict_txt:",
    "        st.info(f\"**{verdict_txt}**\")",
    "",
    "    s1, s2, s3, s4 = st.columns(4)",
    "    s1.metric(",
    "        'Partidos Finalizados Auditados',",
    "        f\"{int(rep.get('n_completed_games', 0))} juegos\",",
    "        f\"Temporada {rep.get('season', '')} • Semana {rep.get('week', '')}\",",
    "    )",
    "    s2.metric(",
    "        'Acierto Ganador vs. Vegas',",
    "        f\"{float(macro_d.get('winner_accuracy_model_pct', 0.0)):.1f}%\",",
    "        f\"Vegas: {float(macro_d.get('winner_accuracy_vegas_pct', 0.0)):.1f}% | MAE Total: {float(macro_d.get('total_mae_model', 0.0)):.2f} pts\",",
    "    )",
    "    s3.metric(",
    "        'CRPS Jugadores Semana',",
    "        f\"{float(p_ov.get('crps_model', 0.0)):.2f} yds\",",
    "        f\"Skill: {float(p_ov.get('crps_skill_pct', 0.0)):+.1f}% vs Base ({float(p_ov.get('crps_naive', 0.0)):.2f})\",",
    "    )",
    "    s4.metric(",
    "        'Cobertura P10-P90 Semana',",
    "        f\"{float(p_ov.get('coverage_80_pct', 0.0)):.1f}%\",",
    "        f\"<P10: {float(p_ov.get('below_p10_pct', 0.0)):.1f}% | >P90: {float(p_ov.get('above_p90_pct', 0.0)):.1f}%\",",
    "    )",
    "",
    "    c_pos, c_gms = st.columns([4.8, 5.2])",
    "    with c_pos:",
    "        st.markdown('#### Desglose Semanal por Posicion')",
    "        s_pos_rows: list[dict[str, Any]] = []",
    "        for pm in rep.get('by_position', []):",
    "            s_pos_rows.append({",
    "                'Pos': pm.get('position', ''),",
    "                'N': int(pm.get('n', 0)),",
    "                'CRPS Mod': float(pm.get('crps_model', 0.0)),",
    "                'CRPS Base': float(pm.get('crps_naive', 0.0)),",
    "                'Skill %': f\"{float(pm.get('crps_skill_pct', 0.0)):+.1f}%\",",
    "                'MAE P50': float(pm.get('mae_p50', 0.0)),",
    "                'Sesgo P50': f\"{float(pm.get('bias_p50', 0.0)):+.2f}\",",
    "                'Cob P10-90': f\"{float(pm.get('coverage_80', 0.0)):.1f}%\",",
    "            })",
    "        st.dataframe(s_pos_rows, hide_index=True, use_container_width=True)",
    "    with c_gms:",
    "        st.markdown('#### Marcadores Reales vs. Proyectados')",
    "        g_tbl = [",
    "            {",
    "                'Partido': g.get('matchup', ''),",
    "                'Real': g.get('actual_score', ''),",
    "                'Proy': g.get('projected_score', ''),",
    "                'Tot (R/P/Mkt)': f\"{g.get('real_total', 0)} / {g.get('proj_total', 0)} / {g.get('vegas_total', 0)}\",",
    "                'Escenario': g.get('realized_home_regime', ''),",
    "                'Acierto': '✅' if g.get('winner_hit') else '❌',",
    "            }",
    "            for g in rep.get('games', [])",
    "        ]",
    "        st.dataframe(g_tbl, hide_index=True, use_container_width=True)",
)


def main() -> None:
    cwd = Path.cwd()
    app_path = cwd / "app_dashboard.py"
    if not app_path.exists():
        raise SystemExit("ERROR: No se encontro `app_dashboard.py`. Ejecuta dentro de `nfl_scenario_engine`.")

    txt = app_path.read_text(encoding="utf-8")
    tree = ast.parse(txt, filename=str(app_path))

    target_node: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_render_walk_forward_audit_tab":
            target_node = node
            break

    if target_node is None or target_node.end_lineno is None:
        raise SystemExit("ERROR: No se encontro `def _render_walk_forward_audit_tab` en `app_dashboard.py`.")

    lines = txt.splitlines()
    patched_lines = (
        lines[: target_node.lineno - 1]
        + list(NEW_RENDER_AUDIT_LINES)
        + lines[target_node.end_lineno :]
    )
    patched_txt = "\n".join(patched_lines) + "\n"
    compile(patched_txt, str(app_path), "exec")
    app_path.write_text(patched_txt, encoding="utf-8")
    print("  [CORREGIDO] app_dashboard.py (`_render_walk_forward_audit_tab` compatible con `baseline_*.json` y `strict_eval_*.json`)")

    pub = cwd / "publicar_cambios.py"
    if "--no-push" not in sys.argv and pub.exists():
        subprocess.run(
            [
                sys.executable,
                str(pub),
                "Fix Pestana Auditoria: compatibilidad entre baseline_*.json y strict_eval_*.json",
            ],
            check=False,
        )


if __name__ == "__main__":
    main()