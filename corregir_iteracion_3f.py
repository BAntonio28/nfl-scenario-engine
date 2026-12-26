# Archivo: corregir_iteracion_3f.py
"""
Parche para Iteracion 3F (`src/ui/live_injuries.py`):
Corrige `build_sim_overrides_from_unified` delegando la construccion de `InjuryReportEntry`
(incluido `suggested_override`) directamente a `extract_game_injury_report` + `build_auto_injury_overrides`,
garantizando paridad 100% con las reglas calibradas de `models/injury_report.py` y compatibilidad `mypy --strict`.
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import textwrap


NEW_BUILD_OVERRIDES_FN = """
def build_sim_overrides_from_unified(
    entries: list[UnifiedInjuryEntry],
    tracked_sim_ids: set[str],
    include_questionable: bool = True,
) -> dict[str, AvailabilityOverride]:
    \"\"\"
    Convierte unicamente las entradas con `gsis_id` perteneciente al motor (`QB` + `Skill`)
    en `AvailabilityOverride` para Monte Carlo, delegando a `extract_game_injury_report`
    y `build_auto_injury_overrides` para preservar exactamente `suggested_override`.
    \"\"\"
    filtered = [ue for ue in entries if ue.gsis_id and (ue.gsis_id in tracked_sim_ids)]
    if not filtered:
        return {}

    syn_df = pl.DataFrame({
        "season": [1] * len(filtered),
        "week": [1] * len(filtered),
        "team": [ue.team_abbr for ue in filtered],
        "gsis_id": [ue.gsis_id for ue in filtered],
        "full_name": [ue.full_name for ue in filtered],
        "position": [ue.position for ue in filtered],
        "report_status": [
            "Out" if ue.report_status in {"Out", "IR", "PUP", "NFI", "Suspended"} else ue.report_status
            for ue in filtered
        ],
        "practice_status": [ue.practice_status for ue in filtered],
        "report_primary_injury": [ue.primary_injury for ue in filtered],
    })

    compat_entries: list[InjuryReportEntry] = []
    for tm in sorted({ue.team_abbr for ue in filtered}):
        compat_entries.extend(
            extract_game_injury_report(
                injuries_df=syn_df,
                season=1,
                week=1,
                home_team=tm,
                away_team=tm,
            )
        )
    return build_auto_injury_overrides(compat_entries, include_questionable=include_questionable)
"""


def main() -> None:
    cwd = Path.cwd()
    target = cwd / "src" / "ui" / "live_injuries.py"
    if not target.exists():
        raise SystemExit("ERROR: No se encontro `src/ui/live_injuries.py`. Ejecuta dentro de `nfl_scenario_engine`.")

    txt = target.read_text(encoding="utf-8")

    # Reemplazo de una sola linea (preserva cualquier indentacion y limpia type: ignore para mypy --strict)
    txt = txt.replace(
        'target_r_wk = int(r_wk_pool["week"].max())  # type: ignore[arg-type]',
        'target_r_wk = int(r_wk_pool.select(pl.col("week").max().alias("m")).to_dicts()[0]["m"])',
    )

    start_marker = "def build_sim_overrides_from_unified("
    end_marker = "def summarize_trench_and_defense_casualties("
    if start_marker not in txt or end_marker not in txt:
        raise SystemExit("ERROR: No se encontraron los marcadores de funcion en `src/ui/live_injuries.py`.")

    s_idx = txt.index(start_marker)
    e_idx = txt.index(end_marker)
    clean_fn = textwrap.dedent(NEW_BUILD_OVERRIDES_FN).strip() + "\n\n\n"
    patched = txt[:s_idx] + clean_fn + txt[e_idx:]

    compile(patched, "src/ui/live_injuries.py", "exec")
    target.write_text(patched, encoding="utf-8")
    print("  [CORREGIDO] src/ui/live_injuries.py (`build_sim_overrides_from_unified` sincronizado con `InjuryReportEntry`)")

    pub = cwd / "publicar_cambios.py"
    if "--push" in sys.argv and pub.exists():
        subprocess.run(
            [
                sys.executable,
                str(pub),
                "Iteracion 3F: Reporte completo de lesiones 3 fuentes (fix InjuryReportEntry)",
            ],
            check=False,
        )


if __name__ == "__main__":
    main()