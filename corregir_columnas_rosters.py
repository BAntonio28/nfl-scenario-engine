# Archivo: corregir_columnas_rosters.py
"""
Parche rapido para `app_dashboard.py`:
Elimina el `polars.exceptions.DuplicateError` en `load_canonical_tables` cuando `status`
(o `headshot` / `headshot_url`) ya forma parte de `ROSTER_SLIM_COLS`, evitando columnas
repetidas en `rosters_raw.select(...)` y publicando directo a Streamlit Cloud si se pasa `--push`.
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys


def main() -> None:
    cwd = Path.cwd()
    app_path = cwd / "app_dashboard.py"
    if not app_path.exists():
        raise SystemExit("ERROR: Ejecuta este script dentro de 'nfl_scenario_engine'.")

    txt = app_path.read_text(encoding="utf-8")

    old_variants = [
        '    extra_r = [c for c in ("headshot", "headshot_url", "status") if c in rosters_raw.columns]\n    rosters = rosters_raw.select(r_cols + extra_r)',
        '    extra_r = [c for c in ("headshot", "headshot_url") if c in rosters_raw.columns]\n    rosters = rosters_raw.select(r_cols + extra_r)',
    ]
    new_block = (
        '    extra_r = [c for c in ("headshot", "headshot_url", "status") if c in rosters_raw.columns and c not in r_cols]\n'
        '    rosters = rosters_raw.select(list(dict.fromkeys(r_cols + extra_r)))'
    )

    replaced = False
    for old_b in old_variants:
        if old_b in txt:
            txt = txt.replace(old_b, new_block, 1)
            replaced = True
            break

    if not replaced and "dict.fromkeys(r_cols + extra_r)" in txt:
        print("  [OK] app_dashboard.py ya tiene deduplicadas las columnas de rosters.")
    elif not replaced:
        raise SystemExit("ERROR: No se encontro el bloque `rosters_raw.select` en `app_dashboard.py`.")
    else:
        compile(txt, "app_dashboard.py", "exec")
        app_path.write_text(txt, encoding="utf-8")
        print("  [CORREGIDO] app_dashboard.py (`r_cols + extra_r` sin columnas duplicadas en Polars)")

    pub = cwd / "publicar_cambios.py"
    if "--no-push" not in sys.argv and pub.exists():
        subprocess.run(
            [sys.executable, str(pub), "Fix: evitar columna status duplicada en Polars rosters.select"],
            check=False,
        )


if __name__ == "__main__":
    main()