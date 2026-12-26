# Archivo: corregir_import_3e.py
"""
Parche rapido para Iteracion 3E:
Corrige el nombre del tipo importado desde `contracts.bundle` (`PlayerParameterProfile` -> `PlayerParameterSpec`)
en `src/ui/tactical_insights.py` y `app_dashboard.py`, valida la compilacion bytecode y opcionalmente publica con `--push`.
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys


def main() -> None:
    cwd = Path.cwd()
    targets = [
        cwd / "src" / "ui" / "tactical_insights.py",
        cwd / "app_dashboard.py",
    ]
    for path in targets:
        if not path.exists():
            raise SystemExit(f"ERROR: No se encontro {path}. Ejecuta dentro de 'nfl_scenario_engine'.")
        txt = path.read_text(encoding="utf-8")
        new_txt = txt.replace("PlayerParameterProfile", "PlayerParameterSpec")
        compile(new_txt, str(path.relative_to(cwd)), "exec")
        path.write_text(new_txt, encoding="utf-8")
        print(f"  [CORREGIDO] {path.relative_to(cwd)} (PlayerParameterSpec)")

    pub_script = cwd / "publicar_cambios.py"
    if "--push" in sys.argv and pub_script.exists():
        subprocess.run(
            [sys.executable, str(pub_script), "Fix import PlayerParameterSpec en Iteracion 3E"],
            check=False,
        )


if __name__ == "__main__":
    main()