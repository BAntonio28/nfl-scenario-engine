# Archivo: corregir_mypy_fase_1b.py
"""
Corrige la resolucion de paquetes src-layout para mypy:
1) Elimina src/__init__.py ('src' es carpeta contenedora, no paquete).
2) Limpia .mypy_cache para regenerar el grafo de tipos limpio.
3) Agrega mypy_path = "src" y explicit_package_bases = true en pyproject.toml.
4) Asegura sys.path hacia 'src' en diagnosticar_partido_real.py.
"""
from __future__ import annotations

import shutil
from pathlib import Path


def main() -> None:
    root = Path.cwd()
    if not ((root / "pyproject.toml").exists() and (root / "src" / "contracts").exists()):
        raise SystemExit("ERROR: Ejecuta este script dentro de 'nfl_scenario_engine'.")

    # 1. Eliminar src/__init__.py
    root_init = root / "src" / "__init__.py"
    if root_init.exists():
        root_init.unlink()
        print("  [ELIMINADO]   src/__init__.py")

    # 2. Borrar cache antiguo de mypy
    mypy_cache = root / ".mypy_cache"
    if mypy_cache.exists():
        shutil.rmtree(mypy_cache, ignore_errors=True)
        print("  [LIMPIADO]    .mypy_cache/")

    # 3. Configurar mypy_path = "src" en pyproject.toml
    pyproject_path = root / "pyproject.toml"
    toml_text = pyproject_path.read_text(encoding="utf-8")
    if 'mypy_path = "src"' not in toml_text:
        toml_text = toml_text.replace(
            "[tool.mypy]",
            '[tool.mypy]\nmypy_path = "src"\nexplicit_package_bases = true',
            1,
        )
        pyproject_path.write_text(toml_text, encoding="utf-8")
        print("  [ACTUALIZADO] pyproject.toml (mypy_path = 'src')")

    # 4. Blindar ruta hacia src/ en el script de diagnostico real
    diag_path = root / "diagnosticar_partido_real.py"
    if diag_path.exists():
        diag_text = diag_path.read_text(encoding="utf-8")
        if "sys.path.insert(0," not in diag_text:
            inject = (
                "from __future__ import annotations\n\n"
                "import sys\n"
                "from pathlib import Path as _Path\n\n"
                '_SRC = str(_Path(__file__).resolve().parent / "src")\n'
                "if _SRC not in sys.path:\n"
                "    sys.path.insert(0, _SRC)\n"
            )
            diag_text = diag_text.replace("from __future__ import annotations\n", inject, 1)
            diag_path.write_text(diag_text, encoding="utf-8")
            print("  [BLINDADO]    diagnosticar_partido_real.py")

    print("\n[EXITO] Correccion aplicada.")


if __name__ == "__main__":
    main()