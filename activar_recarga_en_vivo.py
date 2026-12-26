# Archivo: activar_recarga_en_vivo.py
"""
Elimina el ImportError por cache de modulos en caliente en Streamlit Community Cloud:
Inyecta un detector ligero de fecha de modificacion (`mtime`) al inicio de `app_dashboard.py`
para que cada vez que `git push` actualice archivos dentro de `src/` (como `src/ui/charts.py`),
el proceso Python en la nube recargue automaticamente los submodulos modificados sin requerir
pulsar 'Reboot app' manualmente.
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

PRE_IMPORT_GUARD = """_SRC = str(_Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

# Recarga automatica en caliente para Streamlit Cloud cuando git push actualiza archivos en src/
_MTIME_CACHE: dict[str, float] = getattr(sys, "_nfl_src_mtimes", {})
setattr(sys, "_nfl_src_mtimes", _MTIME_CACHE)
for _m_name, _m_obj in list(sys.modules.items()):
    _m_file = getattr(_m_obj, "__file__", None)
    if isinstance(_m_file, str) and _m_file.startswith(_SRC):
        try:
            _mt = _Path(_m_file).stat().st_mtime
        except OSError:
            continue
        if _MTIME_CACHE.get(_m_file) != _mt:
            sys.modules.pop(_m_name, None)
            if "." in _m_name:
                _pkg_n, _child_n = _m_name.rsplit(".", 1)
                _pkg_m = sys.modules.get(_pkg_n)
                if _pkg_m is not None and hasattr(_pkg_m, _child_n):
                    delattr(_pkg_m, _child_n)
        _MTIME_CACHE[_m_file] = _mt"""

POST_IMPORT_SEED = """st.set_page_config("""

POST_IMPORT_REPLACEMENT = """for _m_obj in list(sys.modules.values()):
    _m_file = getattr(_m_obj, "__file__", None)
    if isinstance(_m_file, str) and _m_file.startswith(_SRC) and _m_file not in _MTIME_CACHE:
        try:
            _MTIME_CACHE[_m_file] = _Path(_m_file).stat().st_mtime
        except OSError:
            pass

st.set_page_config("""


def main() -> None:
    cwd = Path.cwd()
    app_path = cwd / "app_dashboard.py"
    if not app_path.exists():
        raise SystemExit("ERROR: Ejecuta este script dentro de 'nfl_scenario_engine'.")

    txt = app_path.read_text(encoding="utf-8")
    if "_nfl_src_mtimes" in txt:
        print("  [OK] app_dashboard.py ya cuenta con recarga automatica de submodulos en caliente.")
    else:
        old_anchor = (
            '_SRC = str(_Path(__file__).resolve().parent / "src")\n'
            "if _SRC not in sys.path:\n"
            "    sys.path.insert(0, _SRC)"
        )
        if old_anchor not in txt or POST_IMPORT_SEED not in txt:
            raise SystemExit("ERROR: No se encontro el bloque de inicializacion en app_dashboard.py.")
        txt = txt.replace(old_anchor, PRE_IMPORT_GUARD, 1)
        txt = txt.replace(POST_IMPORT_SEED, POST_IMPORT_REPLACEMENT, 1)
        compile(txt, "app_dashboard.py", "exec")
        app_path.write_text(txt, encoding="utf-8")
        print("  [ACTUALIZADO] app_dashboard.py (recarga automatica de submodulos src/ en Streamlit Cloud)")

    pub = cwd / "publicar_cambios.py"
    if "--no-push" not in sys.argv and pub.exists():
        subprocess.run(
            [sys.executable, str(pub), "Fix: recarga automatica de submodulos src/ en Streamlit Cloud"],
            check=False,
        )


if __name__ == "__main__":
    main()