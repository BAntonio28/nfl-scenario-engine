# Archivo: preparar_streamlit_cloud.py
"""
Preparador automatico para despliegue 100% GRATUITO en Streamlit Community Cloud (via GitHub):
Ajusta el proyecto tras el bloqueo de pago en Hugging Face Docker Spaces:
1) packages.txt: instala `libgomp1` en el contenedor Debian de Streamlit Cloud (requerido por LightGBM/Numba).
2) requirements.txt y .streamlit/config.toml: dependencias limpias y Modo Oscuro fijo para celular/PC.
3) .gitignore: ignora .venv y Parquet pesados, conservando data/evaluations/*.json para la Pestana 6.
4) src/ingestion/canonical_store.py: poda inmediatamente pbp.parquet a las ~42 columnas usadas por el motor
   y limpia raw_cache tras sincronizar, reduciendo ~75% el consumo de RAM y disco en la nube gratuita.
5) app_dashboard.py: soporta APP_PASSWORD tanto desde Streamlit Secrets (TOML) como variables de entorno.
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


PACKAGES_TXT = """
libgomp1
"""


REQUIREMENTS_TXT = """
nflreadpy>=0.1.5
polars>=1.8.0
pydantic>=2.7.0
pyarrow>=15.0.0
numpy>=1.26.0
scipy>=1.13.0
numba>=0.60.0
lightgbm>=4.4.0
streamlit>=1.38.0
plotly>=5.24.0
"""


STREAMLIT_CONFIG_TOML = """
[theme]
base = "dark"
primaryColor = "#38BDF8"
backgroundColor = "#0B1120"
secondaryBackgroundColor = "#111827"
textColor = "#F8FAFC"
font = "sans serif"

[server]
headless = true

[browser]
gatherUsageStats = false
"""


GITIGNORE_CONTENT = """
# Entornos virtuales y caches de Python
.venv/
venv/
__pycache__/
*.py[cod]
.pytest_cache/
.mypy_cache/
.ruff_cache/
*.egg-info/
build/
dist/

# Datos pesados descargables automaticamente desde nflverse (NO subir a GitHub)
data/canonical/*.parquet
data/raw_cache/

# Conservar reportes JSON ligeros de auditoria Walk-Forward para la Pestana 6
!data/evaluations/
!data/evaluations/*.json

# Secretos locales y archivos del sistema
.streamlit/secrets.toml
.DS_Store
Thumbs.db
.env
"""


README_GITHUB_MD = """
# 🏈 NFL Scenario Engine — Simulador Monte Carlo por Escenarios

Motor jerárquico *Point-in-Time* (`Polars` + `LightGBM` + `Numba` + `Streamlit` + `Plotly`) para proyección probabilística de partidos y jugadores de la NFL a través de 5 regímenes de marcador.

## Despliegue en Streamlit Community Cloud
- **Archivo principal (`Main file path`):** `app_dashboard.py`
- **Versión de Python recomendada:** `3.12`
- **Secreto opcional (`Advanced settings -> Secrets`):**
  ```toml
  APP_PASSWORD = "tu_pin_personal"
  ```
"""


CANONICAL_STORE_SLIM_CLOUD_PY = """
from __future__ import annotations

import gc
import os
import shutil
from pathlib import Path
import polars as pl

from features.point_in_time import PBP_CANONICAL_COLUMNS

EXTRA_ANALYTICS_PBP_COLS: tuple[str, ...] = (
    "epa",
    "interception",
    "fumble_lost",
    "first_down",
)


def sync_canonical_store(
    seasons: list[int],
    base_data_dir: Path = Path("data"),
    force_clear_cache: bool = True,
) -> dict[str, Path]:
    \"\"\"
    Sincroniza tablas canonicas desde nflverse podando al vuelo las ~330 columnas sobrantes de PBP
    y liberando RAM/disco entre cada tabla (optimizado para Streamlit Community Cloud y PC local).
    \"\"\"
    cache_dir = base_data_dir / "raw_cache"
    canonical_dir = base_data_dir / "canonical"
    cache_dir.mkdir(parents=True, exist_ok=True)
    canonical_dir.mkdir(parents=True, exist_ok=True)

    os.environ["NFLREADPY_CACHE"] = "filesystem"
    os.environ["NFLREADPY_CACHE_DIR"] = str(cache_dir.resolve())

    import nflreadpy as nfl

    if force_clear_cache:
        try:
            nfl.clear_cache()
        except Exception:
            pass

    paths: dict[str, Path] = {
        "pbp": canonical_dir / "pbp.parquet",
        "schedules": canonical_dir / "schedules.parquet",
        "rosters_weekly": canonical_dir / "rosters_weekly.parquet",
        "snap_counts": canonical_dir / "snap_counts.parquet",
        "players": canonical_dir / "players.parquet",
    }

    wanted_pbp = list(PBP_CANONICAL_COLUMNS) + [
        c for c in EXTRA_ANALYTICS_PBP_COLS if c not in PBP_CANONICAL_COLUMNS
    ]
    pbp_full = nfl.load_pbp(seasons=seasons)
    keep_pbp = [c for c in wanted_pbp if c in pbp_full.columns]
    pbp_full.select(keep_pbp).write_parquet(paths["pbp"])
    del pbp_full
    gc.collect()

    schedules = nfl.load_schedules(seasons=seasons)
    schedules.write_parquet(paths["schedules"])
    del schedules
    gc.collect()

    rosters_weekly = nfl.load_rosters_weekly(seasons=seasons)
    rosters_weekly.write_parquet(paths["rosters_weekly"])
    del rosters_weekly
    gc.collect()

    players = nfl.load_players()
    players.write_parquet(paths["players"])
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
    del players
    gc.collect()

    snap_counts_raw = nfl.load_snap_counts(seasons=seasons)
    snap_counts = snap_counts_raw.join(
        pfr_bridge,
        left_on="pfr_player_id",
        right_on="pfr_id",
        how="left",
    )
    snap_counts.write_parquet(paths["snap_counts"])
    del snap_counts_raw, snap_counts, pfr_bridge
    gc.collect()

    try:
        teams = nfl.load_teams()
        teams_path = canonical_dir / "teams.parquet"
        teams.write_parquet(teams_path)
        paths["teams"] = teams_path
        del teams
    except Exception:
        pass

    try:
        injuries = nfl.load_injuries(seasons=seasons)
        inj_path = canonical_dir / "injuries.parquet"
        injuries.write_parquet(inj_path)
        paths["injuries"] = inj_path
        del injuries
    except Exception:
        pass

    # Limpiar cache crudo temporal para ahorrar disco y memoria en la nube
    try:
        if cache_dir.exists():
            shutil.rmtree(cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass

    gc.collect()
    return paths
"""


PASSWORD_GATE_ST_SECRETS = """
def _enforce_optional_cloud_password() -> None:
    \"\"\"
    Solicita clave si APP_PASSWORD esta definida en Streamlit Secrets o en variables de entorno.
    En PC local (sin APP_PASSWORD configurada) entra directo sin pedir nada.
    \"\"\"
    import hmac
    import os

    expected_pwd = os.environ.get("APP_PASSWORD", "").strip()
    if not expected_pwd:
        try:
            if "APP_PASSWORD" in st.secrets:
                expected_pwd = str(st.secrets["APP_PASSWORD"]).strip()
        except Exception:
            expected_pwd = ""

    if not expected_pwd:
        return

    if bool(st.session_state.get("_auth_ok", False)):
        return

    st.markdown("## 🔒 Acceso Protegido — NFL Scenario Engine")
    st.caption("Ingresa tu clave personal (`APP_PASSWORD`) para abrir el simulador.")
    entered = st.text_input("Clave de acceso", type="password", key="_pwd_input")
    if st.button("Entrar al Dashboard", type="primary"):
        if hmac.compare_digest(entered.strip(), expected_pwd):
            st.session_state["_auth_ok"] = True
            st.rerun()
        else:
            st.error("Clave incorrecta.")
    st.stop()
"""


def _patch_dashboard_secrets_gate(app_path: Path) -> None:
    txt = app_path.read_text(encoding="utf-8")
    helper_clean = textwrap.dedent(PASSWORD_GATE_ST_SECRETS).strip()

    if "def _enforce_optional_cloud_password() -> None:" in txt:
        start_idx = txt.index("def _enforce_optional_cloud_password() -> None:")
        end_idx = txt.index("def main() -> None:")
        patched = txt[:start_idx] + helper_clean + "\n\n\n" + txt[end_idx:]
        app_path.write_text(patched, encoding="utf-8")
        print("  [ACTUALIZADO] app_dashboard.py (soporte dual st.secrets + variable APP_PASSWORD)")
        return

    anchor = "def main() -> None:\n"
    if anchor not in txt:
        raise SystemExit("ERROR: No se encontro `def main() -> None:` en app_dashboard.py")

    patched = txt.replace(
        anchor,
        helper_clean + "\n\n\n" + anchor + "    _enforce_optional_cloud_password()\n",
        1,
    )
    app_path.write_text(patched, encoding="utf-8")
    print("  [ACTUALIZADO] app_dashboard.py (candado opcional APP_PASSWORD compatible con Streamlit Cloud)")


def main() -> None:
    root = detect_project_root()

    files_to_create: dict[str, str] = {
        "packages.txt": PACKAGES_TXT,
        "requirements.txt": REQUIREMENTS_TXT,
        ".streamlit/config.toml": STREAMLIT_CONFIG_TOML,
        ".gitignore": GITIGNORE_CONTENT,
        "README.md": README_GITHUB_MD,
        "src/ingestion/canonical_store.py": CANONICAL_STORE_SLIM_CLOUD_PY,
    }

    for rel_path, content in files_to_create.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        clean_text = textwrap.dedent(content).lstrip("\n")
        target.write_text(clean_text, encoding="utf-8")
        print(f"  [GENERADO]    {target.relative_to(root)}")

    eval_dir = root / "data" / "evaluations"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / ".gitkeep").write_text("", encoding="utf-8")

    _patch_dashboard_secrets_gate(root / "app_dashboard.py")
    print(f"\n[EXITO] Proyecto optimizado y listo para Streamlit Community Cloud (Gratis) en: {root}")


if __name__ == "__main__":
    main()