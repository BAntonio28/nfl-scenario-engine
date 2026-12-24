# Archivo: preparar_despliegue_huggingface.py
"""
Preparador automatico de despliegue en la nube para Hugging Face Spaces (Docker + Streamlit):
Mantiene intactos src/contracts/ y el motor matematico, generando y ajustando:
1) Dockerfile: contenedor Python 3.12 optimizado para Hugging Face Spaces (uid 1000, libgomp1 para LightGBM,
   cache Numba en /tmp y puerto 7860).
2) requirements.txt: dependencias exactas de produccion para el servidor Linux.
3) .streamlit/config.toml: fija el tema oscuro oficial en celulares y navegadores (evita texto blanco sobre
   fondo claro si el telefono esta en modo dia) y optimiza el servidor headless.
4) .gitignore y .dockerignore: excluyen .venv y los Parquet pesados (data/canonical, data/raw_cache), pero
   conservan data/evaluations/*.json para que la Pestana 6 de Auditoria funcione al instante en la nube.
5) README.md: incluye el encabezado YAML obligatorio de Hugging Face Spaces (sdk: docker, app_port: 7860).
6) src/ingestion/canonical_store.py: descarga secuencial con liberacion de RAM (gc.collect) para contenedores.
7) app_dashboard.py: agrega candado opcional por contrasena mediante la variable secreta APP_PASSWORD.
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


DOCKERFILE_CONTENT = """
FROM python:3.12-slim

# Instalar libgomp1 (requerido por LightGBM y Numba) y utilidades de red/certificados
RUN apt-get update && apt-get install -y --no-install-recommends \\
    libgomp1 \\
    ca-certificates \\
    curl \\
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces ejecuta contenedores con uid 1000 por seguridad
RUN useradd -m -u 1000 user

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \\
    PYTHONUNBUFFERED=1 \\
    PIP_NO_CACHE_DIR=1 \\
    NUMBA_CACHE_DIR=/tmp/numba_cache \\
    MPLCONFIGDIR=/tmp/mpl_cache \\
    STREAMLIT_SERVER_HEADLESS=true \\
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

COPY --chown=user:user . /app

# Asegurar permisos de escritura para descarga automatica de Parquet en /app/data
RUN mkdir -p /app/data/canonical /app/data/raw_cache /app/data/evaluations /tmp/numba_cache \\
    && chown -R user:user /app /tmp/numba_cache

USER user

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=45s --retries=3 \\
    CMD curl --fail http://localhost:7860/_stcore/health || exit 1

CMD ["python", "-m", "streamlit", "run", "app_dashboard.py", "--server.port=7860", "--server.address=0.0.0.0"]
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
enableCORS = false
enableXsrfProtection = false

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

# Datos pesados descargables automaticamente desde nflverse (NO subir a Git/Docker)
data/canonical/*.parquet
data/raw_cache/

# Conservar reportes JSON ligeros de auditoria Walk-Forward para la Pestana 6
!data/evaluations/
!data/evaluations/*.json

# Archivos locales del sistema operativo
.DS_Store
Thumbs.db
.env
"""


README_HF_MD = """
---
title: NFL Scenario Engine
emoji: 🏈
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
pinned: false
---

# 🏈 NFL Scenario Engine — Simulador Monte Carlo por Escenarios

Motor jerárquico *Point-in-Time* (`Polars` + `LightGBM` + `Numba` + `Streamlit` + `Plotly`) para proyección probabilística de partidos y jugadores de la NFL a través de 5 regímenes de marcador.

## Características Principales
- **Candado Estricto Point-in-Time:** Entrena y clasifica únicamente con información previa a la semana proyectada.
- **Simulación Jugada a Jugada (`Numba`):** 2,000 a 10,000 simulaciones con reloj, *downs*, zona roja, prórroga y ajustes por clima.
- **Reporte Oficial de Lesiones NFL:** Traducción automática de estatus `Out`, `Doubtful` y `Questionable` (`DNP` / `Limited`) más simulador interactivo de bajas y descanso de *Playoffs*.
- **Analítica Visual Completa:** Rangos `P10 / P50 / P90` por escenario, tendencia de últimos 5 partidos reales, comparador Cara a Cara, rankings NFL `#1 a #32` y auditoría *Walk-Forward* (Capa 5).
"""


CANONICAL_STORE_CLOUD_PY = """
from __future__ import annotations

import gc
import os
from pathlib import Path
import polars as pl


def sync_canonical_store(
    seasons: list[int],
    base_data_dir: Path = Path("data"),
    force_clear_cache: bool = True,
) -> dict[str, Path]:
    \"\"\"
    Sincroniza tablas canonicas desde nflverse de forma secuencial liberando RAM entre tablas,
    ideal tanto para PC local como para contenedores en la nube (Hugging Face Spaces).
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

    pbp = nfl.load_pbp(seasons=seasons)
    pbp.write_parquet(paths["pbp"])
    del pbp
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

    gc.collect()
    return paths
"""


PASSWORD_GATE_HELPER = """
def _enforce_optional_cloud_password() -> None:
    \"\"\"
    Si existe la variable de entorno APP_PASSWORD (configurada en Hugging Face Secrets),
    solicita la clave antes de mostrar el Dashboard. En PC local (sin APP_PASSWORD) no pide nada.
    \"\"\"
    import hmac
    import os

    expected_pwd = os.environ.get("APP_PASSWORD", "").strip()
    if not expected_pwd:
        return

    if bool(st.session_state.get("_auth_ok", False)):
        return

    st.markdown("## 🔒 Acceso Protegido — NFL Scenario Engine")
    st.caption("Ingresa tu clave personal configurada en `APP_PASSWORD` para abrir el simulador.")
    entered = st.text_input("Clave de acceso", type="password", key="_pwd_input")
    if st.button("Entrar al Dashboard", type="primary"):
        if hmac.compare_digest(entered.strip(), expected_pwd):
            st.session_state["_auth_ok"] = True
            st.rerun()
        else:
            st.error("Clave incorrecta.")
    st.stop()
"""


def _patch_dashboard_password_gate(app_path: Path) -> None:
    txt = app_path.read_text(encoding="utf-8")
    if "_enforce_optional_cloud_password" in txt:
        print("  [OK]          app_dashboard.py ya cuenta con candado opcional APP_PASSWORD")
        return

    anchor = "def main() -> None:\n"
    if anchor not in txt:
        raise SystemExit("ERROR: No se encontro `def main() -> None:` en app_dashboard.py")

    helper_clean = textwrap.dedent(PASSWORD_GATE_HELPER).strip() + "\n\n\n"
    patched = txt.replace(
        anchor,
        helper_clean + anchor + "    _enforce_optional_cloud_password()\n",
        1,
    )
    app_path.write_text(patched, encoding="utf-8")
    print("  [ACTUALIZADO] app_dashboard.py (candado opcional APP_PASSWORD para la nube)")


def main() -> None:
    root = detect_project_root()

    files_to_create: dict[str, str] = {
        "Dockerfile": DOCKERFILE_CONTENT,
        "requirements.txt": REQUIREMENTS_TXT,
        ".streamlit/config.toml": STREAMLIT_CONFIG_TOML,
        ".gitignore": GITIGNORE_CONTENT,
        ".dockerignore": GITIGNORE_CONTENT,
        "README.md": README_HF_MD,
        "src/ingestion/canonical_store.py": CANONICAL_STORE_CLOUD_PY,
    }

    for rel_path, content in files_to_create.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        clean_text = textwrap.dedent(content).lstrip("\n")
        target.write_text(clean_text, encoding="utf-8")
        print(f"  [GENERADO]    {target.relative_to(root)}")

    # Crear archivo .gitkeep en data/evaluations para asegurar la carpeta en Git
    eval_dir = root / "data" / "evaluations"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / ".gitkeep").write_text("", encoding="utf-8")

    _patch_dashboard_password_gate(root / "app_dashboard.py")
    print(f"\n[EXITO] Proyecto listo para subir a Hugging Face Spaces desde: {root}")


if __name__ == "__main__":
    main()