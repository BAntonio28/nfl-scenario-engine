# Archivo: publicar_cambios.py
"""
Publicador inmediato a GitHub + Streamlit Community Cloud con verificacion previa de sintaxis:
- Ejecucion instantanea (1 comando):
    python publicar_cambios.py
    python publicar_cambios.py "Ajuste visual"
- Modo automatico continuo (detecta cualquier cambio guardado en archivos y lo sube solo):
    python publicar_cambios.py --watch
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import subprocess
import sys
import time

WATCH_EXTENSIONS: tuple[str, ...] = (".py", ".toml", ".txt", ".md")
IGNORE_DIRS: set[str] = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache", "raw_cache"}


def _run_git(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], capture_output=True, text=True)


def _verify_python_syntax(root: Path) -> bool:
    for p in root.rglob("*.py"):
        if any(part in IGNORE_DIRS for part in p.parts):
            continue
        try:
            src = p.read_text(encoding="utf-8")
            compile(src, str(p.relative_to(root)), "exec")
        except SyntaxError as exc:
            print(f"[BLOQUEADO POR SINTAXIS] {exc.filename}:{exc.lineno} -> {exc.msg}")
            return False
    return True


def publish_once(message: str = "") -> bool:
    root = Path.cwd()
    if not _verify_python_syntax(root):
        print("[ABORTADO] Corrige el error de sintaxis antes de publicar a la web.")
        return False

    status = _run_git(["status", "--porcelain"])
    if status.returncode != 0:
        print(f"[ERROR GIT] {status.stderr.strip()}")
        return False

    if not status.stdout.strip():
        print("[SIN CAMBIOS] Todo tu codigo ya esta sincronizado con la pagina web.")
        return True

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    commit_msg = message.strip() if message.strip() else f"Actualizacion en vivo ({stamp})"

    print("[1/3] Preparando archivos modificados...")
    add_res = _run_git(["add", "-A"])
    if add_res.returncode != 0:
        print(f"[ERROR git add] {add_res.stderr.strip()}")
        return False

    print(f"[2/3] Confirmando cambio: '{commit_msg}'...")
    commit_res = _run_git(["commit", "-m", commit_msg])
    if commit_res.returncode != 0 and "nothing to commit" not in commit_res.stdout.lower():
        print(f"[ERROR git commit] {commit_res.stderr.strip() or commit_res.stdout.strip()}")
        return False

    print("[3/3] Enviando a GitHub -> Streamlit Cloud actualiza tu pagina de inmediato...")
    push_res = _run_git(["push", "origin", "main"])
    if push_res.returncode != 0:
        print(f"[ERROR git push] {push_res.stderr.strip()}")
        return False

    print("[PUBLICADO EN VIVO] Tu pagina en celular y PC ya recibio la actualizacion.")
    return True


def _snapshot_project(root: Path) -> dict[str, float]:
    snap: dict[str, float] = {}
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if any(part in IGNORE_DIRS for part in p.parts):
            continue
        if p.suffix.lower() in WATCH_EXTENSIONS:
            try:
                snap[str(p.relative_to(root))] = p.stat().st_mtime
            except OSError:
                pass
    return snap


def watch_and_publish(interval_sec: float = 2.0) -> None:
    root = Path.cwd()
    print("=================================================================")
    print(" VIGILANTE EN VIVO ACTIVO (Ctrl + C para detener)")
    print(" Cualquier archivo que guardes se publicara de inmediato en la web")
    print("=================================================================")
    publish_once("Sincronizacion inicial modo en vivo")
    prev = _snapshot_project(root)
    while True:
        time.sleep(interval_sec)
        curr = _snapshot_project(root)
        if curr != prev:
            changed = [k for k in curr if curr.get(k) != prev.get(k)]
            prev = curr
            label = ", ".join(changed[:3]) + ("..." if len(changed) > 3 else "")
            print(f"\n[CAMBIO DETECTADO] {label}")
            publish_once(f"Auto-sync: {label}")
            prev = _snapshot_project(root)


def main() -> None:
    args = sys.argv[1:]
    if "--watch" in args:
        watch_and_publish()
        return
    msg = " ".join(a for a in args if not a.startswith("--"))
    ok = publish_once(msg)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
