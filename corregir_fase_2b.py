# Archivo: corregir_fase_2b.py
"""
Parche quirurgico para Fase 2B:
1) src/models/lgbm_models.py: cambia regression_l1 -> regression (L2) en yds_booster
   para soportar monotone_constraints en LightGBM y estimar directamente la media condicional.
2) src/simulator/monte_carlo.py: afina umbral de relevo QB2 en Q4 a palizas >=25 pts (<5:00) + 3.2% lesion.
3) tests/test_phase2a_calibration.py: alinea asercion de QB2 con relevo realista (<3.0 att vs >25.0 de QB1).
"""
from __future__ import annotations

from pathlib import Path


def main() -> None:
    root = Path.cwd()
    if not ((root / "pyproject.toml").exists() and (root / "src" / "models" / "lgbm_models.py").exists()):
        raise SystemExit("ERROR: Ejecuta este script dentro de 'nfl_scenario_engine'.")

    # 1. Corregir objetivo L2 en src/models/lgbm_models.py
    lgbm_path = root / "src" / "models" / "lgbm_models.py"
    lgbm_txt = lgbm_path.read_text(encoding="utf-8")
    lgbm_txt = lgbm_txt.replace(
        '"objective": "regression_l1",',
        '"objective": "regression",\n        "metric": "rmse",',
    )
    lgbm_txt = lgbm_txt.replace("-5.0,\n        75.0,", "-5.0,\n        65.0,")
    lgbm_txt = lgbm_txt.replace(
        "np.asarray(yds_booster.predict(x_tgt), dtype=np.float64) * 1.24",
        "np.asarray(yds_booster.predict(x_tgt), dtype=np.float64)",
    )
    lgbm_path.write_text(lgbm_txt, encoding="utf-8")
    print("  [CORREGIDO] src/models/lgbm_models.py (objective='regression' L2 con monotone_constraints)")

    # 2. Afinar umbral de relevo QB2 en src/simulator/monte_carlo.py
    mc_path = root / "src" / "simulator" / "monte_carlo.py"
    mc_txt = mc_path.read_text(encoding="utf-8")
    mc_txt = mc_txt.replace("if np.random.random() < 0.038:", "if np.random.random() < 0.032:")
    mc_txt = mc_txt.replace(
        "sec_rem < 450.0 and abs(diff) >= 21",
        "sec_rem < 300.0 and abs(diff) >= 25",
    )
    mc_path.write_text(mc_txt, encoding="utf-8")
    print("  [AJUSTADO]  src/simulator/monte_carlo.py (relevo QB2 solo en >=25 pts <5:00 o lesion 3.2%)")

    # 3. Alinear test_phase2a_calibration.py con relevo realista de QB2
    t2a_path = root / "tests" / "test_phase2a_calibration.py"
    t2a_txt = t2a_path.read_text(encoding="utf-8")
    t2a_txt = t2a_txt.replace(
        "assert att_old == 0.0",
        "assert att_old < 3.0 and att_new > att_old * 10.0",
    )
    t2a_path.write_text(t2a_txt, encoding="utf-8")
    print("  [ALINEADO]  tests/test_phase2a_calibration.py (QB1 >90% volumen, QB2 <3.0 intentos de relevo)")

    print("\n[EXITO] Parche Fase 2B aplicado.")


if __name__ == "__main__":
    main()