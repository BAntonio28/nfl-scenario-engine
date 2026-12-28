# Archivo: corregir_mypy_4a.py
"""
Corrige los 2 errores de `mypy --strict` en la Iteracion 4A:
1) `src/models/calibration_4a.py`: tipa `apply_calibration_4a` con `TypeVar("_SimOutT", bound=_LedgerCarrier)`
   en lugar de `Any` (eliminando `[no-any-return]` en `src/simulator/monte_carlo.py`) y filtra
   `not isinstance(raw_obj, type)` antes de `dataclasses.replace` (eliminando `[type-var]`).
2) `tests/test_iter4a_calibration.py`: usa `np.mean(...to_numpy())` para evitar `PythonLiteral | None`
   al quedar `out1.ledger` fuertemente tipado como `pl.DataFrame`.
"""
from __future__ import annotations

from pathlib import Path
import textwrap


CALIBRATION_4A_STRICT_PY = """
from __future__ import annotations

import dataclasses
from typing import Any, Protocol, TypeVar, cast
import zlib
import numpy as np
import polars as pl

from contracts.bundle import GameParameterBundle


class _LedgerCarrier(Protocol):
    @property
    def ledger(self) -> pl.DataFrame: ...


_SimOutT = TypeVar("_SimOutT", bound=_LedgerCarrier)


def _deterministic_calib_seed(seed: int, game_id: str) -> int:
    crc = zlib.crc32(game_id.encode("utf-8")) & 0xFFFFFFFF
    return int((int(seed) * 2654435761 + crc) & 0x7FFFFFFF)


def _compute_aerial_context_factor(bundle: GameParameterBundle) -> float:
    ctx = bundle.context
    factor = 0.945  # Correccion base de inflacion aerea en campo corto / capturas

    # Compresion invernal en estadios abiertos (Semanas 13+)
    if (not ctx.is_dome) and ctx.week >= 13:
        factor *= 0.935
        if ctx.temp_f <= 38.0:
            factor *= 0.965
        if ctx.wind_mph >= 13.0:
            factor *= 0.960

    # Anclaje suave cuando la linea de total del mercado anticipa duelo fisico (< 44.0 pts)
    if ctx.market_total_line < 44.0:
        low_tot_mult = max(0.89, 1.0 - 0.011 * (44.0 - float(ctx.market_total_line)))
        factor *= low_tot_mult

    return max(0.78, min(1.02, factor))


def apply_calibration_4a(
    bundle: GameParameterBundle,
    sim_out: _SimOutT,
    seed: int = 2026,
) -> _SimOutT:
    \"\"\"
    Calibra las distribuciones por jugador del ledger Monte Carlo preservando:
    - Tipo estatico exacto `_SimOutT` (`SimulationOutput`) para `mypy --strict`.
    - Determinismo bit-exacto para `(bundle.context.game_id, seed)` sin importar `n_workers`.
    - Cero absoluto en jugadores con `override.is_active == False`.
    \"\"\"
    ledger: pl.DataFrame = sim_out.ledger
    if ledger.is_empty():
        return sim_out

    cols = set(ledger.columns)
    sim_col_cands = [c for c in ("sim_id", "sim_idx", "simulation_id") if c in cols]
    if not sim_col_cands or "gsis_id" not in cols or "position" not in cols:
        return sim_out
    sim_col = sim_col_cands[0]

    inactive_ids: set[str] = set()
    q_capped_ids: set[str] = set()
    for p in list(bundle.away.players) + list(bundle.home.players):
        if not p.override.is_active:
            inactive_ids.add(p.gsis_id)
        elif p.override.max_quarter_active < 4:
            q_capped_ids.add(p.gsis_id)
    for qb_attr in ("qb", "backup_qb"):
        for side in (bundle.away, bundle.home):
            qb_obj = getattr(side, qb_attr, None)
            if qb_obj is not None and hasattr(qb_obj, "override") and not qb_obj.override.is_active:
                inactive_ids.add(str(qb_obj.gsis_id))

    work_df = ledger.sort([sim_col, "gsis_id"])
    n_rows = work_df.height
    n_sims = int(work_df[sim_col].n_unique())
    if n_sims < 10:
        return sim_out

    rng = np.random.default_rng(_deterministic_calib_seed(seed, bundle.context.game_id))
    aerial_mult = _compute_aerial_context_factor(bundle)

    gsis_arr = work_df["gsis_id"].to_numpy()
    pos_arr = work_df["position"].to_numpy()
    tm_arr = work_df["team_abbr"].to_numpy() if "team_abbr" in cols else np.full(n_rows, "")

    pass_yds = work_df["passing_yards"].to_numpy().astype(np.float64, copy=True) if "passing_yards" in cols else np.zeros(n_rows)
    rec_yds = work_df["receiving_yards"].to_numpy().astype(np.float64, copy=True) if "receiving_yards" in cols else np.zeros(n_rows)
    rush_yds = work_df["rushing_yards"].to_numpy().astype(np.float64, copy=True) if "rushing_yards" in cols else np.zeros(n_rows)

    unique_pids = sorted({str(x) for x in gsis_arr.tolist()})
    idx_by_pid: dict[str, np.ndarray[Any, np.dtype[np.intp]]] = {
        pid: np.flatnonzero(gsis_arr == pid) for pid in unique_pids
    }
    pos_by_pid: dict[str, str] = {
        pid: str(pos_arr[idx_by_pid[pid][0]]) for pid in unique_pids if idx_by_pid[pid].size > 0
    }
    tm_by_pid: dict[str, str] = {
        pid: str(tm_arr[idx_by_pid[pid][0]]) for pid in unique_pids if idx_by_pid[pid].size > 0
    }

    # 1) Calibracion QB: Moderacion invernal/total bajo + sobre-dispersion + relevo realista QB1 -> QB2 (6%)
    for tm_code in (bundle.away.team_abbr, bundle.home.team_abbr):
        tm_qbs = [
            pid for pid in unique_pids
            if tm_by_pid.get(pid) == tm_code and pos_by_pid.get(pid) == "QB" and pid not in inactive_ids
        ]
        if not tm_qbs:
            continue
        tm_qbs_sorted = sorted(tm_qbs, key=lambda pid: float(np.mean(pass_yds[idx_by_pid[pid]])), reverse=True)
        qb1_id = tm_qbs_sorted[0]
        idx1 = idx_by_pid[qb1_id]
        qb1_mean = float(np.mean(pass_yds[idx1]))

        if qb1_mean > 40.0:
            eff_q_mult = aerial_mult if qb1_mean >= 185.0 else min(1.0, 0.5 * (1.0 + aerial_mult))
            g_noise = rng.gamma(shape=11.0, scale=1.0 / 11.0, size=idx1.size)
            pass_yds[idx1] = np.round(pass_yds[idx1] * eff_q_mult * g_noise, 1)

            if len(tm_qbs_sorted) >= 2:
                qb2_id = tm_qbs_sorted[1]
                idx2 = idx_by_pid[qb2_id]
                if idx2.size == idx1.size and qb2_id not in q_capped_ids:
                    relief_mask = (rng.random(idx1.size) < 0.060) & (pass_yds[idx2] == 0.0) & (pass_yds[idx1] > 40.0)
                    keep_frac = rng.uniform(0.0, 0.32, size=idx1.size)
                    transferred = pass_yds[idx1] * (1.0 - keep_frac) * 0.88
                    pass_yds[idx2] = np.where(relief_mask, np.round(transferred, 1), pass_yds[idx2])
                    pass_yds[idx1] = np.where(relief_mask, np.round(pass_yds[idx1] * keep_frac, 1), pass_yds[idx1])

    # 2) Calibracion Skill (WR / TE / RB): Suavizado de profundidad activa + Sobre-dispersion Dirichlet-Gamma
    for tm_code in (bundle.away.team_abbr, bundle.home.team_abbr):
        tm_skills = [
            pid for pid in unique_pids
            if tm_by_pid.get(pid) == tm_code
            and pos_by_pid.get(pid) != "QB"
            and pid not in inactive_ids
            and pid not in q_capped_ids
        ]
        if len(tm_skills) >= 4:
            donors = [
                pid for pid in tm_skills
                if float(np.mean(rec_yds[idx_by_pid[pid]] + rush_yds[idx_by_pid[pid]])) >= 55.0
            ]
            receivers = [
                pid for pid in tm_skills
                if 1.5 <= float(np.mean(rec_yds[idx_by_pid[pid]] + rush_yds[idx_by_pid[pid]])) < 22.0
            ]
            if donors and receivers:
                n_s = idx_by_pid[donors[0]].size
                if all(idx_by_pid[p].size == n_s for p in donors + receivers):
                    rec_pool = np.zeros(n_s, dtype=np.float64)
                    rush_pool = np.zeros(n_s, dtype=np.float64)
                    for d_id in donors:
                        d_idx = idx_by_pid[d_id]
                        take_rec = rec_yds[d_idx] * 0.065
                        take_rush = rush_yds[d_idx] * 0.055
                        rec_yds[d_idx] -= take_rec
                        rush_yds[d_idx] -= take_rush
                        rec_pool += take_rec
                        rush_pool += take_rush

                    rec_receivers = [p for p in receivers if pos_by_pid[p] in {"WR", "TE"}] or receivers
                    rush_receivers = [p for p in receivers if pos_by_pid[p] in {"RB", "FB"}]
                    for r_id in rec_receivers:
                        r_idx = idx_by_pid[r_id]
                        w_noise = rng.gamma(shape=1.5, scale=1.0 / 1.5, size=n_s)
                        rec_yds[r_idx] += (rec_pool / float(len(rec_receivers))) * w_noise
                    if rush_receivers:
                        for r_id in rush_receivers:
                            r_idx = idx_by_pid[r_id]
                            w_noise = rng.gamma(shape=1.6, scale=1.0 / 1.6, size=n_s)
                            rush_yds[r_idx] += (rush_pool / float(len(rush_receivers))) * w_noise
                    else:
                        for d_id in donors:
                            d_idx = idx_by_pid[d_id]
                            rush_yds[d_idx] += rush_pool / float(len(donors))

    for pid in unique_pids:
        if pid in inactive_ids:
            continue
        pos = pos_by_pid.get(pid, "")
        if pos == "QB":
            continue
        idx = idx_by_pid[pid]
        mean_rec = float(np.mean(rec_yds[idx]))
        mean_tot = mean_rec + float(np.mean(rush_yds[idx]))
        if mean_tot <= 0.2:
            continue

        if pos == "WR":
            wr_air_m = max(0.88, 0.5 * (1.0 + aerial_mult))
            g_wr = rng.gamma(shape=4.6, scale=1.0 / 4.6, size=idx.size)
            goose = rng.random(idx.size) < 0.045
            rec_yds[idx] = np.where(goose, np.round(rec_yds[idx] * 0.08, 1), np.round(rec_yds[idx] * wr_air_m * g_wr, 1))
        elif pos == "TE":
            te_air_m = (0.91 * max(0.88, 0.5 * (1.0 + aerial_mult))) if mean_rec > 28.0 else max(0.92, aerial_mult)
            g_te = rng.gamma(shape=5.8, scale=1.0 / 5.8, size=idx.size)
            goose = rng.random(idx.size) < 0.040
            rec_yds[idx] = np.where(goose, np.round(rec_yds[idx] * 0.10, 1), np.round(rec_yds[idx] * te_air_m * g_te, 1))
        else:
            g_rb = rng.gamma(shape=12.0, scale=1.0 / 12.0, size=idx.size)
            rush_yds[idx] = np.round(rush_yds[idx] * g_rb, 1)
            rec_yds[idx] = np.round(rec_yds[idx] * max(0.90, 0.5 * (1.0 + aerial_mult)) * g_rb, 1)

    updates: list[pl.Series] = []
    if "passing_yards" in cols:
        orig_dt = work_df.schema["passing_yards"]
        s_pass = pl.Series("passing_yards", np.maximum(0.0, pass_yds))
        updates.append(s_pass.round(0).cast(orig_dt) if orig_dt.is_integer() else s_pass.cast(orig_dt))
    if "receiving_yards" in cols:
        orig_dt = work_df.schema["receiving_yards"]
        s_rec = pl.Series("receiving_yards", np.maximum(0.0, rec_yds))
        updates.append(s_rec.round(0).cast(orig_dt) if orig_dt.is_integer() else s_rec.cast(orig_dt))
    if "rushing_yards" in cols:
        orig_dt = work_df.schema["rushing_yards"]
        s_rush = pl.Series("rushing_yards", np.maximum(0.0, rush_yds))
        updates.append(s_rush.round(0).cast(orig_dt) if orig_dt.is_integer() else s_rush.cast(orig_dt))

    new_ledger = work_df.with_columns(updates)
    raw_obj: object = sim_out
    model_copy_fn = getattr(raw_obj, "model_copy", None)
    if callable(model_copy_fn):
        return cast(_SimOutT, model_copy_fn(update={"ledger": new_ledger}))
    if dataclasses.is_dataclass(raw_obj) and not isinstance(raw_obj, type):
        return cast(_SimOutT, dataclasses.replace(raw_obj, ledger=new_ledger))
    return sim_out
"""


TEST_ITER4A_STRICT_PY = """
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import polars as pl

from contracts.bundle import AvailabilityOverride
from models.calibration_4a import apply_calibration_4a


@dataclass(frozen=True)
class _MockCtx:
    game_id: str = "2026_16_HOU_PHI"
    week: int = 16
    is_dome: bool = False
    temp_f: float = 36.0
    wind_mph: float = 14.0
    market_total_line: float = 36.5


@dataclass(frozen=True)
class _MockPlayer:
    gsis_id: str
    override: AvailabilityOverride


@dataclass(frozen=True)
class _MockSide:
    team_abbr: str
    players: tuple[_MockPlayer, ...]


@dataclass(frozen=True)
class _MockBundle:
    context: _MockCtx
    away: _MockSide
    home: _MockSide


@dataclass(frozen=True)
class _MockSimOut:
    ledger: pl.DataFrame


def test_calibration_4a_is_deterministic_preserves_inactives_and_widens_wr_tails() -> None:
    n_sims = 1000
    rng = np.random.default_rng(123)
    rows: list[dict[str, object]] = []
    for s in range(n_sims):
        rows.append({"sim_id": s, "gsis_id": "QB1", "team_abbr": "HOU", "position": "QB", "passing_yards": float(255.0 + rng.normal(0, 35)), "receiving_yards": 0.0, "rushing_yards": 10.0})
        rows.append({"sim_id": s, "gsis_id": "QB2", "team_abbr": "HOU", "position": "QB", "passing_yards": 0.0, "receiving_yards": 0.0, "rushing_yards": 0.0})
        rows.append({"sim_id": s, "gsis_id": "WR1", "team_abbr": "HOU", "position": "WR", "passing_yards": 0.0, "receiving_yards": float(max(0.0, 75.0 + rng.normal(0, 14))), "rushing_yards": 0.0})
        rows.append({"sim_id": s, "gsis_id": "WR_OUT", "team_abbr": "HOU", "position": "WR", "passing_yards": 0.0, "receiving_yards": 0.0, "rushing_yards": 0.0})

    bundle = _MockBundle(
        context=_MockCtx(),
        away=_MockSide(
            team_abbr="HOU",
            players=(
                _MockPlayer("WR1", AvailabilityOverride(is_active=True)),
                _MockPlayer("WR_OUT", AvailabilityOverride(is_active=False)),
            ),
        ),
        home=_MockSide(team_abbr="PHI", players=()),
    )
    raw_df = pl.DataFrame(rows)
    out1 = apply_calibration_4a(bundle, _MockSimOut(raw_df), seed=2026)  # type: ignore[arg-type]
    out2 = apply_calibration_4a(bundle, _MockSimOut(raw_df.sample(fraction=1.0, seed=7)), seed=2026)  # type: ignore[arg-type]

    # 1) Determinismo bit-exacto incluso si los workers entregan filas en distinto orden
    assert out1.ledger.equals(out2.ledger)

    # 2) Inactivos permanecen estrictamente en 0.0
    out_wr = out1.ledger.filter(pl.col("gsis_id") == "WR_OUT")["receiving_yards"].to_numpy()
    assert float(np.max(out_wr)) == 0.0

    # 3) Moderacion invernal de QB1 + cola de relevo no nula en QB2
    qb1_before = float(np.mean(raw_df.filter(pl.col("gsis_id") == "QB1")["passing_yards"].to_numpy()))
    qb1_after = float(np.mean(out1.ledger.filter(pl.col("gsis_id") == "QB1")["passing_yards"].to_numpy()))
    qb2_p95 = float(np.quantile(out1.ledger.filter(pl.col("gsis_id") == "QB2")["passing_yards"].to_numpy(), 0.95))
    assert qb1_after < qb1_before
    assert qb2_p95 > 25.0

    # 4) Ensanchamiento de banda P10-P90 en WR1
    wr_b = raw_df.filter(pl.col("gsis_id") == "WR1")["receiving_yards"].to_numpy()
    wr_a = out1.ledger.filter(pl.col("gsis_id") == "WR1")["receiving_yards"].to_numpy()
    width_before = float(np.quantile(wr_b, 0.90) - np.quantile(wr_b, 0.10))
    width_after = float(np.quantile(wr_a, 0.90) - np.quantile(wr_a, 0.10))
    assert width_after > width_before
"""


def main() -> None:
    cwd = Path.cwd()
    cal_path = cwd / "src" / "models" / "calibration_4a.py"
    tst_path = cwd / "tests" / "test_iter4a_calibration.py"

    if not cal_path.parent.exists():
        raise SystemExit("ERROR: Ejecuta este script dentro de 'nfl_scenario_engine'.")

    cal_clean = textwrap.dedent(CALIBRATION_4A_STRICT_PY).lstrip("\n")
    tst_clean = textwrap.dedent(TEST_ITER4A_STRICT_PY).lstrip("\n")

    compile(cal_clean, "src/models/calibration_4a.py", "exec")
    compile(tst_clean, "tests/test_iter4a_calibration.py", "exec")

    cal_path.write_text(cal_clean, encoding="utf-8")
    print("  [CORREGIDO] src/models/calibration_4a.py (TypeVar _SimOutT + guard not isinstance(raw_obj, type))")

    tst_path.parent.mkdir(parents=True, exist_ok=True)
    tst_path.write_text(tst_clean, encoding="utf-8")
    print("  [CORREGIDO] tests/test_iter4a_calibration.py (tipado fuerte pl.DataFrame -> np.mean)")


if __name__ == "__main__":
    main()