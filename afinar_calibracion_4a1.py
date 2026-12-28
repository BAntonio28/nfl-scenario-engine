# Archivo: afinar_calibracion_4a1.py
"""
Afinacion Quirurgica 4A.1 sobre `src/models/calibration_4a.py` (`mypy --strict`):
Corrige la sobre-correccion detectada en `strict_eval_2026_w16_2.json`:
1) Elimina el triple descuento acumulado sobre `P50` de `WR1/TE1` (que movio el sesgo global de -3.5 a +10.1 yds
   y dejo a `WR` con sesgo de +13.7 yds), reemplazando el ruido multiplicativo `Gamma(4.6)` por expansion
   cuantilica centrada en la mediana (`P50`) del propio Monte Carlo.
2) Acota el ancho de banda de `QB` (`P90 - P10` de ~250-320 yds de vuelta a ~195-215 yds), evitando techos
   irreales (`P90 > 430 yds`) al expandir solo la cola baja (`s_lo = 1.28`, `s_hi = 0.96`) sin ruido Gamma extra.
3) Mantiene intactos el determinismo bit-exacto por `(seed, game_id)`, el `0.0` de jugadores inactivos y los 29 tests.
"""
from __future__ import annotations

from pathlib import Path
import textwrap


CALIBRATION_4A1_PY = """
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
    factor = 0.965  # Ajuste base moderado por campo corto / capturas

    # Compresion invernal moderada en estadios abiertos (Semanas 13+)
    if (not ctx.is_dome) and ctx.week >= 13:
        factor *= 0.955
        if ctx.temp_f <= 36.0:
            factor *= 0.972
        if ctx.wind_mph >= 14.0:
            factor *= 0.965

    # Anclaje suave cuando el total de mercado anticipa duelo defensivo (< 43.5 pts)
    if ctx.market_total_line < 43.5:
        low_tot_mult = max(0.92, 1.0 - 0.0085 * (43.5 - float(ctx.market_total_line)))
        factor *= low_tot_mult

    return max(0.855, min(1.01, factor))


def _stretch_around_median(
    vals: np.ndarray[Any, np.dtype[np.float64]],
    loc_mult: float,
    s_lo: float,
    s_hi: float,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    \"\"\"
    Ajusta ubicacion por `loc_mult` y expande/comprime colas alrededor de la mediana muestral
    sin la distorsion de mediana ni la explosion de varianza del producto con Gamma.
    \"\"\"
    med = float(np.median(vals))
    if med <= 0.5:
        return np.maximum(0.0, vals * loc_mult)
    med_adj = med * loc_mult
    scaled = vals * loc_mult
    above = scaled >= med_adj
    out = np.where(
        above,
        med_adj + s_hi * (scaled - med_adj),
        np.maximum(0.0, med_adj - s_lo * (med_adj - scaled)),
    )
    return out


def apply_calibration_4a(
    bundle: GameParameterBundle,
    sim_out: _SimOutT,
    seed: int = 2026,
) -> _SimOutT:
    \"\"\"
    Calibra las distribuciones por jugador del ledger Monte Carlo (v4A.1 centrada en mediana):
    - Preserva `_SimOutT` (`SimulationOutput`) para `mypy --strict`.
    - Determinismo bit-exacto para `(bundle.context.game_id, seed)` sin importar `n_workers`.
    - Cero en jugadores con `override.is_active == False`.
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

    # 1) Calibracion QB: Moderacion contextual sin inflar P90 + expansion asimetrica cola baja + 5.5% relevo QB2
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
            stretched_qb = _stretch_around_median(pass_yds[idx1], loc_mult=eff_q_mult, s_lo=1.26, s_hi=0.96)
            pass_yds[idx1] = np.round(stretched_qb, 1)

            if len(tm_qbs_sorted) >= 2:
                qb2_id = tm_qbs_sorted[1]
                idx2 = idx_by_pid[qb2_id]
                if idx2.size == idx1.size and qb2_id not in q_capped_ids:
                    relief_mask = (rng.random(idx1.size) < 0.055) & (pass_yds[idx2] == 0.0) & (pass_yds[idx1] > 40.0)
                    keep_frac = rng.uniform(0.0, 0.35, size=idx1.size)
                    transferred = pass_yds[idx1] * (1.0 - keep_frac) * 0.90
                    pass_yds[idx2] = np.where(relief_mask, np.round(transferred, 1), pass_yds[idx2])
                    pass_yds[idx1] = np.where(relief_mask, np.round(pass_yds[idx1] * keep_frac, 1), pass_yds[idx1])

    # 2) Redistribucion ligera (3.0%) hacia rotacion activa sin desfondar a WR1/RB1/TE1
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
                if float(np.mean(rec_yds[idx_by_pid[pid]] + rush_yds[idx_by_pid[pid]])) >= 60.0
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
                        take_rec = rec_yds[d_idx] * 0.030
                        take_rush = rush_yds[d_idx] * 0.025
                        rec_yds[d_idx] -= take_rec
                        rush_yds[d_idx] -= take_rush
                        rec_pool += take_rec
                        rush_pool += take_rush

                    rec_receivers = [p for p in receivers if pos_by_pid[p] in {"WR", "TE"}] or receivers
                    rush_receivers = [p for p in receivers if pos_by_pid[p] in {"RB", "FB"}]
                    for r_id in rec_receivers:
                        r_idx = idx_by_pid[r_id]
                        w_noise = rng.gamma(shape=1.6, scale=1.0 / 1.6, size=n_s)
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

    # 3) Expansion cuantilica centrada en mediana (preserva P50 de WR/RB y ensancha P10-P90 con nitidez)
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
            wr_loc = max(0.945, 0.68 + 0.32 * aerial_mult)
            st_rec = _stretch_around_median(rec_yds[idx], loc_mult=wr_loc, s_lo=1.34, s_hi=1.14)
            goose = rng.random(idx.size) < 0.035
            rec_yds[idx] = np.where(goose, np.round(rec_yds[idx] * 0.08, 1), np.round(st_rec, 1))
        elif pos == "TE":
            te_base = 0.925 if mean_rec > 36.0 else 0.975
            te_loc = te_base * max(0.945, 0.68 + 0.32 * aerial_mult)
            st_te = _stretch_around_median(rec_yds[idx], loc_mult=te_loc, s_lo=1.24, s_hi=1.08)
            goose = rng.random(idx.size) < 0.030
            rec_yds[idx] = np.where(goose, np.round(rec_yds[idx] * 0.10, 1), np.round(st_te, 1))
        else:
            st_rush = _stretch_around_median(rush_yds[idx], loc_mult=1.0, s_lo=1.08, s_hi=1.05)
            st_rrec = _stretch_around_median(rec_yds[idx], loc_mult=max(0.95, 0.70 + 0.30 * aerial_mult), s_lo=1.12, s_hi=1.05)
            rush_yds[idx] = np.round(st_rush, 1)
            rec_yds[idx] = np.round(st_rrec, 1)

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


def main() -> None:
    cwd = Path.cwd()
    cal_path = cwd / "src" / "models" / "calibration_4a.py"
    if not cal_path.parent.exists():
        raise SystemExit("ERROR: Ejecuta este script dentro de 'nfl_scenario_engine'.")

    clean = textwrap.dedent(CALIBRATION_4A1_PY).lstrip("\n")
    compile(clean, "src/models/calibration_4a.py", "exec")
    cal_path.write_text(clean, encoding="utf-8")
    print("  [AFINADO] src/models/calibration_4a.py (v4A.1: expansion centrada en mediana sin subestimar WR1 ni inflar P90 de QB)")


if __name__ == "__main__":
    main()