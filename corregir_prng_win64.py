# Archivo: corregir_prng_win64.py
"""
Parche quirurgico Win64 (LLP64) para el PRNG paralelo de src/simulator/monte_carlo.py:
En Windows x64, `int(...)` dentro de `@numba.njit` convierte enteros a C `long` de 32 bits (`int32`),
truncando la semilla de 64 bits y colapsando `z >> 10` cerca de cero.
Esta version mantiene el estado PRNG directamente en `NDArray[np.uint64]` (64 bits sin signo garantizados
en Windows, Linux y macOS), eliminando truncamientos de 32 bits y el RuntimeWarning de overflow en NumPy.
"""
from __future__ import annotations

import textwrap
from pathlib import Path


MONTE_CARLO_FIXED = """
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, TypeVar, cast
import numba
import numpy as np
from numpy.typing import NDArray
import polars as pl

from contracts.bundle import GameParameterBundle, TeamParameterBundle
from contracts.ledger import validate_simulation_ledger
from contracts.regimes import ALL_REGIMES, classify_score_diff

_F = TypeVar("_F", bound=Callable[..., Any])


def _typed_njit(func: _F) -> _F:
    compiled: Any = numba.njit(fastmath=False)(func)
    return cast(_F, compiled)


def _typed_parallel_njit(func: _F) -> _F:
    compiled: Any = numba.njit(parallel=True, fastmath=False)(func)
    return cast(_F, compiled)


@dataclass(frozen=True)
class SimulationOutput:
    ledger: pl.DataFrame
    home_scores: NDArray[np.int16]
    away_scores: NDArray[np.int16]
    regulation_home_diffs: NDArray[np.int16]
    went_to_ot: NDArray[np.bool_]
    calibrated_scales: tuple[float, float]


@_typed_njit
def _rng_uniform(rng_state: NDArray[np.uint64], sim: int) -> float:
    \"\"\"SplitMix64 nativo en uint64 por hilo (inmune al C long de 32 bits en Windows x64 LLP64).\"\"\"
    s = rng_state[sim] + np.uint64(0x9E3779B97F4A7C15)
    rng_state[sim] = s
    z = (s ^ (s >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    u = float(z >> np.uint64(11)) * (1.0 / 9007199254740992.0)
    if u <= 1e-12:
        return 1e-12
    if u >= 1.0 - 1e-12:
        return 1.0 - 1e-12
    return u


@_typed_njit
def _rng_uniform_range(rng_state: NDArray[np.uint64], sim: int, lo: float, hi: float) -> float:
    u = _rng_uniform(rng_state, sim)
    return lo + (hi - lo) * u


@_typed_njit
def _rng_normal(rng_state: NDArray[np.uint64], sim: int, mean: float, sd: float) -> float:
    u1 = _rng_uniform(rng_state, sim)
    u2 = _rng_uniform(rng_state, sim)
    r = math.sqrt(-2.0 * math.log(u1))
    theta = 6.283185307179586 * u2
    return mean + sd * (r * math.cos(theta))


@_typed_njit
def _rng_exponential(rng_state: NDArray[np.uint64], sim: int, scale: float) -> float:
    u = _rng_uniform(rng_state, sim)
    return -scale * math.log(u)


@_typed_njit
def _rng_gamma(rng_state: NDArray[np.uint64], sim: int, shape: float, scale: float) -> float:
    \"\"\"Metodo exacto no recursivo de Marsaglia y Tsang para cualquier shape > 0.\"\"\"
    boost = 1.0
    eff_shape = shape
    if eff_shape < 1.0:
        u_b = _rng_uniform(rng_state, sim)
        boost = u_b ** (1.0 / max(0.05, eff_shape))
        eff_shape = eff_shape + 1.0
    d = eff_shape - (1.0 / 3.0)
    c = 1.0 / math.sqrt(9.0 * d)
    while True:
        z = _rng_normal(rng_state, sim, 0.0, 1.0)
        v = 1.0 + c * z
        if v <= 0.0:
            continue
        v3 = v * v * v
        u = _rng_uniform(rng_state, sim)
        z2 = z * z
        if u < 1.0 - 0.0331 * z2 * z2:
            return scale * d * v3 * boost
        if math.log(u) < 0.5 * z2 + d * (1.0 - v3 + math.log(v3)):
            return scale * d * v3 * boost


def _build_sim_seeds(n_sims: int, seed: int) -> NDArray[np.uint64]:
    \"\"\"Genera semillas uint64 en Python puro (sin RuntimeWarning de overflow en NumPy).\"\"\"
    mask64 = 0xFFFFFFFFFFFFFFFF
    base = ((int(seed) & mask64) * 0x9E3779B97F4A7C15) & mask64
    seeds_py = [
        ((base + ((i + 1) * 0xBF58476D1CE4E5B9)) & mask64) or 0x94D049BB133111EB
        for i in range(n_sims)
    ]
    return np.array(seeds_py, dtype=np.uint64)


@_typed_parallel_njit
def _simulate_batch_kernel(
    n_sims: int,
    rng_state: NDArray[np.uint64],
    tactics: NDArray[np.float64],
    tgt_shares: NDArray[np.float64],
    car_shares: NDArray[np.float64],
    eff: NDArray[np.float64],
    is_active: NDArray[np.bool_],
    max_qtr: NDArray[np.int32],
    is_qb: NDArray[np.bool_],
    n_team_players: NDArray[np.int32],
    off_scale: NDArray[np.float64],
) -> tuple[
    NDArray[np.int16],
    NDArray[np.int16],
    NDArray[np.bool_],
    NDArray[np.float32],
    NDArray[np.int16],
]:
    max_p = tgt_shares.shape[2]

    out_scores = np.zeros((n_sims, 2), dtype=np.int16)
    out_reg_diff_home = np.zeros(n_sims, dtype=np.int16)
    out_ot = np.zeros(n_sims, dtype=np.bool_)
    out_stats = np.zeros((n_sims, 2, max_p, 12), dtype=np.float32)
    out_regime_snaps = np.zeros((n_sims, 2, 5), dtype=np.int16)

    all_tgt_tilt = np.ones((n_sims, 2, max_p), dtype=np.float64)
    all_car_tilt = np.ones((n_sims, 2, max_p), dtype=np.float64)

    for sim in numba.prange(n_sims):
        _ = _rng_uniform(rng_state, sim)

        gp0 = min(0.15, max(-0.15, _rng_normal(rng_state, sim, 0.0, 0.065)))
        gp1 = min(0.15, max(-0.15, _rng_normal(rng_state, sim, 0.0, 0.065)))

        pd0 = min(1.36, max(0.70, _rng_normal(rng_state, sim, 1.0, 0.115)))
        pd1 = min(1.36, max(0.70, _rng_normal(rng_state, sim, 1.0, 0.115)))

        rd0 = min(1.46, max(0.62, _rng_normal(rng_state, sim, 1.0, 0.158)))
        rd1 = min(1.46, max(0.62, _rng_normal(rng_state, sim, 1.0, 0.158)))

        rz0 = min(1.40, max(0.66, _rng_normal(rng_state, sim, 1.0, 0.145)))
        rz1 = min(1.40, max(0.66, _rng_normal(rng_state, sim, 1.0, 0.145)))

        qex0 = _rng_uniform_range(rng_state, sim, 700.0, 2900.0) if _rng_uniform(rng_state, sim) < 0.028 else -1.0
        qex1 = _rng_uniform_range(rng_state, sim, 700.0, 2900.0) if _rng_uniform(rng_state, sim) < 0.028 else -1.0

        for t in range(2):
            for i in range(n_team_players[t]):
                pt_val = _rng_normal(rng_state, sim, 1.0, 0.20)
                pc_val = _rng_normal(rng_state, sim, 1.0, 0.33)
                all_tgt_tilt[sim, t, i] = min(1.62, max(0.48, pt_val))
                all_car_tilt[sim, t, i] = min(1.78, max(0.38, pc_val))

        score_0 = 0
        score_1 = 0
        pos = 0 if _rng_uniform(rng_state, sim) < 0.5 else 1
        first_half_starter = pos
        second_half_kicked = False

        sec_rem = 3600.0
        yardline = 75.0
        down = 1
        ydstogo = 10.0
        is_ot = False
        reg_diff_home = 0

        while True:
            if not is_ot:
                if sec_rem <= 0.0:
                    reg_diff_home = score_0 - score_1
                    if score_0 == score_1:
                        is_ot = True
                        out_ot[sim] = True
                        sec_rem = 600.0
                        pos = 0 if _rng_uniform(rng_state, sim) < 0.5 else 1
                        yardline = 75.0
                        down = 1
                        ydstogo = 10.0
                    else:
                        break
            else:
                if sec_rem <= 0.0:
                    break

            if is_ot:
                qtr = 5
            else:
                qtr = 4 - int((sec_rem - 0.001) // 900.0)
                if qtr < 1:
                    qtr = 1
                elif qtr > 4:
                    qtr = 4

                if (not second_half_kicked) and sec_rem <= 1800.0:
                    second_half_kicked = True
                    sec_rem = 1800.0
                    qtr = 3
                    pos = 1 - first_half_starter
                    yardline = 75.0
                    down = 1
                    ydstogo = 10.0

            diff = (score_0 - score_1) if pos == 0 else (score_1 - score_0)
            if diff >= 9:
                reg = 0
            elif diff >= 1:
                reg = 1
            elif diff == 0:
                reg = 2
            elif diff >= -8:
                reg = 3
            else:
                reg = 4

            if down == 4:
                go_for_it = False
                if ydstogo <= 1.5 and yardline <= 55.0 and yardline > 3.0:
                    if _rng_uniform(rng_state, sim) < 0.54:
                        go_for_it = True
                if (not is_ot) and sec_rem < 540.0 and diff <= -9 and ydstogo <= 7.0 and yardline <= 68.0:
                    go_for_it = True
                if (not is_ot) and sec_rem < 300.0 and diff < 0:
                    if diff < -3 or yardline > 38.0 or ydstogo <= 4.0:
                        go_for_it = True

                if not go_for_it:
                    if yardline <= 38.0:
                        fg_dist = yardline + 17.0
                        fg_prob = max(0.35, min(0.97, 1.05 - 0.011 * max(0.0, fg_dist - 25.0)))
                        sec_rem -= 11.0
                        if _rng_uniform(rng_state, sim) < fg_prob:
                            if pos == 0:
                                score_0 += 3
                            else:
                                score_1 += 3
                            if is_ot and abs(score_0 - score_1) > 0 and sec_rem < 420.0:
                                break
                            pos = 1 - pos
                            yardline = 75.0
                        else:
                            pos = 1 - pos
                            yardline = min(80.0, 100.0 - max(20.0, yardline + 7.0))
                    else:
                        sec_rem -= 13.0
                        net_punt = _rng_normal(rng_state, sim, 41.5, 6.0)
                        new_opp_yl = 100.0 - max(5.0, yardline - net_punt)
                        if new_opp_yl > 95.0:
                            new_opp_yl = 80.0
                        pos = 1 - pos
                        yardline = max(20.0, min(95.0, new_opp_yl))
                    down = 1
                    ydstogo = min(10.0, yardline)
                    continue

            out_regime_snaps[sim, pos, reg] += 1
            gp_tm = gp0 if pos == 0 else gp1
            pd_tm = pd0 if pos == 0 else pd1
            rd_tm = rd0 if pos == 0 else rd1
            rz_tm = rz0 if pos == 0 else rz1
            qex_tm = qex0 if pos == 0 else qex1

            base_pace = tactics[pos, reg, 0]
            pass_prob = min(0.90, max(0.14, tactics[pos, reg, 1] + gp_tm))
            sack_prob = tactics[pos, reg, 2]
            scr_prob = tactics[pos, reg, 3]

            pace_mult = 1.22
            oob_bonus = 0.0
            shell_catch_boost = 1.0
            sit_pass = pass_prob

            if not is_ot:
                elapsed_frac = (3600.0 - sec_rem) / 3600.0
                if diff <= -9:
                    pace_mult = 0.98 - 0.28 * elapsed_frac
                    oob_bonus = 0.17 * elapsed_frac
                    sit_pass = min(0.91, sit_pass + 0.15 * elapsed_frac)
                    if yardline > 20.0 and sec_rem < 2400.0:
                        shell_catch_boost = 1.08
                elif diff <= -1 and sec_rem < 1150.0:
                    late_u = (1150.0 - sec_rem) / 1150.0
                    pace_mult = 1.08 - 0.25 * late_u
                    oob_bonus = 0.13 * late_u
                    sit_pass = min(0.89, sit_pass + 0.12 * late_u)
                    if yardline > 24.0:
                        shell_catch_boost = 1.04
                elif diff >= 9:
                    pace_mult = 1.24 + 0.30 * elapsed_frac
                    sit_pass = max(0.14, sit_pass - 0.25 * elapsed_frac)
                elif diff >= 1 and sec_rem < 450.0:
                    pace_mult = 1.37
                    sit_pass = max(0.18, sit_pass - 0.18)

            inbounds_clock = base_pace * pace_mult

            if down == 3 and ydstogo >= 5.0:
                sit_pass = min(0.93, sit_pass + 0.18)
            elif down == 1 and abs(ydstogo - 10.0) < 0.5:
                sit_pass = max(0.15, sit_pass - 0.05)
            elif down >= 3 and ydstogo <= 2.0:
                sit_pass = max(0.15, sit_pass - 0.12)

            team_n = n_team_players[pos]
            first_qb = -1
            second_qb = -1
            for i in range(team_n):
                if is_active[pos, i] and max_qtr[pos, i] >= qtr and is_qb[pos, i]:
                    if first_qb < 0:
                        first_qb = i
                    elif second_qb < 0:
                        second_qb = i
                        break

            qb_idx = first_qb
            if second_qb >= 0 and (not is_ot):
                if (qex_tm > 0.0 and sec_rem <= qex_tm) or (sec_rem < 300.0 and abs(diff) >= 25):
                    qb_idx = second_qb

            scale_tm = off_scale[pos]

            qb_cp_mult = 1.0
            qb_ypc_mult = 1.0
            qb_rz_mult = 1.0
            if qb_idx >= 0:
                qb_cp_mult = (max(0.42, eff[pos, reg, qb_idx, 0]) / 0.648) ** 0.75
                qb_ypc_mult = (max(6.5, eff[pos, reg, qb_idx, 1]) / 11.1) ** 0.75
                qb_rz_mult = (max(0.06, eff[pos, reg, qb_idx, 5]) / 0.19) ** 0.60

            is_rz = yardline <= 20.0
            yds_gained = 0.0
            clock_run = inbounds_clock
            turnover = False
            scored_td = False

            if _rng_uniform(rng_state, sim) < sit_pass:
                u_db = _rng_uniform(rng_state, sim)
                eff_sack_p = min(0.26, sack_prob / max(0.65, scale_tm ** 0.35))
                if u_db < eff_sack_p:
                    yds_gained = -max(1.0, _rng_normal(rng_state, sim, 6.8, 2.5))
                    clock_run = inbounds_clock * _rng_uniform_range(rng_state, sim, 0.92, 1.12)
                    if _rng_uniform(rng_state, sim) < (0.025 / max(0.70, scale_tm)):
                        turnover = True
                elif u_db < eff_sack_p + scr_prob:
                    yds_gained = max(-1.0, _rng_normal(rng_state, sim, 6.5 * ((scale_tm * rd_tm) ** 0.50), 4.0))
                    clock_run = inbounds_clock * _rng_uniform_range(rng_state, sim, 0.85, 1.08)
                    if qb_idx >= 0:
                        out_stats[sim, pos, qb_idx, 4] += 1.0
                        actual_yds = min(yardline, yds_gained)
                        if actual_yds >= yardline - 0.01 or (
                            is_rz
                            and yardline <= 10.0
                            and _rng_uniform(rng_state, sim) < 0.08 * (scale_tm ** 1.10) * rd_tm * rz_tm
                        ):
                            actual_yds = yardline
                            scored_td = True
                        out_stats[sim, pos, qb_idx, 5] += np.float32(actual_yds)
                        if scored_td:
                            out_stats[sim, pos, qb_idx, 6] += 1.0
                else:
                    if qb_idx >= 0:
                        out_stats[sim, pos, qb_idx, 7] += 1.0

                    throwaway_p = min(0.14, max(0.035, 0.044 + 0.32 * eff_sack_p))
                    if _rng_uniform(rng_state, sim) < throwaway_p:
                        yds_gained = 0.0
                        clock_run = _rng_uniform_range(rng_state, sim, 4.8, 7.6)
                    else:
                        t_sum = 0.0
                        for i in range(team_n):
                            if is_active[pos, i] and max_qtr[pos, i] >= qtr:
                                t_sum += tgt_shares[pos, reg, i] * all_tgt_tilt[sim, pos, i]
                        u_t = _rng_uniform(rng_state, sim) * t_sum
                        cum = 0.0
                        rec_idx = 0
                        for i in range(team_n):
                            if is_active[pos, i] and max_qtr[pos, i] >= qtr:
                                cum += tgt_shares[pos, reg, i] * all_tgt_tilt[sim, pos, i]
                                if u_t <= cum:
                                    rec_idx = i
                                    break

                        out_stats[sim, pos, rec_idx, 0] += 1.0

                        if _rng_uniform(rng_state, sim) < (0.024 / max(0.62, (scale_tm ** 0.55) * qb_cp_mult)):
                            if qb_idx >= 0:
                                out_stats[sim, pos, qb_idx, 11] += 1.0
                            if (not is_ot) and _rng_uniform(rng_state, sim) < 0.07:
                                pts_def = 7 if _rng_uniform(rng_state, sim) < 0.94 else 6
                                if pos == 0:
                                    score_1 += pts_def
                                else:
                                    score_0 += pts_def
                                sec_rem -= 10.0
                                yardline = 75.0
                                down = 1
                                ydstogo = 10.0
                                continue
                            turnover = True
                            clock_run = 8.0
                        else:
                            catch_p = min(
                                0.93,
                                eff[pos, reg, rec_idx, 0]
                                * qb_cp_mult
                                * shell_catch_boost
                                * (scale_tm ** 0.14)
                                * (pd_tm ** 0.30),
                            )
                            if _rng_uniform(rng_state, sim) < catch_p:
                                ypc_mean = (
                                    eff[pos, reg, rec_idx, 1]
                                    * qb_ypc_mult
                                    * (scale_tm ** 0.32)
                                    * (pd_tm ** 0.76)
                                )
                                ypc_shape = eff[pos, reg, rec_idx, 2]
                                theta = max(0.5, ypc_mean / max(0.5, ypc_shape))
                                raw_rec_yds = _rng_gamma(rng_state, sim, ypc_shape, theta)
                                if raw_rec_yds < -2.0:
                                    raw_rec_yds = -2.0

                                actual_yds = min(yardline, raw_rec_yds)
                                rz_td_p = (
                                    eff[pos, reg, rec_idx, 5]
                                    * qb_rz_mult
                                    * (scale_tm ** 1.15)
                                    * (pd_tm ** 0.50)
                                    * rz_tm
                                )
                                if actual_yds >= yardline - 0.01 or (
                                    is_rz and yardline <= 14.0 and _rng_uniform(rng_state, sim) < rz_td_p * 0.45
                                ):
                                    actual_yds = yardline
                                    scored_td = True

                                out_stats[sim, pos, rec_idx, 1] += 1.0
                                out_stats[sim, pos, rec_idx, 2] += np.float32(actual_yds)
                                if qb_idx >= 0:
                                    out_stats[sim, pos, qb_idx, 8] += 1.0
                                    out_stats[sim, pos, qb_idx, 9] += np.float32(actual_yds)

                                if scored_td:
                                    out_stats[sim, pos, rec_idx, 3] += 1.0
                                    if qb_idx >= 0:
                                        out_stats[sim, pos, qb_idx, 10] += 1.0
                                elif _rng_uniform(rng_state, sim) < (0.008 / max(0.70, scale_tm)):
                                    turnover = True

                                yds_gained = actual_yds
                                if _rng_uniform(rng_state, sim) < (0.18 + oob_bonus):
                                    clock_run = _rng_uniform_range(rng_state, sim, 7.2, 12.8)
                                else:
                                    clock_run = inbounds_clock * _rng_uniform_range(rng_state, sim, 0.92, 1.15)
                            else:
                                yds_gained = 0.0
                                clock_run = _rng_uniform_range(rng_state, sim, 4.8, 8.0)
            else:
                c_sum = 0.0
                for i in range(team_n):
                    if is_active[pos, i] and max_qtr[pos, i] >= qtr:
                        c_sum += car_shares[pos, reg, i] * all_car_tilt[sim, pos, i]
                u_c = _rng_uniform(rng_state, sim) * c_sum
                cum = 0.0
                rus_idx = 0
                for i in range(team_n):
                    if is_active[pos, i] and max_qtr[pos, i] >= qtr:
                        cum += car_shares[pos, reg, i] * all_car_tilt[sim, pos, i]
                        if u_c <= cum:
                            rus_idx = i
                            break

                ypr_mean = eff[pos, reg, rus_idx, 3] * (scale_tm ** 0.50) * (rd_tm ** 0.78)
                ypr_sd = eff[pos, reg, rus_idx, 4]
                if _rng_uniform(rng_state, sim) < 0.085:
                    raw_rush = ypr_mean + _rng_exponential(rng_state, sim, max(2.8, ypr_sd * 1.55))
                else:
                    raw_rush = _rng_normal(rng_state, sim, ypr_mean * 0.85, max(1.4, ypr_sd * 0.80))
                if raw_rush < -4.0:
                    raw_rush = -4.0

                actual_yds = min(yardline, raw_rush)
                rz_rtd_p = (
                    eff[pos, reg, rus_idx, 6]
                    * (scale_tm ** 1.15)
                    * (rd_tm ** 0.50)
                    * rz_tm
                )
                if actual_yds >= yardline - 0.01 or (
                    is_rz and yardline <= 10.0 and _rng_uniform(rng_state, sim) < rz_rtd_p * 0.47
                ):
                    actual_yds = yardline
                    scored_td = True

                out_stats[sim, pos, rus_idx, 4] += 1.0
                out_stats[sim, pos, rus_idx, 5] += np.float32(actual_yds)
                if scored_td:
                    out_stats[sim, pos, rus_idx, 6] += 1.0
                elif _rng_uniform(rng_state, sim) < (0.009 / max(0.70, scale_tm)):
                    turnover = True

                yds_gained = actual_yds
                if _rng_uniform(rng_state, sim) < (0.10 + 0.5 * oob_bonus):
                    clock_run = _rng_uniform_range(rng_state, sim, 8.5, 13.8)
                else:
                    clock_run = inbounds_clock * _rng_uniform_range(rng_state, sim, 0.96, 1.18)

            sec_rem -= clock_run

            if scored_td:
                if is_ot:
                    pts = 6
                else:
                    if _rng_uniform(rng_state, sim) < 0.94:
                        pts = 7
                    else:
                        pts = 8 if _rng_uniform(rng_state, sim) < 0.45 else 6
                if pos == 0:
                    score_0 += pts
                else:
                    score_1 += pts
                if is_ot:
                    break
                sec_rem -= 6.0
                pos = 1 - pos
                yardline = 75.0
                down = 1
                ydstogo = 10.0
                continue

            if turnover:
                new_yl = 100.0 - max(5.0, min(95.0, yardline - yds_gained))
                pos = 1 - pos
                yardline = max(15.0, min(95.0, new_yl))
                down = 1
                ydstogo = min(10.0, yardline)
                continue

            yardline -= yds_gained
            if yardline >= 100.0:
                if pos == 0:
                    score_1 += 2
                else:
                    score_0 += 2
                if is_ot:
                    break
                pos = 1 - pos
                yardline = 65.0
                down = 1
                ydstogo = 10.0
                continue

            if yds_gained >= ydstogo - 0.01:
                down = 1
                ydstogo = min(10.0, yardline)
            else:
                down += 1
                ydstogo -= yds_gained
                if down > 4:
                    pos = 1 - pos
                    yardline = max(5.0, min(95.0, 100.0 - yardline))
                    down = 1
                    ydstogo = min(10.0, yardline)

        out_scores[sim, 0] = score_0
        out_scores[sim, 1] = score_1
        out_reg_diff_home[sim] = reg_diff_home

    return out_scores, out_reg_diff_home, out_ot, out_stats, out_regime_snaps


def _pack_bundle_tensors(
    bundle: GameParameterBundle,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.bool_],
    NDArray[np.int32],
    NDArray[np.bool_],
    NDArray[np.int32],
]:
    teams: tuple[TeamParameterBundle, TeamParameterBundle] = (bundle.home, bundle.away)
    max_p = max(len(bundle.home.players), len(bundle.away.players))

    tactics = np.zeros((2, 5, 4), dtype=np.float64)
    tgt_shares = np.zeros((2, 5, max_p), dtype=np.float64)
    car_shares = np.zeros((2, 5, max_p), dtype=np.float64)
    eff = np.zeros((2, 5, max_p, 7), dtype=np.float64)
    is_active = np.zeros((2, max_p), dtype=np.bool_)
    max_qtr = np.zeros((2, max_p), dtype=np.int32)
    is_qb = np.zeros((2, max_p), dtype=np.bool_)
    n_team_players = np.array([len(bundle.home.players), len(bundle.away.players)], dtype=np.int32)

    for t_idx, tm in enumerate(teams):
        for r_idx, reg in enumerate(ALL_REGIMES):
            tp = tm.tactics_by_regime[reg]
            tactics[t_idx, r_idx, 0] = tp.seconds_per_play
            tactics[t_idx, r_idx, 1] = tp.pass_play_prob
            tactics[t_idx, r_idx, 2] = tp.sack_rate_given_dropback
            tactics[t_idx, r_idx, 3] = tp.qb_scramble_rate_given_dropback

        for p_idx, p in enumerate(tm.players):
            is_active[t_idx, p_idx] = p.override.is_active
            max_qtr[t_idx, p_idx] = p.override.max_quarter_active
            is_qb[t_idx, p_idx] = p.position == "QB"
            for r_idx, reg in enumerate(ALL_REGIMES):
                tgt_shares[t_idx, r_idx, p_idx] = p.target_share_by_regime[reg]
                car_shares[t_idx, r_idx, p_idx] = p.carry_share_by_regime[reg]
                ep = p.efficiency_by_regime[reg]
                eff[t_idx, r_idx, p_idx, 0] = ep.catch_prob_given_target
                eff[t_idx, r_idx, p_idx, 1] = ep.yards_per_catch_mean
                eff[t_idx, r_idx, p_idx, 2] = ep.yards_per_catch_shape
                eff[t_idx, r_idx, p_idx, 3] = ep.yards_per_carry_mean
                eff[t_idx, r_idx, p_idx, 4] = ep.yards_per_carry_sd
                eff[t_idx, r_idx, p_idx, 5] = ep.td_prob_redzone_target
                eff[t_idx, r_idx, p_idx, 6] = ep.td_prob_redzone_carry

    return tactics, tgt_shares, car_shares, eff, is_active, max_qtr, is_qb, n_team_players


def _vectorized_regime_strings(diffs: NDArray[np.int16]) -> NDArray[Any]:
    idx = np.full(diffs.shape[0], 4, dtype=np.int8)
    idx[diffs >= -8] = 3
    idx[diffs == 0] = 2
    idx[diffs >= 1] = 1
    idx[diffs >= 9] = 0
    labels = np.array([r.value for r in ALL_REGIMES], dtype="U20")
    return labels[idx]


def run_monte_carlo_simulation(
    bundle: GameParameterBundle,
    n_sims: int = 10_000,
    seed: int = 2026,
    market_anchor_weight: float = 0.78,
) -> SimulationOutput:
    if n_sims < 50:
        raise ValueError("n_sims debe ser al menos 50.")

    tactics, tgt_shares, car_shares, eff, is_active, max_qtr, is_qb, n_team_players = _pack_bundle_tensors(bundle)

    implied_home = max(7.0, 0.5 * (bundle.context.market_total_line + bundle.context.nflverse_spread_line))
    implied_away = max(7.0, 0.5 * (bundle.context.market_total_line - bundle.context.nflverse_spread_line))

    warmup_n = min(1_200, max(500, n_sims // 4))
    neutral_scale = np.array([1.0, 1.0], dtype=np.float64)
    warmup_seeds = _build_sim_seeds(warmup_n, seed + 99991)
    raw_scores, _, _, _, _ = _simulate_batch_kernel(
        warmup_n,
        warmup_seeds,
        tactics,
        tgt_shares,
        car_shares,
        eff,
        is_active,
        max_qtr,
        is_qb,
        n_team_players,
        neutral_scale,
    )
    raw_h = max(6.0, float(np.mean(raw_scores[:, 0])))
    raw_a = max(6.0, float(np.mean(raw_scores[:, 1])))

    w_mkt = max(0.0, min(1.0, market_anchor_weight))
    target_h = w_mkt * implied_home + (1.0 - w_mkt) * raw_h
    target_a = w_mkt * implied_away + (1.0 - w_mkt) * raw_a

    cal_scale = np.array(
        [
            min(1.48, max(0.58, (target_h / raw_h) ** 0.70)),
            min(1.48, max(0.58, (target_a / raw_a) ** 0.70)),
        ],
        dtype=np.float64,
    )

    main_seeds = _build_sim_seeds(n_sims, seed)
    scores, reg_diff_home, ot_flags, stats, regime_snaps = _simulate_batch_kernel(
        n_sims,
        main_seeds,
        tactics,
        tgt_shares,
        car_shares,
        eff,
        is_active,
        max_qtr,
        is_qb,
        n_team_players,
        cal_scale,
    )

    regime_labels_arr = np.array([r.value for r in ALL_REGIMES], dtype="U20")
    sim_ids = np.arange(n_sims, dtype=np.int32)
    teams_tuple: tuple[TeamParameterBundle, TeamParameterBundle] = (bundle.home, bundle.away)

    frames: list[pl.DataFrame] = []
    for t_idx, tm in enumerate(teams_tuple):
        sign = 1 if t_idx == 0 else -1
        team_final_diff: NDArray[np.int16] = (sign * (scores[:, 0] - scores[:, 1])).astype(np.int16)
        team_reg_diff: NDArray[np.int16] = (sign * reg_diff_home).astype(np.int16)

        final_reg_arr = _vectorized_regime_strings(team_final_diff)
        reg_end_arr = _vectorized_regime_strings(team_reg_diff)
        dom_idx = np.argmax(regime_snaps[:, t_idx, :], axis=1)
        dom_reg_arr = regime_labels_arr[dom_idx]

        s_sim = pl.Series("sim_id", sim_ids)
        s_diff = pl.Series("team_final_diff", team_final_diff)
        s_reg_end = pl.Series("regulation_end_regime", reg_end_arr.tolist(), dtype=pl.String)
        s_final = pl.Series("final_regime", final_reg_arr.tolist(), dtype=pl.String)
        s_dom = pl.Series("dominant_regime", dom_reg_arr.tolist(), dtype=pl.String)
        s_ot = pl.Series("went_to_ot", ot_flags)
        s_tm = pl.Series("team_abbr", [tm.team_abbr] * n_sims, dtype=pl.String)

        for p_idx, p in enumerate(tm.players):
            if not p.override.is_active:
                continue
            p_st = stats[:, t_idx, p_idx, :]
            frames.append(
                pl.DataFrame([
                    s_sim,
                    pl.Series("gsis_id", [p.gsis_id] * n_sims, dtype=pl.String),
                    pl.Series("full_name", [p.full_name] * n_sims, dtype=pl.String),
                    s_tm,
                    pl.Series("position", [p.position] * n_sims, dtype=pl.String),
                    pl.Series("targets", p_st[:, 0].astype(np.int16)),
                    pl.Series("receptions", p_st[:, 1].astype(np.int16)),
                    pl.Series("receiving_yards", p_st[:, 2].astype(np.float32)),
                    pl.Series("receiving_tds", p_st[:, 3].astype(np.int16)),
                    pl.Series("carries", p_st[:, 4].astype(np.int16)),
                    pl.Series("rushing_yards", p_st[:, 5].astype(np.float32)),
                    pl.Series("rushing_tds", p_st[:, 6].astype(np.int16)),
                    pl.Series("pass_attempts", p_st[:, 7].astype(np.int16)),
                    pl.Series("completions", p_st[:, 8].astype(np.int16)),
                    pl.Series("passing_yards", p_st[:, 9].astype(np.float32)),
                    pl.Series("passing_tds", p_st[:, 10].astype(np.int16)),
                    pl.Series("interceptions", p_st[:, 11].astype(np.int16)),
                    s_diff,
                    s_reg_end,
                    s_final,
                    s_dom,
                    s_ot,
                ])
            )

    _ = classify_score_diff(0)
    ledger = validate_simulation_ledger(pl.concat(frames, how="vertical"))
    return SimulationOutput(
        ledger=ledger,
        home_scores=scores[:, 0],
        away_scores=scores[:, 1],
        regulation_home_diffs=reg_diff_home,
        went_to_ot=ot_flags,
        calibrated_scales=(float(cal_scale[0]), float(cal_scale[1])),
    )
"""


def main() -> None:
    cwd = Path.cwd()
    target = cwd / "src" / "simulator" / "monte_carlo.py"
    if not target.exists():
        raise SystemExit("ERROR: Ejecuta este script dentro de 'nfl_scenario_engine'.")
    clean = textwrap.dedent(MONTE_CARLO_FIXED).lstrip("\n")
    target.write_text(clean, encoding="utf-8")
    print("  [CORREGIDO] src/simulator/monte_carlo.py (PRNG SplitMix64 uint64 nativo compatible con Win64 LLP64)")


if __name__ == "__main__":
    main()