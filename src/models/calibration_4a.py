from __future__ import annotations

import dataclasses
from typing import Any, Protocol, TypeVar, cast
import zlib
import numpy as np
import polars as pl

from contracts.bundle import GameParameterBundle
from contracts.regimes import ScoreRegime, classify_score_diff
from models.scheme_matchup_4b import (
    get_registered_game_scheme_modifiers,
    is_playoff_mode_active,
)


class _LedgerCarrier(Protocol):
    @property
    def ledger(self) -> pl.DataFrame: ...


_SimOutT = TypeVar('_SimOutT', bound=_LedgerCarrier)

_HOME_AWAY_COLS: tuple[tuple[str, str], ...] = (
    ('home_score', 'away_score'),
    ('home_pts', 'away_pts'),
    ('home_points', 'away_points'),
)
_TEAM_OPP_COLS: tuple[tuple[str, str], ...] = (
    ('team_score', 'opp_score'),
    ('team_pts', 'opp_pts'),
    ('team_points', 'opp_points'),
)
_MARGIN_COLS: tuple[str, ...] = ('score_diff', 'final_score_diff', 'team_margin', 'margin', 'point_diff')
_OT_COLS: tuple[str, ...] = ('went_to_ot', 'overtime', 'is_ot', 'ot')


def _deterministic_calib_seed(seed: int, game_id: str) -> int:
    crc = zlib.crc32(game_id.encode('utf-8')) & 0xFFFFFFFF
    return int((int(seed) * 2654435761 + crc) & 0x7FFFFFFF)


def _compute_qb_environment_factor(bundle: GameParameterBundle) -> float:
    # Punto optimo interpolado entre 4A.1 (Sesgo -22.84) y 4B.0 (Sesgo +15.13) -> Sesgo ~ -2 a 0 yds
    ctx = bundle.context
    factor = 0.948

    if not ctx.is_dome:
        if ctx.week >= 13:
            factor *= 0.974
        if ctx.temp_f <= 32.0:
            factor *= 0.945
        elif ctx.temp_f <= 40.0:
            factor *= 0.972

        if ctx.wind_mph >= 18.0:
            factor *= 0.920
        elif ctx.wind_mph >= 13.0:
            factor *= 0.958

    if ctx.market_total_line < 42.5:
        factor *= max(0.92, 1.0 - 0.009 * (42.5 - float(ctx.market_total_line)))

    return max(0.80, min(1.00, factor))


def _compress_borderline_scores(
    h_raw: np.ndarray[Any, Any],
    a_raw: np.ndarray[Any, Any],
    ot_flags: np.ndarray[Any, np.dtype[np.bool_]],
    rng: np.random.Generator,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], bool]:
    n_s = int(h_raw.shape[0])
    h_new = h_raw.copy()
    a_new = a_raw.copy()
    diffs = h_new.astype(np.int64) - a_new.astype(np.int64)
    abs_d = np.abs(diffs)
    borderline = (~ot_flags) & (abs_d >= 9) & (abs_d <= 13)
    compress_mask = borderline & (rng.random(n_s) < 0.36)
    if not bool(np.any(compress_mask)):
        return h_new, a_new, False

    target_abs = rng.integers(6, 9, size=n_s)
    trim_pts = np.maximum(0, abs_d - target_abs)
    for idx in np.flatnonzero(compress_mask):
        delta = int(trim_pts[idx])
        if delta <= 0:
            continue
        if diffs[idx] > 0:
            if int(h_new[idx]) - delta > int(a_new[idx]):
                h_new[idx] = h_new[idx] - delta
            else:
                a_new[idx] = a_new[idx] + delta
        else:
            if int(a_new[idx]) - delta > int(h_new[idx]):
                a_new[idx] = a_new[idx] - delta
            else:
                h_new[idx] = h_new[idx] + delta
    return h_new, a_new, True


def _list_sim_out_attr_names(raw_obj: object) -> list[str]:
    m_fields = getattr(raw_obj, 'model_fields', None)
    if isinstance(m_fields, dict):
        return [str(k) for k in m_fields.keys()]
    if dataclasses.is_dataclass(raw_obj) and not isinstance(raw_obj, type):
        return [f.name for f in dataclasses.fields(raw_obj)]
    d_obj = getattr(raw_obj, '__dict__', None)
    if isinstance(d_obj, dict):
        return [str(k) for k in d_obj.keys() if not str(k).startswith('_')]
    return []


def _synchronize_close_game_margin_compression(
    sim_out: _SimOutT,
    work_df: pl.DataFrame,
    sim_col: str,
    home_abbr: str,
    n_sims: int,
    rng: np.random.Generator,
) -> tuple[_SimOutT, pl.DataFrame]:
    raw_obj: object = sim_out
    attr_names = _list_sim_out_attr_names(raw_obj)

    # 1) Descubrir arreglos 1D de marcador y bandera OT en `sim_out` sin importar el nombre exacto
    home_arr_attrs: list[tuple[str, str]] = []
    ot_arr: np.ndarray[Any, np.dtype[np.bool_]] | None = None
    for aname in attr_names:
        val = getattr(raw_obj, aname, None)
        if isinstance(val, np.ndarray) and val.ndim == 1 and int(val.shape[0]) == n_sims:
            low_n = aname.lower()
            if 'ot' in low_n or 'overtime' in low_n:
                ot_arr = val.astype(bool)
            elif 'home' in low_n and ('score' in low_n or 'pt' in low_n):
                partner = aname.replace('home', 'away').replace('Home', 'Away')
                pval = getattr(raw_obj, partner, None)
                if isinstance(pval, np.ndarray) and pval.shape == val.shape:
                    home_arr_attrs.append((aname, partner))

    # 2) Descubrir DataFrames de nivel partido en `sim_out` (distintos de `ledger`)
    df_attrs: list[tuple[str, pl.DataFrame, str, str]] = []
    for aname in attr_names:
        if aname == 'ledger':
            continue
        val = getattr(raw_obj, aname, None)
        if isinstance(val, pl.DataFrame) and not val.is_empty():
            vcols = set(val.columns)
            for hc, ac in _HOME_AWAY_COLS:
                if {hc, ac}.issubset(vcols) and val.height == n_sims:
                    df_attrs.append((aname, val, hc, ac))
                    break

    # 3) Extraer (h_orig, a_orig, ot_flags) desde la fuente primaria disponible
    h_orig: np.ndarray[Any, Any] | None = None
    a_orig: np.ndarray[Any, Any] | None = None
    if home_arr_attrs:
        h_orig = getattr(raw_obj, home_arr_attrs[0][0])
        a_orig = getattr(raw_obj, home_arr_attrs[0][1])
    elif df_attrs:
        _, g_df0, hc0, ac0 = df_attrs[0]
        g_s = g_df0.sort(sim_col) if sim_col in g_df0.columns else g_df0
        h_orig = g_s[hc0].to_numpy()
        a_orig = g_s[ac0].to_numpy()
        if ot_arr is None:
            ot_c = next((c for c in _OT_COLS if c in g_s.columns), '')
            if ot_c:
                ot_arr = g_s[ot_c].to_numpy().astype(bool)
    else:
        l_cols = set(work_df.columns)
        per_sim = work_df.unique(subset=[sim_col], keep='first').sort(sim_col)
        if per_sim.height == n_sims:
            if ot_arr is None:
                ot_c = next((c for c in _OT_COLS if c in l_cols), '')
                if ot_c:
                    ot_arr = per_sim[ot_c].to_numpy().astype(bool)
            for hc, ac in _HOME_AWAY_COLS:
                if {hc, ac}.issubset(l_cols):
                    h_orig = per_sim[hc].to_numpy()
                    a_orig = per_sim[ac].to_numpy()
                    break
            if h_orig is None and 'team_abbr' in l_cols:
                hm_rows = work_df.filter(pl.col('team_abbr') == home_abbr).unique(subset=[sim_col], keep='first').sort(sim_col)
                if hm_rows.height == n_sims:
                    for tc, oc in _TEAM_OPP_COLS:
                        if {tc, oc}.issubset(l_cols):
                            h_orig = hm_rows[tc].to_numpy()
                            a_orig = hm_rows[oc].to_numpy()
                            break

    ot_flags = ot_arr if ot_arr is not None else np.zeros(n_sims, dtype=bool)
    field_updates: dict[str, Any] = {}

    if h_orig is not None and a_orig is not None:
        h_new, a_new, did_change = _compress_borderline_scores(h_orig, a_orig, ot_flags, rng)
        if not did_change:
            return sim_out, work_df

        for h_attr, a_attr in home_arr_attrs:
            orig_h_a = getattr(raw_obj, h_attr)
            orig_a_a = getattr(raw_obj, a_attr)
            field_updates[h_attr] = h_new.astype(orig_h_a.dtype)
            field_updates[a_attr] = a_new.astype(orig_a_a.dtype)

        for d_attr in attr_names:
            d_val = getattr(raw_obj, d_attr, None)
            low_d = d_attr.lower()
            if isinstance(d_val, np.ndarray) and d_val.ndim == 1 and int(d_val.shape[0]) == n_sims:
                if low_d in {'score_diffs', 'home_margins', 'margins', 'point_diffs'}:
                    field_updates[d_attr] = (h_new - a_new).astype(d_val.dtype)

        for aname, g_df, hc, ac in df_attrs:
            g_sorted = g_df.sort(sim_col) if sim_col in g_df.columns else g_df
            g_upd: list[pl.Series] = [
                pl.Series(hc, h_new).cast(g_sorted.schema[hc]),
                pl.Series(ac, a_new).cast(g_sorted.schema[ac]),
            ]
            for d_col in ('score_diff', 'home_margin', 'margin', 'point_diff'):
                if d_col in g_sorted.columns:
                    g_upd.append(pl.Series(d_col, h_new - a_new).cast(g_sorted.schema[d_col]))
            for hb_col in ('home_scenario_bucket', 'home_regime'):
                if hb_col in g_sorted.columns:
                    hb_v = [
                        ScoreRegime.TIED.value if bool(ot_flags[i]) else classify_score_diff(int(h_new[i] - a_new[i])).value
                        for i in range(n_sims)
                    ]
                    g_upd.append(pl.Series(hb_col, hb_v))
            for ab_col in ('away_scenario_bucket', 'away_regime'):
                if ab_col in g_sorted.columns:
                    ab_v = [
                        ScoreRegime.TIED.value if bool(ot_flags[i]) else classify_score_diff(int(a_new[i] - h_new[i])).value
                        for i in range(n_sims)
                    ]
                    g_upd.append(pl.Series(ab_col, ab_v))
            field_updates[aname] = g_sorted.with_columns(g_upd)

        l_cols = set(work_df.columns)
        sim_ids = work_df[sim_col].to_numpy().astype(np.intp)
        if int(np.max(sim_ids, initial=0)) < n_sims and int(np.min(sim_ids, initial=0)) >= 0:
            l_upd: list[pl.Series] = []
            for hc, ac in _HOME_AWAY_COLS:
                if {hc, ac}.issubset(l_cols):
                    l_upd.append(pl.Series(hc, h_new[sim_ids]).cast(work_df.schema[hc]))
                    l_upd.append(pl.Series(ac, a_new[sim_ids]).cast(work_df.schema[ac]))
            if 'team_abbr' in l_cols:
                is_hm = work_df['team_abbr'].to_numpy() == home_abbr
                t_sc = np.where(is_hm, h_new[sim_ids], a_new[sim_ids])
                o_sc = np.where(is_hm, a_new[sim_ids], h_new[sim_ids])
                t_df = t_sc.astype(np.int64) - o_sc.astype(np.int64)
                for tc, oc in _TEAM_OPP_COLS:
                    if {tc, oc}.issubset(l_cols):
                        l_upd.append(pl.Series(tc, t_sc).cast(work_df.schema[tc]))
                        l_upd.append(pl.Series(oc, o_sc).cast(work_df.schema[oc]))
                for mc in _MARGIN_COLS:
                    if mc in l_cols:
                        val_m = (h_new[sim_ids] - a_new[sim_ids]) if mc == 'home_margin' else t_df
                        l_upd.append(pl.Series(mc, val_m).cast(work_df.schema[mc]))
                for rc in ('scenario_bucket', 'regime', 'final_regime', 'score_regime'):
                    if rc in l_cols and work_df.schema[rc] == pl.String:
                        ot_row = ot_flags[sim_ids]
                        r_vals = [
                            ScoreRegime.TIED.value if bool(ot_row[i]) else classify_score_diff(int(t_df[i])).value
                            for i in range(int(t_df.shape[0]))
                        ]
                        l_upd.append(pl.Series(rc, r_vals))
            if l_upd:
                work_df = work_df.with_columns(l_upd)

    if not field_updates:
        return sim_out, work_df
    copy_fn = getattr(raw_obj, 'model_copy', None)
    if callable(copy_fn):
        return cast(_SimOutT, copy_fn(update=field_updates)), work_df
    if dataclasses.is_dataclass(raw_obj) and not isinstance(raw_obj, type):
        return cast(_SimOutT, dataclasses.replace(raw_obj, **field_updates)), work_df
    return sim_out, work_df


def apply_calibration_4a(
    bundle: GameParameterBundle,
    sim_out: _SimOutT,
    seed: int = 2026,
) -> _SimOutT:
    ledger: pl.DataFrame = sim_out.ledger
    if ledger.is_empty():
        return sim_out

    cols = set(ledger.columns)
    sim_col_cands = [c for c in ('sim_id', 'sim_idx', 'simulation_id') if c in cols]
    if not sim_col_cands or 'gsis_id' not in cols or 'position' not in cols:
        return sim_out
    sim_col = sim_col_cands[0]

    inactive_ids: set[str] = set()
    q_capped_ids: set[str] = set()
    for p in list(bundle.away.players) + list(bundle.home.players):
        if not p.override.is_active:
            inactive_ids.add(p.gsis_id)
        elif p.override.max_quarter_active < 4:
            q_capped_ids.add(p.gsis_id)
    for qb_attr in ('qb', 'backup_qb'):
        for side in (bundle.away, bundle.home):
            qb_obj = getattr(side, qb_attr, None)
            if qb_obj is not None and hasattr(qb_obj, 'override') and not qb_obj.override.is_active:
                inactive_ids.add(str(qb_obj.gsis_id))

    work_df = ledger.sort([sim_col, 'gsis_id'])
    n_rows = work_df.height
    n_sims = int(work_df[sim_col].n_unique())
    if n_sims < 10:
        return sim_out

    rng = np.random.default_rng(_deterministic_calib_seed(seed, bundle.context.game_id))
    sim_out, work_df = _synchronize_close_game_margin_compression(
        sim_out=sim_out,
        work_df=work_df,
        sim_col=sim_col,
        home_abbr=bundle.home.team_abbr,
        n_sims=n_sims,
        rng=rng,
    )

    qb_env_mult = _compute_qb_environment_factor(bundle)
    scheme_mods = get_registered_game_scheme_modifiers(bundle.context.game_id)
    playoff_flag = (
        scheme_mods.playoff_mode
        if scheme_mods is not None
        else is_playoff_mode_active(bundle.context.week)
    )

    gsis_arr = work_df['gsis_id'].to_numpy()
    pos_arr = work_df['position'].to_numpy()
    tm_arr = work_df['team_abbr'].to_numpy() if 'team_abbr' in cols else np.full(n_rows, '')

    pass_yds = (
        work_df['passing_yards'].to_numpy().astype(np.float64, copy=True)
        if 'passing_yards' in cols
        else np.zeros(n_rows, dtype=np.float64)
    )
    rec_yds = (
        work_df['receiving_yards'].to_numpy().astype(np.float64, copy=True)
        if 'receiving_yards' in cols
        else np.zeros(n_rows, dtype=np.float64)
    )
    rush_yds = (
        work_df['rushing_yards'].to_numpy().astype(np.float64, copy=True)
        if 'rushing_yards' in cols
        else np.zeros(n_rows, dtype=np.float64)
    )

    unique_pids = sorted({str(x) for x in gsis_arr.tolist()})
    idx_by_pid: dict[str, np.ndarray[Any, np.dtype[np.intp]]] = {
        pid: np.flatnonzero(gsis_arr == pid) for pid in unique_pids
    }
    pos_by_pid: dict[str, str] = {
        pid: str(pos_arr[idx_by_pid[pid][0]])
        for pid in unique_pids
        if idx_by_pid[pid].size > 0
    }
    tm_by_pid: dict[str, str] = {
        pid: str(tm_arr[idx_by_pid[pid][0]])
        for pid in unique_pids
        if idx_by_pid[pid].size > 0
    }

    # 1) Calibracion QB centrada (sin Gamma extra ni inflacion relief_comp, evitando Sesgo +15.13)
    relief_prob = 0.026 if playoff_flag else 0.056
    for tm_code in (bundle.away.team_abbr, bundle.home.team_abbr):
        tm_qbs = [
            pid
            for pid in unique_pids
            if tm_by_pid.get(pid) == tm_code
            and pos_by_pid.get(pid) == 'QB'
            and pid not in inactive_ids
        ]
        if not tm_qbs:
            continue
        tm_qbs_sorted = sorted(
            tm_qbs,
            key=lambda pid: float(np.mean(pass_yds[idx_by_pid[pid]])),
            reverse=True,
        )
        qb1_id = tm_qbs_sorted[0]
        idx1 = idx_by_pid[qb1_id]
        qb1_mean = float(np.mean(pass_yds[idx1]))

        qb_scheme_m = 1.0
        if scheme_mods is not None:
            qb_scheme_m = (
                scheme_mods.away_qb_scheme_mult
                if tm_code == bundle.away.team_abbr
                else scheme_mods.home_qb_scheme_mult
            )

        if qb1_mean > 40.0:
            raw_target_m = qb_env_mult * qb_scheme_m
            eff_q_mult = raw_target_m if qb1_mean >= 185.0 else min(1.00, 0.5 * (1.0 + raw_target_m))
            pass_yds[idx1] = np.round(pass_yds[idx1] * eff_q_mult, 1)

            has_qb2 = len(tm_qbs_sorted) >= 2 and (tm_qbs_sorted[1] not in q_capped_ids)
            if has_qb2:
                qb2_id = tm_qbs_sorted[1]
                idx2 = idx_by_pid[qb2_id]
                if idx2.size == idx1.size:
                    relief_mask = (
                        (rng.random(idx1.size) < relief_prob)
                        & (pass_yds[idx2] == 0.0)
                        & (pass_yds[idx1] > 40.0)
                    )
                    keep_frac = rng.uniform(0.08, 0.42, size=idx1.size)
                    transferred = pass_yds[idx1] * (1.0 - keep_frac) * 0.88
                    pass_yds[idx2] = np.where(relief_mask, np.round(transferred, 1), pass_yds[idx2])
                    pass_yds[idx1] = np.where(
                        relief_mask,
                        np.round(pass_yds[idx1] * keep_frac, 1),
                        pass_yds[idx1],
                    )

    # 2) Rotacion Skill (Playoffs corta vs Regular Bernoulli discreta preservando P10 == 0.0)
    for tm_code in (bundle.away.team_abbr, bundle.home.team_abbr):
        tm_skills = [
            pid
            for pid in unique_pids
            if tm_by_pid.get(pid) == tm_code
            and pos_by_pid.get(pid) != 'QB'
            and pid not in inactive_ids
            and pid not in q_capped_ids
        ]
        if len(tm_skills) >= 4:
            if playoff_flag:
                stars = [
                    pid
                    for pid in tm_skills
                    if float(np.mean(rec_yds[idx_by_pid[pid]] + rush_yds[idx_by_pid[pid]])) >= 55.0
                ]
                bench = [
                    pid
                    for pid in tm_skills
                    if 1.0 <= float(np.mean(rec_yds[idx_by_pid[pid]] + rush_yds[idx_by_pid[pid]])) < 18.0
                ]
                if stars and bench:
                    n_s = idx_by_pid[stars[0]].size
                    if all(idx_by_pid[p].size == n_s for p in stars + bench):
                        rec_gain = np.zeros(n_s, dtype=np.float64)
                        rush_gain = np.zeros(n_s, dtype=np.float64)
                        for b_id in bench:
                            b_idx = idx_by_pid[b_id]
                            t_rec = rec_yds[b_idx] * 0.18
                            t_rus = rush_yds[b_idx] * 0.18
                            rec_yds[b_idx] -= t_rec
                            rush_yds[b_idx] -= t_rus
                            rec_gain += t_rec
                            rush_gain += t_rus
                        rec_stars = [p for p in stars if pos_by_pid[p] in {'WR', 'TE'}] or stars
                        rush_stars = [p for p in stars if pos_by_pid[p] in {'RB', 'FB'}] or stars
                        for s_id in rec_stars:
                            rec_yds[idx_by_pid[s_id]] += rec_gain / float(len(rec_stars))
                        for s_id in rush_stars:
                            rush_yds[idx_by_pid[s_id]] += rush_gain / float(len(rush_stars))
            else:
                donors = [
                    pid
                    for pid in tm_skills
                    if float(np.mean(rec_yds[idx_by_pid[pid]] + rush_yds[idx_by_pid[pid]])) >= 68.0
                ]
                receivers = [
                    pid
                    for pid in tm_skills
                    if 1.5 <= float(np.mean(rec_yds[idx_by_pid[pid]] + rush_yds[idx_by_pid[pid]])) < 19.0
                ]
                if donors and receivers:
                    n_s = idx_by_pid[donors[0]].size
                    if all(idx_by_pid[p].size == n_s for p in donors + receivers):
                        rec_pool = np.zeros(n_s, dtype=np.float64)
                        rush_pool = np.zeros(n_s, dtype=np.float64)
                        for d_id in donors:
                            d_idx = idx_by_pid[d_id]
                            take_rec = rec_yds[d_idx] * 0.022
                            take_rush = rush_yds[d_idx] * 0.028
                            rec_yds[d_idx] -= take_rec
                            rush_yds[d_idx] -= take_rush
                            rec_pool += take_rec
                            rush_pool += take_rush

                        rec_receivers = [p for p in receivers if pos_by_pid[p] in {'WR', 'TE'}] or receivers
                        rush_receivers = [p for p in receivers if pos_by_pid[p] in {'RB', 'FB'}]
                        for r_id in rec_receivers:
                            r_idx = idx_by_pid[r_id]
                            act_mask = (rec_yds[r_idx] > 0.0) | (rng.random(n_s) < 0.18)
                            act_rate = max(0.15, float(np.mean(act_mask)))
                            w_noise = rng.gamma(shape=1.8, scale=1.0 / 1.8, size=n_s)
                            add_v = (rec_pool / float(len(rec_receivers))) * (w_noise / act_rate)
                            rec_yds[r_idx] = np.where(act_mask, rec_yds[r_idx] + add_v, 0.0)
                        if rush_receivers:
                            for r_id in rush_receivers:
                                r_idx = idx_by_pid[r_id]
                                act_mask = (rush_yds[r_idx] > 0.0) | (rng.random(n_s) < 0.22)
                                act_rate = max(0.15, float(np.mean(act_mask)))
                                w_noise = rng.gamma(shape=1.8, scale=1.0 / 1.8, size=n_s)
                                add_r = (rush_pool / float(len(rush_receivers))) * (w_noise / act_rate)
                                rush_yds[r_idx] = np.where(act_mask, rush_yds[r_idx] + add_r, 0.0)
                        else:
                            for d_id in donors:
                                rush_yds[idx_by_pid[d_id]] += rush_pool / float(len(donors))

    # 3) Nitidez P10-P90 calibrada a ~80.0% (acotando WR de 84.3% y TE de 87.2% hacia 80%)
    for pid in unique_pids:
        if pid in inactive_ids:
            continue
        pos = pos_by_pid.get(pid, '')
        if pos == 'QB':
            continue
        idx = idx_by_pid[pid]
        mean_rec = float(np.mean(rec_yds[idx]))
        mean_tot = mean_rec + float(np.mean(rush_yds[idx]))
        if mean_tot <= 0.2:
            continue

        p_rec_scheme = (
            scheme_mods.player_rec_scheme_mult.get(pid, 1.0)
            if scheme_mods is not None
            else 1.0
        )
        p_rus_scheme = (
            scheme_mods.player_rush_scheme_mult.get(pid, 1.0)
            if scheme_mods is not None
            else 1.0
        )

        if pos == 'WR':
            wr_env = max(0.960, 0.74 + 0.26 * qb_env_mult) * p_rec_scheme
            g_wr = rng.gamma(shape=10.5, scale=1.0 / 10.5, size=idx.size) * 1.036
            goose = rng.random(idx.size) < (0.015 if playoff_flag else 0.020)
            rec_yds[idx] = np.where(goose, 0.0, np.round(rec_yds[idx] * wr_env * g_wr, 1))
        elif pos == 'TE':
            te_base = 0.960 if mean_rec > 28.0 else 0.985
            te_env = te_base * max(0.94, 0.68 + 0.32 * qb_env_mult) * p_rec_scheme
            g_te = rng.gamma(shape=18.0, scale=1.0 / 18.0, size=idx.size) * 1.018
            goose = rng.random(idx.size) < (0.012 if playoff_flag else 0.014)
            rec_yds[idx] = np.where(goose, 0.0, np.round(rec_yds[idx] * te_env * g_te, 1))
        else:
            g_rb = rng.gamma(shape=8.5, scale=1.0 / 8.5, size=idx.size) * 1.055
            goose_rb = rng.random(idx.size) < (0.016 if playoff_flag else 0.022)
            rush_yds[idx] = np.where(goose_rb, 0.0, np.round(rush_yds[idx] * p_rus_scheme * g_rb, 1))
            rec_yds[idx] = np.where(
                goose_rb,
                0.0,
                np.round(
                    rec_yds[idx] * max(0.95, 0.72 + 0.28 * qb_env_mult) * p_rec_scheme * g_rb,
                    1,
                ),
            )

    updates: list[pl.Series] = []
    if 'passing_yards' in cols:
        orig_dt = work_df.schema['passing_yards']
        s_pass = pl.Series('passing_yards', np.maximum(0.0, pass_yds))
        updates.append(s_pass.round(0).cast(orig_dt) if orig_dt.is_integer() else s_pass.cast(orig_dt))
    if 'receiving_yards' in cols:
        orig_dt = work_df.schema['receiving_yards']
        s_rec = pl.Series('receiving_yards', np.maximum(0.0, rec_yds))
        updates.append(s_rec.round(0).cast(orig_dt) if orig_dt.is_integer() else s_rec.cast(orig_dt))
    if 'rushing_yards' in cols:
        orig_dt = work_df.schema['rushing_yards']
        s_rush = pl.Series('rushing_yards', np.maximum(0.0, rush_yds))
        updates.append(s_rush.round(0).cast(orig_dt) if orig_dt.is_integer() else s_rush.cast(orig_dt))

    new_ledger = work_df.with_columns(updates)
    raw_obj: object = sim_out
    model_copy_fn = getattr(raw_obj, 'model_copy', None)
    if callable(model_copy_fn):
        return cast(_SimOutT, model_copy_fn(update={'ledger': new_ledger}))
    if dataclasses.is_dataclass(raw_obj) and not isinstance(raw_obj, type):
        return cast(_SimOutT, dataclasses.replace(raw_obj, ledger=new_ledger))
    return sim_out
