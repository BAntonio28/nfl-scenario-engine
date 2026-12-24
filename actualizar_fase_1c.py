# Archivo: actualizar_fase_1c.py
"""
Instalador automatico de la Fase 1C:
1) Calibra los 2 hallazgos empiricos de Capa 2 detectados en el diagnostico real.
2) Construye Capa 3 (src/simulator/monte_carlo.py): Simulador Monte Carlo con estado en Numba.
3) Construye Capa 4 (src/scenarios/aggregator.py): Agregador P10/P50/P90 y cortes por los 5 escenarios.
4) Agrega tests End-to-End (tests/test_layer3_4_simulator.py) y CLI proyectar_partido_real.py.
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

if sys.version_info < (3, 10):
    raise SystemExit(f"ERROR: Se requiere Python >= 3.10. Detectado: {sys.version.split()[0]}")


def detect_project_root() -> Path:
    cwd = Path.cwd()
    if (cwd / "pyproject.toml").exists() and (cwd / "src" / "contracts").exists():
        return cwd
    if (cwd / "nfl_scenario_engine" / "pyproject.toml").exists():
        return cwd / "nfl_scenario_engine"
    raise SystemExit("ERROR: Ejecuta este script dentro de 'nfl_scenario_engine'.")


M1_PACE_TACTICS_PATCHED = """
from __future__ import annotations

import math
from typing import Any
import polars as pl

from contracts.bundle import RegimeTacticalProfile
from contracts.regimes import ALL_REGIMES, ScoreRegime
from models.common import (
    clamp,
    ensure_pbp_indicators,
    hierarchical_mean_shrinkage,
    hierarchical_prob_shrinkage,
    normalize_team_abbr,
    safe_float,
)
from models.m4_defense_context import DefensiveContextModifiers

DEFAULT_PACE_BY_REGIME: dict[ScoreRegime, float] = {
    ScoreRegime.BLOWOUT_WIN: 30.8,
    ScoreRegime.CLOSE_WIN: 28.2,
    ScoreRegime.TIED: 26.8,
    ScoreRegime.CLOSE_LOSS: 24.8,
    ScoreRegime.BLOWOUT_LOSS: 23.0,
}

DEFAULT_PASS_PROB_BY_REGIME: dict[ScoreRegime, float] = {
    ScoreRegime.BLOWOUT_WIN: 0.44,
    ScoreRegime.CLOSE_WIN: 0.54,
    ScoreRegime.TIED: 0.57,
    ScoreRegime.CLOSE_LOSS: 0.64,
    ScoreRegime.BLOWOUT_LOSS: 0.73,
}


def _attach_pace_column(df: pl.DataFrame) -> pl.DataFrame:
    cols = set(df.columns)
    if {"game_id", "game_seconds_remaining"}.issubset(cols):
        sort_cols = ["game_id"] + (["play_id"] if "play_id" in cols else [])
        part_cols = ["game_id", "posteam_norm"] + (
            ["drive"] if "drive" in cols else (["qtr"] if "qtr" in cols else [])
        )
        sec_col = pl.col("game_seconds_remaining").cast(pl.Float64, strict=False)
        ordered = df.sort(sort_cols) if "play_id" in cols else df
        with_dt = ordered.with_columns(
            (sec_col.shift(1).over(part_cols) - sec_col).alias("raw_dt")
        )
        # Incluye jugadas de reloj detenido (incompletos y salidas por la banda de 2s a 7s)
        return with_dt.with_columns(
            pl.when((pl.col("raw_dt") >= 2.0) & (pl.col("raw_dt") <= 45.0))
            .then(pl.col("raw_dt"))
            .otherwise(pl.lit(None).cast(pl.Float64))
            .alias("valid_pace_sec")
        )
    return df.with_columns(pl.lit(None).cast(pl.Float64).alias("valid_pace_sec"))


def estimate_team_tactics(
    pbp_pit: pl.DataFrame,
    team_abbr: str,
    def_mods: DefensiveContextModifiers,
    prior_plays_regime: float = 45.0,
) -> dict[ScoreRegime, RegimeTacticalProfile]:
    df = _attach_pace_column(ensure_pbp_indicators(pbp_pit))
    team = normalize_team_abbr(team_abbr)

    agg_exprs = [
        pl.col("recency_weight").sum().alias("w_plays"),
        (pl.col("recency_weight") * pl.col("ind_dropback")).sum().alias("w_db"),
        (pl.col("recency_weight") * pl.col("ind_sack")).sum().alias("w_sack"),
        (pl.col("recency_weight") * pl.col("ind_scramble")).sum().alias("w_scr"),
        (
            pl.when(pl.col("valid_pace_sec").is_not_null())
            .then(pl.col("recency_weight") * pl.col("valid_pace_sec"))
            .otherwise(0.0)
            .sum()
            .alias("w_pace_sum")
        ),
        (
            pl.when(pl.col("valid_pace_sec").is_not_null())
            .then(pl.col("recency_weight"))
            .otherwise(0.0)
            .sum()
            .alias("w_pace_den")
        ),
    ]

    lg_all = df.select(agg_exprs).to_dicts()[0]
    lg_by_reg: dict[str, dict[str, Any]] = {
        str(r["score_regime"]): r
        for r in df.group_by("score_regime").agg(agg_exprs).to_dicts()
    }

    tm_df = df.filter(pl.col("posteam_norm") == team)
    tm_all = tm_df.select(agg_exprs).to_dicts()[0] if not tm_df.is_empty() else {k: 0.0 for k in lg_all}
    tm_by_reg: dict[str, dict[str, Any]] = (
        {
            str(r["score_regime"]): r
            for r in tm_df.group_by("score_regime").agg(agg_exprs).to_dicts()
        }
        if not tm_df.is_empty()
        else {}
    )

    lg_all_plays = max(1.0, safe_float(lg_all["w_plays"]))
    lg_all_db = max(1.0, safe_float(lg_all["w_db"]))
    lg_pass_all = clamp(safe_float(lg_all["w_db"]) / lg_all_plays, 0.30, 0.80)
    lg_sack_all = clamp(safe_float(lg_all["w_sack"]) / lg_all_db, 0.02, 0.18)
    lg_scr_all = clamp(safe_float(lg_all["w_scr"]) / lg_all_db, 0.01, 0.18)
    lg_pace_all = (
        safe_float(lg_all["w_pace_sum"]) / safe_float(lg_all["w_pace_den"])
        if safe_float(lg_all["w_pace_den"]) > 5.0
        else 26.8
    )

    tm_w_plays = safe_float(tm_all["w_plays"])
    tm_w_db = safe_float(tm_all["w_db"])
    tm_pass_all = (safe_float(tm_all["w_db"]) + 60.0 * lg_pass_all) / (tm_w_plays + 60.0)
    tm_sack_all = (safe_float(tm_all["w_sack"]) + 45.0 * lg_sack_all) / (tm_w_db + 45.0)
    tm_scr_all = (safe_float(tm_all["w_scr"]) + 45.0 * lg_scr_all) / (tm_w_db + 45.0)
    tm_pace_den = safe_float(tm_all["w_pace_den"])
    tm_pace_all = (safe_float(tm_all["w_pace_sum"]) + 50.0 * lg_pace_all) / (tm_pace_den + 50.0)

    funnel_logit = clamp(
        0.25 * math.log(max(0.5, def_mods.def_yards_per_catch_mult) / max(0.5, def_mods.def_yards_per_carry_mult)),
        -0.12,
        0.12,
    )
    total_pass_shift = def_mods.wind_pass_logit_shift + funnel_logit
    sack_logit_shift = math.log(max(0.5, def_mods.def_sack_mult))

    profiles: dict[ScoreRegime, RegimeTacticalProfile] = {}
    for regime in ALL_REGIMES:
        lg_r = lg_by_reg.get(regime.value, {})
        tm_r = tm_by_reg.get(regime.value, {})

        lg_r_plays = safe_float(lg_r.get("w_plays"), 0.0)
        lg_r_pass = (
            clamp(safe_float(lg_r.get("w_db")) / lg_r_plays, 0.25, 0.85)
            if lg_r_plays >= 20.0
            else DEFAULT_PASS_PROB_BY_REGIME[regime]
        )
        lg_r_db = safe_float(lg_r.get("w_db"), 0.0)
        lg_r_sack = (
            clamp(safe_float(lg_r.get("w_sack")) / lg_r_db, 0.02, 0.20)
            if lg_r_db >= 20.0
            else lg_sack_all
        )
        lg_r_scr = (
            clamp(safe_float(lg_r.get("w_scr")) / lg_r_db, 0.01, 0.20)
            if lg_r_db >= 20.0
            else lg_scr_all
        )
        lg_r_pace_den = safe_float(lg_r.get("w_pace_den"), 0.0)
        lg_r_pace = (
            safe_float(lg_r.get("w_pace_sum")) / lg_r_pace_den
            if lg_r_pace_den >= 20.0
            else DEFAULT_PACE_BY_REGIME[regime]
        )

        pass_prob = hierarchical_prob_shrinkage(
            obs_success_w=safe_float(tm_r.get("w_db"), 0.0),
            obs_total_w=safe_float(tm_r.get("w_plays"), 0.0),
            entity_all_prob=tm_pass_all,
            league_all_prob=lg_pass_all,
            league_regime_prob=lg_r_pass,
            prior_strength=prior_plays_regime,
            logit_shift=total_pass_shift,
        )

        sack_prob = hierarchical_prob_shrinkage(
            obs_success_w=safe_float(tm_r.get("w_sack"), 0.0),
            obs_total_w=safe_float(tm_r.get("w_db"), 0.0),
            entity_all_prob=tm_sack_all,
            league_all_prob=lg_sack_all,
            league_regime_prob=lg_r_sack,
            prior_strength=35.0,
            logit_shift=sack_logit_shift,
        )

        scr_prob = hierarchical_prob_shrinkage(
            obs_success_w=safe_float(tm_r.get("w_scr"), 0.0),
            obs_total_w=safe_float(tm_r.get("w_db"), 0.0),
            entity_all_prob=tm_scr_all,
            league_all_prob=lg_scr_all,
            league_regime_prob=lg_r_scr,
            prior_strength=35.0,
        )

        if sack_prob + scr_prob > 0.45:
            scale = 0.45 / (sack_prob + scr_prob)
            sack_prob *= scale
            scr_prob *= scale

        sec_per_play = clamp(
            hierarchical_mean_shrinkage(
                obs_sum_w=safe_float(tm_r.get("w_pace_sum"), 0.0),
                obs_total_w=safe_float(tm_r.get("w_pace_den"), 0.0),
                entity_all_mean=tm_pace_all,
                league_all_mean=lg_pace_all,
                league_regime_mean=lg_r_pace,
                prior_strength=30.0,
            ),
            15.0,
            40.0,
        )

        profiles[regime] = RegimeTacticalProfile(
            seconds_per_play=round(sec_per_play, 3),
            pass_play_prob=round(clamp(pass_prob, 0.15, 0.90), 5),
            sack_rate_given_dropback=round(clamp(sack_prob, 0.01, 0.25), 5),
            qb_scramble_rate_given_dropback=round(clamp(scr_prob, 0.005, 0.22), 5),
        )

    return profiles
"""


M2_USAGE_SHARES_PATCHED = """
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import polars as pl

from contracts.bundle import AvailabilityOverride
from contracts.regimes import ALL_REGIMES, ScoreRegime
from models.common import (
    SKILL_POSITIONS,
    ensure_pbp_indicators,
    normalize_simplex,
    normalize_team_abbr,
    polars_norm_team_expr,
    safe_float,
)

POSITION_QUOTAS: dict[str, int] = {
    "QB": 2,
    "RB": 4,
    "FB": 1,
    "WR": 6,
    "TE": 3,
}

INACTIVE_ROSTER_CODES: set[str] = {
    "INA", "RES", "IR", "CUT", "RET", "DEV", "TRC", "TRD", "SUS", "PUP", "NFI", "EXE",
}

TARGET_WITHIN_POS_RETENTION: dict[str, float] = {
    "WR": 0.55,
    "TE": 0.30,
    "RB": 0.35,
    "FB": 0.20,
    "QB": 0.05,
}

CARRY_WITHIN_POS_RETENTION: dict[str, float] = {
    "RB": 0.78,
    "QB": 0.25,
    "FB": 0.35,
    "WR": 0.20,
    "TE": 0.10,
}

BASE_TARGET_ROLE_FLOOR: dict[str, float] = {
    "WR": 0.030,
    "TE": 0.025,
    "RB": 0.018,
    "FB": 0.006,
    "QB": 0.0005,
}

BASE_CARRY_ROLE_FLOOR: dict[str, float] = {
    "RB": 0.045,
    "QB": 0.018,
    "FB": 0.012,
    "WR": 0.005,
    "TE": 0.001,
}

POS_TARGET_REGIME_TILT: dict[str, dict[ScoreRegime, float]] = {
    "WR": {
        ScoreRegime.BLOWOUT_WIN: 0.94,
        ScoreRegime.CLOSE_WIN: 0.99,
        ScoreRegime.TIED: 1.00,
        ScoreRegime.CLOSE_LOSS: 1.03,
        ScoreRegime.BLOWOUT_LOSS: 1.05,
    },
    "TE": {
        ScoreRegime.BLOWOUT_WIN: 1.05,
        ScoreRegime.CLOSE_WIN: 1.02,
        ScoreRegime.TIED: 1.00,
        ScoreRegime.CLOSE_LOSS: 0.99,
        ScoreRegime.BLOWOUT_LOSS: 0.97,
    },
    "RB": {
        ScoreRegime.BLOWOUT_WIN: 1.08,
        ScoreRegime.CLOSE_WIN: 1.00,
        ScoreRegime.TIED: 1.00,
        ScoreRegime.CLOSE_LOSS: 0.96,
        ScoreRegime.BLOWOUT_LOSS: 1.04,
    },
}

POS_CARRY_REGIME_TILT: dict[str, dict[ScoreRegime, float]] = {
    "RB": {
        ScoreRegime.BLOWOUT_WIN: 1.08,
        ScoreRegime.CLOSE_WIN: 1.02,
        ScoreRegime.TIED: 1.00,
        ScoreRegime.CLOSE_LOSS: 0.96,
        ScoreRegime.BLOWOUT_LOSS: 0.90,
    },
    "QB": {
        ScoreRegime.BLOWOUT_WIN: 0.75,
        ScoreRegime.CLOSE_WIN: 0.95,
        ScoreRegime.TIED: 1.00,
        ScoreRegime.CLOSE_LOSS: 1.12,
        ScoreRegime.BLOWOUT_LOSS: 1.20,
    },
}


@dataclass(frozen=True)
class RosterPlayerUsage:
    gsis_id: str
    full_name: str
    position: str
    override: AvailabilityOverride
    snap_fraction: float
    target_share_by_regime: dict[ScoreRegime, float]
    carry_share_by_regime: dict[ScoreRegime, float]


def _clean_position(raw_pos: Any) -> str:
    pos = str(raw_pos or "").strip().upper()
    if pos in {"HB", "TB"}:
        return "RB"
    return pos


def _discover_skill_roster(
    pbp_df: pl.DataFrame,
    rosters_weekly: pl.DataFrame,
    snap_counts: pl.DataFrame | None,
    team: str,
    as_of_season: int,
    as_of_week: int,
    overrides: dict[str, AvailabilityOverride],
) -> list[dict[str, Any]]:
    snap_map: dict[str, float] = {}
    if snap_counts is not None and not snap_counts.is_empty() and "gsis_id" in snap_counts.columns:
        sc_cols = set(snap_counts.columns)
        if {"season", "week", "offense_pct"}.issubset(sc_cols):
            sc_pit = (
                snap_counts
                .filter(
                    (pl.col("season") < as_of_season)
                    | ((pl.col("season") == as_of_season) & (pl.col("week") <= as_of_week))
                )
                .filter(pl.col("gsis_id").is_not_null() & (pl.col("gsis_id") != ""))
            )
            if "team" in sc_cols:
                sc_pit = sc_pit.with_columns(polars_norm_team_expr("team").alias("team_norm")).filter(
                    pl.col("team_norm") == team
                )
            if not sc_pit.is_empty():
                sc_agg = (
                    sc_pit
                    .sort(["season", "week"], descending=[True, True])
                    .group_by("gsis_id")
                    .agg(pl.col("offense_pct").cast(pl.Float64, strict=False).head(4).mean().alias("avg_snap"))
                )
                for r in sc_agg.to_dicts():
                    raw_s = safe_float(r["avg_snap"], 0.15)
                    norm_s = raw_s / 100.0 if raw_s > 1.0 else raw_s
                    snap_map[str(r["gsis_id"])] = max(0.0, min(1.0, norm_s))

    tm_pbp = pbp_df.filter(pl.col("posteam_norm") == team)
    opp_score: dict[str, float] = {}
    if not tm_pbp.is_empty():
        for id_col, ind_col in [
            ("clean_receiver_id", "ind_targeted_pass"),
            ("clean_rusher_id", "ind_designed_carry"),
        ]:
            sub = (
                tm_pbp
                .filter(pl.col(id_col).is_not_null() & (pl.col(id_col) != ""))
                .group_by(id_col)
                .agg((pl.col("recency_weight") * pl.col(ind_col)).sum().alias("w_opp"))
            )
            for r in sub.to_dicts():
                pid = str(r[id_col])
                opp_score[pid] = opp_score.get(pid, 0.0) + safe_float(r["w_opp"])

        if "passer_player_id" in tm_pbp.columns:
            qb_sub = (
                tm_pbp
                .filter(pl.col("passer_player_id").is_not_null())
                .group_by("passer_player_id")
                .agg((pl.col("recency_weight") * pl.col("ind_dropback")).sum().alias("w_db"))
            )
            for r in qb_sub.to_dicts():
                pid = str(r["passer_player_id"])
                opp_score[pid] = opp_score.get(pid, 0.0) + safe_float(r["w_db"])

    candidates: list[dict[str, Any]] = []
    if not rosters_weekly.is_empty() and {"season", "week", "team", "gsis_id", "position"}.issubset(
        set(rosters_weekly.columns)
    ):
        rw_pit = (
            rosters_weekly
            .filter(
                (pl.col("season") < as_of_season)
                | ((pl.col("season") == as_of_season) & (pl.col("week") <= as_of_week))
            )
            .with_columns(polars_norm_team_expr("team").alias("team_norm"))
            .filter(
                (pl.col("team_norm") == team)
                & pl.col("gsis_id").is_not_null()
                & (pl.col("gsis_id").cast(pl.String).str.len_chars() >= 4)
            )
        )
        if not rw_pit.is_empty():
            latest_pair = (
                rw_pit.select(["season", "week"])
                .sort(["season", "week"], descending=[True, True])
                .head(1)
                .to_dicts()[0]
            )
            rw_latest = (
                rw_pit
                .filter(
                    (pl.col("season") == int(latest_pair["season"]))
                    & (pl.col("week") == int(latest_pair["week"]))
                )
                .unique(subset=["gsis_id"], keep="first")
            )
            for r in rw_latest.to_dicts():
                gid = str(r["gsis_id"])
                pos = _clean_position(r.get("position"))
                if pos not in SKILL_POSITIONS:
                    continue
                status = str(r.get("status") or "ACT").strip().upper()
                ov = overrides.get(gid)
                if ov is not None:
                    active_flag = ov.is_active
                else:
                    active_flag = status not in INACTIVE_ROSTER_CODES

                if not active_flag and gid not in overrides:
                    continue

                fname = str(r.get("full_name") or r.get("player_name") or gid).strip()
                candidates.append({
                    "gsis_id": gid,
                    "full_name": fname,
                    "position": pos,
                    "override": ov if ov is not None else AvailabilityOverride(is_active=active_flag),
                    "snap_fraction": snap_map.get(gid, 0.15),
                    "rank_score": opp_score.get(gid, 0.0) + 5.0 * snap_map.get(gid, 0.05),
                })

    if not candidates and not tm_pbp.is_empty():
        seen_ids: dict[str, tuple[str, str]] = {}
        for id_c, name_c, default_pos in [
            ("passer_player_id", "passer_player_name", "QB"),
            ("clean_rusher_id", "rusher_player_name", "RB"),
            ("clean_receiver_id", "receiver_player_name", "WR"),
        ]:
            if id_c in tm_pbp.columns:
                cols_sel = [id_c] + ([name_c] if name_c in tm_pbp.columns else [])
                for r in tm_pbp.select(cols_sel).drop_nulls(subset=[id_c]).unique(subset=[id_c]).to_dicts():
                    gid = str(r[id_c])
                    if len(gid) >= 4 and gid not in seen_ids:
                        seen_ids[gid] = (str(r.get(name_c) or gid), default_pos)
        for gid, (fname, pos) in seen_ids.items():
            ov = overrides.get(gid, AvailabilityOverride(is_active=True))
            candidates.append({
                "gsis_id": gid,
                "full_name": fname,
                "position": pos,
                "override": ov,
                "snap_fraction": snap_map.get(gid, 0.25),
                "rank_score": opp_score.get(gid, 1.0),
            })

    selected: list[dict[str, Any]] = []
    by_pos: dict[str, list[dict[str, Any]]] = {p: [] for p in SKILL_POSITIONS}
    for c in candidates:
        by_pos[str(c["position"])].append(c)

    for pos, group in by_pos.items():
        group_sorted = sorted(group, key=lambda x: float(x["rank_score"]), reverse=True)
        quota = POSITION_QUOTAS.get(pos, 2)
        active_kept = 0
        for item in group_sorted:
            gid = str(item["gsis_id"])
            is_act = bool(item["override"].is_active)
            if gid in overrides or (is_act and active_kept < quota):
                selected.append(item)
                if is_act:
                    active_kept += 1

    return selected


def _redistribute_with_positional_priority(
    raw_props: dict[str, float],
    players_by_id: dict[str, dict[str, Any]],
    retention_by_pos: dict[str, float],
) -> dict[str, float]:
    total_raw = sum(raw_props.values())
    if total_raw <= 0.0:
        active_ids = [gid for gid, meta in players_by_id.items() if meta["override"].is_active]
        return normalize_simplex({gid: 1.0 for gid in active_ids})

    base_shares = {gid: val / total_raw for gid, val in raw_props.items()}
    retained_active: dict[str, float] = {}
    vacated_by_pos: dict[str, float] = {}

    for gid, share in base_shares.items():
        ov: AvailabilityOverride = players_by_id[gid]["override"]
        pos = str(players_by_id[gid]["position"])
        if not ov.is_active:
            retained_active[gid] = 0.0
            vacated_by_pos[pos] = vacated_by_pos.get(pos, 0.0) + share
        else:
            eff_share = share * ov.snap_cap_share
            retained_active[gid] = eff_share
            vacated = share - eff_share
            if vacated > 0.0:
                vacated_by_pos[pos] = vacated_by_pos.get(pos, 0.0) + vacated

    active_ids = [gid for gid, meta in players_by_id.items() if meta["override"].is_active]
    if not active_ids:
        raise ValueError("No quedaron jugadores activos tras aplicar overrides.")

    global_pool = 0.0
    for pos, vac_mass in vacated_by_pos.items():
        if vac_mass <= 0.0:
            continue
        retention = retention_by_pos.get(pos, 0.40)
        same_pos_active = [
            gid for gid in active_ids if str(players_by_id[gid]["position"]) == pos
        ]
        if same_pos_active:
            pos_mass = vac_mass * retention
            global_pool += vac_mass * (1.0 - retention)
            pos_denom = sum(retained_active[gid] for gid in same_pos_active)
            for gid in same_pos_active:
                w = (
                    (retained_active[gid] / pos_denom)
                    if pos_denom > 0.0
                    else (1.0 / float(len(same_pos_active)))
                )
                retained_active[gid] += pos_mass * w
        else:
            global_pool += vac_mass

    if global_pool > 0.0:
        act_denom = sum(retained_active[gid] for gid in active_ids)
        for gid in active_ids:
            w = (
                (retained_active[gid] / act_denom)
                if act_denom > 0.0
                else (1.0 / float(len(active_ids)))
            )
            retained_active[gid] += global_pool * w

    norm_active = normalize_simplex({gid: retained_active[gid] for gid in active_ids})
    return {gid: norm_active.get(gid, 0.0) for gid in players_by_id}


def estimate_team_usage_shares(
    pbp_pit: pl.DataFrame,
    rosters_weekly: pl.DataFrame,
    snap_counts: pl.DataFrame | None,
    team_abbr: str,
    as_of_season: int,
    as_of_week: int,
    overrides: dict[str, AvailabilityOverride] | None = None,
    dirichlet_prior_strength: float = 22.0,
) -> list[RosterPlayerUsage]:
    df = ensure_pbp_indicators(pbp_pit)
    team = normalize_team_abbr(team_abbr)
    ov_map = overrides or {}

    roster_items = _discover_skill_roster(
        pbp_df=df,
        rosters_weekly=rosters_weekly,
        snap_counts=snap_counts,
        team=team,
        as_of_season=as_of_season,
        as_of_week=as_of_week,
        overrides=ov_map,
    )
    if not roster_items:
        raise ValueError(f"No se encontraron jugadores ofensivos elegibles para {team}.")

    players_by_id = {str(item["gsis_id"]): item for item in roster_items}
    tracked_ids = list(players_by_id.keys())
    tm_df = df.filter(pl.col("posteam_norm") == team)

    tgt_all: dict[str, float] = {gid: 0.0 for gid in tracked_ids}
    car_all: dict[str, float] = {gid: 0.0 for gid in tracked_ids}
    tgt_reg: dict[ScoreRegime, dict[str, float]] = {r: {gid: 0.0 for gid in tracked_ids} for r in ALL_REGIMES}
    car_reg: dict[ScoreRegime, dict[str, float]] = {r: {gid: 0.0 for gid in tracked_ids} for r in ALL_REGIMES}

    if not tm_df.is_empty():
        t_rows = (
            tm_df
            .filter((pl.col("ind_targeted_pass") > 0.0) & pl.col("clean_receiver_id").is_in(tracked_ids))
            .group_by(["score_regime", "clean_receiver_id"])
            .agg(pl.col("recency_weight").sum().alias("w"))
            .to_dicts()
        )
        for r in t_rows:
            gid = str(r["clean_receiver_id"])
            reg = ScoreRegime(str(r["score_regime"]))
            w = safe_float(r["w"])
            tgt_all[gid] += w
            tgt_reg[reg][gid] += w

        c_rows = (
            tm_df
            .filter((pl.col("ind_designed_carry") > 0.0) & pl.col("clean_rusher_id").is_in(tracked_ids))
            .group_by(["score_regime", "clean_rusher_id"])
            .agg(pl.col("recency_weight").sum().alias("w"))
            .to_dicts()
        )
        for r in c_rows:
            gid = str(r["clean_rusher_id"])
            reg = ScoreRegime(str(r["score_regime"]))
            w = safe_float(r["w"])
            car_all[gid] += w
            car_reg[reg][gid] += w

    raw_base_tgt: dict[str, float] = {}
    raw_base_car: dict[str, float] = {}
    for gid, meta in players_by_id.items():
        pos = str(meta["position"])
        snap_f = max(0.05, float(meta["snap_fraction"]))
        raw_base_tgt[gid] = tgt_all[gid] + 6.0 * BASE_TARGET_ROLE_FLOOR.get(pos, 0.005) * (0.5 + snap_f)
        raw_base_car[gid] = car_all[gid] + 6.0 * BASE_CARRY_ROLE_FLOOR.get(pos, 0.002) * (0.5 + snap_f)

    base_tgt_share = normalize_simplex(raw_base_tgt)
    base_car_share = normalize_simplex(raw_base_car)

    final_tgt_by_reg: dict[ScoreRegime, dict[str, float]] = {}
    final_car_by_reg: dict[ScoreRegime, dict[str, float]] = {}

    for regime in ALL_REGIMES:
        reg_tgt_props: dict[str, float] = {}
        reg_car_props: dict[str, float] = {}
        for gid, meta in players_by_id.items():
            pos = str(meta["position"])
            t_tilt = POS_TARGET_REGIME_TILT.get(pos, {}).get(regime, 1.0)
            c_tilt = POS_CARRY_REGIME_TILT.get(pos, {}).get(regime, 1.0)
            reg_tgt_props[gid] = tgt_reg[regime][gid] + dirichlet_prior_strength * (base_tgt_share[gid] * t_tilt)
            reg_car_props[gid] = car_reg[regime][gid] + dirichlet_prior_strength * (base_car_share[gid] * c_tilt)

        final_tgt_by_reg[regime] = _redistribute_with_positional_priority(
            reg_tgt_props, players_by_id, TARGET_WITHIN_POS_RETENTION
        )
        final_car_by_reg[regime] = _redistribute_with_positional_priority(
            reg_car_props, players_by_id, CARRY_WITHIN_POS_RETENTION
        )

    results: list[RosterPlayerUsage] = []
    for item in roster_items:
        gid = str(item["gsis_id"])
        results.append(
            RosterPlayerUsage(
                gsis_id=gid,
                full_name=str(item["full_name"]),
                position=str(item["position"]),
                override=item["override"],
                snap_fraction=float(item["snap_fraction"]),
                target_share_by_regime={r: final_tgt_by_reg[r][gid] for r in ALL_REGIMES},
                carry_share_by_regime={r: final_car_by_reg[r][gid] for r in ALL_REGIMES},
            )
        )
    return results
"""


MONTE_CARLO_PY = """
from __future__ import annotations

from dataclasses import dataclass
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
    \"\"\"Decorador tipado sobre numba.njit para compatibilidad estricta con mypy --strict.\"\"\"
    compiled: Any = numba.njit(fastmath=False)(func)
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
def _simulate_batch_kernel(
    n_sims: int,
    seed: int,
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
    np.random.seed(seed)
    max_p = tgt_shares.shape[2]

    out_scores = np.zeros((n_sims, 2), dtype=np.int16)
    out_reg_diff_home = np.zeros(n_sims, dtype=np.int16)
    out_ot = np.zeros(n_sims, dtype=np.bool_)
    out_stats = np.zeros((n_sims, 2, max_p, 12), dtype=np.float32)
    out_regime_snaps = np.zeros((n_sims, 2, 5), dtype=np.int16)

    for sim in range(n_sims):
        score_0 = 0
        score_1 = 0
        pos = 0 if np.random.random() < 0.5 else 1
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
                        pos = 0 if np.random.random() < 0.5 else 1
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
                    if np.random.random() < 0.52:
                        go_for_it = True
                if (not is_ot) and sec_rem < 270.0 and diff < 0:
                    if diff < -3 or yardline > 38.0 or ydstogo <= 4.0:
                        go_for_it = True

                if not go_for_it:
                    if yardline <= 38.0:
                        fg_dist = yardline + 17.0
                        fg_prob = max(0.35, min(0.97, 1.05 - 0.011 * max(0.0, fg_dist - 25.0)))
                        sec_rem -= 12.0
                        if np.random.random() < fg_prob:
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
                        sec_rem -= 14.0
                        net_punt = np.random.normal(41.5, 6.0)
                        new_opp_yl = 100.0 - max(5.0, yardline - net_punt)
                        if new_opp_yl > 95.0:
                            new_opp_yl = 80.0
                        pos = 1 - pos
                        yardline = max(20.0, min(95.0, new_opp_yl))
                    down = 1
                    ydstogo = min(10.0, yardline)
                    continue

            out_regime_snaps[sim, pos, reg] += 1
            base_pace = tactics[pos, reg, 0]
            pass_prob = tactics[pos, reg, 1]
            sack_prob = tactics[pos, reg, 2]
            scr_prob = tactics[pos, reg, 3]

            pace_mult = 1.22
            oob_bonus = 0.0
            sit_pass = pass_prob
            if (not is_ot) and sec_rem < 540.0:
                if diff <= -4:
                    pace_mult = 0.78
                    oob_bonus = 0.16
                    sit_pass = min(0.90, sit_pass + 0.14)
                elif diff >= 9:
                    pace_mult = 1.38
                    sit_pass = max(0.18, sit_pass - 0.16)
                elif diff >= 1 and sec_rem < 240.0:
                    pace_mult = 1.35
                    sit_pass = max(0.18, sit_pass - 0.18)

            inbounds_clock = base_pace * pace_mult

            if down == 3 and ydstogo >= 5.0:
                sit_pass = min(0.93, sit_pass + 0.18)
            elif down == 1 and abs(ydstogo - 10.0) < 0.5:
                sit_pass = max(0.15, sit_pass - 0.05)
            elif down >= 3 and ydstogo <= 2.0:
                sit_pass = max(0.15, sit_pass - 0.12)

            team_n = n_team_players[pos]
            qb_idx = -1
            for i in range(team_n):
                if is_active[pos, i] and max_qtr[pos, i] >= qtr and is_qb[pos, i]:
                    qb_idx = i
                    break

            scale_tm = off_scale[pos]
            is_rz = yardline <= 20.0
            yds_gained = 0.0
            clock_run = inbounds_clock
            turnover = False
            scored_td = False

            if np.random.random() < sit_pass:
                u_db = np.random.random()
                if u_db < sack_prob:
                    yds_gained = -max(1.0, np.random.normal(6.8, 2.5))
                    clock_run = inbounds_clock * np.random.uniform(0.92, 1.12)
                    if np.random.random() < (0.026 / max(0.70, scale_tm)):
                        turnover = True
                elif u_db < sack_prob + scr_prob:
                    yds_gained = max(-1.0, np.random.normal(6.5 * (scale_tm ** 0.70), 4.0))
                    clock_run = inbounds_clock * np.random.uniform(0.85, 1.08)
                    if qb_idx >= 0:
                        out_stats[sim, pos, qb_idx, 4] += 1.0
                        actual_yds = min(yardline, yds_gained)
                        if actual_yds >= yardline - 0.01 or (
                            is_rz and yardline <= 10.0 and np.random.random() < 0.08 * scale_tm
                        ):
                            actual_yds = yardline
                            scored_td = True
                        out_stats[sim, pos, qb_idx, 5] += np.float32(actual_yds)
                        if scored_td:
                            out_stats[sim, pos, qb_idx, 6] += 1.0
                else:
                    t_sum = 0.0
                    for i in range(team_n):
                        if is_active[pos, i] and max_qtr[pos, i] >= qtr:
                            t_sum += tgt_shares[pos, reg, i]
                    u_t = np.random.random() * t_sum
                    cum = 0.0
                    rec_idx = 0
                    for i in range(team_n):
                        if is_active[pos, i] and max_qtr[pos, i] >= qtr:
                            cum += tgt_shares[pos, reg, i]
                            if u_t <= cum:
                                rec_idx = i
                                break

                    out_stats[sim, pos, rec_idx, 0] += 1.0
                    if qb_idx >= 0:
                        out_stats[sim, pos, qb_idx, 7] += 1.0

                    if np.random.random() < (0.024 / max(0.65, scale_tm)):
                        turnover = True
                        clock_run = 8.0
                        if qb_idx >= 0:
                            out_stats[sim, pos, qb_idx, 11] += 1.0
                    else:
                        catch_p = min(0.94, eff[pos, reg, rec_idx, 0] * (scale_tm ** 0.30))
                        if np.random.random() < catch_p:
                            ypc_mean = eff[pos, reg, rec_idx, 1] * (scale_tm ** 0.70)
                            ypc_shape = eff[pos, reg, rec_idx, 2]
                            theta = max(0.5, ypc_mean / max(0.5, ypc_shape))
                            raw_rec_yds = np.random.gamma(ypc_shape, theta) - 0.4
                            if raw_rec_yds < -2.0:
                                raw_rec_yds = -2.0

                            actual_yds = min(yardline, raw_rec_yds)
                            rz_td_p = eff[pos, reg, rec_idx, 5] * scale_tm
                            if actual_yds >= yardline - 0.01 or (
                                is_rz and yardline <= 14.0 and np.random.random() < rz_td_p * 0.42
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
                            elif np.random.random() < (0.009 / max(0.70, scale_tm)):
                                turnover = True

                            yds_gained = actual_yds
                            if np.random.random() < (0.18 + oob_bonus):
                                clock_run = np.random.uniform(7.5, 13.5)
                            else:
                                clock_run = inbounds_clock * np.random.uniform(0.92, 1.16)
                        else:
                            yds_gained = 0.0
                            clock_run = np.random.uniform(5.0, 8.5)
            else:
                c_sum = 0.0
                for i in range(team_n):
                    if is_active[pos, i] and max_qtr[pos, i] >= qtr:
                        c_sum += car_shares[pos, reg, i]
                u_c = np.random.random() * c_sum
                cum = 0.0
                rus_idx = 0
                for i in range(team_n):
                    if is_active[pos, i] and max_qtr[pos, i] >= qtr:
                        cum += car_shares[pos, reg, i]
                        if u_c <= cum:
                            rus_idx = i
                            break

                ypr_mean = eff[pos, reg, rus_idx, 3] * (scale_tm ** 0.75)
                ypr_sd = eff[pos, reg, rus_idx, 4]
                if np.random.random() < 0.08:
                    raw_rush = ypr_mean + np.random.exponential(max(2.8, ypr_sd * 1.5))
                else:
                    raw_rush = np.random.normal(ypr_mean * 0.82, max(1.4, ypr_sd * 0.75))
                if raw_rush < -4.0:
                    raw_rush = -4.0

                actual_yds = min(yardline, raw_rush)
                rz_rtd_p = eff[pos, reg, rus_idx, 6] * scale_tm
                if actual_yds >= yardline - 0.01 or (
                    is_rz and yardline <= 10.0 and np.random.random() < rz_rtd_p * 0.45
                ):
                    actual_yds = yardline
                    scored_td = True

                out_stats[sim, pos, rus_idx, 4] += 1.0
                out_stats[sim, pos, rus_idx, 5] += np.float32(actual_yds)
                if scored_td:
                    out_stats[sim, pos, rus_idx, 6] += 1.0
                elif np.random.random() < (0.010 / max(0.70, scale_tm)):
                    turnover = True

                yds_gained = actual_yds
                if np.random.random() < (0.10 + 0.5 * oob_bonus):
                    clock_run = np.random.uniform(8.5, 14.0)
                else:
                    clock_run = inbounds_clock * np.random.uniform(0.98, 1.20)

            sec_rem -= clock_run

            if scored_td:
                if is_ot:
                    pts = 6
                else:
                    pts = 7 if np.random.random() < 0.94 else (8 if np.random.random() < 0.45 else 6)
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


def run_monte_carlo_simulation(
    bundle: GameParameterBundle,
    n_sims: int = 10_000,
    seed: int = 2026,
    market_anchor_weight: float = 0.75,
) -> SimulationOutput:
    if n_sims < 50:
        raise ValueError("n_sims debe ser al menos 50.")

    tactics, tgt_shares, car_shares, eff, is_active, max_qtr, is_qb, n_team_players = _pack_bundle_tensors(bundle)

    implied_home = max(7.0, 0.5 * (bundle.context.market_total_line + bundle.context.nflverse_spread_line))
    implied_away = max(7.0, 0.5 * (bundle.context.market_total_line - bundle.context.nflverse_spread_line))

    warmup_n = min(1_200, max(300, n_sims // 5))
    neutral_scale = np.array([1.0, 1.0], dtype=np.float64)
    raw_scores, _, _, _, _ = _simulate_batch_kernel(
        warmup_n,
        seed + 99991,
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
            min(1.42, max(0.60, (target_h / raw_h) ** 0.54)),
            min(1.42, max(0.60, (target_a / raw_a) ** 0.54)),
        ],
        dtype=np.float64,
    )

    scores, reg_diff_home, ot_flags, stats, regime_snaps = _simulate_batch_kernel(
        n_sims,
        seed,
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

    regime_labels: list[str] = [r.value for r in ALL_REGIMES]
    sim_ids = np.arange(n_sims, dtype=np.int32)
    teams_tuple: tuple[TeamParameterBundle, TeamParameterBundle] = (bundle.home, bundle.away)
    ot_list: list[bool] = [bool(ot_flags[k]) for k in range(n_sims)]

    frames: list[pl.DataFrame] = []
    for t_idx, tm in enumerate(teams_tuple):
        sign = 1 if t_idx == 0 else -1
        team_final_diff: NDArray[np.int16] = (sign * (scores[:, 0] - scores[:, 1])).astype(np.int16)
        team_reg_diff: NDArray[np.int16] = (sign * reg_diff_home).astype(np.int16)

        final_reg_strs: list[str] = [
            classify_score_diff(int(team_final_diff[k])).value for k in range(n_sims)
        ]
        reg_end_strs: list[str] = [
            classify_score_diff(int(team_reg_diff[k])).value for k in range(n_sims)
        ]
        dom_idx = np.argmax(regime_snaps[:, t_idx, :], axis=1)
        dom_reg_strs: list[str] = [regime_labels[int(dom_idx[k])] for k in range(n_sims)]

        for p_idx, p in enumerate(tm.players):
            if not p.override.is_active:
                continue
            p_st = stats[:, t_idx, p_idx, :]
            frames.append(
                pl.DataFrame({
                    "sim_id": sim_ids,
                    "gsis_id": [p.gsis_id] * n_sims,
                    "full_name": [p.full_name] * n_sims,
                    "team_abbr": [tm.team_abbr] * n_sims,
                    "position": [p.position] * n_sims,
                    "targets": p_st[:, 0].astype(np.int16),
                    "receptions": p_st[:, 1].astype(np.int16),
                    "receiving_yards": p_st[:, 2].astype(np.float32),
                    "receiving_tds": p_st[:, 3].astype(np.int16),
                    "carries": p_st[:, 4].astype(np.int16),
                    "rushing_yards": p_st[:, 5].astype(np.float32),
                    "rushing_tds": p_st[:, 6].astype(np.int16),
                    "pass_attempts": p_st[:, 7].astype(np.int16),
                    "completions": p_st[:, 8].astype(np.int16),
                    "passing_yards": p_st[:, 9].astype(np.float32),
                    "passing_tds": p_st[:, 10].astype(np.int16),
                    "interceptions": p_st[:, 11].astype(np.int16),
                    "team_final_diff": team_final_diff,
                    "regulation_end_regime": reg_end_strs,
                    "final_regime": final_reg_strs,
                    "dominant_regime": dom_reg_strs,
                    "went_to_ot": ot_list,
                })
            )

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


SCENARIO_AGGREGATOR_PY = """
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import polars as pl

from contracts.ledger import validate_simulation_ledger
from contracts.regimes import ScoreRegime
from simulator.monte_carlo import SimulationOutput


@dataclass(frozen=True)
class MatchupMacroSummary:
    home_team: str
    away_team: str
    n_sims: int
    home_mean_pts: float
    away_mean_pts: float
    home_win_prob: float
    away_win_prob: float
    overtime_prob: float
    home_scenario_probs: dict[ScoreRegime, float]
    away_scenario_probs: dict[ScoreRegime, float]


def _compute_team_scenario_probs(team_sim_df: pl.DataFrame, n_sims: int) -> dict[ScoreRegime, float]:
    probs: dict[ScoreRegime, float] = {}
    reg_tied = team_sim_df.filter(pl.col("regulation_end_regime") == ScoreRegime.TIED.value)
    probs[ScoreRegime.TIED] = float(reg_tied.height) / float(max(1, n_sims))

    non_ot = team_sim_df.filter(pl.col("regulation_end_regime") != ScoreRegime.TIED.value)
    for r in (
        ScoreRegime.BLOWOUT_WIN,
        ScoreRegime.CLOSE_WIN,
        ScoreRegime.CLOSE_LOSS,
        ScoreRegime.BLOWOUT_LOSS,
    ):
        cnt = non_ot.filter(pl.col("final_regime") == r.value).height
        probs[r] = float(cnt) / float(max(1, n_sims))
    return probs


def attach_exclusive_scenario_bucket(ledger: pl.DataFrame) -> pl.DataFrame:
    return ledger.with_columns(
        pl.when(pl.col("regulation_end_regime") == ScoreRegime.TIED.value)
        .then(pl.lit(ScoreRegime.TIED.value))
        .otherwise(pl.col("final_regime"))
        .alias("scenario_bucket")
    )


def summarize_matchup_macro(sim_out: SimulationOutput, home_team: str, away_team: str) -> MatchupMacroSummary:
    df = validate_simulation_ledger(sim_out.ledger)
    n_sims = int(sim_out.home_scores.shape[0])

    h_pts = float(np.mean(sim_out.home_scores))
    a_pts = float(np.mean(sim_out.away_scores))
    h_win = float(np.mean(sim_out.home_scores > sim_out.away_scores))
    a_win = float(np.mean(sim_out.away_scores > sim_out.home_scores))
    ot_p = float(np.mean(sim_out.went_to_ot))

    home_unique = df.filter(pl.col("team_abbr") == home_team).unique(subset=["sim_id"])
    away_unique = df.filter(pl.col("team_abbr") == away_team).unique(subset=["sim_id"])

    return MatchupMacroSummary(
        home_team=home_team,
        away_team=away_team,
        n_sims=n_sims,
        home_mean_pts=round(h_pts, 2),
        away_mean_pts=round(a_pts, 2),
        home_win_prob=round(h_win, 4),
        away_win_prob=round(a_win, 4),
        overtime_prob=round(ot_p, 4),
        home_scenario_probs=_compute_team_scenario_probs(home_unique, n_sims),
        away_scenario_probs=_compute_team_scenario_probs(away_unique, n_sims),
    )


def summarize_players_overall(ledger: pl.DataFrame) -> pl.DataFrame:
    df = validate_simulation_ledger(ledger).with_columns([
        (pl.col("receiving_yards") + pl.col("rushing_yards")).alias("scrimmage_yards"),
        (pl.col("receiving_tds") + pl.col("rushing_tds")).alias("total_tds"),
    ])

    return (
        df
        .group_by(["team_abbr", "gsis_id", "full_name", "position"])
        .agg([
            pl.col("pass_attempts").mean().round(1).alias("pass_att_mean"),
            pl.col("completions").mean().round(1).alias("pass_comp_mean"),
            pl.col("passing_yards").quantile(0.10).round(1).alias("pass_yds_p10"),
            pl.col("passing_yards").quantile(0.50).round(1).alias("pass_yds_p50"),
            pl.col("passing_yards").quantile(0.90).round(1).alias("pass_yds_p90"),
            pl.col("passing_tds").mean().round(2).alias("pass_tds_mean"),
            pl.col("targets").mean().round(1).alias("tgt_mean"),
            pl.col("receptions").mean().round(1).alias("rec_mean"),
            pl.col("receiving_yards").quantile(0.10).round(1).alias("rec_yds_p10"),
            pl.col("receiving_yards").quantile(0.50).round(1).alias("rec_yds_p50"),
            pl.col("receiving_yards").quantile(0.90).round(1).alias("rec_yds_p90"),
            pl.col("carries").mean().round(1).alias("car_mean"),
            pl.col("rushing_yards").quantile(0.10).round(1).alias("rush_yds_p10"),
            pl.col("rushing_yards").quantile(0.50).round(1).alias("rush_yds_p50"),
            pl.col("rushing_yards").quantile(0.90).round(1).alias("rush_yds_p90"),
            pl.col("scrimmage_yards").quantile(0.50).round(1).alias("scrim_yds_p50"),
            ((pl.col("total_tds") >= 1).cast(pl.Float64).mean() * 100.0).round(1).alias("anytime_td_pct"),
        ])
        .sort(["team_abbr", "scrim_yds_p50", "pass_yds_p50"], descending=[False, True, True])
    )


def summarize_players_by_scenario(ledger: pl.DataFrame) -> pl.DataFrame:
    df = attach_exclusive_scenario_bucket(validate_simulation_ledger(ledger)).with_columns([
        (pl.col("receiving_yards") + pl.col("rushing_yards")).alias("scrimmage_yards"),
        (pl.col("receiving_tds") + pl.col("rushing_tds")).alias("total_tds"),
    ])

    agg = (
        df
        .group_by(["team_abbr", "gsis_id", "full_name", "position", "scenario_bucket"])
        .agg([
            pl.len().alias("n_scenario_sims"),
            pl.col("pass_attempts").mean().round(1).alias("pass_att_mean"),
            pl.col("passing_yards").quantile(0.50).round(1).alias("pass_yds_p50"),
            pl.col("passing_tds").mean().round(2).alias("pass_tds_mean"),
            pl.col("targets").mean().round(1).alias("tgt_mean"),
            pl.col("receptions").mean().round(1).alias("rec_mean"),
            pl.col("receiving_yards").quantile(0.50).round(1).alias("rec_yds_p50"),
            pl.col("carries").mean().round(1).alias("car_mean"),
            pl.col("rushing_yards").quantile(0.50).round(1).alias("rush_yds_p50"),
            pl.col("scrimmage_yards").quantile(0.50).round(1).alias("scrim_yds_p50"),
            ((pl.col("total_tds") >= 1).cast(pl.Float64).mean() * 100.0).round(1).alias("anytime_td_pct"),
        ])
    )

    ord_expr = (
        pl.when(pl.col("scenario_bucket") == ScoreRegime.BLOWOUT_WIN.value).then(0)
        .when(pl.col("scenario_bucket") == ScoreRegime.CLOSE_WIN.value).then(1)
        .when(pl.col("scenario_bucket") == ScoreRegime.TIED.value).then(2)
        .when(pl.col("scenario_bucket") == ScoreRegime.CLOSE_LOSS.value).then(3)
        .otherwise(4)
    )
    return agg.with_columns(ord_expr.alias("_ord")).sort(["team_abbr", "gsis_id", "_ord"]).drop("_ord")
"""


TEST_LAYER3_4_PY = """
from __future__ import annotations

import polars as pl
import pytest

from contracts.bundle import AvailabilityOverride
from contracts.regimes import ALL_REGIMES, ScoreRegime
from models.bundle_builder import build_game_parameter_bundle
from scenarios.aggregator import (
    summarize_matchup_macro,
    summarize_players_by_scenario,
    summarize_players_overall,
)
from simulator.monte_carlo import run_monte_carlo_simulation


def _build_mock_tables() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    schedules = pl.DataFrame({
        "game_id": ["2026_16_BUF_KC"],
        "season": [2026],
        "week": [16],
        "home_team": ["KC"],
        "away_team": ["BUF"],
        "roof": ["outdoors"],
        "wind": [6.0],
        "temp": [45.0],
        "spread_line": [3.5],
        "total_line": [47.5],
    })

    rosters = pl.DataFrame({
        "season": [2026] * 10,
        "week": [15] * 10,
        "team": ["KC", "KC", "KC", "KC", "KC", "BUF", "BUF", "BUF", "BUF", "BUF"],
        "gsis_id": [
            "00-KCQB1", "00-KCRB1", "00-KCRB2", "00-KCWR1", "00-KCTE1",
            "00-BFQB1", "00-BFRB1", "00-BFRB2", "00-BFWR1", "00-BFTE1",
        ],
        "full_name": [
            "KC Quarterback", "KC Lead Back", "KC Backup Back", "KC Alpha WR", "KC Tight End",
            "BUF Quarterback", "BUF Lead Back", "BUF Backup Back", "BUF Alpha WR", "BUF Tight End",
        ],
        "position": ["QB", "RB", "RB", "WR", "TE", "QB", "RB", "RB", "WR", "TE"],
        "status": ["ACT"] * 10,
    })

    rows: list[dict[str, object]] = []
    play_id = 1
    for team, opp, qb, rb1, rb2, wr1, te1 in [
        ("KC", "BUF", "00-KCQB1", "00-KCRB1", "00-KCRB2", "00-KCWR1", "00-KCTE1"),
        ("BUF", "KC", "00-BFQB1", "00-BFRB1", "00-BFRB2", "00-BFWR1", "00-BFTE1"),
    ]:
        for i in range(40):
            is_pass = i < 12
            rows.append({
                "game_id": "2026_15_MOCK",
                "play_id": play_id,
                "drive": 1,
                "season": 2026,
                "week": 15,
                "posteam": team,
                "defteam": opp,
                "play_type": "pass" if is_pass else "run",
                "qb_dropback": 1 if is_pass else 0,
                "sack": 0,
                "qb_scramble": 0,
                "qb_kneel": 0,
                "qb_spike": 0,
                "two_point_attempt": 0,
                "complete_pass": 1 if (is_pass and i % 3 != 0) else 0,
                "yards_gained": 10.0 if is_pass else 4.5,
                "pass_touchdown": 0,
                "rush_touchdown": 0,
                "score_differential": 14,
                "roof": "outdoors",
                "wind": 5.0,
                "yardline_100": 55,
                "game_seconds_remaining": 3600.0 - play_id * 27.0,
                "passer_player_id": qb if is_pass else None,
                "receiver_player_id": (wr1 if i % 2 == 0 else te1) if is_pass else None,
                "rusher_player_id": None if is_pass else (rb1 if i % 4 != 0 else rb2),
            })
            play_id += 1

        for i in range(40):
            is_pass = i < 32
            rows.append({
                "game_id": "2026_14_MOCK",
                "play_id": play_id,
                "drive": 2,
                "season": 2026,
                "week": 14,
                "posteam": team,
                "defteam": opp,
                "play_type": "pass" if is_pass else "run",
                "qb_dropback": 1 if is_pass else 0,
                "sack": 1 if (is_pass and i == 0) else 0,
                "qb_scramble": 0,
                "qb_kneel": 0,
                "qb_spike": 0,
                "two_point_attempt": 0,
                "complete_pass": 1 if (is_pass and i > 8) else 0,
                "yards_gained": 11.5 if is_pass else 4.0,
                "pass_touchdown": 1 if (is_pass and i == 10) else 0,
                "rush_touchdown": 0,
                "score_differential": -14,
                "roof": "outdoors",
                "wind": 5.0,
                "yardline_100": 15 if i == 10 else 60,
                "game_seconds_remaining": 3600.0 - play_id * 22.0,
                "passer_player_id": qb if is_pass else None,
                "receiver_player_id": (wr1 if i % 3 != 0 else te1) if (is_pass and i > 0) else None,
                "rusher_player_id": None if is_pass else rb1,
            })
            play_id += 1

    return pl.DataFrame(rows), schedules, rosters


def test_monte_carlo_and_scenario_slicer_end_to_end() -> None:
    pbp, schedules, rosters = _build_mock_tables()
    bundle = build_game_parameter_bundle(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        game_id="2026_16_BUF_KC",
        as_of_season=2026,
        as_of_week=15,
    )

    sim_out = run_monte_carlo_simulation(bundle, n_sims=1_200, seed=1234)
    macro = summarize_matchup_macro(sim_out, home_team="KC", away_team="BUF")

    assert pytest.approx(sum(macro.home_scenario_probs.values()), abs=1e-4) == 1.0
    assert pytest.approx(sum(macro.away_scenario_probs.values()), abs=1e-4) == 1.0
    assert 30.0 <= (macro.home_mean_pts + macro.away_mean_pts) <= 65.0

    overall = summarize_players_overall(sim_out.ledger)
    by_scen = summarize_players_by_scenario(sim_out.ledger)
    assert not overall.is_empty()
    assert not by_scen.is_empty()

    rb1_scen = {
        str(r["scenario_bucket"]): r
        for r in by_scen.filter(pl.col("gsis_id") == "00-KCRB1").to_dicts()
    }
    if ScoreRegime.BLOWOUT_WIN.value in rb1_scen and ScoreRegime.BLOWOUT_LOSS.value in rb1_scen:
        assert float(rb1_scen[ScoreRegime.BLOWOUT_WIN.value]["car_mean"]) > float(
            rb1_scen[ScoreRegime.BLOWOUT_LOSS.value]["car_mean"]
        )


def test_playoff_quarter_cap_reduces_starter_volume_in_simulation() -> None:
    pbp, schedules, rosters = _build_mock_tables()
    full_bundle = build_game_parameter_bundle(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        game_id="2026_16_BUF_KC",
        as_of_season=2026,
        as_of_week=15,
    )
    rest_bundle = build_game_parameter_bundle(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        game_id="2026_16_BUF_KC",
        as_of_season=2026,
        as_of_week=15,
        overrides={"00-KCRB1": AvailabilityOverride(is_active=True, max_quarter_active=2)},
    )

    sim_full = summarize_players_overall(run_monte_carlo_simulation(full_bundle, n_sims=800, seed=77).ledger)
    sim_rest = summarize_players_overall(run_monte_carlo_simulation(rest_bundle, n_sims=800, seed=77).ledger)

    car_full = float(sim_full.filter(pl.col("gsis_id") == "00-KCRB1").to_dicts()[0]["car_mean"])
    car_rest = float(sim_rest.filter(pl.col("gsis_id") == "00-KCRB1").to_dicts()[0]["car_mean"])
    car_rb2_full = float(sim_full.filter(pl.col("gsis_id") == "00-KCRB2").to_dicts()[0]["car_mean"])
    car_rb2_rest = float(sim_rest.filter(pl.col("gsis_id") == "00-KCRB2").to_dicts()[0]["car_mean"])

    assert car_rest < car_full * 0.70
    assert car_rb2_rest > car_rb2_full * 1.25
    assert len(ALL_REGIMES) == 5
"""


PROYECTAR_PARTIDO_REAL_PY = """
# Archivo: proyectar_partido_real.py
\"\"\"
Motor completo End-to-End (Capa 0 -> Capa 1 -> Capa 2 -> Capa 3 -> Capa 4).
Ejecuta 10,000 simulaciones Monte Carlo con Numba sobre partidos reales NFL 2025-2026
y proyecta rendimientos individuales globales (P10/P50/P90) y condicionados a los 5 escenarios.
\"\"\"
from __future__ import annotations

import sys
from pathlib import Path as _Path

_SRC = str(_Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import argparse
import time
from pathlib import Path
import polars as pl

from contracts.bundle import AvailabilityOverride, GameParameterBundle
from contracts.regimes import ALL_REGIMES, ScoreRegime
from ingestion.canonical_store import sync_canonical_store
from models.bundle_builder import build_game_parameter_bundle
from scenarios.aggregator import (
    summarize_matchup_macro,
    summarize_players_by_scenario,
    summarize_players_overall,
)
from simulator.monte_carlo import run_monte_carlo_simulation

SHORT_SCENARIO_LABELS: dict[ScoreRegime, str] = {
    ScoreRegime.BLOWOUT_WIN: "S1 Gan >=+9",
    ScoreRegime.CLOSE_WIN: "S2 Gan 1..8",
    ScoreRegime.TIED: "S3 Emp/OT",
    ScoreRegime.CLOSE_LOSS: "S4 Per 1..8",
    ScoreRegime.BLOWOUT_LOSS: "S5 Per <=-9",
}


def _select_game(
    schedules: pl.DataFrame,
    game_id: str | None,
    week: int | None,
    list_games: bool,
) -> tuple[str, int, int]:
    max_s = int(schedules.select(pl.col("season").max().alias("m")).to_dicts()[0]["m"])

    if list_games:
        target_w = week
        if target_w is None:
            unp = schedules.filter((pl.col("season") == max_s) & pl.col("result").is_null())
            if not unp.is_empty():
                target_w = int(unp.select(pl.col("week").min().alias("w")).to_dicts()[0]["w"])
            else:
                target_w = int(
                    schedules.filter(pl.col("season") == max_s)
                    .select(pl.col("week").max().alias("w"))
                    .to_dicts()[0]["w"]
                )
        sub = schedules.filter((pl.col("season") == max_s) & (pl.col("week") == target_w)).sort("game_id")
        print(f"\\nPARTIDOS DISPONIBLES EN TEMPORADA {max_s}, SEMANA {target_w}:")
        print("-" * 76)
        for r in sub.to_dicts():
            res = "PENDIENTE" if r.get("result") is None else f"Resultado diff local: {r['result']:+}"
            print(
                f"  {r['game_id']:<16} | {r['away_team']:>3} @ {r['home_team']:<3} | "
                f"Spread Local: {float(r.get('spread_line') or 0.0):+5.1f} | "
                f"Total: {float(r.get('total_line') or 44.0):4.1f} | {res}"
            )
        raise SystemExit(0)

    if game_id is not None:
        sub = schedules.filter(pl.col("game_id") == game_id)
        if sub.is_empty():
            raise SystemExit(f"No existe game_id='{game_id}'. Usa --list-games para ver opciones.")
        row = sub.to_dicts()[0]
    elif week is not None:
        sub = schedules.filter((pl.col("season") == max_s) & (pl.col("week") == week)).sort("game_id")
        if sub.is_empty():
            raise SystemExit(f"No hay partidos para temporada {max_s} semana {week}.")
        row = sub.to_dicts()[0]
    else:
        s_df = schedules.filter((pl.col("season") == max_s) & (pl.col("week") >= 2))
        unplayed = s_df.filter(pl.col("result").is_null()).sort(["week", "game_id"])
        row = (
            unplayed.to_dicts()[0]
            if not unplayed.is_empty()
            else s_df.sort(["week", "game_id"], descending=[True, False]).to_dicts()[0]
        )

    s, w = int(row["season"]), int(row["week"])
    as_of_s, as_of_w = (s, w - 1) if w > 1 else (s - 1, 18)
    return str(row["game_id"]), as_of_s, as_of_w


def _resolve_name_overrides(
    pbp: pl.DataFrame,
    schedules: pl.DataFrame,
    rosters: pl.DataFrame,
    snaps: pl.DataFrame,
    game_id: str,
    as_of_s: int,
    as_of_w: int,
    out_names: list[str],
    half_rest_names: list[str],
) -> dict[str, AvailabilityOverride]:
    if not out_names and not half_rest_names:
        return {}
    base = build_game_parameter_bundle(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        snap_counts=snaps,
        game_id=game_id,
        as_of_season=as_of_s,
        as_of_week=as_of_w,
    )
    all_players = list(base.home.players) + list(base.away.players)
    ov: dict[str, AvailabilityOverride] = {}

    for query in out_names:
        q = query.strip().lower()
        matches = [p for p in all_players if q in p.full_name.lower() or q == p.gsis_id.lower()]
        if not matches:
            raise SystemExit(f"No se encontro jugador '{query}' en las plantillas del partido.")
        for m in matches:
            ov[m.gsis_id] = AvailabilityOverride(is_active=False)
            print(f"  [OVERRIDE BAJA] {m.full_name} ({m.position}) marcado INACTIVO.")

    for query in half_rest_names:
        q = query.strip().lower()
        matches = [p for p in all_players if q in p.full_name.lower() or q == p.gsis_id.lower()]
        if not matches:
            raise SystemExit(f"No se encontro jugador '{query}' en las plantillas del partido.")
        for m in matches:
            ov[m.gsis_id] = AvailabilityOverride(is_active=True, max_quarter_active=2)
            print(f"  [OVERRIDE PLAYOFFS] {m.full_name} ({m.position}) descansa tras Q2 (max_quarter_active=2).")

    return ov


def _print_team_projections(
    team_abbr: str,
    overall: pl.DataFrame,
    by_scen: pl.DataFrame,
    scen_probs: dict[ScoreRegime, float],
) -> None:
    print(f"\\n{'=' * 96}")
    print(f" PROYECCION GLOBAL ({team_abbr}) — PISO (P10) | MEDIANA (P50) | TECHO (P90) | PROB. 1+ TD")
    print(f"{'=' * 96}")

    tm_ov = overall.filter(pl.col("team_abbr") == team_abbr)
    qbs = tm_ov.filter((pl.col("position") == "QB") & (pl.col("pass_att_mean") >= 3.0))
    if not qbs.is_empty():
        print(
            f"{'Quarterback':<22} | {'Att/Comp':>10} | {'PassYds P10 / P50 / P90':>25} | "
            f"{'PassTD':>6} | {'RushYds P50':>11}"
        )
        print("-" * 96)
        for r in qbs.to_dicts():
            ac = f"{float(r['pass_att_mean']):.1f}/{float(r['pass_comp_mean']):.1f}"
            py = f"{float(r['pass_yds_p10']):5.0f} / {float(r['pass_yds_p50']):5.0f} / {float(r['pass_yds_p90']):5.0f}"
            print(
                f"{str(r['full_name'])[:22]:<22} | {ac:>10} | {py:>25} | "
                f"{float(r['pass_tds_mean']):>6.2f} | {float(r['rush_yds_p50']):>10.1f}y"
            )
        print("-" * 96)

    skills = tm_ov.filter(pl.col("position") != "QB").sort("scrim_yds_p50", descending=True).head(8)
    print(
        f"{'Jugador (Skill)':<22} {'Pos':<3} | {'Tgt/Rec':>9} | {'RecYds P10/P50/P90':>20} | "
        f"{'Car':>4} | {'RushYds P10/P50/P90':>20} | {'1+TD':>5}"
    )
    print("-" * 96)
    for r in skills.to_dicts():
        tr = f"{float(r['tgt_mean']):4.1f}/{float(r['rec_mean']):3.1f}"
        ry = f"{float(r['rec_yds_p10']):3.0f}/{float(r['rec_yds_p50']):4.0f}/{float(r['rec_yds_p90']):4.0f}"
        ru = f"{float(r['rush_yds_p10']):3.0f}/{float(r['rush_yds_p50']):4.0f}/{float(r['rush_yds_p90']):4.0f}"
        print(
            f"{str(r['full_name'])[:22]:<22} {str(r['position']):<3} | {tr:>9} | {ry:>20} | "
            f"{float(r['car_mean']):>4.1f} | {ru:>20} | {float(r['anytime_td_pct']):>4.0f}%"
        )

    print(f"\\n MATRIZ CONDICIONAL POR ESCENARIO ({team_abbr}) — MEDIANA DE YARDAS Y VOLUMEN SEGUN GUION")
    hdr_probs = " | ".join(
        f"{SHORT_SCENARIO_LABELS[reg]}({scen_probs[reg]*100:4.1f}%)" for reg in ALL_REGIMES
    )
    print(f"{'Jugador':<20} {'Metrica':<8} | {hdr_probs}")
    print("-" * 124)

    tm_sc = by_scen.filter(pl.col("team_abbr") == team_abbr)
    if not qbs.is_empty():
        qb_row = qbs.to_dicts()[0]
        qid = str(qb_row["gsis_id"])
        qmap = {str(x["scenario_bucket"]): x for x in tm_sc.filter(pl.col("gsis_id") == qid).to_dicts()}
        cells = []
        for reg in ALL_REGIMES:
            d = qmap.get(reg.value)
            cells.append(
                f"{float(d['pass_yds_p50']):5.0f}y ({float(d['pass_att_mean']):4.1f}a)"
                if d
                else f"{'N/A':>17}"
            )
        print(f"{str(qb_row['full_name'])[:20]:<20} {'PassP50':<8} | " + " | ".join(f"{c:>18}" for c in cells))

    for r in skills.head(6).to_dicts():
        pid = str(r["gsis_id"])
        pos = str(r["position"])
        pmap = {str(x["scenario_bucket"]): x for x in tm_sc.filter(pl.col("gsis_id") == pid).to_dicts()}
        cells = []
        is_rusher = pos == "RB" and float(r["car_mean"]) >= float(r["tgt_mean"])
        metric_lbl = "Rush+Rec" if is_rusher else "RecYdsP50"
        for reg in ALL_REGIMES:
            d = pmap.get(reg.value)
            if not d:
                cells.append(f"{'N/A':>18}")
            elif is_rusher:
                cells.append(
                    f"{float(d['scrim_yds_p50']):4.0f}y ({float(d['car_mean']):4.1f}c/{float(d['tgt_mean']):3.1f}t)"
                )
            else:
                cells.append(
                    f"{float(d['rec_yds_p50']):4.0f}y ({float(d['tgt_mean']):4.1f}t/{float(d['rec_mean']):3.1f}r)"
                )
        print(f"{str(r['full_name'])[:20]:<20} {metric_lbl:<8} | " + " | ".join(f"{c:>18}" for c in cells))


def main() -> None:
    parser = argparse.ArgumentParser(description="Proyeccion Monte Carlo NFL por 5 escenarios")
    parser.add_argument("--game-id", type=str, default=None, help="Ej. 2026_16_BUF_KC")
    parser.add_argument("--week", type=int, default=None, help="Semana de la temporada actual (ej. 16)")
    parser.add_argument("--list-games", action="store_true", help="Listar partidos de la semana y salir")
    parser.add_argument("--sims", type=int, default=10_000, help="Simulaciones Monte Carlo (default: 10000)")
    parser.add_argument("--out", action="append", default=[], help="Jugador BAJA por nombre (repetible)")
    parser.add_argument("--rest-after-q2", action="append", default=[], help="Titular descansa al medio tiempo")
    parser.add_argument("--refresh", action="store_true", help="Redescargar datos desde nflverse")
    args = parser.parse_args()

    canonical_dir = Path("data") / "canonical"
    req_files = ["pbp.parquet", "schedules.parquet", "rosters_weekly.parquet", "snap_counts.parquet"]
    if args.refresh or not all((canonical_dir / f).exists() for f in req_files):
        print("[1/4] Sincronizando almacen canonico 2025-2026 desde nflverse...")
        sync_canonical_store(seasons=[2025, 2026], base_data_dir=Path("data"))

    pbp = pl.read_parquet(canonical_dir / "pbp.parquet")
    schedules = pl.read_parquet(canonical_dir / "schedules.parquet")
    rosters = pl.read_parquet(canonical_dir / "rosters_weekly.parquet")
    snaps = pl.read_parquet(canonical_dir / "snap_counts.parquet")

    game_id, as_of_s, as_of_w = _select_game(schedules, args.game_id, args.week, args.list_games)

    max_pbp_w_df = pbp.filter(pl.col("season") == as_of_s)
    if not max_pbp_w_df.is_empty():
        max_avail_w = int(max_pbp_w_df.select(pl.col("week").max().alias("mw")).to_dicts()[0]["mw"])
        as_of_w = min(as_of_w, max_avail_w)

    overrides = _resolve_name_overrides(
        pbp, schedules, rosters, snaps, game_id, as_of_s, as_of_w, args.out, args.rest_after_q2
    )

    print(f"[2/4] Ensamblando GameParameterBundle para {game_id} (corte Point-in-Time: {as_of_s} Sem {as_of_w})...")
    bundle: GameParameterBundle = build_game_parameter_bundle(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        snap_counts=snaps,
        game_id=game_id,
        as_of_season=as_of_s,
        as_of_week=as_of_w,
        overrides=overrides,
    )

    print(f"[3/4] Ejecutando {args.sims:,} simulaciones Monte Carlo con estado en Numba...")
    t0 = time.perf_counter()
    sim_out = run_monte_carlo_simulation(bundle, n_sims=args.sims, seed=2026)
    elapsed = time.perf_counter() - t0

    macro = summarize_matchup_macro(sim_out, home_team=bundle.home.team_abbr, away_team=bundle.away.team_abbr)
    overall = summarize_players_overall(sim_out.ledger)
    by_scen = summarize_players_by_scenario(sim_out.ledger)

    print(f"[4/4] Simulacion completada en {elapsed:.2f}s ({sim_out.ledger.height:,} registros en SimulationLedger)")
    print(f"\\n{'#' * 96}")
    print(
        f" RESUMEN MACRO DEL ENFRENTAMIENTO: {macro.away_team} @ {macro.home_team} "
        f"({macro.n_sims:,} iteraciones | Tiempo Extra: {macro.overtime_prob*100:.1f}%)"
    )
    print(
        f" Marcador Medio Simulado: {macro.away_team} {macro.away_mean_pts:.1f} - "
        f"{macro.home_mean_pts:.1f} {macro.home_team} | "
        f"Prob. Victoria: {macro.away_team} {macro.away_win_prob*100:.1f}% vs "
        f"{macro.home_team} {macro.home_win_prob*100:.1f}%"
    )
    print(f"{'#' * 96}")

    _print_team_projections(bundle.home.team_abbr, overall, by_scen, macro.home_scenario_probs)
    _print_team_projections(bundle.away.team_abbr, overall, by_scen, macro.away_scenario_probs)


if __name__ == "__main__":
    main()
"""


FILES_TO_WRITE: dict[str, str] = {
    "src/models/m1_pace_tactics.py": M1_PACE_TACTICS_PATCHED,
    "src/models/m2_usage_shares.py": M2_USAGE_SHARES_PATCHED,
    "src/simulator/monte_carlo.py": MONTE_CARLO_PY,
    "src/scenarios/aggregator.py": SCENARIO_AGGREGATOR_PY,
    "tests/test_layer3_4_simulator.py": TEST_LAYER3_4_PY,
    "proyectar_partido_real.py": PROYECTAR_PARTIDO_REAL_PY,
}


def main() -> None:
    root = detect_project_root()
    for rel_path, content in FILES_TO_WRITE.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        clean_text = textwrap.dedent(content).lstrip("\n")
        target.write_text(clean_text, encoding="utf-8")
        print(f"  [INSTALADO] {target.relative_to(root)}")

    print(f"\n[EXITO] Fase 1C instalada correctamente en: {root}")


if __name__ == "__main__":
    main()