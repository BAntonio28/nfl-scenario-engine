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
from models.lgbm_models import ROSTER_SLIM_COLS, WeeklyModelContext
from models.m4_defense_context import DefensiveContextModifiers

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
    "QB": 0.0002,
}

BASE_CARRY_ROLE_FLOOR: dict[str, float] = {
    "RB": 0.045,
    "QB": 0.012,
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


def _compute_qb_starter_scores(
    tm_pbp: pl.DataFrame,
    rw_pit: pl.DataFrame,
    as_of_season: int,
) -> dict[str, float]:
    if tm_pbp.is_empty() or "clean_passer_id" not in tm_pbp.columns:
        return {}

    curr_pbp = tm_pbp.filter(pl.col("season") == as_of_season)
    if curr_pbp.is_empty():
        curr_pbp = tm_pbp

    team_weeks = sorted(int(w) for w in curr_pbp["week"].drop_nulls().unique().to_list())
    if not team_weeks:
        return {}
    last_wk = team_weeks[-1]
    prev_wk = team_weeks[-2] if len(team_weeks) >= 2 else -1

    qb_wk_rows = (
        curr_pbp
        .filter(pl.col("clean_passer_id").is_not_null() & (pl.col("clean_passer_id") != ""))
        .group_by(["week", "clean_passer_id"])
        .agg(pl.col("ind_dropback").sum().alias("db"))
        .to_dicts()
    )

    db_by_qb_wk: dict[tuple[str, int], float] = {}
    starts_count: dict[str, int] = {}
    starts_db_sum: dict[str, float] = {}
    all_qbs: set[str] = set()

    for r in qb_wk_rows:
        qid = str(r["clean_passer_id"])
        wk = int(r["week"])
        db = safe_float(r["db"])
        all_qbs.add(qid)
        db_by_qb_wk[(qid, wk)] = db
        if db >= 14.0:
            starts_count[qid] = starts_count.get(qid, 0) + 1
            starts_db_sum[qid] = starts_db_sum.get(qid, 0.0) + db

    active_in_last_wk: set[str] = set()
    if not rw_pit.is_empty() and {"season", "week", "gsis_id", "status"}.issubset(set(rw_pit.columns)):
        rw_last = rw_pit.filter((pl.col("season") == as_of_season) & (pl.col("week") == last_wk))
        for r in rw_last.to_dicts():
            st = str(r.get("status") or "ACT").strip().upper()
            if st not in INACTIVE_ROSTER_CODES:
                active_in_last_wk.add(str(r["gsis_id"]))

    scores: dict[str, float] = {}
    for qid in all_qbs:
        last_db = db_by_qb_wk.get((qid, last_wk), 0.0)
        prev_db = db_by_qb_wk.get((qid, prev_wk), 0.0) if prev_wk > 0 else 0.0
        n_starts = starts_count.get(qid, 0)
        avg_db_per_start = (starts_db_sum.get(qid, 0.0) / float(n_starts)) if n_starts > 0 else 0.0

        was_healthy_backup_last_wk = (qid in active_in_last_wk) and (last_db < 6.0)
        if was_healthy_backup_last_wk:
            scores[qid] = 15.0 * last_db + 8.0 * prev_db + 2.0 * float(n_starts)
        elif last_db >= 14.0:
            scores[qid] = 100.0 * last_db + 35.0 * prev_db + 22.0 * float(n_starts) + 15.0 * avg_db_per_start
        else:
            if n_starts >= 3 and avg_db_per_start >= 18.0:
                scores[qid] = 115.0 * avg_db_per_start + 30.0 * float(n_starts)
            else:
                scores[qid] = 20.0 * prev_db + 10.0 * avg_db_per_start + 5.0 * float(n_starts)

    return scores


def _discover_skill_roster(
    tm_pbp: pl.DataFrame,
    rw_team_pit: pl.DataFrame,
    sc_team_pit: pl.DataFrame | None,
    as_of_season: int,
    overrides: dict[str, AvailabilityOverride],
    pregame_team_roster: pl.DataFrame | None,
    announced_qb_id: str | None,
) -> list[dict[str, Any]]:
    snap_map: dict[str, float] = {}
    recent2_snap_map: dict[str, float] = {}

    if sc_team_pit is not None and not sc_team_pit.is_empty() and "gsis_id" in sc_team_pit.columns:
        if {"season", "week", "offense_pct"}.issubset(set(sc_team_pit.columns)):
            sc_valid = sc_team_pit.filter(pl.col("gsis_id").is_not_null() & (pl.col("gsis_id") != ""))
            if not sc_valid.is_empty():
                sc_sorted = sc_valid.sort(["season", "week"], descending=[True, True])
                sc_agg = sc_sorted.group_by("gsis_id").agg([
                    pl.col("offense_pct").cast(pl.Float64, strict=False).head(4).mean().alias("avg4"),
                    pl.col("offense_pct").cast(pl.Float64, strict=False).head(2).mean().alias("avg2"),
                ])
                for r in sc_agg.to_dicts():
                    gid = str(r["gsis_id"])
                    s4 = safe_float(r["avg4"], 0.15)
                    s2 = safe_float(r["avg2"], 0.0)
                    norm4 = max(0.0, min(1.0, s4 / 100.0 if s4 > 1.0 else s4))
                    norm2 = max(0.0, min(1.0, s2 / 100.0 if s2 > 1.0 else s2))
                    snap_map[gid] = 0.60 * norm2 + 0.40 * norm4 if norm2 > 0.0 else norm4
                    recent2_snap_map[gid] = norm2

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

        if "clean_passer_id" in tm_pbp.columns:
            qb_sub = (
                tm_pbp
                .filter(pl.col("clean_passer_id").is_not_null() & (pl.col("clean_passer_id") != ""))
                .group_by("clean_passer_id")
                .agg((pl.col("recency_weight") * pl.col("ind_dropback")).sum().alias("w_db"))
            )
            for r in qb_sub.to_dicts():
                pid = str(r["clean_passer_id"])
                opp_score[pid] = opp_score.get(pid, 0.0) + safe_float(r["w_db"])

    qb_hierarchy_scores = _compute_qb_starter_scores(tm_pbp, rw_team_pit, as_of_season)

    roster_source = pl.DataFrame()
    if pregame_team_roster is not None and not pregame_team_roster.is_empty():
        roster_source = pregame_team_roster.unique(subset=["gsis_id"], keep="first")
    elif not rw_team_pit.is_empty():
        latest_pair = (
            rw_team_pit.select(["season", "week"])
            .sort(["season", "week"], descending=[True, True])
            .head(1)
            .to_dicts()[0]
        )
        roster_source = (
            rw_team_pit
            .filter(
                (pl.col("season") == int(latest_pair["season"]))
                & (pl.col("week") == int(latest_pair["week"]))
            )
            .unique(subset=["gsis_id"], keep="first")
        )

    candidates: list[dict[str, Any]] = []
    if not roster_source.is_empty():
        has_depth = "depth_chart_position" in roster_source.columns
        for r in roster_source.to_dicts():
            gid = str(r["gsis_id"])
            if len(gid) < 4:
                continue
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
            if pos == "QB":
                announced_bonus = 50_000.0 if (announced_qb_id is not None and gid == announced_qb_id) else 0.0
                depth_bonus = 0.0
                if has_depth and str(r.get("depth_chart_position") or "").strip() in {"1", "QB1"}:
                    depth_bonus = 120.0
                r_score = (
                    announced_bonus
                    + qb_hierarchy_scores.get(gid, 0.0)
                    + depth_bonus
                    + 0.25 * opp_score.get(gid, 0.0)
                )
            else:
                r_score = (
                    opp_score.get(gid, 0.0)
                    + 16.0 * recent2_snap_map.get(gid, 0.0)
                    + 5.0 * snap_map.get(gid, 0.05)
                )

            candidates.append({
                "gsis_id": gid,
                "full_name": fname,
                "position": pos,
                "override": ov if ov is not None else AvailabilityOverride(is_active=active_flag),
                "snap_fraction": snap_map.get(gid, 0.15),
                "rank_score": r_score,
            })

    if not candidates and not tm_pbp.is_empty():
        seen_ids: dict[str, tuple[str, str]] = {}
        for id_c, name_c, default_pos in [
            ("clean_passer_id", "passer_player_name", "QB"),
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
            announced_bonus = 50_000.0 if (announced_qb_id is not None and gid == announced_qb_id) else 0.0
            candidates.append({
                "gsis_id": gid,
                "full_name": fname,
                "position": pos,
                "override": ov,
                "snap_fraction": snap_map.get(gid, 0.25),
                "rank_score": announced_bonus + qb_hierarchy_scores.get(gid, 0.0) + opp_score.get(gid, 1.0),
            })

    selected: list[dict[str, Any]] = []
    for pos in ("QB", "RB", "WR", "TE", "FB"):
        group = [c for c in candidates if str(c["position"]) == pos]
        group_sorted = sorted(group, key=lambda x: float(x["rank_score"]), reverse=True)
        quota = POSITION_QUOTAS.get(pos, 2)
        active_kept = 0
        for item in group_sorted:
            gid = str(item["gsis_id"])
            is_act = bool(item["override"].is_active)
            if gid in overrides or (is_act and active_kept < quota):
                item["depth_rank_in_pos"] = active_kept if is_act else 99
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
    dirichlet_prior_strength: float = 20.0,
    weekly_ctx: WeeklyModelContext | None = None,
    pregame_team_roster: pl.DataFrame | None = None,
    announced_qb_id: str | None = None,
    def_mods: DefensiveContextModifiers | None = None,
) -> list[RosterPlayerUsage]:
    team = normalize_team_abbr(team_abbr)
    ov_map = overrides or {}

    if weekly_ctx is not None and weekly_ctx.pbp_by_off_team:
        tm_df = weekly_ctx.pbp_by_off_team.get(team, pl.DataFrame())
    else:
        tm_df = ensure_pbp_indicators(pbp_pit).filter(pl.col("posteam_norm") == team)

    if weekly_ctx is not None and weekly_ctx.rosters_by_team:
        rw_team_pit = weekly_ctx.rosters_by_team.get(team, pl.DataFrame())
    elif not rosters_weekly.is_empty() and {"season", "week", "team", "gsis_id", "position"}.issubset(
        set(rosters_weekly.columns)
    ):
        r_cols = [c for c in ROSTER_SLIM_COLS if c in rosters_weekly.columns]
        rw_team_pit = (
            rosters_weekly
            .select(r_cols)
            .filter(
                (pl.col("season") < as_of_season)
                | ((pl.col("season") == as_of_season) & (pl.col("week") <= as_of_week))
            )
            .with_columns(polars_norm_team_expr("team").alias("team_norm"))
            .filter((pl.col("team_norm") == team) & pl.col("gsis_id").is_not_null())
        )
    else:
        rw_team_pit = pl.DataFrame()

    if weekly_ctx is not None and weekly_ctx.snaps_by_team:
        sc_team_pit: pl.DataFrame | None = weekly_ctx.snaps_by_team.get(team, pl.DataFrame())
    elif snap_counts is not None and not snap_counts.is_empty() and {"season", "week", "team"}.issubset(
        set(snap_counts.columns)
    ):
        sc_team_pit = (
            snap_counts
            .filter(
                (pl.col("season") < as_of_season)
                | ((pl.col("season") == as_of_season) & (pl.col("week") <= as_of_week))
            )
            .with_columns(polars_norm_team_expr("team").alias("team_norm"))
            .filter(pl.col("team_norm") == team)
        )
    else:
        sc_team_pit = snap_counts

    roster_items = _discover_skill_roster(
        tm_pbp=tm_df,
        rw_team_pit=rw_team_pit,
        sc_team_pit=sc_team_pit,
        as_of_season=as_of_season,
        overrides=ov_map,
        pregame_team_roster=pregame_team_roster,
        announced_qb_id=announced_qb_id,
    )
    if not roster_items:
        raise ValueError(f"No se encontraron jugadores ofensivos elegibles para {team}.")

    players_by_id = {str(item["gsis_id"]): item for item in roster_items}
    tracked_ids = list(players_by_id.keys())

    tgt_all: dict[str, float] = {gid: 0.0 for gid in tracked_ids}
    car_all: dict[str, float] = {gid: 0.0 for gid in tracked_ids}
    tgt_reg: dict[ScoreRegime, dict[str, float]] = {r: {gid: 0.0 for gid in tracked_ids} for r in ALL_REGIMES}
    car_reg: dict[ScoreRegime, dict[str, float]] = {r: {gid: 0.0 for gid in tracked_ids} for r in ALL_REGIMES}

    rec3_tgt: dict[str, float] = {gid: 0.0 for gid in tracked_ids}
    rec3_car: dict[str, float] = {gid: 0.0 for gid in tracked_ids}
    has_rec3_window = False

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

        curr_tm = tm_df.filter(pl.col("season") == as_of_season)
        if not curr_tm.is_empty():
            last3_wks = sorted(
                [int(x) for x in curr_tm["week"].drop_nulls().unique().to_list()],
                reverse=True,
            )[:3]
            if len(last3_wks) >= 2:
                has_rec3_window = True
                rec_sub = curr_tm.filter(pl.col("week").is_in(last3_wks))
                for r in (
                    rec_sub.filter((pl.col("ind_targeted_pass") > 0.0) & pl.col("clean_receiver_id").is_in(tracked_ids))
                    .group_by("clean_receiver_id")
                    .agg(pl.len().alias("cnt"))
                    .to_dicts()
                ):
                    rec3_tgt[str(r["clean_receiver_id"])] = safe_float(r["cnt"])
                for r in (
                    rec_sub.filter((pl.col("ind_designed_carry") > 0.0) & pl.col("clean_rusher_id").is_in(tracked_ids))
                    .group_by("clean_rusher_id")
                    .agg(pl.len().alias("cnt"))
                    .to_dicts()
                ):
                    rec3_car[str(r["clean_rusher_id"])] = safe_float(r["cnt"])

    raw_base_tgt: dict[str, float] = {}
    raw_base_car: dict[str, float] = {}
    for gid, meta in players_by_id.items():
        pos = str(meta["position"])
        snap_f = max(0.05, float(meta["snap_fraction"]))
        if pos == "QB" and int(meta.get("depth_rank_in_pos", 0)) >= 1:
            raw_base_tgt[gid] = 0.0001
            raw_base_car[gid] = 0.0010
        else:
            raw_base_tgt[gid] = tgt_all[gid] + 6.0 * BASE_TARGET_ROLE_FLOOR.get(pos, 0.005) * (0.5 + snap_f)
            raw_base_car[gid] = car_all[gid] + 6.0 * BASE_CARRY_ROLE_FLOOR.get(pos, 0.002) * (0.5 + snap_f)

    long_tgt_share = normalize_simplex(raw_base_tgt)
    long_car_share = normalize_simplex(raw_base_car)

    if has_rec3_window and sum(rec3_tgt.values()) >= 20.0:
        rec_t_props = {
            gid: (
                0.0001
                if (str(players_by_id[gid]["position"]) == "QB" and int(players_by_id[gid].get("depth_rank_in_pos", 0)) >= 1)
                else rec3_tgt[gid] + 18.0 * long_tgt_share[gid]
            )
            for gid in tracked_ids
        }
        short_tgt_share = normalize_simplex(rec_t_props)
        base_tgt_share = normalize_simplex({
            gid: (
                min(0.56, max(0.18, 0.18 + 0.95 * max(0.0, abs(short_tgt_share[gid] - long_tgt_share[gid]) / max(0.05, long_tgt_share[gid]) - 0.22)))
                * short_tgt_share[gid]
                + (1.0 - min(0.56, max(0.18, 0.18 + 0.95 * max(0.0, abs(short_tgt_share[gid] - long_tgt_share[gid]) / max(0.05, long_tgt_share[gid]) - 0.22))))
                * long_tgt_share[gid]
            )
            for gid in tracked_ids
        })
    else:
        base_tgt_share = long_tgt_share

    if has_rec3_window and sum(rec3_car.values()) >= 18.0:
        rec_c_props = {
            gid: (
                0.0010
                if (str(players_by_id[gid]["position"]) == "QB" and int(players_by_id[gid].get("depth_rank_in_pos", 0)) >= 1)
                else rec3_car[gid] + 16.0 * long_car_share[gid]
            )
            for gid in tracked_ids
        }
        short_car_share = normalize_simplex(rec_c_props)
        base_car_share = normalize_simplex({
            gid: (
                min(0.56, max(0.20, 0.20 + 0.95 * max(0.0, abs(short_car_share[gid] - long_car_share[gid]) / max(0.05, long_car_share[gid]) - 0.22)))
                * short_car_share[gid]
                + (1.0 - min(0.56, max(0.20, 0.20 + 0.95 * max(0.0, abs(short_car_share[gid] - long_car_share[gid]) / max(0.05, long_car_share[gid]) - 0.22))))
                * long_car_share[gid]
            )
            for gid in tracked_ids
        })
    else:
        base_car_share = long_car_share

    final_tgt_by_reg: dict[ScoreRegime, dict[str, float]] = {}
    final_car_by_reg: dict[ScoreRegime, dict[str, float]] = {}

    for regime in ALL_REGIMES:
        reg_tgt_props: dict[str, float] = {}
        reg_car_props: dict[str, float] = {}
        for gid, meta in players_by_id.items():
            pos = str(meta["position"])
            if pos == "QB" and int(meta.get("depth_rank_in_pos", 0)) >= 1:
                reg_tgt_props[gid] = 0.0001
                reg_car_props[gid] = 0.0010
                continue
            t_tilt = POS_TARGET_REGIME_TILT.get(pos, {}).get(regime, 1.0)
            c_tilt = POS_CARRY_REGIME_TILT.get(pos, {}).get(regime, 1.0)

            pos_bucket = "RB" if pos in {"RB", "FB"} else pos
            funnel_mult = 1.0
            if def_mods is not None:
                funnel_mult = float(def_mods.def_pos_target_mult.get(pos_bucket, 1.0)) ** 0.55

            role_t_mult = max(0.35, min(2.60, base_tgt_share[gid] / max(1e-4, long_tgt_share[gid])))
            role_c_mult = max(0.35, min(2.60, base_car_share[gid] / max(1e-4, long_car_share[gid])))
            reg_tgt_props[gid] = (
                tgt_reg[regime][gid] * role_t_mult + dirichlet_prior_strength * (base_tgt_share[gid] * t_tilt)
            ) * funnel_mult
            reg_car_props[gid] = (
                car_reg[regime][gid] * role_c_mult + dirichlet_prior_strength * (base_car_share[gid] * c_tilt)
            )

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
