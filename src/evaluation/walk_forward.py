from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any
import numpy as np
from numpy.typing import NDArray
import polars as pl

from contracts.regimes import ALL_REGIMES, ScoreRegime, classify_score_diff
from evaluation.actuals import (
    extract_game_actual_player_stats,
    extract_pregame_inactive_overrides,
    list_completed_games,
)
from evaluation.metrics import (
    GateVerdict,
    compute_binary_brier,
    compute_binary_logloss,
    compute_empirical_crps,
    compute_multiclass_brier,
    compute_multiclass_logloss,
    compute_skill_score,
    evaluate_validation_gate,
)
from features.point_in_time import PBP_CANONICAL_COLUMNS, build_point_in_time_pbp
from models.bundle_builder import build_game_parameter_bundle
from models.common import ensure_pbp_indicators, safe_float
from models.lgbm_models import ROSTER_SLIM_COLS, SNAP_SLIM_COLS, build_weekly_model_context
from scenarios.aggregator import attach_exclusive_scenario_bucket, summarize_matchup_macro
from simulator.monte_carlo import run_monte_carlo_simulation


@dataclass(frozen=True)
class PositionCalibrationMetrics:
    position_group: str
    metric_name: str
    n_player_games: int
    crps_model: float
    crps_baseline: float
    crps_skill_score: float
    mae_p50_model: float
    mae_p50_baseline: float
    bias_p50: float
    coverage_p10_p90: float
    exceed_p90_rate: float
    td_brier_model: float


@dataclass(frozen=True)
class ScenarioConditionalGain:
    n_qualified_player_games: int
    unconditional_crps: float
    oracle_scenario_crps: float
    crps_gain_yards: float
    unconditional_mae: float
    oracle_scenario_mae: float


@dataclass(frozen=True)
class WalkForwardReport:
    season: int
    start_week: int
    end_week: int
    n_games: int
    n_sims_per_game: int
    apply_pregame_inactives: bool
    winner_accuracy: float
    winner_brier: float
    winner_logloss: float
    scenario_brier_model: float
    scenario_brier_baseline: float
    scenario_brier_skill: float
    scenario_logloss_model: float
    scenario_logloss_baseline: float
    scenario_predicted_freq: dict[str, float]
    scenario_observed_freq: dict[str, float]
    overall_player_crps: float
    overall_baseline_crps: float
    overall_crps_skill: float
    overall_mae_p50: float
    overall_coverage_80: float
    by_position: tuple[PositionCalibrationMetrics, ...]
    conditional_gain: ScenarioConditionalGain

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json_dict(), indent=2), encoding="utf-8")


def load_saved_report_metrics(path: Path) -> tuple[float, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return float(data["overall_player_crps"]), float(data["scenario_brier_model"])


def _compute_historical_scenario_climatology(
    schedules_pit: pl.DataFrame,
) -> list[float]:
    counts: dict[ScoreRegime, float] = {
        ScoreRegime.BLOWOUT_WIN: 4.0,
        ScoreRegime.CLOSE_WIN: 5.0,
        ScoreRegime.TIED: 1.2,
        ScoreRegime.CLOSE_LOSS: 5.0,
        ScoreRegime.BLOWOUT_LOSS: 4.0,
    }
    if not schedules_pit.is_empty() and {"home_score", "away_score"}.issubset(set(schedules_pit.columns)):
        done = schedules_pit.filter(
            pl.col("home_score").is_not_null() & pl.col("away_score").is_not_null()
        )
        for r in done.to_dicts():
            hs = int(round(safe_float(r.get("home_score"), 0.0)))
            as_ = int(round(safe_float(r.get("away_score"), 0.0)))
            ot = safe_float(r.get("overtime"), 0.0) >= 1.0 or (hs == as_)
            if ot:
                counts[ScoreRegime.TIED] += 2.0
            else:
                counts[classify_score_diff(hs - as_)] += 1.0
                counts[classify_score_diff(as_ - hs)] += 1.0
    tot = sum(counts.values())
    return [counts[reg] / tot for reg in ALL_REGIMES]


def _build_naive_player_distributions(
    pbp_pit_ready: pl.DataFrame,
    rosters_pit: pl.DataFrame,
) -> tuple[dict[tuple[str, str], NDArray[np.float64]], dict[tuple[str, str], NDArray[np.float64]]]:
    if pbp_pit_ready.is_empty():
        return {}, {}

    ind = ensure_pbp_indicators(pbp_pit_ready)
    cols = set(ind.columns)

    pos_map: dict[str, str] = {}
    if not rosters_pit.is_empty() and {"gsis_id", "position"}.issubset(set(rosters_pit.columns)):
        for r in rosters_pit.select(["gsis_id", "position"]).drop_nulls().unique(subset=["gsis_id"]).to_dicts():
            p_raw = str(r["position"]).strip().upper()
            pos_map[str(r["gsis_id"])] = "RB" if p_raw in {"HB", "TB", "FB"} else p_raw

    player_hist: dict[tuple[str, str], list[float]] = {}
    pos_pool: dict[tuple[str, str], list[float]] = {}

    if "clean_passer_id" in cols:
        p_yds_col = (
            pl.col("passing_yards").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(pl.col("clean_rec_yards"))
            if "passing_yards" in cols
            else pl.col("clean_rec_yards")
        )
        qb_games = (
            ind
            .filter(
                (pl.col("ind_dropback") > 0.0)
                & (pl.col("ind_sack") == 0.0)
                & (pl.col("ind_scramble") == 0.0)
                & pl.col("clean_passer_id").is_not_null()
                & (pl.col("clean_passer_id") != "")
            )
            .group_by(["game_id", pl.col("clean_passer_id").alias("gsis_id")])
            .agg([
                pl.len().alias("att"),
                (pl.col("ind_complete") * p_yds_col).sum().alias("yds"),
            ])
            .filter(pl.col("att") >= 5)
        )
        for r in qb_games.to_dicts():
            gid = str(r["gsis_id"])
            val = safe_float(r["yds"], 0.0)
            player_hist.setdefault((gid, "passing_yards"), []).append(val)
            pos_pool.setdefault(("QB", "passing_yards"), []).append(val)

    rec_games = (
        ind
        .filter(pl.col("ind_targeted_pass") > 0.0)
        .group_by(["game_id", pl.col("clean_receiver_id").alias("gsis_id")])
        .agg((pl.col("ind_complete") * pl.col("clean_rec_yards")).sum().alias("rec_yds"))
    )
    rush_games = (
        ind
        .filter(
            (pl.col("play_type") == "run")
            & pl.col("clean_rusher_id").is_not_null()
            & (pl.col("clean_rusher_id") != "")
        )
        .group_by(["game_id", pl.col("clean_rusher_id").alias("gsis_id")])
        .agg(pl.col("clean_rush_yards").sum().alias("rush_yds"))
    )

    all_keys = pl.concat(
        [
            rec_games.select(["game_id", "gsis_id"]),
            rush_games.select(["game_id", "gsis_id"]),
        ],
        how="vertical",
    ).unique()

    skill_games = (
        all_keys
        .join(rec_games, on=["game_id", "gsis_id"], how="left")
        .join(rush_games, on=["game_id", "gsis_id"], how="left")
        .with_columns([
            pl.col("rec_yds").fill_null(0.0),
            pl.col("rush_yds").fill_null(0.0),
        ])
    )

    for r in skill_games.to_dicts():
        gid = str(r["gsis_id"])
        rec_y = safe_float(r["rec_yds"], 0.0)
        scrim_y = rec_y + safe_float(r["rush_yds"], 0.0)
        pos = pos_map.get(gid, "WR")
        player_hist.setdefault((gid, "receiving_yards"), []).append(rec_y)
        player_hist.setdefault((gid, "scrimmage_yards"), []).append(scrim_y)
        pos_pool.setdefault((pos, "receiving_yards"), []).append(rec_y)
        pos_pool.setdefault((pos, "scrimmage_yards"), []).append(scrim_y)

    player_arr: dict[tuple[str, str], NDArray[np.float64]] = {
        k: np.array(v, dtype=np.float64) for k, v in player_hist.items()
    }
    rng = np.random.default_rng(2026)
    pos_arr: dict[tuple[str, str], NDArray[np.float64]] = {}
    for k, v in pos_pool.items():
        arr = np.array(v, dtype=np.float64)
        if arr.shape[0] > 400:
            arr = np.asarray(rng.choice(arr, size=400, replace=False), dtype=np.float64)
        pos_arr[k] = arr
    return player_arr, pos_arr


def _get_baseline_ensemble(
    gsis_id: str,
    pos_group: str,
    metric_name: str,
    player_arr: dict[tuple[str, str], NDArray[np.float64]],
    pos_arr: dict[tuple[str, str], NDArray[np.float64]],
) -> NDArray[np.float64]:
    p_hist = player_arr.get((gsis_id, metric_name))
    pool = pos_arr.get((pos_group, metric_name))
    if pool is None or pool.shape[0] == 0:
        fallback = 215.0 if metric_name == "passing_yards" else 35.0
        pool = np.array([fallback * 0.5, fallback, fallback * 1.5], dtype=np.float64)

    if p_hist is None or p_hist.shape[0] == 0:
        return pool
    if p_hist.shape[0] >= 6:
        return p_hist
    weight_rep = max(1, 30 // max(1, int(p_hist.shape[0])))
    tiled_player = np.repeat(p_hist, weight_rep)
    sub_pool = pool[: min(60, int(pool.shape[0]))]
    return np.asarray(np.concatenate([tiled_player, sub_pool]), dtype=np.float64)


def run_walk_forward_backtest(
    pbp: pl.DataFrame,
    schedules: pl.DataFrame,
    rosters_weekly: pl.DataFrame,
    snap_counts: pl.DataFrame | None,
    season: int,
    start_week: int,
    end_week: int,
    n_sims: int = 2_000,
    apply_pregame_inactives: bool = True,
    seed: int = 2026,
) -> WalkForwardReport:
    avail_cols = [c for c in PBP_CANONICAL_COLUMNS if c in pbp.columns]
    pbp_slim = pbp.select(avail_cols) if len(avail_cols) < len(pbp.columns) else pbp

    r_cols = [c for c in ROSTER_SLIM_COLS if c in rosters_weekly.columns]
    rosters_slim = rosters_weekly.select(r_cols) if (not rosters_weekly.is_empty() and r_cols) else rosters_weekly

    snaps_slim: pl.DataFrame | None = None
    if snap_counts is not None and not snap_counts.is_empty():
        s_cols = [c for c in SNAP_SLIM_COLS if c in snap_counts.columns]
        snaps_slim = snap_counts.select(s_cols) if s_cols else snap_counts

    outcomes = list_completed_games(schedules, pbp_slim, season, start_week, end_week)
    if not outcomes:
        raise ValueError(
            f"No hay partidos finalizados con PBP disponible en temporada {season}, semanas {start_week}..{end_week}."
        )

    weeks_present = sorted({g.week for g in outcomes})

    win_hits: list[float] = []
    win_briers: list[float] = []
    win_loglosses: list[float] = []
    scen_briers_mod: list[float] = []
    scen_briers_base: list[float] = []
    scen_ll_mod: list[float] = []
    scen_ll_base: list[float] = []

    pred_scen_sum: dict[ScoreRegime, float] = {r: 0.0 for r in ALL_REGIMES}
    obs_scen_cnt: dict[ScoreRegime, int] = {r: 0 for r in ALL_REGIMES}
    regime_to_idx = {r: idx for idx, r in enumerate(ALL_REGIMES)}

    records: list[dict[str, Any]] = []
    cond_uncond_crps: list[float] = []
    cond_oracle_crps: list[float] = []
    cond_uncond_mae: list[float] = []
    cond_oracle_mae: list[float] = []

    eval_game_ids = [g.game_id for g in outcomes]
    pbp_eval_by_gid: dict[str, pl.DataFrame] = {
        str(k[0]): sub_df
        for k, sub_df in pbp_slim.filter(pl.col("game_id").is_in(eval_game_ids))
        .partition_by(["game_id"], as_dict=True)
        .items()
    }

    for wk in weeks_present:
        t_wk = time.perf_counter()
        as_of_s, as_of_w = (season, wk - 1) if wk > 1 else (season - 1, 18)

        pbp_pit_base = ensure_pbp_indicators(
            build_point_in_time_pbp(pbp_slim, as_of_season=as_of_s, as_of_week=as_of_w)
        )
        sched_pit = schedules.filter(
            (pl.col("season") < as_of_s)
            | ((pl.col("season") == as_of_s) & (pl.col("week") <= as_of_w))
        )
        rosters_pit = rosters_slim.filter(
            (pl.col("season") < as_of_s)
            | ((pl.col("season") == as_of_s) & (pl.col("week") <= as_of_w))
        )
        snaps_pit = (
            snaps_slim.filter(
                (pl.col("season") < as_of_s)
                | ((pl.col("season") == as_of_s) & (pl.col("week") <= as_of_w))
            )
            if snaps_slim is not None and not snaps_slim.is_empty() and {"season", "week"}.issubset(set(snaps_slim.columns))
            else snaps_slim
        )

        weekly_ctx = build_weekly_model_context(
            pbp_pit=pbp_pit_base,
            rosters_pit=rosters_pit,
            as_of_season=as_of_s,
            as_of_week=as_of_w,
            snaps_pit=snaps_pit,
        )

        clim_probs = _compute_historical_scenario_climatology(sched_pit)
        naive_player_arr, naive_pos_arr = _build_naive_player_distributions(weekly_ctx.pbp_ready, rosters_pit)

        week_games = [g for g in outcomes if g.week == wk]
        for g_idx, game in enumerate(week_games):
            overrides = (
                extract_pregame_inactive_overrides(
                    rosters_slim, game.season, game.week, game.home_team, game.away_team
                )
                if apply_pregame_inactives
                else {}
            )

            bundle = build_game_parameter_bundle(
                pbp=weekly_ctx.pbp_ready,
                schedules=schedules,
                rosters_weekly=rosters_slim if apply_pregame_inactives else rosters_pit,
                snap_counts=snaps_pit,
                game_id=game.game_id,
                as_of_season=as_of_s,
                as_of_week=as_of_w,
                overrides=overrides,
                weekly_ctx=weekly_ctx,
                use_pregame_lineup=apply_pregame_inactives,
            )

            sim_out = run_monte_carlo_simulation(
                bundle=bundle,
                n_sims=n_sims,
                seed=seed + wk * 100 + g_idx,
            )
            macro = summarize_matchup_macro(
                sim_out,
                home_team=bundle.home.team_abbr,
                away_team=bundle.away.team_abbr,
            )

            if game.home_score != game.away_score:
                home_won = game.home_score > game.away_score
                denom_no_tie = max(1e-6, macro.home_win_prob + macro.away_win_prob)
                p_home_cond = macro.home_win_prob / denom_no_tie
                pred_home_win = p_home_cond >= 0.5
                win_hits.append(1.0 if (pred_home_win == home_won) else 0.0)
                win_briers.append(compute_binary_brier(p_home_cond, home_won))
                win_loglosses.append(compute_binary_logloss(p_home_cond, home_won))

            for tm_probs, actual_bucket in [
                (macro.home_scenario_probs, game.home_scenario_bucket),
                (macro.away_scenario_probs, game.away_scenario_bucket),
            ]:
                p_vec = [tm_probs[r] for r in ALL_REGIMES]
                act_idx = regime_to_idx[actual_bucket]
                scen_briers_mod.append(compute_multiclass_brier(p_vec, act_idx))
                scen_briers_base.append(compute_multiclass_brier(clim_probs, act_idx))
                scen_ll_mod.append(compute_multiclass_logloss(p_vec, act_idx))
                scen_ll_base.append(compute_multiclass_logloss(clim_probs, act_idx))
                for r in ALL_REGIMES:
                    pred_scen_sum[r] += tm_probs[r]
                obs_scen_cnt[actual_bucket] += 1

            g_pbp_single = pbp_eval_by_gid.get(game.game_id, pbp_slim.head(0))
            actual_df, participants = extract_game_actual_player_stats(g_pbp_single, snaps_slim, game)
            act_map: dict[str, dict[str, Any]] = {
                str(r["gsis_id"]): r for r in actual_df.to_dicts()
            }

            ledger_with_bucket = attach_exclusive_scenario_bucket(sim_out.ledger).with_columns([
                (pl.col("receiving_yards") + pl.col("rushing_yards")).alias("scrimmage_yards"),
                (pl.col("receiving_tds") + pl.col("rushing_tds")).alias("skill_tds"),
            ])
            ledger_by_pid: dict[str, pl.DataFrame] = {
                str(k[0]): sub_df
                for k, sub_df in ledger_with_bucket.partition_by(["gsis_id"], as_dict=True).items()
            }

            for tm_bundle, actual_bucket in [
                (bundle.home, game.home_scenario_bucket),
                (bundle.away, game.away_scenario_bucket),
            ]:
                for p_spec in tm_bundle.players:
                    if not p_spec.override.is_active:
                        continue
                    if participants and (p_spec.gsis_id not in participants):
                        continue

                    p_led = ledger_by_pid.get(p_spec.gsis_id)
                    if p_led is None or p_led.is_empty():
                        continue

                    act_row = act_map.get(p_spec.gsis_id, {})
                    pos_grp = "RB" if p_spec.position in {"RB", "FB"} else p_spec.position

                    if pos_grp == "QB":
                        metric_col = "passing_yards"
                        obs_val = safe_float(act_row.get("actual_passing_yards"), 0.0)
                        att_arr = p_led["pass_attempts"].to_numpy().astype(np.float64)
                        mean_att = float(np.mean(att_arr))
                        act_att = int(act_row.get("actual_pass_att") or 0)
                        if mean_att < 5.0 and act_att < 5:
                            continue
                        ptd_arr = p_led["passing_tds"].to_numpy().astype(np.float64)
                        sim_td_prob = float(np.mean(ptd_arr >= 1.0))
                        obs_any_td = int(act_row.get("actual_passing_tds") or 0) >= 1
                    elif pos_grp == "RB":
                        metric_col = "scrimmage_yards"
                        obs_val = safe_float(act_row.get("actual_receiving_yards"), 0.0) + safe_float(
                            act_row.get("actual_rushing_yards"), 0.0
                        )
                        std_arr = p_led["skill_tds"].to_numpy().astype(np.float64)
                        sim_td_prob = float(np.mean(std_arr >= 1.0))
                        obs_any_td = (
                            int(act_row.get("actual_receiving_tds") or 0)
                            + int(act_row.get("actual_rushing_tds") or 0)
                        ) >= 1
                    else:
                        metric_col = "receiving_yards"
                        obs_val = safe_float(act_row.get("actual_receiving_yards"), 0.0)
                        std_arr = p_led["skill_tds"].to_numpy().astype(np.float64)
                        sim_td_prob = float(np.mean(std_arr >= 1.0))
                        obs_any_td = (
                            int(act_row.get("actual_receiving_tds") or 0)
                            + int(act_row.get("actual_rushing_tds") or 0)
                        ) >= 1

                    samples = p_led[metric_col].to_numpy().astype(np.float64)
                    base_samples = _get_baseline_ensemble(
                        p_spec.gsis_id, pos_grp, metric_col, naive_player_arr, naive_pos_arr
                    )

                    crps_m = compute_empirical_crps(samples, obs_val)
                    crps_b = compute_empirical_crps(base_samples, obs_val)
                    p10 = float(np.quantile(samples, 0.10))
                    p50 = float(np.quantile(samples, 0.50))
                    p90 = float(np.quantile(samples, 0.90))
                    base_p50 = float(np.quantile(base_samples, 0.50))

                    records.append({
                        "pos_group": pos_grp,
                        "metric_name": metric_col,
                        "crps_m": crps_m,
                        "crps_b": crps_b,
                        "mae_m": abs(p50 - obs_val),
                        "mae_b": abs(base_p50 - obs_val),
                        "bias": p50 - obs_val,
                        "in_80": 1.0 if (p10 <= obs_val <= p90) else 0.0,
                        "gt_p90": 1.0 if (obs_val > p90) else 0.0,
                        "td_brier": compute_binary_brier(sim_td_prob, obs_any_td),
                    })

                    scen_arr = p_led["scenario_bucket"].to_numpy()
                    mask_cond = scen_arr == actual_bucket.value
                    if int(np.sum(mask_cond)) >= 25:
                        c_samples = samples[mask_cond]
                        c_p50 = float(np.quantile(c_samples, 0.50))
                        cond_uncond_crps.append(crps_m)
                        cond_oracle_crps.append(compute_empirical_crps(c_samples, obs_val))
                        cond_uncond_mae.append(abs(p50 - obs_val))
                        cond_oracle_mae.append(abs(c_p50 - obs_val))

        if len(outcomes) >= 4:
            lgbm_tag = "LightGBM ON" if weekly_ctx.lgbm_enabled else "Empirical"
            print(
                f"  -> Semana {wk} auditada ({len(week_games)} partidos | {lgbm_tag}) "
                f"en {time.perf_counter() - t_wk:.2f}s"
            )

    if not records:
        raise ValueError("No se pudieron emparejar jugadores activos con estadisticas reales.")

    pos_summaries: list[PositionCalibrationMetrics] = []
    metric_by_pos = {
        "QB": "passing_yards",
        "RB": "scrimmage_yards",
        "WR": "receiving_yards",
        "TE": "receiving_yards",
    }
    for pg in ("QB", "RB", "WR", "TE"):
        sub_recs = [r for r in records if r["pos_group"] == pg]
        if not sub_recs:
            continue
        cm = float(np.mean([float(r["crps_m"]) for r in sub_recs]))
        cb = float(np.mean([float(r["crps_b"]) for r in sub_recs]))
        pos_summaries.append(
            PositionCalibrationMetrics(
                position_group=pg,
                metric_name=metric_by_pos[pg],
                n_player_games=len(sub_recs),
                crps_model=round(cm, 3),
                crps_baseline=round(cb, 3),
                crps_skill_score=round(compute_skill_score(cm, cb), 4),
                mae_p50_model=round(float(np.mean([float(r["mae_m"]) for r in sub_recs])), 3),
                mae_p50_baseline=round(float(np.mean([float(r["mae_b"]) for r in sub_recs])), 3),
                bias_p50=round(float(np.mean([float(r["bias"]) for r in sub_recs])), 3),
                coverage_p10_p90=round(float(np.mean([float(r["in_80"]) for r in sub_recs])) * 100.0, 2),
                exceed_p90_rate=round(float(np.mean([float(r["gt_p90"]) for r in sub_recs])) * 100.0, 2),
                td_brier_model=round(float(np.mean([float(r["td_brier"]) for r in sub_recs])), 4),
            )
        )

    ov_crps_m = float(np.mean([float(r["crps_m"]) for r in records]))
    ov_crps_b = float(np.mean([float(r["crps_b"]) for r in records]))
    sc_brier_m = float(np.mean(scen_briers_mod))
    sc_brier_b = float(np.mean(scen_briers_base))
    n_team_games = float(max(1, 2 * len(outcomes)))

    u_c = float(np.mean(cond_uncond_crps)) if cond_uncond_crps else ov_crps_m
    o_c = float(np.mean(cond_oracle_crps)) if cond_oracle_crps else ov_crps_m
    u_m = float(np.mean(cond_uncond_mae)) if cond_uncond_mae else 0.0
    o_m = float(np.mean(cond_oracle_mae)) if cond_oracle_mae else 0.0

    return WalkForwardReport(
        season=season,
        start_week=start_week,
        end_week=end_week,
        n_games=len(outcomes),
        n_sims_per_game=n_sims,
        apply_pregame_inactives=apply_pregame_inactives,
        winner_accuracy=round(float(np.mean(win_hits)) * 100.0, 2) if win_hits else 0.0,
        winner_brier=round(float(np.mean(win_briers)), 4) if win_briers else 0.25,
        winner_logloss=round(float(np.mean(win_loglosses)), 4) if win_loglosses else 0.693,
        scenario_brier_model=round(sc_brier_m, 4),
        scenario_brier_baseline=round(sc_brier_b, 4),
        scenario_brier_skill=round(compute_skill_score(sc_brier_m, sc_brier_b), 4),
        scenario_logloss_model=round(float(np.mean(scen_ll_mod)), 4),
        scenario_logloss_baseline=round(float(np.mean(scen_ll_base)), 4),
        scenario_predicted_freq={
            r.value: round((pred_scen_sum[r] / n_team_games) * 100.0, 2) for r in ALL_REGIMES
        },
        scenario_observed_freq={
            r.value: round((float(obs_scen_cnt[r]) / n_team_games) * 100.0, 2) for r in ALL_REGIMES
        },
        overall_player_crps=round(ov_crps_m, 3),
        overall_baseline_crps=round(ov_crps_b, 3),
        overall_crps_skill=round(compute_skill_score(ov_crps_m, ov_crps_b), 4),
        overall_mae_p50=round(float(np.mean([float(r["mae_m"]) for r in records])), 3),
        overall_coverage_80=round(float(np.mean([float(r["in_80"]) for r in records])) * 100.0, 2),
        by_position=tuple(pos_summaries),
        conditional_gain=ScenarioConditionalGain(
            n_qualified_player_games=len(cond_uncond_crps),
            unconditional_crps=round(u_c, 3),
            oracle_scenario_crps=round(o_c, 3),
            crps_gain_yards=round(u_c - o_c, 3),
            unconditional_mae=round(u_m, 3),
            oracle_scenario_mae=round(o_m, 3),
        ),
    )


def check_report_against_saved_baseline(
    report: WalkForwardReport,
    baseline_json_path: Path,
    crps_tolerance: float = 0.05,
    brier_tolerance: float = 0.003,
) -> GateVerdict:
    ref_crps, ref_brier = load_saved_report_metrics(baseline_json_path)
    return evaluate_validation_gate(
        candidate_crps=report.overall_player_crps,
        reference_crps=ref_crps,
        candidate_scenario_brier=report.scenario_brier_model,
        reference_scenario_brier=ref_brier,
        crps_tolerance=crps_tolerance,
        brier_tolerance=brier_tolerance,
    )
