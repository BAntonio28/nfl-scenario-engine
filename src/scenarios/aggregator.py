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
            pl.col("scrimmage_yards").quantile(0.10).round(1).alias("scrim_yds_p10"),
            pl.col("scrimmage_yards").quantile(0.50).round(1).alias("scrim_yds_p50"),
            pl.col("scrimmage_yards").quantile(0.90).round(1).alias("scrim_yds_p90"),
            ((pl.col("total_tds") >= 1).cast(pl.Float64).mean() * 100.0).round(1).alias("anytime_td_pct"),
        ])
        .sort(["team_abbr", "scrim_yds_p50", "pass_yds_p50", "gsis_id"], descending=[False, True, True, False])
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
