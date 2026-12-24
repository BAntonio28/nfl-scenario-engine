from __future__ import annotations

from dataclasses import dataclass
import polars as pl

from contracts.bundle import AvailabilityOverride
from contracts.regimes import ScoreRegime, classify_score_diff
from models.common import (
    ensure_pbp_indicators,
    normalize_team_abbr,
    polars_norm_team_expr,
    safe_float,
)
from models.m2_usage_shares import INACTIVE_ROSTER_CODES


@dataclass(frozen=True)
class ActualGameOutcome:
    game_id: str
    season: int
    week: int
    home_team: str
    away_team: str
    home_score: int
    away_score: int
    went_to_ot: bool
    home_scenario_bucket: ScoreRegime
    away_scenario_bucket: ScoreRegime


def _empty_actual_player_df() -> pl.DataFrame:
    return pl.DataFrame({
        "gsis_id": pl.Series([], dtype=pl.String),
        "actual_pass_att": pl.Series([], dtype=pl.Int32),
        "actual_completions": pl.Series([], dtype=pl.Int32),
        "actual_passing_yards": pl.Series([], dtype=pl.Float64),
        "actual_passing_tds": pl.Series([], dtype=pl.Int32),
        "actual_targets": pl.Series([], dtype=pl.Int32),
        "actual_receptions": pl.Series([], dtype=pl.Int32),
        "actual_receiving_yards": pl.Series([], dtype=pl.Float64),
        "actual_receiving_tds": pl.Series([], dtype=pl.Int32),
        "actual_carries": pl.Series([], dtype=pl.Int32),
        "actual_rushing_yards": pl.Series([], dtype=pl.Float64),
        "actual_rushing_tds": pl.Series([], dtype=pl.Int32),
    })


def list_completed_games(
    schedules: pl.DataFrame,
    pbp: pl.DataFrame,
    season: int,
    start_week: int,
    end_week: int,
) -> list[ActualGameOutcome]:
    """Devuelve los partidos finalizados que cuentan con jugadas cargadas en pbp.parquet."""
    if pbp.is_empty():
        return []

    min_s_row = pbp.select(pl.col("season").min().alias("min_s")).to_dicts()[0]
    min_pbp_season = int(min_s_row["min_s"])
    if start_week < 2 and season <= min_pbp_season:
        raise ValueError(
            "Para evaluar Semana 1 se requiere tener la temporada previa en data/canonical/."
        )

    pbp_season = pbp.filter(
        (pl.col("season") == season)
        & (pl.col("week") >= start_week)
        & (pl.col("week") <= end_week)
    )
    if pbp_season.is_empty():
        return []

    pbp_games: set[str] = {str(x) for x in pbp_season["game_id"].drop_nulls().unique().to_list()}
    ot_games: set[str] = set()
    if "qtr" in pbp_season.columns:
        ot_df = pbp_season.filter(pl.col("qtr").cast(pl.Int32, strict=False).fill_null(1) >= 5)
        ot_games = {str(x) for x in ot_df["game_id"].drop_nulls().unique().to_list()}

    sched_sub = (
        schedules
        .filter(
            (pl.col("season") == season)
            & (pl.col("week") >= start_week)
            & (pl.col("week") <= end_week)
        )
        .sort(["week", "game_id"])
    )

    outcomes: list[ActualGameOutcome] = []
    for row in sched_sub.to_dicts():
        gid = str(row.get("game_id") or "")
        if gid not in pbp_games:
            continue

        h_raw = row.get("home_score")
        a_raw = row.get("away_score")
        res_raw = row.get("result")
        if h_raw is None and a_raw is None and res_raw is None:
            continue

        if h_raw is not None and a_raw is not None:
            h_sc = int(round(safe_float(h_raw, 0.0)))
            a_sc = int(round(safe_float(a_raw, 0.0)))
        else:
            diff_val = int(round(safe_float(res_raw, 0.0)))
            h_sc = max(0, 20 + diff_val)
            a_sc = 20

        sched_ot = safe_float(row.get("overtime"), 0.0) >= 1.0
        went_ot = bool(sched_ot or (gid in ot_games) or (h_sc == a_sc))

        h_bucket = ScoreRegime.TIED if went_ot else classify_score_diff(h_sc - a_sc)
        a_bucket = ScoreRegime.TIED if went_ot else classify_score_diff(a_sc - h_sc)

        outcomes.append(
            ActualGameOutcome(
                game_id=gid,
                season=int(row["season"]),
                week=int(row["week"]),
                home_team=normalize_team_abbr(str(row["home_team"])),
                away_team=normalize_team_abbr(str(row["away_team"])),
                home_score=h_sc,
                away_score=a_sc,
                went_to_ot=went_ot,
                home_scenario_bucket=h_bucket,
                away_scenario_bucket=a_bucket,
            )
        )

    return outcomes


def extract_pregame_inactive_overrides(
    rosters_weekly: pl.DataFrame,
    season: int,
    week: int,
    home_team: str,
    away_team: str,
) -> dict[str, AvailabilityOverride]:
    """
    Lee exclusivamente la lista oficial pre-kickoff de inactivos (INA/IR/PUP) de la semana del partido.
    No lee ninguna estadistica, snap ni marcador del partido.
    """
    req = {"season", "week", "team", "gsis_id", "status"}
    if rosters_weekly.is_empty() or not req.issubset(set(rosters_weekly.columns)):
        return {}

    teams = [normalize_team_abbr(home_team), normalize_team_abbr(away_team)]
    sub = (
        rosters_weekly
        .filter((pl.col("season") == season) & (pl.col("week") == week))
        .with_columns(polars_norm_team_expr("team").alias("team_norm"))
        .filter(
            pl.col("team_norm").is_in(teams)
            & pl.col("gsis_id").is_not_null()
            & (pl.col("gsis_id").cast(pl.String).str.len_chars() >= 4)
        )
    )

    overrides: dict[str, AvailabilityOverride] = {}
    for r in sub.to_dicts():
        st = str(r.get("status") or "ACT").strip().upper()
        if st in INACTIVE_ROSTER_CODES:
            overrides[str(r["gsis_id"])] = AvailabilityOverride(is_active=False)
    return overrides


def extract_game_actual_player_stats(
    pbp: pl.DataFrame,
    snap_counts: pl.DataFrame | None,
    outcome: ActualGameOutcome,
) -> tuple[pl.DataFrame, set[str]]:
    """
    Extrae el box-score real observado por gsis_id en un partido finalizado,
    junto con el conjunto de jugadores ofensivos con participacion confirmada (snaps > 0 o >=1 jugada).
    """
    g_raw = pbp.filter(
        (pl.col("game_id") == outcome.game_id)
        & pl.col("play_type").is_in(["pass", "run"])
        & (pl.col("qb_kneel").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) == 0.0)
        & (pl.col("qb_spike").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) == 0.0)
        & (pl.col("two_point_attempt").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) == 0.0)
    )

    if g_raw.is_empty():
        return _empty_actual_player_df(), set()

    g_pbp = ensure_pbp_indicators(g_raw.with_columns(pl.lit(False).alias("is_redzone")))
    cols = set(g_pbp.columns)

    if "passer_player_id" in cols:
        pass_yds_col = (
            pl.col("passing_yards").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(pl.col("clean_rec_yards"))
            if "passing_yards" in cols
            else pl.col("clean_rec_yards")
        )
        pass_df = (
            g_pbp
            .filter(
                (pl.col("ind_dropback") > 0.0)
                & (pl.col("ind_sack") == 0.0)
                & (pl.col("ind_scramble") == 0.0)
                & pl.col("passer_player_id").is_not_null()
                & (pl.col("passer_player_id").cast(pl.String) != "")
            )
            .group_by(pl.col("passer_player_id").cast(pl.String).alias("gsis_id"))
            .agg([
                pl.len().cast(pl.Int32).alias("actual_pass_att"),
                pl.col("ind_complete").sum().cast(pl.Int32).alias("actual_completions"),
                (pl.col("ind_complete") * pass_yds_col).sum().cast(pl.Float64).alias("actual_passing_yards"),
                pl.col("ind_pass_td").sum().cast(pl.Int32).alias("actual_passing_tds"),
            ])
        )
    else:
        pass_df = pl.DataFrame({
            "gsis_id": pl.Series([], dtype=pl.String),
            "actual_pass_att": pl.Series([], dtype=pl.Int32),
            "actual_completions": pl.Series([], dtype=pl.Int32),
            "actual_passing_yards": pl.Series([], dtype=pl.Float64),
            "actual_passing_tds": pl.Series([], dtype=pl.Int32),
        })

    rec_df = (
        g_pbp
        .filter(pl.col("ind_targeted_pass") > 0.0)
        .group_by(pl.col("clean_receiver_id").alias("gsis_id"))
        .agg([
            pl.len().cast(pl.Int32).alias("actual_targets"),
            pl.col("ind_complete").sum().cast(pl.Int32).alias("actual_receptions"),
            (pl.col("ind_complete") * pl.col("clean_rec_yards")).sum().cast(pl.Float64).alias("actual_receiving_yards"),
            (pl.col("ind_complete") * pl.col("ind_pass_td")).sum().cast(pl.Int32).alias("actual_receiving_tds"),
        ])
    )

    rush_df = (
        g_pbp
        .filter(
            (pl.col("play_type") == "run")
            & pl.col("clean_rusher_id").is_not_null()
            & (pl.col("clean_rusher_id") != "")
        )
        .group_by(pl.col("clean_rusher_id").alias("gsis_id"))
        .agg([
            pl.len().cast(pl.Int32).alias("actual_carries"),
            pl.col("clean_rush_yards").sum().cast(pl.Float64).alias("actual_rushing_yards"),
            pl.col("ind_rush_td").sum().cast(pl.Int32).alias("actual_rushing_tds"),
        ])
    )

    all_ids_series = pl.concat(
        [
            pass_df.select("gsis_id"),
            rec_df.select("gsis_id"),
            rush_df.select("gsis_id"),
        ],
        how="vertical",
    ).unique()

    merged = (
        all_ids_series
        .join(pass_df, on="gsis_id", how="left")
        .join(rec_df, on="gsis_id", how="left")
        .join(rush_df, on="gsis_id", how="left")
        .with_columns([
            pl.col("actual_pass_att").fill_null(0),
            pl.col("actual_completions").fill_null(0),
            pl.col("actual_passing_yards").fill_null(0.0),
            pl.col("actual_passing_tds").fill_null(0),
            pl.col("actual_targets").fill_null(0),
            pl.col("actual_receptions").fill_null(0),
            pl.col("actual_receiving_yards").fill_null(0.0),
            pl.col("actual_receiving_tds").fill_null(0),
            pl.col("actual_carries").fill_null(0),
            pl.col("actual_rushing_yards").fill_null(0.0),
            pl.col("actual_rushing_tds").fill_null(0),
        ])
    )

    participants: set[str] = {str(x) for x in merged["gsis_id"].to_list()}

    if snap_counts is not None and not snap_counts.is_empty() and "gsis_id" in snap_counts.columns:
        sc_cols = set(snap_counts.columns)
        if "game_id" in sc_cols:
            sc_g = snap_counts.filter(pl.col("game_id") == outcome.game_id)
        elif {"season", "week"}.issubset(sc_cols):
            sc_g = snap_counts.filter(
                (pl.col("season") == outcome.season) & (pl.col("week") == outcome.week)
            )
            if "team" in sc_cols:
                sc_g = sc_g.with_columns(polars_norm_team_expr("team").alias("_tn")).filter(
                    pl.col("_tn").is_in([outcome.home_team, outcome.away_team])
                )
        else:
            sc_g = pl.DataFrame()

        if not sc_g.is_empty():
            snap_col = "offense_snaps" if "offense_snaps" in sc_g.columns else (
                "offense_pct" if "offense_pct" in sc_g.columns else ""
            )
            if snap_col:
                played_df = sc_g.filter(
                    pl.col("gsis_id").is_not_null()
                    & (pl.col("gsis_id") != "")
                    & (pl.col(snap_col).cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) > 0.0)
                )
                for gid_val in played_df["gsis_id"].to_list():
                    participants.add(str(gid_val))

    return merged, participants
