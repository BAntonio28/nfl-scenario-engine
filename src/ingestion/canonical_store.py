from __future__ import annotations

import gc
import os
import shutil
from pathlib import Path
import polars as pl

from features.point_in_time import PBP_CANONICAL_COLUMNS

EXTRA_ANALYTICS_PBP_COLS: tuple[str, ...] = (
    "epa",
    "interception",
    "fumble_lost",
    "first_down",
    "qb_hit",
    "shotgun",
    "no_huddle",
    "pass_location",
    "run_location",
    "run_gap",
)


def sync_canonical_store(
    seasons: list[int],
    base_data_dir: Path = Path("data"),
    force_clear_cache: bool = True,
) -> dict[str, Path]:
    """
    Sincroniza tablas canonicas desde nflverse conservando columnas tacticas ligeras
    y podando las ~320 columnas sobrantes en RAM para Streamlit Community Cloud y PC local.
    """
    cache_dir = base_data_dir / "raw_cache"
    canonical_dir = base_data_dir / "canonical"
    cache_dir.mkdir(parents=True, exist_ok=True)
    canonical_dir.mkdir(parents=True, exist_ok=True)

    os.environ["NFLREADPY_CACHE"] = "filesystem"
    os.environ["NFLREADPY_CACHE_DIR"] = str(cache_dir.resolve())

    import nflreadpy as nfl

    if force_clear_cache:
        try:
            nfl.clear_cache()
        except Exception:
            pass

    paths: dict[str, Path] = {
        "pbp": canonical_dir / "pbp.parquet",
        "schedules": canonical_dir / "schedules.parquet",
        "rosters_weekly": canonical_dir / "rosters_weekly.parquet",
        "snap_counts": canonical_dir / "snap_counts.parquet",
        "players": canonical_dir / "players.parquet",
    }

    wanted_pbp = list(PBP_CANONICAL_COLUMNS) + [
        c for c in EXTRA_ANALYTICS_PBP_COLS if c not in PBP_CANONICAL_COLUMNS
    ]
    pbp_full = nfl.load_pbp(seasons=seasons)
    keep_pbp = [c for c in wanted_pbp if c in pbp_full.columns]
    pbp_full.select(keep_pbp).write_parquet(paths["pbp"])
    del pbp_full
    gc.collect()

    schedules = nfl.load_schedules(seasons=seasons)
    schedules.write_parquet(paths["schedules"])
    del schedules
    gc.collect()

    rosters_weekly = nfl.load_rosters_weekly(seasons=seasons)
    rosters_weekly.write_parquet(paths["rosters_weekly"])
    del rosters_weekly
    gc.collect()

    players = nfl.load_players()
    players.write_parquet(paths["players"])
    pfr_bridge = (
        players
        .select(["gsis_id", "pfr_id"])
        .filter(
            pl.col("gsis_id").is_not_null()
            & (pl.col("gsis_id") != "")
            & pl.col("pfr_id").is_not_null()
            & (pl.col("pfr_id") != "")
        )
        .unique(subset=["pfr_id"], keep="first")
    )
    del players
    gc.collect()

    snap_counts_raw = nfl.load_snap_counts(seasons=seasons)
    snap_counts = snap_counts_raw.join(
        pfr_bridge,
        left_on="pfr_player_id",
        right_on="pfr_id",
        how="left",
    )
    snap_counts.write_parquet(paths["snap_counts"])
    del snap_counts_raw, snap_counts, pfr_bridge
    gc.collect()

    try:
        teams = nfl.load_teams()
        teams_path = canonical_dir / "teams.parquet"
        teams.write_parquet(teams_path)
        paths["teams"] = teams_path
        del teams
    except Exception:
        pass

    try:
        injuries = nfl.load_injuries(seasons=seasons)
        inj_path = canonical_dir / "injuries.parquet"
        injuries.write_parquet(inj_path)
        paths["injuries"] = inj_path
        del injuries
    except Exception:
        pass

    try:
        if cache_dir.exists():
            shutil.rmtree(cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass

    gc.collect()
    return paths
