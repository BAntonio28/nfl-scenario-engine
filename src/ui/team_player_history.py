from __future__ import annotations

from typing import Any
import polars as pl

from models.common import normalize_team_abbr, polars_norm_team_expr, safe_float
from ui.visual_assets import DEFAULT_NFL_TEAMS


def _filter_clean_scrimmage_pbp(
    pbp: pl.DataFrame,
    season: int,
    as_of_week: int,
) -> pl.DataFrame:
    if pbp.is_empty():
        return pbp
    cols = set(pbp.columns)
    kneel_e = (
        pl.col("qb_kneel").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) == 0.0
        if "qb_kneel" in cols
        else pl.lit(True)
    )
    spike_e = (
        pl.col("qb_spike").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) == 0.0
        if "qb_spike" in cols
        else pl.lit(True)
    )
    twopt_e = (
        pl.col("two_point_attempt").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) == 0.0
        if "two_point_attempt" in cols
        else pl.lit(True)
    )
    return (
        pbp
        .filter(
            (pl.col("season") == season)
            & (pl.col("week") <= as_of_week)
            & pl.col("play_type").is_in(["pass", "run"])
            & pl.col("posteam").is_not_null()
            & kneel_e
            & spike_e
            & twopt_e
        )
        .with_columns([
            polars_norm_team_expr("posteam").alias("posteam_norm"),
            polars_norm_team_expr("defteam").alias("defteam_norm") if "defteam" in cols else pl.lit("").alias("defteam_norm"),
        ])
    )


def extract_player_last_n_games(
    pbp: pl.DataFrame,
    schedules: pl.DataFrame,
    snaps: pl.DataFrame | None,
    gsis_id: str,
    team_abbr: str,
    season: int,
    as_of_week: int,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """
    Devuelve la bitacora cronologica de los ultimos `limit` juegos disputados por el jugador
    en `season` con corte estricto Point-in-Time (`week <= as_of_week`).
    """
    if as_of_week < 1 or not gsis_id:
        return []

    clean_pbp = _filter_clean_scrimmage_pbp(pbp, season=season, as_of_week=as_of_week)
    cols = set(clean_pbp.columns)

    sack_num = (
        pl.col("sack").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
        if "sack" in cols
        else pl.lit(0.0)
    )
    scr_num = (
        pl.col("qb_scramble").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
        if "qb_scramble" in cols
        else pl.lit(0.0)
    )
    comp_num = (
        pl.col("complete_pass").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
        if "complete_pass" in cols
        else pl.lit(0.0)
    )
    yg_num = (
        pl.col("yards_gained").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
        if "yards_gained" in cols
        else pl.lit(0.0)
    )
    py_num = (
        pl.col("passing_yards").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(yg_num)
        if "passing_yards" in cols
        else yg_num
    )
    recy_num = (
        pl.col("receiving_yards").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(yg_num)
        if "receiving_yards" in cols
        else yg_num
    )
    rushy_num = (
        pl.col("rushing_yards").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(yg_num)
        if "rushing_yards" in cols
        else yg_num
    )
    ptd_num = (
        pl.col("pass_touchdown").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
        if "pass_touchdown" in cols
        else pl.lit(0.0)
    )
    rtd_num = (
        pl.col("rush_touchdown").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
        if "rush_touchdown" in cols
        else pl.lit(0.0)
    )
    int_num = (
        pl.col("interception").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
        if "interception" in cols
        else pl.lit(0.0)
    )

    stats_by_game: dict[str, dict[str, Any]] = {}

    def _ensure_slot(gid_str: str, wk_int: int, tm_str: str) -> dict[str, Any]:
        if gid_str not in stats_by_game:
            stats_by_game[gid_str] = {
                "game_id": gid_str,
                "week": wk_int,
                "team_abbr": tm_str,
                "snap_pct": None,
                "pass_attempts": 0,
                "completions": 0,
                "passing_yards": 0.0,
                "passing_tds": 0,
                "interceptions": 0,
                "targets": 0,
                "receptions": 0,
                "receiving_yards": 0.0,
                "receiving_tds": 0,
                "carries": 0,
                "rushing_yards": 0.0,
                "rushing_tds": 0,
            }
        return stats_by_game[gid_str]

    if not clean_pbp.is_empty():
        if "passer_player_id" in cols:
            p_rows = (
                clean_pbp
                .filter(
                    (pl.col("passer_player_id") == gsis_id)
                    & (pl.col("play_type") == "pass")
                    & (sack_num == 0.0)
                    & (scr_num == 0.0)
                )
                .group_by(["game_id", "week", "posteam_norm"])
                .agg([
                    pl.len().alias("att"),
                    (comp_num > 0.5).cast(pl.Int32).sum().alias("comp"),
                    pl.when(comp_num > 0.5).then(py_num).otherwise(0.0).sum().alias("pyds"),
                    (ptd_num > 0.5).cast(pl.Int32).sum().alias("ptds"),
                    (int_num > 0.5).cast(pl.Int32).sum().alias("ints"),
                ])
                .to_dicts()
            )
            for r in p_rows:
                slot = _ensure_slot(str(r["game_id"]), int(r["week"]), str(r["posteam_norm"]))
                slot["pass_attempts"] = int(r["att"])
                slot["completions"] = int(r["comp"])
                slot["passing_yards"] = round(safe_float(r["pyds"]), 1)
                slot["passing_tds"] = int(r["ptds"])
                slot["interceptions"] = int(r["ints"])

        if "receiver_player_id" in cols:
            rec_rows = (
                clean_pbp
                .filter(
                    (pl.col("receiver_player_id") == gsis_id)
                    & (pl.col("play_type") == "pass")
                    & (sack_num == 0.0)
                )
                .group_by(["game_id", "week", "posteam_norm"])
                .agg([
                    pl.len().alias("tgt"),
                    (comp_num > 0.5).cast(pl.Int32).sum().alias("rec"),
                    pl.when(comp_num > 0.5).then(recy_num).otherwise(0.0).sum().alias("ryds"),
                    pl.when(comp_num > 0.5).then((ptd_num > 0.5).cast(pl.Int32)).otherwise(0).sum().alias("rtds"),
                ])
                .to_dicts()
            )
            for r in rec_rows:
                slot = _ensure_slot(str(r["game_id"]), int(r["week"]), str(r["posteam_norm"]))
                slot["targets"] = int(r["tgt"])
                slot["receptions"] = int(r["rec"])
                slot["receiving_yards"] = round(safe_float(r["ryds"]), 1)
                slot["receiving_tds"] = int(r["rtds"])

        if "rusher_player_id" in cols:
            rus_rows = (
                clean_pbp
                .filter(
                    (pl.col("rusher_player_id") == gsis_id)
                    & ((pl.col("play_type") == "run") | (scr_num > 0.5))
                )
                .group_by(["game_id", "week", "posteam_norm"])
                .agg([
                    pl.len().alias("car"),
                    rushy_num.sum().alias("ruyds"),
                    (rtd_num > 0.5).cast(pl.Int32).sum().alias("rutds"),
                ])
                .to_dicts()
            )
            for r in rus_rows:
                slot = _ensure_slot(str(r["game_id"]), int(r["week"]), str(r["posteam_norm"]))
                slot["carries"] = int(r["car"])
                slot["rushing_yards"] = round(safe_float(r["ruyds"]), 1)
                slot["rushing_tds"] = int(r["rutds"])

    if snaps is not None and not snaps.is_empty():
        s_cols = set(snaps.columns)
        if {"season", "week", "gsis_id"}.issubset(s_cols):
            s_sub = snaps.filter(
                (pl.col("season") == season)
                & (pl.col("week") <= as_of_week)
                & (pl.col("gsis_id") == gsis_id)
            )
            if not s_sub.is_empty():
                for r in s_sub.to_dicts():
                    off_sn = safe_float(r.get("offense_snaps"), 0.0)
                    off_pc = safe_float(r.get("offense_pct"), 0.0)
                    if off_sn <= 0.0 and off_pc <= 0.0:
                        continue
                    pct_100 = off_pc * 100.0 if off_pc <= 1.0 else off_pc
                    gid_s = str(r.get("game_id") or "")
                    wk_s = int(r["week"])
                    tm_s = normalize_team_abbr(str(r.get("team") or team_abbr))
                    if gid_s:
                        slot = _ensure_slot(gid_s, wk_s, tm_s)
                        slot["snap_pct"] = round(pct_100, 1)

    if not stats_by_game:
        return []

    sched_map: dict[str, dict[str, Any]] = {}
    if not schedules.is_empty() and {"game_id", "season", "week"}.issubset(set(schedules.columns)):
        sc_sub = schedules.filter(
            (pl.col("season") == season) & (pl.col("week") <= as_of_week)
        )
        for r in sc_sub.to_dicts():
            sched_map[str(r["game_id"])] = r

    enriched: list[dict[str, Any]] = []
    norm_default_tm = normalize_team_abbr(team_abbr)

    for gid_key, item in stats_by_game.items():
        p_tm = str(item["team_abbr"] or norm_default_tm)
        sc_r = sched_map.get(gid_key)
        opp_abbr = "OPP"
        venue_prefix = "vs"
        res_str = "S/D"
        if sc_r is not None:
            hm = normalize_team_abbr(str(sc_r.get("home_team") or ""))
            aw = normalize_team_abbr(str(sc_r.get("away_team") or ""))
            hs = sc_r.get("home_score")
            as_ = sc_r.get("away_score")
            if p_tm == hm:
                opp_abbr = aw
                venue_prefix = "vs"
                tm_pts, op_pts = hs, as_
            else:
                opp_abbr = hm
                venue_prefix = "@"
                tm_pts, op_pts = as_, hs

            if tm_pts is not None and op_pts is not None:
                ti = int(round(safe_float(tm_pts)))
                oi = int(round(safe_float(op_pts)))
                outcome_ch = "G" if ti > oi else ("P" if ti < oi else "E")
                res_str = f"{outcome_ch} {ti}-{oi}"

        scrim = round(float(item["receiving_yards"]) + float(item["rushing_yards"]), 1)
        tot_td = int(item["receiving_tds"]) + int(item["rushing_tds"])
        wk_num = int(item["week"])

        enriched.append({
            **item,
            "opponent_abbr": opp_abbr,
            "matchup_label": f"Sem {wk_num} {venue_prefix} {opp_abbr}",
            "short_x_label": f"S{wk_num}<br>{venue_prefix} {opp_abbr}",
            "result_label": res_str,
            "scrimmage_yards": scrim,
            "total_tds": tot_td,
        })

    recent_desc = sorted(enriched, key=lambda x: (int(x["week"]), str(x["game_id"])), reverse=True)[: max(1, limit)]
    return list(reversed(recent_desc))


def _assign_ordinal_ranks(
    rows: list[dict[str, Any]],
    metric_key: str,
    rank_key: str,
    higher_is_better: bool,
) -> None:
    ordered = sorted(
        rows,
        key=lambda r: (
            safe_float(r.get(metric_key)),
            safe_float(r.get("net_pts_pg")),
            str(r.get("team_abbr")),
        ),
        reverse=higher_is_better,
    )
    for idx, r in enumerate(ordered, start=1):
        r[rank_key] = idx


def compute_league_team_profiles(
    pbp: pl.DataFrame,
    schedules: pl.DataFrame,
    season: int,
    as_of_week: int,
) -> pl.DataFrame:
    """
    Calcula clasificaciones oficiales (Standings, division, semilla de conferencia, ultimos 5, racha)
    y rankings NFL #1 a #32 de Ofensiva y Defensiva con corte estricto Point-in-Time (`week <= as_of_week`).
    """
    team_meta: dict[str, dict[str, Any]] = {}
    for abbr, (t_name, _c1, _c2, conf, div) in DEFAULT_NFL_TEAMS.items():
        team_meta[abbr] = {
            "team_abbr": abbr,
            "team_name": t_name,
            "conference": conf,
            "division": div,
            "games_played": 0,
            "wins": 0,
            "losses": 0,
            "ties": 0,
            "home_w": 0,
            "home_l": 0,
            "home_t": 0,
            "away_w": 0,
            "away_l": 0,
            "away_t": 0,
            "div_w": 0,
            "div_l": 0,
            "div_t": 0,
            "pf_total": 0.0,
            "pa_total": 0.0,
            "game_outcomes": [],
        }

    if not schedules.is_empty() and {"season", "week", "home_team", "away_team"}.issubset(set(schedules.columns)):
        sched_pit = (
            schedules
            .filter(
                (pl.col("season") == season)
                & (pl.col("week") <= as_of_week)
                & pl.col("home_score").is_not_null()
                & pl.col("away_score").is_not_null()
            )
            .sort(["week", "game_id"])
        )
        for r in sched_pit.to_dicts():
            hm = normalize_team_abbr(str(r["home_team"]))
            aw = normalize_team_abbr(str(r["away_team"]))
            if hm not in team_meta or aw not in team_meta:
                continue
            hs = safe_float(r.get("home_score"))
            as_ = safe_float(r.get("away_score"))
            same_div = team_meta[hm]["division"] == team_meta[aw]["division"]

            team_meta[hm]["games_played"] += 1
            team_meta[aw]["games_played"] += 1
            team_meta[hm]["pf_total"] += hs
            team_meta[hm]["pa_total"] += as_
            team_meta[aw]["pf_total"] += as_
            team_meta[aw]["pa_total"] += hs

            if hs > as_:
                team_meta[hm]["wins"] += 1
                team_meta[hm]["home_w"] += 1
                team_meta[hm]["game_outcomes"].append("G")
                team_meta[aw]["losses"] += 1
                team_meta[aw]["away_l"] += 1
                team_meta[aw]["game_outcomes"].append("P")
                if same_div:
                    team_meta[hm]["div_w"] += 1
                    team_meta[aw]["div_l"] += 1
            elif as_ > hs:
                team_meta[aw]["wins"] += 1
                team_meta[aw]["away_w"] += 1
                team_meta[aw]["game_outcomes"].append("G")
                team_meta[hm]["losses"] += 1
                team_meta[hm]["home_l"] += 1
                team_meta[hm]["game_outcomes"].append("P")
                if same_div:
                    team_meta[aw]["div_w"] += 1
                    team_meta[hm]["div_l"] += 1
            else:
                team_meta[hm]["ties"] += 1
                team_meta[hm]["home_t"] += 1
                team_meta[hm]["game_outcomes"].append("E")
                team_meta[aw]["ties"] += 1
                team_meta[aw]["away_t"] += 1
                team_meta[aw]["game_outcomes"].append("E")
                if same_div:
                    team_meta[hm]["div_t"] += 1
                    team_meta[aw]["div_t"] += 1

    clean_pbp = _filter_clean_scrimmage_pbp(pbp, season=season, as_of_week=as_of_week)
    p_cols = set(clean_pbp.columns)

    off_agg_map: dict[str, dict[str, Any]] = {}
    def_agg_map: dict[str, dict[str, Any]] = {}
    off_rz_map: dict[str, float] = {}
    def_rz_map: dict[str, float] = {}

    if not clean_pbp.is_empty():
        yg_e = (
            pl.col("yards_gained").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
            if "yards_gained" in p_cols
            else pl.lit(0.0)
        )
        db_e = (
            pl.col("qb_dropback").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
            if "qb_dropback" in p_cols
            else (pl.col("play_type") == "pass").cast(pl.Float64)
        )
        sk_e = (
            pl.col("sack").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
            if "sack" in p_cols
            else pl.lit(0.0)
        )
        dn_e = (
            pl.col("down").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
            if "down" in p_cols
            else pl.lit(1.0)
        )
        ytg_e = (
            pl.col("ydstogo").cast(pl.Float64, strict=False).fill_nan(10.0).fill_null(10.0)
            if "ydstogo" in p_cols
            else pl.lit(10.0)
        )
        fd_e = (
            (pl.col("first_down").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) > 0.5) | (yg_e >= ytg_e)
            if "first_down" in p_cols
            else (yg_e >= ytg_e)
        )
        yl_e = (
            pl.col("yardline_100").cast(pl.Float64, strict=False).fill_nan(50.0).fill_null(50.0)
            if "yardline_100" in p_cols
            else pl.lit(50.0)
        )
        td_e = (
            (
                (pl.col("pass_touchdown").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) > 0.5)
                if "pass_touchdown" in p_cols
                else pl.lit(False)
            )
            | (
                (pl.col("rush_touchdown").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) > 0.5)
                if "rush_touchdown" in p_cols
                else pl.lit(False)
            )
        )

        has_epa = "epa" in p_cols
        epa_e = (
            pl.col("epa").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
            if has_epa
            else ((yg_e - 5.35) * 0.14)
        )
        succ_e = (
            (epa_e > 0.0)
            if has_epa
            else (
                ((dn_e == 1.0) & (yg_e >= 0.45 * ytg_e))
                | ((dn_e == 2.0) & (yg_e >= 0.60 * ytg_e))
                | ((dn_e >= 3.0) & fd_e)
            )
        )

        unit_exprs = [
            pl.len().alias("plays"),
            yg_e.sum().alias("tot_yds"),
            pl.when(pl.col("play_type") == "pass").then(yg_e).otherwise(0.0).sum().alias("pass_yds"),
            pl.when(pl.col("play_type") == "run").then(yg_e).otherwise(0.0).sum().alias("rush_yds"),
            epa_e.mean().alias("epa_mean"),
            succ_e.cast(pl.Float64).mean().alias("succ_rate"),
            (dn_e == 3.0).cast(pl.Float64).sum().alias("d3_att"),
            ((dn_e == 3.0) & fd_e).cast(pl.Float64).sum().alias("d3_conv"),
            (db_e > 0.5).cast(pl.Float64).sum().alias("dbs"),
            (sk_e > 0.5).cast(pl.Float64).sum().alias("sacks"),
            (yl_e <= 20.0).cast(pl.Float64).sum().alias("rz_plays"),
            ((yl_e <= 20.0) & td_e).cast(pl.Float64).sum().alias("rz_tds"),
        ]

        for r in clean_pbp.group_by("posteam_norm").agg(unit_exprs).to_dicts():
            off_agg_map[str(r["posteam_norm"])] = r
        for r in clean_pbp.filter(pl.col("defteam_norm") != "").group_by("defteam_norm").agg(unit_exprs).to_dicts():
            def_agg_map[str(r["defteam_norm"])] = r

        if {"game_id", "drive"}.issubset(p_cols):
            rz_drives = (
                clean_pbp
                .with_columns([
                    (yl_e <= 20.0).alias("_is_rz"),
                    td_e.alias("_is_td"),
                ])
                .filter(pl.col("_is_rz"))
                .group_by(["game_id", "posteam_norm", "defteam_norm", "drive"])
                .agg(pl.col("_is_td").max().cast(pl.Float64).alias("drive_td"))
            )
            if not rz_drives.is_empty():
                for r in rz_drives.group_by("posteam_norm").agg(pl.col("drive_td").mean().alias("rz_pct")).to_dicts():
                    off_rz_map[str(r["posteam_norm"])] = safe_float(r["rz_pct"]) * 100.0
                for r in (
                    rz_drives.filter(pl.col("defteam_norm") != "")
                    .group_by("defteam_norm")
                    .agg(pl.col("drive_td").mean().alias("rz_pct"))
                    .to_dicts()
                ):
                    def_rz_map[str(r["defteam_norm"])] = safe_float(r["rz_pct"]) * 100.0

    rows_out: list[dict[str, Any]] = []
    for abbr, meta in team_meta.items():
        gp = int(meta["games_played"])
        gp_den = float(max(1, gp))
        w = int(meta["wins"])
        l_ = int(meta["losses"])
        t = int(meta["ties"])
        win_pct = (float(w) + 0.5 * float(t)) / gp_den if gp > 0 else 0.0

        div_gp = int(meta["div_w"]) + int(meta["div_l"]) + int(meta["div_t"])
        div_win_pct = (
            (float(meta["div_w"]) + 0.5 * float(meta["div_t"])) / float(max(1, div_gp))
            if div_gp > 0
            else 0.0
        )

        rec_str = f"{w}-{l_}" if t == 0 else f"{w}-{l_}-{t}"
        h_rec = f"{meta['home_w']}-{meta['home_l']}" + (f"-{meta['home_t']}" if meta["home_t"] > 0 else "")
        a_rec = f"{meta['away_w']}-{meta['away_l']}" + (f"-{meta['away_t']}" if meta["away_t"] > 0 else "")
        d_rec = f"{meta['div_w']}-{meta['div_l']}" + (f"-{meta['div_t']}" if meta["div_t"] > 0 else "")

        outcomes: list[str] = list(meta["game_outcomes"])
        last5 = outcomes[-5:]
        l5_w = sum(1 for x in last5 if x == "G")
        l5_l = sum(1 for x in last5 if x == "P")
        l5_t = sum(1 for x in last5 if x == "E")
        last5_str = f"{l5_w}-{l5_l}" + (f"-{l5_t}" if l5_t > 0 else "") if last5 else "0-0"

        if not outcomes:
            streak_str = "-"
        else:
            last_ch = outcomes[-1]
            cnt = 0
            for ch in reversed(outcomes):
                if ch == last_ch:
                    cnt += 1
                else:
                    break
            streak_str = f"{last_ch}{cnt}"

        oa = off_agg_map.get(abbr, {})
        da = def_agg_map.get(abbr, {})

        off_plays = max(1.0, safe_float(oa.get("plays")))
        def_plays = max(1.0, safe_float(da.get("plays")))

        # Si schedules no tenia marcadores pero PBP si tiene jugadas, estimar juegos por PBP
        pbp_gp_est = max(1.0, round(off_plays / 62.0)) if gp == 0 and safe_float(oa.get("plays")) > 0 else gp_den

        off_pts_pg = safe_float(meta["pf_total"]) / gp_den if gp > 0 else 0.0
        def_pts_pg = safe_float(meta["pa_total"]) / gp_den if gp > 0 else 0.0
        net_pts_pg = off_pts_pg - def_pts_pg

        off_yds_pg = safe_float(oa.get("tot_yds")) / pbp_gp_est
        off_pass_pg = safe_float(oa.get("pass_yds")) / pbp_gp_est
        off_rush_pg = safe_float(oa.get("rush_yds")) / pbp_gp_est
        off_ypp = safe_float(oa.get("tot_yds")) / off_plays
        off_epa = safe_float(oa.get("epa_mean"))
        off_succ = safe_float(oa.get("succ_rate")) * 100.0
        off_3d = safe_float(oa.get("d3_conv")) / max(1.0, safe_float(oa.get("d3_att"))) * 100.0
        off_sack = safe_float(oa.get("sacks")) / max(1.0, safe_float(oa.get("dbs"))) * 100.0
        off_rz = (
            off_rz_map[abbr]
            if abbr in off_rz_map
            else (safe_float(oa.get("rz_tds")) / max(1.0, safe_float(oa.get("rz_plays"))) * 100.0)
        )

        def_yds_pg = safe_float(da.get("tot_yds")) / pbp_gp_est
        def_pass_pg = safe_float(da.get("pass_yds")) / pbp_gp_est
        def_rush_pg = safe_float(da.get("rush_yds")) / pbp_gp_est
        def_ypp = safe_float(da.get("tot_yds")) / def_plays
        def_epa = safe_float(da.get("epa_mean"))
        def_succ = safe_float(da.get("succ_rate")) * 100.0
        def_3d = safe_float(da.get("d3_conv")) / max(1.0, safe_float(da.get("d3_att"))) * 100.0
        def_sack = safe_float(da.get("sacks")) / max(1.0, safe_float(da.get("dbs"))) * 100.0
        def_rz = (
            def_rz_map[abbr]
            if abbr in def_rz_map
            else (safe_float(da.get("rz_tds")) / max(1.0, safe_float(da.get("rz_plays"))) * 100.0)
        )

        rows_out.append({
            "team_abbr": abbr,
            "team_name": str(meta["team_name"]),
            "conference": str(meta["conference"]),
            "division": str(meta["division"]),
            "games_played": gp,
            "wins": w,
            "losses": l_,
            "ties": t,
            "win_pct": round(win_pct, 4),
            "div_win_pct": round(div_win_pct, 4),
            "record_str": rec_str,
            "home_record_str": h_rec,
            "away_record_str": a_rec,
            "div_record_str": d_rec,
            "last5_str": last5_str,
            "streak_str": streak_str,
            "off_pts_pg": round(off_pts_pg, 1),
            "def_pts_pg": round(def_pts_pg, 1),
            "net_pts_pg": round(net_pts_pg, 1),
            "off_yds_pg": round(off_yds_pg, 1),
            "off_pass_pg": round(off_pass_pg, 1),
            "off_rush_pg": round(off_rush_pg, 1),
            "off_ypp": round(off_ypp, 2),
            "off_epa": round(off_epa, 3),
            "off_succ_pct": round(off_succ, 1),
            "off_3d_pct": round(off_3d, 1),
            "off_rz_td_pct": round(off_rz, 1),
            "off_sack_pct": round(off_sack, 1),
            "def_yds_pg": round(def_yds_pg, 1),
            "def_pass_pg": round(def_pass_pg, 1),
            "def_rush_pg": round(def_rush_pg, 1),
            "def_ypp": round(def_ypp, 2),
            "def_epa": round(def_epa, 3),
            "def_succ_pct": round(def_succ, 1),
            "def_3d_pct": round(def_3d, 1),
            "def_rz_td_pct": round(def_rz, 1),
            "def_sack_pct": round(def_sack, 1),
        })

    # Clasificacion Divisional (1..4) y Semillas de Conferencia estilo Playoffs NFL (1..16)
    by_div: dict[str, list[dict[str, Any]]] = {}
    for r in rows_out:
        by_div.setdefault(str(r["division"]), []).append(r)

    for _div_name, d_list in by_div.items():
        d_sorted = sorted(
            d_list,
            key=lambda x: (float(x["win_pct"]), float(x["div_win_pct"]), float(x["net_pts_pg"])),
            reverse=True,
        )
        for idx, item in enumerate(d_sorted, start=1):
            item["div_rank"] = idx

    for conf_name in ("AFC", "NFC"):
        c_list = [r for r in rows_out if str(r["conference"]) == conf_name]
        div_winners = sorted(
            [r for r in c_list if int(r["div_rank"]) == 1],
            key=lambda x: (float(x["win_pct"]), float(x["net_pts_pg"])),
            reverse=True,
        )
        wildcards = sorted(
            [r for r in c_list if int(r["div_rank"]) > 1],
            key=lambda x: (float(x["win_pct"]), float(x["net_pts_pg"])),
            reverse=True,
        )
        for seed_idx, item in enumerate(div_winners + wildcards, start=1):
            item["conf_seed"] = seed_idx

    # Rankings NFL #1 a #32
    _assign_ordinal_ranks(rows_out, "net_pts_pg", "power_rank", higher_is_better=True)
    _assign_ordinal_ranks(rows_out, "off_pts_pg", "off_pts_rank", higher_is_better=True)
    _assign_ordinal_ranks(rows_out, "off_yds_pg", "off_yds_rank", higher_is_better=True)
    _assign_ordinal_ranks(rows_out, "off_pass_pg", "off_pass_rank", higher_is_better=True)
    _assign_ordinal_ranks(rows_out, "off_rush_pg", "off_rush_rank", higher_is_better=True)
    _assign_ordinal_ranks(rows_out, "off_ypp", "off_ypp_rank", higher_is_better=True)
    _assign_ordinal_ranks(rows_out, "off_epa", "off_epa_rank", higher_is_better=True)
    _assign_ordinal_ranks(rows_out, "off_3d_pct", "off_3d_rank", higher_is_better=True)
    _assign_ordinal_ranks(rows_out, "off_rz_td_pct", "off_rz_rank", higher_is_better=True)
    _assign_ordinal_ranks(rows_out, "off_sack_pct", "off_sack_rank", higher_is_better=False)

    _assign_ordinal_ranks(rows_out, "def_pts_pg", "def_pts_rank", higher_is_better=False)
    _assign_ordinal_ranks(rows_out, "def_yds_pg", "def_yds_rank", higher_is_better=False)
    _assign_ordinal_ranks(rows_out, "def_pass_pg", "def_pass_rank", higher_is_better=False)
    _assign_ordinal_ranks(rows_out, "def_rush_pg", "def_rush_rank", higher_is_better=False)
    _assign_ordinal_ranks(rows_out, "def_ypp", "def_ypp_rank", higher_is_better=False)
    _assign_ordinal_ranks(rows_out, "def_epa", "def_epa_rank", higher_is_better=False)
    _assign_ordinal_ranks(rows_out, "def_3d_pct", "def_3d_rank", higher_is_better=False)
    _assign_ordinal_ranks(rows_out, "def_rz_td_pct", "def_rz_rank", higher_is_better=False)
    _assign_ordinal_ranks(rows_out, "def_sack_pct", "def_sack_rank", higher_is_better=True)

    return pl.DataFrame(rows_out).sort(["power_rank", "team_abbr"])
