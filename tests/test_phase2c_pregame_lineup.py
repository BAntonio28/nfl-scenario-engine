from __future__ import annotations

import polars as pl

from contracts.regimes import ScoreRegime
from models.bundle_builder import build_game_parameter_bundle


def test_player_inactive_in_t_minus_1_is_restored_when_active_on_pregame_roster() -> None:
    schedules = pl.DataFrame({
        "game_id": ["2026_14_BUF_KC"],
        "season": [2026],
        "week": [14],
        "home_team": ["KC"],
        "away_team": ["BUF"],
        "home_qb_id": ["00-KCQBFRAN"],
        "away_qb_id": ["00-BFQB1"],
        "roof": ["outdoors"],
        "wind": [4.0],
        "temp": [52.0],
        "spread_line": [3.5],
        "total_line": [47.5],
    })

    rosters_rows: list[dict[str, object]] = []
    for wk in (11, 12, 13, 14):
        ina_w13 = "INA" if wk == 13 else "ACT"
        for tm, gid, name, pos, st in [
            ("KC", "00-KCQBFRAN", "KC Franchise QB", "QB", ina_w13),
            ("KC", "00-KCQBBACK", "KC Backup QB", "QB", "ACT"),
            ("KC", "00-KCRB1", "KC RB1", "RB", "ACT"),
            ("KC", "00-KCWRSTAR", "KC Star WR1", "WR", ina_w13),
            ("KC", "00-KCWR2", "KC WR2", "WR", "ACT"),
            ("KC", "00-KCTE1", "KC TE1", "TE", "ACT"),
            ("BUF", "00-BFQB1", "BUF QB1", "QB", "ACT"),
            ("BUF", "00-BFRB1", "BUF RB1", "RB", "ACT"),
            ("BUF", "00-BFWR1", "BUF WR1", "WR", "ACT"),
            ("BUF", "00-BFTE1", "BUF TE1", "TE", "ACT"),
        ]:
            rosters_rows.append({
                "season": 2026,
                "week": wk,
                "team": tm,
                "gsis_id": gid,
                "full_name": name,
                "position": pos,
                "status": st,
            })
    rosters = pl.DataFrame(rosters_rows, infer_schema_length=None)

    pbp_rows: list[dict[str, object]] = []
    pid = 1
    for wk in (11, 12, 13):
        kc_qb = "00-KCQBBACK" if wk == 13 else "00-KCQBFRAN"
        kc_wr = "00-KCWR2" if wk == 13 else "00-KCWRSTAR"
        for tm, opp, qb, rb, wr in [
            ("KC", "BUF", kc_qb, "00-KCRB1", kc_wr),
            ("BUF", "KC", "00-BFQB1", "00-BFRB1", "00-BFWR1"),
        ]:
            for i in range(30):
                is_pass = i < 20
                pbp_rows.append({
                    "game_id": f"2026_{wk:02d}_{tm}",
                    "play_id": pid,
                    "drive": 1,
                    "qtr": 2,
                    "down": 1 + (i % 3),
                    "ydstogo": 8,
                    "season": 2026,
                    "week": wk,
                    "posteam": tm,
                    "defteam": opp,
                    "play_type": "pass" if is_pass else "run",
                    "qb_dropback": 1 if is_pass else 0,
                    "sack": 0,
                    "qb_scramble": 0,
                    "qb_kneel": 0,
                    "qb_spike": 0,
                    "two_point_attempt": 0,
                    "complete_pass": 1 if (is_pass and i % 3 != 0) else 0,
                    "yards_gained": 11.2 if (is_pass and i % 3 != 0) else (4.3 if not is_pass else 0.0),
                    "pass_touchdown": 0,
                    "rush_touchdown": 0,
                    "score_differential": 0,
                    "roof": "outdoors",
                    "wind": 4.0,
                    "temp": 55.0,
                    "yardline_100": 55,
                    "game_seconds_remaining": 2400.0 - float(i) * 26.0,
                    "passer_player_id": qb if is_pass else None,
                    "receiver_player_id": wr if is_pass else None,
                    "rusher_player_id": rb if not is_pass else None,
                })
                pid += 1

    pbp = pl.DataFrame(pbp_rows, infer_schema_length=None)
    bundle = build_game_parameter_bundle(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        game_id="2026_14_BUF_KC",
        as_of_season=2026,
        as_of_week=13,
        use_pregame_lineup=True,
    )

    kc_ids = [p.gsis_id for p in bundle.home.players if p.override.is_active]
    assert "00-KCQBFRAN" in kc_ids
    assert "00-KCWRSTAR" in kc_ids
    kc_qbs = [p for p in bundle.home.players if p.position == "QB"]
    assert kc_qbs[0].gsis_id == "00-KCQBFRAN"
    kc_wrs = {p.gsis_id: p for p in bundle.home.players if p.position == "WR"}
    assert (
        kc_wrs["00-KCWRSTAR"].target_share_by_regime[ScoreRegime.TIED]
        > kc_wrs["00-KCWR2"].target_share_by_regime[ScoreRegime.TIED]
    )
