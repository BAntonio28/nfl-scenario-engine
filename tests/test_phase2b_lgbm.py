from __future__ import annotations

import polars as pl

from contracts.bundle import GameContextMeta
from contracts.regimes import ScoreRegime
from features.point_in_time import build_point_in_time_pbp
from models.bundle_builder import build_game_parameter_bundle
from models.lgbm_models import build_weekly_model_context


def test_returning_injured_franchise_qb_reclaims_starter_over_spot_backup() -> None:
    schedules = pl.DataFrame({
        "game_id": ["2026_14_BUF_KC"],
        "season": [2026],
        "week": [14],
        "home_team": ["KC"],
        "away_team": ["BUF"],
        "roof": ["outdoors"],
        "wind": [5.0],
        "temp": [46.0],
        "spread_line": [3.0],
        "total_line": [47.0],
    })

    rosters_rows: list[dict[str, object]] = []
    for wk in (9, 10, 11, 12, 13):
        fran_status = "INA" if wk == 12 else "ACT"
        for tm, gid, name, pos, st in [
            ("KC", "00-KCQBFRAN", "KC Franchise QB", "QB", fran_status),
            ("KC", "00-KCQBSPOT", "KC Spot Backup QB", "QB", "ACT"),
            ("KC", "00-KCRB1", "KC RB1", "RB", "ACT"),
            ("KC", "00-KCWR1", "KC WR1", "WR", "ACT"),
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
    for wk in (9, 10, 11, 12):
        kc_qb = "00-KCQBSPOT" if wk == 12 else "00-KCQBFRAN"
        for tm, opp, qb, rb, wr in [
            ("KC", "BUF", kc_qb, "00-KCRB1", "00-KCWR1"),
            ("BUF", "KC", "00-BFQB1", "00-BFRB1", "00-BFWR1"),
        ]:
            for i in range(34):
                is_pass = i < 24
                pbp_rows.append({
                    "game_id": f"2026_{wk:02d}_{tm}",
                    "play_id": pid,
                    "drive": 1,
                    "qtr": 2,
                    "down": 1 + (i % 3),
                    "ydstogo": 10 if (i % 3 == 0) else 6,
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
                    "yards_gained": 11.0 if (is_pass and i % 3 != 0) else (4.3 if not is_pass else 0.0),
                    "pass_touchdown": 0,
                    "rush_touchdown": 0,
                    "score_differential": 0,
                    "roof": "outdoors",
                    "wind": 5.0,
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
    )
    kc_qbs = [p for p in bundle.home.players if p.position == "QB"]
    assert kc_qbs[0].gsis_id == "00-KCQBFRAN"


def test_lightgbm_weekly_context_learns_monotonic_game_script_and_wind() -> None:
    rows: list[dict[str, object]] = []
    pid = 1
    for wk in range(1, 11):
        for i in range(95):
            trailing = i >= 48
            sdiff = -14 if trailing else 14
            wind = 22.0 if (i % 5 == 0) else 4.0
            is_pass = (i % 10 < 8) if (trailing and wind < 15.0) else ((i % 10 < 6) if trailing else (i % 10 < 4))
            is_comp = is_pass and ((i % 3 != 0) if wind < 15.0 else (i % 2 == 0))
            rows.append({
                "game_id": f"2026_{wk:02d}_G",
                "play_id": pid,
                "drive": 1 + (i // 10),
                "qtr": 3,
                "down": 1 + (i % 3),
                "ydstogo": 8,
                "season": 2026,
                "week": wk,
                "posteam": "KC" if (i % 2 == 0) else "BUF",
                "defteam": "BUF" if (i % 2 == 0) else "KC",
                "play_type": "pass" if is_pass else "run",
                "qb_dropback": 1 if is_pass else 0,
                "sack": 0,
                "qb_scramble": 0,
                "qb_kneel": 0,
                "qb_spike": 0,
                "two_point_attempt": 0,
                "complete_pass": 1 if is_comp else 0,
                "yards_gained": 12.0 if is_comp else (4.2 if not is_pass else 0.0),
                "pass_touchdown": 0,
                "rush_touchdown": 0,
                "score_differential": sdiff,
                "roof": "outdoors",
                "wind": wind,
                "temp": 52.0,
                "yardline_100": 58,
                "game_seconds_remaining": 1400.0,
                "passer_player_id": "00-KCQB1",
                "receiver_player_id": "00-KCWR1" if is_pass else None,
                "rusher_player_id": "00-KCRB1" if not is_pass else None,
            })
            pid += 1

    pbp = pl.DataFrame(rows, infer_schema_length=None)
    rosters = pl.DataFrame({
        "gsis_id": ["00-KCQB1", "00-KCWR1", "00-KCRB1"],
        "position": ["QB", "WR", "RB"],
    })
    pit = build_point_in_time_pbp(pbp, as_of_season=2026, as_of_week=10)
    w_ctx = build_weekly_model_context(pit, rosters, as_of_season=2026, as_of_week=10, min_plays_for_lgbm=500)
    assert w_ctx.lgbm_enabled

    calm_ctx = GameContextMeta(
        game_id="2026_11_BUF_KC",
        season=2026,
        week=11,
        as_of_season=2026,
        as_of_week=10,
        is_dome=False,
        wind_mph=4.0,
        temp_f=55.0,
        nflverse_spread_line=3.0,
        market_total_line=46.5,
    )
    windy_ctx = GameContextMeta(
        game_id="2026_11_BUF_KC",
        season=2026,
        week=11,
        as_of_season=2026,
        as_of_week=10,
        is_dome=False,
        wind_mph=24.0,
        temp_f=32.0,
        nflverse_spread_line=3.0,
        market_total_line=42.0,
    )

    p_win_calm = w_ctx.predict_expected_pass_rate(ScoreRegime.BLOWOUT_WIN, calm_ctx)
    p_loss_calm = w_ctx.predict_expected_pass_rate(ScoreRegime.BLOWOUT_LOSS, calm_ctx)
    p_loss_wind = w_ctx.predict_expected_pass_rate(ScoreRegime.BLOWOUT_LOSS, windy_ctx)

    assert p_loss_calm > p_win_calm + 0.15
    assert p_loss_wind <= p_loss_calm
