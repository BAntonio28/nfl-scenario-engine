from __future__ import annotations

import polars as pl

from ui.live_injuries import (
    build_sim_overrides_from_unified,
    build_unified_game_injury_report,
    summarize_trench_and_defense_casualties,
)


def test_unified_injury_report_merges_all_units_ir_and_respects_pit() -> None:
    injuries_df = pl.DataFrame({
        "season": [2026, 2026],
        "week": [16, 16],
        "team": ["CIN", "IND"],
        "gsis_id": ["00-HIGGINS", "00-BUCKNER"],
        "full_name": ["Tee Higgins", "DeForest Buckner"],
        "position": ["WR", "DT"],
        "report_status": ["Questionable", "Out"],
        "practice_status": ["Limited Participation in Practice", "Did Not Participate In Practice"],
        "report_primary_injury": ["Hamstring", "Ankle"],
    })
    rosters_df = pl.DataFrame({
        "season": [2026, 2026, 2026],
        "week": [15, 15, 15],
        "team": ["CIN", "CIN", "IND"],
        "gsis_id": ["00-HIGGINS", "00-OBJ-LT", "00-BUCKNER"],
        "full_name": ["Tee Higgins", "Orlando Brown Jr.", "DeForest Buckner"],
        "position": ["WR", "OT", "DT"],
        "status": ["ACT", "RES", "ACT"],
    })
    players_df = pl.DataFrame({
        "gsis_id": ["00-HIGGINS", "00-OBJ-LT", "00-BUCKNER", "00-QB1"],
        "display_name": ["Tee Higgins", "Orlando Brown Jr.", "DeForest Buckner", "Joe Burrow"],
        "position": ["WR", "OT", "DT", "QB"],
        "latest_team": ["CIN", "CIN", "IND", "CIN"],
    })

    # Simular actualizacion de ultimo minuto en ESPN Live: Tee Higgins pasa a Out y entra un CB cuestionable
    live_mock = [
        {
            "team_abbr": "CIN",
            "full_name": "Tee Higgins",
            "position": "WR",
            "report_status": "Out",
            "primary_injury": "Hamstring",
            "practice_note": "Ruled out Saturday",
        },
        {
            "team_abbr": "IND",
            "full_name": "Kenny Moore II",
            "position": "CB",
            "report_status": "Questionable",
            "primary_injury": "Knee",
            "practice_note": "Game-time decision",
        },
    ]

    # 1) Modo PROX (allow_live_feed=True): incluye WR, OT (en IR), DT y CB sin duplicar a Tee Higgins
    entries_prox, src_prox = build_unified_game_injury_report(
        injuries_df=injuries_df,
        rosters_df=rosters_df,
        players_df=players_df,
        season=2026,
        week=16,
        home_team="IND",
        away_team="CIN",
        tracked_sim_ids={"00-HIGGINS", "00-QB1"},
        allow_live_feed=True,
        live_rows_override=live_mock,
    )
    assert "ESPN Live" in src_prox
    assert len(entries_prox) == 4  # Higgins (1) + Orlando Brown IR (1) + Buckner DT (1) + Kenny Moore CB (1)

    hig = next(x for x in entries_prox if x.gsis_id == "00-HIGGINS")
    assert hig.report_status == "Out"  # Actualizado por ESPN Live

    cin_cas = summarize_trench_and_defense_casualties(entries_prox, "CIN")
    ind_cas = summarize_trench_and_defense_casualties(entries_prox, "IND")
    assert cin_cas["ol_out"] == 1
    assert ind_cas["def_out"] == 1

    overrides = build_sim_overrides_from_unified(entries_prox, tracked_sim_ids={"00-HIGGINS", "00-QB1"})
    assert "00-HIGGINS" in overrides and overrides["00-HIGGINS"].is_active is False
    assert "00-BUCKNER" not in overrides  # DT se muestra en UI pero no entra al ledger ofensivo

    # 2) Modo Historico / Backtest (allow_live_feed=False): ignora ESPN Live (Higgins sigue Questionable)
    entries_hist, src_hist = build_unified_game_injury_report(
        injuries_df=injuries_df,
        rosters_df=rosters_df,
        players_df=players_df,
        season=2026,
        week=16,
        home_team="IND",
        away_team="CIN",
        tracked_sim_ids={"00-HIGGINS", "00-QB1"},
        allow_live_feed=False,
        live_rows_override=live_mock,
    )
    assert "ESPN Live" not in src_hist
    hig_hist = next(x for x in entries_hist if x.gsis_id == "00-HIGGINS")
    assert hig_hist.report_status == "Questionable"
