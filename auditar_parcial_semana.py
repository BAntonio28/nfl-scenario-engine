# Archivo: auditar_parcial_semana.py
"""
Auditor Forense Post-Partido para Jornadas Parciales (ej. Jueves 24 y Viernes 25 de Semana 16):
Evalua unicamente los partidos de la semana indicada que ya tienen marcador final en nflverse,
manteniendo el candado estricto Point-in-Time (entrena hasta `week - 1`) y descomponiendo
cada desviacion en 3 niveles para guiar mejoras sin sobreajustar:
  Nivel 1 (Macro / Guion): Marcador, Total, Escenario Realizado (S1..S5) vs Probabilidad Asignada.
  Nivel 2 (Condicionamiento): Error Global (Real - P50_Global) vs Error Condicionado al Escenario Real
          (separa si fallo el guion del partido o si fallo el modelo individual de volumen/eficiencia).
  Nivel 3 (Factores Determinantes en PBP): Tasa de pase real, 3ra/4ta oportunidad, entregas de balon,
          capturas, eficiencia aerea (alerta de clima/lluvia) e irrupcion de suplentes no anunciados.

Uso:
  python auditar_parcial_semana.py --season 2026 --week 16 --refresh
  python auditar_parcial_semana.py --season 2026 --week 16
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from typing import Any
import numpy as np
import polars as pl

from contracts.regimes import ScoreRegime, classify_score_diff
from evaluation.actuals import ActualGameOutcome, extract_game_actual_player_stats
from features.point_in_time import PBP_CANONICAL_COLUMNS, build_point_in_time_pbp
from ingestion.canonical_store import sync_canonical_store
from models.bundle_builder import build_game_parameter_bundle
from models.common import ensure_pbp_indicators, normalize_team_abbr, safe_float
from models.injury_report import build_auto_injury_overrides, extract_game_injury_report
from models.lgbm_models import ROSTER_SLIM_COLS, SNAP_SLIM_COLS, build_weekly_model_context
from scenarios.aggregator import (
    attach_exclusive_scenario_bucket,
    summarize_matchup_macro,
    summarize_players_by_scenario,
    summarize_players_overall,
)
from simulator.monte_carlo import run_monte_carlo_simulation

EXTRA_FORENSIC_COLS: tuple[str, ...] = ("epa", "interception", "fumble_lost", "first_down")


def _classify_realized_bucket(team_score: int, opp_score: int, went_to_ot: bool) -> ScoreRegime:
    if went_to_ot:
        return ScoreRegime.TIED
    return classify_score_diff(team_score - opp_score)


def _extract_pbp_game_factors(pbp_all: pl.DataFrame, game_id: str, home_team: str, away_team: str) -> dict[str, Any]:
    sub = pbp_all.filter(pl.col("game_id") == game_id)
    if sub.is_empty():
        return {"pbp_available": False}

    cols = set(sub.columns)
    scrim = sub.filter(
        pl.col("play_type").is_in(["pass", "run"])
        & pl.col("posteam").is_not_null()
    )
    if scrim.is_empty():
        return {"pbp_available": False}

    yg_c = pl.col("yards_gained").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) if "yards_gained" in cols else pl.lit(0.0)
    sk_c = pl.col("sack").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) if "sack" in cols else pl.lit(0.0)
    dn_c = pl.col("down").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) if "down" in cols else pl.lit(0.0)
    ytg_c = pl.col("ydstogo").cast(pl.Float64, strict=False).fill_nan(10.0).fill_null(10.0) if "ydstogo" in cols else pl.lit(10.0)
    fd_c = (
        (pl.col("first_down").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) > 0.5) | (yg_c >= ytg_c)
        if "first_down" in cols
        else (yg_c >= ytg_c)
    )
    int_c = pl.col("interception").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) if "interception" in cols else pl.lit(0.0)
    fmb_c = pl.col("fumble_lost").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) if "fumble_lost" in cols else pl.lit(0.0)

    by_tm: dict[str, dict[str, Any]] = {}
    for tm in (away_team, home_team):
        t_df = scrim.filter(pl.col("posteam").cast(pl.String).str.strip_chars().str.to_uppercase() == tm)
        if t_df.is_empty():
            by_tm[tm] = {}
            continue
        agg = t_df.select([
            pl.len().alias("plays"),
            (pl.col("play_type") == "pass").cast(pl.Float64).mean().alias("pass_rate"),
            pl.when(pl.col("play_type") == "pass").then(yg_c).otherwise(None).mean().alias("yds_per_dropback"),
            pl.when(pl.col("play_type") == "run").then(yg_c).otherwise(None).mean().alias("yds_per_rush"),
            (sk_c > 0.5).cast(pl.Int32).sum().alias("sacks_taken"),
            (dn_c == 3.0).cast(pl.Int32).sum().alias("d3_att"),
            ((dn_c == 3.0) & fd_c).cast(pl.Int32).sum().alias("d3_conv"),
            (dn_c == 4.0).cast(pl.Int32).sum().alias("d4_att"),
            ((dn_c == 4.0) & fd_c).cast(pl.Int32).sum().alias("d4_conv"),
            ((int_c > 0.5) | (fmb_c > 0.5)).cast(pl.Int32).sum().alias("turnovers"),
        ]).to_dicts()[0]
        by_tm[tm] = agg

    return {"pbp_available": True, "teams": by_tm}


def run_partial_week_audit(season: int, week: int, refresh: bool, n_sims: int) -> None:
    c_dir = Path("data") / "canonical"
    if refresh or not (c_dir / "schedules.parquet").exists():
        print(f"[1/3] Sincronizando almacen canonico {season - 1}-{season} desde nflverse...")
        sync_canonical_store(seasons=[season - 1, season], base_data_dir=Path("data"))

    pbp_raw = pl.read_parquet(c_dir / "pbp.parquet")
    wanted = list(PBP_CANONICAL_COLUMNS) + [c for c in EXTRA_FORENSIC_COLS if c not in PBP_CANONICAL_COLUMNS]
    pbp = pbp_raw.select([c for c in wanted if c in pbp_raw.columns])
    schedules = pl.read_parquet(c_dir / "schedules.parquet")
    rosters_raw = pl.read_parquet(c_dir / "rosters_weekly.parquet")
    rosters = rosters_raw.select([c for c in ROSTER_SLIM_COLS if c in rosters_raw.columns])
    snaps_raw = pl.read_parquet(c_dir / "snap_counts.parquet")
    snaps = snaps_raw.select([c for c in SNAP_SLIM_COLS if c in snaps_raw.columns])
    injuries = pl.read_parquet(c_dir / "injuries.parquet") if (c_dir / "injuries.parquet").exists() else pl.DataFrame()

    done_games = (
        schedules
        .filter(
            (pl.col("season") == season)
            & (pl.col("week") == week)
            & pl.col("home_score").is_not_null()
            & pl.col("away_score").is_not_null()
        )
        .sort("game_id")
    )

    if done_games.is_empty():
        print(
            f"[AVISO] Aun no aparecen marcadores finales en schedules.parquet para Temporada {season}, Semana {week}.\n"
            f"Ejecuta con `--refresh` para descargar la ultima actualizacion de nflverse."
        )
        return

    as_of_w = week - 1
    print(
        f"[2/3] Entrenando contexto Point-in-Time estricto hasta Semana {as_of_w} "
        f"({done_games.height} partidos finalizados detectados en Semana {week})..."
    )
    pbp_pit = ensure_pbp_indicators(build_point_in_time_pbp(pbp, as_of_season=season, as_of_week=as_of_w))
    rosters_pit = rosters.filter(
        (pl.col("season") < season) | ((pl.col("season") == season) & (pl.col("week") <= as_of_w))
    )
    snaps_pit = snaps.filter(
        (pl.col("season") < season) | ((pl.col("season") == season) & (pl.col("week") <= as_of_w))
    )
    weekly_ctx = build_weekly_model_context(
        pbp_pit=pbp_pit,
        rosters_pit=rosters_pit,
        as_of_season=season,
        as_of_week=as_of_w,
        snaps_pit=snaps_pit,
    )

    print(f"[3/3] Auditando partidos jugados ({n_sims:,} sims/partido)...\n")
    summary_records: list[dict[str, Any]] = []
    player_forensic_rows: list[dict[str, Any]] = []

    for g_row in done_games.to_dicts():
        gid = str(g_row["game_id"])
        hm = normalize_team_abbr(str(g_row["home_team"]))
        aw = normalize_team_abbr(str(g_row["away_team"]))
        hs = int(round(safe_float(g_row.get("home_score"))))
        as_ = int(round(safe_float(g_row.get("away_score"))))
        ot_val = str(g_row.get("overtime") or "0").strip()
        went_ot = ot_val not in {"0", "0.0", "", "False", "false", "None"}

        inj_entries = extract_game_injury_report(
            injuries_df=injuries,
            season=season,
            week=week,
            home_team=hm,
            away_team=aw,
        )
        auto_ov = build_auto_injury_overrides(inj_entries, include_questionable=True)

        bundle = build_game_parameter_bundle(
            pbp=weekly_ctx.pbp_ready,
            schedules=schedules,
            rosters_weekly=rosters,
            snap_counts=snaps,
            game_id=gid,
            as_of_season=season,
            as_of_week=as_of_w,
            overrides=auto_ov,
            weekly_ctx=weekly_ctx,
            use_pregame_lineup=True,
        )
        sim_out = run_monte_carlo_simulation(bundle, n_sims=n_sims, seed=2026)
        macro = summarize_matchup_macro(sim_out, home_team=hm, away_team=aw)
        ov_df = summarize_players_overall(sim_out.ledger)
        sc_df = summarize_players_by_scenario(sim_out.ledger)

        aw_real_reg = _classify_realized_bucket(as_, hs, went_ot)
        hm_real_reg = _classify_realized_bucket(hs, as_, went_ot)
        p_real_scen = macro.home_scenario_probs.get(hm_real_reg, 0.0) * 100.0

        proj_tot = macro.away_mean_pts + macro.home_mean_pts
        real_tot = as_ + hs
        proj_winner = aw if macro.away_win_prob > macro.home_win_prob else hm
        real_winner = aw if as_ > hs else (hm if hs > as_ else "TIE")
        hit_win = proj_winner == real_winner

        print("=" * 86)
        print(
            f" PARTIDO: {aw} @ {hm} ({gid}) | Real: {aw} {as_} - {hs} {hm} (Total {real_tot})"
        )
        print(
            f" Proyectado: {aw} {macro.away_mean_pts:.1f} - {macro.home_mean_pts:.1f} {hm} "
            f"(Total {proj_tot:.1f} | Linea Mkt {bundle.context.market_total_line:.1f})"
        )
        print(
            f" Ganador: {'ACIERTO' if hit_win else 'FALLO'} (P({aw})={macro.away_win_prob*100:.1f}%, "
            f"P({hm})={macro.home_win_prob*100:.1f}%) | Escenario Real ({hm}): {hm_real_reg.value} "
            f"(Prob. asignada pre-partido: {p_real_scen:.1f}%)"
        )
        print("-" * 86)

        pbp_diag = _extract_pbp_game_factors(pbp, gid, hm, aw)
        if pbp_diag.get("pbp_available"):
            for tm_code in (aw, hm):
                tf = pbp_diag["teams"].get(tm_code, {})
                if not tf:
                    continue
                ypd = safe_float(tf.get("yds_per_dropback"))
                ypr = safe_float(tf.get("yds_per_rush"))
                pr = safe_float(tf.get("pass_rate")) * 100.0
                d3 = f"{int(tf['d3_conv'])}/{int(tf['d3_att'])}"
                d4 = f"{int(tf['d4_conv'])}/{int(tf['d4_att'])}"
                rain_alert = " [ALERTA EFICIENCIA AEREA BAJA / CLIMA-PRESION]" if ypd < 4.8 else ""
                print(
                    f"  [PBP {tm_code}] Jugadas: {tf['plays']} | %Pase Real: {pr:.1f}% | "
                    f"Yds/Dropback: {ypd:.2f} | Yds/Rush: {ypr:.2f} | Sacks: {tf['sacks_taken']} | "
                    f"3ra: {d3} | 4ta: {d4} | Entregas: {tf['turnovers']}{rain_alert}"
                )

            outcome_obj = ActualGameOutcome(
                game_id=gid,
                season=season,
                week=week,
                home_team=hm,
                away_team=aw,
                home_score=hs,
                away_score=as_,
                went_to_ot=went_ot,
                home_scenario_bucket=hm_real_reg,
                away_scenario_bucket=aw_real_reg,
            )
            act_df, _ = extract_game_actual_player_stats(pbp, snaps, outcome_obj)

            # Cruzar proyecciones globales y condicionadas al escenario que realmente ocurrio
            ov_map = {str(r["gsis_id"]): r for r in ov_df.to_dicts()}
            sc_map = {
                (str(r["gsis_id"]), str(r["scenario_bucket"])): r
                for r in sc_df.to_dicts()
            }

            print("\n  DESCOMPOSICION JUGADORES CLAVE (Global vs Condicionado al Escenario Real):")
            print("  Jugador                  Pos  Eq | Real Yds | P50 Glob (P10-P90) | P50 Esc.Real | Causa Principal")
            act_rows = sorted(
                act_df.to_dicts(),
                key=lambda x: safe_float(x.get("actual_passing_yards"))
                + safe_float(x.get("actual_receiving_yards"))
                + safe_float(x.get("actual_rushing_yards")),
                reverse=True,
            )
            shown = 0
            for ar in act_rows:
                pid = str(ar["gsis_id"])
                tm_p = normalize_team_abbr(str(ar.get("team_abbr") or ""))
                real_pass = safe_float(ar.get("actual_passing_yards"))
                real_scrim = safe_float(ar.get("actual_receiving_yards")) + safe_float(ar.get("actual_rushing_yards"))

                if pid not in ov_map:
                    if real_scrim >= 30.0 or real_pass >= 60.0:
                        fname_un = str(ar.get("full_name") or pid)[:23]
                        print(
                            f"  {fname_un:<24} SUP {tm_p:>3} | {max(real_scrim, real_pass):>8.0f} | "
                            f"   Fuera de Top Quota  |      --      | SUPLENTE ACTIVADO / ROTACION"
                        )
                    continue

                pr_row = ov_map[pid]
                pos = str(pr_row["position"])
                tm_c = str(pr_row["team_abbr"])
                real_bkt = hm_real_reg.value if tm_c == hm else aw_real_reg.value
                cond_row = sc_map.get((pid, real_bkt), {})

                if pos == "QB":
                    r_val = real_pass
                    p10, p50, p90 = float(pr_row["pass_yds_p10"]), float(pr_row["pass_yds_p50"]), float(pr_row["pass_yds_p90"])
                    c_p50 = safe_float(cond_row.get("pass_yds_p50"), p50)
                    vol_diff = safe_float(ar.get("actual_pass_att")) - float(pr_row["pass_att_mean"])
                else:
                    r_val = real_scrim
                    p10, p50, p90 = float(pr_row["scrim_yds_p10"]), float(pr_row["scrim_yds_p50"]), float(pr_row["scrim_yds_p90"])
                    c_p50 = safe_float(cond_row.get("scrim_yds_p50"), p50)
                    vol_diff = (
                        safe_float(ar.get("actual_targets")) + safe_float(ar.get("actual_carries"))
                        - float(pr_row["tgt_mean"]) - float(pr_row["car_mean"])
                    )

                if r_val < 15.0 and p50 < 25.0:
                    continue

                in_band = p10 <= r_val <= p90
                err_glob = r_val - p50
                err_cond = r_val - c_p50

                if in_band and abs(err_glob) <= 18.0:
                    cause = "Calibrado dentro de P10-P90"
                elif abs(err_cond) + 6.0 < abs(err_glob):
                    cause = "Desvio explicable por Guion de Marcador"
                elif abs(vol_diff) >= 4.5:
                    cause = f"Choque de Volumen/Rol ({vol_diff:+.1f} op.)"
                else:
                    cause = "Choque de Eficiencia (Clima / YAC / Def)"

                if shown < 10:
                    nm = str(pr_row["full_name"])[:23]
                    flag = "OK" if in_band else "**"
                    print(
                        f"  {nm:<24} {pos:<3} {tm_c:>3} | {r_val:>8.0f} | "
                        f"{p50:>5.0f} ({p10:>3.0f}-{p90:<3.0f}) {flag} | {c_p50:>10.0f}   | {cause}"
                    )
                    shown += 1

                player_forensic_rows.append({
                    "game_id": gid,
                    "team_abbr": tm_c,
                    "gsis_id": pid,
                    "full_name": str(pr_row["full_name"]),
                    "position": pos,
                    "real_yards": round(r_val, 1),
                    "p10_global": p10,
                    "p50_global": p50,
                    "p90_global": p90,
                    "p50_realized_scenario": c_p50,
                    "in_p10_p90": in_band,
                    "error_global": round(err_glob, 1),
                    "error_conditioned": round(err_cond, 1),
                    "diagnosis": cause,
                })
        else:
            print("  [NOTA] El Play-by-Play detallado aun no se publica en nflverse para este juego (solo marcador).")
        print()

        summary_records.append({
            "game_id": gid,
            "matchup": f"{aw} @ {hm}",
            "actual_score": f"{as_}-{hs}",
            "projected_score": f"{macro.away_mean_pts:.1f}-{macro.home_mean_pts:.1f}",
            "winner_hit": hit_win,
            "home_realized_scenario": hm_real_reg.value,
            "realized_scenario_prob_pct": round(p_real_scen, 1),
            "total_error": round(real_tot - proj_tot, 1),
        })

    out_dir = Path("data") / "evaluations"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"forensic_partial_{season}_w{week}.json"
    out_json.write_text(
        json.dumps({"games": summary_records, "players": player_forensic_rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[REPORTE GUARDADO] Diagnostico forense exportado en: {out_json}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Auditoria forense de jornada parcial NFL.")
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--week", type=int, default=16)
    parser.add_argument("--sims", type=int, default=5000)
    parser.add_argument("--refresh", action="store_true", help="Sincroniza datos desde nflverse antes de auditar.")
    args = parser.parse_args()
    run_partial_week_audit(season=args.season, week=args.week, refresh=args.refresh, n_sims=args.sims)


if __name__ == "__main__":
    main()