# Archivo: proyectar_partido_real.py
"""
Motor completo End-to-End (Capa 0 -> Capa 1 -> Capa 2 -> Capa 3 -> Capa 4).
Ejecuta 10,000 simulaciones Monte Carlo con Numba sobre partidos reales NFL 2025-2026
y proyecta rendimientos individuales globales (P10/P50/P90) y condicionados a los 5 escenarios.
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

_SRC = str(_Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import argparse
import time
from pathlib import Path
import polars as pl

from contracts.bundle import AvailabilityOverride, GameParameterBundle
from contracts.regimes import ALL_REGIMES, ScoreRegime
from ingestion.canonical_store import sync_canonical_store
from models.bundle_builder import build_game_parameter_bundle
from scenarios.aggregator import (
    summarize_matchup_macro,
    summarize_players_by_scenario,
    summarize_players_overall,
)
from simulator.monte_carlo import run_monte_carlo_simulation

SHORT_SCENARIO_LABELS: dict[ScoreRegime, str] = {
    ScoreRegime.BLOWOUT_WIN: "S1 Gan >=+9",
    ScoreRegime.CLOSE_WIN: "S2 Gan 1..8",
    ScoreRegime.TIED: "S3 Emp/OT",
    ScoreRegime.CLOSE_LOSS: "S4 Per 1..8",
    ScoreRegime.BLOWOUT_LOSS: "S5 Per <=-9",
}


def _select_game(
    schedules: pl.DataFrame,
    game_id: str | None,
    week: int | None,
    list_games: bool,
) -> tuple[str, int, int]:
    max_s = int(schedules.select(pl.col("season").max().alias("m")).to_dicts()[0]["m"])

    if list_games:
        target_w = week
        if target_w is None:
            unp = schedules.filter((pl.col("season") == max_s) & pl.col("result").is_null())
            if not unp.is_empty():
                target_w = int(unp.select(pl.col("week").min().alias("w")).to_dicts()[0]["w"])
            else:
                target_w = int(
                    schedules.filter(pl.col("season") == max_s)
                    .select(pl.col("week").max().alias("w"))
                    .to_dicts()[0]["w"]
                )
        sub = schedules.filter((pl.col("season") == max_s) & (pl.col("week") == target_w)).sort("game_id")
        print(f"\nPARTIDOS DISPONIBLES EN TEMPORADA {max_s}, SEMANA {target_w}:")
        print("-" * 76)
        for r in sub.to_dicts():
            res = "PENDIENTE" if r.get("result") is None else f"Resultado diff local: {r['result']:+}"
            print(
                f"  {r['game_id']:<16} | {r['away_team']:>3} @ {r['home_team']:<3} | "
                f"Spread Local: {float(r.get('spread_line') or 0.0):+5.1f} | "
                f"Total: {float(r.get('total_line') or 44.0):4.1f} | {res}"
            )
        raise SystemExit(0)

    if game_id is not None:
        sub = schedules.filter(pl.col("game_id") == game_id)
        if sub.is_empty():
            raise SystemExit(f"No existe game_id='{game_id}'. Usa --list-games para ver opciones.")
        row = sub.to_dicts()[0]
    elif week is not None:
        sub = schedules.filter((pl.col("season") == max_s) & (pl.col("week") == week)).sort("game_id")
        if sub.is_empty():
            raise SystemExit(f"No hay partidos para temporada {max_s} semana {week}.")
        row = sub.to_dicts()[0]
    else:
        s_df = schedules.filter((pl.col("season") == max_s) & (pl.col("week") >= 2))
        unplayed = s_df.filter(pl.col("result").is_null()).sort(["week", "game_id"])
        row = (
            unplayed.to_dicts()[0]
            if not unplayed.is_empty()
            else s_df.sort(["week", "game_id"], descending=[True, False]).to_dicts()[0]
        )

    s, w = int(row["season"]), int(row["week"])
    as_of_s, as_of_w = (s, w - 1) if w > 1 else (s - 1, 18)
    return str(row["game_id"]), as_of_s, as_of_w


def _resolve_name_overrides(
    pbp: pl.DataFrame,
    schedules: pl.DataFrame,
    rosters: pl.DataFrame,
    snaps: pl.DataFrame,
    game_id: str,
    as_of_s: int,
    as_of_w: int,
    out_names: list[str],
    half_rest_names: list[str],
) -> dict[str, AvailabilityOverride]:
    if not out_names and not half_rest_names:
        return {}
    base = build_game_parameter_bundle(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        snap_counts=snaps,
        game_id=game_id,
        as_of_season=as_of_s,
        as_of_week=as_of_w,
    )
    all_players = list(base.home.players) + list(base.away.players)
    ov: dict[str, AvailabilityOverride] = {}

    for query in out_names:
        q = query.strip().lower()
        matches = [p for p in all_players if q in p.full_name.lower() or q == p.gsis_id.lower()]
        if not matches:
            raise SystemExit(f"No se encontro jugador '{query}' en las plantillas del partido.")
        for m in matches:
            ov[m.gsis_id] = AvailabilityOverride(is_active=False)
            print(f"  [OVERRIDE BAJA] {m.full_name} ({m.position}) marcado INACTIVO.")

    for query in half_rest_names:
        q = query.strip().lower()
        matches = [p for p in all_players if q in p.full_name.lower() or q == p.gsis_id.lower()]
        if not matches:
            raise SystemExit(f"No se encontro jugador '{query}' en las plantillas del partido.")
        for m in matches:
            ov[m.gsis_id] = AvailabilityOverride(is_active=True, max_quarter_active=2)
            print(f"  [OVERRIDE PLAYOFFS] {m.full_name} ({m.position}) descansa tras Q2 (max_quarter_active=2).")

    return ov


def _print_team_projections(
    team_abbr: str,
    overall: pl.DataFrame,
    by_scen: pl.DataFrame,
    scen_probs: dict[ScoreRegime, float],
) -> None:
    print(f"\n{'=' * 96}")
    print(f" PROYECCION GLOBAL ({team_abbr}) — PISO (P10) | MEDIANA (P50) | TECHO (P90) | PROB. 1+ TD")
    print(f"{'=' * 96}")

    tm_ov = overall.filter(pl.col("team_abbr") == team_abbr)
    qbs = tm_ov.filter((pl.col("position") == "QB") & (pl.col("pass_att_mean") >= 3.0))
    if not qbs.is_empty():
        print(
            f"{'Quarterback':<22} | {'Att/Comp':>10} | {'PassYds P10 / P50 / P90':>25} | "
            f"{'PassTD':>6} | {'RushYds P50':>11}"
        )
        print("-" * 96)
        for r in qbs.to_dicts():
            ac = f"{float(r['pass_att_mean']):.1f}/{float(r['pass_comp_mean']):.1f}"
            py = f"{float(r['pass_yds_p10']):5.0f} / {float(r['pass_yds_p50']):5.0f} / {float(r['pass_yds_p90']):5.0f}"
            print(
                f"{str(r['full_name'])[:22]:<22} | {ac:>10} | {py:>25} | "
                f"{float(r['pass_tds_mean']):>6.2f} | {float(r['rush_yds_p50']):>10.1f}y"
            )
        print("-" * 96)

    skills = tm_ov.filter(pl.col("position") != "QB").sort("scrim_yds_p50", descending=True).head(8)
    print(
        f"{'Jugador (Skill)':<22} {'Pos':<3} | {'Tgt/Rec':>9} | {'RecYds P10/P50/P90':>20} | "
        f"{'Car':>4} | {'RushYds P10/P50/P90':>20} | {'1+TD':>5}"
    )
    print("-" * 96)
    for r in skills.to_dicts():
        tr = f"{float(r['tgt_mean']):4.1f}/{float(r['rec_mean']):3.1f}"
        ry = f"{float(r['rec_yds_p10']):3.0f}/{float(r['rec_yds_p50']):4.0f}/{float(r['rec_yds_p90']):4.0f}"
        ru = f"{float(r['rush_yds_p10']):3.0f}/{float(r['rush_yds_p50']):4.0f}/{float(r['rush_yds_p90']):4.0f}"
        print(
            f"{str(r['full_name'])[:22]:<22} {str(r['position']):<3} | {tr:>9} | {ry:>20} | "
            f"{float(r['car_mean']):>4.1f} | {ru:>20} | {float(r['anytime_td_pct']):>4.0f}%"
        )

    print(f"\n MATRIZ CONDICIONAL POR ESCENARIO ({team_abbr}) — MEDIANA DE YARDAS Y VOLUMEN SEGUN GUION")
    hdr_probs = " | ".join(
        f"{SHORT_SCENARIO_LABELS[reg]}({scen_probs[reg]*100:4.1f}%)" for reg in ALL_REGIMES
    )
    print(f"{'Jugador':<20} {'Metrica':<8} | {hdr_probs}")
    print("-" * 124)

    tm_sc = by_scen.filter(pl.col("team_abbr") == team_abbr)
    if not qbs.is_empty():
        qb_row = qbs.to_dicts()[0]
        qid = str(qb_row["gsis_id"])
        qmap = {str(x["scenario_bucket"]): x for x in tm_sc.filter(pl.col("gsis_id") == qid).to_dicts()}
        cells = []
        for reg in ALL_REGIMES:
            d = qmap.get(reg.value)
            cells.append(
                f"{float(d['pass_yds_p50']):5.0f}y ({float(d['pass_att_mean']):4.1f}a)"
                if d
                else f"{'N/A':>17}"
            )
        print(f"{str(qb_row['full_name'])[:20]:<20} {'PassP50':<8} | " + " | ".join(f"{c:>18}" for c in cells))

    for r in skills.head(6).to_dicts():
        pid = str(r["gsis_id"])
        pos = str(r["position"])
        pmap = {str(x["scenario_bucket"]): x for x in tm_sc.filter(pl.col("gsis_id") == pid).to_dicts()}
        cells = []
        is_rusher = pos == "RB" and float(r["car_mean"]) >= float(r["tgt_mean"])
        metric_lbl = "Rush+Rec" if is_rusher else "RecYdsP50"
        for reg in ALL_REGIMES:
            d = pmap.get(reg.value)
            if not d:
                cells.append(f"{'N/A':>18}")
            elif is_rusher:
                cells.append(
                    f"{float(d['scrim_yds_p50']):4.0f}y ({float(d['car_mean']):4.1f}c/{float(d['tgt_mean']):3.1f}t)"
                )
            else:
                cells.append(
                    f"{float(d['rec_yds_p50']):4.0f}y ({float(d['tgt_mean']):4.1f}t/{float(d['rec_mean']):3.1f}r)"
                )
        print(f"{str(r['full_name'])[:20]:<20} {metric_lbl:<8} | " + " | ".join(f"{c:>18}" for c in cells))


def main() -> None:
    parser = argparse.ArgumentParser(description="Proyeccion Monte Carlo NFL por 5 escenarios")
    parser.add_argument("--game-id", type=str, default=None, help="Ej. 2026_16_BUF_KC")
    parser.add_argument("--week", type=int, default=None, help="Semana de la temporada actual (ej. 16)")
    parser.add_argument("--list-games", action="store_true", help="Listar partidos de la semana y salir")
    parser.add_argument("--sims", type=int, default=10_000, help="Simulaciones Monte Carlo (default: 10000)")
    parser.add_argument("--out", action="append", default=[], help="Jugador BAJA por nombre (repetible)")
    parser.add_argument("--rest-after-q2", action="append", default=[], help="Titular descansa al medio tiempo")
    parser.add_argument("--refresh", action="store_true", help="Redescargar datos desde nflverse")
    args = parser.parse_args()

    canonical_dir = Path("data") / "canonical"
    req_files = ["pbp.parquet", "schedules.parquet", "rosters_weekly.parquet", "snap_counts.parquet"]
    if args.refresh or not all((canonical_dir / f).exists() for f in req_files):
        print("[1/4] Sincronizando almacen canonico 2025-2026 desde nflverse...")
        sync_canonical_store(seasons=[2025, 2026], base_data_dir=Path("data"))

    pbp = pl.read_parquet(canonical_dir / "pbp.parquet")
    schedules = pl.read_parquet(canonical_dir / "schedules.parquet")
    rosters = pl.read_parquet(canonical_dir / "rosters_weekly.parquet")
    snaps = pl.read_parquet(canonical_dir / "snap_counts.parquet")

    game_id, as_of_s, as_of_w = _select_game(schedules, args.game_id, args.week, args.list_games)

    max_pbp_w_df = pbp.filter(pl.col("season") == as_of_s)
    if not max_pbp_w_df.is_empty():
        max_avail_w = int(max_pbp_w_df.select(pl.col("week").max().alias("mw")).to_dicts()[0]["mw"])
        as_of_w = min(as_of_w, max_avail_w)

    overrides = _resolve_name_overrides(
        pbp, schedules, rosters, snaps, game_id, as_of_s, as_of_w, args.out, args.rest_after_q2
    )

    print(f"[2/4] Ensamblando GameParameterBundle para {game_id} (corte Point-in-Time: {as_of_s} Sem {as_of_w})...")
    bundle: GameParameterBundle = build_game_parameter_bundle(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        snap_counts=snaps,
        game_id=game_id,
        as_of_season=as_of_s,
        as_of_week=as_of_w,
        overrides=overrides,
    )

    print(f"[3/4] Ejecutando {args.sims:,} simulaciones Monte Carlo con estado en Numba...")
    t0 = time.perf_counter()
    sim_out = run_monte_carlo_simulation(bundle, n_sims=args.sims, seed=2026)
    elapsed = time.perf_counter() - t0

    macro = summarize_matchup_macro(sim_out, home_team=bundle.home.team_abbr, away_team=bundle.away.team_abbr)
    overall = summarize_players_overall(sim_out.ledger)
    by_scen = summarize_players_by_scenario(sim_out.ledger)

    print(f"[4/4] Simulacion completada en {elapsed:.2f}s ({sim_out.ledger.height:,} registros en SimulationLedger)")
    print(f"\n{'#' * 96}")
    print(
        f" RESUMEN MACRO DEL ENFRENTAMIENTO: {macro.away_team} @ {macro.home_team} "
        f"({macro.n_sims:,} iteraciones | Tiempo Extra: {macro.overtime_prob*100:.1f}%)"
    )
    print(
        f" Marcador Medio Simulado: {macro.away_team} {macro.away_mean_pts:.1f} - "
        f"{macro.home_mean_pts:.1f} {macro.home_team} | "
        f"Prob. Victoria: {macro.away_team} {macro.away_win_prob*100:.1f}% vs "
        f"{macro.home_team} {macro.home_win_prob*100:.1f}%"
    )
    print(f"{'#' * 96}")

    _print_team_projections(bundle.home.team_abbr, overall, by_scen, macro.home_scenario_probs)
    _print_team_projections(bundle.away.team_abbr, overall, by_scen, macro.away_scenario_probs)


if __name__ == "__main__":
    main()
