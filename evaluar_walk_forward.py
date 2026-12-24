# Archivo: evaluar_walk_forward.py
"""
Compuerta de Auditoria Walk-Forward (Capa 5 — Fase 1D).
Evalua el motor completo (Capas 1 a 4) fuera de muestra sobre semanas reales ya finalizadas,
comparando las distribuciones proyectadas contra resultados reales y contra un Benchmark Base.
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

from contracts.regimes import ALL_REGIMES
from evaluation.walk_forward import (
    WalkForwardReport,
    check_report_against_saved_baseline,
    run_walk_forward_backtest,
)
from ingestion.canonical_store import sync_canonical_store


def _detect_default_window(
    schedules: pl.DataFrame,
    pbp: pl.DataFrame,
    season_arg: int | None,
) -> tuple[int, int, int]:
    pbp_seasons = sorted(int(x) for x in pbp["season"].drop_nulls().unique().to_list())
    target_s = season_arg if season_arg is not None else pbp_seasons[-1]

    pbp_weeks = {
        int(x)
        for x in pbp.filter(pl.col("season") == target_s)["week"].drop_nulls().unique().to_list()
    }
    done_sched = schedules.filter(
        (pl.col("season") == target_s)
        & pl.col("home_score").is_not_null()
        & pl.col("away_score").is_not_null()
    )
    done_weeks = sorted(
        int(w) for w in done_sched["week"].drop_nulls().unique().to_list() if int(w) in pbp_weeks
    )
    if not done_weeks:
        raise SystemExit(f"No hay semanas completadas con PBP en temporada {target_s}.")

    end_w = done_weeks[-1]
    min_valid_w = 2 if target_s == pbp_seasons[0] else 1
    start_w = max(min_valid_w, end_w - 2)
    return target_s, start_w, end_w


def _print_audit_report(rep: WalkForwardReport, elapsed: float) -> None:
    print(f"\n{'#' * 98}")
    print(
        f" AUDITORIA WALK-FORWARD FUERA DE MUESTRA (CAPA 5) | Temporada {rep.season}, "
        f"Semanas {rep.start_week} a {rep.end_week}"
    )
    print(
        f" Partidos reales evaluados: {rep.n_games} | Sims/partido: {rep.n_sims_per_game:,} | "
        f"Tiempo: {elapsed:.2f}s | Inactivos pre-partido: {rep.apply_pregame_inactives}"
    )
    print(f"{'#' * 98}")

    print("\n1. CALIBRACION MACRO Y DE LOS 5 ESCENARIOS DE PARTIDO (Equipo-Partido)")
    print("-" * 98)
    print(
        f"  Acierto Ganador Directo : {rep.winner_accuracy:5.1f}%  | "
        f"Brier Victoria: {rep.winner_brier:.4f} | Log-Loss Victoria: {rep.winner_logloss:.4f}"
    )
    print(
        f"  Brier 5 Escenarios      : Modelo = {rep.scenario_brier_model:.4f} vs "
        f"Climatologia NFL = {rep.scenario_brier_baseline:.4f} "
        f"--> Skill (BSS) = {rep.scenario_brier_skill * 100:+.2f}%"
    )
    print(
        f"  Log-Loss 5 Escenarios   : Modelo = {rep.scenario_logloss_model:.4f} vs "
        f"Climatologia NFL = {rep.scenario_logloss_baseline:.4f}"
    )

    print("\n  TABLA DE CONFIABILIDAD DE ESCENARIOS (% Probabilidad Proyectada vs % Frecuencia Real):")
    print(f"  {'Escenario':<20} | {'% Proyectado':>14} | {'% Observado Real':>16} | {'Desviacion':>12}")
    print("  " + "-" * 72)
    for reg in ALL_REGIMES:
        p_val = rep.scenario_predicted_freq[reg.value]
        o_val = rep.scenario_observed_freq[reg.value]
        diff = p_val - o_val
        print(f"  {reg.value:<20} | {p_val:>13.1f}% | {o_val:>15.1f}% | {diff:>+11.1f}%")

    print("\n2. PRECISION PROBABILISTICA POR POSICION (Modelo Monte Carlo vs Benchmark Historico Base)")
    print("-" * 98)
    print(
        f"{'Pos':<4} {'Metrica':<16} {'N':>5} | {'CRPS Mod':>9} {'CRPS Base':>10} {'Skill%':>8} | "
        f"{'MAE P50':>8} {'Sesgo P50':>10} | {'Cob P10-90':>10} {'1+TD Brier':>10}"
    )
    print("-" * 98)
    for pm in rep.by_position:
        skill_pct = pm.crps_skill_score * 100.0
        flag = "" if skill_pct >= 0.0 else " *"
        print(
            f"{pm.position_group:<4} {pm.metric_name:<16} {pm.n_player_games:>5} | "
            f"{pm.crps_model:>9.2f} {pm.crps_baseline:>10.2f} {skill_pct:>+7.1f}%{flag:<1}| "
            f"{pm.mae_p50_model:>8.2f} {pm.bias_p50:>+10.2f} | "
            f"{pm.coverage_p10_p90:>9.1f}% {pm.td_brier_model:>10.4f}"
        )
    print("-" * 98)
    ov_skill = rep.overall_crps_skill * 100.0
    print(
        f"{'ALL':<4} {'global_weighted':<16} {sum(x.n_player_games for x in rep.by_position):>5} | "
        f"{rep.overall_player_crps:>9.2f} {rep.overall_baseline_crps:>10.2f} {ov_skill:>+7.1f}% | "
        f"{rep.overall_mae_p50:>8.2f} {'--':>10} | "
        f"{rep.overall_coverage_80:>9.1f}% {'(Meta ~80%)':>10}"
    )

    cg = rep.conditional_gain
    print("\n3. VALOR REAL DEL CONDICIONAMIENTO POR ESCENARIO (Proyeccion Global vs Escenario Realizado)")
    print("-" * 98)
    print(
        f"  En {cg.n_qualified_player_games} jugador-partidos, condicionar la matriz al escenario que realmente "
        f"ocurrio en la cancha:"
    )
    print(
        f"  -> CRPS baja de {cg.unconditional_crps:.2f} a {cg.oracle_scenario_crps:.2f} yardas "
        f"(Ganancia neta: {cg.crps_gain_yards:+.2f} yds) | "
        f"MAE P50 pasa de {cg.unconditional_mae:.2f} a {cg.oracle_scenario_mae:.2f} yds."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Auditoria Walk-Forward Capa 5 (CRPS y Brier)")
    parser.add_argument("--season", type=int, default=None, help="Temporada a evaluar (default: mas reciente)")
    parser.add_argument("--start-week", type=int, default=None, help="Semana inicial (ej. 13)")
    parser.add_argument("--end-week", type=int, default=None, help="Semana final (ej. 15)")
    parser.add_argument("--sims", type=int, default=2_000, help="Simulaciones por partido en backtest (default: 2000)")
    parser.add_argument(
        "--raw-roster",
        action="store_true",
        help="No aplicar lista pre-partido de inactivos (evaluar solo con estatus de semana t-1)",
    )
    parser.add_argument(
        "--save-baseline",
        action="store_true",
        help="Guardar resultado como Baseline oficial en data/evaluations/",
    )
    parser.add_argument(
        "--check-gate",
        action="store_true",
        help="Comparar corrida actual contra el Baseline guardado y aprobar/rechazar",
    )
    parser.add_argument("--refresh", action="store_true", help="Redescargar Parquet desde nflverse")
    args = parser.parse_args()

    canonical_dir = Path("data") / "canonical"
    req_files = ["pbp.parquet", "schedules.parquet", "rosters_weekly.parquet", "snap_counts.parquet"]
    if args.refresh or not all((canonical_dir / f).exists() for f in req_files):
        print("[1/3] Sincronizando almacen canonico 2025-2026 desde nflverse...")
        sync_canonical_store(seasons=[2025, 2026], base_data_dir=Path("data"))

    pbp = pl.read_parquet(canonical_dir / "pbp.parquet")
    schedules = pl.read_parquet(canonical_dir / "schedules.parquet")
    rosters = pl.read_parquet(canonical_dir / "rosters_weekly.parquet")
    snaps = pl.read_parquet(canonical_dir / "snap_counts.parquet")

    def_s, def_start, def_end = _detect_default_window(schedules, pbp, args.season)
    season = args.season if args.season is not None else def_s
    start_w = args.start_week if args.start_week is not None else def_start
    end_w = args.end_week if args.end_week is not None else def_end

    print(
        f"[2/3] Ejecutando Walk-Forward Point-in-Time en Temporada {season} "
        f"(Semanas {start_w} a {end_w}, {args.sims:,} sims/partido)..."
    )
    t0 = time.perf_counter()
    report = run_walk_forward_backtest(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        snap_counts=snaps,
        season=season,
        start_week=start_w,
        end_week=end_w,
        n_sims=args.sims,
        apply_pregame_inactives=not args.raw_roster,
    )
    elapsed = time.perf_counter() - t0
    _print_audit_report(report, elapsed)

    baseline_path = Path("data") / "evaluations" / f"baseline_{season}_w{start_w}_w{end_w}.json"
    if args.save_baseline:
        report.save_json(baseline_path)
        print(f"\n[BASELINE GUARDADO] Referencia oficial congelada en: {baseline_path}")

    if args.check_gate:
        if not baseline_path.exists():
            raise SystemExit(
                f"No existe baseline para esta ventana en {baseline_path}. Corre primero con --save-baseline."
            )
        verdict = check_report_against_saved_baseline(report, baseline_path)
        print(f"\n[COMPUERTA DE VALIDACION CAPA 5] Estado: {'APROBADO' if verdict.approved else 'RECHAZADO'}")
        for msg in verdict.reasons:
            print(f"  -> {msg}")
        if not verdict.approved:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
