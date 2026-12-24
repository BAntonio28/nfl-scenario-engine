# Archivo: diagnosticar_partido_real.py
"""
Ejecuta Capa 0 -> Capa 1 -> Capa 2 sobre datos reales de nflverse (2025-2026).
Construye y audita en consola el GameParameterBundle real de un partido NFL a traves de los 5 escenarios.
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

_SRC = str(_Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import argparse
from pathlib import Path
import polars as pl

from contracts.bundle import AvailabilityOverride, TeamParameterBundle
from contracts.regimes import ALL_REGIMES, ScoreRegime
from ingestion.canonical_store import sync_canonical_store
from models.bundle_builder import build_game_parameter_bundle


def _pick_target_game(schedules: pl.DataFrame, requested_game_id: str | None) -> tuple[str, int, int]:
    if requested_game_id:
        sub = schedules.filter(pl.col("game_id") == requested_game_id)
        if sub.is_empty():
            raise SystemExit(f"No se encontro game_id='{requested_game_id}' en schedules.parquet.")
        row = sub.to_dicts()[0]
        s, w = int(row["season"]), int(row["week"])
        target_id = requested_game_id
    else:
        max_s_row = schedules.select(pl.col("season").max().alias("max_s")).to_dicts()[0]
        max_season = int(max_s_row["max_s"])
        s_df = schedules.filter((pl.col("season") == max_season) & (pl.col("week") >= 2))
        unplayed = s_df.filter(pl.col("result").is_null()).sort(["week", "game_id"])
        if not unplayed.is_empty():
            row = unplayed.to_dicts()[0]
        else:
            row = s_df.sort(["week", "game_id"], descending=[True, False]).to_dicts()[0]
        s, w = int(row["season"]), int(row["week"])
        target_id = str(row["game_id"])

    if w > 1:
        as_of_s, as_of_w = s, w - 1
    else:
        as_of_s, as_of_w = s - 1, 18
    return target_id, as_of_s, as_of_w


def _print_team_report(team: TeamParameterBundle) -> None:
    print(f"\n{'=' * 80}")
    print(f" EQUIPO: {team.team_abbr} | PERFIL TACTICO POR ESCENARIO (Submodelos M1 + M4)")
    print(f"{'=' * 80}")
    print(f"{'Escenario':<18} | {'Seg/Jugada':>10} | {'% Pase':>8} | {'% Sack/DB':>10} | {'% Scram/DB':>10}")
    print("-" * 80)
    for r in ALL_REGIMES:
        t = team.tactics_by_regime[r]
        print(
            f"{r.value:<18} | {t.seconds_per_play:>9.2f}s | "
            f"{t.pass_play_prob * 100:>7.1f}% | "
            f"{t.sack_rate_given_dropback * 100:>9.1f}% | "
            f"{t.qb_scramble_rate_given_dropback * 100:>9.1f}%"
        )

    print(f"\n TOP JUGADORES ACTIVOS ({team.team_abbr}) — CUOTA DE TARGETS Y CARRIES (S1 vs S3 vs S5)")
    print("-" * 80)
    print(
        f"{'Jugador':<22} {'Pos':<3} | {'Tgt S1(Gan+9)':>13} {'Tgt S3(Emp)':>11} {'Tgt S5(Per-9)':>13} | "
        f"{'Car S1':>7} {'Car S5':>7}"
    )
    print("-" * 80)
    active_sorted = sorted(
        [p for p in team.players if p.override.is_active],
        key=lambda x: (
            x.target_share_by_regime[ScoreRegime.TIED] + x.carry_share_by_regime[ScoreRegime.TIED]
        ),
        reverse=True,
    )
    for p in active_sorted[:8]:
        ts1 = p.target_share_by_regime[ScoreRegime.BLOWOUT_WIN] * 100
        ts3 = p.target_share_by_regime[ScoreRegime.TIED] * 100
        ts5 = p.target_share_by_regime[ScoreRegime.BLOWOUT_LOSS] * 100
        cs1 = p.carry_share_by_regime[ScoreRegime.BLOWOUT_WIN] * 100
        cs5 = p.carry_share_by_regime[ScoreRegime.BLOWOUT_LOSS] * 100
        print(
            f"{p.full_name[:22]:<22} {p.position:<3} | "
            f"{ts1:>12.1f}% {ts3:>10.1f}% {ts5:>12.1f}% | "
            f"{cs1:>6.1f}% {cs5:>6.1f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnostico real de Capa 2 (GameParameterBundle)")
    parser.add_argument("--game-id", type=str, default=None, help="Ej. 2026_16_BUF_KC (opcional)")
    parser.add_argument("--refresh", action="store_true", help="Forzar redescarga desde nflverse")
    args = parser.parse_args()

    canonical_dir = Path("data") / "canonical"
    req_files = ["pbp.parquet", "schedules.parquet", "rosters_weekly.parquet", "snap_counts.parquet"]
    if args.refresh or not all((canonical_dir / f).exists() for f in req_files):
        print("[1/3] Descargando y sincronizando almacen canonico 2025-2026 desde nflverse...")
        sync_canonical_store(seasons=[2025, 2026], base_data_dir=Path("data"))
    else:
        print("[1/3] Leyendo almacen canonico local en data/canonical/...")

    pbp = pl.read_parquet(canonical_dir / "pbp.parquet")
    schedules = pl.read_parquet(canonical_dir / "schedules.parquet")
    rosters = pl.read_parquet(canonical_dir / "rosters_weekly.parquet")
    snaps = pl.read_parquet(canonical_dir / "snap_counts.parquet")

    game_id, as_of_s, as_of_w = _pick_target_game(schedules, args.game_id)
    print(
        f"[2/3] Construyendo GameParameterBundle para {game_id} "
        f"(Corte Point-in-Time estricto: Temporada {as_of_s}, Semana {as_of_w})..."
    )

    bundle = build_game_parameter_bundle(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        snap_counts=snaps,
        game_id=game_id,
        as_of_season=as_of_s,
        as_of_week=as_of_w,
    )

    ctx = bundle.context
    print(f"\n[3/3] CONTRATO GameParameterBundle VALIDADO CON EXITO")
    print(
        f"Partido: {bundle.away.team_abbr} @ {bundle.home.team_abbr} (Sem {ctx.week}, {ctx.season}) | "
        f"Domo: {ctx.is_dome} | Viento: {ctx.wind_mph:.1f} mph | Temp: {ctx.temp_f:.1f} F | "
        f"Spread Local (nflverse): {ctx.nflverse_spread_line:+.1f} | Total: {ctx.market_total_line:.1f}"
    )

    _print_team_report(bundle.home)
    _print_team_report(bundle.away)

    top_receiver = max(
        [p for p in bundle.home.players if p.override.is_active],
        key=lambda x: x.target_share_by_regime[ScoreRegime.TIED],
    )
    stressed = build_game_parameter_bundle(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        snap_counts=snaps,
        game_id=game_id,
        as_of_season=as_of_s,
        as_of_week=as_of_w,
        overrides={top_receiver.gsis_id: AvailabilityOverride(is_active=False)},
    )
    print(f"\n[PRUEBA DE ESTRES DE LESION] Si {top_receiver.full_name} ({top_receiver.position}) es BAJA:")
    before_map = {p.gsis_id: p for p in bundle.home.players}
    for p in sorted(
        [x for x in stressed.home.players if x.override.is_active],
        key=lambda x: x.target_share_by_regime[ScoreRegime.TIED],
        reverse=True,
    )[:4]:
        old_t = before_map[p.gsis_id].target_share_by_regime[ScoreRegime.TIED] * 100
        new_t = p.target_share_by_regime[ScoreRegime.TIED] * 100
        print(f"  -> {p.full_name:<22} ({p.position}): Targets en S3 pasan de {old_t:5.1f}% a {new_t:5.1f}%")


if __name__ == "__main__":
    main()
