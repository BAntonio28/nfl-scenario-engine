# Archivo: evaluar_estricto_semana16.py
"""
Evaluador Estricto y Sin Concesiones de Jornada NFL (Capa 5 Extendida — 15/16 Partidos Semana 16):
Responde con evidencia matematica dura si la arquitectura completa (Point-in-Time LightGBM +
5 Escenarios + Monte Carlo Numba + Lesiones/IR 3F) supera a los baselines simples y donde falla.

Ejecuta 5 Compuertas Estrictas sobre todos los partidos finalizados de la semana:
  [Compuerta 1] Macro vs. Mercado (Vegas): Ganador %, Brier, Log-Loss y MAE/Sesgo en Puntos Totales.
  [Compuerta 2] Valor Agregado en Jugadores (CRPS y MAE P50 vs. Baseline Ingenuo Rolling <= Sem 15)
                desglosado por posicion (QB, RB, WR, TE) + Ablacion A/B del Modulo de Lesiones/IR.
  [Compuerta 3] Honestidad Probabilistica: Cobertura P10-P90 (meta 80%), asimetria de colas (<P10 vs >P90)
                y nitidez (ancho medio P90 - P10 en yardas).
  [Compuerta 4] Valor Real de los 5 Escenarios: Error Global P50 vs. Error Condicionado al Escenario Real.
  [Compuerta 5] Taxonomia de Fallos Fuera de Banda (Campo Corto/Turnovers, Clima/Diciembre, Trincheras/Sacks,
                Inactivos/Rotacion) y Veredicto Estricto Automatico.

Uso:
  python evaluar_estricto_semana16.py --season 2026 --week 16 --refresh
  python evaluar_estricto_semana16.py --season 2026 --week 16
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from typing import Any
import numpy as np
from numpy.typing import NDArray
import polars as pl

from contracts.bundle import AvailabilityOverride
from contracts.regimes import ALL_REGIMES, ScoreRegime, classify_score_diff
from evaluation.actuals import ActualGameOutcome, extract_game_actual_player_stats
from features.point_in_time import PBP_CANONICAL_COLUMNS, build_point_in_time_pbp
from ingestion.canonical_store import sync_canonical_store
from models.bundle_builder import build_game_parameter_bundle
from models.common import clamp, ensure_pbp_indicators, normalize_team_abbr, polars_norm_team_expr, safe_float
from models.injury_report import build_auto_injury_overrides, extract_game_injury_report
from models.lgbm_models import ROSTER_SLIM_COLS, SNAP_SLIM_COLS, build_weekly_model_context
from scenarios.aggregator import (
    summarize_matchup_macro,
    summarize_players_by_scenario,
    summarize_players_overall,
)
from simulator.monte_carlo import run_monte_carlo_simulation

EXTRA_EVAL_PBP_COLS: tuple[str, ...] = (
    "epa",
    "interception",
    "fumble_lost",
    "first_down",
    "qb_hit",
    "shotgun",
    "no_huddle",
)


def exact_empirical_crps(samples: NDArray[np.float64], observed: float) -> float:
    """
    CRPS exacto O(M log M) sobre las M muestras Monte Carlo:
      CRPS(F, y) = E|X - y| - 0.5 * E|X - X'|
    Identico a la definicion integral sin aproximacion parametrica.
    """
    n = int(samples.shape[0])
    if n == 0:
        return abs(float(observed))
    xs = np.sort(samples.astype(np.float64, copy=False))
    term1 = float(np.mean(np.abs(xs - float(observed))))
    if n == 1:
        return term1
    idx = np.arange(n, dtype=np.float64)
    # Suma exacta sum_{i<j} (x_j - x_i) = sum_i (2*i - n + 1) * x_i
    pair_sum = float(np.sum((2.0 * idx - float(n) + 1.0) * xs))
    term2 = pair_sum / float(n * n)
    return max(0.0, term1 - term2)


def gaussian_crps(mu: float, sigma: float, observed: float) -> float:
    """CRPS analitico cerrado para el baseline ingenuo Gaussiano truncado/estandar."""
    s = max(1.0, float(sigma))
    z = (float(observed) - float(mu)) / s
    phi_pdf = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    phi_cdf = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    val = s * (z * (2.0 * phi_cdf - 1.0) + 2.0 * phi_pdf - 1.0 / math.sqrt(math.pi))
    return max(0.0, val)


def build_pit_naive_rolling_baseline(
    pbp_pit: pl.DataFrame,
    season: int,
    as_of_week: int,
) -> tuple[dict[tuple[str, str], tuple[float, float]], dict[str, tuple[float, float]]]:
    """
    Construye un baseline ingenuo estricto Point-in-Time (<= as_of_week):
    Para cada jugador y tipo ('QB' -> passing_yards, 'SKILL' -> scrimmage_yards),
    calcula su media por partido jugado en las ultimas 6 semanas (ponderada con temporada)
    y su desviacion estandar empirica regularizada por posicion.
    """
    default_pos: dict[str, tuple[float, float]] = {
        "QB": (215.0, 62.0),
        "RB": (52.0, 32.0),
        "WR": (42.0, 29.0),
        "TE": (28.0, 22.0),
        "FB": (10.0, 10.0),
    }
    if pbp_pit.is_empty():
        return {}, default_pos

    sub = pbp_pit.filter(
        (pl.col("season") == season)
        & (pl.col("week") <= as_of_week)
        & pl.col("play_type").is_in(["pass", "run"])
    )
    if sub.is_empty():
        return {}, default_pos

    cols = set(sub.columns)
    yg = pl.col("yards_gained").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) if "yards_gained" in cols else pl.lit(0.0)
    cp = pl.col("complete_pass").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) if "complete_pass" in cols else pl.lit(0.0)
    sk = pl.col("sack").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) if "sack" in cols else pl.lit(0.0)

    out_lookup: dict[tuple[str, str], tuple[float, float]] = {}

    # 1) QBs: yardas por pase por partido
    if "passer_player_id" in cols:
        qb_g = (
            sub.filter((pl.col("play_type") == "pass") & (sk == 0.0) & pl.col("passer_player_id").is_not_null())
            .group_by(["passer_player_id", "week", "game_id"])
            .agg(pl.when(cp > 0.5).then(yg).otherwise(0.0).sum().alias("yds"))
            .sort(["passer_player_id", "week"])
        )
        for r in (
            qb_g.group_by("passer_player_id")
            .agg([
                pl.col("yds").tail(6).mean().alias("mu_rec"),
                pl.col("yds").mean().alias("mu_all"),
                pl.col("yds").std().alias("sd_all"),
                pl.len().alias("n_g"),
            ])
            .to_dicts()
        ):
            pid = str(r["passer_player_id"])
            n_g = int(r["n_g"])
            mu_raw = 0.65 * safe_float(r["mu_rec"]) + 0.35 * safe_float(r["mu_all"])
            mu_shrunk = (n_g * mu_raw + 1.5 * 210.0) / (n_g + 1.5)
            sd_raw = safe_float(r.get("sd_all"), 62.0)
            sd_shrunk = clamp(0.5 * sd_raw + 0.5 * 62.0, 38.0, 95.0) if n_g >= 3 else 62.0
            out_lookup[(pid, "QB")] = (mu_shrunk, sd_shrunk)

    # 2) Skill (RB/WR/TE): yardas de scrimmage (rush + rec) por partido activo
    rec_part = (
        sub.filter((pl.col("play_type") == "pass") & (sk == 0.0) & pl.col("receiver_player_id").is_not_null())
        .group_by([pl.col("receiver_player_id").alias("gsis_id"), "week", "game_id"])
        .agg(pl.when(cp > 0.5).then(yg).otherwise(0.0).sum().alias("rec_y"))
    ) if "receiver_player_id" in cols else pl.DataFrame()

    rus_part = (
        sub.filter((pl.col("play_type") == "run") & pl.col("rusher_player_id").is_not_null())
        .group_by([pl.col("rusher_player_id").alias("gsis_id"), "week", "game_id"])
        .agg(yg.sum().alias("rus_y"))
    ) if "rusher_player_id" in cols else pl.DataFrame()

    if not rec_part.is_empty() or not rus_part.is_empty():
        if not rec_part.is_empty() and not rus_part.is_empty():
            sk_g = (
                rec_part.join(rus_part, on=["gsis_id", "week", "game_id"], how="full", coalesce=True)
                .with_columns(
                    (pl.col("rec_y").fill_null(0.0) + pl.col("rus_y").fill_null(0.0)).alias("yds")
                )
            )
        elif not rec_part.is_empty():
            sk_g = rec_part.with_columns(pl.col("rec_y").alias("yds"))
        else:
            sk_g = rus_part.with_columns(pl.col("rus_y").alias("yds"))

        sk_g = sk_g.sort(["gsis_id", "week"])
        for r in (
            sk_g.group_by("gsis_id")
            .agg([
                pl.col("yds").tail(6).mean().alias("mu_rec"),
                pl.col("yds").mean().alias("mu_all"),
                pl.col("yds").std().alias("sd_all"),
                pl.len().alias("n_g"),
            ])
            .to_dicts()
        ):
            pid = str(r["gsis_id"])
            n_g = int(r["n_g"])
            mu_raw = 0.65 * safe_float(r["mu_rec"]) + 0.35 * safe_float(r["mu_all"])
            mu_shrunk = (n_g * mu_raw + 1.5 * 35.0) / (n_g + 1.5)
            sd_raw = safe_float(r.get("sd_all"), 28.0)
            sd_shrunk = clamp(0.5 * sd_raw + 0.5 * 28.0, 16.0, 60.0) if n_g >= 3 else 28.0
            out_lookup[(pid, "SKILL")] = (mu_shrunk, sd_shrunk)

    return out_lookup, default_pos


def _market_home_win_prob(nflverse_spread_line: float) -> float:
    """
    En nflverse `spread_line > 0` indica que el equipo LOCAL es favorito por `spread_line` puntos.
    Aproximacion logistica estandar NFL (~13.86 sigma normal o ~0.148 logit por punto).
    """
    return 1.0 / (1.0 + math.exp(-0.148 * float(nflverse_spread_line)))


def _classify_realized_bucket(team_score: int, opp_score: int, went_to_ot: bool) -> ScoreRegime:
    if went_to_ot:
        return ScoreRegime.TIED
    return classify_score_diff(team_score - opp_score)


def _build_strict_pregame_overrides(
    injuries_df: pl.DataFrame,
    rosters_df: pl.DataFrame,
    season: int,
    week: int,
    home_team: str,
    away_team: str,
) -> dict[str, AvailabilityOverride]:
    """
    Combina `injuries.parquet` (semana evaluada) + `rosters_weekly.parquet` (estatus INA/RES/IR/PUP/SUS
    de la semana evaluada si ya esta publicado, como la lista de inactivos 90 min pre-kickoff).
    """
    inj_entries = extract_game_injury_report(
        injuries_df=injuries_df,
        season=season,
        week=week,
        home_team=home_team,
        away_team=away_team,
    )
    overrides = build_auto_injury_overrides(inj_entries, include_questionable=True)

    if not rosters_df.is_empty() and {"season", "week", "team", "status", "gsis_id"}.issubset(set(rosters_df.columns)):
        ina_codes = {"INA", "RES", "IR", "R/INJ", "PUP", "R/PUP", "NFI", "R/NFI", "SUS", "R/SUS"}
        r_wk = rosters_df.filter(
            (pl.col("season") == season)
            & (pl.col("week") == week)
            & pl.col("gsis_id").is_not_null()
        )
        for r in r_wk.to_dicts():
            tm = normalize_team_abbr(str(r.get("team") or ""))
            if tm not in {home_team, away_team}:
                continue
            st_c = str(r.get("status") or "").strip().upper()
            gid = str(r.get("gsis_id") or "").strip()
            if gid and st_c in ina_codes:
                overrides[gid] = AvailabilityOverride(is_active=False)

    return overrides


def _extract_pbp_forensic_tags(pbp_all: pl.DataFrame, game_id: str, home_team: str, away_team: str) -> dict[str, Any]:
    sub = pbp_all.filter(pl.col("game_id") == game_id)
    if sub.is_empty():
        return {"has_pbp": False}

    cols = set(sub.columns)
    scrim = sub.filter(pl.col("play_type").is_in(["pass", "run"]) & pl.col("posteam").is_not_null())
    if scrim.is_empty():
        return {"has_pbp": False}

    yg = pl.col("yards_gained").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) if "yards_gained" in cols else pl.lit(0.0)
    sk = pl.col("sack").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) if "sack" in cols else pl.lit(0.0)
    int_c = pl.col("interception").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) if "interception" in cols else pl.lit(0.0)
    fmb_c = pl.col("fumble_lost").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) if "fumble_lost" in cols else pl.lit(0.0)
    yl = pl.col("yardline_100").cast(pl.Float64, strict=False).fill_nan(50.0).fill_null(50.0) if "yardline_100" in cols else pl.lit(50.0)

    by_tm: dict[str, dict[str, float]] = {}
    for tm in (away_team, home_team):
        t_df = scrim.filter(polars_norm_team_expr("posteam") == tm)
        if t_df.is_empty():
            by_tm[tm] = {"plays": 0.0, "pass_rate": 0.5, "ypd": 6.0, "sacks": 0.0, "turnovers": 0.0, "rz_plays": 0.0}
            continue
        row = t_df.select([
            pl.len().cast(pl.Float64).alias("plays"),
            (pl.col("play_type") == "pass").cast(pl.Float64).mean().alias("pass_rate"),
            pl.when(pl.col("play_type") == "pass").then(yg).otherwise(None).mean().alias("ypd"),
            (sk > 0.5).cast(pl.Float64).sum().alias("sacks"),
            ((int_c > 0.5) | (fmb_c > 0.5)).cast(pl.Float64).sum().alias("turnovers"),
            (yl <= 20.0).cast(pl.Float64).sum().alias("rz_plays"),
        ]).to_dicts()[0]
        by_tm[tm] = {k: safe_float(v) for k, v in row.items()}
    return {"has_pbp": True, "teams": by_tm}


def run_strict_week_evaluation(season: int, week: int, refresh: bool, n_sims: int) -> None:
    c_dir = Path("data") / "canonical"
    if refresh or not (c_dir / "schedules.parquet").exists():
        print(f"[1/4] Sincronizando almacen canonico {season - 1}-{season} desde nflverse...")
        sync_canonical_store(seasons=[season - 1, season], base_data_dir=Path("data"))

    pbp_raw = pl.read_parquet(c_dir / "pbp.parquet")
    wanted = list(PBP_CANONICAL_COLUMNS) + [c for c in EXTRA_EVAL_PBP_COLS if c not in PBP_CANONICAL_COLUMNS]
    pbp = pbp_raw.select([c for c in wanted if c in pbp_raw.columns])
    schedules = pl.read_parquet(c_dir / "schedules.parquet")
    rosters_raw = pl.read_parquet(c_dir / "rosters_weekly.parquet")
    r_keep = list(dict.fromkeys([c for c in ROSTER_SLIM_COLS if c in rosters_raw.columns] + (["status"] if "status" in rosters_raw.columns else [])))
    rosters = rosters_raw.select(r_keep)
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
        raise SystemExit(
            f"Aun no hay partidos finalizados en schedules.parquet para {season} Sem {week}. Ejecuta con --refresh."
        )

    as_of_w = week - 1
    print(
        f"[2/4] Entrenando corte estricto Point-in-Time (<= Semana {as_of_w}) para evaluar "
        f"{done_games.height} partidos finalizados de Semana {week}..."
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
    naive_lookup, naive_defaults = build_pit_naive_rolling_baseline(pbp_pit, season=season, as_of_week=as_of_w)

    print(f"[3/4] Corriendo simulacion A/B ({n_sims:,} sims con lesiones/inactivos vs. sin lesiones)...\n")

    game_records: list[dict[str, Any]] = []
    player_records: list[dict[str, Any]] = []
    root_cause_counts: dict[str, int] = {}

    # Acumuladores Macro
    model_win_hits = 0
    vegas_win_hits = 0
    n_non_tie_games = 0
    model_win_brier_list: list[float] = []
    vegas_win_brier_list: list[float] = []
    model_win_logloss_list: list[float] = []
    vegas_win_logloss_list: list[float] = []
    scen_brier_model_list: list[float] = []
    scen_brier_uniform_list: list[float] = []
    tot_err_model_list: list[float] = []
    tot_err_vegas_list: list[float] = []
    scen_pred_sum: dict[str, float] = {r.value: 0.0 for r in ALL_REGIMES}
    scen_obs_sum: dict[str, float] = {r.value: 0.0 for r in ALL_REGIMES}

    n_games_with_pbp = 0

    for g_row in done_games.to_dicts():
        gid = str(g_row["game_id"])
        hm = normalize_team_abbr(str(g_row["home_team"]))
        aw = normalize_team_abbr(str(g_row["away_team"]))
        hs = int(round(safe_float(g_row.get("home_score"))))
        as_ = int(round(safe_float(g_row.get("away_score"))))
        ot_val = str(g_row.get("overtime") or "0").strip()
        went_ot = ot_val not in {"0", "0.0", "", "False", "false", "None"}

        strict_ov = _build_strict_pregame_overrides(injuries, rosters, season, week, hm, aw)

        bundle = build_game_parameter_bundle(
            pbp=weekly_ctx.pbp_ready,
            schedules=schedules,
            rosters_weekly=rosters,
            snap_counts=snaps,
            game_id=gid,
            as_of_season=season,
            as_of_week=as_of_w,
            overrides=strict_ov,
            weekly_ctx=weekly_ctx,
            use_pregame_lineup=True,
        )
        sim_out = run_monte_carlo_simulation(bundle, n_sims=n_sims, seed=2026)
        macro = summarize_matchup_macro(sim_out, home_team=hm, away_team=aw)

        # Corrida B sin overrides de lesiones para medir el valor real del pipeline 3B/3F
        bundle_no_inj = build_game_parameter_bundle(
            pbp=weekly_ctx.pbp_ready,
            schedules=schedules,
            rosters_weekly=rosters,
            snap_counts=snaps,
            game_id=gid,
            as_of_season=season,
            as_of_week=as_of_w,
            overrides={},
            weekly_ctx=weekly_ctx,
            use_pregame_lineup=True,
        )
        sim_no_inj = run_monte_carlo_simulation(bundle_no_inj, n_sims=max(2000, n_sims // 2), seed=2026)

        hm_real_reg = _classify_realized_bucket(hs, as_, went_ot)
        aw_real_reg = _classify_realized_bucket(as_, hs, went_ot)

        p_hm_mod = clamp(float(macro.home_win_prob), 0.01, 0.99)
        p_hm_mkt = clamp(_market_home_win_prob(bundle.context.nflverse_spread_line), 0.01, 0.99)
        proj_tot = float(macro.home_mean_pts + macro.away_mean_pts)
        mkt_tot = float(bundle.context.market_total_line)
        real_tot = float(hs + as_)

        tot_err_model_list.append(real_tot - proj_tot)
        tot_err_vegas_list.append(real_tot - mkt_tot)

        if hs != as_:
            n_non_tie_games += 1
            y_hm = 1.0 if hs > as_ else 0.0
            if (p_hm_mod >= 0.5 and y_hm == 1.0) or (p_hm_mod < 0.5 and y_hm == 0.0):
                model_win_hits += 1
            if (p_hm_mkt >= 0.5 and y_hm == 1.0) or (p_hm_mkt < 0.5 and y_hm == 0.0):
                vegas_win_hits += 1
            model_win_brier_list.append((p_hm_mod - y_hm) ** 2)
            vegas_win_brier_list.append((p_hm_mkt - y_hm) ** 2)
            model_win_logloss_list.append(-(y_hm * math.log(p_hm_mod) + (1.0 - y_hm) * math.log(1.0 - p_hm_mod)))
            vegas_win_logloss_list.append(-(y_hm * math.log(p_hm_mkt) + (1.0 - y_hm) * math.log(1.0 - p_hm_mkt)))

        # Brier multiclase sobre los 5 escenarios (perspectiva local)
        b_mod = 0.0
        b_uni = 0.0
        for reg in ALL_REGIMES:
            p_r = float(macro.home_scenario_probs.get(reg, 0.0))
            o_r = 1.0 if reg == hm_real_reg else 0.0
            scen_pred_sum[reg.value] += p_r
            scen_obs_sum[reg.value] += o_r
            b_mod += (p_r - o_r) ** 2
            b_uni += (0.20 - o_r) ** 2
        scen_brier_model_list.append(b_mod)
        scen_brier_uniform_list.append(b_uni)

        pbp_info = _extract_pbp_forensic_tags(pbp, gid, hm, aw)
        has_pbp = bool(pbp_info.get("has_pbp", False))

        game_records.append({
            "game_id": gid,
            "matchup": f"{aw} @ {hm}",
            "actual_score": f"{as_}-{hs}",
            "projected_score": f"{macro.away_mean_pts:.1f}-{macro.home_mean_pts:.1f}",
            "real_total": int(real_tot),
            "proj_total": round(proj_tot, 1),
            "vegas_total": round(mkt_tot, 1),
            "home_win_prob_pct": round(p_hm_mod * 100.0, 1),
            "vegas_home_prob_pct": round(p_hm_mkt * 100.0, 1),
            "winner_hit": (hs > as_ and p_hm_mod >= 0.5) or (as_ > hs and p_hm_mod < 0.5),
            "realized_home_regime": hm_real_reg.value,
            "realized_regime_prob_pct": round(float(macro.home_scenario_probs.get(hm_real_reg, 0.0)) * 100.0, 1),
            "has_pbp": has_pbp,
        })

        if not has_pbp:
            continue

        n_games_with_pbp += 1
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
        act_map = {str(r["gsis_id"]): r for r in act_df.to_dicts()}

        ov_df = summarize_players_overall(sim_out.ledger)
        sc_df = summarize_players_by_scenario(sim_out.ledger)
        sc_map = {(str(r["gsis_id"]), str(r["scenario_bucket"])): r for r in sc_df.to_dicts()}

        led_aug = sim_out.ledger.with_columns(
            (pl.col("receiving_yards") + pl.col("rushing_yards")).alias("scrimmage_yards")
        )
        led_no_inj_aug = sim_no_inj.ledger.with_columns(
            (pl.col("receiving_yards") + pl.col("rushing_yards")).alias("scrimmage_yards")
        )

        # Evaluar estrictamente a todos los jugadores proyectados con participacion real o esperada relevante
        for pr in ov_df.to_dicts():
            pid = str(pr["gsis_id"])
            pos = str(pr["position"])
            tm_c = str(pr["team_abbr"])
            opp_c = hm if tm_c == aw else aw
            ar = act_map.get(pid, {})

            if pos == "QB":
                metric_c = "passing_yards"
                real_y = safe_float(ar.get("actual_passing_yards"), 0.0)
                p10, p50, p90 = float(pr["pass_yds_p10"]), float(pr["pass_yds_p50"]), float(pr["pass_yds_p90"])
                real_bkt = hm_real_reg.value if tm_c == hm else aw_real_reg.value
                cond_p50 = safe_float(sc_map.get((pid, real_bkt), {}).get("pass_yds_p50"), p50)
                naive_mu, naive_sd = naive_lookup.get((pid, "QB"), naive_defaults["QB"])
                is_relevant = (p50 >= 80.0) or (safe_float(ar.get("actual_pass_att")) >= 8.0)
            else:
                metric_c = "scrimmage_yards"
                real_y = safe_float(ar.get("actual_receiving_yards")) + safe_float(ar.get("actual_rushing_yards"))
                p10, p50, p90 = float(pr["scrim_yds_p10"]), float(pr["scrim_yds_p50"]), float(pr["scrim_yds_p90"])
                real_bkt = hm_real_reg.value if tm_c == hm else aw_real_reg.value
                cond_p50 = safe_float(sc_map.get((pid, real_bkt), {}).get("scrim_yds_p50"), p50)
                naive_mu, naive_sd = naive_lookup.get((pid, "SKILL"), naive_defaults.get(pos, (30.0, 25.0)))
                is_relevant = (p50 >= 18.0) or (real_y >= 18.0)

            if not is_relevant:
                continue

            # Si el jugador estuvo inactivo (0 snaps y 0 estadisticas y tenia override inactivo), excluir de calibracion activa
            if pid in strict_ov and (not strict_ov[pid].is_active) and real_y == 0.0:
                continue

            samples = led_aug.filter(pl.col("gsis_id") == pid)[metric_c].to_numpy().astype(np.float64)
            crps_mod = exact_empirical_crps(samples, real_y)
            crps_nai = gaussian_crps(naive_mu, naive_sd, real_y)

            samples_no_inj = led_no_inj_aug.filter(pl.col("gsis_id") == pid)[metric_c].to_numpy().astype(np.float64)
            crps_no_inj = exact_empirical_crps(samples_no_inj, real_y) if samples_no_inj.shape[0] > 0 else crps_mod

            in_band = p10 <= real_y <= p90
            below_10 = real_y < p10
            above_90 = real_y > p90

            # Clasificar causa raiz si salio de la banda P10-P90
            root_cause = "OK_IN_BAND"
            if not in_band:
                tm_pbp = pbp_info["teams"].get(tm_c, {})
                opp_pbp = pbp_info["teams"].get(opp_c, {})
                tm_pts = hs if tm_c == hm else as_
                if below_10:
                    if opp_pbp.get("turnovers", 0.0) >= 3.0 and tm_pts >= 27:
                        root_cause = "1. Paradoja de Campo Corto / Turnovers Rivales (Anotacion sin Yardas)"
                    elif (not bundle.context.is_dome) and tm_pbp.get("ypd", 6.0) < 4.9:
                        root_cause = "2. Friccion Climatica / Exterior Diciembre"
                    elif tm_pbp.get("sacks", 0.0) >= 4.0 or tm_pbp.get("plays", 60.0) <= 48.0:
                        root_cause = "3. Colapso de Trincheras / Pocas Jugadas Ofensivas"
                    elif real_y == 0.0:
                        root_cause = "4. Inactivo Tardio o Lesion Intra-Partido"
                    else:
                        root_cause = "5. Supresion Tactica de Volumen / Cobertura Rival"
                else:
                    if p50 <= 22.0:
                        root_cause = "6. Irrupcion de Suplente / Cambio de Rol por Baja Titular"
                    else:
                        root_cause = "7. Explosion de Techo YAC / Guion de Persecucion"
                root_cause_counts[root_cause] = root_cause_counts.get(root_cause, 0) + 1

            player_records.append({
                "game_id": gid,
                "matchup": f"{aw}@{hm}",
                "gsis_id": pid,
                "full_name": str(pr["full_name"]),
                "team_abbr": tm_c,
                "position": "RB" if pos == "FB" else pos,
                "real_yards": round(real_y, 1),
                "p10": round(p10, 1),
                "p50": round(p50, 1),
                "p90": round(p90, 1),
                "p50_realized_scen": round(cond_p50, 1),
                "naive_mean": round(naive_mu, 1),
                "crps_model": round(crps_mod, 3),
                "crps_no_injuries": round(crps_no_inj, 3),
                "crps_naive": round(crps_nai, 3),
                "mae_model": round(abs(real_y - p50), 2),
                "mae_conditioned": round(abs(real_y - cond_p50), 2),
                "mae_naive": round(abs(real_y - naive_mu), 2),
                "bias_p50": round(real_y - p50, 2),
                "interval_width": round(p90 - p10, 1),
                "in_p10_p90": in_band,
                "below_p10": below_10,
                "above_p90": above_90,
                "root_cause": root_cause,
            })

    # =========================================================================
    # IMPRESION DEL REPORTE ESTRICTO EN CONSOLA
    # =========================================================================
    n_g = len(game_records)
    win_acc_mod = (model_win_hits / max(1, n_non_tie_games)) * 100.0
    win_acc_mkt = (vegas_win_hits / max(1, n_non_tie_games)) * 100.0
    brier_win_mod = float(np.mean(model_win_brier_list)) if model_win_brier_list else 0.25
    brier_win_mkt = float(np.mean(vegas_win_brier_list)) if vegas_win_brier_list else 0.25
    ll_win_mod = float(np.mean(model_win_logloss_list)) if model_win_logloss_list else 0.693
    ll_win_mkt = float(np.mean(vegas_win_logloss_list)) if vegas_win_logloss_list else 0.693

    scen_brier = float(np.mean(scen_brier_model_list))
    scen_brier_uni = float(np.mean(scen_brier_uniform_list))
    scen_bss = (1.0 - scen_brier / max(1e-6, scen_brier_uni)) * 100.0

    tot_mae_mod = float(np.mean(np.abs(tot_err_model_list)))
    tot_mae_mkt = float(np.mean(np.abs(tot_err_vegas_list)))
    tot_bias_mod = float(np.mean(tot_err_model_list))
    tot_bias_mkt = float(np.mean(tot_err_vegas_list))

    print("=" * 94)
    print(f" AUDITORIA ESTRICTA FUERA DE MUESTRA — TEMPORADA {season}, SEMANA {week} ({n_g} PARTIDOS FINALIZADOS)")
    print("=" * 94)
    print("\n[COMPUERTA 1] RENDIMIENTO MACRO VS. CONSENSO DE MERCADO (VEGAS CLOSING LINE)")
    print(f"  • Acierto Ganador Directo : Modelo = {model_win_hits}/{n_non_tie_games} ({win_acc_mod:.1f}%) | Vegas Spread = {vegas_win_hits}/{n_non_tie_games} ({win_acc_mkt:.1f}%)")
    print(f"  • Brier Score Victoria    : Modelo = {brier_win_mod:.4f} | Vegas = {brier_win_mkt:.4f} (Menor es mejor)")
    print(f"  • Log-Loss Victoria       : Modelo = {ll_win_mod:.4f} | Vegas = {ll_win_mkt:.4f} (Menor es mejor)")
    print(f"  • Error Total Puntos (MAE): Modelo = {tot_mae_mod:.2f} pts (Sesgo {tot_bias_mod:+.2f}) | Vegas = {tot_mae_mkt:.2f} pts (Sesgo {tot_bias_mkt:+.2f})")
    print(f"  • Brier 5 Escenarios (BSS): {scen_brier:.4f} (Skill vs Uniforme: {scen_bss:+.2f}%)")
    print("  • Frecuencia 5 Escenarios (Local Proyectado vs Realizado):")
    for reg in ALL_REGIMES:
        pr_f = (scen_pred_sum[reg.value] / max(1, n_g)) * 100.0
        ob_f = (scen_obs_sum[reg.value] / max(1, n_g)) * 100.0
        print(f"      - {reg.value:<16}: Proyectado = {pr_f:5.1f}% | Real NFL = {ob_f:5.1f}% (Dif {ob_f - pr_f:+5.1f}%)")

    print("\n  TABLA PARTIDO A PARTIDO:")
    print("  Partido     | Real  | Proyectado  | TotReal (Proy / Mkt) | P(Loc) Mod/Mkt | Escenario Local (%Asig) | Hit")
    for gr in game_records:
        hit_s = "SI" if gr["winner_hit"] else "NO"
        pbp_s = "" if gr["has_pbp"] else " [Sin PBP aun]"
        print(
            f"  {gr['matchup']:<11} | {gr['actual_score']:<5} | {gr['projected_score']:<11} | "
            f"{gr['real_total']:>3d} ({gr['proj_total']:>4.1f} / {gr['vegas_total']:>4.1f})   | "
            f"{gr['home_win_prob_pct']:>4.1f}% / {gr['vegas_home_prob_pct']:>4.1f}% | "
            f"{gr['realized_home_regime']:<15} ({gr['realized_regime_prob_pct']:>4.1f}%) | {hit_s}{pbp_s}"
        )

    if not player_records:
        print("\n[AVISO] nflverse aun no publica el Play-by-Play de jugadores para estos partidos.")
        return

    n_p = len(player_records)
    crps_m_all = float(np.mean([float(x["crps_model"]) for x in player_records]))
    crps_noinj_all = float(np.mean([float(x["crps_no_injuries"]) for x in player_records]))
    crps_n_all = float(np.mean([float(x["crps_naive"]) for x in player_records]))
    crps_skill_all = (1.0 - crps_m_all / max(1e-6, crps_n_all)) * 100.0
    inj_gain_yds = crps_noinj_all - crps_m_all

    mae_m_all = float(np.mean([float(x["mae_model"]) for x in player_records]))
    mae_c_all = float(np.mean([float(x["mae_conditioned"]) for x in player_records]))
    mae_n_all = float(np.mean([float(x["mae_naive"]) for x in player_records]))
    mae_skill_all = (1.0 - mae_m_all / max(1e-6, mae_n_all)) * 100.0

    cov_all = float(np.mean([1.0 if bool(x["in_p10_p90"]) else 0.0 for x in player_records])) * 100.0
    b10_all = float(np.mean([1.0 if bool(x["below_p10"]) else 0.0 for x in player_records])) * 100.0
    a90_all = float(np.mean([1.0 if bool(x["above_p90"]) else 0.0 for x in player_records])) * 100.0
    bias_all = float(np.mean([float(x["bias_p50"]) for x in player_records]))
    width_all = float(np.mean([float(x["interval_width"]) for x in player_records]))

    pregame_cohort = [
        x for x in player_records
        if (x["position"] == "QB" and float(x["p50"]) >= 80.0)
        or (x["position"] != "QB" and float(x["p50"]) >= 18.0)
    ]
    if pregame_cohort:
        cm_pre = float(np.mean([float(x["crps_model"]) for x in pregame_cohort]))
        cn_pre = float(np.mean([float(x["crps_naive"]) for x in pregame_cohort]))
        sk_pre = (1.0 - cm_pre / max(1e-6, cn_pre)) * 100.0
        cov_pre = float(np.mean([1.0 if bool(x["in_p10_p90"]) else 0.0 for x in pregame_cohort])) * 100.0
        b10_pre = float(np.mean([1.0 if bool(x["below_p10"]) else 0.0 for x in pregame_cohort])) * 100.0
        a90_pre = float(np.mean([1.0 if bool(x["above_p90"]) else 0.0 for x in pregame_cohort])) * 100.0
        bias_pre = float(np.mean([float(x["bias_p50"]) for x in pregame_cohort]))
        print(f"\n[COMPUERTA 2A] COHORTE ESTRICTA PRE-PARTIDO SIN SESGO DE SELECCION (N={len(pregame_cohort)} TITULARES/ROTACION)")
        print(f"  • CRPS Pre-Partido        : {cm_pre:.2f} yds vs Baseline = {cn_pre:.2f} yds -> SKILL REAL = {sk_pre:+.2f}%")
        print(f"  • Cobertura P10-P90 (80%) : {cov_pre:.1f}% (<P10: {b10_pre:.1f}% | >P90: {a90_pre:.1f}%) | Sesgo P50: {bias_pre:+.2f} yds")

    print(f"\n[COMPUERTA 2 & 3] JUGADORES ({n_p} JUGADORES-PARTIDO EN {n_games_with_pbp} JUEGOS CON PBP) VS. BASELINE INGENUO")
    print(f"  • CRPS Global Modelo      : {crps_m_all:.2f} yds vs Baseline Rolling = {crps_n_all:.2f} yds -> SKILL = {crps_skill_all:+.2f}%")
    print(f"  • MAE Mediana P50         : {mae_m_all:.2f} yds vs Baseline Rolling = {mae_n_all:.2f} yds -> SKILL = {mae_skill_all:+.2f}%")
    print(f"  • Aporte Modulo Lesiones  : {crps_noinj_all:.2f} -> {crps_m_all:.2f} yds ({inj_gain_yds:+.3f} yds CRPS ahorradas por juego)")
    print(f"  • Cobertura P10-P90 (80%) : {cov_all:.1f}% | Cola Baja (<P10): {b10_all:.1f}% (meta 10%) | Cola Alta (>P90): {a90_all:.1f}% (meta 10%)")
    print(f"  • Sesgo Global (Real-P50) : {bias_all:+.2f} yds | Ancho Medio Banda (P90-P10): {width_all:.1f} yds")

    print("\n  DESGLOSE ESTRICTO POR POSICION:")
    print("  Pos |   N | CRPS Mod | CRPS Base | Skill % | MAE P50 | MAE Esc.Real | Sesgo P50 | Cob P10-90 (<P10 / >P90)")
    pos_summary: list[dict[str, Any]] = []
    for pos_g in ("QB", "RB", "WR", "TE"):
        sub_p = [x for x in player_records if x["position"] == pos_g]
        if not sub_p:
            continue
        cm = float(np.mean([float(x["crps_model"]) for x in sub_p]))
        cn = float(np.mean([float(x["crps_naive"]) for x in sub_p]))
        sk_p = (1.0 - cm / max(1e-6, cn)) * 100.0
        mm = float(np.mean([float(x["mae_model"]) for x in sub_p]))
        mc = float(np.mean([float(x["mae_conditioned"]) for x in sub_p]))
        bs = float(np.mean([float(x["bias_p50"]) for x in sub_p]))
        cv = float(np.mean([1.0 if bool(x["in_p10_p90"]) else 0.0 for x in sub_p])) * 100.0
        b1 = float(np.mean([1.0 if bool(x["below_p10"]) else 0.0 for x in sub_p])) * 100.0
        a9 = float(np.mean([1.0 if bool(x["above_p90"]) else 0.0 for x in sub_p])) * 100.0
        print(
            f"  {pos_g:<3} | {len(sub_p):>3d} | {cm:>8.2f} | {cn:>9.2f} | {sk_p:>+6.1f}% | "
            f"{mm:>7.1f} | {mc:>12.1f} | {bs:>+9.1f} | {cv:>6.1f}%  ({b1:>4.1f}% / {a9:>4.1f}%)"
        )
        pos_summary.append({
            "position": pos_g,
            "n": len(sub_p),
            "crps_model": round(cm, 3),
            "crps_naive": round(cn, 3),
            "crps_skill_pct": round(sk_p, 2),
            "mae_p50": round(mm, 2),
            "mae_conditioned": round(mc, 2),
            "bias_p50": round(bs, 2),
            "coverage_80": round(cv, 1),
            "below_p10_pct": round(b1, 1),
            "above_p90_pct": round(a9, 1),
        })

    print("\n[COMPUERTA 4] PRUEBA DE ORACULO DE LOS 5 ESCENARIOS")
    oracle_delta = mae_m_all - mae_c_all
    print(
        f"  • MAE P50 Global = {mae_m_all:.2f} yds -> MAE P50 Condicionado al Escenario Real = {mae_c_all:.2f} yds "
        f"(Mejora al conocer el guion: {oracle_delta:+.2f} yds/jugador)"
    )

    print("\n[COMPUERTA 5] TAXONOMIA FORENSE DE DESVIACIONES FUERA DE BANDA (P10-P90)")
    for cause_k, cnt in sorted(root_cause_counts.items(), key=lambda kv: kv[1], reverse=True):
        print(f"  • {cnt:>2d} casos -> {cause_k}")

    # Veredicto estricto automatico
    print("\n" + "=" * 94)
    passes_crps = (sk_pre > 0.0) if pregame_cohort else (crps_skill_all > 0.0)
    passes_cov = (74.0 <= cov_pre <= 86.0) if pregame_cohort else (72.0 <= cov_all <= 88.0)
    passes_bss = scen_bss > 0.0
    if passes_crps and passes_cov and passes_bss:
        verdict = "VEREDICTO ESTRICTO: VALIO LA PENA (SUPERIOR AL BASELINE EN CRPS Y ESCENARIOS, CON AJUSTES FOCALIZADOS)"
    elif passes_crps:
        verdict = "VEREDICTO ESTRICTO: MOTOR CON VENTAJA EN CRPS PERO REQUIERE RECALIBRAR COLAS / TOTALES DE DICIEMBRE"
    else:
        verdict = "VEREDICTO ESTRICTO: ALERTA ROJA — NO SUPERO AL BASELINE EN ESTA SEMANA; URGE RECALIBRACION"
    print(f" {verdict}")
    print("=" * 94)

    out_dir = Path("data") / "evaluations"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"strict_eval_{season}_w{week}.json"
    report_payload = {
        "season": season,
        "week": week,
        "n_completed_games": n_g,
        "n_games_with_pbp": n_games_with_pbp,
        "n_player_games": n_p,
        "macro": {
            "winner_accuracy_model_pct": round(win_acc_mod, 1),
            "winner_accuracy_vegas_pct": round(win_acc_mkt, 1),
            "win_brier_model": round(brier_win_mod, 4),
            "win_brier_vegas": round(brier_win_mkt, 4),
            "win_logloss_model": round(ll_win_mod, 4),
            "win_logloss_vegas": round(ll_win_mkt, 4),
            "total_mae_model": round(tot_mae_mod, 2),
            "total_mae_vegas": round(tot_mae_mkt, 2),
            "total_bias_model": round(tot_bias_mod, 2),
            "total_bias_vegas": round(tot_bias_mkt, 2),
            "scenario_brier": round(scen_brier, 4),
            "scenario_bss_pct": round(scen_bss, 2),
        },
        "players_overall": {
            "crps_model": round(crps_m_all, 3),
            "crps_no_injuries": round(crps_noinj_all, 3),
            "crps_naive": round(crps_n_all, 3),
            "crps_skill_pct": round(crps_skill_all, 2),
            "mae_p50_model": round(mae_m_all, 2),
            "mae_p50_conditioned": round(mae_c_all, 2),
            "mae_naive": round(mae_n_all, 2),
            "mae_skill_pct": round(mae_skill_all, 2),
            "coverage_80_pct": round(cov_all, 1),
            "below_p10_pct": round(b10_all, 1),
            "above_p90_pct": round(a90_all, 1),
            "bias_p50": round(bias_all, 2),
            "mean_interval_width": round(width_all, 1),
        },
        "by_position": pos_summary,
        "root_causes": root_cause_counts,
        "verdict": verdict,
        "games": game_records,
        "players": player_records,
    }
    out_path.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[GUARDADO] Reporte JSON completo exportado en: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluador estricto Semana 16 vs Baselines y Vegas.")
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--week", type=int, default=16)
    parser.add_argument("--sims", type=int, default=5000)
    parser.add_argument("--refresh", action="store_true", help="Sincroniza nflverse antes de evaluar.")
    args = parser.parse_args()
    run_strict_week_evaluation(season=args.season, week=args.week, refresh=args.refresh, n_sims=args.sims)


if __name__ == "__main__":
    main()