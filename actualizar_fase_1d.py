# Archivo: actualizar_fase_1d.py
"""
Instalador automatico de la Fase 1D — Capa 5 (Compuerta de Auditoria Walk-Forward):
1) src/evaluation/metrics.py: CRPS empirico exacto O(M log M), Brier/Log-Loss multiclase y ValidationGate.
2) src/evaluation/actuals.py: Extractor de resultados reales y escenarios observados desde pbp, schedules y snap_counts.
3) src/evaluation/walk_forward.py: Motor Walk-Forward Point-in-Time, Benchmark Distributivo Base y persistencia JSON.
4) tests/test_layer5_evaluation.py: Suite de pruebas matematicas y de aislamiento temporal de Capa 5.
5) evaluar_walk_forward.py: CLI para auditar semanas reales jugadas de la NFL y congelar el Baseline oficial.
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

if sys.version_info < (3, 10):
    raise SystemExit(
        f"ERROR: Se requiere Python >= 3.10. Detectado: {sys.version.split()[0]}"
    )


def detect_project_root() -> Path:
    cwd = Path.cwd()
    if (cwd / "pyproject.toml").exists() and (cwd / "src" / "contracts").exists():
        return cwd
    if (cwd / "nfl_scenario_engine" / "pyproject.toml").exists():
        return cwd / "nfl_scenario_engine"
    raise SystemExit(
        "ERROR: Ejecuta este script dentro de la carpeta 'nfl_scenario_engine'."
    )


EVAL_METRICS_PY = """
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class GateVerdict:
    approved: bool
    candidate_crps: float
    reference_crps: float
    crps_delta: float
    candidate_scenario_brier: float
    reference_scenario_brier: float
    scenario_brier_delta: float
    reasons: tuple[str, ...]


def compute_empirical_crps(samples: NDArray[np.float64], observed: float) -> float:
    \"\"\"
    Calcula el Continuous Ranked Probability Score (CRPS) exacto de una muestra empirica
    x_1..x_M contra el valor observado y en tiempo O(M log M):
        CRPS(F_M, y) = (1/M) sum |x_i - y| - (1 / M^2) sum_{i=1}^M (2i - M - 1) x_{(i)}
    Si toda la muestra colapsa en un solo punto c, CRPS se reduce exactamente al MAE |c - y|.
    \"\"\"
    clean = samples[~np.isnan(samples)]
    m = int(clean.shape[0])
    obs = float(observed)
    if m == 0:
        return abs(obs)
    x = np.sort(clean.astype(np.float64))
    term1 = float(np.mean(np.abs(x - obs)))
    if m == 1:
        return term1
    idx = np.arange(1, m + 1, dtype=np.float64)
    term2 = float(np.sum((2.0 * idx - float(m) - 1.0) * x)) / float(m * m)
    return max(0.0, term1 - term2)


def compute_batch_crps(
    sample_matrix: NDArray[np.float64],
    observed_vec: NDArray[np.float64],
) -> NDArray[np.float64]:
    \"\"\"Version vectorizada O(N * M log M) para evaluar N jugadores x M simulaciones.\"\"\"
    if sample_matrix.ndim != 2:
        raise ValueError("sample_matrix debe tener forma 2D (n_players, n_sims).")
    n, m = sample_matrix.shape
    if n != int(observed_vec.shape[0]):
        raise ValueError("Dimensiones incompatibles entre sample_matrix y observed_vec.")
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if m == 0:
        return np.asarray(np.abs(observed_vec), dtype=np.float64)

    x = np.sort(sample_matrix.astype(np.float64), axis=1)
    y = observed_vec.astype(np.float64)[:, None]
    term1 = np.asarray(np.mean(np.abs(x - y), axis=1), dtype=np.float64)
    if m == 1:
        return term1
    weights = (2.0 * np.arange(1, m + 1, dtype=np.float64) - float(m) - 1.0) / float(m * m)
    term2 = np.asarray(x @ weights, dtype=np.float64)
    return np.asarray(np.maximum(0.0, term1 - term2), dtype=np.float64)


def compute_binary_brier(prob: float, outcome: bool) -> float:
    p = max(0.0, min(1.0, float(prob)))
    y = 1.0 if outcome else 0.0
    return (p - y) ** 2


def compute_binary_logloss(prob: float, outcome: bool, eps: float = 1e-4) -> float:
    p = max(eps, min(1.0 - eps, float(prob)))
    return -math.log(p) if outcome else -math.log(1.0 - p)


def compute_multiclass_brier(probs: list[float] | tuple[float, ...], actual_index: int) -> float:
    \"\"\"Brier Score multiclase sobre una particion exhaustiva (rango [0.0, 2.0]; menor es mejor).\"\"\"
    if actual_index < 0 or actual_index >= len(probs):
        raise ValueError(f"actual_index={actual_index} fuera de rango para {len(probs)} clases.")
    total = 0.0
    for idx, p in enumerate(probs):
        p_c = max(0.0, min(1.0, float(p)))
        y = 1.0 if idx == actual_index else 0.0
        total += (p_c - y) ** 2
    return total


def compute_multiclass_logloss(
    probs: list[float] | tuple[float, ...],
    actual_index: int,
    eps: float = 1e-4,
) -> float:
    if actual_index < 0 or actual_index >= len(probs):
        raise ValueError(f"actual_index={actual_index} fuera de rango para {len(probs)} clases.")
    p_hit = max(eps, min(1.0 - eps, float(probs[actual_index])))
    return -math.log(p_hit)


def compute_skill_score(model_loss: float, baseline_loss: float) -> float:
    \"\"\"Skill Score estandar: 1 - (Loss_modelo / Loss_baseline). > 0 indica mejora real fuera de muestra.\"\"\"
    if baseline_loss <= 1e-9:
        return 0.0
    return 1.0 - (float(model_loss) / float(baseline_loss))


def evaluate_validation_gate(
    candidate_crps: float,
    reference_crps: float,
    candidate_scenario_brier: float,
    reference_scenario_brier: float,
    crps_tolerance: float = 0.05,
    brier_tolerance: float = 0.003,
) -> GateVerdict:
    \"\"\"
    Compuerta invariante de Capa 5:
    Rechaza cualquier cambio en Capa 1 o Capa 2 que degrade el CRPS global de jugadores
    o el Brier Score de los 5 escenarios mas alla de la tolerancia numerica de muestreo.
    \"\"\"
    crps_delta = float(candidate_crps) - float(reference_crps)
    brier_delta = float(candidate_scenario_brier) - float(reference_scenario_brier)
    reasons: list[str] = []

    if crps_delta > crps_tolerance:
        reasons.append(
            f"RECHAZADO por CRPS: candidato ({candidate_crps:.3f}) empeora referencia "
            f"({reference_crps:.3f}) por +{crps_delta:.3f} yardas (tol: +{crps_tolerance:.3f})."
        )
    if brier_delta > brier_tolerance:
        reasons.append(
            f"RECHAZADO por Brier Escenarios: candidato ({candidate_scenario_brier:.4f}) empeora "
            f"referencia ({reference_scenario_brier:.4f}) por +{brier_delta:.4f} (tol: +{brier_tolerance:.4f})."
        )

    approved = len(reasons) == 0
    if approved:
        reasons.append(
            f"APROBADO: dCRPS={crps_delta:+.3f} yds | dBrier={brier_delta:+.4f} dentro de umbral."
        )

    return GateVerdict(
        approved=approved,
        candidate_crps=round(float(candidate_crps), 4),
        reference_crps=round(float(reference_crps), 4),
        crps_delta=round(crps_delta, 4),
        candidate_scenario_brier=round(float(candidate_scenario_brier), 5),
        reference_scenario_brier=round(float(reference_scenario_brier), 5),
        scenario_brier_delta=round(brier_delta, 5),
        reasons=tuple(reasons),
    )
"""


EVAL_ACTUALS_PY = """
from __future__ import annotations

from dataclasses import dataclass
import polars as pl

from contracts.bundle import AvailabilityOverride
from contracts.regimes import ScoreRegime, classify_score_diff
from models.common import (
    ensure_pbp_indicators,
    normalize_team_abbr,
    polars_norm_team_expr,
    safe_float,
)
from models.m2_usage_shares import INACTIVE_ROSTER_CODES


@dataclass(frozen=True)
class ActualGameOutcome:
    game_id: str
    season: int
    week: int
    home_team: str
    away_team: str
    home_score: int
    away_score: int
    went_to_ot: bool
    home_scenario_bucket: ScoreRegime
    away_scenario_bucket: ScoreRegime


def _empty_actual_player_df() -> pl.DataFrame:
    return pl.DataFrame({
        "gsis_id": pl.Series([], dtype=pl.String),
        "actual_pass_att": pl.Series([], dtype=pl.Int32),
        "actual_completions": pl.Series([], dtype=pl.Int32),
        "actual_passing_yards": pl.Series([], dtype=pl.Float64),
        "actual_passing_tds": pl.Series([], dtype=pl.Int32),
        "actual_targets": pl.Series([], dtype=pl.Int32),
        "actual_receptions": pl.Series([], dtype=pl.Int32),
        "actual_receiving_yards": pl.Series([], dtype=pl.Float64),
        "actual_receiving_tds": pl.Series([], dtype=pl.Int32),
        "actual_carries": pl.Series([], dtype=pl.Int32),
        "actual_rushing_yards": pl.Series([], dtype=pl.Float64),
        "actual_rushing_tds": pl.Series([], dtype=pl.Int32),
    })


def list_completed_games(
    schedules: pl.DataFrame,
    pbp: pl.DataFrame,
    season: int,
    start_week: int,
    end_week: int,
) -> list[ActualGameOutcome]:
    \"\"\"Devuelve los partidos finalizados que cuentan con jugadas cargadas en pbp.parquet.\"\"\"
    if pbp.is_empty():
        return []

    min_s_row = pbp.select(pl.col("season").min().alias("min_s")).to_dicts()[0]
    min_pbp_season = int(min_s_row["min_s"])
    if start_week < 2 and season <= min_pbp_season:
        raise ValueError(
            "Para evaluar Semana 1 se requiere tener la temporada previa en data/canonical/."
        )

    pbp_season = pbp.filter(
        (pl.col("season") == season)
        & (pl.col("week") >= start_week)
        & (pl.col("week") <= end_week)
    )
    if pbp_season.is_empty():
        return []

    pbp_games: set[str] = {str(x) for x in pbp_season["game_id"].drop_nulls().unique().to_list()}
    ot_games: set[str] = set()
    if "qtr" in pbp_season.columns:
        ot_df = pbp_season.filter(pl.col("qtr").cast(pl.Int32, strict=False).fill_null(1) >= 5)
        ot_games = {str(x) for x in ot_df["game_id"].drop_nulls().unique().to_list()}

    sched_sub = (
        schedules
        .filter(
            (pl.col("season") == season)
            & (pl.col("week") >= start_week)
            & (pl.col("week") <= end_week)
        )
        .sort(["week", "game_id"])
    )

    outcomes: list[ActualGameOutcome] = []
    for row in sched_sub.to_dicts():
        gid = str(row.get("game_id") or "")
        if gid not in pbp_games:
            continue

        h_raw = row.get("home_score")
        a_raw = row.get("away_score")
        res_raw = row.get("result")
        if h_raw is None and a_raw is None and res_raw is None:
            continue

        if h_raw is not None and a_raw is not None:
            h_sc = int(round(safe_float(h_raw, 0.0)))
            a_sc = int(round(safe_float(a_raw, 0.0)))
        else:
            diff_val = int(round(safe_float(res_raw, 0.0)))
            h_sc = max(0, 20 + diff_val)
            a_sc = 20

        sched_ot = safe_float(row.get("overtime"), 0.0) >= 1.0
        went_ot = bool(sched_ot or (gid in ot_games) or (h_sc == a_sc))

        h_bucket = ScoreRegime.TIED if went_ot else classify_score_diff(h_sc - a_sc)
        a_bucket = ScoreRegime.TIED if went_ot else classify_score_diff(a_sc - h_sc)

        outcomes.append(
            ActualGameOutcome(
                game_id=gid,
                season=int(row["season"]),
                week=int(row["week"]),
                home_team=normalize_team_abbr(str(row["home_team"])),
                away_team=normalize_team_abbr(str(row["away_team"])),
                home_score=h_sc,
                away_score=a_sc,
                went_to_ot=went_ot,
                home_scenario_bucket=h_bucket,
                away_scenario_bucket=a_bucket,
            )
        )

    return outcomes


def extract_pregame_inactive_overrides(
    rosters_weekly: pl.DataFrame,
    season: int,
    week: int,
    home_team: str,
    away_team: str,
) -> dict[str, AvailabilityOverride]:
    \"\"\"
    Lee exclusivamente la lista oficial pre-kickoff de inactivos (INA/IR/PUP) de la semana del partido.
    No lee ninguna estadistica, snap ni marcador del partido.
    \"\"\"
    req = {"season", "week", "team", "gsis_id", "status"}
    if rosters_weekly.is_empty() or not req.issubset(set(rosters_weekly.columns)):
        return {}

    teams = [normalize_team_abbr(home_team), normalize_team_abbr(away_team)]
    sub = (
        rosters_weekly
        .filter((pl.col("season") == season) & (pl.col("week") == week))
        .with_columns(polars_norm_team_expr("team").alias("team_norm"))
        .filter(
            pl.col("team_norm").is_in(teams)
            & pl.col("gsis_id").is_not_null()
            & (pl.col("gsis_id").cast(pl.String).str.len_chars() >= 4)
        )
    )

    overrides: dict[str, AvailabilityOverride] = {}
    for r in sub.to_dicts():
        st = str(r.get("status") or "ACT").strip().upper()
        if st in INACTIVE_ROSTER_CODES:
            overrides[str(r["gsis_id"])] = AvailabilityOverride(is_active=False)
    return overrides


def extract_game_actual_player_stats(
    pbp: pl.DataFrame,
    snap_counts: pl.DataFrame | None,
    outcome: ActualGameOutcome,
) -> tuple[pl.DataFrame, set[str]]:
    \"\"\"
    Extrae el box-score real observado por gsis_id en un partido finalizado,
    junto con el conjunto de jugadores ofensivos con participacion confirmada (snaps > 0 o >=1 jugada).
    \"\"\"
    g_raw = pbp.filter(
        (pl.col("game_id") == outcome.game_id)
        & pl.col("play_type").is_in(["pass", "run"])
        & (pl.col("qb_kneel").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) == 0.0)
        & (pl.col("qb_spike").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) == 0.0)
        & (pl.col("two_point_attempt").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) == 0.0)
    )

    if g_raw.is_empty():
        return _empty_actual_player_df(), set()

    g_pbp = ensure_pbp_indicators(g_raw.with_columns(pl.lit(False).alias("is_redzone")))
    cols = set(g_pbp.columns)

    if "passer_player_id" in cols:
        pass_yds_col = (
            pl.col("passing_yards").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(pl.col("clean_rec_yards"))
            if "passing_yards" in cols
            else pl.col("clean_rec_yards")
        )
        pass_df = (
            g_pbp
            .filter(
                (pl.col("ind_dropback") > 0.0)
                & (pl.col("ind_sack") == 0.0)
                & (pl.col("ind_scramble") == 0.0)
                & pl.col("passer_player_id").is_not_null()
                & (pl.col("passer_player_id").cast(pl.String) != "")
            )
            .group_by(pl.col("passer_player_id").cast(pl.String).alias("gsis_id"))
            .agg([
                pl.len().cast(pl.Int32).alias("actual_pass_att"),
                pl.col("ind_complete").sum().cast(pl.Int32).alias("actual_completions"),
                (pl.col("ind_complete") * pass_yds_col).sum().cast(pl.Float64).alias("actual_passing_yards"),
                pl.col("ind_pass_td").sum().cast(pl.Int32).alias("actual_passing_tds"),
            ])
        )
    else:
        pass_df = pl.DataFrame({
            "gsis_id": pl.Series([], dtype=pl.String),
            "actual_pass_att": pl.Series([], dtype=pl.Int32),
            "actual_completions": pl.Series([], dtype=pl.Int32),
            "actual_passing_yards": pl.Series([], dtype=pl.Float64),
            "actual_passing_tds": pl.Series([], dtype=pl.Int32),
        })

    rec_df = (
        g_pbp
        .filter(pl.col("ind_targeted_pass") > 0.0)
        .group_by(pl.col("clean_receiver_id").alias("gsis_id"))
        .agg([
            pl.len().cast(pl.Int32).alias("actual_targets"),
            pl.col("ind_complete").sum().cast(pl.Int32).alias("actual_receptions"),
            (pl.col("ind_complete") * pl.col("clean_rec_yards")).sum().cast(pl.Float64).alias("actual_receiving_yards"),
            (pl.col("ind_complete") * pl.col("ind_pass_td")).sum().cast(pl.Int32).alias("actual_receiving_tds"),
        ])
    )

    rush_df = (
        g_pbp
        .filter(
            (pl.col("play_type") == "run")
            & pl.col("clean_rusher_id").is_not_null()
            & (pl.col("clean_rusher_id") != "")
        )
        .group_by(pl.col("clean_rusher_id").alias("gsis_id"))
        .agg([
            pl.len().cast(pl.Int32).alias("actual_carries"),
            pl.col("clean_rush_yards").sum().cast(pl.Float64).alias("actual_rushing_yards"),
            pl.col("ind_rush_td").sum().cast(pl.Int32).alias("actual_rushing_tds"),
        ])
    )

    all_ids_series = pl.concat(
        [
            pass_df.select("gsis_id"),
            rec_df.select("gsis_id"),
            rush_df.select("gsis_id"),
        ],
        how="vertical",
    ).unique()

    merged = (
        all_ids_series
        .join(pass_df, on="gsis_id", how="left")
        .join(rec_df, on="gsis_id", how="left")
        .join(rush_df, on="gsis_id", how="left")
        .with_columns([
            pl.col("actual_pass_att").fill_null(0),
            pl.col("actual_completions").fill_null(0),
            pl.col("actual_passing_yards").fill_null(0.0),
            pl.col("actual_passing_tds").fill_null(0),
            pl.col("actual_targets").fill_null(0),
            pl.col("actual_receptions").fill_null(0),
            pl.col("actual_receiving_yards").fill_null(0.0),
            pl.col("actual_receiving_tds").fill_null(0),
            pl.col("actual_carries").fill_null(0),
            pl.col("actual_rushing_yards").fill_null(0.0),
            pl.col("actual_rushing_tds").fill_null(0),
        ])
    )

    participants: set[str] = {str(x) for x in merged["gsis_id"].to_list()}

    if snap_counts is not None and not snap_counts.is_empty() and "gsis_id" in snap_counts.columns:
        sc_cols = set(snap_counts.columns)
        if "game_id" in sc_cols:
            sc_g = snap_counts.filter(pl.col("game_id") == outcome.game_id)
        elif {"season", "week"}.issubset(sc_cols):
            sc_g = snap_counts.filter(
                (pl.col("season") == outcome.season) & (pl.col("week") == outcome.week)
            )
            if "team" in sc_cols:
                sc_g = sc_g.with_columns(polars_norm_team_expr("team").alias("_tn")).filter(
                    pl.col("_tn").is_in([outcome.home_team, outcome.away_team])
                )
        else:
            sc_g = pl.DataFrame()

        if not sc_g.is_empty():
            snap_col = "offense_snaps" if "offense_snaps" in sc_g.columns else (
                "offense_pct" if "offense_pct" in sc_g.columns else ""
            )
            if snap_col:
                played_df = sc_g.filter(
                    pl.col("gsis_id").is_not_null()
                    & (pl.col("gsis_id") != "")
                    & (pl.col(snap_col).cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) > 0.0)
                )
                for gid_val in played_df["gsis_id"].to_list():
                    participants.add(str(gid_val))

    return merged, participants
"""


EVAL_WALK_FORWARD_PY = """
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any
import numpy as np
from numpy.typing import NDArray
import polars as pl

from contracts.regimes import ALL_REGIMES, ScoreRegime, classify_score_diff
from evaluation.actuals import (
    extract_game_actual_player_stats,
    extract_pregame_inactive_overrides,
    list_completed_games,
)
from evaluation.metrics import (
    GateVerdict,
    compute_binary_brier,
    compute_binary_logloss,
    compute_empirical_crps,
    compute_multiclass_brier,
    compute_multiclass_logloss,
    compute_skill_score,
    evaluate_validation_gate,
)
from models.bundle_builder import build_game_parameter_bundle
from models.common import ensure_pbp_indicators, safe_float
from scenarios.aggregator import attach_exclusive_scenario_bucket, summarize_matchup_macro
from simulator.monte_carlo import run_monte_carlo_simulation


@dataclass(frozen=True)
class PositionCalibrationMetrics:
    position_group: str
    metric_name: str
    n_player_games: int
    crps_model: float
    crps_baseline: float
    crps_skill_score: float
    mae_p50_model: float
    mae_p50_baseline: float
    bias_p50: float
    coverage_p10_p90: float
    exceed_p90_rate: float
    td_brier_model: float


@dataclass(frozen=True)
class ScenarioConditionalGain:
    n_qualified_player_games: int
    unconditional_crps: float
    oracle_scenario_crps: float
    crps_gain_yards: float
    unconditional_mae: float
    oracle_scenario_mae: float


@dataclass(frozen=True)
class WalkForwardReport:
    season: int
    start_week: int
    end_week: int
    n_games: int
    n_sims_per_game: int
    apply_pregame_inactives: bool
    winner_accuracy: float
    winner_brier: float
    winner_logloss: float
    scenario_brier_model: float
    scenario_brier_baseline: float
    scenario_brier_skill: float
    scenario_logloss_model: float
    scenario_logloss_baseline: float
    scenario_predicted_freq: dict[str, float]
    scenario_observed_freq: dict[str, float]
    overall_player_crps: float
    overall_baseline_crps: float
    overall_crps_skill: float
    overall_mae_p50: float
    overall_coverage_80: float
    by_position: tuple[PositionCalibrationMetrics, ...]
    conditional_gain: ScenarioConditionalGain

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json_dict(), indent=2), encoding="utf-8")


def load_saved_report_metrics(path: Path) -> tuple[float, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return float(data["overall_player_crps"]), float(data["scenario_brier_model"])


def _compute_historical_scenario_climatology(
    schedules_pit: pl.DataFrame,
) -> list[float]:
    \"\"\"Distribucion base historica (Point-in-Time) de los 5 escenarios en toda la liga.\"\"\"
    counts: dict[ScoreRegime, float] = {
        ScoreRegime.BLOWOUT_WIN: 4.0,
        ScoreRegime.CLOSE_WIN: 5.0,
        ScoreRegime.TIED: 1.2,
        ScoreRegime.CLOSE_LOSS: 5.0,
        ScoreRegime.BLOWOUT_LOSS: 4.0,
    }
    if not schedules_pit.is_empty() and {"home_score", "away_score"}.issubset(set(schedules_pit.columns)):
        done = schedules_pit.filter(
            pl.col("home_score").is_not_null() & pl.col("away_score").is_not_null()
        )
        for r in done.to_dicts():
            hs = int(round(safe_float(r.get("home_score"), 0.0)))
            as_ = int(round(safe_float(r.get("away_score"), 0.0)))
            ot = safe_float(r.get("overtime"), 0.0) >= 1.0 or (hs == as_)
            if ot:
                counts[ScoreRegime.TIED] += 2.0
            else:
                counts[classify_score_diff(hs - as_)] += 1.0
                counts[classify_score_diff(as_ - hs)] += 1.0
    tot = sum(counts.values())
    return [counts[reg] / tot for reg in ALL_REGIMES]


def _build_naive_player_distributions(
    pbp_pit: pl.DataFrame,
    rosters_pit: pl.DataFrame,
) -> tuple[dict[tuple[str, str], NDArray[np.float64]], dict[tuple[str, str], NDArray[np.float64]]]:
    \"\"\"
    Construye el Benchmark Distributivo Ingenuo Point-in-Time (<= t-1):
    Almacena el historial empirico partido a partido de cada jugador y un pool por posicion,
    sin conocimiento de escenarios, clima, bajas ni defensiva rival.
    \"\"\"
    clean = pbp_pit.filter(
        pl.col("play_type").is_in(["pass", "run"])
        & (pl.col("qb_kneel").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) == 0.0)
        & (pl.col("qb_spike").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) == 0.0)
        & (pl.col("two_point_attempt").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0) == 0.0)
    )
    if clean.is_empty():
        return {}, {}

    ind = ensure_pbp_indicators(clean.with_columns(pl.lit(False).alias("is_redzone")))
    cols = set(ind.columns)

    pos_map: dict[str, str] = {}
    if not rosters_pit.is_empty() and {"gsis_id", "position"}.issubset(set(rosters_pit.columns)):
        for r in rosters_pit.select(["gsis_id", "position"]).drop_nulls().unique(subset=["gsis_id"]).to_dicts():
            p_raw = str(r["position"]).strip().upper()
            pos_map[str(r["gsis_id"])] = "RB" if p_raw in {"HB", "TB", "FB"} else p_raw

    player_hist: dict[tuple[str, str], list[float]] = {}
    pos_pool: dict[tuple[str, str], list[float]] = {}

    if "passer_player_id" in cols:
        p_yds_col = (
            pl.col("passing_yards").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(pl.col("clean_rec_yards"))
            if "passing_yards" in cols
            else pl.col("clean_rec_yards")
        )
        qb_games = (
            ind
            .filter(
                (pl.col("ind_dropback") > 0.0)
                & (pl.col("ind_sack") == 0.0)
                & (pl.col("ind_scramble") == 0.0)
                & pl.col("passer_player_id").is_not_null()
            )
            .group_by(["game_id", pl.col("passer_player_id").cast(pl.String).alias("gsis_id")])
            .agg([
                pl.len().alias("att"),
                (pl.col("ind_complete") * p_yds_col).sum().alias("yds"),
            ])
            .filter(pl.col("att") >= 5)
        )
        for r in qb_games.to_dicts():
            gid = str(r["gsis_id"])
            val = safe_float(r["yds"], 0.0)
            player_hist.setdefault((gid, "passing_yards"), []).append(val)
            pos_pool.setdefault(("QB", "passing_yards"), []).append(val)

    rec_games = (
        ind
        .filter(pl.col("ind_targeted_pass") > 0.0)
        .group_by(["game_id", pl.col("clean_receiver_id").alias("gsis_id")])
        .agg((pl.col("ind_complete") * pl.col("clean_rec_yards")).sum().alias("rec_yds"))
    )
    rush_games = (
        ind
        .filter(
            (pl.col("play_type") == "run")
            & pl.col("clean_rusher_id").is_not_null()
            & (pl.col("clean_rusher_id") != "")
        )
        .group_by(["game_id", pl.col("clean_rusher_id").alias("gsis_id")])
        .agg(pl.col("clean_rush_yards").sum().alias("rush_yds"))
    )

    all_keys = pl.concat(
        [
            rec_games.select(["game_id", "gsis_id"]),
            rush_games.select(["game_id", "gsis_id"]),
        ],
        how="vertical",
    ).unique()

    skill_games = (
        all_keys
        .join(rec_games, on=["game_id", "gsis_id"], how="left")
        .join(rush_games, on=["game_id", "gsis_id"], how="left")
        .with_columns([
            pl.col("rec_yds").fill_null(0.0),
            pl.col("rush_yds").fill_null(0.0),
        ])
    )

    for r in skill_games.to_dicts():
        gid = str(r["gsis_id"])
        rec_y = safe_float(r["rec_yds"], 0.0)
        scrim_y = rec_y + safe_float(r["rush_yds"], 0.0)
        pos = pos_map.get(gid, "WR")
        player_hist.setdefault((gid, "receiving_yards"), []).append(rec_y)
        player_hist.setdefault((gid, "scrimmage_yards"), []).append(scrim_y)
        pos_pool.setdefault((pos, "receiving_yards"), []).append(rec_y)
        pos_pool.setdefault((pos, "scrimmage_yards"), []).append(scrim_y)

    player_arr: dict[tuple[str, str], NDArray[np.float64]] = {
        k: np.array(v, dtype=np.float64) for k, v in player_hist.items()
    }
    rng = np.random.default_rng(2026)
    pos_arr: dict[tuple[str, str], NDArray[np.float64]] = {}
    for k, v in pos_pool.items():
        arr = np.array(v, dtype=np.float64)
        if arr.shape[0] > 400:
            arr = np.asarray(rng.choice(arr, size=400, replace=False), dtype=np.float64)
        pos_arr[k] = arr
    return player_arr, pos_arr


def _get_baseline_ensemble(
    gsis_id: str,
    pos_group: str,
    metric_name: str,
    player_arr: dict[tuple[str, str], NDArray[np.float64]],
    pos_arr: dict[tuple[str, str], NDArray[np.float64]],
) -> NDArray[np.float64]:
    p_hist = player_arr.get((gsis_id, metric_name))
    pool = pos_arr.get((pos_group, metric_name))
    if pool is None or pool.shape[0] == 0:
        fallback = 215.0 if metric_name == "passing_yards" else 35.0
        pool = np.array([fallback * 0.5, fallback, fallback * 1.5], dtype=np.float64)

    if p_hist is None or p_hist.shape[0] == 0:
        return pool
    if p_hist.shape[0] >= 6:
        return p_hist
    weight_rep = max(1, 30 // max(1, int(p_hist.shape[0])))
    tiled_player = np.repeat(p_hist, weight_rep)
    sub_pool = pool[: min(60, int(pool.shape[0]))]
    return np.asarray(np.concatenate([tiled_player, sub_pool]), dtype=np.float64)


def run_walk_forward_backtest(
    pbp: pl.DataFrame,
    schedules: pl.DataFrame,
    rosters_weekly: pl.DataFrame,
    snap_counts: pl.DataFrame | None,
    season: int,
    start_week: int,
    end_week: int,
    n_sims: int = 2_000,
    apply_pregame_inactives: bool = True,
    seed: int = 2026,
) -> WalkForwardReport:
    \"\"\"
    Ejecuta backtesting Walk-Forward estricto semana por semana:
    Para cada semana w en [start_week..end_week], corta todos los datos en w - 1,
    proyecta todos los partidos de la semana w y compara contra la realidad observada.
    \"\"\"
    outcomes = list_completed_games(schedules, pbp, season, start_week, end_week)
    if not outcomes:
        raise ValueError(
            f"No hay partidos finalizados con PBP disponible en temporada {season}, semanas {start_week}..{end_week}."
        )

    weeks_present = sorted({g.week for g in outcomes})

    win_hits: list[float] = []
    win_briers: list[float] = []
    win_loglosses: list[float] = []
    scen_briers_mod: list[float] = []
    scen_briers_base: list[float] = []
    scen_ll_mod: list[float] = []
    scen_ll_base: list[float] = []

    pred_scen_sum: dict[ScoreRegime, float] = {r: 0.0 for r in ALL_REGIMES}
    obs_scen_cnt: dict[ScoreRegime, int] = {r: 0 for r in ALL_REGIMES}
    regime_to_idx = {r: idx for idx, r in enumerate(ALL_REGIMES)}

    records: list[dict[str, Any]] = []
    cond_uncond_crps: list[float] = []
    cond_oracle_crps: list[float] = []
    cond_uncond_mae: list[float] = []
    cond_oracle_mae: list[float] = []

    for wk in weeks_present:
        as_of_s, as_of_w = (season, wk - 1) if wk > 1 else (season - 1, 18)

        pbp_pit_raw = pbp.filter(
            (pl.col("season") < as_of_s)
            | ((pl.col("season") == as_of_s) & (pl.col("week") <= as_of_w))
        )
        sched_pit = schedules.filter(
            (pl.col("season") < as_of_s)
            | ((pl.col("season") == as_of_s) & (pl.col("week") <= as_of_w))
        )
        rosters_pit = rosters_weekly.filter(
            (pl.col("season") < as_of_s)
            | ((pl.col("season") == as_of_s) & (pl.col("week") <= as_of_w))
        )

        clim_probs = _compute_historical_scenario_climatology(sched_pit)
        naive_player_arr, naive_pos_arr = _build_naive_player_distributions(pbp_pit_raw, rosters_pit)

        week_games = [g for g in outcomes if g.week == wk]
        for g_idx, game in enumerate(week_games):
            overrides = (
                extract_pregame_inactive_overrides(
                    rosters_weekly, game.season, game.week, game.home_team, game.away_team
                )
                if apply_pregame_inactives
                else {}
            )

            bundle = build_game_parameter_bundle(
                pbp=pbp_pit_raw,
                schedules=schedules,
                rosters_weekly=rosters_pit,
                snap_counts=snap_counts,
                game_id=game.game_id,
                as_of_season=as_of_s,
                as_of_week=as_of_w,
                overrides=overrides,
            )

            sim_out = run_monte_carlo_simulation(
                bundle=bundle,
                n_sims=n_sims,
                seed=seed + wk * 100 + g_idx,
            )
            macro = summarize_matchup_macro(
                sim_out,
                home_team=bundle.home.team_abbr,
                away_team=bundle.away.team_abbr,
            )

            if game.home_score != game.away_score:
                home_won = game.home_score > game.away_score
                denom_no_tie = max(1e-6, macro.home_win_prob + macro.away_win_prob)
                p_home_cond = macro.home_win_prob / denom_no_tie
                pred_home_win = p_home_cond >= 0.5
                win_hits.append(1.0 if (pred_home_win == home_won) else 0.0)
                win_briers.append(compute_binary_brier(p_home_cond, home_won))
                win_loglosses.append(compute_binary_logloss(p_home_cond, home_won))

            for tm_probs, actual_bucket in [
                (macro.home_scenario_probs, game.home_scenario_bucket),
                (macro.away_scenario_probs, game.away_scenario_bucket),
            ]:
                p_vec = [tm_probs[r] for r in ALL_REGIMES]
                act_idx = regime_to_idx[actual_bucket]
                scen_briers_mod.append(compute_multiclass_brier(p_vec, act_idx))
                scen_briers_base.append(compute_multiclass_brier(clim_probs, act_idx))
                scen_ll_mod.append(compute_multiclass_logloss(p_vec, act_idx))
                scen_ll_base.append(compute_multiclass_logloss(clim_probs, act_idx))
                for r in ALL_REGIMES:
                    pred_scen_sum[r] += tm_probs[r]
                obs_scen_cnt[actual_bucket] += 1

            actual_df, participants = extract_game_actual_player_stats(pbp, snap_counts, game)
            act_map: dict[str, dict[str, Any]] = {
                str(r["gsis_id"]): r for r in actual_df.to_dicts()
            }

            ledger_with_bucket = attach_exclusive_scenario_bucket(sim_out.ledger).with_columns([
                (pl.col("receiving_yards") + pl.col("rushing_yards")).alias("scrimmage_yards"),
                (pl.col("receiving_tds") + pl.col("rushing_tds")).alias("skill_tds"),
            ])

            for tm_bundle, actual_bucket in [
                (bundle.home, game.home_scenario_bucket),
                (bundle.away, game.away_scenario_bucket),
            ]:
                for p_spec in tm_bundle.players:
                    if not p_spec.override.is_active:
                        continue
                    if participants and (p_spec.gsis_id not in participants):
                        continue

                    p_led = ledger_with_bucket.filter(pl.col("gsis_id") == p_spec.gsis_id)
                    if p_led.is_empty():
                        continue

                    act_row = act_map.get(p_spec.gsis_id, {})
                    pos_grp = "RB" if p_spec.position in {"RB", "FB"} else p_spec.position

                    if pos_grp == "QB":
                        metric_col = "passing_yards"
                        obs_val = safe_float(act_row.get("actual_passing_yards"), 0.0)
                        att_arr = p_led["pass_attempts"].to_numpy().astype(np.float64)
                        mean_att = float(np.mean(att_arr))
                        act_att = int(act_row.get("actual_pass_att") or 0)
                        if mean_att < 5.0 and act_att < 5:
                            continue
                        ptd_arr = p_led["passing_tds"].to_numpy().astype(np.float64)
                        sim_td_prob = float(np.mean(ptd_arr >= 1.0))
                        obs_any_td = int(act_row.get("actual_passing_tds") or 0) >= 1
                    elif pos_grp == "RB":
                        metric_col = "scrimmage_yards"
                        obs_val = safe_float(act_row.get("actual_receiving_yards"), 0.0) + safe_float(
                            act_row.get("actual_rushing_yards"), 0.0
                        )
                        std_arr = p_led["skill_tds"].to_numpy().astype(np.float64)
                        sim_td_prob = float(np.mean(std_arr >= 1.0))
                        obs_any_td = (
                            int(act_row.get("actual_receiving_tds") or 0)
                            + int(act_row.get("actual_rushing_tds") or 0)
                        ) >= 1
                    else:
                        metric_col = "receiving_yards"
                        obs_val = safe_float(act_row.get("actual_receiving_yards"), 0.0)
                        std_arr = p_led["skill_tds"].to_numpy().astype(np.float64)
                        sim_td_prob = float(np.mean(std_arr >= 1.0))
                        obs_any_td = (
                            int(act_row.get("actual_receiving_tds") or 0)
                            + int(act_row.get("actual_rushing_tds") or 0)
                        ) >= 1

                    samples = p_led[metric_col].to_numpy().astype(np.float64)
                    base_samples = _get_baseline_ensemble(
                        p_spec.gsis_id, pos_grp, metric_col, naive_player_arr, naive_pos_arr
                    )

                    crps_m = compute_empirical_crps(samples, obs_val)
                    crps_b = compute_empirical_crps(base_samples, obs_val)
                    p10 = float(np.quantile(samples, 0.10))
                    p50 = float(np.quantile(samples, 0.50))
                    p90 = float(np.quantile(samples, 0.90))
                    base_p50 = float(np.quantile(base_samples, 0.50))

                    records.append({
                        "pos_group": pos_grp,
                        "metric_name": metric_col,
                        "crps_m": crps_m,
                        "crps_b": crps_b,
                        "mae_m": abs(p50 - obs_val),
                        "mae_b": abs(base_p50 - obs_val),
                        "bias": p50 - obs_val,
                        "in_80": 1.0 if (p10 <= obs_val <= p90) else 0.0,
                        "gt_p90": 1.0 if (obs_val > p90) else 0.0,
                        "td_brier": compute_binary_brier(sim_td_prob, obs_any_td),
                    })

                    cond_df = p_led.filter(pl.col("scenario_bucket") == actual_bucket.value)
                    if cond_df.height >= 25:
                        c_samples = cond_df[metric_col].to_numpy().astype(np.float64)
                        c_p50 = float(np.quantile(c_samples, 0.50))
                        cond_uncond_crps.append(crps_m)
                        cond_oracle_crps.append(compute_empirical_crps(c_samples, obs_val))
                        cond_uncond_mae.append(abs(p50 - obs_val))
                        cond_oracle_mae.append(abs(c_p50 - obs_val))

    if not records:
        raise ValueError("No se pudieron emparejar jugadores activos con estadisticas reales.")

    pos_summaries: list[PositionCalibrationMetrics] = []
    metric_by_pos = {
        "QB": "passing_yards",
        "RB": "scrimmage_yards",
        "WR": "receiving_yards",
        "TE": "receiving_yards",
    }
    for pg in ("QB", "RB", "WR", "TE"):
        sub_recs = [r for r in records if r["pos_group"] == pg]
        if not sub_recs:
            continue
        cm = float(np.mean([float(r["crps_m"]) for r in sub_recs]))
        cb = float(np.mean([float(r["crps_b"]) for r in sub_recs]))
        pos_summaries.append(
            PositionCalibrationMetrics(
                position_group=pg,
                metric_name=metric_by_pos[pg],
                n_player_games=len(sub_recs),
                crps_model=round(cm, 3),
                crps_baseline=round(cb, 3),
                crps_skill_score=round(compute_skill_score(cm, cb), 4),
                mae_p50_model=round(float(np.mean([float(r["mae_m"]) for r in sub_recs])), 3),
                mae_p50_baseline=round(float(np.mean([float(r["mae_b"]) for r in sub_recs])), 3),
                bias_p50=round(float(np.mean([float(r["bias"]) for r in sub_recs])), 3),
                coverage_p10_p90=round(float(np.mean([float(r["in_80"]) for r in sub_recs])) * 100.0, 2),
                exceed_p90_rate=round(float(np.mean([float(r["gt_p90"]) for r in sub_recs])) * 100.0, 2),
                td_brier_model=round(float(np.mean([float(r["td_brier"]) for r in sub_recs])), 4),
            )
        )

    ov_crps_m = float(np.mean([float(r["crps_m"]) for r in records]))
    ov_crps_b = float(np.mean([float(r["crps_b"]) for r in records]))
    sc_brier_m = float(np.mean(scen_briers_mod))
    sc_brier_b = float(np.mean(scen_briers_base))
    n_team_games = float(max(1, 2 * len(outcomes)))

    u_c = float(np.mean(cond_uncond_crps)) if cond_uncond_crps else ov_crps_m
    o_c = float(np.mean(cond_oracle_crps)) if cond_oracle_crps else ov_crps_m
    u_m = float(np.mean(cond_uncond_mae)) if cond_uncond_mae else 0.0
    o_m = float(np.mean(cond_oracle_mae)) if cond_oracle_mae else 0.0

    return WalkForwardReport(
        season=season,
        start_week=start_week,
        end_week=end_week,
        n_games=len(outcomes),
        n_sims_per_game=n_sims,
        apply_pregame_inactives=apply_pregame_inactives,
        winner_accuracy=round(float(np.mean(win_hits)) * 100.0, 2) if win_hits else 0.0,
        winner_brier=round(float(np.mean(win_briers)), 4) if win_briers else 0.25,
        winner_logloss=round(float(np.mean(win_loglosses)), 4) if win_loglosses else 0.693,
        scenario_brier_model=round(sc_brier_m, 4),
        scenario_brier_baseline=round(sc_brier_b, 4),
        scenario_brier_skill=round(compute_skill_score(sc_brier_m, sc_brier_b), 4),
        scenario_logloss_model=round(float(np.mean(scen_ll_mod)), 4),
        scenario_logloss_baseline=round(float(np.mean(scen_ll_base)), 4),
        scenario_predicted_freq={
            r.value: round((pred_scen_sum[r] / n_team_games) * 100.0, 2) for r in ALL_REGIMES
        },
        scenario_observed_freq={
            r.value: round((float(obs_scen_cnt[r]) / n_team_games) * 100.0, 2) for r in ALL_REGIMES
        },
        overall_player_crps=round(ov_crps_m, 3),
        overall_baseline_crps=round(ov_crps_b, 3),
        overall_crps_skill=round(compute_skill_score(ov_crps_m, ov_crps_b), 4),
        overall_mae_p50=round(float(np.mean([float(r["mae_m"]) for r in records])), 3),
        overall_coverage_80=round(float(np.mean([float(r["in_80"]) for r in records])) * 100.0, 2),
        by_position=tuple(pos_summaries),
        conditional_gain=ScenarioConditionalGain(
            n_qualified_player_games=len(cond_uncond_crps),
            unconditional_crps=round(u_c, 3),
            oracle_scenario_crps=round(o_c, 3),
            crps_gain_yards=round(u_c - o_c, 3),
            unconditional_mae=round(u_m, 3),
            oracle_scenario_mae=round(o_m, 3),
        ),
    )


def check_report_against_saved_baseline(
    report: WalkForwardReport,
    baseline_json_path: Path,
    crps_tolerance: float = 0.05,
    brier_tolerance: float = 0.003,
) -> GateVerdict:
    ref_crps, ref_brier = load_saved_report_metrics(baseline_json_path)
    return evaluate_validation_gate(
        candidate_crps=report.overall_player_crps,
        reference_crps=ref_crps,
        candidate_scenario_brier=report.scenario_brier_model,
        reference_scenario_brier=ref_brier,
        crps_tolerance=crps_tolerance,
        brier_tolerance=brier_tolerance,
    )
"""


TEST_LAYER5_PY = """
from __future__ import annotations

from pathlib import Path
import numpy as np
import polars as pl
import pytest

from evaluation.metrics import (
    compute_batch_crps,
    compute_empirical_crps,
    compute_multiclass_brier,
    evaluate_validation_gate,
)
from evaluation.walk_forward import (
    check_report_against_saved_baseline,
    run_walk_forward_backtest,
)


def test_crps_exact_identities_and_batch_parity() -> None:
    det = np.full(500, 62.5, dtype=np.float64)
    assert pytest.approx(compute_empirical_crps(det, 80.0), abs=1e-9) == 17.5

    rng = np.random.default_rng(42)
    dist = np.asarray(rng.normal(62.5, 16.0, size=2_000), dtype=np.float64)
    assert compute_empirical_crps(dist, 80.0) < 17.5

    mat = np.asarray(rng.gamma(2.0, 15.0, size=(12, 400)), dtype=np.float64)
    obs = np.asarray(rng.gamma(2.0, 15.0, size=12), dtype=np.float64)
    batch_vals = compute_batch_crps(mat, obs)
    for idx in range(12):
        assert pytest.approx(float(batch_vals[idx]), abs=1e-11) == compute_empirical_crps(
            mat[idx], float(obs[idx])
        )


def test_validation_gate_rejects_degraded_model() -> None:
    ok_verdict = evaluate_validation_gate(
        candidate_crps=14.10,
        reference_crps=14.25,
        candidate_scenario_brier=0.610,
        reference_scenario_brier=0.615,
    )
    assert ok_verdict.approved

    bad_verdict = evaluate_validation_gate(
        candidate_crps=14.85,
        reference_crps=14.25,
        candidate_scenario_brier=0.612,
        reference_scenario_brier=0.615,
    )
    assert not bad_verdict.approved
    assert "RECHAZADO por CRPS" in bad_verdict.reasons[0]
    assert compute_multiclass_brier([1.0, 0.0, 0.0, 0.0, 0.0], 0) == 0.0


def test_walk_forward_backtest_end_to_end_and_json_gate(tmp_path: Path) -> None:
    schedules = pl.DataFrame({
        "game_id": ["2026_14_BUF_KC", "2026_15_BUF_KC"],
        "season": [2026, 2026],
        "week": [14, 15],
        "home_team": ["KC", "KC"],
        "away_team": ["BUF", "BUF"],
        "home_score": [27, 31],
        "away_score": [20, 17],
        "result": [7, 14],
        "overtime": [0, 0],
        "roof": ["outdoors", "outdoors"],
        "wind": [5.0, 8.0],
        "temp": [48.0, 42.0],
        "spread_line": [3.0, 6.5],
        "total_line": [47.5, 48.0],
    })

    rosters = pl.DataFrame({
        "season": [2026] * 20,
        "week": [14] * 10 + [15] * 10,
        "team": ["KC", "KC", "KC", "KC", "KC", "BUF", "BUF", "BUF", "BUF", "BUF"] * 2,
        "gsis_id": [
            "00-KCQB1", "00-KCRB1", "00-KCRB2", "00-KCWR1", "00-KCTE1",
            "00-BFQB1", "00-BFRB1", "00-BFRB2", "00-BFWR1", "00-BFTE1",
        ] * 2,
        "full_name": [
            "KC QB", "KC RB1", "KC RB2", "KC WR1", "KC TE1",
            "BUF QB", "BUF RB1", "BUF RB2", "BUF WR1", "BUF TE1",
        ] * 2,
        "position": ["QB", "RB", "RB", "WR", "TE", "QB", "RB", "RB", "WR", "TE"] * 2,
        "status": ["ACT"] * 20,
    })

    rows: list[dict[str, object]] = []
    play_id = 1
    for wk, gid in [(14, "2026_14_BUF_KC"), (15, "2026_15_BUF_KC")]:
        for team, opp, qb, rb1, rb2, wr1, te1, sdiff in [
            ("KC", "BUF", "00-KCQB1", "00-KCRB1", "00-KCRB2", "00-KCWR1", "00-KCTE1", 10),
            ("BUF", "KC", "00-BFQB1", "00-BFRB1", "00-BFRB2", "00-BFWR1", "00-BFTE1", -10),
        ]:
            for i in range(45):
                is_pass = i < (18 if sdiff > 0 else 30)
                rows.append({
                    "game_id": gid,
                    "play_id": play_id,
                    "drive": 1 + (i // 8),
                    "qtr": 1 + (i // 12),
                    "season": 2026,
                    "week": wk,
                    "posteam": team,
                    "defteam": opp,
                    "play_type": "pass" if is_pass else "run",
                    "qb_dropback": 1 if is_pass else 0,
                    "sack": 0,
                    "qb_scramble": 0,
                    "qb_kneel": 0,
                    "qb_spike": 0,
                    "two_point_attempt": 0,
                    "complete_pass": 1 if (is_pass and i % 3 != 0) else 0,
                    "yards_gained": 10.5 if (is_pass and i % 3 != 0) else (0.0 if is_pass else 4.4),
                    "pass_touchdown": 1 if (is_pass and i == 4) else 0,
                    "rush_touchdown": 1 if ((not is_pass) and i == 25) else 0,
                    "score_differential": sdiff,
                    "roof": "outdoors",
                    "wind": 6.0,
                    "yardline_100": 14 if i in {4, 25} else 55,
                    "game_seconds_remaining": max(10.0, 3600.0 - float(i) * 26.0),
                    "passer_player_id": qb if is_pass else None,
                    "receiver_player_id": (wr1 if i % 2 == 0 else te1) if is_pass else None,
                    "rusher_player_id": None if is_pass else (rb1 if i % 4 != 0 else rb2),
                })
                play_id += 1

    pbp = pl.DataFrame(rows)

    report = run_walk_forward_backtest(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        snap_counts=None,
        season=2026,
        start_week=15,
        end_week=15,
        n_sims=400,
        seed=99,
    )
    assert report.n_games == 1
    assert report.overall_player_crps > 0.0
    assert len(report.by_position) >= 3

    baseline_file = tmp_path / "baseline_v1.json"
    report.save_json(baseline_file)
    verdict = check_report_against_saved_baseline(report, baseline_file)
    assert verdict.approved
"""


EVALUAR_WALK_FORWARD_CLI = """
# Archivo: evaluar_walk_forward.py
\"\"\"
Compuerta de Auditoria Walk-Forward (Capa 5 — Fase 1D).
Evalua el motor completo (Capas 1 a 4) fuera de muestra sobre semanas reales ya finalizadas,
comparando las distribuciones proyectadas contra resultados reales y contra un Benchmark Base.
\"\"\"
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
    print(f"\\n{'#' * 98}")
    print(
        f" AUDITORIA WALK-FORWARD FUERA DE MUESTRA (CAPA 5) | Temporada {rep.season}, "
        f"Semanas {rep.start_week} a {rep.end_week}"
    )
    print(
        f" Partidos reales evaluados: {rep.n_games} | Sims/partido: {rep.n_sims_per_game:,} | "
        f"Tiempo: {elapsed:.2f}s | Inactivos pre-partido: {rep.apply_pregame_inactives}"
    )
    print(f"{'#' * 98}")

    print("\\n1. CALIBRACION MACRO Y DE LOS 5 ESCENARIOS DE PARTIDO (Equipo-Partido)")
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

    print("\\n  TABLA DE CONFIABILIDAD DE ESCENARIOS (% Probabilidad Proyectada vs % Frecuencia Real):")
    print(f"  {'Escenario':<20} | {'% Proyectado':>14} | {'% Observado Real':>16} | {'Desviacion':>12}")
    print("  " + "-" * 72)
    for reg in ALL_REGIMES:
        p_val = rep.scenario_predicted_freq[reg.value]
        o_val = rep.scenario_observed_freq[reg.value]
        diff = p_val - o_val
        print(f"  {reg.value:<20} | {p_val:>13.1f}% | {o_val:>15.1f}% | {diff:>+11.1f}%")

    print("\\n2. PRECISION PROBABILISTICA POR POSICION (Modelo Monte Carlo vs Benchmark Historico Base)")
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
    print("\\n3. VALOR REAL DEL CONDICIONAMIENTO POR ESCENARIO (Proyeccion Global vs Escenario Realizado)")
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
        print(f"\\n[BASELINE GUARDADO] Referencia oficial congelada en: {baseline_path}")

    if args.check_gate:
        if not baseline_path.exists():
            raise SystemExit(
                f"No existe baseline para esta ventana en {baseline_path}. Corre primero con --save-baseline."
            )
        verdict = check_report_against_saved_baseline(report, baseline_path)
        print(f"\\n[COMPUERTA DE VALIDACION CAPA 5] Estado: {'APROBADO' if verdict.approved else 'RECHAZADO'}")
        for msg in verdict.reasons:
            print(f"  -> {msg}")
        if not verdict.approved:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
"""


FILES_TO_WRITE: dict[str, str] = {
    "src/evaluation/metrics.py": EVAL_METRICS_PY,
    "src/evaluation/actuals.py": EVAL_ACTUALS_PY,
    "src/evaluation/walk_forward.py": EVAL_WALK_FORWARD_PY,
    "tests/test_layer5_evaluation.py": TEST_LAYER5_PY,
    "evaluar_walk_forward.py": EVALUAR_WALK_FORWARD_CLI,
}


def main() -> None:
    root = detect_project_root()
    for rel_path, content in FILES_TO_WRITE.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        clean_text = textwrap.dedent(content).lstrip("\n")
        target.write_text(clean_text, encoding="utf-8")
        print(f"  [INSTALADO] {target.relative_to(root)}")

    print(f"\n[EXITO] Fase 1D (Capa 5: Auditoria Walk-Forward + ValidationGate) instalada en: {root}")


if __name__ == "__main__":
    main()