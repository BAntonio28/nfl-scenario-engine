# Archivo: actualizar_iteracion_3b.py
"""
Instalador automatico de la Iteracion 3B (Paralelizacion Multi-Nucleo Numba + Reporte Oficial de Lesiones + Afinacion WR/RB):
Mantiene 100% intactos los contratos en src/contracts/ y actualiza:
1) src/models/injury_report.py: Lector Point-in-Time de injuries.parquet que traduce estatus oficiales NFL
   (Out, Doubtful, Questionable + DNP/Limited/Full y filtro de Descanso de Veteranos) a AvailabilityOverride.
2) src/models/lgbm_models.py + src/models/m3_efficiency.py: Pre-agregacion semanal O(1) de estadisticas por jugador
   (elimina cientos de escaneos repetidos sobre las ~80,000 jugadas durante el backtest).
3) src/models/m2_usage_shares.py: Ventana corta adaptativa (estabilidad 82% para titulares fijos + captura rapida
   de quiebres reales de rol), recuperando precision en WR sin perder deteccion de nuevos titulares.
4) src/simulator/monte_carlo.py: Kernel Monte Carlo paralelo multi-nucleo (numba.prange) con PRNG determinista de 63 bits
   por simulacion (100% reproducible sin contencion de hilos), ensamblado rapido de Series Polars y calibracion de
   cobertura P10-P90 en RB.
5) app_dashboard.py: Integracion interactiva del reporte oficial de lesiones pre-partido (activo por defecto en juegos PROX)
   combinable con ajustes manuales.
6) tests/test_iter3b_parallel_and_injuries.py: Pruebas unitarias de determinismo paralelo y traduccion de lesiones NFL.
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


INJURY_REPORT_PY = """
from __future__ import annotations

from dataclasses import dataclass
import polars as pl

from contracts.bundle import AvailabilityOverride
from models.common import normalize_team_abbr, polars_norm_team_expr


@dataclass(frozen=True)
class InjuryReportEntry:
    gsis_id: str
    team_abbr: str
    full_name: str
    position: str
    report_status: str
    practice_status: str
    primary_injury: str
    suggested_override: AvailabilityOverride
    summary_note: str


_OUT_STATUSES: set[str] = {
    "OUT",
    "INACTIVE",
    "IR",
    "INJURED RESERVE",
    "PUP",
    "SUSPENDED",
    "NFI",
}


def _is_veteran_rest(primary_injury: str) -> bool:
    low = primary_injury.strip().lower()
    if not low:
        return False
    return ("rest" in low) or ("not injury related" in low) or (low == "nir")


def _classify_injury_override(
    report_status: str,
    practice_status: str,
    primary_injury: str,
    team_has_final_designations: bool,
    treat_doubtful_as_out: bool,
    include_midweek_dnp: bool,
) -> tuple[AvailabilityOverride | None, str]:
    rep_up = report_status.strip().upper()
    prac_low = practice_status.strip().lower()
    is_rest = _is_veteran_rest(primary_injury)

    if rep_up in _OUT_STATUSES:
        return AvailabilityOverride(is_active=False), "Baja Oficial (OUT)"

    if rep_up == "DOUBTFUL":
        if treat_doubtful_as_out:
            return AvailabilityOverride(is_active=False), "Dudoso -> Proyectado Baja (DOUBTFUL)"
        return (
            AvailabilityOverride(
                is_active=True,
                snap_cap_share=0.35,
                efficiency_multiplier=0.82,
            ),
            "Dudoso Limitado Severo (35% cuota)",
        )

    if rep_up == "QUESTIONABLE":
        if is_rest:
            return (
                AvailabilityOverride(
                    is_active=True,
                    snap_cap_share=1.0,
                    efficiency_multiplier=1.0,
                ),
                "Cuestionable por Descanso Veterano (100%)",
            )
        if ("did not participate" in prac_low) or (prac_low == "dnp") or ("out" in prac_low):
            return (
                AvailabilityOverride(
                    is_active=True,
                    snap_cap_share=0.72,
                    efficiency_multiplier=0.90,
                ),
                "Cuestionable + Sin Practica/DNP (72% cuota, 90% efic.)",
            )
        if "limited" in prac_low:
            return (
                AvailabilityOverride(
                    is_active=True,
                    snap_cap_share=0.86,
                    efficiency_multiplier=0.95,
                ),
                "Cuestionable + Practica Limitada (86% cuota, 95% efic.)",
            )
        return (
            AvailabilityOverride(
                is_active=True,
                snap_cap_share=0.94,
                efficiency_multiplier=0.97,
            ),
            "Cuestionable + Practica Completa (94% cuota, 97% efic.)",
        )

    # Entre miercoles y jueves (para juegos de domingo/lunes) aun no existe report_status final:
    # si el equipo aun no publica etiquetas finales y un jugador no entreno (DNP no por descanso),
    # aplicamos precaucion moderada opcional. Si ya hay etiquetas finales y report_status esta vacio,
    # significa que el jugador fue dado de alta del reporte oficial (100% sano).
    if (not team_has_final_designations) and include_midweek_dnp and (not is_rest):
        if ("did not participate" in prac_low) or (prac_low == "dnp"):
            return (
                AvailabilityOverride(
                    is_active=True,
                    snap_cap_share=0.85,
                    efficiency_multiplier=0.94,
                ),
                "DNP Entre Semana (Previo a reporte final: 85% cuota)",
            )

    return None, ""


def extract_game_injury_report(
    injuries_df: pl.DataFrame | None,
    season: int,
    week: int,
    home_team: str,
    away_team: str,
    treat_doubtful_as_out: bool = True,
    include_midweek_dnp: bool = True,
) -> list[InjuryReportEntry]:
    \"\"\"
    Extrae entradas del reporte oficial de lesiones estrictamente para (season, week)
    sin leer jamas semanas futuras.
    \"\"\"
    if injuries_df is None or injuries_df.is_empty():
        return []

    cols = set(injuries_df.columns)
    if not {"season", "week", "team", "gsis_id"}.issubset(cols):
        return []

    h_norm = normalize_team_abbr(home_team)
    a_norm = normalize_team_abbr(away_team)

    sub = (
        injuries_df
        .filter(
            (pl.col("season") == season)
            & (pl.col("week") == week)
            & pl.col("gsis_id").is_not_null()
            & (pl.col("gsis_id").cast(pl.String).str.len_chars() >= 4)
        )
        .with_columns(polars_norm_team_expr("team").alias("team_norm"))
        .filter(pl.col("team_norm").is_in([h_norm, a_norm]))
    )
    if sub.is_empty():
        return []

    if "date_modified" in cols:
        sub = sub.sort("date_modified")
    sub = sub.unique(subset=["gsis_id"], keep="last")

    rows = sub.to_dicts()
    teams_with_final: set[str] = set()
    for r in rows:
        rep_s = str(r.get("report_status") or "").strip()
        if rep_s:
            teams_with_final.add(str(r["team_norm"]))

    entries: list[InjuryReportEntry] = []
    for r in rows:
        gid = str(r["gsis_id"]).strip()
        tm = str(r["team_norm"])
        fname = str(
            r.get("full_name")
            or f"{r.get('first_name') or ''} {r.get('last_name') or ''}".strip()
            or gid
        ).strip()
        pos = str(r.get("position") or "").strip().upper()
        rep_status = str(r.get("report_status") or "").strip()
        prac_status = str(r.get("practice_status") or "").strip()
        prim_inj = str(
            r.get("report_primary_injury")
            or r.get("practice_primary_injury")
            or ""
        ).strip()

        ov, note = _classify_injury_override(
            report_status=rep_status,
            practice_status=prac_status,
            primary_injury=prim_inj,
            team_has_final_designations=(tm in teams_with_final),
            treat_doubtful_as_out=treat_doubtful_as_out,
            include_midweek_dnp=include_midweek_dnp,
        )
        if ov is None:
            continue

        entries.append(
            InjuryReportEntry(
                gsis_id=gid,
                team_abbr=tm,
                full_name=fname,
                position=pos,
                report_status=rep_status if rep_status else "Pre-Reporte",
                practice_status=prac_status if prac_status else "N/D",
                primary_injury=prim_inj if prim_inj else "No especificada",
                suggested_override=ov,
                summary_note=note,
            )
        )

    def _sort_key(item: InjuryReportEntry) -> tuple[int, str, str]:
        rank = 0 if (not item.suggested_override.is_active) else (1 if item.suggested_override.snap_cap_share < 1.0 else 2)
        return (rank, item.team_abbr, item.full_name)

    return sorted(entries, key=_sort_key)


def build_auto_injury_overrides(
    entries: list[InjuryReportEntry],
    include_questionable: bool = True,
) -> dict[str, AvailabilityOverride]:
    out: dict[str, AvailabilityOverride] = {}
    for e in entries:
        if (not e.suggested_override.is_active) or include_questionable:
            if e.suggested_override.is_active and e.suggested_override.snap_cap_share >= 0.999 and e.suggested_override.efficiency_multiplier >= 0.999:
                continue
            out[e.gsis_id] = e.suggested_override
    return out


def merge_injury_and_manual_overrides(
    auto_overrides: dict[str, AvailabilityOverride],
    manual_overrides: dict[str, AvailabilityOverride],
) -> dict[str, AvailabilityOverride]:
    \"\"\"Combina overrides automaticos del reporte oficial con overrides manuales (el usuario siempre tiene prioridad).\"\"\"
    merged = dict(auto_overrides)
    merged.update(manual_overrides)
    return merged
"""


LGBM_MODELS_V3B = """
from __future__ import annotations

from dataclasses import dataclass, field
import importlib
from typing import Any
import numpy as np
from numpy.typing import NDArray
import polars as pl

from contracts.bundle import GameContextMeta
from contracts.regimes import ALL_REGIMES, ScoreRegime
from models.common import (
    clamp,
    ensure_pbp_indicators,
    inv_logit,
    logit,
    polars_norm_team_expr,
    safe_float,
)

CANONICAL_REGIME_SITUATIONS: dict[ScoreRegime, tuple[tuple[float, float, float, float, float, float, float], ...]] = {
    ScoreRegime.BLOWOUT_WIN: (
        (14.0, 1600.0, 3.0, 1.0, 10.0, 68.0, 0.42),
        (13.0, 1100.0, 3.0, 2.0, 6.0, 55.0, 0.33),
        (17.0, 550.0, 4.0, 3.0, 5.0, 45.0, 0.25),
    ),
    ScoreRegime.CLOSE_WIN: (
        (4.0, 2400.0, 2.0, 1.0, 10.0, 70.0, 0.40),
        (6.0, 1300.0, 3.0, 2.0, 7.0, 52.0, 0.35),
        (3.0, 500.0, 4.0, 3.0, 6.0, 42.0, 0.25),
    ),
    ScoreRegime.TIED: (
        (0.0, 3100.0, 1.0, 1.0, 10.0, 75.0, 0.42),
        (0.0, 2100.0, 2.0, 2.0, 7.0, 56.0, 0.33),
        (0.0, 1200.0, 3.0, 3.0, 6.0, 44.0, 0.25),
    ),
    ScoreRegime.CLOSE_LOSS: (
        (-4.0, 2300.0, 2.0, 1.0, 10.0, 72.0, 0.38),
        (-6.0, 1200.0, 3.0, 2.0, 7.0, 54.0, 0.34),
        (-5.0, 420.0, 4.0, 3.0, 7.0, 46.0, 0.28),
    ),
    ScoreRegime.BLOWOUT_LOSS: (
        (-14.0, 1600.0, 3.0, 1.0, 10.0, 74.0, 0.38),
        (-13.0, 950.0, 4.0, 2.0, 8.0, 58.0, 0.34),
        (-17.0, 420.0, 4.0, 3.0, 8.0, 48.0, 0.28),
    ),
}

POS_CODE_MAP: dict[str, float] = {
    "WR": 1.0,
    "TE": 2.0,
    "RB": 3.0,
    "FB": 3.0,
    "QB": 1.65,
}

ROSTER_SLIM_COLS: tuple[str, ...] = (
    "season",
    "week",
    "team",
    "gsis_id",
    "full_name",
    "player_name",
    "position",
    "status",
    "depth_chart_position",
)

SNAP_SLIM_COLS: tuple[str, ...] = (
    "game_id",
    "season",
    "week",
    "team",
    "gsis_id",
    "offense_snaps",
    "offense_pct",
)


def _norm_pos_bucket(raw_pos: str) -> str:
    p = raw_pos.strip().upper()
    if p in {"RB", "FB", "HB", "TB"}:
        return "RB"
    if p == "TE":
        return "TE"
    if p == "QB":
        return "QB"
    return "WR"


@dataclass(frozen=True)
class WeeklyModelContext:
    as_of_season: int
    as_of_week: int
    pbp_ready: pl.DataFrame
    lgbm_enabled: bool
    pass_call_booster: Any
    catch_prob_booster: Any
    yards_per_catch_booster: Any
    team_proe_all: dict[str, float]
    team_proe_by_regime: dict[tuple[str, str], tuple[float, float]]
    qb_cpoe_map: dict[str, tuple[float, float]]
    qb_yoe_map: dict[str, tuple[float, float]]
    rec_croe_map: dict[str, tuple[float, float]]
    rec_yoe_map: dict[str, tuple[float, float]]
    pbp_by_off_team: dict[str, pl.DataFrame] = field(default_factory=dict)
    pbp_by_def_team: dict[str, pl.DataFrame] = field(default_factory=dict)
    rosters_by_team: dict[str, pl.DataFrame] = field(default_factory=dict)
    snaps_by_team: dict[str, pl.DataFrame] = field(default_factory=dict)
    league_m1_all: dict[str, Any] = field(default_factory=dict)
    league_m1_by_reg: dict[str, dict[str, Any]] = field(default_factory=dict)
    league_m4_agg: dict[str, Any] = field(default_factory=dict)
    player_pos_bucket: dict[str, str] = field(default_factory=dict)
    league_pos_def_rates: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    # Cache semanal O(1) de estadisticas individuales para M3 (evita 528 escaneos completos en backtest)
    rec_stats_by_player: dict[str, dict[str, Any]] = field(default_factory=dict)
    qb_stats_by_player: dict[str, dict[str, Any]] = field(default_factory=dict)
    rush_stats_by_player: dict[str, dict[str, Any]] = field(default_factory=dict)
    team_hist_qb_pass_agg: dict[str, dict[str, Any]] = field(default_factory=dict)

    def predict_expected_pass_rate(self, regime: ScoreRegime, context: GameContextMeta) -> float:
        if not self.lgbm_enabled or self.pass_call_booster is None:
            defaults = {
                ScoreRegime.BLOWOUT_WIN: 0.45,
                ScoreRegime.CLOSE_WIN: 0.55,
                ScoreRegime.TIED: 0.57,
                ScoreRegime.CLOSE_LOSS: 0.65,
                ScoreRegime.BLOWOUT_LOSS: 0.74,
            }
            return defaults[regime]

        dome_f = 1.0 if context.is_dome else 0.0
        wind_f = 0.0 if context.is_dome else float(context.wind_mph)
        hw_f = 1.0 if ((not context.is_dome) and wind_f >= 15.0) else 0.0

        sits = CANONICAL_REGIME_SITUATIONS[regime]
        feats = np.zeros((len(sits), 9), dtype=np.float32)
        weights = np.zeros(len(sits), dtype=np.float64)
        for idx, (sdiff, srem, qtr, dn, ytg, yl, w) in enumerate(sits):
            feats[idx, 0] = sdiff
            feats[idx, 1] = srem
            feats[idx, 2] = qtr
            feats[idx, 3] = dn
            feats[idx, 4] = ytg
            feats[idx, 5] = yl
            feats[idx, 6] = dome_f
            feats[idx, 7] = wind_f
            feats[idx, 8] = hw_f
            weights[idx] = w

        raw_pred = np.asarray(self.pass_call_booster.predict(feats), dtype=np.float64)
        return clamp(float(np.sum(raw_pred * weights) / np.sum(weights)), 0.22, 0.86)

    def predict_contextual_catch_and_ypc(
        self,
        position: str,
        regime: ScoreRegime,
        context: GameContextMeta,
    ) -> tuple[float, float]:
        pos_defaults = {
            "WR": (0.625, 12.5),
            "TE": (0.685, 10.5),
            "RB": (0.765, 7.7),
            "FB": (0.750, 6.6),
            "QB": (0.648, 11.1),
        }
        def_c, def_y = pos_defaults.get(position, (0.625, 11.8))
        if position == "QB":
            return def_c, def_y
        if not self.lgbm_enabled or self.catch_prob_booster is None or self.yards_per_catch_booster is None:
            return def_c, def_y

        dome_f = 1.0 if context.is_dome else 0.0
        wind_f = 0.0 if context.is_dome else float(context.wind_mph)
        temp_f = 70.0 if context.is_dome else float(context.temp_f)
        pos_code = POS_CODE_MAP.get(position, 1.0)

        sits = CANONICAL_REGIME_SITUATIONS[regime]
        feats = np.zeros((len(sits), 8), dtype=np.float32)
        weights = np.zeros(len(sits), dtype=np.float64)
        for idx, (sdiff, _srem, _qtr, dn, ytg, yl, w) in enumerate(sits):
            feats[idx, 0] = sdiff
            feats[idx, 1] = dn
            feats[idx, 2] = ytg
            feats[idx, 3] = yl
            feats[idx, 4] = dome_f
            feats[idx, 5] = wind_f
            feats[idx, 6] = temp_f
            feats[idx, 7] = pos_code
            weights[idx] = w

        c_pred = np.asarray(self.catch_prob_booster.predict(feats), dtype=np.float64)
        y_pred = np.asarray(self.yards_per_catch_booster.predict(feats), dtype=np.float64)
        exp_c = clamp(float(np.sum(c_pred * weights) / np.sum(weights)), 0.35, 0.88)
        exp_y = clamp(float(np.sum(y_pred * weights) / np.sum(weights)), 4.5, 17.5)
        return exp_c, exp_y


def attach_pace_once(df: pl.DataFrame) -> pl.DataFrame:
    if "valid_pace_sec" in df.columns:
        return df
    cols = set(df.columns)
    if {"game_id", "game_seconds_remaining"}.issubset(cols):
        sort_cols = ["game_id"] + (["play_id"] if "play_id" in cols else [])
        part_cols = ["game_id", "posteam_norm"] + (
            ["drive"] if "drive" in cols else (["qtr"] if "qtr" in cols else [])
        )
        sec_col = pl.col("game_seconds_remaining").cast(pl.Float64, strict=False)
        ordered = df.sort(sort_cols) if "play_id" in cols else df
        with_dt = ordered.with_columns(
            (sec_col.shift(1).over(part_cols) - sec_col).alias("raw_dt")
        )
        return with_dt.with_columns(
            pl.when((pl.col("raw_dt") >= 2.0) & (pl.col("raw_dt") <= 45.0))
            .then(pl.col("raw_dt"))
            .otherwise(pl.lit(None).cast(pl.Float64))
            .alias("valid_pace_sec")
        )
    return df.with_columns(pl.lit(None).cast(pl.Float64).alias("valid_pace_sec"))


def _extract_play_call_matrix(df: pl.DataFrame) -> NDArray[np.float32]:
    cols = set(df.columns)

    def _arr(name: str, default: float) -> NDArray[np.float32]:
        if name not in cols:
            return np.full(df.height, default, dtype=np.float32)
        return np.asarray(
            df[name].cast(pl.Float32, strict=False).fill_nan(default).fill_null(default).to_numpy(),
            dtype=np.float32,
        )

    sdiff = _arr("score_differential", 0.0)
    srem = _arr("game_seconds_remaining", 1800.0)
    qtr = _arr("qtr", 2.0)
    down = _arr("down", 1.0)
    ytg = _arr("ydstogo", 10.0)
    yl = _arr("yardline_100", 55.0)
    dome = (
        np.asarray(df["is_dome"].cast(pl.Float32).to_numpy(), dtype=np.float32)
        if "is_dome" in cols
        else np.zeros(df.height, dtype=np.float32)
    )
    wind = _arr("wind", 0.0) * (1.0 - dome)
    hw = (
        np.asarray(df["high_wind_flag"].cast(pl.Float32).to_numpy(), dtype=np.float32)
        if "high_wind_flag" in cols
        else np.zeros(df.height, dtype=np.float32)
    )
    return np.asarray(
        np.column_stack([sdiff, srem, qtr, down, ytg, yl, dome, wind, hw]),
        dtype=np.float32,
    )


def _extract_pass_eff_matrix(df: pl.DataFrame, pos_lookup: dict[str, float]) -> NDArray[np.float32]:
    cols = set(df.columns)

    def _arr(name: str, default: float) -> NDArray[np.float32]:
        if name not in cols:
            return np.full(df.height, default, dtype=np.float32)
        return np.asarray(
            df[name].cast(pl.Float32, strict=False).fill_nan(default).fill_null(default).to_numpy(),
            dtype=np.float32,
        )

    sdiff = _arr("score_differential", 0.0)
    down = _arr("down", 1.0)
    ytg = _arr("ydstogo", 10.0)
    yl = _arr("yardline_100", 55.0)
    dome = (
        np.asarray(df["is_dome"].cast(pl.Float32).to_numpy(), dtype=np.float32)
        if "is_dome" in cols
        else np.zeros(df.height, dtype=np.float32)
    )
    wind = _arr("wind", 0.0) * (1.0 - dome)
    temp = np.asarray(np.where(dome > 0.5, np.float32(70.0), _arr("temp", 65.0)), dtype=np.float32)

    rec_ids = df["clean_receiver_id"].to_list()
    pos_codes = np.array([pos_lookup.get(str(rid or ""), 1.0) for rid in rec_ids], dtype=np.float32)
    return np.asarray(
        np.column_stack([sdiff, down, ytg, yl, dome, wind, temp, pos_codes]),
        dtype=np.float32,
    )


def _precompute_m3_player_caches(
    ready_aug: pl.DataFrame,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    has_air = "air_yards" in ready_aug.columns
    air_exprs = (
        [
            (
                pl.when(pl.col("air_yards").is_not_null())
                .then(
                    pl.col("recency_weight")
                    * pl.col("air_yards").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(0.0)
                )
                .otherwise(0.0)
                .sum()
                .alias("w_air_yds")
            ),
            (
                pl.when(pl.col("air_yards").is_not_null())
                .then(pl.col("recency_weight"))
                .otherwise(0.0)
                .sum()
                .alias("w_air_den")
            ),
        ]
        if has_air
        else [
            pl.lit(0.0).alias("w_air_yds"),
            pl.lit(0.0).alias("w_air_den"),
        ]
    )

    tgt_sub = ready_aug.filter(pl.col("ind_targeted_pass") > 0.0)

    rec_rows = (
        tgt_sub
        .filter(pl.col("clean_receiver_id").is_not_null())
        .group_by("clean_receiver_id")
        .agg([
            pl.col("recency_weight").sum().alias("w_tgt"),
            (pl.col("recency_weight") * pl.col("ind_complete")).sum().alias("w_comp"),
            (pl.col("recency_weight") * pl.col("ind_complete") * pl.col("clean_rec_yards")).sum().alias("w_yds"),
            (
                pl.col("recency_weight")
                * pl.col("ind_complete")
                * (pl.col("clean_rec_yards") ** 2)
            ).sum().alias("w_yds_sq"),
            (pl.col("recency_weight") * pl.col("is_redzone").cast(pl.Float64)).sum().alias("w_rz_tgt"),
            (
                pl.col("recency_weight")
                * pl.col("is_redzone").cast(pl.Float64)
                * pl.col("ind_pass_td")
            ).sum().alias("w_rz_td"),
            *air_exprs,
        ])
        .to_dicts()
    )
    rec_cache: dict[str, dict[str, Any]] = {str(r["clean_receiver_id"]): r for r in rec_rows}

    pass_yds_col = (
        pl.col("passing_yards").cast(pl.Float64, strict=False).fill_nan(0.0).fill_null(pl.col("clean_rec_yards"))
        if "passing_yards" in ready_aug.columns
        else pl.col("clean_rec_yards")
    )

    qb_cache: dict[str, dict[str, Any]] = {}
    if "clean_passer_id" in tgt_sub.columns:
        qb_rows = (
            tgt_sub
            .filter(pl.col("clean_passer_id").is_not_null())
            .group_by("clean_passer_id")
            .agg([
                pl.col("recency_weight").sum().alias("w_tgt"),
                (pl.col("recency_weight") * pl.col("ind_complete")).sum().alias("w_comp"),
                (pl.col("recency_weight") * pl.col("ind_complete") * pass_yds_col).sum().alias("w_yds"),
                (pl.col("recency_weight") * pl.col("ind_complete") * (pass_yds_col ** 2)).sum().alias("w_yds_sq"),
                (pl.col("recency_weight") * pl.col("is_redzone").cast(pl.Float64)).sum().alias("w_rz_tgt"),
                (
                    pl.col("recency_weight")
                    * pl.col("is_redzone").cast(pl.Float64)
                    * pl.col("ind_pass_td")
                ).sum().alias("w_rz_td"),
            ])
            .to_dicts()
        )
        qb_cache = {str(r["clean_passer_id"]): r for r in qb_rows}

    tm_qb_rows = (
        tgt_sub
        .group_by("posteam_norm")
        .agg([
            pl.col("recency_weight").sum().alias("wt"),
            (pl.col("recency_weight") * pl.col("ind_complete")).sum().alias("wc"),
            (pl.col("recency_weight") * pl.col("ind_complete") * pass_yds_col).sum().alias("wy"),
            (pl.col("recency_weight") * pl.col("is_redzone").cast(pl.Float64)).sum().alias("wrz"),
            (
                pl.col("recency_weight")
                * pl.col("is_redzone").cast(pl.Float64)
                * pl.col("ind_pass_td")
            ).sum().alias("wtd"),
        ])
        .to_dicts()
    )
    tm_qb_cache: dict[str, dict[str, Any]] = {str(r["posteam_norm"]): r for r in tm_qb_rows}

    rush_rows = (
        ready_aug
        .filter((pl.col("ind_designed_carry") > 0.0) & pl.col("clean_rusher_id").is_not_null())
        .group_by("clean_rusher_id")
        .agg([
            pl.col("recency_weight").sum().alias("w_car"),
            (pl.col("recency_weight") * pl.col("clean_rush_yards")).sum().alias("w_yds"),
            (pl.col("recency_weight") * (pl.col("clean_rush_yards") ** 2)).sum().alias("w_yds_sq"),
            (pl.col("recency_weight") * pl.col("is_redzone").cast(pl.Float64)).sum().alias("w_rz_car"),
            (
                pl.col("recency_weight")
                * pl.col("is_redzone").cast(pl.Float64)
                * pl.col("ind_rush_td")
            ).sum().alias("w_rz_td"),
        ])
        .to_dicts()
    )
    rush_cache: dict[str, dict[str, Any]] = {str(r["clean_rusher_id"]): r for r in rush_rows}
    return rec_cache, qb_cache, rush_cache, tm_qb_cache


def _precompute_weekly_partitions(
    ready: pl.DataFrame,
    rosters_pit: pl.DataFrame,
    snaps_pit: pl.DataFrame | None,
) -> tuple[
    dict[str, pl.DataFrame],
    dict[str, pl.DataFrame],
    dict[str, pl.DataFrame],
    dict[str, pl.DataFrame],
    dict[str, Any],
    dict[str, dict[str, Any]],
    dict[str, Any],
    dict[str, str],
    dict[str, tuple[float, float, float]],
]:
    player_pos_bucket: dict[str, str] = {}
    if not rosters_pit.is_empty() and {"gsis_id", "position"}.issubset(set(rosters_pit.columns)):
        for r in rosters_pit.select(["gsis_id", "position"]).drop_nulls().unique(subset=["gsis_id"], keep="last").to_dicts():
            player_pos_bucket[str(r["gsis_id"])] = _norm_pos_bucket(str(r["position"]))

    if "rec_pos_bucket" not in ready.columns:
        if player_pos_bucket:
            pos_map_df = pl.DataFrame({
                "clean_receiver_id": list(player_pos_bucket.keys()),
                "rec_pos_bucket": list(player_pos_bucket.values()),
            })
            ready_aug = ready.join(pos_map_df, on="clean_receiver_id", how="left").with_columns(
                pl.col("rec_pos_bucket").fill_null("WR")
            )
        else:
            ready_aug = ready.with_columns(pl.lit("WR").alias("rec_pos_bucket"))
    else:
        ready_aug = ready

    off_map: dict[str, pl.DataFrame] = {
        str(k[0]): sub for k, sub in ready_aug.partition_by(["posteam_norm"], as_dict=True).items()
    }
    def_map: dict[str, pl.DataFrame] = {
        str(k[0]): sub for k, sub in ready_aug.partition_by(["defteam_norm"], as_dict=True).items()
    }

    rosters_map: dict[str, pl.DataFrame] = {}
    if not rosters_pit.is_empty() and "team" in rosters_pit.columns:
        r_cols = [c for c in ROSTER_SLIM_COLS if c in rosters_pit.columns]
        r_slim = rosters_pit.select(r_cols).with_columns(polars_norm_team_expr("team").alias("team_norm"))
        rosters_map = {
            str(k[0]): sub for k, sub in r_slim.partition_by(["team_norm"], as_dict=True).items()
        }

    snaps_map: dict[str, pl.DataFrame] = {}
    if snaps_pit is not None and not snaps_pit.is_empty() and "team" in snaps_pit.columns:
        s_cols = [c for c in SNAP_SLIM_COLS if c in snaps_pit.columns]
        s_slim = snaps_pit.select(s_cols).with_columns(polars_norm_team_expr("team").alias("team_norm"))
        snaps_map = {
            str(k[0]): sub for k, sub in s_slim.partition_by(["team_norm"], as_dict=True).items()
        }

    m1_exprs = [
        pl.col("recency_weight").sum().alias("w_plays"),
        (pl.col("recency_weight") * pl.col("ind_dropback")).sum().alias("w_db"),
        (pl.col("recency_weight") * pl.col("ind_sack")).sum().alias("w_sack"),
        (pl.col("recency_weight") * pl.col("ind_scramble")).sum().alias("w_scr"),
        (
            pl.when(pl.col("valid_pace_sec").is_not_null())
            .then(pl.col("recency_weight") * pl.col("valid_pace_sec"))
            .otherwise(0.0)
            .sum()
            .alias("w_pace_sum")
        ),
        (
            pl.when(pl.col("valid_pace_sec").is_not_null())
            .then(pl.col("recency_weight"))
            .otherwise(0.0)
            .sum()
            .alias("w_pace_den")
        ),
    ]
    lg_m1_all = ready_aug.select(m1_exprs).to_dicts()[0]
    lg_m1_reg: dict[str, dict[str, Any]] = {
        str(r["score_regime"]): r
        for r in ready_aug.group_by("score_regime").agg(m1_exprs).to_dicts()
    }

    m4_exprs = [
        (pl.col("recency_weight") * pl.col("ind_dropback")).sum().alias("w_db"),
        (pl.col("recency_weight") * pl.col("ind_sack")).sum().alias("w_sacks"),
        (pl.col("recency_weight") * pl.col("ind_targeted_pass")).sum().alias("w_tgt"),
        (pl.col("recency_weight") * pl.col("ind_targeted_pass") * pl.col("ind_complete")).sum().alias("w_comp"),
        (
            pl.col("recency_weight")
            * pl.col("ind_targeted_pass")
            * pl.col("ind_complete")
            * pl.col("clean_rec_yards")
        ).sum().alias("w_rec_yds"),
        (pl.col("recency_weight") * pl.col("ind_designed_carry")).sum().alias("w_car"),
        (pl.col("recency_weight") * pl.col("ind_designed_carry") * pl.col("clean_rush_yards")).sum().alias("w_rush_yds"),
        (
            pl.col("recency_weight")
            * pl.col("ind_targeted_pass")
            * pl.col("is_redzone").cast(pl.Float64)
        ).sum().alias("w_rz_tgt"),
        (
            pl.col("recency_weight")
            * pl.col("ind_targeted_pass")
            * pl.col("is_redzone").cast(pl.Float64)
            * pl.col("ind_pass_td")
        ).sum().alias("w_rz_ptd"),
        (
            pl.col("recency_weight")
            * pl.col("ind_designed_carry")
            * pl.col("is_redzone").cast(pl.Float64)
        ).sum().alias("w_rz_car"),
        (
            pl.col("recency_weight")
            * pl.col("ind_designed_carry")
            * pl.col("is_redzone").cast(pl.Float64)
            * pl.col("ind_rush_td")
        ).sum().alias("w_rz_rtd"),
    ]
    lg_m4_agg = ready_aug.select(m4_exprs).to_dicts()[0]

    tot_lg_tgt = max(1.0, safe_float(lg_m4_agg["w_tgt"]))
    pos_rows = (
        ready_aug
        .filter(pl.col("ind_targeted_pass") > 0.0)
        .group_by("rec_pos_bucket")
        .agg([
            pl.col("recency_weight").sum().alias("wt"),
            (pl.col("recency_weight") * pl.col("ind_complete")).sum().alias("wc"),
            (pl.col("recency_weight") * pl.col("ind_complete") * pl.col("clean_rec_yards")).sum().alias("wy"),
        ])
        .to_dicts()
    )
    league_pos_def_rates: dict[str, tuple[float, float, float]] = {
        "WR": (0.60, 0.625, 12.5),
        "TE": (0.21, 0.685, 10.5),
        "RB": (0.19, 0.765, 7.7),
    }
    for pr in pos_rows:
        pb = str(pr["rec_pos_bucket"])
        if pb in {"WR", "TE", "RB"}:
            wt = safe_float(pr["wt"])
            wc = safe_float(pr["wc"])
            wy = safe_float(pr["wy"])
            if wt >= 25.0 and wc >= 10.0:
                league_pos_def_rates[pb] = (wt / tot_lg_tgt, wc / wt, wy / wc)

    return (
        off_map,
        def_map,
        rosters_map,
        snaps_map,
        lg_m1_all,
        lg_m1_reg,
        lg_m4_agg,
        player_pos_bucket,
        league_pos_def_rates,
    )


def build_weekly_model_context(
    pbp_pit: pl.DataFrame,
    rosters_pit: pl.DataFrame,
    as_of_season: int,
    as_of_week: int,
    snaps_pit: pl.DataFrame | None = None,
    min_plays_for_lgbm: int = 800,
) -> WeeklyModelContext:
    ready_base = attach_pace_once(ensure_pbp_indicators(pbp_pit))
    (
        off_map,
        def_map,
        rosters_map,
        snaps_map,
        lg_m1_all,
        lg_m1_reg,
        lg_m4_agg,
        player_pos_bucket,
        league_pos_def_rates,
    ) = _precompute_weekly_partitions(ready_base, rosters_pit, snaps_pit)

    ready = pl.concat(list(off_map.values()), how="vertical") if off_map else ready_base
    rec_cache, qb_cache, rush_cache, tm_qb_cache = _precompute_m3_player_caches(ready)

    if ready.height < min_plays_for_lgbm:
        return WeeklyModelContext(
            as_of_season=as_of_season,
            as_of_week=as_of_week,
            pbp_ready=ready,
            lgbm_enabled=False,
            pass_call_booster=None,
            catch_prob_booster=None,
            yards_per_catch_booster=None,
            team_proe_all={},
            team_proe_by_regime={},
            qb_cpoe_map={},
            qb_yoe_map={},
            rec_croe_map={},
            rec_yoe_map={},
            pbp_by_off_team=off_map,
            pbp_by_def_team=def_map,
            rosters_by_team=rosters_map,
            snaps_by_team=snaps_map,
            league_m1_all=lg_m1_all,
            league_m1_by_reg=lg_m1_reg,
            league_m4_agg=lg_m4_agg,
            player_pos_bucket=player_pos_bucket,
            league_pos_def_rates=league_pos_def_rates,
            rec_stats_by_player=rec_cache,
            qb_stats_by_player=qb_cache,
            rush_stats_by_player=rush_cache,
            team_hist_qb_pass_agg=tm_qb_cache,
        )

    lgb: Any = importlib.import_module("lightgbm")

    x_play = _extract_play_call_matrix(ready)
    y_play = np.asarray(ready["ind_dropback"].to_numpy(), dtype=np.float32)
    w_play = np.asarray(ready["recency_weight"].to_numpy(), dtype=np.float32)

    dtrain_play = lgb.Dataset(x_play, label=y_play, weight=w_play, free_raw_data=True)
    params_play: dict[str, Any] = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.055,
        "num_leaves": 15,
        "min_data_in_leaf": 60,
        "feature_fraction": 0.90,
        "monotone_constraints": [-1, 0, 0, 1, 1, 0, 0, -1, -1],
        "verbose": -1,
        "n_jobs": -1,
        "seed": 2026,
    }
    pass_booster = lgb.train(params_play, dtrain_play, num_boost_round=65)
    exp_pass = np.clip(np.asarray(pass_booster.predict(x_play), dtype=np.float64), 0.05, 0.95)

    proe_df = ready.select(["posteam_norm", "score_regime", "recency_weight", "ind_dropback"]).with_columns(
        pl.Series("exp_pass", exp_pass)
    ).with_columns(
        (pl.col("ind_dropback") - pl.col("exp_pass")).alias("proe_diff")
    )

    team_proe_all: dict[str, float] = {}
    for r in (
        proe_df.group_by("posteam_norm")
        .agg([
            (pl.col("recency_weight") * pl.col("proe_diff")).sum().alias("w_proe"),
            pl.col("recency_weight").sum().alias("w_n"),
        ])
        .to_dicts()
    ):
        wn = safe_float(r["w_n"])
        team_proe_all[str(r["posteam_norm"])] = safe_float(r["w_proe"]) / (wn + 75.0)

    team_proe_by_regime: dict[tuple[str, str], tuple[float, float]] = {}
    for r in (
        proe_df.group_by(["posteam_norm", "score_regime"])
        .agg([
            (pl.col("recency_weight") * pl.col("proe_diff")).sum().alias("w_proe"),
            pl.col("recency_weight").sum().alias("w_n"),
        ])
        .to_dicts()
    ):
        team_proe_by_regime[(str(r["posteam_norm"]), str(r["score_regime"]))] = (
            safe_float(r["w_proe"]),
            safe_float(r["w_n"]),
        )

    pos_lookup: dict[str, float] = {
        gid: POS_CODE_MAP.get(pb, 1.0) for gid, pb in player_pos_bucket.items()
    }

    tgt_df = ready.filter(pl.col("ind_targeted_pass") > 0.0)
    x_tgt = _extract_pass_eff_matrix(tgt_df, pos_lookup)
    y_catch = np.asarray(tgt_df["ind_complete"].to_numpy(), dtype=np.float32)
    w_tgt = np.asarray(tgt_df["recency_weight"].to_numpy(), dtype=np.float32)

    dtrain_catch = lgb.Dataset(x_tgt, label=y_catch, weight=w_tgt, free_raw_data=True)
    params_catch: dict[str, Any] = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_data_in_leaf": 55,
        "monotone_constraints": [0, 0, -1, 0, 1, -1, 0, 1],
        "verbose": -1,
        "n_jobs": -1,
        "seed": 2026,
    }
    catch_booster = lgb.train(params_catch, dtrain_catch, num_boost_round=60)
    exp_catch = np.clip(np.asarray(catch_booster.predict(x_tgt), dtype=np.float64), 0.15, 0.92)

    comp_mask = y_catch > 0.5
    x_comp = x_tgt[comp_mask]
    y_yds = np.clip(
        np.asarray(
            tgt_df.filter(pl.col("ind_complete") > 0.5)["clean_rec_yards"].to_numpy(),
            dtype=np.float32,
        ),
        -5.0,
        65.0,
    )
    w_comp = w_tgt[comp_mask]
    dtrain_yds = lgb.Dataset(x_comp, label=y_yds, weight=w_comp, free_raw_data=True)
    params_yds: dict[str, Any] = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_data_in_leaf": 45,
        "monotone_constraints": [0, 0, 1, 1, 0, -1, 0, -1],
        "verbose": -1,
        "n_jobs": -1,
        "seed": 2026,
    }
    yds_booster = lgb.train(params_yds, dtrain_yds, num_boost_round=55)
    exp_ypc_all = np.clip(np.asarray(yds_booster.predict(x_tgt), dtype=np.float64), 3.5, 22.0)

    eff_res_df = tgt_df.select([
        "clean_passer_id",
        "clean_receiver_id",
        "recency_weight",
        "ind_complete",
        "clean_rec_yards",
    ]).with_columns([
        pl.Series("exp_catch", exp_catch),
        pl.Series("exp_ypc", exp_ypc_all),
    ]).with_columns([
        (pl.col("ind_complete") - pl.col("exp_catch")).alias("cpoe"),
        (pl.col("clean_rec_yards") - pl.col("exp_ypc")).alias("yoe"),
    ])

    qb_cpoe_map: dict[str, tuple[float, float]] = {}
    for r in (
        eff_res_df.filter(pl.col("clean_passer_id").is_not_null())
        .group_by("clean_passer_id")
        .agg([
            (pl.col("recency_weight") * pl.col("cpoe")).sum().alias("w_cpoe"),
            pl.col("recency_weight").sum().alias("w_n"),
        ])
        .to_dicts()
    ):
        qb_cpoe_map[str(r["clean_passer_id"])] = (safe_float(r["w_cpoe"]), safe_float(r["w_n"]))

    qb_yoe_map: dict[str, tuple[float, float]] = {}
    for r in (
        eff_res_df.filter((pl.col("ind_complete") > 0.5) & pl.col("clean_passer_id").is_not_null())
        .group_by("clean_passer_id")
        .agg([
            (pl.col("recency_weight") * pl.col("yoe")).sum().alias("w_yoe"),
            pl.col("recency_weight").sum().alias("w_n"),
        ])
        .to_dicts()
    ):
        qb_yoe_map[str(r["clean_passer_id"])] = (safe_float(r["w_yoe"]), safe_float(r["w_n"]))

    rec_croe_map: dict[str, tuple[float, float]] = {}
    for r in (
        eff_res_df.filter(pl.col("clean_receiver_id").is_not_null())
        .group_by("clean_receiver_id")
        .agg([
            (pl.col("recency_weight") * pl.col("cpoe")).sum().alias("w_croe"),
            pl.col("recency_weight").sum().alias("w_n"),
        ])
        .to_dicts()
    ):
        rec_croe_map[str(r["clean_receiver_id"])] = (safe_float(r["w_croe"]), safe_float(r["w_n"]))

    rec_yoe_map: dict[str, tuple[float, float]] = {}
    for r in (
        eff_res_df.filter((pl.col("ind_complete") > 0.5) & pl.col("clean_receiver_id").is_not_null())
        .group_by("clean_receiver_id")
        .agg([
            (pl.col("recency_weight") * pl.col("yoe")).sum().alias("w_yoe"),
            pl.col("recency_weight").sum().alias("w_n"),
        ])
        .to_dicts()
    ):
        rec_yoe_map[str(r["clean_receiver_id"])] = (safe_float(r["w_yoe"]), safe_float(r["w_n"]))

    _ = inv_logit(logit(0.5))

    return WeeklyModelContext(
        as_of_season=as_of_season,
        as_of_week=as_of_week,
        pbp_ready=ready,
        lgbm_enabled=True,
        pass_call_booster=pass_booster,
        catch_prob_booster=catch_booster,
        yards_per_catch_booster=yds_booster,
        team_proe_all=team_proe_all,
        team_proe_by_regime=team_proe_by_regime,
        qb_cpoe_map=qb_cpoe_map,
        qb_yoe_map=qb_yoe_map,
        rec_croe_map=rec_croe_map,
        rec_yoe_map=rec_yoe_map,
        pbp_by_off_team=off_map,
        pbp_by_def_team=def_map,
        rosters_by_team=rosters_map,
        snaps_by_team=snaps_map,
        league_m1_all=lg_m1_all,
        league_m1_by_reg=lg_m1_reg,
        league_m4_agg=lg_m4_agg,
        player_pos_bucket=player_pos_bucket,
        league_pos_def_rates=league_pos_def_rates,
        rec_stats_by_player=rec_cache,
        qb_stats_by_player=qb_cache,
        rush_stats_by_player=rush_cache,
        team_hist_qb_pass_agg=tm_qb_cache,
    )
"""


M3_EFFICIENCY_V3B = """
from __future__ import annotations

import math
from typing import Any
import polars as pl

from contracts.bundle import AvailabilityOverride, GameContextMeta, PlayerEfficiencyProfile
from contracts.regimes import ALL_REGIMES, ScoreRegime
from models.common import clamp, ensure_pbp_indicators, normalize_team_abbr, safe_float
from models.lgbm_models import WeeklyModelContext, _precompute_m3_player_caches
from models.m2_usage_shares import RosterPlayerUsage
from models.m4_defense_context import DefensiveContextModifiers

POS_DEFAULT_PRIORS: dict[str, dict[str, float]] = {
    "WR": {"catch": 0.625, "ypc_pass": 12.6, "shape": 1.60, "ypc_rush": 5.2, "rush_sd": 4.5, "rz_ptd": 0.21, "rz_rtd": 0.14, "adot": 11.2},
    "TE": {"catch": 0.685, "ypc_pass": 10.5, "shape": 2.05, "ypc_rush": 3.5, "rush_sd": 2.2, "rz_ptd": 0.24, "rz_rtd": 0.18, "adot": 7.6},
    "RB": {"catch": 0.765, "ypc_pass": 7.8, "shape": 1.90, "ypc_rush": 4.35, "rush_sd": 3.6, "rz_ptd": 0.15, "rz_rtd": 0.18, "adot": 1.8},
    "FB": {"catch": 0.750, "ypc_pass": 6.6, "shape": 2.35, "ypc_rush": 3.3, "rush_sd": 2.0, "rz_ptd": 0.18, "rz_rtd": 0.22, "adot": 1.5},
    "QB": {"catch": 0.648, "ypc_pass": 11.1, "shape": 1.95, "ypc_rush": 4.7, "rush_sd": 3.8, "rz_ptd": 0.19, "rz_rtd": 0.19, "adot": 8.2},
}

REGIME_PASS_EFF_ADJUST: dict[ScoreRegime, tuple[float, float]] = {
    ScoreRegime.BLOWOUT_WIN: (1.01, 0.97),
    ScoreRegime.CLOSE_WIN: (1.00, 1.00),
    ScoreRegime.TIED: (1.00, 1.00),
    ScoreRegime.CLOSE_LOSS: (0.99, 1.02),
    ScoreRegime.BLOWOUT_LOSS: (1.03, 0.95),
}


def estimate_players_efficiency(
    pbp_pit: pl.DataFrame,
    usage_players: list[RosterPlayerUsage],
    def_mods: DefensiveContextModifiers,
    context_meta: GameContextMeta | None = None,
    weekly_ctx: WeeklyModelContext | None = None,
    team_abbr: str | None = None,
) -> dict[str, dict[ScoreRegime, PlayerEfficiencyProfile]]:
    if weekly_ctx is not None and (weekly_ctx.rec_stats_by_player or weekly_ctx.qb_stats_by_player or weekly_ctx.rush_stats_by_player):
        rec_stats = weekly_ctx.rec_stats_by_player
        qb_pass_stats = weekly_ctx.qb_stats_by_player
        rush_stats = weekly_ctx.rush_stats_by_player
        tm_qb_map = weekly_ctx.team_hist_qb_pass_agg
        df_fallback: pl.DataFrame | None = None
    else:
        df_fallback = weekly_ctx.pbp_ready if weekly_ctx is not None else ensure_pbp_indicators(pbp_pit)
        rec_stats, qb_pass_stats, rush_stats, tm_qb_map = _precompute_m3_player_caches(df_fallback)

    qb_ids = [p.gsis_id for p in usage_players if p.position == "QB"]
    team_hist_qb_catch = 0.648
    team_hist_qb_ypc = 11.1
    team_hist_qb_rz = 0.19

    norm_tm: str | None = normalize_team_abbr(team_abbr) if team_abbr else None
    if norm_tm is None and qb_ids:
        src_df = weekly_ctx.pbp_ready if weekly_ctx is not None else (df_fallback if df_fallback is not None else ensure_pbp_indicators(pbp_pit))
        if "posteam_norm" in src_df.columns and "clean_passer_id" in src_df.columns:
            tm_cand = (
                src_df.filter(pl.col("clean_passer_id").is_in(qb_ids))
                .group_by("posteam_norm")
                .agg(pl.col("recency_weight").sum().alias("w"))
                .sort("w", descending=True)
            )
            if not tm_cand.is_empty():
                norm_tm = str(tm_cand.to_dicts()[0]["posteam_norm"])

    if norm_tm is not None and norm_tm in tm_qb_map:
        tm_agg = tm_qb_map[norm_tm]
        wt = safe_float(tm_agg.get("wt"))
        wc = safe_float(tm_agg.get("wc"))
        wy = safe_float(tm_agg.get("wy"))
        wrz = safe_float(tm_agg.get("wrz"))
        wtd = safe_float(tm_agg.get("wtd"))
        team_hist_qb_catch = (wc + 55.0 * 0.648) / (wt + 55.0)
        team_hist_qb_ypc = max(6.0, (wy + 45.0 * 11.1) / (wc + 45.0))
        team_hist_qb_rz = (wtd + 22.0 * 0.19) / (wrz + 22.0)

    use_lgbm = bool(weekly_ctx is not None and weekly_ctx.lgbm_enabled and context_meta is not None)
    out: dict[str, dict[ScoreRegime, PlayerEfficiencyProfile]] = {}

    for p in usage_players:
        pri = POS_DEFAULT_PRIORS.get(p.position, POS_DEFAULT_PRIORS["WR"])
        rs: dict[str, Any] = qb_pass_stats.get(p.gsis_id, {}) if p.position == "QB" else rec_stats.get(p.gsis_id, {})
        ru: dict[str, Any] = rush_stats.get(p.gsis_id, {})
        ov: AvailabilityOverride = p.override

        w_tgt = safe_float(rs.get("w_tgt"))
        w_comp = safe_float(rs.get("w_comp"))
        w_rec_yds = safe_float(rs.get("w_yds"))
        w_rec_sq = safe_float(rs.get("w_yds_sq"))
        w_rz_tgt = safe_float(rs.get("w_rz_tgt"))
        w_rz_ptd = safe_float(rs.get("w_rz_td"))

        catch_prior_w = 55.0 if p.position == "QB" else 22.0
        ypc_prior_w = 45.0 if p.position == "QB" else 18.0
        rz_prior_w = 22.0 if p.position == "QB" else 12.0

        emp_base_catch = (w_comp + catch_prior_w * pri["catch"]) / (w_tgt + catch_prior_w)
        emp_base_ypc = max(2.0, (w_rec_yds + ypc_prior_w * pri["ypc_pass"]) / (w_comp + ypc_prior_w))

        w_air_yds = safe_float(rs.get("w_air_yds"))
        w_air_den = safe_float(rs.get("w_air_den"))
        player_adot = (w_air_yds + 14.0 * pri["adot"]) / (w_air_den + 14.0) if p.position != "QB" else pri["adot"]
        adot_implied_shape = clamp(2.25 - 0.058 * max(0.0, player_adot), 1.22, 2.45)

        if w_comp >= 10.0:
            emp_mean = w_rec_yds / w_comp
            emp_var = max(9.0, (w_rec_sq / w_comp) - (emp_mean ** 2))
            emp_shape = clamp((emp_mean ** 2) / emp_var, 0.85, 5.0)
            shape_pass = 0.55 * ((w_comp * emp_shape + 12.0 * pri["shape"]) / (w_comp + 12.0)) + 0.45 * adot_implied_shape
        else:
            shape_pass = 0.50 * pri["shape"] + 0.50 * adot_implied_shape

        base_rz_ptd = (w_rz_ptd + rz_prior_w * pri["rz_ptd"]) / (w_rz_tgt + rz_prior_w)

        shrunk_cpoe = 0.0
        shrunk_yoe = 0.0
        if use_lgbm and weekly_ctx is not None:
            if p.position == "QB":
                wc_q, wn_c = weekly_ctx.qb_cpoe_map.get(p.gsis_id, (0.0, 0.0))
                wy_q, wn_y = weekly_ctx.qb_yoe_map.get(p.gsis_id, (0.0, 0.0))
                shrunk_cpoe = wc_q / (wn_c + 65.0)
                shrunk_yoe = wy_q / (wn_y + 55.0)
            else:
                wc_r, wn_c = weekly_ctx.rec_croe_map.get(p.gsis_id, (0.0, 0.0))
                wy_r, wn_y = weekly_ctx.rec_yoe_map.get(p.gsis_id, (0.0, 0.0))
                shrunk_cpoe = wc_r / (wn_c + 26.0)
                shrunk_yoe = wy_r / (wn_y + 22.0)

        w_car = safe_float(ru.get("w_car"))
        w_rush_yds = safe_float(ru.get("w_yds"))
        w_rush_sq = safe_float(ru.get("w_yds_sq"))
        w_rz_car = safe_float(ru.get("w_rz_car"))
        w_rz_rtd = safe_float(ru.get("w_rz_td"))

        base_ypc_rush = (w_rush_yds + 28.0 * pri["ypc_rush"]) / (w_car + 28.0)
        if w_car >= 12.0:
            r_mean = w_rush_yds / w_car
            r_sd = math.sqrt(max(2.25, (w_rush_sq / w_car) - (r_mean ** 2)))
            rush_sd = (w_car * r_sd + 20.0 * pri["rush_sd"]) / (w_car + 20.0)
        else:
            rush_sd = pri["rush_sd"]

        base_rz_rtd = (w_rz_rtd + 14.0 * pri["rz_rtd"]) / (w_rz_car + 14.0)

        pos_bucket = "RB" if p.position in {"RB", "FB"} else p.position
        def_cat_m = float(def_mods.def_pos_catch_mult.get(pos_bucket, def_mods.def_catch_rate_mult))
        def_ypc_m = float(def_mods.def_pos_ypc_mult.get(pos_bucket, def_mods.def_yards_per_catch_mult))

        reg_map: dict[ScoreRegime, PlayerEfficiencyProfile] = {}
        for regime in ALL_REGIMES:
            reg_catch_adj, reg_ypc_adj = REGIME_PASS_EFF_ADJUST[regime]

            if p.position == "QB":
                if use_lgbm:
                    raw_qb_c = 0.55 * (0.648 + shrunk_cpoe) + 0.45 * emp_base_catch
                    raw_qb_y = 0.55 * (11.1 + shrunk_yoe) + 0.45 * emp_base_ypc
                else:
                    raw_qb_c = emp_base_catch
                    raw_qb_y = emp_base_ypc

                rel_catch = 0.648 * (raw_qb_c / max(0.40, team_hist_qb_catch))
                rel_ypc = 11.1 * (raw_qb_y / max(6.5, team_hist_qb_ypc))
                rel_rz = 0.19 * (base_rz_ptd / max(0.06, team_hist_qb_rz))

                eff_catch = clamp(rel_catch * ov.efficiency_multiplier, 0.35, 0.88)
                eff_ypc_pass = clamp(rel_ypc * ov.efficiency_multiplier, 5.5, 17.0)
                eff_rz_ptd = clamp(rel_rz * ov.efficiency_multiplier, 0.02, 0.65)
            else:
                adot_wind_factor = 1.0
                if context_meta is not None and (not context_meta.is_dome) and context_meta.wind_mph >= 15.0 and player_adot > 10.0:
                    adot_wind_factor = clamp(1.0 - 0.004 * (player_adot - 10.0), 0.92, 1.0)

                emp_catch = (
                    emp_base_catch
                    * reg_catch_adj
                    * def_cat_m
                    * def_mods.weather_catch_mult
                    * adot_wind_factor
                    * ov.efficiency_multiplier
                )
                emp_ypc = (
                    emp_base_ypc
                    * reg_ypc_adj
                    * def_ypc_m
                    * def_mods.weather_ypc_pass_mult
                    * ov.efficiency_multiplier
                )
                if use_lgbm and weekly_ctx is not None and context_meta is not None:
                    ctx_c, ctx_y = weekly_ctx.predict_contextual_catch_and_ypc(p.position, regime, context_meta)
                    lgbm_catch = (ctx_c + shrunk_cpoe) * def_cat_m * adot_wind_factor * ov.efficiency_multiplier
                    lgbm_ypc = max(2.0, (ctx_y + shrunk_yoe) * def_ypc_m * ov.efficiency_multiplier)
                    eff_catch = clamp(0.55 * lgbm_catch + 0.45 * emp_catch, 0.05, 0.95)
                    eff_ypc_pass = max(1.5, 0.55 * lgbm_ypc + 0.45 * emp_ypc)
                else:
                    eff_catch = clamp(emp_catch, 0.05, 0.95)
                    eff_ypc_pass = max(1.5, emp_ypc)

                eff_ypc_pass = 0.91 * eff_ypc_pass + 0.09 * pri["ypc_pass"]
                eff_rz_ptd = clamp(
                    base_rz_ptd * def_mods.def_rz_pass_td_mult * def_mods.weather_catch_mult * ov.efficiency_multiplier,
                    0.01,
                    0.75,
                )

            eff_ypc_rush = clamp(
                base_ypc_rush * def_mods.def_yards_per_carry_mult * ov.efficiency_multiplier,
                0.5,
                9.5,
            )
            eff_rz_rtd = clamp(
                base_rz_rtd * def_mods.def_rz_rush_td_mult * ov.efficiency_multiplier,
                0.01,
                0.75,
            )

            reg_map[regime] = PlayerEfficiencyProfile(
                catch_prob_given_target=round(eff_catch, 5),
                yards_per_catch_mean=round(eff_ypc_pass, 3),
                yards_per_catch_shape=round(clamp(shape_pass, 0.80, 5.50), 3),
                yards_per_carry_mean=round(eff_ypc_rush, 3),
                yards_per_carry_sd=round(clamp(rush_sd, 1.2, 8.5), 3),
                td_prob_redzone_target=round(eff_rz_ptd, 5),
                td_prob_redzone_carry=round(eff_rz_rtd, 5),
            )

        out[p.gsis_id] = reg_map

    return out
"""


MONTE_CARLO_V3B = """
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, TypeVar, cast
import numba
import numpy as np
from numpy.typing import NDArray
import polars as pl

from contracts.bundle import GameParameterBundle, TeamParameterBundle
from contracts.ledger import validate_simulation_ledger
from contracts.regimes import ALL_REGIMES, classify_score_diff

_F = TypeVar("_F", bound=Callable[..., Any])


def _typed_njit(func: _F) -> _F:
    compiled: Any = numba.njit(fastmath=False)(func)
    return cast(_F, compiled)


def _typed_parallel_njit(func: _F) -> _F:
    compiled: Any = numba.njit(parallel=True, fastmath=False)(func)
    return cast(_F, compiled)


@dataclass(frozen=True)
class SimulationOutput:
    ledger: pl.DataFrame
    home_scores: NDArray[np.int16]
    away_scores: NDArray[np.int16]
    regulation_home_diffs: NDArray[np.int16]
    went_to_ot: NDArray[np.bool_]
    calibrated_scales: tuple[float, float]


@_typed_njit
def _rng_uniform(state: int) -> tuple[int, float]:
    \"\"\"PRNG determinista de 63 bits sin estado global compartido (100% seguro en paralelo con numba.prange).\"\"\"
    state = (state * 2862933555777941757 + 3037000493) & 0x7FFFFFFFFFFFFFFF
    z = (state ^ (state >> 21)) & 0x7FFFFFFFFFFFFFFF
    z = (z * 2685821657736338717) & 0x7FFFFFFFFFFFFFFF
    z = z ^ (z >> 29)
    u = float((z >> 10) & 0x1FFFFFFFFFFFFF) * (1.0 / 9007199254740992.0)
    if u <= 1e-12:
        u = 1e-12
    elif u >= 1.0 - 1e-12:
        u = 1.0 - 1e-12
    return state, u


@_typed_njit
def _rng_uniform_range(state: int, lo: float, hi: float) -> tuple[int, float]:
    state, u = _rng_uniform(state)
    return state, lo + (hi - lo) * u


@_typed_njit
def _rng_normal(state: int, mean: float, sd: float) -> tuple[int, float]:
    state, u1 = _rng_uniform(state)
    state, u2 = _rng_uniform(state)
    r = math.sqrt(-2.0 * math.log(u1))
    theta = 6.283185307179586 * u2
    return state, mean + sd * (r * math.cos(theta))


@_typed_njit
def _rng_exponential(state: int, scale: float) -> tuple[int, float]:
    state, u = _rng_uniform(state)
    return state, -scale * math.log(u)


@_typed_njit
def _rng_gamma(state: int, shape: float, scale: float) -> tuple[int, float]:
    \"\"\"Metodo exacto no recursivo de Marsaglia y Tsang para cualquier shape > 0.\"\"\"
    boost = 1.0
    eff_shape = shape
    if eff_shape < 1.0:
        state, u_b = _rng_uniform(state)
        boost = u_b ** (1.0 / max(0.05, eff_shape))
        eff_shape = eff_shape + 1.0
    d = eff_shape - (1.0 / 3.0)
    c = 1.0 / math.sqrt(9.0 * d)
    while True:
        state, z = _rng_normal(state, 0.0, 1.0)
        v = 1.0 + c * z
        if v <= 0.0:
            continue
        v3 = v * v * v
        state, u = _rng_uniform(state)
        z2 = z * z
        if u < 1.0 - 0.0331 * z2 * z2:
            return state, scale * d * v3 * boost
        if math.log(u) < 0.5 * z2 + d * (1.0 - v3 + math.log(v3)):
            return state, scale * d * v3 * boost


def _build_sim_seeds(n_sims: int, seed: int) -> NDArray[np.int64]:
    idx = np.arange(n_sims, dtype=np.int64) + np.int64(1)
    base = np.int64(seed) * np.int64(2685821657736338717)
    mixed = (base ^ (idx * np.int64(2862933555777941757))) & np.int64(0x7FFFFFFFFFFFFFFF)
    return np.asarray(np.where(mixed == 0, np.int64(1442695040888963407), mixed), dtype=np.int64)


@_typed_parallel_njit
def _simulate_batch_kernel(
    n_sims: int,
    sim_seeds: NDArray[np.int64],
    tactics: NDArray[np.float64],
    tgt_shares: NDArray[np.float64],
    car_shares: NDArray[np.float64],
    eff: NDArray[np.float64],
    is_active: NDArray[np.bool_],
    max_qtr: NDArray[np.int32],
    is_qb: NDArray[np.bool_],
    n_team_players: NDArray[np.int32],
    off_scale: NDArray[np.float64],
) -> tuple[
    NDArray[np.int16],
    NDArray[np.int16],
    NDArray[np.bool_],
    NDArray[np.float32],
    NDArray[np.int16],
]:
    max_p = tgt_shares.shape[2]

    out_scores = np.zeros((n_sims, 2), dtype=np.int16)
    out_reg_diff_home = np.zeros(n_sims, dtype=np.int16)
    out_ot = np.zeros(n_sims, dtype=np.bool_)
    out_stats = np.zeros((n_sims, 2, max_p, 12), dtype=np.float32)
    out_regime_snaps = np.zeros((n_sims, 2, 5), dtype=np.int16)

    # Tensores por simulacion sin estado compartido entre hilos (0 mallocs dentro de prange!)
    all_tgt_tilt = np.ones((n_sims, 2, max_p), dtype=np.float64)
    all_car_tilt = np.ones((n_sims, 2, max_p), dtype=np.float64)

    for sim in numba.prange(n_sims):
        st = int(sim_seeds[sim])
        st, _ = _rng_uniform(st)

        # Factores de partido para equipo 0 (Local) y equipo 1 (Visitante) en registros locales
        st, gp0 = _rng_normal(st, 0.0, 0.065)
        st, gp1 = _rng_normal(st, 0.0, 0.065)
        gp0 = min(0.15, max(-0.15, gp0))
        gp1 = min(0.15, max(-0.15, gp1))

        st, pd0 = _rng_normal(st, 1.0, 0.115)
        st, pd1 = _rng_normal(st, 1.0, 0.115)
        pd0 = min(1.36, max(0.70, pd0))
        pd1 = min(1.36, max(0.70, pd1))

        st, rd0 = _rng_normal(st, 1.0, 0.158)
        st, rd1 = _rng_normal(st, 1.0, 0.158)
        rd0 = min(1.46, max(0.62, rd0))
        rd1 = min(1.46, max(0.62, rd1))

        st, rz0 = _rng_normal(st, 1.0, 0.145)
        st, rz1 = _rng_normal(st, 1.0, 0.145)
        rz0 = min(1.40, max(0.66, rz0))
        rz1 = min(1.40, max(0.66, rz1))

        st, u_q0 = _rng_uniform(st)
        if u_q0 < 0.028:
            st, qex0 = _rng_uniform_range(st, 700.0, 2900.0)
        else:
            qex0 = -1.0

        st, u_q1 = _rng_uniform(st)
        if u_q1 < 0.028:
            st, qex1 = _rng_uniform_range(st, 700.0, 2900.0)
        else:
            qex1 = -1.0

        for t in range(2):
            for i in range(n_team_players[t]):
                st, pt_val = _rng_normal(st, 1.0, 0.20)
                # Mayor amplitud de cuota terrestre (SD=0.33) compensa compresion simplex en RB1 (~65% share)
                st, pc_val = _rng_normal(st, 1.0, 0.33)
                all_tgt_tilt[sim, t, i] = min(1.62, max(0.48, pt_val))
                all_car_tilt[sim, t, i] = min(1.78, max(0.38, pc_val))

        score_0 = 0
        score_1 = 0
        st, u_coin = _rng_uniform(st)
        pos = 0 if u_coin < 0.5 else 1
        first_half_starter = pos
        second_half_kicked = False

        sec_rem = 3600.0
        yardline = 75.0
        down = 1
        ydstogo = 10.0
        is_ot = False
        reg_diff_home = 0

        while True:
            if not is_ot:
                if sec_rem <= 0.0:
                    reg_diff_home = score_0 - score_1
                    if score_0 == score_1:
                        is_ot = True
                        out_ot[sim] = True
                        sec_rem = 600.0
                        st, u_ot_coin = _rng_uniform(st)
                        pos = 0 if u_ot_coin < 0.5 else 1
                        yardline = 75.0
                        down = 1
                        ydstogo = 10.0
                    else:
                        break
            else:
                if sec_rem <= 0.0:
                    break

            if is_ot:
                qtr = 5
            else:
                qtr = 4 - int((sec_rem - 0.001) // 900.0)
                if qtr < 1:
                    qtr = 1
                elif qtr > 4:
                    qtr = 4

                if (not second_half_kicked) and sec_rem <= 1800.0:
                    second_half_kicked = True
                    sec_rem = 1800.0
                    qtr = 3
                    pos = 1 - first_half_starter
                    yardline = 75.0
                    down = 1
                    ydstogo = 10.0

            diff = (score_0 - score_1) if pos == 0 else (score_1 - score_0)
            if diff >= 9:
                reg = 0
            elif diff >= 1:
                reg = 1
            elif diff == 0:
                reg = 2
            elif diff >= -8:
                reg = 3
            else:
                reg = 4

            if down == 4:
                go_for_it = False
                if ydstogo <= 1.5 and yardline <= 55.0 and yardline > 3.0:
                    st, u_go = _rng_uniform(st)
                    if u_go < 0.54:
                        go_for_it = True
                if (not is_ot) and sec_rem < 540.0 and diff <= -9 and ydstogo <= 7.0 and yardline <= 68.0:
                    go_for_it = True
                if (not is_ot) and sec_rem < 300.0 and diff < 0:
                    if diff < -3 or yardline > 38.0 or ydstogo <= 4.0:
                        go_for_it = True

                if not go_for_it:
                    if yardline <= 38.0:
                        fg_dist = yardline + 17.0
                        fg_prob = max(0.35, min(0.97, 1.05 - 0.011 * max(0.0, fg_dist - 25.0)))
                        sec_rem -= 11.0
                        st, u_fg = _rng_uniform(st)
                        if u_fg < fg_prob:
                            if pos == 0:
                                score_0 += 3
                            else:
                                score_1 += 3
                            if is_ot and abs(score_0 - score_1) > 0 and sec_rem < 420.0:
                                break
                            pos = 1 - pos
                            yardline = 75.0
                        else:
                            pos = 1 - pos
                            yardline = min(80.0, 100.0 - max(20.0, yardline + 7.0))
                    else:
                        sec_rem -= 13.0
                        st, net_punt = _rng_normal(st, 41.5, 6.0)
                        new_opp_yl = 100.0 - max(5.0, yardline - net_punt)
                        if new_opp_yl > 95.0:
                            new_opp_yl = 80.0
                        pos = 1 - pos
                        yardline = max(20.0, min(95.0, new_opp_yl))
                    down = 1
                    ydstogo = min(10.0, yardline)
                    continue

            out_regime_snaps[sim, pos, reg] += 1
            gp_tm = gp0 if pos == 0 else gp1
            pd_tm = pd0 if pos == 0 else pd1
            rd_tm = rd0 if pos == 0 else rd1
            rz_tm = rz0 if pos == 0 else rz1
            qex_tm = qex0 if pos == 0 else qex1

            base_pace = tactics[pos, reg, 0]
            pass_prob = min(0.90, max(0.14, tactics[pos, reg, 1] + gp_tm))
            sack_prob = tactics[pos, reg, 2]
            scr_prob = tactics[pos, reg, 3]

            pace_mult = 1.22
            oob_bonus = 0.0
            shell_catch_boost = 1.0
            sit_pass = pass_prob

            if not is_ot:
                elapsed_frac = (3600.0 - sec_rem) / 3600.0
                if diff <= -9:
                    pace_mult = 0.98 - 0.28 * elapsed_frac
                    oob_bonus = 0.17 * elapsed_frac
                    sit_pass = min(0.91, sit_pass + 0.15 * elapsed_frac)
                    if yardline > 20.0 and sec_rem < 2400.0:
                        shell_catch_boost = 1.08
                elif diff <= -1 and sec_rem < 1150.0:
                    late_u = (1150.0 - sec_rem) / 1150.0
                    pace_mult = 1.08 - 0.25 * late_u
                    oob_bonus = 0.13 * late_u
                    sit_pass = min(0.89, sit_pass + 0.12 * late_u)
                    if yardline > 24.0:
                        shell_catch_boost = 1.04
                elif diff >= 9:
                    pace_mult = 1.24 + 0.30 * elapsed_frac
                    sit_pass = max(0.14, sit_pass - 0.25 * elapsed_frac)
                elif diff >= 1 and sec_rem < 450.0:
                    pace_mult = 1.37
                    sit_pass = max(0.18, sit_pass - 0.18)

            inbounds_clock = base_pace * pace_mult

            if down == 3 and ydstogo >= 5.0:
                sit_pass = min(0.93, sit_pass + 0.18)
            elif down == 1 and abs(ydstogo - 10.0) < 0.5:
                sit_pass = max(0.15, sit_pass - 0.05)
            elif down >= 3 and ydstogo <= 2.0:
                sit_pass = max(0.15, sit_pass - 0.12)

            team_n = n_team_players[pos]
            first_qb = -1
            second_qb = -1
            for i in range(team_n):
                if is_active[pos, i] and max_qtr[pos, i] >= qtr and is_qb[pos, i]:
                    if first_qb < 0:
                        first_qb = i
                    elif second_qb < 0:
                        second_qb = i
                        break

            qb_idx = first_qb
            if second_qb >= 0 and (not is_ot):
                if (qex_tm > 0.0 and sec_rem <= qex_tm) or (sec_rem < 300.0 and abs(diff) >= 25):
                    qb_idx = second_qb

            scale_tm = off_scale[pos]

            qb_cp_mult = 1.0
            qb_ypc_mult = 1.0
            qb_rz_mult = 1.0
            if qb_idx >= 0:
                qb_cp_mult = (max(0.42, eff[pos, reg, qb_idx, 0]) / 0.648) ** 0.75
                qb_ypc_mult = (max(6.5, eff[pos, reg, qb_idx, 1]) / 11.1) ** 0.75
                qb_rz_mult = (max(0.06, eff[pos, reg, qb_idx, 5]) / 0.19) ** 0.60

            is_rz = yardline <= 20.0
            yds_gained = 0.0
            clock_run = inbounds_clock
            turnover = False
            scored_td = False

            st, u_play_type = _rng_uniform(st)
            if u_play_type < sit_pass:
                st, u_db = _rng_uniform(st)
                eff_sack_p = min(0.26, sack_prob / max(0.65, scale_tm ** 0.35))
                if u_db < eff_sack_p:
                    st, sk_yds = _rng_normal(st, 6.8, 2.5)
                    yds_gained = -max(1.0, sk_yds)
                    st, clk_m = _rng_uniform_range(st, 0.92, 1.12)
                    clock_run = inbounds_clock * clk_m
                    st, u_fmb = _rng_uniform(st)
                    if u_fmb < (0.025 / max(0.70, scale_tm)):
                        turnover = True
                elif u_db < eff_sack_p + scr_prob:
                    st, scr_raw = _rng_normal(st, 6.5 * ((scale_tm * rd_tm) ** 0.50), 4.0)
                    yds_gained = max(-1.0, scr_raw)
                    st, clk_m = _rng_uniform_range(st, 0.85, 1.08)
                    clock_run = inbounds_clock * clk_m
                    if qb_idx >= 0:
                        out_stats[sim, pos, qb_idx, 4] += 1.0
                        actual_yds = min(yardline, yds_gained)
                        st, u_scr_td = _rng_uniform(st)
                        if actual_yds >= yardline - 0.01 or (
                            is_rz
                            and yardline <= 10.0
                            and u_scr_td < 0.08 * (scale_tm ** 1.10) * rd_tm * rz_tm
                        ):
                            actual_yds = yardline
                            scored_td = True
                        out_stats[sim, pos, qb_idx, 5] += np.float32(actual_yds)
                        if scored_td:
                            out_stats[sim, pos, qb_idx, 6] += 1.0
                else:
                    if qb_idx >= 0:
                        out_stats[sim, pos, qb_idx, 7] += 1.0

                    throwaway_p = min(0.14, max(0.035, 0.044 + 0.32 * eff_sack_p))
                    st, u_ta = _rng_uniform(st)
                    if u_ta < throwaway_p:
                        yds_gained = 0.0
                        st, clock_run = _rng_uniform_range(st, 4.8, 7.6)
                    else:
                        t_sum = 0.0
                        for i in range(team_n):
                            if is_active[pos, i] and max_qtr[pos, i] >= qtr:
                                t_sum += tgt_shares[pos, reg, i] * all_tgt_tilt[sim, pos, i]
                        st, u_t_raw = _rng_uniform(st)
                        u_t = u_t_raw * t_sum
                        cum = 0.0
                        rec_idx = 0
                        for i in range(team_n):
                            if is_active[pos, i] and max_qtr[pos, i] >= qtr:
                                cum += tgt_shares[pos, reg, i] * all_tgt_tilt[sim, pos, i]
                                if u_t <= cum:
                                    rec_idx = i
                                    break

                        out_stats[sim, pos, rec_idx, 0] += 1.0

                        st, u_int = _rng_uniform(st)
                        if u_int < (0.024 / max(0.62, (scale_tm ** 0.55) * qb_cp_mult)):
                            if qb_idx >= 0:
                                out_stats[sim, pos, qb_idx, 11] += 1.0
                            st, u_p6 = _rng_uniform(st)
                            if (not is_ot) and u_p6 < 0.07:
                                st, u_xp_d = _rng_uniform(st)
                                pts_def = 7 if u_xp_d < 0.94 else 6
                                if pos == 0:
                                    score_1 += pts_def
                                else:
                                    score_0 += pts_def
                                sec_rem -= 10.0
                                yardline = 75.0
                                down = 1
                                ydstogo = 10.0
                                continue
                            turnover = True
                            clock_run = 8.0
                        else:
                            catch_p = min(
                                0.93,
                                eff[pos, reg, rec_idx, 0]
                                * qb_cp_mult
                                * shell_catch_boost
                                * (scale_tm ** 0.14)
                                * (pd_tm ** 0.30),
                            )
                            st, u_cp = _rng_uniform(st)
                            if u_cp < catch_p:
                                ypc_mean = (
                                    eff[pos, reg, rec_idx, 1]
                                    * qb_ypc_mult
                                    * (scale_tm ** 0.32)
                                    * (pd_tm ** 0.76)
                                )
                                ypc_shape = eff[pos, reg, rec_idx, 2]
                                theta = max(0.5, ypc_mean / max(0.5, ypc_shape))
                                st, raw_rec_yds = _rng_gamma(st, ypc_shape, theta)
                                if raw_rec_yds < -2.0:
                                    raw_rec_yds = -2.0

                                actual_yds = min(yardline, raw_rec_yds)
                                rz_td_p = (
                                    eff[pos, reg, rec_idx, 5]
                                    * qb_rz_mult
                                    * (scale_tm ** 1.15)
                                    * (pd_tm ** 0.50)
                                    * rz_tm
                                )
                                st, u_ptd = _rng_uniform(st)
                                if actual_yds >= yardline - 0.01 or (
                                    is_rz and yardline <= 14.0 and u_ptd < rz_td_p * 0.45
                                ):
                                    actual_yds = yardline
                                    scored_td = True

                                out_stats[sim, pos, rec_idx, 1] += 1.0
                                out_stats[sim, pos, rec_idx, 2] += np.float32(actual_yds)
                                if qb_idx >= 0:
                                    out_stats[sim, pos, qb_idx, 8] += 1.0
                                    out_stats[sim, pos, qb_idx, 9] += np.float32(actual_yds)

                                if scored_td:
                                    out_stats[sim, pos, rec_idx, 3] += 1.0
                                    if qb_idx >= 0:
                                        out_stats[sim, pos, qb_idx, 10] += 1.0
                                else:
                                    st, u_rf = _rng_uniform(st)
                                    if u_rf < (0.008 / max(0.70, scale_tm)):
                                        turnover = True

                                yds_gained = actual_yds
                                st, u_oob = _rng_uniform(st)
                                if u_oob < (0.18 + oob_bonus):
                                    st, clock_run = _rng_uniform_range(st, 7.2, 12.8)
                                else:
                                    st, clk_m = _rng_uniform_range(st, 0.92, 1.15)
                                    clock_run = inbounds_clock * clk_m
                            else:
                                yds_gained = 0.0
                                st, clock_run = _rng_uniform_range(st, 4.8, 8.0)
            else:
                c_sum = 0.0
                for i in range(team_n):
                    if is_active[pos, i] and max_qtr[pos, i] >= qtr:
                        c_sum += car_shares[pos, reg, i] * all_car_tilt[sim, pos, i]
                st, u_c_raw = _rng_uniform(st)
                u_c = u_c_raw * c_sum
                cum = 0.0
                rus_idx = 0
                for i in range(team_n):
                    if is_active[pos, i] and max_qtr[pos, i] >= qtr:
                        cum += car_shares[pos, reg, i] * all_car_tilt[sim, pos, i]
                        if u_c <= cum:
                            rus_idx = i
                            break

                ypr_mean = eff[pos, reg, rus_idx, 3] * (scale_tm ** 0.50) * (rd_tm ** 0.78)
                ypr_sd = eff[pos, reg, rus_idx, 4]
                st, u_brk = _rng_uniform(st)
                if u_brk < 0.085:
                    st, exp_tail = _rng_exponential(st, max(2.8, ypr_sd * 1.55))
                    raw_rush = ypr_mean + exp_tail
                else:
                    st, raw_rush = _rng_normal(st, ypr_mean * 0.85, max(1.4, ypr_sd * 0.80))
                if raw_rush < -4.0:
                    raw_rush = -4.0

                actual_yds = min(yardline, raw_rush)
                rz_rtd_p = (
                    eff[pos, reg, rus_idx, 6]
                    * (scale_tm ** 1.15)
                    * (rd_tm ** 0.50)
                    * rz_tm
                )
                st, u_rtd = _rng_uniform(st)
                if actual_yds >= yardline - 0.01 or (
                    is_rz and yardline <= 10.0 and u_rtd < rz_rtd_p * 0.47
                ):
                    actual_yds = yardline
                    scored_td = True

                out_stats[sim, pos, rus_idx, 4] += 1.0
                out_stats[sim, pos, rus_idx, 5] += np.float32(actual_yds)
                if scored_td:
                    out_stats[sim, pos, rus_idx, 6] += 1.0
                else:
                    st, u_fmb_r = _rng_uniform(st)
                    if u_fmb_r < (0.009 / max(0.70, scale_tm)):
                        turnover = True

                yds_gained = actual_yds
                st, u_roob = _rng_uniform(st)
                if u_roob < (0.10 + 0.5 * oob_bonus):
                    st, clock_run = _rng_uniform_range(st, 8.5, 13.8)
                else:
                    st, clk_m = _rng_uniform_range(st, 0.96, 1.18)
                    clock_run = inbounds_clock * clk_m

            sec_rem -= clock_run

            if scored_td:
                if is_ot:
                    pts = 6
                else:
                    st, u_xp = _rng_uniform(st)
                    if u_xp < 0.94:
                        pts = 7
                    else:
                        st, u_2p = _rng_uniform(st)
                        pts = 8 if u_2p < 0.45 else 6
                if pos == 0:
                    score_0 += pts
                else:
                    score_1 += pts
                if is_ot:
                    break
                sec_rem -= 6.0
                pos = 1 - pos
                yardline = 75.0
                down = 1
                ydstogo = 10.0
                continue

            if turnover:
                new_yl = 100.0 - max(5.0, min(95.0, yardline - yds_gained))
                pos = 1 - pos
                yardline = max(15.0, min(95.0, new_yl))
                down = 1
                ydstogo = min(10.0, yardline)
                continue

            yardline -= yds_gained
            if yardline >= 100.0:
                if pos == 0:
                    score_1 += 2
                else:
                    score_0 += 2
                if is_ot:
                    break
                pos = 1 - pos
                yardline = 65.0
                down = 1
                ydstogo = 10.0
                continue

            if yds_gained >= ydstogo - 0.01:
                down = 1
                ydstogo = min(10.0, yardline)
            else:
                down += 1
                ydstogo -= yds_gained
                if down > 4:
                    pos = 1 - pos
                    yardline = max(5.0, min(95.0, 100.0 - yardline))
                    down = 1
                    ydstogo = min(10.0, yardline)

        out_scores[sim, 0] = score_0
        out_scores[sim, 1] = score_1
        out_reg_diff_home[sim] = reg_diff_home

    return out_scores, out_reg_diff_home, out_ot, out_stats, out_regime_snaps


def _pack_bundle_tensors(
    bundle: GameParameterBundle,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.bool_],
    NDArray[np.int32],
    NDArray[np.bool_],
    NDArray[np.int32],
]:
    teams: tuple[TeamParameterBundle, TeamParameterBundle] = (bundle.home, bundle.away)
    max_p = max(len(bundle.home.players), len(bundle.away.players))

    tactics = np.zeros((2, 5, 4), dtype=np.float64)
    tgt_shares = np.zeros((2, 5, max_p), dtype=np.float64)
    car_shares = np.zeros((2, 5, max_p), dtype=np.float64)
    eff = np.zeros((2, 5, max_p, 7), dtype=np.float64)
    is_active = np.zeros((2, max_p), dtype=np.bool_)
    max_qtr = np.zeros((2, max_p), dtype=np.int32)
    is_qb = np.zeros((2, max_p), dtype=np.bool_)
    n_team_players = np.array([len(bundle.home.players), len(bundle.away.players)], dtype=np.int32)

    for t_idx, tm in enumerate(teams):
        for r_idx, reg in enumerate(ALL_REGIMES):
            tp = tm.tactics_by_regime[reg]
            tactics[t_idx, r_idx, 0] = tp.seconds_per_play
            tactics[t_idx, r_idx, 1] = tp.pass_play_prob
            tactics[t_idx, r_idx, 2] = tp.sack_rate_given_dropback
            tactics[t_idx, r_idx, 3] = tp.qb_scramble_rate_given_dropback

        for p_idx, p in enumerate(tm.players):
            is_active[t_idx, p_idx] = p.override.is_active
            max_qtr[t_idx, p_idx] = p.override.max_quarter_active
            is_qb[t_idx, p_idx] = p.position == "QB"
            for r_idx, reg in enumerate(ALL_REGIMES):
                tgt_shares[t_idx, r_idx, p_idx] = p.target_share_by_regime[reg]
                car_shares[t_idx, r_idx, p_idx] = p.carry_share_by_regime[reg]
                ep = p.efficiency_by_regime[reg]
                eff[t_idx, r_idx, p_idx, 0] = ep.catch_prob_given_target
                eff[t_idx, r_idx, p_idx, 1] = ep.yards_per_catch_mean
                eff[t_idx, r_idx, p_idx, 2] = ep.yards_per_catch_shape
                eff[t_idx, r_idx, p_idx, 3] = ep.yards_per_carry_mean
                eff[t_idx, r_idx, p_idx, 4] = ep.yards_per_carry_sd
                eff[t_idx, r_idx, p_idx, 5] = ep.td_prob_redzone_target
                eff[t_idx, r_idx, p_idx, 6] = ep.td_prob_redzone_carry

    return tactics, tgt_shares, car_shares, eff, is_active, max_qtr, is_qb, n_team_players


def _vectorized_regime_strings(diffs: NDArray[np.int16]) -> NDArray[Any]:
    idx = np.full(diffs.shape[0], 4, dtype=np.int8)
    idx[diffs >= -8] = 3
    idx[diffs == 0] = 2
    idx[diffs >= 1] = 1
    idx[diffs >= 9] = 0
    labels = np.array([r.value for r in ALL_REGIMES], dtype="U20")
    return labels[idx]


def run_monte_carlo_simulation(
    bundle: GameParameterBundle,
    n_sims: int = 10_000,
    seed: int = 2026,
    market_anchor_weight: float = 0.78,
) -> SimulationOutput:
    if n_sims < 50:
        raise ValueError("n_sims debe ser al menos 50.")

    tactics, tgt_shares, car_shares, eff, is_active, max_qtr, is_qb, n_team_players = _pack_bundle_tensors(bundle)

    implied_home = max(7.0, 0.5 * (bundle.context.market_total_line + bundle.context.nflverse_spread_line))
    implied_away = max(7.0, 0.5 * (bundle.context.market_total_line - bundle.context.nflverse_spread_line))

    warmup_n = min(1_200, max(500, n_sims // 4))
    neutral_scale = np.array([1.0, 1.0], dtype=np.float64)
    warmup_seeds = _build_sim_seeds(warmup_n, seed + 99991)
    raw_scores, _, _, _, _ = _simulate_batch_kernel(
        warmup_n,
        warmup_seeds,
        tactics,
        tgt_shares,
        car_shares,
        eff,
        is_active,
        max_qtr,
        is_qb,
        n_team_players,
        neutral_scale,
    )
    raw_h = max(6.0, float(np.mean(raw_scores[:, 0])))
    raw_a = max(6.0, float(np.mean(raw_scores[:, 1])))

    w_mkt = max(0.0, min(1.0, market_anchor_weight))
    target_h = w_mkt * implied_home + (1.0 - w_mkt) * raw_h
    target_a = w_mkt * implied_away + (1.0 - w_mkt) * raw_a

    cal_scale = np.array(
        [
            min(1.48, max(0.58, (target_h / raw_h) ** 0.70)),
            min(1.48, max(0.58, (target_a / raw_a) ** 0.70)),
        ],
        dtype=np.float64,
    )

    main_seeds = _build_sim_seeds(n_sims, seed)
    scores, reg_diff_home, ot_flags, stats, regime_snaps = _simulate_batch_kernel(
        n_sims,
        main_seeds,
        tactics,
        tgt_shares,
        car_shares,
        eff,
        is_active,
        max_qtr,
        is_qb,
        n_team_players,
        cal_scale,
    )

    regime_labels_arr = np.array([r.value for r in ALL_REGIMES], dtype="U20")
    sim_ids = np.arange(n_sims, dtype=np.int32)
    teams_tuple: tuple[TeamParameterBundle, TeamParameterBundle] = (bundle.home, bundle.away)

    frames: list[pl.DataFrame] = []
    for t_idx, tm in enumerate(teams_tuple):
        sign = 1 if t_idx == 0 else -1
        team_final_diff: NDArray[np.int16] = (sign * (scores[:, 0] - scores[:, 1])).astype(np.int16)
        team_reg_diff: NDArray[np.int16] = (sign * reg_diff_home).astype(np.int16)

        final_reg_arr = _vectorized_regime_strings(team_final_diff)
        reg_end_arr = _vectorized_regime_strings(team_reg_diff)
        dom_idx = np.argmax(regime_snaps[:, t_idx, :], axis=1)
        dom_reg_arr = regime_labels_arr[dom_idx]

        s_sim = pl.Series("sim_id", sim_ids)
        s_diff = pl.Series("team_final_diff", team_final_diff)
        s_reg_end = pl.Series("regulation_end_regime", reg_end_arr.tolist(), dtype=pl.String)
        s_final = pl.Series("final_regime", final_reg_arr.tolist(), dtype=pl.String)
        s_dom = pl.Series("dominant_regime", dom_reg_arr.tolist(), dtype=pl.String)
        s_ot = pl.Series("went_to_ot", ot_flags)
        s_tm = pl.Series("team_abbr", [tm.team_abbr] * n_sims, dtype=pl.String)

        for p_idx, p in enumerate(tm.players):
            if not p.override.is_active:
                continue
            p_st = stats[:, t_idx, p_idx, :]
            frames.append(
                pl.DataFrame([
                    s_sim,
                    pl.Series("gsis_id", [p.gsis_id] * n_sims, dtype=pl.String),
                    pl.Series("full_name", [p.full_name] * n_sims, dtype=pl.String),
                    s_tm,
                    pl.Series("position", [p.position] * n_sims, dtype=pl.String),
                    pl.Series("targets", p_st[:, 0].astype(np.int16)),
                    pl.Series("receptions", p_st[:, 1].astype(np.int16)),
                    pl.Series("receiving_yards", p_st[:, 2].astype(np.float32)),
                    pl.Series("receiving_tds", p_st[:, 3].astype(np.int16)),
                    pl.Series("carries", p_st[:, 4].astype(np.int16)),
                    pl.Series("rushing_yards", p_st[:, 5].astype(np.float32)),
                    pl.Series("rushing_tds", p_st[:, 6].astype(np.int16)),
                    pl.Series("pass_attempts", p_st[:, 7].astype(np.int16)),
                    pl.Series("completions", p_st[:, 8].astype(np.int16)),
                    pl.Series("passing_yards", p_st[:, 9].astype(np.float32)),
                    pl.Series("passing_tds", p_st[:, 10].astype(np.int16)),
                    pl.Series("interceptions", p_st[:, 11].astype(np.int16)),
                    s_diff,
                    s_reg_end,
                    s_final,
                    s_dom,
                    s_ot,
                ])
            )

    _ = classify_score_diff(0)
    ledger = validate_simulation_ledger(pl.concat(frames, how="vertical"))
    return SimulationOutput(
        ledger=ledger,
        home_scores=scores[:, 0],
        away_scores=scores[:, 1],
        regulation_home_diffs=reg_diff_home,
        went_to_ot=ot_flags,
        calibrated_scales=(float(cal_scale[0]), float(cal_scale[1])),
    )
"""


APP_DASHBOARD_V3B = """
# Archivo: app_dashboard.py
\"\"\"
Interfaz Grafica Analitica v3B (Solo Lectura sobre Capas 0 a 5) - NFL Scenario Engine.
Incluye motor paralelo Numba, ingesta automatica del Reporte Oficial de Lesiones NFL (injuries.parquet),
contraste automatico Modo Oscuro (WCAG) y Pestana 5 de Auditoria Walk-Forward.
Ejecutar con: python -m streamlit run app_dashboard.py
\"\"\"
from __future__ import annotations

import sys
from pathlib import Path as _Path

_SRC = str(_Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import json
from pathlib import Path
from typing import Any
import numpy as np
import polars as pl
import streamlit as st

from contracts.bundle import AvailabilityOverride, GameParameterBundle
from contracts.regimes import ALL_REGIMES, ScoreRegime
from evaluation.actuals import ActualGameOutcome, extract_game_actual_player_stats
from features.point_in_time import PBP_CANONICAL_COLUMNS, build_point_in_time_pbp
from ingestion.canonical_store import sync_canonical_store
from models.bundle_builder import build_game_parameter_bundle
from models.common import ensure_pbp_indicators, normalize_team_abbr, safe_float
from models.injury_report import (
    InjuryReportEntry,
    build_auto_injury_overrides,
    extract_game_injury_report,
    merge_injury_and_manual_overrides,
)
from models.lgbm_models import ROSTER_SLIM_COLS, SNAP_SLIM_COLS, WeeklyModelContext, build_weekly_model_context
from scenarios.aggregator import (
    summarize_matchup_macro,
    summarize_players_by_scenario,
    summarize_players_overall,
)
from simulator.monte_carlo import SimulationOutput, run_monte_carlo_simulation
from ui.charts import (
    SCENARIO_SHORT_AXIS,
    build_backtest_reliability_chart,
    build_head_to_head_distribution_chart,
    build_player_scenario_violin,
    build_scenario_probability_bar,
    build_team_volume_comparison_chart,
)
from ui.visual_assets import (
    TeamVisualIdentity,
    build_player_headshot_lookup,
    build_team_visual_catalog,
    resolve_player_photo,
)

st.set_page_config(
    page_title="NFL Scenario Engine - Proyecciones Monte Carlo",
    page_icon="🏈",
    layout="wide",
)


@st.cache_data(show_spinner="Cargando almacen canonico Parquet en memoria...")
def load_canonical_tables(refresh_token: int) -> dict[str, pl.DataFrame]:
    _ = refresh_token
    c_dir = Path("data") / "canonical"
    req = ["pbp.parquet", "schedules.parquet", "rosters_weekly.parquet", "snap_counts.parquet", "players.parquet"]
    if not all((c_dir / f).exists() for f in req):
        sync_canonical_store(seasons=[2025, 2026], base_data_dir=Path("data"))

    pbp_raw = pl.read_parquet(c_dir / "pbp.parquet")
    avail_pbp = [c for c in PBP_CANONICAL_COLUMNS if c in pbp_raw.columns]
    pbp = pbp_raw.select(avail_pbp)

    schedules = pl.read_parquet(c_dir / "schedules.parquet")
    rosters_raw = pl.read_parquet(c_dir / "rosters_weekly.parquet")
    r_cols = [c for c in ROSTER_SLIM_COLS if c in rosters_raw.columns]
    extra_r = [c for c in ("headshot", "headshot_url") if c in rosters_raw.columns]
    rosters = rosters_raw.select(r_cols + extra_r)

    snaps_raw = pl.read_parquet(c_dir / "snap_counts.parquet")
    s_cols = [c for c in SNAP_SLIM_COLS if c in snaps_raw.columns]
    snaps = snaps_raw.select(s_cols)

    players = pl.read_parquet(c_dir / "players.parquet")
    teams = pl.read_parquet(c_dir / "teams.parquet") if (c_dir / "teams.parquet").exists() else pl.DataFrame()
    injuries = pl.read_parquet(c_dir / "injuries.parquet") if (c_dir / "injuries.parquet").exists() else pl.DataFrame()

    return {
        "pbp": pbp,
        "schedules": schedules,
        "rosters": rosters,
        "snaps": snaps,
        "players": players,
        "teams": teams,
        "injuries": injuries,
    }


@st.cache_resource(show_spinner="Entrenando contexto semanal LightGBM Point-in-Time...")
def get_cached_weekly_context(
    as_of_season: int,
    as_of_week: int,
    refresh_token: int,
) -> WeeklyModelContext:
    tables = load_canonical_tables(refresh_token)
    pbp_pit = ensure_pbp_indicators(
        build_point_in_time_pbp(tables["pbp"], as_of_season=as_of_season, as_of_week=as_of_week)
    )
    rosters_pit = tables["rosters"].filter(
        (pl.col("season") < as_of_season)
        | ((pl.col("season") == as_of_season) & (pl.col("week") <= as_of_week))
    )
    snaps_pit = tables["snaps"].filter(
        (pl.col("season") < as_of_season)
        | ((pl.col("season") == as_of_season) & (pl.col("week") <= as_of_week))
    )
    return build_weekly_model_context(
        pbp_pit=pbp_pit,
        rosters_pit=rosters_pit,
        as_of_season=as_of_season,
        as_of_week=as_of_week,
        snaps_pit=snaps_pit,
    )


def _run_simulation_pipeline(
    tables: dict[str, pl.DataFrame],
    weekly_ctx: WeeklyModelContext,
    game_id: str,
    as_of_s: int,
    as_of_w: int,
    overrides: dict[str, AvailabilityOverride],
    n_sims: int,
) -> tuple[GameParameterBundle, SimulationOutput]:
    bundle = build_game_parameter_bundle(
        pbp=weekly_ctx.pbp_ready,
        schedules=tables["schedules"],
        rosters_weekly=tables["rosters"],
        snap_counts=tables["snaps"],
        game_id=game_id,
        as_of_season=as_of_s,
        as_of_week=as_of_w,
        overrides=overrides,
        weekly_ctx=weekly_ctx,
        use_pregame_lineup=True,
    )
    sim_out = run_monte_carlo_simulation(bundle, n_sims=n_sims, seed=2026)
    return bundle, sim_out


def _render_matchup_header(
    bundle: GameParameterBundle,
    sim_out: SimulationOutput,
    away_vis: TeamVisualIdentity,
    home_vis: TeamVisualIdentity,
    sched_row: dict[str, Any],
) -> None:
    macro = summarize_matchup_macro(sim_out, home_team=home_vis.team_abbr, away_team=away_vis.team_abbr)
    ctx = bundle.context
    weather_txt = (
        "Estadio Techado / Domo (70 F)"
        if ctx.is_dome
        else f"Exterior | Viento: {ctx.wind_mph:.0f} mph | Temp: {ctx.temp_f:.0f} F"
    )
    fav_txt = (
        f"{home_vis.team_abbr} -{abs(ctx.nflverse_spread_line):.1f}"
        if ctx.nflverse_spread_line >= 0
        else f"{away_vis.team_abbr} -{abs(ctx.nflverse_spread_line):.1f}"
    )

    col_a, col_mid, col_h = st.columns([3, 4, 3])
    with col_a:
        st.markdown(
            f"<div style='background: linear-gradient(135deg, {away_vis.primary_color}44, #0F172A55); "
            f"border-left: 6px solid {away_vis.accent_color}; padding: 14px; border-radius: 10px; text-align: center;'>"
            f"<img src='{away_vis.logo_url}' width='78' style='margin-bottom:6px;'/><br/>"
            f"<span style='font-size:1.25rem; font-weight:800; color:#F8FAFC;'>{away_vis.team_name}</span><br/>"
            f"<span style='font-size:2.15rem; font-weight:900; color:{away_vis.accent_color};'>{macro.away_mean_pts:.1f} pts</span><br/>"
            f"<span style='font-size:0.95rem; color:#E2E8F0;'>Prob. Victoria: <b>{macro.away_win_prob * 100:.1f}%</b></span>"
            f"</div>",
            unsafe_allow_html=True,
        )

    with col_mid:
        st.markdown(
            f"<div style='padding: 12px; border-radius: 10px; text-align: center; border: 1px solid #47556966;'>"
            f"<span style='font-size:0.85rem; text-transform:uppercase; letter-spacing:1px; color:#94A3B8;'>"
            f"Temporada {ctx.season} • Semana {ctx.week} • Corte Point-in-Time: Sem {ctx.as_of_week}</span><br/>"
            f"<span style='font-size:1.55rem; font-weight:800;'>{away_vis.team_abbr} @ {home_vis.team_abbr}</span><br/>"
            f"<span style='font-size:0.92rem;'>Favorito Linea: <b>{fav_txt}</b> | Total: <b>{ctx.market_total_line:.1f}</b></span><br/>"
            f"<span style='font-size:0.88rem;'>{weather_txt}</span><br/>"
            f"<span style='font-size:0.88rem;'>Simulaciones Multi-Nucleo: <b>{macro.n_sims:,}</b> | Tiempo Extra (OT): <b>{macro.overtime_prob * 100:.1f}%</b></span>"
            f"</div>",
            unsafe_allow_html=True,
        )
        if sched_row.get("home_score") is not None and sched_row.get("away_score") is not None:
            with st.expander("Ver Resultado Real Observado (Auditoria Post-Partido)"):
                hs_real = int(round(safe_float(sched_row.get("home_score"))))
                as_real = int(round(safe_float(sched_row.get("away_score"))))
                st.info(
                    f"Marcador Final Real: **{away_vis.team_abbr} {as_real} - {hs_real} {home_vis.team_abbr}** "
                    f"(Proyectado pre-partido sin fuga temporal: {away_vis.team_abbr} {macro.away_mean_pts:.1f} - "
                    f"{macro.home_mean_pts:.1f} {home_vis.team_abbr})"
                )

    with col_h:
        st.markdown(
            f"<div style='background: linear-gradient(225deg, {home_vis.primary_color}44, #0F172A55); "
            f"border-right: 6px solid {home_vis.accent_color}; padding: 14px; border-radius: 10px; text-align: center;'>"
            f"<img src='{home_vis.logo_url}' width='78' style='margin-bottom:6px;'/><br/>"
            f"<span style='font-size:1.25rem; font-weight:800; color:#F8FAFC;'>{home_vis.team_name}</span><br/>"
            f"<span style='font-size:2.15rem; font-weight:900; color:{home_vis.accent_color};'>{macro.home_mean_pts:.1f} pts</span><br/>"
            f"<span style='font-size:0.95rem; color:#E2E8F0;'>Prob. Victoria: <b>{macro.home_win_prob * 100:.1f}%</b></span>"
            f"</div>",
            unsafe_allow_html=True,
        )


def _render_walk_forward_audit_tab() -> None:
    eval_dir = Path("data") / "evaluations"
    json_files = sorted(eval_dir.glob("*.json"), reverse=True) if eval_dir.exists() else []
    if not json_files:
        st.info(
            "Aun no hay reportes JSON guardados en `data/evaluations/`. "
            "Ejecuta `python evaluar_walk_forward.py --start-week 10 --end-week 15 --save-baseline` para poblar esta vista."
        )
        return

    sel_file = st.selectbox(
        "Reporte Oficial Walk-Forward Guardado",
        options=json_files,
        format_func=lambda p: p.name,
    )
    rep = json.loads(sel_file.read_text(encoding="utf-8"))

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Partidos Auditados (Fuera de Muestra)",
        f"{int(rep['n_games'])} juegos",
        f"Sem {rep['start_week']} a {rep['end_week']} ({rep['season']})",
    )
    k2.metric(
        "CRPS Global Jugadores",
        f"{float(rep['overall_player_crps']):.2f} yds",
        f"Skill: {float(rep['overall_crps_skill']) * 100:+.1f}% vs Base ({float(rep['overall_baseline_crps']):.2f})",
    )
    k3.metric(
        "Cobertura Intervalo P10-P90",
        f"{float(rep['overall_coverage_80']):.1f}%",
        "Meta nominal: 80.0%",
    )
    k4.metric(
        "Brier 5 Escenarios (BSS)",
        f"{float(rep['scenario_brier_model']):.4f}",
        f"Skill: {float(rep['scenario_brier_skill']) * 100:+.2f}% | Ganador: {float(rep['winner_accuracy']):.1f}%",
    )

    c_chart, c_table = st.columns([5, 5])
    with c_chart:
        st.plotly_chart(build_backtest_reliability_chart(rep), use_container_width=True)
    with c_table:
        st.markdown("#### Calibracion Auditada por Posicion (`Capa 5`)")
        pos_rows: list[dict[str, Any]] = []
        for pm in rep.get("by_position", []):
            pos_rows.append({
                "Pos": pm["position_group"],
                "N": int(pm["n_player_games"]),
                "CRPS Modelo": float(pm["crps_model"]),
                "CRPS Base": float(pm["crps_baseline"]),
                "Skill %": f"{float(pm['crps_skill_score']) * 100:+.1f}%",
                "MAE P50": float(pm["mae_p50_model"]),
                "Sesgo P50": f"{float(pm['bias_p50']):+.2f}",
                "Cob P10-90": f"{float(pm['coverage_p10_p90']):.1f}%",
            })
        st.dataframe(pos_rows, hide_index=True, use_container_width=True)


def main() -> None:
    if "refresh_token" not in st.session_state:
        st.session_state["refresh_token"] = 0

    tables = load_canonical_tables(int(st.session_state["refresh_token"]))
    team_catalog = build_team_visual_catalog(tables["teams"])
    headshot_lookup = build_player_headshot_lookup(tables["players"], tables["rosters"])

    schedules = tables["schedules"]
    pbp = tables["pbp"]

    with st.sidebar:
        st.markdown("## 🏈 Panel de Control NFL")
        if st.button("🔄 Actualizar datos y lesiones (nflverse)", use_container_width=True):
            with st.spinner("Sincronizando tablas Parquet, logos y reporte de lesiones desde nflverse..."):
                sync_canonical_store(seasons=[2025, 2026], base_data_dir=Path("data"))
                st.session_state["refresh_token"] = int(st.session_state["refresh_token"]) + 1
                st.rerun()

        seasons_avail = sorted([int(x) for x in schedules["season"].drop_nulls().unique().to_list()], reverse=True)
        sel_season = st.selectbox("Temporada", seasons_avail, index=0)

        weeks_avail = sorted(
            [
                int(x)
                for x in schedules.filter((pl.col("season") == sel_season) & (pl.col("week") >= 2))["week"]
                .drop_nulls()
                .unique()
                .to_list()
            ]
        )
        default_wk_idx = weeks_avail.index(16) if 16 in weeks_avail else (len(weeks_avail) - 1)
        sel_week = st.selectbox("Semana a Proyectar", weeks_avail, index=default_wk_idx)

        wk_games_df = schedules.filter((pl.col("season") == sel_season) & (pl.col("week") == sel_week)).sort("game_id")
        game_rows = wk_games_df.to_dicts()
        game_options = [str(r["game_id"]) for r in game_rows]

        def _fmt_game(gid: str) -> str:
            r = next(x for x in game_rows if str(x["game_id"]) == gid)
            aw = normalize_team_abbr(str(r["away_team"]))
            hm = normalize_team_abbr(str(r["home_team"]))
            sp = safe_float(r.get("spread_line"), 0.0)
            tag = "FINAL" if r.get("home_score") is not None else "PROX"
            return f"{aw} @ {hm} (Spread Loc {sp:+.1f}) [{tag}]"

        sel_game_id = st.selectbox("Partido", game_options, format_func=_fmt_game)
        n_sims = st.select_slider("Simulaciones Monte Carlo", options=[2_000, 5_000, 10_000], value=5_000)

        sched_row = next(x for x in game_rows if str(x["game_id"]) == sel_game_id)
        is_upcoming_game = sched_row.get("home_score") is None
        sel_away_norm = normalize_team_abbr(str(sched_row["away_team"]))
        sel_home_norm = normalize_team_abbr(str(sched_row["home_team"]))

        as_of_s = sel_season
        max_pbp_w = int(
            pbp.filter(pl.col("season") == sel_season).select(pl.col("week").max().alias("m")).to_dicts()[0]["m"]
        )
        as_of_w = min(sel_week - 1, max_pbp_w)
        st.info(f"🔒 Candado Point-in-Time: entrena solo hasta **Temporada {as_of_s}, Semana {as_of_w}**.")

        weekly_ctx = get_cached_weekly_context(as_of_s, as_of_w, int(st.session_state["refresh_token"]))

        base_bundle_preview = build_game_parameter_bundle(
            pbp=weekly_ctx.pbp_ready,
            schedules=schedules,
            rosters_weekly=tables["rosters"],
            snap_counts=tables["snaps"],
            game_id=sel_game_id,
            as_of_season=as_of_s,
            as_of_week=as_of_w,
            weekly_ctx=weekly_ctx,
            use_pregame_lineup=True,
        )
        tracked_skill_ids = {
            p.gsis_id for p in (list(base_bundle_preview.away.players) + list(base_bundle_preview.home.players))
        }

        # Reporte oficial de lesiones de la semana (filtrado a jugadores ofensivos del bundle)
        all_inj_entries: list[InjuryReportEntry] = [
            e
            for e in extract_game_injury_report(
                injuries_df=tables["injuries"],
                season=sel_season,
                week=sel_week,
                home_team=sel_home_norm,
                away_team=sel_away_norm,
            )
            if e.gsis_id in tracked_skill_ids
        ]

        st.markdown("---")
        st.markdown("### 🩺 Lesiones Oficiales y Playoffs")
        use_official_injuries = st.checkbox(
            f"Aplicar reporte oficial NFL ({len(all_inj_entries)} detectados)",
            value=is_upcoming_game and (len(all_inj_entries) > 0),
            help="Traduce automaticamente Out, Doubtful y Questionable (DNP/Limited) desde injuries.parquet.",
        )
        auto_inj_overrides = (
            build_auto_injury_overrides(all_inj_entries, include_questionable=True)
            if use_official_injuries
            else {}
        )
        if all_inj_entries and use_official_injuries:
            with st.expander(f"Ver {len(all_inj_entries)} jugadores en reporte oficial"):
                for ie in all_inj_entries:
                    st.caption(
                        f"**{ie.full_name}** ({ie.team_abbr} - {ie.position}) • `{ie.report_status}` "
                        f"({ie.primary_injury}) → {ie.summary_note}"
                    )

        roster_preview = [
            p for p in (list(base_bundle_preview.away.players) + list(base_bundle_preview.home.players))
            if p.override.is_active
        ]
        label_to_id = {
            f"{p.full_name} ({base_bundle_preview.away.team_abbr if p in base_bundle_preview.away.players else base_bundle_preview.home.team_abbr} - {p.position})": p.gsis_id
            for p in roster_preview
        }
        player_labels = list(label_to_id.keys())

        out_selected = st.multiselect("Marcar BAJA Manual (OUT)", options=player_labels)
        rest_q2_selected = st.multiselect(
            "Descanso Playoffs tras 2do Cuarto (Q2)",
            options=[x for x in player_labels if x not in out_selected],
        )
        limited_selected = st.multiselect(
            "Jugador Tocado / Limitado Manual",
            options=[x for x in player_labels if x not in out_selected and x not in rest_q2_selected],
        )
        lim_snap_pct = 70
        lim_eff_pct = 90
        if limited_selected:
            lim_snap_pct = st.slider("Tope de Cuota (% Snap Cap)", min_value=25, max_value=95, value=70, step=5)
            lim_eff_pct = st.slider("Multiplicador de Eficiencia (%)", min_value=65, max_value=100, value=90, step=5)

    manual_overrides: dict[str, AvailabilityOverride] = {}
    for lbl in out_selected:
        manual_overrides[label_to_id[lbl]] = AvailabilityOverride(is_active=False)
    for lbl in rest_q2_selected:
        manual_overrides[label_to_id[lbl]] = AvailabilityOverride(is_active=True, max_quarter_active=2)
    for lbl in limited_selected:
        manual_overrides[label_to_id[lbl]] = AvailabilityOverride(
            is_active=True,
            snap_cap_share=float(lim_snap_pct) / 100.0,
            efficiency_multiplier=float(lim_eff_pct) / 100.0,
        )

    effective_overrides = merge_injury_and_manual_overrides(auto_inj_overrides, manual_overrides)

    bundle, sim_out = _run_simulation_pipeline(
        tables=tables,
        weekly_ctx=weekly_ctx,
        game_id=sel_game_id,
        as_of_s=as_of_s,
        as_of_w=as_of_w,
        overrides=effective_overrides,
        n_sims=n_sims,
    )

    home_abbr = bundle.home.team_abbr
    away_abbr = bundle.away.team_abbr
    home_vis = team_catalog[home_abbr]
    away_vis = team_catalog[away_abbr]

    _render_matchup_header(bundle, sim_out, away_vis, home_vis, sched_row)

    macro = summarize_matchup_macro(sim_out, home_team=home_abbr, away_team=away_abbr)
    overall_df = summarize_players_overall(sim_out.ledger)
    by_scen_df = summarize_players_by_scenario(sim_out.ledger)

    tab_macro, tab_rosters, tab_player, tab_compare, tab_audit = st.tabs([
        "📊 1. Escenarios y Panorama Macro",
        "📋 2. Plantillas, Fotos y Tablas",
        "🎯 3. Curvas por Jugador y Escenario",
        "⚔️ 4. Comparador Cara a Cara / Lesiones",
        "🛡️ 5. Auditoria Walk-Forward (Capa 5)",
    ])

    with tab_macro:
        st.plotly_chart(build_scenario_probability_bar(macro, home_vis, away_vis), use_container_width=True)
        c_left, c_right = st.columns([6, 4])
        with c_left:
            st.plotly_chart(
                build_team_volume_comparison_chart(overall_df, home_vis, away_vis, top_n_per_team=5),
                use_container_width=True,
            )
        with c_right:
            st.markdown("#### Perfil Tactico por Escenario (`M1 LightGBM PROE`)")
            tact_rows: list[dict[str, Any]] = []
            for reg in ALL_REGIMES:
                ta = bundle.away.tactics_by_regime[reg]
                th = bundle.home.tactics_by_regime[reg]
                tact_rows.append({
                    "Escenario": SCENARIO_SHORT_AXIS[reg],
                    f"{away_abbr} %Pase": f"{ta.pass_play_prob * 100:.1f}%",
                    f"{away_abbr} Ritmo": f"{ta.seconds_per_play:.1f}s",
                    f"{home_abbr} %Pase": f"{th.pass_play_prob * 100:.1f}%",
                    f"{home_abbr} Ritmo": f"{th.seconds_per_play:.1f}s",
                })
            st.dataframe(pl.DataFrame(tact_rows).to_pandas(), hide_index=True, use_container_width=True)

    with tab_rosters:
        f_col1, f_col2 = st.columns([3, 3])
        with f_col1:
            team_filter = st.radio(
                "Filtrar Equipo",
                options=["Ambos", away_abbr, home_abbr],
                horizontal=True,
            )
        with f_col2:
            pos_filter = st.multiselect(
                "Filtrar Posicion",
                options=["QB", "RB", "WR", "TE", "FB"],
                default=["QB", "RB", "WR", "TE"],
            )

        filt_ov = overall_df.filter(pl.col("position").is_in(pos_filter))
        if team_filter != "Ambos":
            filt_ov = filt_ov.filter(pl.col("team_abbr") == team_filter)

        qbs_df = filt_ov.filter((pl.col("position") == "QB") & (pl.col("pass_att_mean") >= 1.5))
        if not qbs_df.is_empty():
            st.markdown("#### Quarterbacks (`QB`)")
            qb_table_rows: list[dict[str, Any]] = []
            for r in qbs_df.to_dicts():
                tm = str(r["team_abbr"])
                vis = home_vis if tm == home_abbr else away_vis
                qb_table_rows.append({
                    "Foto": resolve_player_photo(str(r["gsis_id"]), str(r["full_name"]), vis, headshot_lookup),
                    "Logo": vis.logo_url,
                    "Jugador": str(r["full_name"]),
                    "Equipo": tm,
                    "Att / Comp": f"{float(r['pass_att_mean']):.1f} / {float(r['pass_comp_mean']):.1f}",
                    "Piso P10 (Yds)": float(r["pass_yds_p10"]),
                    "Mediana P50 (Yds)": float(r["pass_yds_p50"]),
                    "Techo P90 (Yds)": float(r["pass_yds_p90"]),
                    "Pass TDs (Media)": float(r["pass_tds_mean"]),
                    "Rush Yds P50": float(r["rush_yds_p50"]),
                })
            st.dataframe(
                qb_table_rows,
                column_config={
                    "Foto": st.column_config.ImageColumn("Foto", width="small"),
                    "Logo": st.column_config.ImageColumn("Club", width="small"),
                    "Mediana P50 (Yds)": st.column_config.NumberColumn("Mediana P50", format="%.0f yds"),
                    "Piso P10 (Yds)": st.column_config.NumberColumn("Piso P10", format="%.0f yds"),
                    "Techo P90 (Yds)": st.column_config.NumberColumn("Techo P90", format="%.0f yds"),
                },
                hide_index=True,
                use_container_width=True,
            )

        skill_df = filt_ov.filter(pl.col("position") != "QB").sort("scrim_yds_p50", descending=True)
        if not skill_df.is_empty():
            st.markdown("#### Receptores y Corredores (`RB / WR / TE`)")
            sk_rows: list[dict[str, Any]] = []
            for r in skill_df.to_dicts():
                tm = str(r["team_abbr"])
                vis = home_vis if tm == home_abbr else away_vis
                sk_rows.append({
                    "Foto": resolve_player_photo(str(r["gsis_id"]), str(r["full_name"]), vis, headshot_lookup),
                    "Logo": vis.logo_url,
                    "Jugador": str(r["full_name"]),
                    "Equipo": tm,
                    "Pos": str(r["position"]),
                    "Tgt / Rec": f"{float(r['tgt_mean']):.1f} / {float(r['rec_mean']):.1f}",
                    "Rec P10/P50/P90": f"{float(r['rec_yds_p10']):.0f} / {float(r['rec_yds_p50']):.0f} / {float(r['rec_yds_p90']):.0f}",
                    "Carries": float(r["car_mean"]),
                    "Rush P10/P50/P90": f"{float(r['rush_yds_p10']):.0f} / {float(r['rush_yds_p50']):.0f} / {float(r['rush_yds_p90']):.0f}",
                    "Total P10/P50/P90": f"{float(r['scrim_yds_p10']):.0f} / {float(r['scrim_yds_p50']):.0f} / {float(r['scrim_yds_p90']):.0f}",
                    "Total Yds P50": float(r["scrim_yds_p50"]),
                    "Prob 1+ TD": float(r["anytime_td_pct"]),
                })
            st.dataframe(
                sk_rows,
                column_config={
                    "Foto": st.column_config.ImageColumn("Foto", width="small"),
                    "Logo": st.column_config.ImageColumn("Club", width="small"),
                    "Total Yds P50": st.column_config.NumberColumn("Total P50", format="%.0f yds"),
                    "Prob 1+ TD": st.column_config.ProgressColumn(
                        "Prob. 1+ TD",
                        format="%.1f%%",
                        min_value=0.0,
                        max_value=100.0,
                    ),
                },
                hide_index=True,
                use_container_width=True,
            )

        csv_bytes = filt_ov.write_csv().encode("utf-8")
        st.download_button(
            "⬇️ Descargar Tabla de Proyecciones (CSV)",
            data=csv_bytes,
            file_name=f"proyecciones_{sel_game_id}.csv",
            mime="text/csv",
        )

    ov_dicts = overall_df.to_dicts()
    p_selector_map = {
        f"{r['full_name']} ({r['team_abbr']} - {r['position']})": r for r in ov_dicts
    }

    with tab_player:
        chosen_lbl = st.selectbox("Selecciona un Jugador para inspeccionar sus 5 Escenarios", list(p_selector_map.keys()))
        p_info = p_selector_map[chosen_lbl]
        p_gid = str(p_info["gsis_id"])
        p_tm = str(p_info["team_abbr"])
        p_pos = str(p_info["position"])
        p_vis = home_vis if p_tm == home_abbr else away_vis
        p_scen_probs = macro.home_scenario_probs if p_tm == home_abbr else macro.away_scenario_probs
        photo_url = resolve_player_photo(p_gid, str(p_info["full_name"]), p_vis, headshot_lookup)

        default_metric_idx = 0 if p_pos == "QB" else (2 if p_pos == "RB" else 1)
        metric_options = [
            ("passing_yards", "Yardas por Pase (QB)"),
            ("receiving_yards", "Yardas por Recepcion"),
            ("scrimmage_yards", "Yardas Totales (Acarreo + Recepcion)"),
            ("rushing_yards", "Yardas por Acarreo"),
            ("receptions", "Recepciones"),
            ("carries", "Acarreos"),
        ]
        sel_m_col, sel_m_lbl = st.selectbox(
            "Metrica a Graficar",
            options=metric_options,
            index=default_metric_idx,
            format_func=lambda x: x[1],
        )

        card_c, chart_c = st.columns([3, 7])
        with card_c:
            st.markdown(
                f"<div style='border: 2px solid {p_vis.accent_color}; border-radius: 12px; padding: 16px; text-align: center;'>"
                f"<img src='{p_vis.logo_url}' width='38' style='float:right;'/>"
                f"<img src='{photo_url}' width='115' style='border-radius:50%; border:3px solid {p_vis.accent_color}; margin-bottom:8px;'/><br/>"
                f"<span style='font-size:1.2rem; font-weight:800;'>{p_info['full_name']}</span><br/>"
                f"<span style='font-size:0.95rem; color:#94A3B8;'>{p_vis.team_name} • {p_pos}</span><hr/>"
                f"<b>Mediana Global:</b> {float(p_info['pass_yds_p50'] if p_pos == 'QB' else p_info['scrim_yds_p50']):.1f} yds<br/>"
                f"<b>Prob. 1+ TD (Rush/Rec):</b> {float(p_info['anytime_td_pct']):.1f}%"
                f"</div>",
                unsafe_allow_html=True,
            )

            p_sc_rows = by_scen_df.filter(pl.col("gsis_id") == p_gid).to_dicts()
            mini_table: list[dict[str, Any]] = []
            for sr in p_sc_rows:
                reg_enum = ScoreRegime(str(sr["scenario_bucket"]))
                mini_table.append({
                    "Escenario": SCENARIO_SHORT_AXIS[reg_enum],
                    "Prob.": f"{p_scen_probs[reg_enum] * 100:.1f}%",
                    "Pass P50" if p_pos == "QB" else "Total P50": (
                        f"{float(sr['pass_yds_p50']):.0f}y ({float(sr['pass_att_mean']):.1f}a)"
                        if p_pos == "QB"
                        else f"{float(sr['scrim_yds_p50']):.0f}y ({float(sr['car_mean']):.1f}c/{float(sr['tgt_mean']):.1f}t)"
                    ),
                })
            st.dataframe(mini_table, hide_index=True, use_container_width=True)

        with chart_c:
            st.plotly_chart(
                build_player_scenario_violin(
                    ledger=sim_out.ledger,
                    gsis_id=p_gid,
                    full_name=str(p_info["full_name"]),
                    metric_col=sel_m_col,
                    metric_label=sel_m_lbl,
                    team_vis=p_vis,
                    team_scen_probs=p_scen_probs,
                ),
                use_container_width=True,
            )

        if sched_row.get("home_score") is not None:
            with st.expander("Comparar Jugador contra Box-Score Real del Partido"):
                dummy_out = ActualGameOutcome(
                    game_id=sel_game_id,
                    season=sel_season,
                    week=sel_week,
                    home_team=home_abbr,
                    away_team=away_abbr,
                    home_score=int(round(safe_float(sched_row.get("home_score")))),
                    away_score=int(round(safe_float(sched_row.get("away_score")))),
                    went_to_ot=False,
                    home_scenario_bucket=ScoreRegime.TIED,
                    away_scenario_bucket=ScoreRegime.TIED,
                )
                act_df, _ = extract_game_actual_player_stats(pbp, tables["snaps"], dummy_out)
                p_act = act_df.filter(pl.col("gsis_id") == p_gid)
                if not p_act.is_empty():
                    ar = p_act.to_dicts()[0]
                    st.write(
                        f"**Real observado:** Pase: `{ar['actual_completions']}/{ar['actual_pass_att']}` para "
                        f"`{ar['actual_passing_yards']:.0f}` yds ({ar['actual_passing_tds']} TD) | "
                        f"Recepcion: `{ar['actual_receptions']}/{ar['actual_targets']}` para `{ar['actual_receiving_yards']:.0f}` yds | "
                        f"Acarreo: `{ar['actual_carries']}` car para `{ar['actual_rushing_yards']:.0f}` yds."
                    )

    with tab_compare:
        comp_mode = st.radio(
            "Modo de Comparacion",
            options=[
                "⚔️ Jugador A vs. Jugador B (Cara a Cara)",
                "🩺 Impacto de Bajas / Reporte Oficial NFL (Plantilla Sana vs. Escenario Activo)",
            ],
            horizontal=True,
        )

        led_aug = sim_out.ledger.with_columns(
            (pl.col("receiving_yards") + pl.col("rushing_yards")).alias("scrimmage_yards")
        )

        if comp_mode.startswith("⚔️"):
            all_p_labels = list(p_selector_map.keys())
            idx_b = min(1, len(all_p_labels) - 1)
            ca, cb, cm = st.columns([4, 4, 4])
            with ca:
                lbl_a = st.selectbox("Jugador A", all_p_labels, index=0)
            with cb:
                lbl_b = st.selectbox("Jugador B", all_p_labels, index=idx_b)
            with cm:
                h2h_col, h2h_lbl = st.selectbox(
                    "Metrica Comparativa",
                    options=[
                        ("scrimmage_yards", "Yardas Totales (Rush + Rec)"),
                        ("receiving_yards", "Yardas por Recepcion"),
                        ("rushing_yards", "Yardas por Acarreo"),
                        ("passing_yards", "Yardas por Pase (QB)"),
                        ("receptions", "Recepciones"),
                    ],
                    format_func=lambda x: x[1],
                )

            pa = p_selector_map[lbl_a]
            pb = p_selector_map[lbl_b]
            vis_a = home_vis if str(pa["team_abbr"]) == home_abbr else away_vis
            vis_b = home_vis if str(pb["team_abbr"]) == home_abbr else away_vis

            arr_a = led_aug.filter(pl.col("gsis_id") == str(pa["gsis_id"]))[h2h_col].to_numpy().astype(np.float64)
            arr_b = led_aug.filter(pl.col("gsis_id") == str(pb["gsis_id"]))[h2h_col].to_numpy().astype(np.float64)

            min_len = min(int(arr_a.shape[0]), int(arr_b.shape[0]))
            prob_a_wins = float(np.mean(arr_a[:min_len] > arr_b[:min_len])) * 100.0 if min_len > 0 else 50.0

            ha1, ha_mid, ha2 = st.columns([4, 2, 4])
            with ha1:
                ph_a = resolve_player_photo(str(pa["gsis_id"]), str(pa["full_name"]), vis_a, headshot_lookup)
                st.markdown(
                    f"<div style='text-align:center; padding:10px; border:2px solid {vis_a.accent_color}; border-radius:10px;'>"
                    f"<img src='{ph_a}' width='85' style='border-radius:50%;'/><br/>"
                    f"<b>{pa['full_name']}</b> ({pa['team_abbr']} - {pa['position']})<br/>"
                    f"P10 / P50 / P90: <b>{np.quantile(arr_a, 0.10):.0f} / {np.quantile(arr_a, 0.50):.0f} / {np.quantile(arr_a, 0.90):.0f}</b>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            with ha_mid:
                st.metric(
                    f"P({str(pa['full_name']).split()[-1]} > {str(pb['full_name']).split()[-1]})",
                    f"{prob_a_wins:.1f}%",
                )
            with ha2:
                ph_b = resolve_player_photo(str(pb["gsis_id"]), str(pb["full_name"]), vis_b, headshot_lookup)
                st.markdown(
                    f"<div style='text-align:center; padding:10px; border:2px solid {vis_b.accent_color}; border-radius:10px;'>"
                    f"<img src='{ph_b}' width='85' style='border-radius:50%;'/><br/>"
                    f"<b>{pb['full_name']}</b> ({pb['team_abbr']} - {pb['position']})<br/>"
                    f"P10 / P50 / P90: <b>{np.quantile(arr_b, 0.10):.0f} / {np.quantile(arr_b, 0.50):.0f} / {np.quantile(arr_b, 0.90):.0f}</b>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            st.plotly_chart(
                build_head_to_head_distribution_chart(
                    samples_a=arr_a,
                    label_a=f"{pa['full_name']} ({pa['team_abbr']})",
                    color_a=vis_a.accent_color,
                    samples_b=arr_b,
                    label_b=f"{pb['full_name']} ({pb['team_abbr']})",
                    color_b=vis_b.accent_color,
                    metric_label=h2h_lbl,
                ),
                use_container_width=True,
            )
        else:
            if all_inj_entries:
                st.markdown("#### Reporte Oficial de Lesiones NFL Detectado (`injuries.parquet`)")
                inj_tbl = [
                    {
                        "Equipo": ie.team_abbr,
                        "Jugador": ie.full_name,
                        "Pos": ie.position,
                        "Estatus Oficial": ie.report_status,
                        "Practica": ie.practice_status,
                        "Lesion": ie.primary_injury,
                        "Traduccion Motor": ie.summary_note,
                    }
                    for ie in all_inj_entries
                ]
                st.dataframe(inj_tbl, hide_index=True, use_container_width=True)

            if not effective_overrides:
                st.info(
                    "👈 Activa el **Reporte oficial NFL** o marca jugadores manualmente como **BAJA (OUT)**, "
                    "**Descanso Q2** o **Tocado** en el panel izquierdo para cuantificar la redistribucion de volumen."
                )
            else:
                _, base_sim = _run_simulation_pipeline(
                    tables=tables,
                    weekly_ctx=weekly_ctx,
                    game_id=sel_game_id,
                    as_of_s=as_of_s,
                    as_of_w=as_of_w,
                    overrides={},
                    n_sims=n_sims,
                )
                base_ov = summarize_players_overall(base_sim.ledger)
                diff_df = (
                    overall_df.select(["gsis_id", "full_name", "team_abbr", "position", "tgt_mean", "car_mean", "scrim_yds_p50", "anytime_td_pct"])
                    .join(
                        base_ov.select([
                            "gsis_id",
                            pl.col("tgt_mean").alias("base_tgt"),
                            pl.col("car_mean").alias("base_car"),
                            pl.col("scrim_yds_p50").alias("base_yds"),
                            pl.col("anytime_td_pct").alias("base_td"),
                        ]),
                        on="gsis_id",
                        how="inner",
                    )
                    .filter(pl.col("position") != "QB")
                    .with_columns([
                        (pl.col("tgt_mean") - pl.col("base_tgt")).round(1).alias("Delta Targets"),
                        (pl.col("car_mean") - pl.col("base_car")).round(1).alias("Delta Carries"),
                        (pl.col("scrim_yds_p50") - pl.col("base_yds")).round(1).alias("Delta Yds P50"),
                        (pl.col("anytime_td_pct") - pl.col("base_td")).round(1).alias("Delta %TD"),
                    ])
                    .sort("Delta Yds P50", descending=True)
                )
                st.markdown("#### Mayor Beneficio / Impacto por Redistribucion de Oportunidad")
                st.dataframe(diff_df.to_pandas(), hide_index=True, use_container_width=True)

    with tab_audit:
        _render_walk_forward_audit_tab()


if __name__ == "__main__":
    main()
"""


TEST_ITER3B_PY = """
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from contracts.bundle import AvailabilityOverride
from models.bundle_builder import build_game_parameter_bundle
from models.injury_report import (
    build_auto_injury_overrides,
    extract_game_injury_report,
    merge_injury_and_manual_overrides,
)
from simulator.monte_carlo import run_monte_carlo_simulation


def test_official_injury_report_translates_out_doubtful_questionable_and_veteran_rest() -> None:
    injuries = pl.DataFrame({
        "season": [2026, 2026, 2026, 2026, 2026, 2026],
        "week": [16, 16, 16, 16, 16, 17],
        "team": ["HOU", "HOU", "PHI", "PHI", "PHI", "HOU"],
        "gsis_id": ["00-HOUT", "00-HQDNP", "00-PDOUBT", "00-PREST", "00-PCLEAR", "00-HFUTURE"],
        "full_name": ["HOU Out WR", "HOU Q DNP RB", "PHI Doubt TE", "PHI Vet WR", "PHI Cleared RB", "HOU Future Out"],
        "position": ["WR", "RB", "TE", "WR", "RB", "WR"],
        "report_status": ["Out", "Questionable", "Doubtful", "Questionable", "", "Out"],
        "practice_status": [
            "Did Not Participate In Practice",
            "Did Not Participate In Practice",
            "Limited Participation in Practice",
            "Did Not Participate In Practice",
            "Full Participation in Practice",
            "Did Not Participate In Practice",
        ],
        "report_primary_injury": ["Hamstring", "Ankle", "Knee", "Not Injury Related - Rest", "Shoulder", "Knee"],
    })

    entries = extract_game_injury_report(injuries, season=2026, week=16, home_team="PHI", away_team="HOU")
    by_id = {e.gsis_id: e for e in entries}

    # Candado Point-in-Time: Semana 17 (00-HFUTURE) y jugadores dados de alta (00-PCLEAR) no entran
    assert "00-HFUTURE" not in by_id
    assert "00-PCLEAR" not in by_id

    assert not by_id["00-HOUT"].suggested_override.is_active
    assert not by_id["00-PDOUBT"].suggested_override.is_active
    assert by_id["00-HQDNP"].suggested_override.is_active
    assert pytest.approx(by_id["00-HQDNP"].suggested_override.snap_cap_share, abs=0.01) == 0.72
    # Descanso de veterano no recibe penalizacion
    assert pytest.approx(by_id["00-PREST"].suggested_override.snap_cap_share, abs=0.001) == 1.0

    auto_ov = build_auto_injury_overrides(entries)
    assert "00-PREST" not in auto_ov
    merged = merge_injury_and_manual_overrides(
        auto_ov,
        {"00-PDOUBT": AvailabilityOverride(is_active=True, snap_cap_share=0.60)},
    )
    assert merged["00-PDOUBT"].is_active
    assert pytest.approx(merged["00-PDOUBT"].snap_cap_share, abs=0.001) == 0.60


def test_parallel_monte_carlo_is_bit_exact_deterministic() -> None:
    schedules = pl.DataFrame({
        "game_id": ["2026_16_HOU_PHI"],
        "season": [2026],
        "week": [16],
        "home_team": ["PHI"],
        "away_team": ["HOU"],
        "roof": ["outdoors"],
        "wind": [6.0],
        "temp": [44.0],
        "spread_line": [3.5],
        "total_line": [43.5],
    })
    rosters = pl.DataFrame({
        "season": [2026] * 8,
        "week": [15] * 8,
        "team": ["HOU", "HOU", "HOU", "HOU", "PHI", "PHI", "PHI", "PHI"],
        "gsis_id": ["00-HQB", "00-HRB", "00-HWR", "00-HTE", "00-PQB", "00-PRB", "00-PWR", "00-PTE"],
        "full_name": ["H QB", "H RB", "H WR", "H TE", "P QB", "P RB", "P WR", "P TE"],
        "position": ["QB", "RB", "WR", "TE", "QB", "RB", "WR", "TE"],
        "status": ["ACT"] * 8,
    })

    rows: list[dict[str, object]] = []
    pid = 1
    for wk in (13, 14, 15):
        for tm, opp, qb, rb, wr, te in [
            ("HOU", "PHI", "00-HQB", "00-HRB", "00-HWR", "00-HTE"),
            ("PHI", "HOU", "00-PQB", "00-PRB", "00-PWR", "00-PTE"),
        ]:
            for i in range(28):
                is_p = i < 16
                rows.append({
                    "game_id": f"2026_{wk:02d}_{tm}",
                    "play_id": pid,
                    "drive": 1 + (i // 7),
                    "qtr": 2,
                    "down": 1 + (i % 3),
                    "ydstogo": 8,
                    "season": 2026,
                    "week": wk,
                    "posteam": tm,
                    "defteam": opp,
                    "play_type": "pass" if is_p else "run",
                    "qb_dropback": 1 if is_p else 0,
                    "sack": 0,
                    "qb_scramble": 0,
                    "qb_kneel": 0,
                    "qb_spike": 0,
                    "two_point_attempt": 0,
                    "complete_pass": 1 if (is_p and i % 3 != 0) else 0,
                    "air_yards": 9.5 if is_p else None,
                    "yards_gained": (11.5 if (is_p and i % 3 != 0) else 0.0) if is_p else 4.4,
                    "pass_touchdown": 0,
                    "rush_touchdown": 0,
                    "score_differential": 0,
                    "roof": "outdoors",
                    "wind": 5.0,
                    "temp": 48.0,
                    "yardline_100": 55,
                    "game_seconds_remaining": 2400.0 - float(i) * 26.0,
                    "passer_player_id": qb if is_p else None,
                    "receiver_player_id": (wr if i % 2 == 0 else te) if is_p else None,
                    "rusher_player_id": rb if not is_p else None,
                })
                pid += 1

    pbp = pl.DataFrame(rows, infer_schema_length=None)
    bundle = build_game_parameter_bundle(
        pbp=pbp,
        schedules=schedules,
        rosters_weekly=rosters,
        game_id="2026_16_HOU_PHI",
        as_of_season=2026,
        as_of_week=15,
    )

    s1 = run_monte_carlo_simulation(bundle, n_sims=600, seed=2026)
    s2 = run_monte_carlo_simulation(bundle, n_sims=600, seed=2026)
    s3 = run_monte_carlo_simulation(bundle, n_sims=600, seed=7777)

    assert np.array_equal(s1.home_scores, s2.home_scores)
    assert np.array_equal(s1.away_scores, s2.away_scores)
    assert s1.ledger.equals(s2.ledger)
    assert not np.array_equal(s1.home_scores, s3.home_scores)
"""


FILES_TO_WRITE: dict[str, str] = {
    "src/models/injury_report.py": INJURY_REPORT_PY,
    "src/models/lgbm_models.py": LGBM_MODELS_V3B,
    "src/models/m3_efficiency.py": M3_EFFICIENCY_V3B,
    "src/simulator/monte_carlo.py": MONTE_CARLO_V3B,
    "app_dashboard.py": APP_DASHBOARD_V3B,
    "tests/test_iter3b_parallel_and_injuries.py": TEST_ITER3B_PY,
}


def _patch_adaptive_dual_horizon_in_m2(m2_path: Path) -> None:
    if not m2_path.exists():
        return
    txt = m2_path.read_text(encoding="utf-8")
    old_t = (
        "        base_tgt_share = normalize_simplex({\n"
        "            gid: 0.52 * short_tgt_share[gid] + 0.48 * long_tgt_share[gid] for gid in tracked_ids\n"
        "        })"
    )
    new_t = (
        "        base_tgt_share = normalize_simplex({\n"
        "            gid: (\n"
        "                min(0.56, max(0.18, 0.18 + 0.95 * max(0.0, abs(short_tgt_share[gid] - long_tgt_share[gid]) / max(0.05, long_tgt_share[gid]) - 0.22)))\n"
        "                * short_tgt_share[gid]\n"
        "                + (1.0 - min(0.56, max(0.18, 0.18 + 0.95 * max(0.0, abs(short_tgt_share[gid] - long_tgt_share[gid]) / max(0.05, long_tgt_share[gid]) - 0.22))))\n"
        "                * long_tgt_share[gid]\n"
        "            )\n"
        "            for gid in tracked_ids\n"
        "        })"
    )
    old_c = (
        "        base_car_share = normalize_simplex({\n"
        "            gid: 0.52 * short_car_share[gid] + 0.48 * long_car_share[gid] for gid in tracked_ids\n"
        "        })"
    )
    new_c = (
        "        base_car_share = normalize_simplex({\n"
        "            gid: (\n"
        "                min(0.56, max(0.20, 0.20 + 0.95 * max(0.0, abs(short_car_share[gid] - long_car_share[gid]) / max(0.05, long_car_share[gid]) - 0.22)))\n"
        "                * short_car_share[gid]\n"
        "                + (1.0 - min(0.56, max(0.20, 0.20 + 0.95 * max(0.0, abs(short_car_share[gid] - long_car_share[gid]) / max(0.05, long_car_share[gid]) - 0.22))))\n"
        "                * long_car_share[gid]\n"
        "            )\n"
        "            for gid in tracked_ids\n"
        "        })"
    )
    changed = False
    if old_t in txt:
        txt = txt.replace(old_t, new_t, 1)
        changed = True
    if old_c in txt:
        txt = txt.replace(old_c, new_c, 1)
        changed = True
    if changed:
        m2_path.write_text(txt, encoding="utf-8")
        print("  [CALIBRADO]   src/models/m2_usage_shares.py (mezcla adaptativa de quiebre de rol WR/RB)")


def main() -> None:
    root = detect_project_root()
    for rel_path, content in FILES_TO_WRITE.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        clean_text = textwrap.dedent(content).lstrip("\n")
        target.write_text(clean_text, encoding="utf-8")
        print(f"  [INSTALADO]   {target.relative_to(root)}")

    _patch_adaptive_dual_horizon_in_m2(root / "src" / "models" / "m2_usage_shares.py")
    print(f"\n[EXITO] Iteracion 3B instalada correctamente (src/contracts/ intacto) en: {root}")


if __name__ == "__main__":
    main()
