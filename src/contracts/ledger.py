from __future__ import annotations

import polars as pl
from contracts.regimes import ALL_REGIMES

VALID_REGIME_VALUES: set[str] = {r.value for r in ALL_REGIMES}

LEDGER_REQUIRED_COLUMNS: tuple[str, ...] = (
    "sim_id",
    "gsis_id",
    "full_name",
    "team_abbr",
    "position",
    "targets",
    "receptions",
    "receiving_yards",
    "receiving_tds",
    "carries",
    "rushing_yards",
    "rushing_tds",
    "team_final_diff",
    "regulation_end_regime",
    "final_regime",
    "dominant_regime",
    "went_to_ot",
)


def validate_simulation_ledger(df: pl.DataFrame) -> pl.DataFrame:
    if df.is_empty():
        raise ValueError("SimulationLedger vacio.")

    missing = set(LEDGER_REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Columnas faltantes en SimulationLedger: {sorted(missing)}")

    invalid_regimes = (
        set(df["final_regime"].unique().to_list())
        | set(df["dominant_regime"].unique().to_list())
    ) - VALID_REGIME_VALUES
    if invalid_regimes:
        raise ValueError(f"Regimenes invalidos detectados en Ledger: {invalid_regimes}")

    return df
