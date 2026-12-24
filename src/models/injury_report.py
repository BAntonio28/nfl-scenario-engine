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
    """
    Extrae entradas del reporte oficial de lesiones estrictamente para (season, week)
    sin leer jamas semanas futuras.
    """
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
    """Combina overrides automaticos del reporte oficial con overrides manuales (el usuario siempre tiene prioridad)."""
    merged = dict(auto_overrides)
    merged.update(manual_overrides)
    return merged
