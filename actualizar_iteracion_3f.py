# Archivo: actualizar_iteracion_3f_live_injuries.py
"""
Instalador idempotente de la Iteracion 3F — Reporte Completo de Lesiones (3 Fuentes + Todas las Unidades):
1) Crea `src/ui/live_injuries.py` (mypy --strict):
   - Une `injuries.parquet` (nflverse) + `rosters_weekly.parquet` (IR/PUP/SUS/INA) + feed publico en vivo
     de ESPN (`site.api.espn.com/.../nfl/injuries`, solo cuando `allow_live_feed=True` en juegos PROX).
   - Clasifica toda la plantilla en `QB / Skill Ofensivo`, `Linea Ofensiva (OL)`, `Defensiva (DEF)` y `Especiales`.
2) Parchea `app_dashboard.py` de forma idempotente:
   - Elimina el recorte `if e.gsis_id in tracked_skill_ids` para mostrar el reporte completo del partido.
   - Incluye a los QBs titulares en `tracked_sim_ids` y en los selectores manuales de bajas.
   - Muestra resumen de bajas por trinchera (`OL` y `DEF`) y filtro por unidad en la Pestana 4.
3) Crea `tests/test_iter3f_full_injuries.py` verificando fusion sin duplicados, IR y candado Point-in-Time.
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import textwrap


def detect_project_root() -> Path:
    cwd = Path.cwd()
    if (cwd / "pyproject.toml").exists() and (cwd / "src" / "contracts").exists():
        return cwd
    if (cwd / "nfl_scenario_engine" / "pyproject.toml").exists():
        return cwd / "nfl_scenario_engine"
    raise SystemExit("ERROR: Ejecuta este script dentro de 'nfl_scenario_engine'.")


LIVE_INJURIES_PY = """
from __future__ import annotations

from dataclasses import dataclass
import json
import re
import time
from typing import Any
from urllib.request import Request, urlopen
import polars as pl

from contracts.bundle import AvailabilityOverride
from models.common import normalize_team_abbr
from models.injury_report import (
    InjuryReportEntry,
    build_auto_injury_overrides,
    extract_game_injury_report,
)

ESPN_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries"

OFF_SKILL_POS: frozenset[str] = frozenset({"QB", "RB", "FB", "WR", "TE"})
OL_POS: frozenset[str] = frozenset({"T", "OT", "LT", "RT", "G", "OG", "LG", "RG", "C", "OL"})
DEF_POS: frozenset[str] = frozenset({
    "DE", "DT", "NT", "DL", "EDGE", "LB", "ILB", "OLB", "MLB",
    "CB", "S", "FS", "SS", "DB", "SAF",
})
ST_POS: frozenset[str] = frozenset({"K", "PK", "P", "LS"})

ROSTER_RESERVE_MAP: dict[str, tuple[str, str]] = {
    "RES": ("IR", "Reserva de Lesionados (IR)"),
    "IR": ("IR", "Reserva de Lesionados (IR)"),
    "R/INJ": ("IR", "Reserva de Lesionados (IR)"),
    "PUP": ("PUP", "Fisicamente Incapaz (PUP)"),
    "R/PUP": ("PUP", "Fisicamente Incapaz (PUP)"),
    "NFI": ("NFI", "Lesion No-Futbol (NFI)"),
    "R/NFI": ("NFI", "Lesion No-Futbol (NFI)"),
    "SUS": ("Suspended", "Suspendido NFL"),
    "R/SUS": ("Suspended", "Suspendido NFL"),
    "INA": ("Out", "Inactivo de Dia de Juego"),
}

TEAM_NAME_TO_ABBR: dict[str, str] = {
    "ARIZONA CARDINALS": "ARI",
    "ATLANTA FALCONS": "ATL",
    "BALTIMORE RAVENS": "BAL",
    "BUFFALO BILLS": "BUF",
    "CAROLINA PANTHERS": "CAR",
    "CHICAGO BEARS": "CHI",
    "CINCINNATI BENGALS": "CIN",
    "CLEVELAND BROWNS": "CLE",
    "DALLAS COWBOYS": "DAL",
    "DENVER BRONCOS": "DEN",
    "DETROIT LIONS": "DET",
    "GREEN BAY PACKERS": "GB",
    "HOUSTON TEXANS": "HOU",
    "INDIANAPOLIS COLTS": "IND",
    "JACKSONVILLE JAGUARS": "JAX",
    "KANSAS CITY CHIEFS": "KC",
    "LAS VEGAS RAIDERS": "LV",
    "LOS ANGELES CHARGERS": "LAC",
    "LOS ANGELES RAMS": "LA",
    "MIAMI DOLPHINS": "MIA",
    "MINNESOTA VIKINGS": "MIN",
    "NEW ENGLAND PATRIOTS": "NE",
    "NEW ORLEANS SAINTS": "NO",
    "NEW YORK GIANTS": "NYG",
    "NEW YORK JETS": "NYJ",
    "PHILADELPHIA EAGLES": "PHI",
    "PITTSBURGH STEELERS": "PIT",
    "SAN FRANCISCO 49ERS": "SF",
    "SEATTLE SEAHAWKS": "SEA",
    "TAMPA BAY BUCCANEERS": "TB",
    "TENNESSEE TITANS": "TEN",
    "WASHINGTON COMMANDERS": "WAS",
}

_SUFFIX_RE = re.compile(r"\\b(jr|sr|ii|iii|iv|v)\\b", flags=re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_LIVE_CACHE: dict[str, tuple[float, list[dict[str, str]]]] = {}


@dataclass(frozen=True)
class UnifiedInjuryEntry:
    gsis_id: str
    full_name: str
    team_abbr: str
    position: str
    unit_group: str
    report_status: str
    practice_status: str
    primary_injury: str
    source_tag: str
    affects_sim: bool
    summary_note: str


def classify_position_unit(position: str) -> str:
    pos = position.strip().upper()
    if pos in OFF_SKILL_POS:
        return "QB / Skill Ofensivo"
    if pos in OL_POS:
        return "Linea Ofensiva (OL)"
    if pos in DEF_POS:
        return "Defensiva (DEF)"
    if pos in ST_POS:
        return "Equipos Especiales"
    return "Otros / Reserva"


def normalize_player_key(name: str) -> str:
    low = _SUFFIX_RE.sub("", name.lower())
    return _NON_ALNUM_RE.sub("", low)


def _status_severity(status: str) -> int:
    s = status.strip().lower()
    if s in {"ir", "injured reserve", "pup", "nfi", "suspended", "out", "inactive"}:
        return 4
    if "doubt" in s:
        return 3
    if "quest" in s or "day-to-day" in s:
        return 2
    return 1


def _canonicalize_status(raw_status: str) -> str:
    s = raw_status.strip()
    low = s.lower()
    if low in {"ir", "injured reserve", "injured-reserve"}:
        return "IR"
    if "out" in low or low == "inactive":
        return "Out"
    if "doubt" in low:
        return "Doubtful"
    if "quest" in low or "day-to-day" in low:
        return "Questionable"
    if low in {"pup", "physically unable to perform"}:
        return "PUP"
    if "susp" in low:
        return "Suspended"
    return s or "Questionable"


def _describe_sim_effect(status: str, practice: str, affects_sim: bool) -> str:
    st_c = _canonicalize_status(status)
    if not affects_sim:
        if st_c in {"IR", "Out", "PUP", "Suspended"}:
            return "Baja confirmada de unidad (contexto OL/DEF/ST)"
        return "En observacion medica (contexto OL/DEF/ST)"

    if st_c in {"Out", "IR", "PUP", "Suspended"}:
        return "BAJA en simulador (0% snaps, redistribuye volumen)"
    if st_c == "Doubtful":
        return "Tope 25% snaps y 82% eficiencia en Monte Carlo"
    if st_c == "Questionable":
        p_low = practice.lower()
        if "did not" in p_low or "dnp" in p_low:
            return "Tope 75% snaps y 92% eficiencia (Questionable + DNP)"
        if "limit" in p_low or "lp" in p_low:
            return "Tope 88% snaps y 96% eficiencia (Questionable + LP)"
        return "Activo con ligero ajuste preventivo (95% snaps)"
    return "Monitoreo sin recorte"


def fetch_espn_live_injuries(ttl_seconds: int = 300) -> list[dict[str, str]]:
    now = time.time()
    cached = _LIVE_CACHE.get("espn")
    if cached is not None and (now - cached[0]) < float(ttl_seconds):
        return cached[1]

    try:
        req = Request(
            ESPN_INJURIES_URL,
            headers={"User-Agent": "Mozilla/5.0 (compatible; NFLScenarioEngine/3F)"},
        )
        with urlopen(req, timeout=4.5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return cached[1] if cached is not None else []

    parsed: list[dict[str, str]] = []
    top_blocks = payload.get("injuries", []) if isinstance(payload, dict) else []
    for team_block in top_blocks:
        if not isinstance(team_block, dict):
            continue
        t_obj = team_block.get("team", {}) if isinstance(team_block.get("team"), dict) else {}
        raw_abbr = str(
            t_obj.get("abbreviation")
            or team_block.get("abbreviation")
            or ""
        ).strip().upper()
        if not raw_abbr:
            disp_tm = str(team_block.get("displayName") or t_obj.get("displayName") or "").strip().upper()
            raw_abbr = TEAM_NAME_TO_ABBR.get(disp_tm, "")
        if not raw_abbr:
            continue
        tm_norm = normalize_team_abbr(raw_abbr)

        items = team_block.get("injuries", [])
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            ath = item.get("athlete", {}) if isinstance(item.get("athlete"), dict) else {}
            full_name = str(ath.get("displayName") or ath.get("fullName") or "").strip()
            if not full_name:
                continue
            pos_obj = ath.get("position", {}) if isinstance(ath.get("position"), dict) else {}
            pos = str(pos_obj.get("abbreviation") or "").strip().upper() or "UNK"

            det = item.get("details", {}) if isinstance(item.get("details"), dict) else {}
            f_st = det.get("fantasyStatus", {}) if isinstance(det.get("fantasyStatus"), dict) else {}
            raw_st = str(item.get("status") or f_st.get("description") or f_st.get("abbreviation") or "").strip()
            inj_type = str(det.get("type") or det.get("location") or item.get("shortComment") or "No especificada").strip()
            if len(inj_type) > 48:
                inj_type = inj_type[:45] + "..."
            short_c = str(item.get("shortComment") or "").strip()

            parsed.append({
                "team_abbr": tm_norm,
                "full_name": full_name,
                "position": pos,
                "report_status": _canonicalize_status(raw_st),
                "primary_injury": inj_type,
                "practice_note": short_c[:60] if short_c else "Reporte en vivo",
            })

    _LIVE_CACHE["espn"] = (now, parsed)
    return parsed


def build_unified_game_injury_report(
    injuries_df: pl.DataFrame,
    rosters_df: pl.DataFrame,
    players_df: pl.DataFrame,
    season: int,
    week: int,
    home_team: str,
    away_team: str,
    tracked_sim_ids: set[str],
    allow_live_feed: bool,
    live_rows_override: list[dict[str, str]] | None = None,
) -> tuple[list[UnifiedInjuryEntry], str]:
    \"\"\"
    Consolida sin duplicados el reporte completo del partido para ambos equipos:
    1) `injuries.parquet` (nflverse) para `(season, week)` o ultima semana disponible `<= week`.
    2) `rosters_weekly.parquet` para bajas en `IR / RES / PUP / NFI / SUS / INA`.
    3) `ESPN Live` solo si `allow_live_feed=True` (partidos PROX), manteniendo candado Point-in-Time en backtests.
    \"\"\"
    hm = normalize_team_abbr(home_team)
    aw = normalize_team_abbr(away_team)
    target_teams = {hm, aw}

    # Mapa de identidad (team_abbr, norm_name) -> (gsis_id, position, full_name)
    id_lookup: dict[tuple[str, str], tuple[str, str, str]] = {}
    by_gsis_meta: dict[str, tuple[str, str, str]] = {}

    if not rosters_df.is_empty() and {"gsis_id", "full_name", "team"}.issubset(set(rosters_df.columns)):
        r_sub = rosters_df.filter(pl.col("season") == season)
        if "week" in r_sub.columns:
            r_sub = r_sub.filter(pl.col("week") <= week).sort("week")
        for r in r_sub.to_dicts():
            gid = str(r.get("gsis_id") or "").strip()
            fn = str(r.get("full_name") or "").strip()
            tm = normalize_team_abbr(str(r.get("team") or ""))
            pos = str(r.get("position") or "UNK").strip().upper()
            if gid and fn and tm in target_teams:
                id_lookup[(tm, normalize_player_key(fn))] = (gid, pos, fn)
                by_gsis_meta[gid] = (tm, pos, fn)

    if not players_df.is_empty():
        p_cols = set(players_df.columns)
        name_c = "display_name" if "display_name" in p_cols else ("full_name" if "full_name" in p_cols else "")
        tm_c = "latest_team" if "latest_team" in p_cols else ("team_abbr" if "team_abbr" in p_cols else "")
        if "gsis_id" in p_cols and name_c:
            for r in players_df.to_dicts():
                gid = str(r.get("gsis_id") or "").strip()
                fn = str(r.get(name_c) or "").strip()
                pos = str(r.get("position") or "UNK").strip().upper()
                tm = normalize_team_abbr(str(r.get(tm_c) or "")) if tm_c else ""
                if gid and fn:
                    if gid not in by_gsis_meta and tm in target_teams:
                        by_gsis_meta[gid] = (tm, pos, fn)
                    if tm in target_teams and (tm, normalize_player_key(fn)) not in id_lookup:
                        id_lookup[(tm, normalize_player_key(fn))] = (gid, pos, fn)

    merged: dict[str, UnifiedInjuryEntry] = {}
    sources_used: list[str] = []

    def _upsert(
        gsis_id: str,
        full_name: str,
        team_abbr: str,
        position: str,
        report_status: str,
        practice_status: str,
        primary_injury: str,
        source_tag: str,
    ) -> None:
        key = gsis_id if gsis_id else f"{team_abbr}::{normalize_player_key(full_name)}"
        st_clean = _canonicalize_status(report_status)
        affects = bool(gsis_id and (gsis_id in tracked_sim_ids or position in OFF_SKILL_POS))
        unit = classify_position_unit(position)
        note = _describe_sim_effect(st_clean, practice_status, affects)

        cand = UnifiedInjuryEntry(
            gsis_id=gsis_id,
            full_name=full_name,
            team_abbr=team_abbr,
            position=position,
            unit_group=unit,
            report_status=st_clean,
            practice_status=practice_status or "S/D",
            primary_injury=primary_injury or "No especificada",
            source_tag=source_tag,
            affects_sim=affects,
            summary_note=note,
        )
        prev = merged.get(key)
        if prev is None:
            merged[key] = cand
            return

        # Si llega el feed en vivo o un estatus mas severo/reciente, actualizar conservando practica si existia
        take_new = (source_tag == "ESPN Live") or (_status_severity(st_clean) > _status_severity(prev.report_status))
        if take_new:
            prac_keep = (
                prev.practice_status
                if (prev.practice_status not in {"", "S/D", "Reporte en vivo"} and practice_status in {"", "S/D", "Reporte en vivo"})
                else cand.practice_status
            )
            inj_keep = (
                prev.primary_injury
                if (cand.primary_injury in {"", "No especificada"} and prev.primary_injury not in {"", "No especificada"})
                else cand.primary_injury
            )
            comb_src = prev.source_tag if prev.source_tag == source_tag else f"{prev.source_tag} + {source_tag}"
            merged[key] = UnifiedInjuryEntry(
                gsis_id=cand.gsis_id or prev.gsis_id,
                full_name=cand.full_name,
                team_abbr=cand.team_abbr,
                position=cand.position if cand.position != "UNK" else prev.position,
                unit_group=classify_position_unit(cand.position if cand.position != "UNK" else prev.position),
                report_status=cand.report_status,
                practice_status=prac_keep,
                primary_injury=inj_keep,
                source_tag=comb_src,
                affects_sim=cand.affects_sim or prev.affects_sim,
                summary_note=_describe_sim_effect(cand.report_status, prac_keep, cand.affects_sim or prev.affects_sim),
            )

    # Fuente 1: nflverse injuries.parquet (semana exacta o fallback a la ultima semana disponible <= week en PROX)
    nflv_entries: list[InjuryReportEntry] = extract_game_injury_report(
        injuries_df=injuries_df,
        season=season,
        week=week,
        home_team=hm,
        away_team=aw,
    )
    if (not nflv_entries) and allow_live_feed and (not injuries_df.is_empty()) and {"season", "week"}.issubset(set(injuries_df.columns)):
        avail_wks = (
            injuries_df.filter((pl.col("season") == season) & (pl.col("week") <= week))["week"]
            .drop_nulls()
            .unique()
            .to_list()
        )
        if avail_wks:
            fb_wk = int(max(int(x) for x in avail_wks))
            nflv_entries = extract_game_injury_report(
                injuries_df=injuries_df,
                season=season,
                week=fb_wk,
                home_team=hm,
                away_team=aw,
            )

    if nflv_entries:
        sources_used.append("nflverse")
        for e in nflv_entries:
            _upsert(
                gsis_id=e.gsis_id,
                full_name=e.full_name,
                team_abbr=normalize_team_abbr(e.team_abbr),
                position=e.position.strip().upper(),
                report_status=e.report_status,
                practice_status=e.practice_status,
                primary_injury=e.primary_injury,
                source_tag="nflverse",
            )

    # Fuente 2: Rosters semanales (jugadores en IR / PUP / NFI / SUS / INA en esa semana o corte previo)
    if not rosters_df.is_empty() and {"season", "week", "team", "status"}.issubset(set(rosters_df.columns)):
        r_wk_pool = rosters_df.filter((pl.col("season") == season) & (pl.col("week") <= week))
        if not r_wk_pool.is_empty():
            target_r_wk = int(r_wk_pool["week"].max())  # type: ignore[arg-type]
            r_cut = r_wk_pool.filter(pl.col("week") == target_r_wk)
            added_roster_ir = False
            for r in r_cut.to_dicts():
                tm = normalize_team_abbr(str(r.get("team") or ""))
                if tm not in target_teams:
                    continue
                st_code = str(r.get("status") or "").strip().upper()
                if st_code not in ROSTER_RESERVE_MAP:
                    continue
                mapped_st, mapped_desc = ROSTER_RESERVE_MAP[st_code]
                gid = str(r.get("gsis_id") or "").strip()
                fn = str(r.get("full_name") or "").strip()
                pos = str(r.get("position") or "UNK").strip().upper()
                if not fn:
                    continue
                _upsert(
                    gsis_id=gid,
                    full_name=fn,
                    team_abbr=tm,
                    position=pos,
                    report_status=mapped_st,
                    practice_status="Lista Reserva",
                    primary_injury=mapped_desc,
                    source_tag="Roster IR/INA",
                )
                added_roster_ir = True
            if added_roster_ir:
                sources_used.append("Roster IR/Reserva")

    # Fuente 3: Feed publico en vivo de ESPN (solo en partidos proximos / dia de juego)
    if allow_live_feed:
        live_rows = live_rows_override if live_rows_override is not None else fetch_espn_live_injuries()
        added_live = False
        for lr in live_rows:
            tm = normalize_team_abbr(str(lr.get("team_abbr") or ""))
            if tm not in target_teams:
                continue
            fn = str(lr.get("full_name") or "").strip()
            if not fn:
                continue
            matched = id_lookup.get((tm, normalize_player_key(fn)))
            gid = matched[0] if matched is not None else ""
            pos = str(lr.get("position") or (matched[1] if matched is not None else "UNK")).strip().upper()
            _upsert(
                gsis_id=gid,
                full_name=matched[2] if matched is not None else fn,
                team_abbr=tm,
                position=pos,
                report_status=str(lr.get("report_status") or "Questionable"),
                practice_status=str(lr.get("practice_note") or "Reporte en vivo"),
                primary_injury=str(lr.get("primary_injury") or "No especificada"),
                source_tag="ESPN Live",
            )
            added_live = True
        if added_live:
            sources_used.append("ESPN Live")

    unit_order = {
        "QB / Skill Ofensivo": 0,
        "Linea Ofensiva (OL)": 1,
        "Defensiva (DEF)": 2,
        "Equipos Especiales": 3,
        "Otros / Reserva": 4,
    }
    ordered_entries = sorted(
        merged.values(),
        key=lambda x: (
            0 if x.team_abbr == aw else 1,
            unit_order.get(x.unit_group, 9),
            -_status_severity(x.report_status),
            x.full_name,
        ),
    )
    source_summary = " + ".join(sources_used) if sources_used else "Sin registros"
    return ordered_entries, source_summary


def build_sim_overrides_from_unified(
    entries: list[UnifiedInjuryEntry],
    tracked_sim_ids: set[str],
    include_questionable: bool = True,
) -> dict[str, AvailabilityOverride]:
    \"\"\"
    Convierte unicamente las entradas con `gsis_id` perteneciente al motor (`QB` + `Skill`)
    en `AvailabilityOverride` para Monte Carlo, reutilizando las reglas calibradas de `injury_report.py`.
    \"\"\"
    compat: list[InjuryReportEntry] = []
    for ue in entries:
        if not ue.gsis_id or ue.gsis_id not in tracked_sim_ids:
            continue
        st_for_engine = "Out" if ue.report_status in {"Out", "IR", "PUP", "NFI", "Suspended"} else ue.report_status
        compat.append(
            InjuryReportEntry(
                gsis_id=ue.gsis_id,
                full_name=ue.full_name,
                team_abbr=ue.team_abbr,
                position=ue.position,
                report_status=st_for_engine,
                practice_status=ue.practice_status,
                primary_injury=ue.primary_injury,
                summary_note=ue.summary_note,
            )
        )
    return build_auto_injury_overrides(compat, include_questionable=include_questionable)


def summarize_trench_and_defense_casualties(
    entries: list[UnifiedInjuryEntry],
    team_abbr: str,
) -> dict[str, int]:
    tm = normalize_team_abbr(team_abbr)
    out_like = {"Out", "IR", "PUP", "NFI", "Suspended", "Doubtful"}
    ol_out = sum(
        1 for e in entries if e.team_abbr == tm and e.unit_group == "Linea Ofensiva (OL)" and e.report_status in out_like
    )
    def_out = sum(
        1 for e in entries if e.team_abbr == tm and e.unit_group == "Defensiva (DEF)" and e.report_status in out_like
    )
    skill_out = sum(
        1 for e in entries if e.team_abbr == tm and e.unit_group == "QB / Skill Ofensivo" and e.report_status in out_like
    )
    q_tot = sum(1 for e in entries if e.team_abbr == tm and e.report_status == "Questionable")
    return {"ol_out": ol_out, "def_out": def_out, "skill_out": skill_out, "questionable": q_tot}
"""


TEST_ITER3F_PY = """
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
"""


def _patch_app_dashboard(app_path: Path) -> None:
    txt = app_path.read_text(encoding="utf-8")

    # 1) Asegurar que `status` se conserve al cargar `rosters_weekly.parquet` (necesario para detectar IR/PUP/SUS/INA)
    old_extra_r = 'extra_r = [c for c in ("headshot", "headshot_url") if c in rosters_raw.columns]'
    new_extra_r = 'extra_r = [c for c in ("headshot", "headshot_url", "status") if c in rosters_raw.columns]'
    if old_extra_r in txt:
        txt = txt.replace(old_extra_r, new_extra_r, 1)

    # 2) Importar utilidades de `ui.live_injuries`
    import_anchor = "from ui.visual_assets import ("
    live_import_block = (
        "from ui.live_injuries import (\n"
        "    UnifiedInjuryEntry,\n"
        "    build_sim_overrides_from_unified,\n"
        "    build_unified_game_injury_report,\n"
        "    summarize_trench_and_defense_casualties,\n"
        ")\n"
    )
    if "from ui.live_injuries import" not in txt:
        txt = txt.replace(import_anchor, live_import_block + import_anchor, 1)

    # 3) Reemplazar el bloque recortado de lesiones en la barra lateral por el reporte unificado completo
    old_sidebar_inj = (
        "        tracked_skill_ids = {\n"
        "            p.gsis_id for p in (list(base_bundle_preview.away.players) + list(base_bundle_preview.home.players))\n"
        "        }\n\n"
        "        all_inj_entries: list[InjuryReportEntry] = [\n"
        "            e\n"
        "            for e in extract_game_injury_report(\n"
        '                injuries_df=tables["injuries"],\n'
        "                season=sel_season,\n"
        "                week=sel_week,\n"
        "                home_team=sel_home_norm,\n"
        "                away_team=sel_away_norm,\n"
        "            )\n"
        "            if e.gsis_id in tracked_skill_ids\n"
        "        ]\n\n"
        '        st.markdown("---")\n'
        '        st.markdown("### 🩺 Lesiones Oficiales y Playoffs")\n'
        "        use_official_injuries = st.checkbox(\n"
        '            f"Aplicar reporte oficial NFL ({len(all_inj_entries)} detectados)",\n'
        "            value=is_upcoming_game and (len(all_inj_entries) > 0),\n"
        '            help="Traduce automaticamente Out, Doubtful y Questionable (DNP/Limited) desde injuries.parquet.",\n'
        "        )\n"
        "        auto_inj_overrides = (\n"
        "            build_auto_injury_overrides(all_inj_entries, include_questionable=True)\n"
        "            if use_official_injuries\n"
        "            else {}\n"
        "        )\n"
        "        if all_inj_entries and use_official_injuries:\n"
        '            with st.expander(f"Ver {len(all_inj_entries)} jugadores en reporte oficial"):\n'
        "                for ie in all_inj_entries:\n"
        "                    st.caption(\n"
        '                        f"**{ie.full_name}** ({ie.team_abbr} - {ie.position}) • `{ie.report_status}` "\n'
        '                        f"({ie.primary_injury}) → {ie.summary_note}"\n'
        "                    )"
    )

    new_sidebar_inj = (
        "        tracked_skill_ids = {\n"
        "            p.gsis_id for p in (list(base_bundle_preview.away.players) + list(base_bundle_preview.home.players))\n"
        "        }\n"
        "        for _qb_cand in (\n"
        "            getattr(base_bundle_preview.away, 'qb', None),\n"
        "            getattr(base_bundle_preview.home, 'qb', None),\n"
        "        ):\n"
        "            _qb_id = str(getattr(_qb_cand, 'gsis_id', '') or '')\n"
        "            if _qb_id:\n"
        "                tracked_skill_ids.add(_qb_id)\n\n"
        "        all_inj_entries, inj_source_label = build_unified_game_injury_report(\n"
        '            injuries_df=tables["injuries"],\n'
        '            rosters_df=tables["rosters"],\n'
        '            players_df=tables["players"],\n'
        "            season=sel_season,\n"
        "            week=sel_week,\n"
        "            home_team=sel_home_norm,\n"
        "            away_team=sel_away_norm,\n"
        "            tracked_sim_ids=tracked_skill_ids,\n"
        "            allow_live_feed=is_upcoming_game,\n"
        "        )\n"
        "        sim_inj_count = sum(1 for e in all_inj_entries if e.gsis_id in tracked_skill_ids)\n\n"
        '        st.markdown("---")\n'
        '        st.markdown("### 🩺 Lesiones Oficiales y Playoffs")\n'
        '        st.caption(f"Fuentes activas: **{inj_source_label}**")\n'
        "        use_official_injuries = st.checkbox(\n"
        '            f"Aplicar reporte NFL ({len(all_inj_entries)} totales | {sim_inj_count} en Sim)",\n'
        "            value=is_upcoming_game and (len(all_inj_entries) > 0),\n"
        '            help="Une nflverse + Reservas IR/PUP + ESPN Live (en juegos PROX) para todas las posiciones.",\n'
        "        )\n"
        "        auto_inj_overrides = (\n"
        "            build_sim_overrides_from_unified(all_inj_entries, tracked_sim_ids=tracked_skill_ids, include_questionable=True)\n"
        "            if use_official_injuries\n"
        "            else {}\n"
        "        )\n"
        "        if all_inj_entries:\n"
        "            _aw_cas = summarize_trench_and_defense_casualties(all_inj_entries, sel_away_norm)\n"
        "            _hm_cas = summarize_trench_and_defense_casualties(all_inj_entries, sel_home_norm)\n"
        "            st.caption(\n"
        '                f"🛡️ Bajas OL/DEF — **{sel_away_norm}**: `{_aw_cas[\'ol_out\']} OL / {_aw_cas[\'def_out\']} DEF` | "\n'
        '                f"**{sel_home_norm}**: `{_hm_cas[\'ol_out\']} OL / {_hm_cas[\'def_out\']} DEF`"\n'
        "            )\n"
        '            with st.expander(f"Ver {len(all_inj_entries)} lesionados (Ofensiva, OL, Defensa e IR)"):\n'
        "                for ie in all_inj_entries:\n"
        "                    st.caption(\n"
        '                        f"**{ie.full_name}** ({ie.team_abbr} - {ie.position}) • `{ie.report_status}` "\n'
        '                        f"[{ie.primary_injury}] → {ie.summary_note}"\n'
        "                    )"
    )

    if old_sidebar_inj in txt:
        txt = txt.replace(old_sidebar_inj, new_sidebar_inj, 1)

    # 4) Ampliar la tabla de Pestana 4 con filtro por unidad (Todas, QB/Skill, OL, Defensa, Especiales)
    old_tab4_inj = (
        "            if all_inj_entries:\n"
        '                st.markdown("#### Reporte Oficial de Lesiones NFL Detectado (`injuries.parquet`)")\n'
        "                inj_tbl = [\n"
        "                    {\n"
        '                        "Equipo": ie.team_abbr,\n'
        '                        "Jugador": ie.full_name,\n'
        '                        "Pos": ie.position,\n'
        '                        "Estatus Oficial": ie.report_status,\n'
        '                        "Practica": ie.practice_status,\n'
        '                        "Lesion": ie.primary_injury,\n'
        '                        "Traduccion Motor": ie.summary_note,\n'
        "                    }\n"
        "                    for ie in all_inj_entries\n"
        "                ]\n"
        "                st.dataframe(inj_tbl, hide_index=True, use_container_width=True)"
    )

    new_tab4_inj = (
        "            if all_inj_entries:\n"
        '                st.markdown(f"#### Reporte Completo de Lesiones e IR del Partido (`{inj_source_label}`)")\n'
        "                unit_opts = [\n"
        '                    "Todas las Unidades",\n'
        '                    "QB / Skill Ofensivo",\n'
        '                    "Linea Ofensiva (OL)",\n'
        '                    "Defensiva (DEF)",\n'
        '                    "Equipos Especiales",\n'
        "                ]\n"
        "                sel_unit_f = st.radio(\n"
        '                    "Filtrar Unidad Medica",\n'
        "                    options=unit_opts,\n"
        "                    horizontal=True,\n"
        '                    key=f"tab4_injunit_{sel_game_id}",\n'
        "                )\n"
        "                shown_inj = [\n"
        "                    ie for ie in all_inj_entries\n"
        '                    if sel_unit_f == "Todas las Unidades" or ie.unit_group == sel_unit_f\n'
        "                ]\n"
        "                inj_tbl = [\n"
        "                    {\n"
        '                        "Equipo": ie.team_abbr,\n'
        '                        "Unidad": ie.unit_group,\n'
        '                        "Jugador": ie.full_name,\n'
        '                        "Pos": ie.position,\n'
        '                        "Estatus": ie.report_status,\n'
        '                        "Practica / Nota": ie.practice_status,\n'
        '                        "Lesion": ie.primary_injury,\n'
        '                        "Fuente": ie.source_tag,\n'
        '                        "Impacto Motor": ie.summary_note,\n'
        "                    }\n"
        "                    for ie in shown_inj\n"
        "                ]\n"
        "                st.dataframe(inj_tbl, hide_index=True, use_container_width=True)"
    )

    if old_tab4_inj in txt:
        txt = txt.replace(old_tab4_inj, new_tab4_inj, 1)

    compile(txt, "app_dashboard.py", "exec")
    app_path.write_text(txt, encoding="utf-8")
    print("  [ACTUALIZADO] app_dashboard.py (reporte completo 3 fuentes + OL/DEF/IR + live ESPN en PROX)")


def main() -> None:
    root = detect_project_root()

    files_to_write: dict[str, str] = {
        "src/ui/live_injuries.py": LIVE_INJURIES_PY,
        "tests/test_iter3f_full_injuries.py": TEST_ITER3F_PY,
    }
    for rel_path, content in files_to_write.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        clean_text = textwrap.dedent(content).lstrip("\n")
        compile(clean_text, rel_path, "exec")
        target.write_text(clean_text, encoding="utf-8")
        print(f"  [GENERADO]    {target.relative_to(root)}")

    _patch_app_dashboard(root / "app_dashboard.py")

    pub_script = root / "publicar_cambios.py"
    if "--push" in sys.argv and pub_script.exists():
        subprocess.run(
            [
                sys.executable,
                str(pub_script),
                "Iteracion 3F: Reporte completo de lesiones (ESPN Live + nflverse + Roster IR + OL/DEF)",
            ],
            check=False,
        )

    print(f"\n[EXITO] Iteracion 3F instalada correctamente en: {root}")


if __name__ == "__main__":
    main()