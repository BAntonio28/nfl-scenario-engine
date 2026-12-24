from __future__ import annotations

from dataclasses import dataclass
import math
import re
from urllib.parse import quote
import polars as pl

from models.common import normalize_team_abbr


@dataclass(frozen=True)
class TeamVisualIdentity:
    team_abbr: str
    team_name: str
    primary_color: str
    secondary_color: str
    accent_color: str
    logo_url: str
    wordmark_url: str
    conference: str
    division: str


DEFAULT_NFL_TEAMS: dict[str, tuple[str, str, str, str, str]] = {
    "ARI": ("Arizona Cardinals", "#97233F", "#FFB612", "NFC", "NFC West"),
    "ATL": ("Atlanta Falcons", "#A71930", "#A5ACAF", "NFC", "NFC South"),
    "BAL": ("Baltimore Ravens", "#241773", "#9E7C0C", "AFC", "AFC North"),
    "BUF": ("Buffalo Bills", "#00338D", "#C60C30", "AFC", "AFC East"),
    "CAR": ("Carolina Panthers", "#0085CA", "#BFC0BF", "NFC", "NFC South"),
    "CHI": ("Chicago Bears", "#0B162A", "#C83803", "NFC", "NFC North"),
    "CIN": ("Cincinnati Bengals", "#FB4F14", "#FFFFFF", "AFC", "AFC North"),
    "CLE": ("Cleveland Browns", "#311D00", "#FF3C00", "AFC", "AFC North"),
    "DAL": ("Dallas Cowboys", "#003594", "#869397", "NFC", "NFC East"),
    "DEN": ("Denver Broncos", "#FB4F14", "#002244", "AFC", "AFC West"),
    "DET": ("Detroit Lions", "#0076B6", "#B0B7BC", "NFC", "NFC North"),
    "GB": ("Green Bay Packers", "#203731", "#FFB612", "NFC", "NFC North"),
    "HOU": ("Houston Texans", "#03202F", "#A71930", "AFC", "AFC South"),
    "IND": ("Indianapolis Colts", "#002C5F", "#A2AAAD", "AFC", "AFC South"),
    "JAX": ("Jacksonville Jaguars", "#006778", "#D7A22A", "AFC", "AFC South"),
    "KC": ("Kansas City Chiefs", "#E31837", "#FFB81C", "AFC", "AFC West"),
    "LA": ("Los Angeles Rams", "#003594", "#FFA300", "NFC", "NFC West"),
    "LAC": ("Los Angeles Chargers", "#0080C6", "#FFC20E", "AFC", "AFC West"),
    "LV": ("Las Vegas Raiders", "#000000", "#A5ACAF", "AFC", "AFC West"),
    "MIA": ("Miami Dolphins", "#008E97", "#FC4C02", "AFC", "AFC East"),
    "MIN": ("Minnesota Vikings", "#4F2683", "#FFC62F", "NFC", "NFC North"),
    "NE": ("New England Patriots", "#002244", "#C60C30", "AFC", "AFC East"),
    "NO": ("New Orleans Saints", "#D3BC8D", "#101820", "NFC", "NFC South"),
    "NYG": ("New York Giants", "#0B2265", "#A71930", "NFC", "NFC East"),
    "NYJ": ("New York Jets", "#125740", "#FFFFFF", "AFC", "AFC East"),
    "PHI": ("Philadelphia Eagles", "#004C54", "#A5ACAF", "NFC", "NFC East"),
    "PIT": ("Pittsburgh Steelers", "#FFB612", "#101820", "AFC", "AFC North"),
    "SEA": ("Seattle Seahawks", "#002244", "#69BE28", "NFC", "NFC West"),
    "SF": ("San Francisco 49ers", "#AA0000", "#B3995D", "NFC", "NFC West"),
    "TB": ("Tampa Bay Buccaneers", "#D50A0A", "#FF7900", "NFC", "NFC South"),
    "TEN": ("Tennessee Titans", "#0C2340", "#4B92DB", "AFC", "AFC South"),
    "WAS": ("Washington Commanders", "#5A1414", "#FFB612", "NFC", "NFC East"),
}

ESPN_SLUG_MAP: dict[str, str] = {
    "LA": "lar",
    "WAS": "wsh",
}

_HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


def sanitize_hex_color(raw_color: str | None, fallback: str = "#38BDF8") -> str:
    if not raw_color:
        return fallback
    clean = raw_color.strip()
    if not clean.startswith("#"):
        clean = f"#{clean}"
    return clean.upper() if _HEX_RE.match(clean) else fallback


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    c = sanitize_hex_color(hex_color).lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def relative_luminance(hex_color: str) -> float:
    r_i, g_i, b_i = _hex_to_rgb(hex_color)
    rgb = [r_i / 255.0, g_i / 255.0, b_i / 255.0]
    lin = [(v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4) for v in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def lighten_hex_color(hex_color: str, factor: float = 0.32) -> str:
    r, g, b = _hex_to_rgb(hex_color)
    f = max(0.0, min(1.0, float(factor)))
    nr = min(255, int(round(r + (255 - r) * f)))
    ng = min(255, int(round(g + (255 - g) * f)))
    nb = min(255, int(round(b + (255 - b) * f)))
    return f"#{nr:02X}{ng:02X}{nb:02X}"


def compute_dark_mode_accent(primary_hex: str, secondary_hex: str, min_lum: float = 0.17) -> str:
    p = sanitize_hex_color(primary_hex)
    s = sanitize_hex_color(secondary_hex)
    lp = relative_luminance(p)
    if lp >= min_lum:
        return p
    ls = relative_luminance(s)
    if ls >= min_lum:
        return s
    base = s if ls > lp else p
    cand = lighten_hex_color(base, 0.32)
    if relative_luminance(cand) < min_lum:
        cand = lighten_hex_color(cand, 0.28)
    return cand


def perceptual_color_distance(hex_a: str, hex_b: str) -> float:
    r1, g1, b1 = _hex_to_rgb(hex_a)
    r2, g2, b2 = _hex_to_rgb(hex_b)
    dr = float(r1 - r2)
    dg = float(g1 - g2)
    db = float(b1 - b2)
    return math.sqrt(2.0 * dr * dr + 4.0 * dg * dg + 3.0 * db * db)


def resolve_distinct_pair_colors(color_a: str, color_b: str) -> tuple[str, str]:
    """Garantiza que dos series comparadas tengan colores claramente distinguibles a simple vista."""
    ca = sanitize_hex_color(color_a, "#38BDF8")
    cb = sanitize_hex_color(color_b, "#F59E0B")
    if perceptual_color_distance(ca, cb) >= 150.0:
        return ca, cb
    alternatives = ("#F59E0B", "#38BDF8", "#10B981", "#F472B6")
    best_alt = max(alternatives, key=lambda alt: perceptual_color_distance(ca, alt))
    return ca, best_alt


def hex_to_rgba(hex_color: str, alpha: float = 0.25) -> str:
    r, g, b = _hex_to_rgb(hex_color)
    a = max(0.0, min(1.0, float(alpha)))
    return f"rgba({r}, {g}, {b}, {a:.3f})"


def build_svg_avatar_data_uri(full_name: str, bg_hex: str = "#1E293B", accent_hex: str = "#E2E8F0") -> str:
    parts = [p for p in full_name.replace(".", " ").split() if p]
    if not parts:
        initials = "NFL"
    elif len(parts) == 1:
        initials = parts[0][:2].upper()
    else:
        initials = (parts[0][0] + parts[-1][0]).upper()

    bg = sanitize_hex_color(bg_hex, "#1E293B")
    fg = sanitize_hex_color(accent_hex, "#FFFFFF")
    svg = (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='120' height='120' viewBox='0 0 120 120'>"
        f"<circle cx='60' cy='60' r='57' fill='{bg}' stroke='{fg}' stroke-width='4'/>"
        f"<text x='50%' y='53%' dominant-baseline='middle' text-anchor='middle' "
        f"fill='#FFFFFF' font-family='Arial, sans-serif' font-size='40' font-weight='bold'>{initials}</text>"
        f"</svg>"
    )
    return f"data:image/svg+xml;utf8,{quote(svg)}"


def build_svg_shield_data_uri(team_abbr: str, bg_hex: str = "#0F172A", border_hex: str = "#94A3B8") -> str:
    abbr = team_abbr.strip().upper()[:3] or "NFL"
    bg = sanitize_hex_color(bg_hex, "#0F172A")
    bd = sanitize_hex_color(border_hex, "#FFFFFF")
    svg = (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='120' height='120' viewBox='0 0 120 120'>"
        f"<path d='M60 8 L106 26 L106 64 C106 90 85 108 60 114 C35 108 14 90 14 64 L14 26 Z' "
        f"fill='{bg}' stroke='{bd}' stroke-width='5'/>"
        f"<text x='50%' y='56%' dominant-baseline='middle' text-anchor='middle' "
        f"fill='#FFFFFF' font-family='Arial, sans-serif' font-size='32' font-weight='bold'>{abbr}</text>"
        f"</svg>"
    )
    return f"data:image/svg+xml;utf8,{quote(svg)}"


def build_team_visual_catalog(teams_df: pl.DataFrame | None = None) -> dict[str, TeamVisualIdentity]:
    catalog: dict[str, TeamVisualIdentity] = {}
    for abbr, (t_name, c1, c2, conf, div) in DEFAULT_NFL_TEAMS.items():
        slug = ESPN_SLUG_MAP.get(abbr, abbr.lower())
        logo = f"https://a.espncdn.com/i/teamlogos/nfl/500/{slug}.png"
        catalog[abbr] = TeamVisualIdentity(
            team_abbr=abbr,
            team_name=t_name,
            primary_color=c1,
            secondary_color=c2,
            accent_color=compute_dark_mode_accent(c1, c2),
            logo_url=logo,
            wordmark_url="",
            conference=conf,
            division=div,
        )

    if teams_df is None or teams_df.is_empty() or "team_abbr" not in teams_df.columns:
        return catalog

    exact_matches: set[str] = set()
    for row in teams_df.to_dicts():
        raw_abbr = str(row.get("team_abbr") or "").strip().upper()
        if not raw_abbr:
            continue
        norm_abbr = normalize_team_abbr(raw_abbr)
        is_exact = raw_abbr == norm_abbr
        if (not is_exact) and (norm_abbr in exact_matches):
            continue

        base = catalog.get(norm_abbr)
        t_name = str(row.get("team_name") or (base.team_name if base else norm_abbr)).strip()
        c1 = sanitize_hex_color(
            str(row.get("team_color") or ""),
            base.primary_color if base else "#1E293B",
        )
        c2 = sanitize_hex_color(
            str(row.get("team_color2") or ""),
            base.secondary_color if base else "#94A3B8",
        )
        logo_raw = str(row.get("team_logo_espn") or row.get("team_logo_wikipedia") or "").strip()
        logo_url = (
            logo_raw
            if logo_raw.startswith("http")
            else (base.logo_url if base else build_svg_shield_data_uri(norm_abbr, c1, c2))
        )
        wordmark_raw = str(row.get("team_wordmark") or "").strip()
        conf = str(row.get("team_conf") or (base.conference if base else "")).strip()
        div = str(row.get("team_division") or (base.division if base else "")).strip()

        catalog[norm_abbr] = TeamVisualIdentity(
            team_abbr=norm_abbr,
            team_name=t_name,
            primary_color=c1,
            secondary_color=c2,
            accent_color=compute_dark_mode_accent(c1, c2),
            logo_url=logo_url,
            wordmark_url=wordmark_raw if wordmark_raw.startswith("http") else "",
            conference=conf,
            division=div,
        )
        if is_exact:
            exact_matches.add(norm_abbr)

    return catalog


def build_player_headshot_lookup(
    players_df: pl.DataFrame | None,
    rosters_df: pl.DataFrame | None = None,
) -> dict[str, str]:
    lookup: dict[str, str] = {}

    for source_df in (rosters_df, players_df):
        if source_df is None or source_df.is_empty() or "gsis_id" not in source_df.columns:
            continue
        url_col = (
            "headshot"
            if "headshot" in source_df.columns
            else ("headshot_url" if "headshot_url" in source_df.columns else "")
        )
        if not url_col:
            continue

        sub = (
            source_df
            .select(["gsis_id", url_col])
            .filter(
                pl.col("gsis_id").is_not_null()
                & (pl.col("gsis_id") != "")
                & pl.col(url_col).is_not_null()
                & (pl.col(url_col) != "")
            )
            .unique(subset=["gsis_id"], keep="last")
        )
        for r in sub.to_dicts():
            url = str(r[url_col]).strip()
            if url.startswith("http"):
                lookup[str(r["gsis_id"])] = url

    return lookup


def resolve_player_photo(
    gsis_id: str,
    full_name: str,
    team_identity: TeamVisualIdentity,
    headshot_lookup: dict[str, str],
) -> str:
    url = headshot_lookup.get(gsis_id, "")
    if url.startswith("http"):
        return url
    return build_svg_avatar_data_uri(
        full_name=full_name,
        bg_hex=team_identity.primary_color,
        accent_hex=team_identity.accent_color,
    )
