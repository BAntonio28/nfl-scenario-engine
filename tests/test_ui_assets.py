from __future__ import annotations

import polars as pl

from ui.visual_assets import (
    build_player_headshot_lookup,
    build_team_visual_catalog,
    hex_to_rgba,
    resolve_player_photo,
)


def test_team_visual_catalog_prioritizes_modern_franchises_over_historical_rows() -> None:
    mock_teams = pl.DataFrame({
        "team_abbr": ["STL", "LA", "OAK", "LV", "KC"],
        "team_name": [
            "St. Louis Rams",
            "Los Angeles Rams",
            "Oakland Raiders",
            "Las Vegas Raiders",
            "Kansas City Chiefs",
        ],
        "team_color": ["#002244", "#003594", "#000000", "#000000", "#E31837"],
        "team_color2": ["#B3995D", "#FFA300", "#A5ACAF", "#A5ACAF", "#FFB81C"],
        "team_logo_espn": [
            "https://example.com/stl.png",
            "https://example.com/la.png",
            "https://example.com/oak.png",
            "https://example.com/lv.png",
            "https://example.com/kc.png",
        ],
    })

    catalog = build_team_visual_catalog(mock_teams)
    assert len(catalog) >= 32
    assert catalog["LA"].team_name == "Los Angeles Rams"
    assert catalog["LA"].logo_url == "https://example.com/la.png"
    assert catalog["LV"].team_name == "Las Vegas Raiders"
    assert hex_to_rgba("#E31837", 0.5) == "rgba(227, 24, 55, 0.500)"


def test_player_photo_resolver_uses_headshot_and_svg_fallback() -> None:
    players_df = pl.DataFrame({
        "gsis_id": ["00-MAHOMES", "00-ROOKIE"],
        "headshot": ["https://static.www.nfl.com/mahomes.png", None],
    })
    lookup = build_player_headshot_lookup(players_df)
    catalog = build_team_visual_catalog()

    p_real = resolve_player_photo("00-MAHOMES", "Patrick Mahomes", catalog["KC"], lookup)
    p_fallback = resolve_player_photo("00-ROOKIE", "Xavier Worthy", catalog["KC"], lookup)

    assert p_real == "https://static.www.nfl.com/mahomes.png"
    assert p_fallback.startswith("data:image/svg+xml;utf8,")
    assert "XW" in p_fallback
