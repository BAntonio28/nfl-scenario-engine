from __future__ import annotations

from typing import Annotated
from pydantic import BaseModel, ConfigDict, Field, model_validator
from contracts.regimes import ALL_REGIMES, ScoreRegime

Prob = Annotated[float, Field(ge=0.0, le=1.0)]
PosFloat = Annotated[float, Field(gt=0.0)]
NonNegFloat = Annotated[float, Field(ge=0.0)]


class AvailabilityOverride(BaseModel):
    model_config = ConfigDict(frozen=True)

    is_active: bool = True
    snap_cap_share: Prob = 1.0
    max_quarter_active: int = Field(default=5, ge=1, le=5)
    efficiency_multiplier: float = Field(default=1.0, gt=0.0, le=1.5)


class RegimeTacticalProfile(BaseModel):
    model_config = ConfigDict(frozen=True)

    seconds_per_play: Annotated[float, Field(ge=12.0, le=45.0)]
    pass_play_prob: Prob
    sack_rate_given_dropback: Prob
    qb_scramble_rate_given_dropback: Prob


class PlayerEfficiencyProfile(BaseModel):
    model_config = ConfigDict(frozen=True)

    catch_prob_given_target: Prob
    yards_per_catch_mean: NonNegFloat
    yards_per_catch_shape: PosFloat
    yards_per_carry_mean: float
    yards_per_carry_sd: PosFloat
    td_prob_redzone_target: Prob
    td_prob_redzone_carry: Prob


class PlayerParameterSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    gsis_id: str = Field(min_length=4)
    full_name: str
    position: str = Field(pattern=r"^(QB|RB|WR|TE|FB)$")
    target_share_by_regime: dict[ScoreRegime, Prob]
    carry_share_by_regime: dict[ScoreRegime, Prob]
    efficiency_by_regime: dict[ScoreRegime, PlayerEfficiencyProfile]
    override: AvailabilityOverride = AvailabilityOverride()

    @model_validator(mode="after")
    def validate_regime_coverage(self) -> PlayerParameterSpec:
        expected = set(ALL_REGIMES)
        if set(self.target_share_by_regime.keys()) != expected:
            raise ValueError(f"{self.full_name}: target_share_by_regime incompleto.")
        if set(self.carry_share_by_regime.keys()) != expected:
            raise ValueError(f"{self.full_name}: carry_share_by_regime incompleto.")
        if set(self.efficiency_by_regime.keys()) != expected:
            raise ValueError(f"{self.full_name}: efficiency_by_regime incompleto.")

        if not self.override.is_active:
            if any(v > 0.0 for v in self.target_share_by_regime.values()):
                raise ValueError(f"{self.full_name} esta inactivo pero tiene target_share > 0.")
            if any(v > 0.0 for v in self.carry_share_by_regime.values()):
                raise ValueError(f"{self.full_name} esta inactivo pero tiene carry_share > 0.")
        return self


class TeamParameterBundle(BaseModel):
    model_config = ConfigDict(frozen=True)

    team_abbr: str = Field(min_length=2, max_length=3)
    tactics_by_regime: dict[ScoreRegime, RegimeTacticalProfile]
    players: tuple[PlayerParameterSpec, ...]

    @model_validator(mode="after")
    def validate_simplex_and_quarter_depth(self) -> TeamParameterBundle:
        if set(self.tactics_by_regime.keys()) != set(ALL_REGIMES):
            raise ValueError(f"{self.team_abbr}: faltan regimenes en tactics_by_regime.")

        active = [p for p in self.players if p.override.is_active]
        if not active:
            raise ValueError(f"{self.team_abbr}: plantilla sin jugadores activos.")

        tol = 1e-5
        for regime in ALL_REGIMES:
            t_sum = sum(p.target_share_by_regime[regime] for p in active)
            c_sum = sum(p.carry_share_by_regime[regime] for p in active)
            if abs(t_sum - 1.0) > tol:
                raise ValueError(
                    f"{self.team_abbr} [{regime.value}]: target_share suma {t_sum:.6f}, debe ser 1.0"
                )
            if abs(c_sum - 1.0) > tol:
                raise ValueError(
                    f"{self.team_abbr} [{regime.value}]: carry_share suma {c_sum:.6f}, debe ser 1.0"
                )

            for quarter in range(1, 6):
                rem_t = sum(
                    p.target_share_by_regime[regime]
                    for p in active
                    if p.override.max_quarter_active >= quarter
                )
                rem_c = sum(
                    p.carry_share_by_regime[regime]
                    for p in active
                    if p.override.max_quarter_active >= quarter
                )
                if rem_t <= 0.0 or rem_c <= 0.0:
                    raise ValueError(
                        f"{self.team_abbr} [{regime.value}] Q{quarter}: retiro de titulares deja "
                        "al equipo sin receptores o corredores elegibles para renormalizar."
                    )
        return self

    def effective_shares(
        self, regime: ScoreRegime, quarter: int
    ) -> tuple[dict[str, float], dict[str, float]]:
        elig = [
            p for p in self.players
            if p.override.is_active and p.override.max_quarter_active >= quarter
        ]
        t_tot = sum(p.target_share_by_regime[regime] for p in elig)
        c_tot = sum(p.carry_share_by_regime[regime] for p in elig)
        t_map = {p.gsis_id: p.target_share_by_regime[regime] / t_tot for p in elig}
        c_map = {p.gsis_id: p.carry_share_by_regime[regime] / c_tot for p in elig}
        return t_map, c_map


class GameContextMeta(BaseModel):
    model_config = ConfigDict(frozen=True)

    game_id: str
    season: int = Field(ge=1999, le=2035)
    week: int = Field(ge=1, le=22)
    as_of_season: int
    as_of_week: int
    is_dome: bool
    wind_mph: NonNegFloat = 0.0
    temp_f: float = 68.0
    nflverse_spread_line: float
    market_total_line: PosFloat

    @model_validator(mode="after")
    def enforce_strict_point_in_time(self) -> GameContextMeta:
        if (self.as_of_season, self.as_of_week) >= (self.season, self.week):
            raise ValueError(
                f"FUGA TEMPORAL DETECTADA: corte ({self.as_of_season}, W{self.as_of_week}) "
                f"no es anterior al partido objetivo ({self.season}, W{self.week})."
            )
        return self


class GameParameterBundle(BaseModel):
    model_config = ConfigDict(frozen=True)

    context: GameContextMeta
    home: TeamParameterBundle
    away: TeamParameterBundle
