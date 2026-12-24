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
    """
    Calcula el Continuous Ranked Probability Score (CRPS) exacto de una muestra empirica
    x_1..x_M contra el valor observado y en tiempo O(M log M):
        CRPS(F_M, y) = (1/M) sum |x_i - y| - (1 / M^2) sum_{i=1}^M (2i - M - 1) x_{(i)}
    Si toda la muestra colapsa en un solo punto c, CRPS se reduce exactamente al MAE |c - y|.
    """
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
    """Version vectorizada O(N * M log M) para evaluar N jugadores x M simulaciones."""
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
    """Brier Score multiclase sobre una particion exhaustiva (rango [0.0, 2.0]; menor es mejor)."""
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
    """Skill Score estandar: 1 - (Loss_modelo / Loss_baseline). > 0 indica mejora real fuera de muestra."""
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
    """
    Compuerta invariante de Capa 5:
    Rechaza cualquier cambio en Capa 1 o Capa 2 que degrade el CRPS global de jugadores
    o el Brier Score de los 5 escenarios mas alla de la tolerancia numerica de muestreo.
    """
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
