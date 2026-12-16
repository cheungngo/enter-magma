"""Stage 3: Causal Effector Gene Prioritization (FLAMES, LOCO PoPS, Psy04-B cut factorization)."""

from enter_magma.effector.flames import (
    CredibleSetSignal,
    EffectorScore,
    LOCOCutValidator,
    LOCOViolationError,
    PoPSResult,
    compute_pops_loco,
    flames_prioritize_effectors,
)

__all__ = [
    "LOCOViolationError",
    "LOCOCutValidator",
    "CredibleSetSignal",
    "PoPSResult",
    "EffectorScore",
    "compute_pops_loco",
    "flames_prioritize_effectors",
]
