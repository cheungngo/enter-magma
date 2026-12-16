"""Stage 0: Cross-ancestry LD sensitivity diagnostics (MAG-205)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence

import numpy as np

from enter_magma._compat import Lifted, MissingReason


class AncestrySensitivityStatus(str, Enum):
    """Distinguishes reference LD mismatch from biological heterogeneity (MAG-205)."""

    REFERENCE_ROBUST = "REFERENCE_ROBUST"
    REFERENCE_SENSITIVE = "REFERENCE_SENSITIVE"
    COVERAGE_DIFFERENCE = "COVERAGE_DIFFERENCE"
    ANCESTRY_MISMATCH = "ANCESTRY_MISMATCH"
    UNIDENTIFIABLE = "UNIDENTIFIABLE"


@dataclass(frozen=True)
class CrossAncestryLDReport:
    """Comparison of two ancestry LD references on overlapping variants."""

    ancestry_a: str
    ancestry_b: str
    n_snps_a: int
    n_snps_b: int
    n_shared_snps: int
    snp_overlap_fraction: float
    relative_ld_difference: Lifted[float]
    eigenspace_alignment: Lifted[float]
    status: AncestrySensitivityStatus


def compare_ancestry_ld(
    snps_a: Sequence[str],
    R_a: np.ndarray,
    snps_b: Sequence[str],
    R_b: np.ndarray,
    *,
    ancestry_a: str = "EUR",
    ancestry_b: str = "AFR",
    top_k: int = 5,
    robust_tol: float = 0.15,
    mismatch_tol: float = 0.40,
) -> CrossAncestryLDReport:
    """Compare SNP overlap, relative Frobenius LD difference, and top-k eigenspace alignment."""
    idx_a = {s: i for i, s in enumerate(snps_a)}
    idx_b = {s: i for i, s in enumerate(snps_b)}
    shared = [s for s in snps_a if s in idx_b]
    union_n = len(set(snps_a) | set(snps_b))
    overlap = len(shared) / union_n if union_n > 0 else 0.0

    if len(shared) < 2:
        return CrossAncestryLDReport(
            ancestry_a=ancestry_a,
            ancestry_b=ancestry_b,
            n_snps_a=len(snps_a),
            n_snps_b=len(snps_b),
            n_shared_snps=len(shared),
            snp_overlap_fraction=overlap,
            relative_ld_difference=Lifted.missing(MissingReason.EMPTY_INTERSECTION, sample_count=len(shared)),
            eigenspace_alignment=Lifted.missing(MissingReason.EMPTY_INTERSECTION, sample_count=len(shared)),
            status=AncestrySensitivityStatus.UNIDENTIFIABLE,
        )

    ia = [idx_a[s] for s in shared]
    ib = [idx_b[s] for s in shared]
    Ra = np.asarray(R_a, dtype=float)[np.ix_(ia, ia)]
    Rb = np.asarray(R_b, dtype=float)[np.ix_(ib, ib)]

    norm_base = max(float(np.linalg.norm(Ra, ord="fro")), float(np.linalg.norm(Rb, ord="fro")), 1e-12)
    rel_diff = float(np.linalg.norm(Ra - Rb, ord="fro") / norm_base)

    _, va = np.linalg.eigh(0.5 * (Ra + Ra.T))
    _, vb = np.linalg.eigh(0.5 * (Rb + Rb.T))
    k = min(top_k, len(shared))
    Ua = va[:, -k:]
    Ub = vb[:, -k:]
    svals = np.linalg.svd(Ua.T @ Ub, compute_uv=False)
    align = float(np.mean(np.clip(svals, 0.0, 1.0)))

    if overlap < 0.5:
        status = AncestrySensitivityStatus.COVERAGE_DIFFERENCE
    elif rel_diff >= mismatch_tol:
        status = AncestrySensitivityStatus.ANCESTRY_MISMATCH
    elif rel_diff >= robust_tol:
        status = AncestrySensitivityStatus.REFERENCE_SENSITIVE
    else:
        status = AncestrySensitivityStatus.REFERENCE_ROBUST

    return CrossAncestryLDReport(
        ancestry_a=ancestry_a,
        ancestry_b=ancestry_b,
        n_snps_a=len(snps_a),
        n_snps_b=len(snps_b),
        n_shared_snps=len(shared),
        snp_overlap_fraction=overlap,
        relative_ld_difference=Lifted.observed(rel_diff),
        eigenspace_alignment=Lifted.observed(align),
        status=status,
    )
