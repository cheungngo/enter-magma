"""Experimental Gene-to-Pathway Evidence Geometry (MAG-801..804; ADR-005 quarantined)."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from enter_magma._compat import ExperimentalResult, ExperimentalWarning, Lifted, MissingReason


@dataclass(frozen=True)
class GeneOperatorSimilarityResult:
    """Normalized quadratic-form operator similarity S_gh = tr(A_g R A_h R) / sqrt(...) (MAG-801)."""

    gene_a: str
    gene_b: str
    similarity: Lifted[float]
    covariance: Lifted[float]


@dataclass(frozen=True)
class PathwayRankReport:
    """Information rank of K_P = B^T Sigma_G B across pathway definitions (MAG-802)."""

    n_pathways: int
    numerical_rank: int
    stable_rank: Lifted[float]
    entropy_rank: Lifted[float]
    identical_pathway_pairs: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class PathwayFragmentationReport:
    """Locus dominance and Shannon effective locus count L_eff = exp(H_locus) (MAG-803)."""

    pathway_id: str
    n_genes: int
    n_genomic_intervals: int
    maximum_locus_contribution: Lifted[float]
    effective_locus_count: Lifted[float]
    leave_one_locus_out_max_drop: Lifted[float]
    single_locus_dominated: bool


@dataclass(frozen=True)
class ResolutionTransition:
    """Single step in the multi-resolution evidence ledger (MAG-804)."""

    from_level: str
    to_level: str
    n_input_units: int
    n_output_units: int
    retained_note: str
    discarded_note: str
    unidentifiable_count: int = 0


def gene_operator_similarity(
    A_g: np.ndarray,
    A_h: np.ndarray,
    R: np.ndarray,
    *,
    gene_a: str = "gene_a",
    gene_b: str = "gene_b",
) -> ExperimentalResult[GeneOperatorSimilarityResult]:
    """Compute quadratic-operator similarity S_gh under Gaussian null covariance R (MAG-801)."""
    warnings.warn(
        "gene_operator_similarity is EXPERIMENTAL (ADR-005) and cannot promote certified tiers.",
        ExperimentalWarning,
        stacklevel=2,
    )
    Ag = np.asarray(A_g, dtype=float)
    Ah = np.asarray(A_h, dtype=float)
    Rm = np.asarray(R, dtype=float)
    if Ag.shape != Rm.shape or Ah.shape != Rm.shape:
        payload = GeneOperatorSimilarityResult(
            gene_a=gene_a,
            gene_b=gene_b,
            similarity=Lifted.missing(MissingReason.NON_FINITE, detail="shape_mismatch"),
            covariance=Lifted.missing(MissingReason.NON_FINITE, detail="shape_mismatch"),
        )
        return ExperimentalResult(payload=payload, method="geometry.gene_equivalence.v1")

    M_g = Ag @ Rm
    M_h = Ah @ Rm
    tr_gh = float(np.trace(M_g @ M_h))
    tr_gg = float(np.trace(M_g @ M_g))
    tr_hh = float(np.trace(M_h @ M_h))
    if tr_gg <= 1e-15 or tr_hh <= 1e-15:
        payload = GeneOperatorSimilarityResult(
            gene_a=gene_a,
            gene_b=gene_b,
            similarity=Lifted.missing(MissingReason.SINGULAR_MATRIX, detail="zero_operator_norm"),
            covariance=Lifted.observed(2.0 * tr_gh),
        )
    else:
        sim = max(-1.0, min(1.0, tr_gh / math.sqrt(tr_gg * tr_hh)))
        payload = GeneOperatorSimilarityResult(
            gene_a=gene_a,
            gene_b=gene_b,
            similarity=Lifted.observed(sim),
            covariance=Lifted.observed(2.0 * tr_gh),
        )
    return ExperimentalResult(payload=payload, method="geometry.gene_equivalence.v1")


def pathway_information_rank(
    incidence_B: np.ndarray,
    pathway_ids: Sequence[str],
    sigma_g: np.ndarray | None = None,
) -> ExperimentalResult[PathwayRankReport]:
    """Evaluate numerical, stable, and entropy rank of K_P = B^T Sigma_G B (MAG-802)."""
    warnings.warn(
        "pathway_information_rank is EXPERIMENTAL (ADR-005) and cannot replace multiple-testing control.",
        ExperimentalWarning,
        stacklevel=2,
    )
    B = np.asarray(incidence_B, dtype=float)
    n_genes, n_p = B.shape
    Sig = np.eye(n_genes, dtype=float) if sigma_g is None else np.asarray(sigma_g, dtype=float)
    K_p = B.T @ Sig @ B
    eigvals = np.maximum(np.linalg.eigvalsh(0.5 * (K_p + K_p.T)), 0.0)
    num_rank = int(np.sum(eigvals > 1e-8))
    lam_max = float(np.max(eigvals)) if eigvals.size else 0.0
    tr_k = float(np.sum(eigvals))

    stable_r = Lifted.observed(tr_k / lam_max) if lam_max > 1e-15 else Lifted.missing(MissingReason.SINGULAR_MATRIX)
    if tr_k > 1e-15:
        probs = eigvals[eigvals > 1e-15] / tr_k
        ent = -float(np.sum(probs * np.log(probs)))
        ent_r = Lifted.observed(math.exp(ent))
    else:
        ent_r = Lifted.missing(MissingReason.SINGULAR_MATRIX)

    ident_pairs: list[tuple[str, str]] = []
    for i in range(n_p):
        for j in range(i + 1, n_p):
            if np.array_equal(B[:, i], B[:, j]):
                ident_pairs.append((str(pathway_ids[i]), str(pathway_ids[j])))

    payload = PathwayRankReport(
        n_pathways=n_p,
        numerical_rank=num_rank,
        stable_rank=stable_r,
        entropy_rank=ent_r,
        identical_pathway_pairs=tuple(ident_pairs),
    )
    return ExperimentalResult(payload=payload, method="geometry.pathway_rank.v1")


def pathway_fragmentation_audit(
    pathway_id: str,
    gene_locus_map: Mapping[str, str],
    gene_contributions: Mapping[str, float],
    *,
    dominance_threshold: float = 0.50,
) -> ExperimentalResult[PathwayFragmentationReport]:
    """Compute effective contributing locus count L_eff = exp(H_locus) and dominance (MAG-803)."""
    warnings.warn(
        "pathway_fragmentation_audit is EXPERIMENTAL (ADR-005).",
        ExperimentalWarning,
        stacklevel=2,
    )
    locus_sums: dict[str, float] = {}
    n_genes = 0
    for g, val in gene_contributions.items():
        if not math.isfinite(float(val)):
            continue
        n_genes += 1
        loc = gene_locus_map.get(g, f"unmapped:{g}")
        locus_sums[loc] = locus_sums.get(loc, 0.0) + max(0.0, float(val))

    total = sum(locus_sums.values())
    if total <= 1e-15 or not locus_sums:
        payload = PathwayFragmentationReport(
            pathway_id=pathway_id,
            n_genes=n_genes,
            n_genomic_intervals=len(locus_sums),
            maximum_locus_contribution=Lifted.missing(MissingReason.UNIDENTIFIABLE_VARIANCE),
            effective_locus_count=Lifted.missing(MissingReason.UNIDENTIFIABLE_VARIANCE),
            leave_one_locus_out_max_drop=Lifted.missing(MissingReason.UNIDENTIFIABLE_VARIANCE),
            single_locus_dominated=False,
        )
        return ExperimentalResult(payload=payload, method="geometry.fragmentation.v1")

    weights = [v / total for v in locus_sums.values() if v > 0.0]
    h_loc = -sum(w * math.log(w) for w in weights)
    l_eff = math.exp(h_loc)
    max_w = max(weights)
    payload = PathwayFragmentationReport(
        pathway_id=pathway_id,
        n_genes=n_genes,
        n_genomic_intervals=len(locus_sums),
        maximum_locus_contribution=Lifted.observed(max_w),
        effective_locus_count=Lifted.observed(l_eff),
        leave_one_locus_out_max_drop=Lifted.observed(max_w),
        single_locus_dominated=(max_w >= dominance_threshold),
    )
    return ExperimentalResult(payload=payload, method="geometry.fragmentation.v1")
