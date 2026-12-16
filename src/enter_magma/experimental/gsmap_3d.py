"""ADR-005 Quarantined: 3D GPU-accelerated gsMap 2.0 spatial bridge (CPU vectorized fallback)."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from enter_magma._compat import ExperimentalResult, ExperimentalWarning
from enter_magma.cellular.spatial import (
    GSMapRegionResult,
    GSMapSpotResult,
    compute_microdomain_gss,
    gsmap_spatial_bridge,
)


@dataclass(frozen=True)
class GSMap3DPayload:
    spot_results: tuple[GSMapSpotResult, ...]
    region_results: tuple[GSMapRegionResult, ...]
    device_used: str


def gsmap_v2_3d_spatial(
    spot_expr: np.ndarray,
    spot_coords_3d: np.ndarray,
    spot_ids: Sequence[str],
    region_ids: Sequence[str],
    snp_to_gene_weights: np.ndarray,
    gwas_chi2: np.ndarray,
    baseline_ld_scores: np.ndarray,
    *,
    n_gwas: int,
    n_ld: int,
    k_neighbors: int = 8,
) -> ExperimentalResult[GSMap3DPayload]:
    """Run 3D spatial micro-domain GSS + spatial S-LDSC + Cauchy region aggregation under ADR-005 quarantine."""
    warnings.warn(
        "gsmap_v2_3d_spatial is EXPERIMENTAL (quarantined per ADR-005) and cannot promote certified tiers.",
        ExperimentalWarning,
        stacklevel=2,
    )
    coords = np.asarray(spot_coords_3d, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"spot_coords_3d must have shape (n_spots, 3), got {coords.shape}")

    gss_3d = compute_microdomain_gss(spot_expr, coords, k_neighbors=k_neighbors)
    spot_res, reg_res = gsmap_spatial_bridge(
        gss_3d,
        spot_ids=spot_ids,
        region_ids=region_ids,
        snp_to_gene_weights=snp_to_gene_weights,
        gwas_chi2=gwas_chi2,
        baseline_ld_scores=baseline_ld_scores,
        n_gwas=n_gwas,
        n_ld=n_ld,
    )
    return ExperimentalResult(
        payload=GSMap3DPayload(
            spot_results=spot_res,
            region_results=reg_res,
            device_used="cpu_vectorized_fallback",
        ),
        method="gsmap_v2_3d_spatial",
        warnings_issued=("ADR-005 experimental quarantine",),
    )
