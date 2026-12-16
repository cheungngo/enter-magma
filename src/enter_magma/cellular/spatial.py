"""Stage 5: 2D Spatial Transcriptomics bridge (gsMap / Spatial S-LDSC + Cauchy region aggregation)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats

from enter_magma._compat import Lifted, MissingReason, PValue, acat_array
from enter_magma.contracts.schemas import CertificationInterval


@dataclass(frozen=True)
class GSMapSpotResult:
    """Spot-level spatial S-LDSC enrichment result."""

    spot_id: str
    region_id: str
    tau_star: Lifted[float]
    p_value: PValue


@dataclass(frozen=True)
class GSMapRegionResult:
    """Tissue-region Cauchy-aggregated spatial GWAS enrichment with Oai265-B interval."""

    region_id: str
    n_spots: int
    cauchy_p_value: PValue
    mean_tau_star: Lifted[float]
    cert_interval: CertificationInterval
    aggregation_method: str = "acat_array_cauchy"


def compute_microdomain_gss(
    spot_expr: np.ndarray,
    spot_coords: np.ndarray,
    *,
    k_neighbors: int = 6,
) -> np.ndarray:
    """Compute micro-domain smoothed Gene Specificity Scores (GSS) for 2D Visium/Stereo-seq spots."""
    X = np.asarray(spot_expr, dtype=float)
    coords = np.asarray(spot_coords, dtype=float)
    n_spots, n_genes = X.shape
    if coords.shape[0] != n_spots:
        raise ValueError("spot_expr and spot_coords must have the same number of spots.")
    if n_spots == 0 or n_genes == 0:
        return np.empty_like(X)

    # K-nearest-neighbor spatial micro-domain message passing (GNN-style local pooling)
    dists = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    k_eff = min(k_neighbors, n_spots)
    smoothed = np.empty_like(X)
    for i in range(n_spots):
        nn_idx = np.argpartition(dists[i], k_eff - 1)[:k_eff]
        w = np.exp(-dists[i, nn_idx] / max(float(np.mean(dists[i, nn_idx])), 1e-6))
        w = w / float(np.sum(w))
        smoothed[i] = w @ X[nn_idx]

    # Normalize per gene across spots into non-negative specificity scores
    mu = np.mean(smoothed, axis=0, keepdims=True)
    sd = np.std(smoothed, axis=0, keepdims=True)
    sd = np.where(sd > 1e-12, sd, 1.0)
    z_gss = np.maximum(0.0, (smoothed - mu) / sd)
    return z_gss


def gsmap_spatial_bridge(
    spot_gss: np.ndarray,
    spot_ids: Sequence[str],
    region_ids: Sequence[str],
    snp_to_gene_weights: np.ndarray,
    gwas_chi2: np.ndarray,
    baseline_ld_scores: np.ndarray,
    *,
    n_gwas: int,
    n_ld: int,
) -> tuple[tuple[GSMapSpotResult, ...], tuple[GSMapRegionResult, ...]]:
    """Run vectorized conditional spatial S-LDSC per spot and Cauchy-aggregate into tissue regions.

    - ``spot_gss``: (n_spots, n_genes)
    - ``snp_to_gene_weights``: (n_snps, n_genes) from Stage 1 TSS + epigenomic/Hi-C maps
    - ``gwas_chi2``: (n_snps,) GWAS chi-square statistics
    - ``baseline_ld_scores``: (n_snps, n_base) baseline S-LDSC annotations
    """
    gss = np.asarray(spot_gss, dtype=float)
    W = np.asarray(snp_to_gene_weights, dtype=float)
    chi2 = np.asarray(gwas_chi2, dtype=float).ravel()
    base = np.asarray(baseline_ld_scores, dtype=float)
    if base.ndim == 1:
        base = base[:, None]

    n_spots, n_genes = gss.shape
    n_snps = chi2.size
    if W.shape != (n_snps, n_genes) or base.shape[0] != n_snps:
        raise ValueError("Dimension mismatch in gsmap_spatial_bridge.")

    # Pre-project baseline annotations (intercept + baseline LD scores) for fast conditional S-LDSC
    X_base = np.column_stack([np.ones(n_snps), base])
    q_base, _ = np.linalg.qr(X_base)
    y_resid = chi2 - q_base @ (q_base.T @ chi2)
    df = max(1, n_snps - X_base.shape[1] - 1)

    # Map spot GSS -> SNP spatial annotation matrix: (n_snps, n_spots)
    A_snp_spot = W @ gss.T

    spot_results: list[GSMapSpotResult] = []
    by_region: dict[str, list[GSMapSpotResult]] = {}

    for s_idx in range(n_spots):
        a_col = A_snp_spot[:, s_idx]
        a_resid = a_col - q_base @ (q_base.T @ a_col)
        denom = float(a_resid @ a_resid)
        if denom <= 1e-12 or not math.isfinite(denom):
            sr = GSMapSpotResult(
                spot_id=str(spot_ids[s_idx]),
                region_id=str(region_ids[s_idx]),
                tau_star=Lifted.missing(MissingReason.SINGULAR_MATRIX, spot_id=str(spot_ids[s_idx])),
                p_value=PValue.missing(MissingReason.SINGULAR_MATRIX, spot_id=str(spot_ids[s_idx])),
            )
        else:
            tau = float((a_resid @ y_resid) / denom)
            err = y_resid - tau * a_resid
            s2 = float((err @ err) / df)
            se_tau = math.sqrt(max(s2 / denom, 1e-30))
            t_stat = tau / se_tau
            p_val = float(stats.t.sf(t_stat, df=df))
            # Standardized tau* scaled by annotation SD and N_gwas
            sd_a = float(np.std(a_col))
            tau_star = tau * sd_a / max(float(n_gwas), 1.0)
            sr = GSMapSpotResult(
                spot_id=str(spot_ids[s_idx]),
                region_id=str(region_ids[s_idx]),
                tau_star=Lifted.observed(float(tau_star)),
                p_value=PValue.from_float(p_val),
            )
        spot_results.append(sr)
        by_region.setdefault(sr.region_id, []).append(sr)

    region_results: list[GSMapRegionResult] = []
    for reg in sorted(by_region.keys()):
        items = by_region[reg]
        pvals = [r.p_value.value for r in items if not r.p_value.is_missing]
        taus = [r.tau_star.unwrap() for r in items if not r.tau_star.is_missing]
        if not pvals:
            region_results.append(
                GSMapRegionResult(
                    region_id=reg,
                    n_spots=len(items),
                    cauchy_p_value=PValue.missing(MissingReason.EMPTY_INTERSECTION, region_id=reg),
                    mean_tau_star=Lifted.missing(MissingReason.EMPTY_INTERSECTION, region_id=reg),
                    cert_interval=CertificationInterval.from_estimate(float("nan"), float("nan"), n_ld=n_ld),
                )
            )
            continue

        # Strictly aggregate spatially autocorrelated spots with Cauchy combination (ENT226)
        cauchy_lifted = acat_array(pvals)
        mean_tau = float(np.mean(taus))
        se_tau = float(np.std(taus) / math.sqrt(max(len(taus), 1)))
        ci = CertificationInterval.from_estimate(mean_tau, se_tau, n_ld=n_ld, method="gsmap_spatial_oai265b")
        region_results.append(
            GSMapRegionResult(
                region_id=reg,
                n_spots=len(items),
                cauchy_p_value=PValue.from_float(cauchy_lifted.unwrap()),
                mean_tau_star=Lifted.observed(mean_tau),
                cert_interval=ci,
            )
        )

    return tuple(spot_results), tuple(region_results)


class SpatialGWASAtlasConnector:
    """Read-only connector for precomputed Spatial GWAS Atlas reference tracks."""

    def __init__(self, index_path: str | Path) -> None:
        self.index_path = Path(index_path)

    def load_reference_track(self, trait_id: str, tissue_id: str) -> dict[str, Any]:
        if not self.index_path.exists():
            raise FileNotFoundError(f"Spatial GWAS Atlas index not found: {self.index_path}")
        payload = json.loads(self.index_path.read_text(encoding="utf-8"))
        key = f"{trait_id}:{tissue_id}"
        if key not in payload:
            raise KeyError(f"Track {key!r} not found in Spatial GWAS Atlas index.")
        return dict(payload[key])
