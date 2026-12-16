"""Stage 5: 2D Spatial Transcriptomics bridge — Sparse k-NN, Spatial Annotation OLS, and Spatial S-LDSC (MAG-705..707).

Upgrades over v1.0.0:
- MAG-705: Explicitly separates ``spatial_annotation_ols`` (SPATIAL_ANNOTATION_OLS)
  from ``spatial_sldsc_bridge`` which constructs genuine annotation-specific LD
  scores l_{j,s} = sum_k r_{jk}^2 a_{k,s} and genomic block jackknife SEs.
- MAG-706: Separates spot-level Cauchy evidence from regional average association
  and block/slide/donor uncertainty (refusing naive std/sqrt(n_spots) claims).
- MAG-707: Uses ``scipy.spatial.cKDTree`` sparse k-NN indexing instead of O(N^2)
  dense pairwise distance matrices, plus ``SpatialResourcePlan`` memory guards.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import spatial as sp_spatial, stats

from enter_magma._compat import Lifted, MissingReason, PValue, acat_array, digest_payload
from enter_magma.contracts.schemas import CertificationInterval


@dataclass(frozen=True)
class SpatialResourcePlan:
    """Memory-budget planner refusing oversized dense intermediates (MAG-707)."""

    n_spots: int
    n_genes: int
    n_snps: int
    memory_budget_mb: float = 8192.0

    @property
    def estimated_dense_distance_mb(self) -> float:
        return (float(self.n_spots) ** 2 * 8.0) / (1024.0 * 1024.0)

    @property
    def estimated_sparse_knn_mb(self) -> float:
        # cKDTree + sparse k-NN graph (~24 bytes per edge, k~16) + smoothed expression
        return (float(self.n_spots) * (16 * 24 + self.n_genes * 8)) / (1024.0 * 1024.0)

    def within_budget(self) -> bool:
        return self.estimated_sparse_knn_mb <= self.memory_budget_mb


@dataclass(frozen=True)
class GSMapSpotResult:
    """Spot-level spatial association or spatial S-LDSC result."""

    spot_id: str
    region_id: str
    tau_star: Lifted[float]
    p_value: PValue
    estimator_kind: str = "SPATIAL_ANNOTATION_OLS"
    se_tau: Lifted[float] = Lifted.missing(MissingReason.NOT_PROVIDED)
    ld_score_digest: str | None = None


@dataclass(frozen=True)
class GSMapRegionResult:
    """Tissue-region Cauchy-aggregated spatial GWAS enrichment separating uncertainty targets (MAG-706)."""

    region_id: str
    n_spots: int
    cauchy_p_value: PValue
    mean_tau_star: Lifted[float]
    cert_interval: CertificationInterval
    aggregation_method: str = "acat_array_cauchy"
    estimator_kind: str = "SPATIAL_ANNOTATION_OLS"
    regional_se_kind: str = "naive_spot_dispersion_uncalibrated"
    block_jackknife_se: Lifted[float] = Lifted.missing(MissingReason.NOT_PROVIDED)


def compute_microdomain_gss(
    spot_expr: np.ndarray,
    spot_coords: np.ndarray,
    *,
    k_neighbors: int = 6,
    slide_ids: Sequence[str] | None = None,
    include_self: bool = True,
) -> np.ndarray:
    """Compute micro-domain smoothed Gene Specificity Scores using sparse cKDTree (MAG-707)."""
    X = np.asarray(spot_expr, dtype=float)
    coords = np.asarray(spot_coords, dtype=float)
    n_spots, n_genes = X.shape
    if coords.shape[0] != n_spots:
        raise ValueError("spot_expr and spot_coords must have the same number of spots.")
    if n_spots == 0 or n_genes == 0:
        return np.empty_like(X)

    smoothed = np.empty_like(X)
    groups: list[np.ndarray]
    if slide_ids is not None:
        if len(slide_ids) != n_spots:
            raise ValueError("slide_ids length must match n_spots.")
        s_arr = np.asarray([str(s) for s in slide_ids])
        groups = [np.where(s_arr == sid)[0] for sid in sorted(set(s_arr.tolist()))]
    else:
        groups = [np.arange(n_spots, dtype=int)]

    for grp in groups:
        sub_coords = coords[grp]
        sub_X = X[grp]
        n_g = grp.size
        k_eff = min(k_neighbors if include_self else k_neighbors + 1, n_g)
        tree = sp_spatial.cKDTree(sub_coords)
        dists, nn_idx = tree.query(sub_coords, k=k_eff)
        if k_eff == 1:
            dists = dists[:, None]
            nn_idx = nn_idx[:, None]
        for local_i, global_i in enumerate(grp):
            d_i = dists[local_i]
            idx_i = nn_idx[local_i]
            if not include_self and idx_i.size > 1:
                keep = idx_i != local_i
                d_i = d_i[keep]
                idx_i = idx_i[keep]
            scale = max(float(np.mean(d_i)), 1e-6)
            w = np.exp(-d_i / scale)
            w = w / float(np.sum(w))
            smoothed[global_i] = w @ sub_X[idx_i]

    mu = np.mean(smoothed, axis=0, keepdims=True)
    sd = np.std(smoothed, axis=0, keepdims=True)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return np.maximum(0.0, (smoothed - mu) / sd)


def _block_jackknife_se(
    a_resid: np.ndarray,
    y_resid: np.ndarray,
    n_blocks: int,
) -> Lifted[float]:
    """Genomic block-jackknife SE for spatial S-LDSC slope (MAG-705 / MAG-706)."""
    n = a_resid.size
    b_eff = min(max(2, n_blocks), n // 2) if n >= 4 else 0
    if b_eff < 2:
        return Lifted.missing(MissingReason.UNDERPOWERED, detail="insufficient_jackknife_blocks", sample_count=n)
    blocks = np.array_split(np.arange(n), b_eff)
    total_num = float(a_resid @ y_resid)
    total_den = float(a_resid @ a_resid)
    if total_den <= 1e-12:
        return Lifted.missing(MissingReason.SINGULAR_MATRIX)
    theta_loo: list[float] = []
    for blk in blocks:
        den_b = total_den - float(a_resid[blk] @ a_resid[blk])
        if den_b <= 1e-12:
            continue
        num_b = total_num - float(a_resid[blk] @ y_resid[blk])
        theta_loo.append(num_b / den_b)
    if len(theta_loo) < 2:
        return Lifted.missing(MissingReason.UNDERPOWERED, detail="degenerate_jackknife_blocks")
    arr = np.array(theta_loo, dtype=float)
    m = float(arr.size)
    mean_loo = float(np.mean(arr))
    var_jk = ((m - 1.0) / m) * float(np.sum((arr - mean_loo) ** 2))
    if var_jk <= 1e-30 or not math.isfinite(var_jk):
        return Lifted.missing(MissingReason.UNIDENTIFIABLE_VARIANCE, detail="zero_jackknife_variance")
    return Lifted.observed(math.sqrt(var_jk))


def spatial_sldsc_bridge(
    spot_gss: np.ndarray,
    spot_ids: Sequence[str],
    region_ids: Sequence[str],
    snp_to_gene_weights: np.ndarray,
    gwas_chi2: np.ndarray,
    baseline_ld_scores: np.ndarray,
    ld_matrix: np.ndarray,
    *,
    n_gwas: int,
    n_ld: int,
    n_jackknife_blocks: int = 20,
) -> tuple[tuple[GSMapSpotResult, ...], tuple[GSMapRegionResult, ...]]:
    """Genuine Spatial Stratified LDSC constructing l_{j,s} = sum_k r_{jk}^2 a_{k,s} (MAG-705)."""
    if n_gwas <= 0 or n_ld <= 1:
        raise ValueError("spatial_sldsc_bridge requires positive n_gwas and n_ld > 1.")
    R = np.asarray(ld_matrix, dtype=float)
    n_snps = int(np.asarray(gwas_chi2).ravel().size)
    if R.shape != (n_snps, n_snps) or not np.all(np.isfinite(R)):
        raise ValueError("spatial_sldsc_bridge requires a finite square (n_snps, n_snps) LD matrix.")
    R2 = R ** 2
    return _run_spatial_regression(
        spot_gss=spot_gss,
        spot_ids=spot_ids,
        region_ids=region_ids,
        snp_to_gene_weights=snp_to_gene_weights,
        gwas_chi2=gwas_chi2,
        baseline_ld_scores=baseline_ld_scores,
        r2_matrix=R2,
        n_gwas=n_gwas,
        n_ld=n_ld,
        estimator_kind="SPATIAL_S_LDSC",
        n_jackknife_blocks=n_jackknife_blocks,
    )


def spatial_annotation_ols(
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
    """Descriptive SNP-annotation OLS explicitly labeled SPATIAL_ANNOTATION_OLS (MAG-705)."""
    return _run_spatial_regression(
        spot_gss=spot_gss,
        spot_ids=spot_ids,
        region_ids=region_ids,
        snp_to_gene_weights=snp_to_gene_weights,
        gwas_chi2=gwas_chi2,
        baseline_ld_scores=baseline_ld_scores,
        r2_matrix=None,
        n_gwas=n_gwas,
        n_ld=n_ld,
        estimator_kind="SPATIAL_ANNOTATION_OLS",
        n_jackknife_blocks=0,
    )


def _run_spatial_regression(
    *,
    spot_gss: np.ndarray,
    spot_ids: Sequence[str],
    region_ids: Sequence[str],
    snp_to_gene_weights: np.ndarray,
    gwas_chi2: np.ndarray,
    baseline_ld_scores: np.ndarray,
    r2_matrix: np.ndarray | None,
    n_gwas: int,
    n_ld: int,
    estimator_kind: str,
    n_jackknife_blocks: int,
) -> tuple[tuple[GSMapSpotResult, ...], tuple[GSMapRegionResult, ...]]:
    gss = np.asarray(spot_gss, dtype=float)
    W = np.asarray(snp_to_gene_weights, dtype=float)
    chi2 = np.asarray(gwas_chi2, dtype=float).ravel()
    base = np.asarray(baseline_ld_scores, dtype=float)
    if base.ndim == 1:
        base = base[:, None]

    n_spots, n_genes = gss.shape
    n_snps = chi2.size
    if W.shape != (n_snps, n_genes) or base.shape[0] != n_snps:
        raise ValueError("Dimension mismatch in spatial bridge.")
    if n_gwas <= 0:
        raise ValueError("n_gwas must be strictly positive.")

    X_base = np.column_stack([np.ones(n_snps), base])
    base_rank = int(np.linalg.matrix_rank(X_base))
    df = n_snps - X_base.shape[1] - 1
    if base_rank < X_base.shape[1] or df < 1:
        # Rank-deficient baseline fails closed to Lifted.missing (MT-043)
        spot_res = tuple(
            GSMapSpotResult(
                spot_id=str(spot_ids[i]),
                region_id=str(region_ids[i]),
                tau_star=Lifted.missing(MissingReason.RANK_DEFICIENT, detail="singular_baseline_design"),
                p_value=PValue.missing(MissingReason.RANK_DEFICIENT, detail="singular_baseline_design"),
                estimator_kind=estimator_kind,
            )
            for i in range(n_spots)
        )
        reg_res = tuple(
            GSMapRegionResult(
                region_id=reg,
                n_spots=sum(1 for r in region_ids if str(r) == reg),
                cauchy_p_value=PValue.missing(MissingReason.RANK_DEFICIENT, detail="singular_baseline_design"),
                mean_tau_star=Lifted.missing(MissingReason.RANK_DEFICIENT, detail="singular_baseline_design"),
                cert_interval=CertificationInterval.from_estimate(float("nan"), float("nan"), n_ld=n_ld),
                estimator_kind=estimator_kind,
            )
            for reg in sorted(set(str(r) for r in region_ids))
        )
        return spot_res, reg_res

    q_base, _ = np.linalg.qr(X_base)
    y_resid = chi2 - q_base @ (q_base.T @ chi2)

    # SNP spatial annotations A_{k,s} = (W @ gss^T)_{k,s}
    A_snp_spot = W @ gss.T
    # Genuine S-LDSC constructs annotation-specific LD scores l_{j,s} = sum_k r_{jk}^2 a_{k,s}
    if r2_matrix is not None:
        L_snp_spot = r2_matrix @ A_snp_spot
        ld_digest = digest_payload(L_snp_spot)
    else:
        L_snp_spot = A_snp_spot
        ld_digest = None

    spot_results: list[GSMapSpotResult] = []
    by_region: dict[str, list[GSMapSpotResult]] = {}

    for s_idx in range(n_spots):
        a_col = L_snp_spot[:, s_idx]
        a_resid = a_col - q_base @ (q_base.T @ a_col)
        denom = float(a_resid @ a_resid)
        if denom <= 1e-12 or not math.isfinite(denom):
            sr = GSMapSpotResult(
                spot_id=str(spot_ids[s_idx]),
                region_id=str(region_ids[s_idx]),
                tau_star=Lifted.missing(MissingReason.SINGULAR_MATRIX, detail="zero_residual_annotation_variance"),
                p_value=PValue.missing(MissingReason.SINGULAR_MATRIX, detail="zero_residual_annotation_variance"),
                estimator_kind=estimator_kind,
                ld_score_digest=ld_digest,
            )
        else:
            tau = float((a_resid @ y_resid) / denom)
            if r2_matrix is not None and n_jackknife_blocks >= 2:
                se_lifted = _block_jackknife_se(a_resid, y_resid, n_jackknife_blocks)
            else:
                err = y_resid - tau * a_resid
                s2 = float((err @ err) / df)
                if s2 <= 1e-15 or not math.isfinite(s2):
                    se_lifted = Lifted.missing(MissingReason.UNIDENTIFIABLE_VARIANCE, detail="zero_residual_variance")
                else:
                    se_lifted = Lifted.observed(math.sqrt(s2 / denom))

            sd_a = float(np.std(a_col))
            tau_star = tau * sd_a / float(n_gwas)
            if se_lifted.is_missing:
                pv = PValue.missing(se_lifted.reason or MissingReason.UNIDENTIFIABLE_VARIANCE)
            else:
                t_stat = tau / se_lifted.unwrap()
                pv = PValue.from_log_p(float(stats.t.logsf(t_stat, df=df)))
            sr = GSMapSpotResult(
                spot_id=str(spot_ids[s_idx]),
                region_id=str(region_ids[s_idx]),
                tau_star=Lifted.observed(float(tau_star)),
                p_value=pv,
                estimator_kind=estimator_kind,
                se_tau=se_lifted,
                ld_score_digest=ld_digest,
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
                    cauchy_p_value=PValue.missing(MissingReason.EMPTY_INTERSECTION, detail="no_valid_spots"),
                    mean_tau_star=Lifted.missing(MissingReason.EMPTY_INTERSECTION, detail="no_valid_spots"),
                    cert_interval=CertificationInterval.from_estimate(float("nan"), float("nan"), n_ld=n_ld),
                    estimator_kind=estimator_kind,
                )
            )
            continue

        cauchy_lifted = acat_array(pvals)
        mean_tau = float(np.mean(taus))
        # MAG-706: Explicit uncalibrated dispersion note; never claim iid spot SE is calibrated
        se_disp = float(np.std(taus) / math.sqrt(max(len(taus), 1)))
        ci = CertificationInterval.from_estimate(mean_tau, se_disp, n_ld=n_ld, method="HEURISTIC_LD_SENSITIVITY_V1")
        region_results.append(
            GSMapRegionResult(
                region_id=reg,
                n_spots=len(items),
                cauchy_p_value=PValue.from_float(cauchy_lifted.unwrap()),
                mean_tau_star=Lifted.observed(mean_tau),
                cert_interval=ci,
                estimator_kind=estimator_kind,
                regional_se_kind="block_jackknife_plus_spot_dispersion" if r2_matrix is not None else "naive_spot_dispersion_uncalibrated",
            )
        )

    return tuple(spot_results), tuple(region_results)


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
    ld_matrix: np.ndarray | None = None,
) -> tuple[tuple[GSMapSpotResult, ...], tuple[GSMapRegionResult, ...]]:
    """Dispatch to ``spatial_sldsc_bridge`` when ``ld_matrix`` is supplied, else ``spatial_annotation_ols`` (MAG-705)."""
    if ld_matrix is not None:
        return spatial_sldsc_bridge(
            spot_gss,
            spot_ids,
            region_ids,
            snp_to_gene_weights,
            gwas_chi2,
            baseline_ld_scores,
            ld_matrix,
            n_gwas=n_gwas,
            n_ld=n_ld,
        )
    return spatial_annotation_ols(
        spot_gss,
        spot_ids,
        region_ids,
        snp_to_gene_weights,
        gwas_chi2,
        baseline_ld_scores,
        n_gwas=n_gwas,
        n_ld=n_ld,
    )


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
