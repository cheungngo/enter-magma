"""Stage 4: Streaming Overlap-Aware Pathway Null Calibration (MAG-014, MAG-602..605).

Upgrades over v1.0.0:
- MAG-014: Streaming permutation engine (no dense (n_permutations, n_genes) allocation).
- MAG-602: Direct uniform permutation within exact multiplicity strata (no swap-mixing heuristic needed).
- MAG-603: NullSupportCertificate auditing frozen/singleton strata and degenerate nulls.
- MAG-604: Honest model-sensitivity labels (NAIVE_ONLY, OVERLAP_AWARE_ONLY, CONCORDANT_SUPPORT,
  CONCORDANT_NONREJECTION, UNIDENTIFIABLE) instead of calling disagreements 'false positives'.
- MAG-605: Monte Carlo resolution metadata (minimum_attainable_p, resolution_limited, Wilson CI).
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np
from scipy import stats

from enter_magma._compat import Lifted, MissingReason, PValue
from enter_magma.contracts.schemas import (
    NullModelDisagreementReport,
    NullSupportCertificate,
    OverlapNullContract,
)


def min_coordinate_sweeps(n_genes: int, factor: float = 2.0) -> int:
    """Reference sweep scale retained for API compatibility."""
    if n_genes <= 1:
        return 1
    return max(2, int(math.ceil(factor * math.log(float(n_genes)))))


def _naive_competitive_p(z: np.ndarray, in_set: np.ndarray) -> PValue:
    """Standard one-sided competitive linear regression t-test (refuses zero-SE significance)."""
    n_in = int(np.sum(in_set))
    n_out = int(z.size - n_in)
    if n_in < 2 or n_out < 2:
        return PValue.missing(MissingReason.UNDERPOWERED, sample_count=n_in)
    z_in = z[in_set]
    z_out = z[~in_set]
    diff = float(np.mean(z_in) - np.mean(z_out))
    s2 = (
        float(np.sum((z_in - np.mean(z_in)) ** 2))
        + float(np.sum((z_out - np.mean(z_out)) ** 2))
    ) / float(z.size - 2)
    if s2 <= 1e-15 or not math.isfinite(s2):
        return PValue.missing(MissingReason.UNIDENTIFIABLE_VARIANCE, detail="zero_pooled_variance")
    se = math.sqrt(s2 * (1.0 / n_in + 1.0 / n_out))
    t_stat = diff / se
    return PValue.from_log_p(float(stats.t.logsf(t_stat, df=z.size - 2)))


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for Monte Carlo empirical p-value uncertainty (MAG-605)."""
    if n <= 0:
        return (0.0, 1.0)
    phat = k / float(n)
    denom = 1.0 + (z * z) / n
    center = (phat + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((phat * (1.0 - phat) + (z * z) / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def _direct_stratified_permutation(
    rng: np.random.Generator,
    bins: list[np.ndarray],
    n_genes: int,
) -> np.ndarray:
    """Direct uniform random permutation within each exact multiplicity stratum (MAG-602)."""
    perm = np.arange(n_genes, dtype=int)
    for b in bins:
        if b.size > 1:
            perm[b] = rng.permutation(b)
    return perm


def overlap_aware_pathway_test(
    gene_z_scores: Mapping[str, float],
    pathways: Mapping[str, Sequence[str]],
    *,
    alpha: float = 0.05,
    n_permutations: int = 200,
    seed: int = 42,
) -> NullModelDisagreementReport:
    """Compare naive competitive regression against a streaming overlap-aware stratified null."""
    genes = sorted(g for g, v in gene_z_scores.items() if math.isfinite(float(v)))
    n_genes = len(genes)
    if n_genes < 4 or not pathways:
        return NullModelDisagreementReport(
            n_pathways=len(pathways),
            alpha=alpha,
            naive_significant=0,
            overlap_aware_significant=0,
            hub_driven_false_positives=(),
            disagreement_rate=0.0,
            pathway_contracts=(),
        )

    gene_idx = {g: i for i, g in enumerate(genes)}
    z = np.array([float(gene_z_scores[g]) for g in genes], dtype=float)

    multiplicity = np.zeros(n_genes, dtype=int)
    pathway_indices: dict[str, np.ndarray] = {}
    pathway_masks: dict[str, np.ndarray] = {}
    for pid, members in pathways.items():
        idxs = sorted({gene_idx[m] for m in members if m in gene_idx})
        arr_idx = np.array(idxs, dtype=int)
        pathway_indices[pid] = arr_idx
        mask = np.zeros(n_genes, dtype=bool)
        if arr_idx.size > 0:
            mask[arr_idx] = True
            multiplicity[arr_idx] += 1
        pathway_masks[pid] = mask

    # Condition Z on exact multiplicity m_g and log(1 + m_g)
    m_float = multiplicity.astype(float)
    if np.std(m_float) > 1e-12:
        X_cov = np.column_stack([np.ones(n_genes), m_float, np.log1p(m_float)])
        beta_cov, *_ = np.linalg.lstsq(X_cov, z, rcond=None)
        z_resid = z - X_cov @ beta_cov
    else:
        z_resid = z - float(np.mean(z))
    z_resid_sum = float(np.sum(z_resid))

    # Build exact-multiplicity strata and audit frozen/singleton strata (MAG-603)
    bins = [np.where(multiplicity == m_val)[0] for m_val in np.unique(multiplicity)]
    n_strata = len(bins)
    n_singleton = sum(1 for b in bins if b.size == 1)
    n_frozen = n_singleton
    n_exchangeable = n_genes - n_frozen
    req_sweeps = min_coordinate_sweeps(n_genes)

    # Precompute observed statistics for eligible pathways
    sorted_pids = sorted(pathways.keys())
    eligible_pids: list[str] = []
    obs_stats: dict[str, float] = {}
    for pid in sorted_pids:
        p_size = int(pathway_indices[pid].size)
        if 2 <= p_size < n_genes - 1:
            eligible_pids.append(pid)
            in_sum = float(np.sum(z_resid[pathway_indices[pid]]))
            in_mean = in_sum / p_size
            out_mean = (z_resid_sum - in_sum) / (n_genes - p_size)
            obs_stats[pid] = in_mean - out_mean

    # MAG-014: Streaming permutation loop — O(n_genes) memory instead of O(n_perm * n_genes)
    exceedances: dict[str, int] = {pid: 0 for pid in eligible_pids}
    null_sum: dict[str, float] = {pid: 0.0 for pid in eligible_pids}
    null_sum_sq: dict[str, float] = {pid: 0.0 for pid in eligible_pids}
    distinct_vals: dict[str, set[float]] = {pid: set() for pid in eligible_pids}

    rng = np.random.default_rng(seed)
    for _ in range(n_permutations):
        perm = _direct_stratified_permutation(rng, bins, n_genes)
        z_p = z_resid[perm]
        for pid in eligible_pids:
            idxs = pathway_indices[pid]
            p_size = idxs.size
            in_sum = float(np.sum(z_p[idxs]))
            stat_p = (in_sum / p_size) - ((z_resid_sum - in_sum) / (n_genes - p_size))
            if stat_p >= obs_stats[pid] - 1e-15:
                exceedances[pid] += 1
            null_sum[pid] += stat_p
            null_sum_sq[pid] += stat_p * stat_p
            if len(distinct_vals[pid]) < 100:
                distinct_vals[pid].add(round(stat_p, 10))

    p_min = 1.0 / float(n_permutations + 1)
    contracts: list[OverlapNullContract] = []
    naive_sig = 0
    aware_sig = 0
    naive_only: list[str] = []
    aware_only: list[str] = []
    concordant_sup: list[str] = []

    for pid in sorted_pids:
        mask = pathway_masks[pid]
        p_size = int(pathway_indices[pid].size)
        if p_size < 2 or p_size >= n_genes - 1:
            contracts.append(
                OverlapNullContract(
                    pathway_id=pid,
                    pathway_size=p_size,
                    mean_gene_multiplicity=float(np.mean(multiplicity[mask])) if p_size > 0 else 0.0,
                    max_gene_multiplicity=int(np.max(multiplicity[mask])) if p_size > 0 else 0,
                    n_sweeps=req_sweeps,
                    min_theoretical_sweeps=req_sweeps,
                    naive_p=PValue.missing(MissingReason.UNDERPOWERED, sample_count=p_size),
                    overlap_aware_p=PValue.missing(MissingReason.UNDERPOWERED, sample_count=p_size),
                    hub_driven_flag=False,
                    disagreement_category="UNIDENTIFIABLE",
                    n_permutations=n_permutations,
                    minimum_attainable_p=p_min,
                )
            )
            continue

        naive_pv = _naive_competitive_p(z, mask)
        exc = exceedances[pid]
        mean_n = null_sum[pid] / float(n_permutations)
        var_n = max(0.0, (null_sum_sq[pid] / float(n_permutations)) - mean_n * mean_n)
        n_dist = len(distinct_vals[pid])

        # MAG-603: NullSupportCertificate
        if n_exchangeable == 0 or n_dist <= 1 or var_n <= 1e-15:
            null_status = "DEGENERATE_NULL"
            aware_pv = PValue.missing(
                MissingReason.INSUFFICIENT_NULL_SUPPORT,
                detail="degenerate_or_frozen_strata",
                sample_count=n_exchangeable,
            )
            ci_lo = Lifted.missing(MissingReason.INSUFFICIENT_NULL_SUPPORT)
            ci_hi = Lifted.missing(MissingReason.INSUFFICIENT_NULL_SUPPORT)
            res_limited = True
        else:
            null_status = "PARTIALLY_FROZEN_NULL" if n_frozen > 0 else "VALID_EXCHANGEABLE_NULL"
            p_aware_f = float((1 + exc) / (n_permutations + 1))
            aware_pv = PValue.from_float(p_aware_f)
            lo_f, hi_f = _wilson_ci(1 + exc, n_permutations + 1)
            ci_lo = Lifted.observed(lo_f)
            ci_hi = Lifted.observed(hi_f)
            res_limited = exc == 0

        ns_cert = NullSupportCertificate(
            n_genes=n_genes,
            n_exchangeable_genes=n_exchangeable,
            n_frozen_genes=n_frozen,
            n_multiplicity_strata=n_strata,
            n_singleton_strata=n_singleton,
            n_distinct_null_statistics=n_dist,
            null_variance=Lifted.observed(var_n),
            minimum_attainable_p=p_min,
            n_exceedances=exc,
            status=null_status,
        )

        is_naive = (not naive_pv.is_missing) and (naive_pv.value <= alpha)
        is_aware = (not aware_pv.is_missing) and (aware_pv.value <= alpha)
        if is_naive:
            naive_sig += 1
        if is_aware:
            aware_sig += 1

        if naive_pv.is_missing or aware_pv.is_missing:
            cat = "UNIDENTIFIABLE"
            hub_flag = False
        elif is_naive and is_aware:
            cat = "CONCORDANT_SUPPORT"
            concordant_sup.append(pid)
            hub_flag = False
        elif is_naive and not is_aware:
            cat = "NAIVE_ONLY"
            naive_only.append(pid)
            hub_flag = True
        elif not is_naive and is_aware:
            cat = "OVERLAP_AWARE_ONLY"
            aware_only.append(pid)
            hub_flag = False
        else:
            cat = "CONCORDANT_NONREJECTION"
            hub_flag = False

        contracts.append(
            OverlapNullContract(
                pathway_id=pid,
                pathway_size=p_size,
                mean_gene_multiplicity=float(np.mean(multiplicity[mask])),
                max_gene_multiplicity=int(np.max(multiplicity[mask])),
                n_sweeps=req_sweeps,
                min_theoretical_sweeps=req_sweeps,
                naive_p=naive_pv,
                overlap_aware_p=aware_pv,
                hub_driven_flag=hub_flag,
                disagreement_category=cat,
                n_permutations=n_permutations,
                n_exceedances=exc,
                minimum_attainable_p=p_min,
                resolution_limited=res_limited,
                monte_carlo_ci_lower=ci_lo,
                monte_carlo_ci_upper=ci_hi,
                null_support=ns_cert,
            )
        )

    n_valid = sum(1 for c in contracts if not c.naive_p.is_missing and not c.overlap_aware_p.is_missing)
    disagreement = float(len(naive_only) / n_valid) if n_valid > 0 else 0.0

    return NullModelDisagreementReport(
        n_pathways=len(contracts),
        alpha=alpha,
        naive_significant=naive_sig,
        overlap_aware_significant=aware_sig,
        hub_driven_false_positives=tuple(naive_only),
        disagreement_rate=disagreement,
        pathway_contracts=tuple(contracts),
        naive_only_pathways=tuple(naive_only),
        overlap_aware_only_pathways=tuple(aware_only),
        concordant_support_pathways=tuple(concordant_sup),
    )
