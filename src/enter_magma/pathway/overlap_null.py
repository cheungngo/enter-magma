"""Stage 4: Overlap-Aware Null Calibration (Psy03-C prop:repetition + 238-08).

Models gene membership multiplicity m_g (how many pathways contain gene g) and
pathway size |P| directly in the null distribution via:
1. Exact multiplicity-conditioned regression (controlling for linear m_g and
   log(1 + m_g) so repeated hub genes do not inflate overlapping pathways).
2. Exact-multiplicity-matched coordinate-sweep permutations with burn-in
   calibrated to Theta(log N) sweeps (238-08), keeping repeated static hub
   genes locked in their own multiplicity stratum (Psy03-C prop:repetition).

Emits a ``NullModelDisagreementReport`` comparing naive MAGMA competitive
regression vs. overlap-aware null and flagging hub-gene-driven false positives.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np
from scipy import stats

from enter_magma._compat import MissingReason, PValue
from enter_magma.contracts.schemas import NullModelDisagreementReport, OverlapNullContract


def min_coordinate_sweeps(n_genes: int, factor: float = 2.0) -> int:
    """Provable Theta(log N) mixing sweep count for coordinate-sweep permutations (238-08)."""
    if n_genes <= 1:
        return 1
    return max(2, int(math.ceil(factor * math.log(float(n_genes)))))


def _naive_competitive_p(z: np.ndarray, in_set: np.ndarray) -> float:
    """Standard one-sided competitive linear regression t-test (naive MAGMA baseline)."""
    n_in = int(np.sum(in_set))
    n_out = int(z.size - n_in)
    if n_in < 2 or n_out < 2:
        return float("nan")
    z_in = z[in_set]
    z_out = z[~in_set]
    diff = float(np.mean(z_in) - np.mean(z_out))
    s2 = (
        float(np.sum((z_in - np.mean(z_in)) ** 2))
        + float(np.sum((z_out - np.mean(z_out)) ** 2))
    ) / float(z.size - 2)
    if s2 <= 1e-15:
        return 1.0 if diff <= 0.0 else 0.0
    se = math.sqrt(s2 * (1.0 / n_in + 1.0 / n_out))
    t_stat = diff / se
    return float(stats.t.sf(t_stat, df=z.size - 2))


def _coordinate_sweep_permutation(
    rng: np.random.Generator,
    bins: list[np.ndarray],
    n_sweeps: int,
) -> np.ndarray:
    """Perform Theta(log N) coordinate sweeps permuting gene indices within exact multiplicity strata."""
    total = sum(b.size for b in bins)
    perm = np.arange(total, dtype=int)
    for b in bins:
        if b.size <= 1:
            continue
        cur = b.copy()
        for _ in range(n_sweeps):
            for i in range(cur.size):
                j = int(rng.integers(0, cur.size))
                cur[i], cur[j] = cur[j], cur[i]
        perm[b] = cur
    return perm


def overlap_aware_pathway_test(
    gene_z_scores: Mapping[str, float],
    pathways: Mapping[str, Sequence[str]],
    *,
    alpha: float = 0.05,
    n_permutations: int = 200,
    seed: int = 42,
) -> NullModelDisagreementReport:
    """Compare naive MAGMA competitive regression against an overlap-aware hub-conditioned null."""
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

    # Exact gene membership multiplicity m_g across the pathway collection (Psy03-C)
    multiplicity = np.zeros(n_genes, dtype=int)
    pathway_masks: dict[str, np.ndarray] = {}
    for pid, members in pathways.items():
        mask = np.zeros(n_genes, dtype=bool)
        for m in members:
            if m in gene_idx:
                mask[gene_idx[m]] = True
        pathway_masks[pid] = mask
        multiplicity[mask] += 1

    # Condition Z on exact multiplicity m_g and log(1 + m_g) to discount repeated hub leverage
    m_float = multiplicity.astype(float)
    if np.std(m_float) > 1e-12:
        X_cov = np.column_stack([np.ones(n_genes), m_float, np.log1p(m_float)])
        beta_cov, *_ = np.linalg.lstsq(X_cov, z, rcond=None)
        z_resid = z - X_cov @ beta_cov
    else:
        z_resid = z - float(np.mean(z))

    # Build exact-multiplicity strata so repeated static hub genes remain fixed in their own stratum
    bins = [np.where(multiplicity == m_val)[0] for m_val in np.unique(multiplicity)]
    req_sweeps = min_coordinate_sweeps(n_genes)

    rng = np.random.default_rng(seed)
    perm_z_matrix = np.empty((n_permutations, n_genes), dtype=float)
    for b_idx in range(n_permutations):
        perm = _coordinate_sweep_permutation(rng, bins, req_sweeps)
        perm_z_matrix[b_idx] = z_resid[perm]

    contracts: list[OverlapNullContract] = []
    naive_sig = 0
    aware_sig = 0
    hub_fps: list[str] = []

    for pid in sorted(pathways.keys()):
        mask = pathway_masks[pid]
        p_size = int(np.sum(mask))
        if p_size < 2 or p_size >= n_genes - 1:
            contracts.append(
                OverlapNullContract(
                    pathway_id=pid,
                    pathway_size=p_size,
                    mean_gene_multiplicity=float(np.mean(multiplicity[mask])) if p_size > 0 else 0.0,
                    max_gene_multiplicity=int(np.max(multiplicity[mask])) if p_size > 0 else 0,
                    n_sweeps=req_sweeps,
                    min_theoretical_sweeps=req_sweeps,
                    naive_p=PValue.missing(MissingReason.UNDERPOWERED, pathway_size=p_size),
                    overlap_aware_p=PValue.missing(MissingReason.UNDERPOWERED, pathway_size=p_size),
                    hub_driven_flag=False,
                )
            )
            continue

        p_naive_f = _naive_competitive_p(z, mask)
        obs_stat = float(np.mean(z_resid[mask]) - np.mean(z_resid[~mask]))
        perm_in = np.mean(perm_z_matrix[:, mask], axis=1)
        perm_out = np.mean(perm_z_matrix[:, ~mask], axis=1)
        null_stats = perm_in - perm_out
        p_aware_f = float((1 + int(np.sum(null_stats >= obs_stat))) / (n_permutations + 1))

        is_naive = math.isfinite(p_naive_f) and p_naive_f <= alpha
        is_aware = p_aware_f <= alpha
        if is_naive:
            naive_sig += 1
        if is_aware:
            aware_sig += 1
        hub_flag = bool(is_naive and not is_aware)
        if hub_flag:
            hub_fps.append(pid)

        contracts.append(
            OverlapNullContract(
                pathway_id=pid,
                pathway_size=p_size,
                mean_gene_multiplicity=float(np.mean(multiplicity[mask])),
                max_gene_multiplicity=int(np.max(multiplicity[mask])),
                n_sweeps=req_sweeps,
                min_theoretical_sweeps=req_sweeps,
                naive_p=PValue.from_float(p_naive_f),
                overlap_aware_p=PValue.from_float(p_aware_f),
                hub_driven_flag=hub_flag,
            )
        )

    n_valid = sum(1 for c in contracts if not c.naive_p.is_missing)
    disagreement = float(len(hub_fps) / n_valid) if n_valid > 0 else 0.0

    return NullModelDisagreementReport(
        n_pathways=len(contracts),
        alpha=alpha,
        naive_significant=naive_sig,
        overlap_aware_significant=aware_sig,
        hub_driven_false_positives=tuple(hub_fps),
        disagreement_rate=disagreement,
        pathway_contracts=tuple(contracts),
    )
