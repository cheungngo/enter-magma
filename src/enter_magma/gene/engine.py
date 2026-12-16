"""Stage 2: Masking-aware gene-level association engine.

Implements:
- ``mbat_combo_gene_test``: Multi-gamma eigenvalue-pruned quadratic-form mBAT
  combined with fastBAT marginal sum-of-chi^2 via ``acat_array``.
- ``magma_baseline_gene_test``: Classic MAGMA SNP-wise mean and SNP-wise top-1
  tests on the identical SNPToGeneGraph and LD matrix.
- ``compute_masking_delta``: Haplotype-masking recovery delta index.
- ``ld_duplicate_identifiability_audit`` (Psy03-D prop:duplicates): Clusters
  indistinguishable LD-duplicate genes into ``GeneEquivalenceClass`` objects.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np
from scipy import stats

from enter_magma._compat import Lifted, MissingReason, PValue, acat_array
from enter_magma.contracts.schemas import (
    CertificationInterval,
    GeneEquivalenceClass,
    GeneTestContract,
    ImportedDatumCertificate,
)
from enter_magma.ingest.ld_audit import audit_ld_matrix


def weighted_chi2_sf(q_stat: float, eigvals: np.ndarray) -> float:
    """Survival function P(sum_j lam_j * chi2_1 >= q_stat) via Liu-Tang-Zhang (2009) moment matching."""
    lam = np.asarray(eigvals, dtype=float)
    lam = lam[lam > 1e-12]
    if lam.size == 0 or not math.isfinite(q_stat):
        return float("nan")
    if q_stat <= 0.0:
        return 1.0
    if lam.size == 1:
        return float(stats.chi2.sf(q_stat / lam[0], df=1.0))

    c1 = float(np.sum(lam))
    c2 = float(np.sum(lam ** 2))
    c3 = float(np.sum(lam ** 3))
    c4 = float(np.sum(lam ** 4))

    s1 = c3 / (c2 ** 1.5) if c2 > 0 else 0.0
    s2 = c4 / (c2 ** 2) if c2 > 0 else 0.0
    mu_q = c1
    sigma_q = math.sqrt(2.0 * c2)

    if s1 * s1 > s2:
        a = 1.0 / (s1 - math.sqrt(max(s1 * s1 - s2, 0.0)))
        delta = s1 * (a ** 3) - a * a
        l_df = a * a - 2.0 * delta
    else:
        a = 1.0 / s1 if s1 > 1e-12 else 1.0
        delta = 0.0
        l_df = (c2 ** 3) / (c3 ** 2) if c3 > 1e-12 else float(lam.size)

    l_df = max(l_df, 1e-6)
    delta = max(delta, 0.0)
    mu_x = l_df + delta
    sigma_x = math.sqrt(2.0 * (l_df + 2.0 * delta))
    t_star = (q_stat - mu_q) / sigma_q
    q_norm = t_star * sigma_x + mu_x
    if q_norm <= 0.0:
        return 1.0

    if delta <= 1e-12:
        p = float(stats.chi2.sf(q_norm, df=l_df))
    else:
        p = float(stats.ncx2.sf(q_norm, df=l_df, nc=delta))
    return min(1.0, max(0.0, p))


def compute_masking_delta(
    mbat_combo_p: PValue,
    magma_mean_p: PValue,
    *,
    tau: float = 1.0,
) -> tuple[Lifted[float], bool]:
    """Compute -log10(P_mBAT-combo) - (-log10(P_MAGMA-mean)) and flag haplotype masking."""
    if mbat_combo_p.is_missing or magma_mean_p.is_missing:
        return Lifted.missing(MissingReason.NOT_PROVIDED, reason="missing_gene_p"), False
    p_mb = max(mbat_combo_p.value, 1e-300)
    p_mg = max(magma_mean_p.value, 1e-300)
    delta = (-math.log10(p_mb)) - (-math.log10(p_mg))
    return Lifted.observed(float(delta)), bool(delta > tau)


def magma_baseline_gene_test(
    z_scores: Sequence[float] | np.ndarray,
    R: np.ndarray,
) -> tuple[PValue, PValue]:
    """Classic MAGMA SNP-wise mean (weighted chi^2) and SNP-wise top-1 (M_eff Sidak) p-values."""
    z = np.asarray(z_scores, dtype=float).ravel()
    mat = np.asarray(R, dtype=float)
    p = z.size
    if p == 0 or mat.shape != (p, p):
        return (
            PValue.missing(MissingReason.EMPTY_INTERSECTION, n_snps=p),
            PValue.missing(MissingReason.EMPTY_INTERSECTION, n_snps=p),
        )
    if not np.all(np.isfinite(z)) or not np.all(np.isfinite(mat)):
        return (
            PValue.missing(MissingReason.NON_FINITE, n_snps=p),
            PValue.missing(MissingReason.NON_FINITE, n_snps=p),
        )

    sym = 0.5 * (mat + mat.T)
    eigvals = np.maximum(np.linalg.eigvalsh(sym), 0.0)
    q_mean = float(np.sum(z ** 2))
    p_mean = weighted_chi2_sf(q_mean, eigvals)

    # Top-1 SNP test with Galwey / Li-Ji effective number of independent tests M_eff
    z_max2 = float(np.max(z ** 2))
    p_min_snp = float(stats.chi2.sf(z_max2, df=1.0))
    # M_eff = (sum sqrt(lam))^2 / sum(lam) bounded in [1, p]
    sum_lam = float(np.sum(eigvals))
    if sum_lam > 0.0:
        m_eff = min(float(p), max(1.0, (float(np.sum(np.sqrt(eigvals))) ** 2) / sum_lam))
    else:
        m_eff = float(p)
    p_top1 = float(-math.expm1(m_eff * math.log1p(-min(p_min_snp, 1.0 - 1e-16))))
    return PValue.from_float(p_mean), PValue.from_float(min(1.0, max(0.0, p_top1)))


def mbat_combo_gene_test(
    gene_id: str,
    chromosome: str,
    z_scores: Sequence[float] | np.ndarray,
    R: np.ndarray,
    *,
    ld_certificate: ImportedDatumCertificate,
    n_ld: int,
    gammas: Sequence[float] = (0.90, 0.95, 0.99),
    masking_tau: float = 1.0,
    evidence_class: str = "unspecified",
    allow_shrinkage: bool = False,
    shrinkage_lambda: float = 0.0,
) -> GeneTestContract:
    """Run mBAT-combo (primary) and classic MAGMA baselines on the identical LD block.

    Fuses eigenvalue-pruned quadratic-form mBAT statistics across ``gammas`` with
    the marginal fastBAT statistic via ``acat_array`` (Cauchy combination).
    Emits a finite-sample ``CertificationInterval`` (Oai265-B) scaled by ``n_ld``.
    """
    z = np.asarray(z_scores, dtype=float).ravel()
    mat = np.asarray(R, dtype=float)
    p = z.size

    if p == 0 or mat.shape != (p, p) or not np.all(np.isfinite(z)) or not np.all(np.isfinite(mat)):
        reason = MissingReason.EMPTY_INTERSECTION if p == 0 else MissingReason.NON_FINITE
        mp = PValue.missing(reason, gene_id=gene_id, n_snps=p)
        return GeneTestContract(
            gene_id=gene_id,
            chromosome=chromosome,
            n_snps=p,
            mbat_combo_p=mp,
            mbat_p=mp,
            fastbat_p=mp,
            magma_mean_p=mp,
            magma_top1_p=mp,
            masking_delta=Lifted.missing(reason, gene_id=gene_id),
            masking_flagged=False,
            cert_interval=CertificationInterval.from_estimate(float("nan"), float("nan"), n_ld=n_ld),
            ld_certificate_sha256=ld_certificate.sha256,
            evidence_class=evidence_class,
        )

    ld_audit = audit_ld_matrix(
        mat,
        n_ld=n_ld,
        gamma=max(gammas),
        allow_shrinkage=allow_shrinkage,
        shrinkage_lambda=shrinkage_lambda,
    )
    if ld_audit.refused_silent_regularization:
        mp = PValue.missing(MissingReason.RANK_DEFICIENT, n_ld=n_ld, p_g=p)
        return GeneTestContract(
            gene_id=gene_id,
            chromosome=chromosome,
            n_snps=p,
            mbat_combo_p=mp,
            mbat_p=mp,
            fastbat_p=mp,
            magma_mean_p=mp,
            magma_top1_p=mp,
            masking_delta=Lifted.missing(MissingReason.RANK_DEFICIENT, n_ld=n_ld, p_g=p),
            masking_flagged=False,
            cert_interval=CertificationInterval.from_estimate(float("nan"), float("nan"), n_ld=n_ld),
            ld_certificate_sha256=ld_certificate.sha256,
            evidence_class=evidence_class,
        )

    sym = 0.5 * (mat + mat.T)
    if allow_shrinkage and shrinkage_lambda > 0.0:
        sym = (1.0 - shrinkage_lambda) * sym + shrinkage_lambda * np.eye(p)

    # Eigendecomposition sorted descending
    eigvals_asc, eigvecs_asc = np.linalg.eigh(sym)
    eigvals = eigvals_asc[::-1]
    eigvecs = eigvecs_asc[:, ::-1]
    pos_mask = eigvals > 1e-10
    eigvals_pos = eigvals[pos_mask]
    eigvecs_pos = eigvecs[:, pos_mask]
    total_var = float(np.sum(eigvals_pos))

    # fastBAT / MAGMA-mean baseline on identical matrix
    magma_mean_p, magma_top1_p = magma_baseline_gene_test(z, sym)
    fastbat_p = magma_mean_p

    # Multi-gamma mBAT quadratic-form p-values
    cum_frac = np.cumsum(eigvals_pos) / total_var
    mbat_pvals: list[float] = []
    for g in gammas:
        k = int(np.searchsorted(cum_frac, g, side="left")) + 1
        k = min(k, eigvals_pos.size)
        u_k = eigvecs_pos[:, :k]
        lam_k = eigvals_pos[:k]
        proj = u_k.T @ z
        q_mbat = float(np.sum((proj ** 2) / lam_k))
        p_k = float(stats.chi2.sf(q_mbat, df=float(k)))
        mbat_pvals.append(min(1.0, max(0.0, p_k)))

    mbat_fused = acat_array(mbat_pvals)
    mbat_p = PValue.from_float(mbat_fused.unwrap()) if not mbat_fused.is_missing else PValue.missing(MissingReason.NON_FINITE)

    combo_inputs = list(mbat_pvals)
    if not fastbat_p.is_missing:
        combo_inputs.append(fastbat_p.value)
    combo_fused = acat_array(combo_inputs)
    mbat_combo_p = (
        PValue.from_float(combo_fused.unwrap())
        if not combo_fused.is_missing
        else PValue.missing(MissingReason.NON_FINITE)
    )

    delta, flagged = compute_masking_delta(mbat_combo_p, magma_mean_p, tau=masking_tau)

    # Oai265-B finite-sample certification interval on the gene -log10(P) score
    if not mbat_combo_p.is_missing:
        neg_log10_p = -math.log10(max(mbat_combo_p.value, 1e-300))
        # Sampling SE of -log10(P) scaled by effective rank / sqrt(n_ld)
        se_est = math.sqrt(max(float(ld_audit.effective_rank), 1.0) / float(n_ld))
        ci = CertificationInterval.from_estimate(neg_log10_p, se_est, n_ld=n_ld)
    else:
        ci = CertificationInterval.from_estimate(float("nan"), float("nan"), n_ld=n_ld)

    return GeneTestContract(
        gene_id=gene_id,
        chromosome=chromosome,
        n_snps=p,
        mbat_combo_p=mbat_combo_p,
        mbat_p=mbat_p,
        fastbat_p=fastbat_p,
        magma_mean_p=magma_mean_p,
        magma_top1_p=magma_top1_p,
        masking_delta=delta,
        masking_flagged=flagged,
        cert_interval=ci,
        ld_certificate_sha256=ld_certificate.sha256,
        evidence_class=evidence_class,
    )


def ld_duplicate_identifiability_audit(
    gene_snp_sets: Mapping[str, Sequence[str]],
    *,
    snp_r2_matrix: np.ndarray | None = None,
    snp_order: Sequence[str] | None = None,
    gene_pvalues: Mapping[str, float] | None = None,
    r2_threshold: float = 0.80,
) -> tuple[GeneEquivalenceClass, ...]:
    """Cluster indistinguishable LD-duplicate genes into GeneEquivalenceClass objects (Psy03-D)."""
    genes = sorted(gene_snp_sets.keys())
    if not genes:
        return ()

    snp_idx = {s: i for i, s in enumerate(snp_order)} if snp_order is not None else {}
    adj: dict[str, set[str]] = {g: set() for g in genes}
    pair_r2: dict[tuple[str, str], float] = {}
    pair_jaccard: dict[tuple[str, str], float] = {}

    for i, g1 in enumerate(genes):
        s1 = set(gene_snp_sets[g1])
        for g2 in genes[i + 1 :]:
            s2 = set(gene_snp_sets[g2])
            union = s1 | s2
            jacc = len(s1 & s2) / len(union) if union else 0.0
            max_r2 = 1.0 if (s1 & s2) else 0.0
            if snp_r2_matrix is not None and snp_idx:
                idx1 = [snp_idx[s] for s in s1 if s in snp_idx]
                idx2 = [snp_idx[s] for s in s2 if s in snp_idx]
                if idx1 and idx2:
                    sub = snp_r2_matrix[np.ix_(idx1, idx2)]
                    max_r2 = max(max_r2, float(np.max(sub)))
            pair_r2[(g1, g2)] = max_r2
            pair_jaccard[(g1, g2)] = jacc
            if max_r2 >= r2_threshold or jacc >= r2_threshold:
                adj[g1].add(g2)
                adj[g2].add(g1)

    visited: set[str] = set()
    classes: list[GeneEquivalenceClass] = []
    cid = 1
    for g in genes:
        if g in visited:
            continue
        comp: list[str] = []
        stack = [g]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp.append(cur)
            stack.extend(adj[cur] - visited)
        comp.sort()
        if len(comp) == 1:
            continue
        max_r2_c = 0.0
        max_jacc_c = 0.0
        for idx_a, ga in enumerate(comp):
            for gb in comp[idx_a + 1 :]:
                max_r2_c = max(max_r2_c, pair_r2.get((ga, gb), 0.0))
                max_jacc_c = max(max_jacc_c, pair_jaccard.get((ga, gb), 0.0))
        if gene_pvalues:
            rep = min(comp, key=lambda x: gene_pvalues.get(x, 1.0))
        else:
            rep = comp[0]
        classes.append(
            GeneEquivalenceClass(
                class_id=f"GEC-{cid:04d}",
                genes=tuple(comp),
                max_pairwise_r2=float(max_r2_c),
                shared_snp_fraction=float(max_jacc_c),
                representative_gene=rep,
            )
        )
        cid += 1

    return tuple(classes)
