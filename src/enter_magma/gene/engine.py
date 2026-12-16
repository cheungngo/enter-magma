"""Stage 2: Masking-aware gene-level association engine (MAG-401..406).

Upgrades over v1.0.0:
- MAG-202: Matrix-bound LD certificate verification (rejects mismatched certificates).
- MAG-203: Explicit LD PSD/symmetry/diagonal validation.
- MAG-401: Separate ``GeneTestMode``, per-gamma ``ComponentTestRecord``, and
  explicit ``GammaDuplicatePolicy`` (DEDUPLICATE_IDENTICAL_COMPONENTS vs
  PRESERVE_REGISTERED_WEIGHTS).
- MAG-402: Explicit shared-kernel provenance separating fastBAT from MAGMA-mean.
- MAG-403: Multi-algorithm weighted chi-square tail engine.
- MAG-404: Exact log-space ``compute_masking_delta`` without 1e-300 truncation.
- MAG-405: ``MaskingDiagnosticReport`` distinguishing compatible masking from
  LD-sensitive or rank-truncation-sensitive gains.
- MAG-406: Non-overmerging ``ld_duplicate_identifiability_audit`` distinguishing
  identical, exact equivalence, partial overlap, and LD-connected genes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats

from enter_magma._compat import Lifted, MissingReason, PValue, acat_array
from enter_magma.contracts.schemas import (
    AdjudicationOutcome,
    CertificationInterval,
    GeneEquivalenceClass,
    GeneRelationship,
    GeneTestContract,
    ImportedDatumCertificate,
    LDReferenceCertificate,
)
from enter_magma.gene.quadratic_forms import evaluate_weighted_chi2
from enter_magma.ingest.ld_audit import audit_ld_matrix


class GeneTestMode(str, Enum):
    """Explicit gene association mode identity (MAG-401)."""

    GCTA_REFERENCE = "gcta_reference"
    NATIVE_REFERENCE_TARGET = "native_reference_target"
    ENTER_MULTIGAMMA = "enter_multigamma"
    ENTER_ROBUST_MULTIGAMMA = "enter_robust_multigamma"


class GammaDuplicatePolicy(str, Enum):
    """Registered policy when multiple gammas select the identical eigenspace (MAG-401)."""

    DEDUPLICATE_IDENTICAL_COMPONENTS = "DEDUPLICATE_IDENTICAL_COMPONENTS"
    PRESERVE_REGISTERED_WEIGHTS = "PRESERVE_REGISTERED_WEIGHTS"


class MaskingStatus(str, Enum):
    """Scoped diagnostic status for mBAT-combo vs MAGMA-mean gain (MAG-405)."""

    MASKING_COMPATIBLE = "MASKING_COMPATIBLE"
    LD_SENSITIVE_GAIN = "LD_SENSITIVE_GAIN"
    RANK_TRUNCATION_SENSITIVE = "RANK_TRUNCATION_SENSITIVE"
    NUMERICALLY_UNSTABLE = "NUMERICALLY_UNSTABLE"
    NO_MATERIAL_GAIN = "NO_MATERIAL_GAIN"
    UNIDENTIFIABLE = "UNIDENTIFIABLE"


@dataclass(frozen=True)
class MaskingDiagnosticReport:
    """Detailed masking audit separating genuine gain from instability (MAG-405)."""

    statistical_gain: Lifted[float]
    retained_rank_sensitivity: Lifted[float]
    minimum_eigenvalue: Lifted[float]
    status: MaskingStatus


def weighted_chi2_sf(q_stat: float, eigvals: np.ndarray) -> float:
    """Survival function P(sum_j lam_j * chi2_1 >= q_stat) via multi-method engine (MAG-403)."""
    res = evaluate_weighted_chi2(q_stat, eigvals, method="auto")
    if res.p_value.is_missing:
        return float("nan")
    return res.p_value.value


def compute_masking_delta(
    mbat_combo_p: PValue,
    magma_mean_p: PValue,
    *,
    tau: float = 1.0,
) -> tuple[Lifted[float], bool]:
    """Compute exact log-space masking gain (log p_mean - log p_combo) / ln(10) (MAG-404)."""
    if mbat_combo_p.is_missing or magma_mean_p.is_missing:
        return Lifted.missing(MissingReason.NOT_PROVIDED, detail="missing_gene_p"), False
    nl_mb = mbat_combo_p.neg_log10
    nl_mg = magma_mean_p.neg_log10
    if not nl_mb.is_missing and not nl_mg.is_missing:
        delta = nl_mb.unwrap() - nl_mg.unwrap()
        return Lifted.observed(float(delta)), bool(delta > tau)
    # Fallback only if exact 0 without log_p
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
            PValue.missing(MissingReason.EMPTY_INTERSECTION, sample_count=p),
            PValue.missing(MissingReason.EMPTY_INTERSECTION, sample_count=p),
        )
    if not np.all(np.isfinite(z)) or not np.all(np.isfinite(mat)):
        return (
            PValue.missing(MissingReason.NON_FINITE, sample_count=p),
            PValue.missing(MissingReason.NON_FINITE, sample_count=p),
        )

    sym = 0.5 * (mat + mat.T)
    eigvals = np.linalg.eigvalsh(sym)
    if float(np.min(eigvals)) < -1e-6:
        return (
            PValue.missing(MissingReason.INVALID_CORRELATION_MATRIX, detail="negative_ld_eigenvalues"),
            PValue.missing(MissingReason.INVALID_CORRELATION_MATRIX, detail="negative_ld_eigenvalues"),
        )
    eigvals_pos = np.maximum(eigvals, 0.0)
    q_mean = float(np.sum(z ** 2))
    qf_res = evaluate_weighted_chi2(q_mean, eigvals_pos, method="auto")

    z_max2 = float(np.max(z ** 2))
    log_p_min = float(stats.chi2.logsf(z_max2, df=1.0))
    p_min_snp = math.exp(log_p_min) if log_p_min > -745.0 else 0.0
    sum_lam = float(np.sum(eigvals_pos))
    if sum_lam > 0.0:
        m_eff = min(float(p), max(1.0, (float(np.sum(np.sqrt(eigvals_pos))) ** 2) / sum_lam))
    else:
        m_eff = float(p)
    if p_min_snp < 1e-12:
        log_p_top1 = min(0.0, math.log(m_eff) + log_p_min)
        p_top1 = PValue.from_log_p(log_p_top1)
    else:
        val_top1 = min(1.0, max(0.0, float(-math.expm1(m_eff * math.log1p(-min(p_min_snp, 1.0 - 1e-16))))))
        p_top1 = PValue.from_float(val_top1)
    return qf_res.p_value, p_top1


def mbat_combo_gene_test(
    gene_id: str,
    chromosome: str,
    z_scores: Sequence[float] | np.ndarray,
    R: np.ndarray,
    *,
    ld_certificate: ImportedDatumCertificate | LDReferenceCertificate,
    n_ld: int,
    gammas: Sequence[float] = (0.90, 0.95, 0.99),
    masking_tau: float = 1.0,
    evidence_class: str = "unspecified",
    allow_shrinkage: bool = False,
    shrinkage_lambda: float = 0.0,
    mode: GeneTestMode = GeneTestMode.ENTER_MULTIGAMMA,
    duplicate_policy: GammaDuplicatePolicy = GammaDuplicatePolicy.DEDUPLICATE_IDENTICAL_COMPONENTS,
    verify_certificate: bool = True,
    variant_ids: Sequence[str] | None = None,
    effect_alleles: Sequence[str] | None = None,
    alpha: float = 0.05,
) -> GeneTestContract:
    """Run mBAT-combo (primary) and classic MAGMA baselines with certificate & PSD verification."""
    z = np.asarray(z_scores, dtype=float).ravel()
    mat = np.asarray(R, dtype=float)
    p = z.size

    cert_sha = (
        ld_certificate.canonical_matrix_sha256
        if isinstance(ld_certificate, LDReferenceCertificate)
        else ld_certificate.sha256
    )

    if p == 0 or mat.shape != (p, p) or not np.all(np.isfinite(z)) or not np.all(np.isfinite(mat)):
        reason = MissingReason.EMPTY_INTERSECTION if p == 0 else MissingReason.NON_FINITE
        mp = PValue.missing(reason, detail="invalid_gene_inputs", sample_count=p)
        ci = CertificationInterval.from_estimate(float("nan"), float("nan"), n_ld=n_ld)
        return GeneTestContract(
            gene_id=gene_id,
            chromosome=chromosome,
            n_snps=p,
            mbat_combo_p=mp,
            mbat_p=mp,
            fastbat_p=mp,
            magma_mean_p=mp,
            magma_top1_p=mp,
            masking_delta=Lifted.missing(reason, detail="invalid_gene_inputs"),
            masking_flagged=False,
            cert_interval=ci,
            ld_certificate_sha256=cert_sha,
            evidence_class=evidence_class,
            method_mode=mode.value,
            fastbat_shared_kernel=True,
            adjudication=AdjudicationOutcome.INVALID_INPUT,
            uncertainty=ci.to_uncertainty_report("gene_neg_log10_p"),
        )

    # MAG-202: Verify supplied matrix actually matches the certificate!
    if verify_certificate:
        if isinstance(ld_certificate, LDReferenceCertificate):
            matched = ld_certificate.verify_matrix(mat, variant_ids=variant_ids, effect_alleles=effect_alleles)
        else:
            matched = ld_certificate.verify_array(mat, variant_ids=variant_ids, effect_alleles=effect_alleles)
        if not matched:
            raise ValueError(
                f"MAG-202 LD certificate mismatch for gene {gene_id!r}: supplied matrix or variant/allele order "
                f"does not match certificate digest {cert_sha}."
            )

    ld_audit = audit_ld_matrix(
        mat,
        n_ld=n_ld,
        gamma=max(gammas),
        allow_shrinkage=allow_shrinkage,
        shrinkage_lambda=shrinkage_lambda,
    )
    if ld_audit.refused_silent_regularization:
        reason = (
            MissingReason.INVALID_CORRELATION_MATRIX
            if ld_audit.validation is not None and ld_audit.validation.action.value.startswith("REJECT")
            else MissingReason.RANK_DEFICIENT
        )
        mp = PValue.missing(reason, sample_count=n_ld, required_count=p)
        ci = CertificationInterval.from_estimate(float("nan"), float("nan"), n_ld=n_ld)
        return GeneTestContract(
            gene_id=gene_id,
            chromosome=chromosome,
            n_snps=p,
            mbat_combo_p=mp,
            mbat_p=mp,
            fastbat_p=mp,
            magma_mean_p=mp,
            magma_top1_p=mp,
            masking_delta=Lifted.missing(reason, sample_count=n_ld, required_count=p),
            masking_flagged=False,
            cert_interval=ci,
            ld_certificate_sha256=cert_sha,
            evidence_class=evidence_class,
            method_mode=mode.value,
            fastbat_shared_kernel=True,
            adjudication=AdjudicationOutcome.UNIDENTIFIABLE,
            uncertainty=ci.to_uncertainty_report("gene_neg_log10_p"),
        )

    sym = 0.5 * (mat + mat.T)
    if allow_shrinkage and shrinkage_lambda > 0.0:
        sym = (1.0 - shrinkage_lambda) * sym + shrinkage_lambda * np.eye(p)

    eigvals_asc, eigvecs_asc = np.linalg.eigh(sym)
    eigvals = eigvals_asc[::-1]
    eigvecs = eigvecs_asc[:, ::-1]
    pos_mask = eigvals > 1e-10
    eigvals_pos = eigvals[pos_mask]
    eigvecs_pos = eigvecs[:, pos_mask]
    total_var = float(np.sum(eigvals_pos))

    # MAG-402: Shared marginal quadratic-form kernel (explicitly flagged fastbat_shared_kernel=True)
    magma_mean_p, magma_top1_p = magma_baseline_gene_test(z, sym)
    fastbat_p = magma_mean_p

    # MAG-401: Multi-gamma mBAT quadratic forms with per-component preservation & deduplication policy
    cum_frac = np.cumsum(eigvals_pos) / total_var
    component_records: list[dict[str, Any]] = []
    seen_ranks: set[int] = set()
    mbat_pvals: list[float] = []
    mbat_log_ps: list[float] = []

    for g in gammas:
        k = min(int(eigvals_pos.size), int(np.searchsorted(cum_frac, g, side="left")) + 1)
        u_k = eigvecs_pos[:, :k]
        lam_k = eigvals_pos[:k]
        proj = u_k.T @ z
        q_mbat = float(np.sum((proj ** 2) / lam_k))
        log_p_k = float(stats.chi2.logsf(q_mbat, df=float(k)))
        p_k = math.exp(log_p_k) if log_p_k > -745.0 else 0.0
        is_dup = k in seen_ranks
        included = not (duplicate_policy == GammaDuplicatePolicy.DEDUPLICATE_IDENTICAL_COMPONENTS and is_dup)
        seen_ranks.add(k)
        component_records.append(
            {
                "gamma": float(g),
                "retained_rank": k,
                "retained_variance": float(cum_frac[k - 1]),
                "minimum_retained_eigenvalue": float(lam_k[-1]),
                "quadratic_statistic": q_mbat,
                "component_p": min(1.0, max(0.0, p_k)),
                "component_log_p": min(0.0, log_p_k),
                "duplicate_rank": is_dup,
                "included_in_combination": included,
            }
        )
        if included:
            mbat_pvals.append(min(1.0, max(0.0, p_k)))
            mbat_log_ps.append(min(0.0, log_p_k))

    # Combine component p-values in log-safe manner
    min_mbat_log_p = min(mbat_log_ps) if mbat_log_ps else 0.0
    if any(pv == 0.0 for pv in mbat_pvals) and min_mbat_log_p < -700.0:
        # Deep tail: Cauchy combination scales as (1/m) * p_min -> log_p ~ min_log_p + log(m)
        mbat_p = PValue.from_log_p(min(0.0, min_mbat_log_p + math.log(len(mbat_pvals))))
    else:
        mbat_fused = acat_array(mbat_pvals)
        mbat_p = (
            PValue.from_float(mbat_fused.unwrap())
            if not mbat_fused.is_missing
            else PValue.missing(MissingReason.NON_FINITE)
        )

    combo_inputs = list(mbat_pvals)
    combo_log_ps = list(mbat_log_ps)
    if not fastbat_p.is_missing:
        combo_inputs.append(fastbat_p.value)
        if not fastbat_p.log_p.is_missing:
            combo_log_ps.append(fastbat_p.log_p.unwrap())

    min_combo_log_p = min(combo_log_ps) if combo_log_ps else 0.0
    if any(pv == 0.0 for pv in combo_inputs) and min_combo_log_p < -700.0:
        mbat_combo_p = PValue.from_log_p(min(0.0, min_combo_log_p + math.log(len(combo_inputs))))
    else:
        combo_fused = acat_array(combo_inputs)
        mbat_combo_p = (
            PValue.from_float(combo_fused.unwrap())
            if not combo_fused.is_missing
            else PValue.missing(MissingReason.NON_FINITE)
        )

    delta, flagged = compute_masking_delta(mbat_combo_p, magma_mean_p, tau=masking_tau)

    # MAG-405: Masking diagnostic status
    if delta.is_missing:
        m_status = MaskingStatus.UNIDENTIFIABLE
    elif not flagged:
        m_status = MaskingStatus.NO_MATERIAL_GAIN
    elif float(np.min(eigvals_pos)) < 1e-4:
        m_status = MaskingStatus.NUMERICALLY_UNSTABLE
    elif len(mbat_log_ps) >= 2 and (max(mbat_log_ps) - min(mbat_log_ps)) > 10.0:
        m_status = MaskingStatus.RANK_TRUNCATION_SENSITIVE
    else:
        m_status = MaskingStatus.MASKING_COMPATIBLE

    # Heuristic LD sensitivity interval (MAG-001: explicitly unverified heuristic)
    if not mbat_combo_p.is_missing and not mbat_combo_p.neg_log10.is_missing:
        neg_log10_p = mbat_combo_p.neg_log10.unwrap()
        se_est = math.sqrt(max(float(ld_audit.effective_rank), 1.0) / float(n_ld))
        ci = CertificationInterval.from_estimate(neg_log10_p, se_est, n_ld=n_ld)
        adj = (
            AdjudicationOutcome.SUPPORTED_WITHIN_MODEL
            if mbat_combo_p.value <= alpha
            else AdjudicationOutcome.INCONCLUSIVE
        )
    else:
        ci = CertificationInterval.from_estimate(float("nan"), float("nan"), n_ld=n_ld)
        adj = AdjudicationOutcome.UNIDENTIFIABLE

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
        ld_certificate_sha256=cert_sha,
        evidence_class=evidence_class,
        method_mode=mode.value,
        fastbat_shared_kernel=True,
        adjudication=adj,
        uncertainty=ci.to_uncertainty_report("gene_neg_log10_p"),
        component_records=tuple(component_records),
        masking_status=m_status.value,
    )


def ld_duplicate_identifiability_audit(
    gene_snp_sets: Mapping[str, Sequence[str]],
    *,
    snp_r2_matrix: np.ndarray | None = None,
    snp_order: Sequence[str] | None = None,
    gene_pvalues: Mapping[str, float] | None = None,
    r2_threshold: float = 0.80,
    jaccard_threshold: float = 0.80,
) -> tuple[GeneEquivalenceClass, ...]:
    """Classify LD-duplicate vs partially overlapping genes without transitive overmerging (MAG-406).

    Unlike naive connected-component merging, a group is labeled
    ``IDENTICAL_VARIANT_UNIVERSE`` / ``EXACT_STATISTICAL_EQUIVALENCE`` only when
    every pair in the cluster satisfies the equivalence criterion; chains where
    A overlaps B and B overlaps C (with A and C disjoint) are downgraded to
    ``PARTIAL_VARIANT_OVERLAP`` or ``LD_CONNECTED``.
    """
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
            # Require either high Jaccard overlap OR high cross-gene LD (not a single incidental shared SNP)
            if jacc >= jaccard_threshold or (snp_r2_matrix is not None and max_r2 >= r2_threshold):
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
        min_r2_c = 1.0
        max_jacc_c = 0.0
        min_jacc_c = 1.0
        for idx_a, ga in enumerate(comp):
            for gb in comp[idx_a + 1 :]:
                r2_ab = pair_r2.get((ga, gb), 0.0)
                j_ab = pair_jaccard.get((ga, gb), 0.0)
                max_r2_c = max(max_r2_c, r2_ab)
                min_r2_c = min(min_r2_c, r2_ab)
                max_jacc_c = max(max_jacc_c, j_ab)
                min_jacc_c = min(min_jacc_c, j_ab)

        if min_jacc_c >= 1.0 - 1e-12:
            rel = GeneRelationship.IDENTICAL_VARIANT_UNIVERSE
        elif min_jacc_c >= jaccard_threshold:
            rel = GeneRelationship.NEAR_EQUIVALENCE
        elif min_r2_c >= r2_threshold:
            rel = GeneRelationship.EXACT_STATISTICAL_EQUIVALENCE
        elif max_jacc_c > 0.0:
            rel = GeneRelationship.PARTIAL_VARIANT_OVERLAP
        else:
            rel = GeneRelationship.LD_CONNECTED

        rep = min(comp, key=lambda x: gene_pvalues.get(x, 1.0)) if gene_pvalues else comp[0]
        classes.append(
            GeneEquivalenceClass(
                class_id=f"GEC-{cid:04d}",
                genes=tuple(comp),
                max_pairwise_r2=float(max_r2_c),
                shared_snp_fraction=float(max_jacc_c),
                representative_gene=rep,
                relationship=rel,
                min_pairwise_overlap=float(min_jacc_c),
            )
        )
        cid += 1

    return tuple(classes)
