"""Stage 3: ENTER Locus Fusion v1 (FLAMES-inspired), LOCO PoPS, & Effector Abstention (MAG-501..505).

Upgrades over v1.0.0:
- MAG-501: Clearly separates native heuristic ``ENTER_LOCUS_FUSION_V1`` relative
  ranking scores from calibrated posterior probabilities.
- MAG-502: Singleton candidate guard—a 1-gene locus yields ``relative_score=1.0``
  but ``calibrated_probability=Lifted.missing`` and ``EffectorDecision.ABSTAIN``.
- MAG-503: Missing biological annotations remain typed ``UNSCREENED_ANNOTATION``
  rather than silently coerced to 0.0.
- MAG-504: Transitive ``LOCOFoldManifest`` with SHA-256 training-label,
  normalization, and model digests per chromosome fold.
- MAG-505: Effector abstention taxonomy and independent benchmark metrics.
"""

from __future__ import annotations

import hashlib
import math
import warnings
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np

from enter_magma._compat import ExperimentalResult, ExperimentalWarning, Lifted, MissingReason, digest_payload


class LOCOViolationError(RuntimeError):
    """Raised when a convergence model attempts to score chromosome k using chromosome k data."""


class AnnotationStatus(str, Enum):
    """Typed biological annotation state (MAG-503)."""

    OBSERVED_SUPPORT = "OBSERVED_SUPPORT"
    OBSERVED_NO_SUPPORT = "OBSERVED_NO_SUPPORT"
    NOT_SCREENED = "NOT_SCREENED"
    SOURCE_UNAVAILABLE = "SOURCE_UNAVAILABLE"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    UNIDENTIFIABLE = "UNIDENTIFIABLE"


class MissingnessPolicy(str, Enum):
    """Explicit annotation missingness policy (MAG-503)."""

    COMPLETE_CASE = "COMPLETE_CASE"
    AVAILABLE_EVIDENCE = "AVAILABLE_EVIDENCE"
    MISSINGNESS_AWARE_MODEL = "MISSINGNESS_AWARE_MODEL"
    EXPLORATORY_IMPUTATION = "EXPLORATORY_IMPUTATION"


class EffectorDecision(str, Enum):
    """Abstention-capable effector prioritization decision (MAG-505)."""

    PRIORITIZED = "PRIORITIZED"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    MULTIPLE_COMPATIBLE_CANDIDATES = "MULTIPLE_COMPATIBLE_CANDIDATES"
    INSUFFICIENT_ANNOTATION = "INSUFFICIENT_ANNOTATION"
    OUTSIDE_CALIBRATION_DOMAIN = "OUTSIDE_CALIBRATION_DOMAIN"
    ABSTAIN = "ABSTAIN"


class LOCOCutValidator:
    """Enforces strict Psy04-B LOCO cut factorization across chromosomes."""

    @staticmethod
    def assert_disjoint(train_chroms: Sequence[str], eval_chrom: str) -> None:
        if eval_chrom in set(train_chroms):
            raise LOCOViolationError(
                f"Psy04-B LOCO cut violation: target chromosome {eval_chrom!r} is present in training set."
            )


@dataclass(frozen=True)
class LOCOFoldManifest:
    """Transitive per-fold LOCO lineage certificate (MAG-504)."""

    held_out_chromosome: str
    training_chromosomes: tuple[str, ...]
    n_training_genes: int
    training_label_digest: str
    normalization_fit_digest: str
    model_digest: str


@dataclass(frozen=True)
class CandidateUniverseReport:
    """Completeness and eligibility audit for a locus candidate set (MAG-502)."""

    locus_id: str
    n_nominated_candidates: int
    n_excluded_candidates: int
    n_with_missing_annotation: int
    n_eligible_for_scoring: int
    is_singleton: bool
    absolute_calibration_available: bool


@dataclass(frozen=True)
class CredibleSetSignal:
    """Credible set input compatible with enter-coloc 3.1.0 SignalIdentity / susie_rss PIPs."""

    locus_id: str
    chromosome: str
    candidate_genes: tuple[str, ...]
    gene_pip_sum: Mapping[str, float]
    gene_annotations: Mapping[str, Mapping[str, float | None]]
    signal_identity_id: str | None = None


@dataclass(frozen=True)
class PoPSResult:
    """LOCO PoPS gene-level convergence scores, weights, and fold manifests."""

    scores: dict[str, Lifted[float]]
    weights_by_chrom: dict[str, np.ndarray]
    loco_enforced: bool
    fold_manifests: dict[str, LOCOFoldManifest] = field(default_factory=dict)


@dataclass(frozen=True)
class EffectorScore:
    """Effector prioritization score separating relative ranking from calibrated probability (MAG-501..505)."""

    locus_id: str
    chromosome: str
    gene_id: str
    locus_pip_score: float
    pops_loco_z: Lifted[float]
    flames_probability: Lifted[float]  # Relative softmax ranking score (retained for v1.0 compatibility)
    is_nominated_effector: bool
    loco_enforced: bool
    method_id: str = "ENTER_LOCUS_FUSION_V1"
    is_calibrated_probability: bool = False
    calibrated_probability: Lifted[float] = field(
        default_factory=lambda: Lifted.missing(MissingReason.NOT_PROVIDED, detail="uncalibrated_native_fusion")
    )
    decision: EffectorDecision = EffectorDecision.LOW_CONFIDENCE
    missing_annotations: tuple[str, ...] = ()
    candidate_universe: CandidateUniverseReport | None = None


def _fit_ridge(X: np.ndarray, y: np.ndarray, ridge_alpha: float) -> tuple[np.ndarray, str]:
    """Closed-form standardized ridge regression returning ((intercept, coefs), norm_digest)."""
    n, d = X.shape
    x_mean = np.mean(X, axis=0)
    x_std = np.std(X, axis=0)
    x_std = np.where(x_std > 1e-12, x_std, 1.0)
    norm_digest = digest_payload({"x_mean": x_mean.tolist(), "x_std": x_std.tolist()})
    Xs = (X - x_mean) / x_std
    y_mean = float(np.mean(y))
    yc = y - y_mean
    gram = Xs.T @ Xs + ridge_alpha * np.eye(d)
    beta_s = np.linalg.solve(gram, Xs.T @ yc)
    beta = beta_s / x_std
    intercept = y_mean - float(x_mean @ beta)
    return np.concatenate(([intercept], beta)), norm_digest


def compute_pops_loco(
    gene_ids: Sequence[str],
    gene_chroms: Sequence[str],
    gene_z_scores: Sequence[float] | np.ndarray,
    feature_matrix: np.ndarray,
    *,
    ridge_alpha: float = 10.0,
    enforce_loco: bool = True,
    allow_experimental_non_loco: bool = False,
) -> PoPSResult | ExperimentalResult[PoPSResult]:
    """Compute PoPS GWAS-wide convergence scores with strict LOCO and fold lineage digests."""
    X = np.asarray(feature_matrix, dtype=float)
    y = np.asarray(gene_z_scores, dtype=float).ravel()
    n = len(gene_ids)
    if X.ndim != 2 or X.shape[0] != n or y.size != n or len(gene_chroms) != n:
        raise ValueError("Mismatched dimensions across gene_ids, gene_chroms, gene_z_scores, and feature_matrix.")

    if not enforce_loco:
        if not allow_experimental_non_loco:
            raise LOCOViolationError(
                "Non-LOCO PoPS is forbidden by Psy04-B. Set enforce_loco=True or allow_experimental_non_loco=True."
            )
        warnings.warn(
            "Non-LOCO PoPS requested; downgraded to ADR-005 ExperimentalResult.",
            ExperimentalWarning,
            stacklevel=2,
        )
        valid = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
        w, _ = _fit_ridge(X[valid], y[valid], ridge_alpha=ridge_alpha)
        preds = w[0] + X @ w[1:]
        scores = {
            gid: (Lifted.observed(float(preds[i])) if np.isfinite(preds[i]) else Lifted.missing(MissingReason.NON_FINITE))
            for i, gid in enumerate(gene_ids)
        }
        res = PoPSResult(scores=scores, weights_by_chrom={"ALL_NON_LOCO": w}, loco_enforced=False)
        return ExperimentalResult(
            payload=res,
            method="pops_non_loco",
            warnings_issued=("Psy04-B non-LOCO downgrade",),
        )

    chrom_arr = np.asarray(gene_chroms)
    unique_chroms = sorted(set(gene_chroms))
    scores: dict[str, Lifted[float]] = {}
    weights_by_chrom: dict[str, np.ndarray] = {}
    fold_manifests: dict[str, LOCOFoldManifest] = {}

    for target_chr in unique_chroms:
        train_mask = (chrom_arr != target_chr) & np.isfinite(y) & np.all(np.isfinite(X), axis=1)
        eval_idx = np.where(chrom_arr == target_chr)[0]
        train_chroms = sorted(set(chrom_arr[train_mask].tolist()))
        LOCOCutValidator.assert_disjoint(train_chroms, target_chr)

        if int(np.sum(train_mask)) < 3:
            for idx in eval_idx:
                scores[gene_ids[idx]] = Lifted.missing(
                    MissingReason.UNDERPOWERED, detail="insufficient_loco_training_genes", sample_count=int(np.sum(train_mask))
                )
            continue

        w, norm_digest = _fit_ridge(X[train_mask], y[train_mask], ridge_alpha=ridge_alpha)
        weights_by_chrom[target_chr] = w
        fold_manifests[target_chr] = LOCOFoldManifest(
            held_out_chromosome=target_chr,
            training_chromosomes=tuple(train_chroms),
            n_training_genes=int(np.sum(train_mask)),
            training_label_digest=digest_payload(y[train_mask]),
            normalization_fit_digest=norm_digest,
            model_digest=digest_payload(w),
        )
        preds = w[0] + X[eval_idx] @ w[1:]
        for pos_i, idx in enumerate(eval_idx):
            if np.all(np.isfinite(X[idx])) and math.isfinite(float(preds[pos_i])):
                scores[gene_ids[idx]] = Lifted.observed(float(preds[pos_i]))
            else:
                scores[gene_ids[idx]] = Lifted.missing(MissingReason.NON_FINITE, detail="non_finite_feature_row")

    return PoPSResult(
        scores=scores,
        weights_by_chrom=weights_by_chrom,
        loco_enforced=True,
        fold_manifests=fold_manifests,
    )


def flames_prioritize_effectors(
    credible_sets: Sequence[CredibleSetSignal],
    pops_result: PoPSResult,
    *,
    annotation_weights: Mapping[str, float] | None = None,
    pops_weight: float = 0.45,
    locus_weight: float = 0.55,
    nomination_threshold: float = 0.50,
    missingness_policy: MissingnessPolicy = MissingnessPolicy.AVAILABLE_EVIDENCE,
) -> tuple[EffectorScore, ...]:
    """ENTER_LOCUS_FUSION_V1: LOCO locus-level ranking with singleton & missing-annotation guards (MAG-501..505)."""
    if not pops_result.loco_enforced:
        raise LOCOViolationError("ENTER_LOCUS_FUSION_V1 requires a LOCO-enforced PoPSResult.")

    ann_w = dict(annotation_weights) if annotation_weights is not None else {
        "eqtl_support": 1.2,
        "hic_support": 0.9,
        "coding_pip": 1.5,
        "closest_tss": 0.6,
    }

    results: list[EffectorScore] = []
    for cs in credible_sets:
        if not cs.candidate_genes:
            continue

        raw_pops: dict[str, float] = {}
        for g in cs.candidate_genes:
            lv = pops_result.scores.get(g)
            if lv is not None and not lv.is_missing:
                raw_pops[g] = lv.unwrap()

        if len(raw_pops) >= 2:
            vals = np.array(list(raw_pops.values()), dtype=float)
            mu = float(np.mean(vals))
            sd = float(np.std(vals))
            sd = sd if sd > 1e-12 else 1.0
            pops_scaled = {g: (v - mu) / sd for g, v in raw_pops.items()}
        elif len(raw_pops) == 1:
            g0 = next(iter(raw_pops))
            pops_scaled = {g0: raw_pops[g0]}
        else:
            pops_scaled = {}

        logits: list[float] = []
        locus_scores: list[float] = []
        missing_by_gene: dict[str, tuple[str, ...]] = {}
        n_missing_ann_genes = 0

        for g in cs.candidate_genes:
            pip = float(cs.gene_pip_sum.get(g, 0.0)) if g in cs.gene_pip_sum else float("nan")
            ann = cs.gene_annotations.get(g, {})
            obs_terms: list[float] = []
            obs_weight_sum = 0.0
            miss_keys: list[str] = []
            for k, w in ann_w.items():
                val = ann.get(k, None)
                if val is None or not math.isfinite(float(val)):
                    miss_keys.append(k)
                else:
                    obs_terms.append(float(val) * w)
                    obs_weight_sum += abs(w)
            missing_by_gene[g] = tuple(miss_keys)
            if miss_keys:
                n_missing_ann_genes += 1

            # MAG-503: Under COMPLETE_CASE, any missing annotation excludes gene from scoring;
            # under AVAILABLE_EVIDENCE, normalize over observed annotations only (never coerce missing -> 0.0)
            if not math.isfinite(pip):
                locus_scores.append(float("nan"))
                logits.append(float("nan"))
                continue
            if missingness_policy == MissingnessPolicy.COMPLETE_CASE and miss_keys:
                locus_scores.append(float("nan"))
                logits.append(float("nan"))
                continue

            if obs_weight_sum > 0.0:
                total_w = sum(abs(w) for w in ann_w.values())
                ann_linear = sum(obs_terms) * (total_w / obs_weight_sum) if missingness_policy == MissingnessPolicy.AVAILABLE_EVIDENCE else sum(obs_terms)
            else:
                ann_linear = float("nan") if missingness_policy != MissingnessPolicy.EXPLORATORY_IMPUTATION else 0.0

            if not math.isfinite(ann_linear):
                loc_s = pip
            else:
                loc_s = pip + 0.25 * ann_linear
            locus_scores.append(loc_s)

            if g in pops_scaled and math.isfinite(loc_s):
                logits.append(locus_weight * loc_s + pops_weight * pops_scaled[g])
            else:
                logits.append(float("nan"))

        finite_logits = [x for x in logits if math.isfinite(x)]
        n_eligible = len(finite_logits)
        is_singleton = len(cs.candidate_genes) == 1
        universe = CandidateUniverseReport(
            locus_id=cs.locus_id,
            n_nominated_candidates=len(cs.candidate_genes),
            n_excluded_candidates=len(cs.candidate_genes) - n_eligible,
            n_with_missing_annotation=n_missing_ann_genes,
            n_eligible_for_scoring=n_eligible,
            is_singleton=is_singleton,
            absolute_calibration_available=False,
        )

        probs: dict[str, Lifted[float]] = {}
        if finite_logits:
            m_log = max(finite_logits)
            exps = {g: math.exp(logits[i] - m_log) for i, g in enumerate(cs.candidate_genes) if math.isfinite(logits[i])}
            denom = sum(exps.values())
            for g in cs.candidate_genes:
                if g in exps and denom > 0.0:
                    probs[g] = Lifted.observed(exps[g] / denom)
                else:
                    probs[g] = Lifted.missing(MissingReason.UNSCREENED_ANNOTATION, detail="gene_ineligible")
        else:
            for g in cs.candidate_genes:
                probs[g] = Lifted.missing(MissingReason.UNSCREENED_ANNOTATION, detail="no_eligible_candidates")

        for i, g in enumerate(cs.candidate_genes):
            p_lifted = probs[g]
            p_pops = (
                Lifted.observed(pops_scaled[g])
                if g in pops_scaled
                else Lifted.missing(MissingReason.NOT_PROVIDED, detail="missing_pops_score")
            )
            # MAG-502: Singleton candidate cannot claim competitive certainty or nomination
            if is_singleton:
                nominated = False
                decision = EffectorDecision.ABSTAIN
                cal_prob = Lifted.missing(MissingReason.UNDERPOWERED, detail="singleton_candidate_no_competitive_calibration")
            elif p_lifted.is_missing:
                nominated = False
                decision = EffectorDecision.INSUFFICIENT_ANNOTATION
                cal_prob = Lifted.missing(MissingReason.UNSCREENED_ANNOTATION, detail="missing_score")
            else:
                rel_val = p_lifted.unwrap()
                nominated = rel_val >= nomination_threshold
                decision = EffectorDecision.PRIORITIZED if nominated else EffectorDecision.LOW_CONFIDENCE
                cal_prob = Lifted.missing(MissingReason.NOT_PROVIDED, detail="uncalibrated_native_fusion_v1")

            results.append(
                EffectorScore(
                    locus_id=cs.locus_id,
                    chromosome=cs.chromosome,
                    gene_id=g,
                    locus_pip_score=float(locus_scores[i]) if math.isfinite(locus_scores[i]) else float("nan"),
                    pops_loco_z=p_pops,
                    flames_probability=p_lifted,
                    is_nominated_effector=nominated,
                    loco_enforced=True,
                    method_id="ENTER_LOCUS_FUSION_V1",
                    is_calibrated_probability=False,
                    calibrated_probability=cal_prob,
                    decision=decision,
                    missing_annotations=missing_by_gene[g],
                    candidate_universe=universe,
                )
            )

    return tuple(results)


def evaluate_effector_benchmark(
    scores: Sequence[EffectorScore],
    true_effectors: Mapping[str, str],
) -> dict[str, float]:
    """Independent effector prioritization benchmark metrics (MAG-505)."""
    by_locus: dict[str, list[EffectorScore]] = {}
    for s in scores:
        by_locus.setdefault(s.locus_id, []).append(s)

    n_loci = 0
    hits_at_1 = 0
    rr_sum = 0.0
    abstained = 0
    for lid, true_gene in true_effectors.items():
        cand = by_locus.get(lid)
        if not cand:
            continue
        n_loci += 1
        if all(c.decision == EffectorDecision.ABSTAIN for c in cand):
            abstained += 1
            continue
        ranked = sorted(
            [c for c in cand if not c.flames_probability.is_missing],
            key=lambda c: c.flames_probability.unwrap(),
            reverse=True,
        )
        for rank_idx, item in enumerate(ranked, start=1):
            if item.gene_id == true_gene:
                if rank_idx == 1:
                    hits_at_1 += 1
                rr_sum += 1.0 / float(rank_idx)
                break

    denom = max(n_loci, 1)
    return {
        "n_loci": float(n_loci),
        "precision_at_1": hits_at_1 / float(denom),
        "mrr": rr_sum / float(denom),
        "abstention_rate": abstained / float(denom),
    }
