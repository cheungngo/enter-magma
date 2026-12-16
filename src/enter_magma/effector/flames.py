"""Stage 3: FLAMES multimodal causal effector scorer & LOCO PoPS convergence engine.

Enforces Psy04-B (thm:factor) leave-one-chromosome-out (LOCO) cut factorization:
any attempt to fit convergence weights without excluding the target chromosome
raises ``LOCOViolationError`` (fail-closed) unless explicitly downgraded to an
ADR-005 ``ExperimentalResult``.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from enter_magma._compat import ExperimentalResult, ExperimentalWarning, Lifted, MissingReason


class LOCOViolationError(RuntimeError):
    """Raised when a convergence model attempts to score chromosome k using chromosome k data."""


class LOCOCutValidator:
    """Enforces strict Psy04-B LOCO cut factorization across chromosomes."""

    @staticmethod
    def assert_disjoint(train_chroms: Sequence[str], eval_chrom: str) -> None:
        if eval_chrom in set(train_chroms):
            raise LOCOViolationError(
                f"Psy04-B LOCO cut violation: target chromosome {eval_chrom!r} is present in training set."
            )


@dataclass(frozen=True)
class CredibleSetSignal:
    """Credible set input compatible with enter-coloc 3.1.0 SignalIdentity / susie_rss PIPs."""

    locus_id: str
    chromosome: str
    candidate_genes: tuple[str, ...]
    gene_pip_sum: Mapping[str, float]
    gene_annotations: Mapping[str, Mapping[str, float]]
    signal_identity_id: str | None = None


@dataclass(frozen=True)
class PoPSResult:
    """LOCO PoPS gene-level convergence scores and per-chromosome weights."""

    scores: dict[str, Lifted[float]]
    weights_by_chrom: dict[str, np.ndarray]
    loco_enforced: bool


@dataclass(frozen=True)
class EffectorScore:
    """Calibrated FLAMES multimodal causal effector probability per locus-gene pair."""

    locus_id: str
    chromosome: str
    gene_id: str
    locus_pip_score: float
    pops_loco_z: Lifted[float]
    flames_probability: Lifted[float]
    is_nominated_effector: bool
    loco_enforced: bool


def _fit_ridge(X: np.ndarray, y: np.ndarray, ridge_alpha: float) -> np.ndarray:
    """Closed-form standardized ridge regression returning (intercept, coefs)."""
    n, d = X.shape
    x_mean = np.mean(X, axis=0)
    x_std = np.std(X, axis=0)
    x_std = np.where(x_std > 1e-12, x_std, 1.0)
    Xs = (X - x_mean) / x_std
    y_mean = float(np.mean(y))
    yc = y - y_mean
    gram = Xs.T @ Xs + ridge_alpha * np.eye(d)
    beta_s = np.linalg.solve(gram, Xs.T @ yc)
    beta = beta_s / x_std
    intercept = y_mean - float(x_mean @ beta)
    return np.concatenate(([intercept], beta))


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
    """Compute PoPS GWAS-wide convergence scores with strict LOCO chromosome exclusion."""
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
        w = _fit_ridge(X[valid], y[valid], ridge_alpha=ridge_alpha)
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

    for target_chr in unique_chroms:
        train_mask = (chrom_arr != target_chr) & np.isfinite(y) & np.all(np.isfinite(X), axis=1)
        eval_idx = np.where(chrom_arr == target_chr)[0]
        train_chroms = chrom_arr[train_mask].tolist()
        LOCOCutValidator.assert_disjoint(train_chroms, target_chr)

        if int(np.sum(train_mask)) < 3:
            for idx in eval_idx:
                scores[gene_ids[idx]] = Lifted.missing(
                    MissingReason.UNDERPOWERED, target_chr=target_chr, n_train=int(np.sum(train_mask))
                )
            continue

        w = _fit_ridge(X[train_mask], y[train_mask], ridge_alpha=ridge_alpha)
        weights_by_chrom[target_chr] = w
        preds = w[0] + X[eval_idx] @ w[1:]
        for pos_i, idx in enumerate(eval_idx):
            if np.all(np.isfinite(X[idx])) and math.isfinite(float(preds[pos_i])):
                scores[gene_ids[idx]] = Lifted.observed(float(preds[pos_i]))
            else:
                scores[gene_ids[idx]] = Lifted.missing(MissingReason.NON_FINITE, gene_id=gene_ids[idx])

    return PoPSResult(scores=scores, weights_by_chrom=weights_by_chrom, loco_enforced=True)


def flames_prioritize_effectors(
    credible_sets: Sequence[CredibleSetSignal],
    pops_result: PoPSResult,
    *,
    annotation_weights: Mapping[str, float] | None = None,
    pops_weight: float = 0.45,
    locus_weight: float = 0.55,
    nomination_threshold: float = 0.50,
) -> tuple[EffectorScore, ...]:
    """Fuse LOCO locus-level credible-set annotations with locus-scaled LOCO PoPS scores (FLAMES)."""
    if not pops_result.loco_enforced:
        raise LOCOViolationError("FLAMES requires a LOCO-enforced PoPSResult.")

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

        # Locus-scaled PoPS z-scores across candidate genes in this credible set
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

        # Compute locus-level logistic log-odds per candidate gene, then softmax calibrate
        logits: list[float] = []
        locus_scores: list[float] = []
        valid_genes: list[str] = []
        for g in cs.candidate_genes:
            pip = float(cs.gene_pip_sum.get(g, 0.0))
            ann = cs.gene_annotations.get(g, {})
            ann_linear = sum(float(ann.get(k, 0.0)) * w for k, w in ann_w.items())
            loc_s = pip + 0.25 * ann_linear
            locus_scores.append(loc_s)
            if g in pops_scaled:
                logits.append(locus_weight * loc_s + pops_weight * pops_scaled[g])
                valid_genes.append(g)
            else:
                logits.append(float("nan"))

        finite_logits = [x for x in logits if math.isfinite(x)]
        probs: dict[str, Lifted[float]] = {}
        if finite_logits:
            m_log = max(finite_logits)
            exps = {g: math.exp(logits[i] - m_log) for i, g in enumerate(cs.candidate_genes) if math.isfinite(logits[i])}
            denom = sum(exps.values())
            for g in cs.candidate_genes:
                if g in exps and denom > 0.0:
                    probs[g] = Lifted.observed(exps[g] / denom)
                else:
                    probs[g] = Lifted.missing(MissingReason.NOT_PROVIDED, gene_id=g)
        else:
            for g in cs.candidate_genes:
                probs[g] = Lifted.missing(MissingReason.NOT_PROVIDED, gene_id=g)

        for i, g in enumerate(cs.candidate_genes):
            p_lifted = probs[g]
            p_pops = Lifted.observed(pops_scaled[g]) if g in pops_scaled else Lifted.missing(MissingReason.NOT_PROVIDED, gene_id=g)
            nominated = (not p_lifted.is_missing) and (p_lifted.unwrap() >= nomination_threshold)
            results.append(
                EffectorScore(
                    locus_id=cs.locus_id,
                    chromosome=cs.chromosome,
                    gene_id=g,
                    locus_pip_score=float(locus_scores[i]),
                    pops_loco_z=p_pops,
                    flames_probability=p_lifted,
                    is_nominated_effector=nominated,
                    loco_enforced=True,
                )
            )

    return tuple(results)
