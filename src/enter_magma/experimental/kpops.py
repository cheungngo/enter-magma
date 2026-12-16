"""ADR-005 Quarantined: K-PoPS (Kernelized non-linear PoPS with RKHS Shapley attribution)."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from enter_magma._compat import ExperimentalResult, ExperimentalWarning, Lifted, MissingReason
from enter_magma.effector.flames import LOCOCutValidator


@dataclass(frozen=True)
class KPoPSPayload:
    scores: dict[str, Lifted[float]]
    feature_attributions: dict[str, np.ndarray]
    kernel: str
    loco_enforced: bool


def _rbf_kernel(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    sq_a = np.sum(A ** 2, axis=1, keepdims=True)
    sq_b = np.sum(B ** 2, axis=1, keepdims=True).T
    d2 = np.maximum(0.0, sq_a + sq_b - 2.0 * (A @ B.T))
    return np.exp(-gamma * d2)


def kpops_loco_score(
    gene_ids: Sequence[str],
    gene_chroms: Sequence[str],
    gene_z_scores: Sequence[float] | np.ndarray,
    feature_matrix: np.ndarray,
    *,
    ridge_alpha: float = 5.0,
    rbf_gamma: float | None = None,
) -> ExperimentalResult[KPoPSPayload]:
    """LOCO RBF-kernel ridge PoPS with leave-one-feature-out RKHS Shapley attribution."""
    warnings.warn(
        "kpops_loco_score is EXPERIMENTAL (quarantined per ADR-005) and cannot promote certified tiers.",
        ExperimentalWarning,
        stacklevel=2,
    )
    X = np.asarray(feature_matrix, dtype=float)
    y = np.asarray(gene_z_scores, dtype=float).ravel()
    chrom_arr = np.asarray(gene_chroms)
    n, d = X.shape
    gamma = float(rbf_gamma) if rbf_gamma is not None else 1.0 / max(float(d), 1.0)

    scores: dict[str, Lifted[float]] = {}
    attributions: dict[str, np.ndarray] = {}

    for target_chr in sorted(set(gene_chroms)):
        train_mask = (chrom_arr != target_chr) & np.isfinite(y) & np.all(np.isfinite(X), axis=1)
        eval_idx = np.where(chrom_arr == target_chr)[0]
        LOCOCutValidator.assert_disjoint(chrom_arr[train_mask].tolist(), target_chr)

        if int(np.sum(train_mask)) < 3:
            for idx in eval_idx:
                scores[gene_ids[idx]] = Lifted.missing(MissingReason.UNDERPOWERED, target_chr=target_chr)
                attributions[gene_ids[idx]] = np.full(d, np.nan)
            continue

        X_tr = X[train_mask]
        y_tr = y[train_mask]
        mu = np.mean(X_tr, axis=0)
        sd = np.std(X_tr, axis=0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        X_tr_s = (X_tr - mu) / sd
        X_ev_s = (X[eval_idx] - mu) / sd

        K_tr = _rbf_kernel(X_tr_s, X_tr_s, gamma)
        alpha_dual = np.linalg.solve(K_tr + ridge_alpha * np.eye(K_tr.shape[0]), y_tr - float(np.mean(y_tr)))
        K_ev = _rbf_kernel(X_ev_s, X_tr_s, gamma)
        preds = float(np.mean(y_tr)) + K_ev @ alpha_dual

        # First-order RKHS marginal feature attribution (zeroing each standardized feature)
        attr_mat = np.zeros((eval_idx.size, d), dtype=float)
        for j in range(d):
            X_ev_drop = X_ev_s.copy()
            X_ev_drop[:, j] = 0.0
            preds_drop = float(np.mean(y_tr)) + _rbf_kernel(X_ev_drop, X_tr_s, gamma) @ alpha_dual
            attr_mat[:, j] = preds - preds_drop

        for pos, idx in enumerate(eval_idx):
            scores[gene_ids[idx]] = Lifted.observed(float(preds[pos]))
            attributions[gene_ids[idx]] = attr_mat[pos]

    payload = KPoPSPayload(
        scores=scores,
        feature_attributions=attributions,
        kernel="rbf_rkhs",
        loco_enforced=True,
    )
    return ExperimentalResult(
        payload=payload,
        method="kpops_loco_score",
        warnings_issued=("ADR-005 experimental quarantine",),
    )
