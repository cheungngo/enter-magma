"""Stage 0: LD Compression, Angular-Error Budget (140-01/02/06), and Binary Singularity Guard (239-01)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from enter_magma._compat import Lifted, MissingReason


@dataclass(frozen=True)
class LDCompressionAudit:
    """Explicit conditioning, effective rank, and angular-error budget for an LD block.

    Implements:
    - 140-01 / 140-02 / 140-06: streaming Gaussian sample-complexity lower bound
      Omega(d log(1/eps)) and angular truncation error eps_ang = sqrt(1 - gamma).
    - Zero silent regularization: when n_ld < p_g and allow_shrinkage is False,
      condition_number and truncated outputs are returned as Lifted.missing.
    """

    n_snps: int
    n_ld: int
    gamma: float
    effective_rank: int
    retained_variance_fraction: Lifted[float]
    angular_error_bound: Lifted[float]
    min_samples_required: Lifted[float]
    condition_number: Lifted[float]
    sample_sufficient: bool
    refused_silent_regularization: bool


@dataclass(frozen=True)
class BinaryMatrixSingularityReport:
    """Rank and singularity audit for binary SNP-to-gene or gene-set indicator matrices (239-01)."""

    n_rows: int
    n_cols: int
    numerical_rank: int
    full_column_rank: bool
    asymptotic_singularity_bound: float
    collinear_columns: tuple[int, ...]


def audit_ld_matrix(
    R: np.ndarray,
    *,
    n_ld: int,
    gamma: float = 0.90,
    allow_shrinkage: bool = False,
    shrinkage_lambda: float = 0.0,
) -> LDCompressionAudit:
    """Audit an LD correlation matrix R for rank, conditioning, and truncation error."""
    mat = np.asarray(R, dtype=float)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"LD matrix must be square 2D, got shape {mat.shape}")
    p = int(mat.shape[0])
    if p == 0:
        return LDCompressionAudit(
            n_snps=0,
            n_ld=int(n_ld),
            gamma=gamma,
            effective_rank=0,
            retained_variance_fraction=Lifted.missing(MissingReason.EMPTY_INTERSECTION, p=0),
            angular_error_bound=Lifted.missing(MissingReason.EMPTY_INTERSECTION, p=0),
            min_samples_required=Lifted.missing(MissingReason.EMPTY_INTERSECTION, p=0),
            condition_number=Lifted.missing(MissingReason.EMPTY_INTERSECTION, p=0),
            sample_sufficient=False,
            refused_silent_regularization=False,
        )

    if not np.all(np.isfinite(mat)):
        return LDCompressionAudit(
            n_snps=p,
            n_ld=int(n_ld),
            gamma=gamma,
            effective_rank=0,
            retained_variance_fraction=Lifted.missing(MissingReason.NON_FINITE, p=p),
            angular_error_bound=Lifted.missing(MissingReason.NON_FINITE, p=p),
            min_samples_required=Lifted.missing(MissingReason.NON_FINITE, p=p),
            condition_number=Lifted.missing(MissingReason.NON_FINITE, p=p),
            sample_sufficient=False,
            refused_silent_regularization=False,
        )

    if n_ld < p and not allow_shrinkage:
        return LDCompressionAudit(
            n_snps=p,
            n_ld=int(n_ld),
            gamma=gamma,
            effective_rank=min(p, max(0, int(n_ld) - 1)),
            retained_variance_fraction=Lifted.missing(
                MissingReason.RANK_DEFICIENT, n_ld=n_ld, p_g=p
            ),
            angular_error_bound=Lifted.missing(
                MissingReason.RANK_DEFICIENT, n_ld=n_ld, p_g=p
            ),
            min_samples_required=Lifted.missing(
                MissingReason.RANK_DEFICIENT, n_ld=n_ld, p_g=p
            ),
            condition_number=Lifted.missing(
                MissingReason.RANK_DEFICIENT, n_ld=n_ld, p_g=p
            ),
            sample_sufficient=False,
            refused_silent_regularization=True,
        )

    sym = 0.5 * (mat + mat.T)
    if allow_shrinkage and shrinkage_lambda > 0.0:
        sym = (1.0 - shrinkage_lambda) * sym + shrinkage_lambda * np.eye(p)

    eigvals = np.linalg.eigvalsh(sym)[::-1]
    pos = np.maximum(eigvals, 0.0)
    total_var = float(np.sum(pos))
    if total_var <= 0.0:
        return LDCompressionAudit(
            n_snps=p,
            n_ld=int(n_ld),
            gamma=gamma,
            effective_rank=0,
            retained_variance_fraction=Lifted.missing(MissingReason.SINGULAR_MATRIX, total_var=0.0),
            angular_error_bound=Lifted.missing(MissingReason.SINGULAR_MATRIX, total_var=0.0),
            min_samples_required=Lifted.missing(MissingReason.SINGULAR_MATRIX, total_var=0.0),
            condition_number=Lifted.missing(MissingReason.SINGULAR_MATRIX, total_var=0.0),
            sample_sufficient=False,
            refused_silent_regularization=False,
        )

    cum_frac = np.cumsum(pos) / total_var
    k = int(np.searchsorted(cum_frac, gamma, side="left")) + 1
    k = min(k, p)
    retained = float(cum_frac[k - 1])
    residual = max(0.0, 1.0 - retained)
    # Angular approximation error bound from Frobenius/spectral tail
    eps_ang = math.sqrt(max(residual, 1e-12))
    # 140-01 / 140-06 sample-complexity lower bound: d * log(1 / eps)
    min_samples = float(k) * math.log(1.0 / max(eps_ang, 1e-12))

    lam_max = float(pos[0])
    lam_k = float(pos[k - 1])
    if lam_k <= 1e-12:
        kappa = Lifted.missing(MissingReason.SINGULAR_MATRIX, lam_k=lam_k)
    else:
        kappa = Lifted.observed(lam_max / lam_k)

    return LDCompressionAudit(
        n_snps=p,
        n_ld=int(n_ld),
        gamma=float(gamma),
        effective_rank=k,
        retained_variance_fraction=Lifted.observed(retained),
        angular_error_bound=Lifted.observed(eps_ang),
        min_samples_required=Lifted.observed(min_samples),
        condition_number=kappa,
        sample_sufficient=(float(n_ld) >= max(float(p), min_samples)),
        refused_silent_regularization=False,
    )


def audit_binary_design_matrix(design: np.ndarray) -> BinaryMatrixSingularityReport:
    """Guard binary SNP-to-gene or gene-set indicator design matrices against singularity (239-01)."""
    X = np.asarray(design, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"Design matrix must be 2D, got shape {X.shape}")
    n_rows, n_cols = X.shape
    if n_rows == 0 or n_cols == 0:
        return BinaryMatrixSingularityReport(
            n_rows=n_rows,
            n_cols=n_cols,
            numerical_rank=0,
            full_column_rank=False,
            asymptotic_singularity_bound=1.0,
            collinear_columns=(),
        )

    rank = int(np.linalg.matrix_rank(X))
    # Sharp asymptotic symmetric Bernoulli singularity rate (1/2)^min(n, p) (239-01)
    dim = min(n_rows, n_cols)
    asymp_bound = float(0.5 ** dim)

    # Identify exact zero-variance or duplicate columns
    collinear: list[int] = []
    seen_signatures: dict[bytes, int] = {}
    for j in range(n_cols):
        col = X[:, j]
        if np.all(col == col[0]):
            collinear.append(j)
            continue
        sig = np.ascontiguousarray(col).tobytes()
        if sig in seen_signatures:
            collinear.append(j)
        else:
            seen_signatures[sig] = j

    return BinaryMatrixSingularityReport(
        n_rows=n_rows,
        n_cols=n_cols,
        numerical_rank=rank,
        full_column_rank=(rank == n_cols),
        asymptotic_singularity_bound=asymp_bound,
        collinear_columns=tuple(collinear),
    )
