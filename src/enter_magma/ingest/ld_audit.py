"""Stage 0: Strict LD Validation, Spectral Compression, Subspace Stability & Binary Singularity Guard.

Implements MAG-203 (explicit PSD/symmetry/diagonal validation, R_raw != R_regularized),
MAG-204 (separating spectral truncation epsilon_trace, eigengap Delta_k, and LD uncertainty),
and binary design matrix rank auditing.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from enter_magma._compat import Lifted, MissingReason


class LDValidationAction(str, Enum):
    """Explicit decision policy for LD matrices (MAG-203)."""

    ACCEPT = "ACCEPT"
    CORRECTED_TINY_ASYMMETRY = "CORRECTED_TINY_ASYMMETRY"
    EXPLICITLY_REGULARIZED = "EXPLICITLY_REGULARIZED"
    REJECT_ASYMMETRIC = "REJECT_ASYMMETRIC"
    REJECT_NON_UNIT_DIAGONAL = "REJECT_NON_UNIT_DIAGONAL"
    REJECT_NON_PSD = "REJECT_NON_PSD"
    REJECT_NON_FINITE = "REJECT_NON_FINITE"
    REJECT_RANK_DEFICIENT = "REJECT_RANK_DEFICIENT"


@dataclass(frozen=True)
class LDValidationReport:
    """Comprehensive LD matrix validation report (MAG-203)."""

    n_snps: int
    symmetry_error: float
    diagonal_error: float
    maximum_absolute_correlation: float
    minimum_eigenvalue: float
    negative_eigenvalue_mass: float
    numerical_rank: int
    effective_rank: int
    condition_number: Lifted[float]
    spectral_gap: Lifted[float]
    reference_sample_size: int
    repair_required: bool
    repair_performed: bool
    repair_distance: float
    action: LDValidationAction
    raw_matrix_sha256: str
    output_matrix_sha256: str


@dataclass(frozen=True)
class SpectralCompressionReport:
    """Separates discarded spectral trace from eigenspace estimation uncertainty (MAG-204)."""

    retained_rank: int
    total_snps: int
    gamma: float
    epsilon_trace: Lifted[float]
    spectral_gap: Lifted[float]
    min_retained_eigenvalue: Lifted[float]


@dataclass(frozen=True)
class SubspaceStabilityReport:
    """Davis-Kahan-inspired eigenspace sensitivity indicator (MAG-204)."""

    retained_rank: int
    spectral_gap: Lifted[float]
    perturbation_norm_bound: Lifted[float]
    stability_ratio: Lifted[float]
    well_separated: bool


@dataclass(frozen=True)
class LDReferenceUncertaintyReport:
    """Reference LD estimation uncertainty summary separate from compression (MAG-204)."""

    n_ld: int
    n_snps: int
    effective_rank: int
    heuristic_cov_error_scale: Lifted[float]
    sample_to_snp_ratio: Lifted[float]
    calibration_note: str = "Heuristic sample-size scale; not a universal lower bound."


@dataclass(frozen=True)
class GeneStatisticPerturbationReport:
    """Sensitivity of quadratic gene statistic to LD perturbation (MAG-204)."""

    base_statistic: Lifted[float]
    perturbed_max_delta: Lifted[float]
    relative_sensitivity: Lifted[float]
    n_perturbations: int
    noise_sigma: float


@dataclass(frozen=True)
class LDCompressionAudit:
    """Conditioning, effective rank, and spectral-tail audit for an LD block."""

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
    validation: LDValidationReport | None = None
    spectral_compression: SpectralCompressionReport | None = None


@dataclass(frozen=True)
class BinaryMatrixSingularityReport:
    """Rank and singularity audit for binary SNP-to-gene or gene-set indicator matrices."""

    n_rows: int
    n_cols: int
    numerical_rank: int
    full_column_rank: bool
    asymptotic_singularity_bound: float
    collinear_columns: tuple[int, ...]


def _mat_sha256(arr: np.ndarray) -> str:
    contig = np.ascontiguousarray(arr, dtype=np.float64)
    h = hashlib.sha256()
    h.update(f"{contig.shape}:{contig.dtype.str}:".encode("utf-8"))
    h.update(contig.tobytes())
    return h.hexdigest()


def validate_ld_matrix(
    R: np.ndarray,
    *,
    n_ld: int,
    gamma: float = 0.90,
    symmetry_tol: float = 1e-6,
    diagonal_tol: float = 1e-4,
    psd_tol: float = 1e-6,
    is_covariance: bool = False,
    allow_regularization: bool = False,
    shrinkage_lambda: float = 0.0,
) -> tuple[LDValidationReport, np.ndarray | None]:
    """Validate an LD matrix under explicit PSD/symmetry/diagonal policy (MAG-203).

    Returns ``(report, validated_matrix)``. ``validated_matrix`` is ``None`` when
    the matrix is rejected. Whenever regularization or symmetrization alters the
    matrix, ``raw_matrix_sha256 != output_matrix_sha256``.
    """
    mat = np.asarray(R, dtype=float)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"LD matrix must be square 2D, got shape {mat.shape}")
    p = int(mat.shape[0])
    raw_hash = _mat_sha256(mat)
    if p == 0 or not np.all(np.isfinite(mat)):
        rep = LDValidationReport(
            n_snps=p,
            symmetry_error=float("nan"),
            diagonal_error=float("nan"),
            maximum_absolute_correlation=float("nan"),
            minimum_eigenvalue=float("nan"),
            negative_eigenvalue_mass=float("nan"),
            numerical_rank=0,
            effective_rank=0,
            condition_number=Lifted.missing(MissingReason.NON_FINITE, detail="non_finite_or_empty_ld"),
            spectral_gap=Lifted.missing(MissingReason.NON_FINITE, detail="non_finite_or_empty_ld"),
            reference_sample_size=int(n_ld),
            repair_required=True,
            repair_performed=False,
            repair_distance=float("nan"),
            action=LDValidationAction.REJECT_NON_FINITE,
            raw_matrix_sha256=raw_hash,
            output_matrix_sha256=raw_hash,
        )
        return rep, None

    sym_err = float(np.max(np.abs(mat - mat.T)))
    diag_err = float(np.max(np.abs(np.diag(mat) - 1.0))) if not is_covariance else 0.0
    max_corr = float(np.max(np.abs(mat)))

    if sym_err > symmetry_tol:
        rep = LDValidationReport(
            n_snps=p,
            symmetry_error=sym_err,
            diagonal_error=diag_err,
            maximum_absolute_correlation=max_corr,
            minimum_eigenvalue=float("nan"),
            negative_eigenvalue_mass=float("nan"),
            numerical_rank=0,
            effective_rank=0,
            condition_number=Lifted.missing(MissingReason.INVALID_CORRELATION_MATRIX, detail="material_asymmetry", observed=sym_err),
            spectral_gap=Lifted.missing(MissingReason.INVALID_CORRELATION_MATRIX, detail="material_asymmetry"),
            reference_sample_size=int(n_ld),
            repair_required=True,
            repair_performed=False,
            repair_distance=0.0,
            action=LDValidationAction.REJECT_ASYMMETRIC,
            raw_matrix_sha256=raw_hash,
            output_matrix_sha256=raw_hash,
        )
        return rep, None

    if not is_covariance and diag_err > diagonal_tol:
        rep = LDValidationReport(
            n_snps=p,
            symmetry_error=sym_err,
            diagonal_error=diag_err,
            maximum_absolute_correlation=max_corr,
            minimum_eigenvalue=float("nan"),
            negative_eigenvalue_mass=float("nan"),
            numerical_rank=0,
            effective_rank=0,
            condition_number=Lifted.missing(MissingReason.INVALID_CORRELATION_MATRIX, detail="non_unit_diagonal", observed=diag_err),
            spectral_gap=Lifted.missing(MissingReason.INVALID_CORRELATION_MATRIX, detail="non_unit_diagonal"),
            reference_sample_size=int(n_ld),
            repair_required=True,
            repair_performed=False,
            repair_distance=0.0,
            action=LDValidationAction.REJECT_NON_UNIT_DIAGONAL,
            raw_matrix_sha256=raw_hash,
            output_matrix_sha256=raw_hash,
        )
        return rep, None

    work = 0.5 * (mat + mat.T) if sym_err > 0.0 else mat.copy()
    eigvals_raw = np.linalg.eigvalsh(work)[::-1]
    min_eig = float(eigvals_raw[-1])
    neg_mass = float(np.sum(np.abs(eigvals_raw[eigvals_raw < 0.0])))

    if min_eig < -psd_tol and not allow_regularization:
        rep = LDValidationReport(
            n_snps=p,
            symmetry_error=sym_err,
            diagonal_error=diag_err,
            maximum_absolute_correlation=max_corr,
            minimum_eigenvalue=min_eig,
            negative_eigenvalue_mass=neg_mass,
            numerical_rank=int(np.sum(eigvals_raw > 1e-10)),
            effective_rank=0,
            condition_number=Lifted.missing(
                MissingReason.INVALID_CORRELATION_MATRIX,
                detail="material_negative_eigenvalues",
                observed=min_eig,
            ),
            spectral_gap=Lifted.missing(MissingReason.INVALID_CORRELATION_MATRIX, detail="material_negative_eigenvalues"),
            reference_sample_size=int(n_ld),
            repair_required=True,
            repair_performed=False,
            repair_distance=0.0,
            action=LDValidationAction.REJECT_NON_PSD,
            raw_matrix_sha256=raw_hash,
            output_matrix_sha256=raw_hash,
        )
        return rep, None

    repair_performed = False
    action = LDValidationAction.ACCEPT
    if sym_err > 0.0:
        repair_performed = True
        action = LDValidationAction.CORRECTED_TINY_ASYMMETRY

    if allow_regularization and (shrinkage_lambda > 0.0 or min_eig < -psd_tol):
        lam = shrinkage_lambda if shrinkage_lambda > 0.0 else min(0.5, max(1e-3, abs(min_eig) + 1e-4))
        work = (1.0 - lam) * work + lam * np.eye(p)
        repair_performed = True
        action = LDValidationAction.EXPLICITLY_REGULARIZED

    eigvals = np.linalg.eigvalsh(work)[::-1]
    pos = np.maximum(eigvals, 0.0)
    num_rank = int(np.sum(pos > 1e-10))
    total_var = float(np.sum(pos))
    if total_var <= 0.0:
        eff_rank = 0
        kappa: Lifted[float] = Lifted.missing(MissingReason.SINGULAR_MATRIX, detail="zero_total_variance")
        gap: Lifted[float] = Lifted.missing(MissingReason.SINGULAR_MATRIX, detail="zero_total_variance")
    else:
        cum = np.cumsum(pos) / total_var
        eff_rank = min(p, int(np.searchsorted(cum, gamma, side="left")) + 1)
        lam_k = float(pos[eff_rank - 1])
        kappa = (
            Lifted.observed(float(pos[0]) / lam_k)
            if lam_k > 1e-12
            else Lifted.missing(MissingReason.SINGULAR_MATRIX, detail="zero_tail_eigenvalue")
        )
        gap_val = float(pos[eff_rank - 1] - pos[eff_rank]) if eff_rank < p else float(pos[eff_rank - 1])
        gap = Lifted.observed(gap_val)

    repair_dist = float(np.linalg.norm(work - mat, ord="fro"))
    out_hash = _mat_sha256(work)
    rep = LDValidationReport(
        n_snps=p,
        symmetry_error=sym_err,
        diagonal_error=diag_err,
        maximum_absolute_correlation=max_corr,
        minimum_eigenvalue=float(eigvals[-1]),
        negative_eigenvalue_mass=float(np.sum(np.abs(eigvals[eigvals < 0.0]))),
        numerical_rank=num_rank,
        effective_rank=eff_rank,
        condition_number=kappa,
        spectral_gap=gap,
        reference_sample_size=int(n_ld),
        repair_required=(sym_err > 0.0 or min_eig < -psd_tol),
        repair_performed=repair_performed,
        repair_distance=repair_dist,
        action=action,
        raw_matrix_sha256=raw_hash,
        output_matrix_sha256=out_hash,
    )
    return rep, work


def audit_ld_matrix(
    R: np.ndarray,
    *,
    n_ld: int,
    gamma: float = 0.90,
    allow_shrinkage: bool = False,
    shrinkage_lambda: float = 0.0,
) -> LDCompressionAudit:
    """Audit an LD correlation matrix R for validity, rank, conditioning, and truncation error."""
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
            retained_variance_fraction=Lifted.missing(MissingReason.EMPTY_INTERSECTION, sample_count=0),
            angular_error_bound=Lifted.missing(MissingReason.EMPTY_INTERSECTION, sample_count=0),
            min_samples_required=Lifted.missing(MissingReason.EMPTY_INTERSECTION, sample_count=0),
            condition_number=Lifted.missing(MissingReason.EMPTY_INTERSECTION, sample_count=0),
            sample_sufficient=False,
            refused_silent_regularization=False,
        )

    if not np.all(np.isfinite(mat)):
        return LDCompressionAudit(
            n_snps=p,
            n_ld=int(n_ld),
            gamma=gamma,
            effective_rank=0,
            retained_variance_fraction=Lifted.missing(MissingReason.NON_FINITE, sample_count=p),
            angular_error_bound=Lifted.missing(MissingReason.NON_FINITE, sample_count=p),
            min_samples_required=Lifted.missing(MissingReason.NON_FINITE, sample_count=p),
            condition_number=Lifted.missing(MissingReason.NON_FINITE, sample_count=p),
            sample_sufficient=False,
            refused_silent_regularization=False,
        )

    if n_ld < p and not allow_shrinkage:
        return LDCompressionAudit(
            n_snps=p,
            n_ld=int(n_ld),
            gamma=gamma,
            effective_rank=min(p, max(0, int(n_ld) - 1)),
            retained_variance_fraction=Lifted.missing(MissingReason.RANK_DEFICIENT, sample_count=n_ld, required_count=p),
            angular_error_bound=Lifted.missing(MissingReason.RANK_DEFICIENT, sample_count=n_ld, required_count=p),
            min_samples_required=Lifted.missing(MissingReason.RANK_DEFICIENT, sample_count=n_ld, required_count=p),
            condition_number=Lifted.missing(MissingReason.RANK_DEFICIENT, sample_count=n_ld, required_count=p),
            sample_sufficient=False,
            refused_silent_regularization=True,
        )

    val_report, validated = validate_ld_matrix(
        mat,
        n_ld=n_ld,
        gamma=gamma,
        allow_regularization=allow_shrinkage,
        shrinkage_lambda=shrinkage_lambda,
    )
    if validated is None:
        return LDCompressionAudit(
            n_snps=p,
            n_ld=int(n_ld),
            gamma=gamma,
            effective_rank=0,
            retained_variance_fraction=Lifted.missing(
                MissingReason.INVALID_CORRELATION_MATRIX, detail=val_report.action.value
            ),
            angular_error_bound=Lifted.missing(
                MissingReason.INVALID_CORRELATION_MATRIX, detail=val_report.action.value
            ),
            min_samples_required=Lifted.missing(
                MissingReason.INVALID_CORRELATION_MATRIX, detail=val_report.action.value
            ),
            condition_number=Lifted.missing(
                MissingReason.INVALID_CORRELATION_MATRIX, detail=val_report.action.value
            ),
            sample_sufficient=False,
            refused_silent_regularization=True,
            validation=val_report,
        )

    eigvals = np.linalg.eigvalsh(validated)[::-1]
    pos = np.maximum(eigvals, 0.0)
    total_var = float(np.sum(pos))
    if total_var <= 0.0:
        return LDCompressionAudit(
            n_snps=p,
            n_ld=int(n_ld),
            gamma=gamma,
            effective_rank=0,
            retained_variance_fraction=Lifted.missing(MissingReason.SINGULAR_MATRIX, detail="zero_total_var"),
            angular_error_bound=Lifted.missing(MissingReason.SINGULAR_MATRIX, detail="zero_total_var"),
            min_samples_required=Lifted.missing(MissingReason.SINGULAR_MATRIX, detail="zero_total_var"),
            condition_number=Lifted.missing(MissingReason.SINGULAR_MATRIX, detail="zero_total_var"),
            sample_sufficient=False,
            refused_silent_regularization=False,
            validation=val_report,
        )

    cum_frac = np.cumsum(pos) / total_var
    k = min(p, int(np.searchsorted(cum_frac, gamma, side="left")) + 1)
    retained = float(cum_frac[k - 1])
    eps_trace = max(0.0, 1.0 - retained)
    eps_ang = math.sqrt(max(eps_trace, 1e-12))
    min_samples = float(k) * math.log(1.0 / max(eps_ang, 1e-12))

    lam_max = float(pos[0])
    lam_k = float(pos[k - 1])
    kappa = (
        Lifted.observed(lam_max / lam_k)
        if lam_k > 1e-12
        else Lifted.missing(MissingReason.SINGULAR_MATRIX, detail="zero_tail_eigenvalue", observed=lam_k)
    )
    spec_rep = SpectralCompressionReport(
        retained_rank=k,
        total_snps=p,
        gamma=float(gamma),
        epsilon_trace=Lifted.observed(eps_trace),
        spectral_gap=val_report.spectral_gap,
        min_retained_eigenvalue=Lifted.observed(lam_k),
    )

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
        validation=val_report,
        spectral_compression=spec_rep,
    )


def evaluate_ld_perturbation_sensitivity(
    z_scores: np.ndarray,
    R: np.ndarray,
    *,
    gamma: float = 0.95,
    noise_sigma: float = 0.01,
    n_perturbations: int = 20,
    seed: int = 42,
) -> GeneStatisticPerturbationReport:
    """Measure sensitivity of the retained-eigenspace quadratic form to LD perturbation (MAG-204)."""
    z = np.asarray(z_scores, dtype=float).ravel()
    mat = np.asarray(R, dtype=float)
    p = z.size
    if p == 0 or mat.shape != (p, p) or not np.all(np.isfinite(z)) or not np.all(np.isfinite(mat)):
        return GeneStatisticPerturbationReport(
            base_statistic=Lifted.missing(MissingReason.NON_FINITE),
            perturbed_max_delta=Lifted.missing(MissingReason.NON_FINITE),
            relative_sensitivity=Lifted.missing(MissingReason.NON_FINITE),
            n_perturbations=n_perturbations,
            noise_sigma=noise_sigma,
        )

    def _q_stat(M: np.ndarray) -> float:
        vals, vecs = np.linalg.eigh(0.5 * (M + M.T))
        vals = vals[::-1]
        vecs = vecs[:, ::-1]
        pos = vals > 1e-8
        vals_p = vals[pos]
        vecs_p = vecs[:, pos]
        if vals_p.size == 0:
            return float("nan")
        cum = np.cumsum(vals_p) / float(np.sum(vals_p))
        k = min(vals_p.size, int(np.searchsorted(cum, gamma, side="left")) + 1)
        proj = vecs_p[:, :k].T @ z
        return float(np.sum((proj ** 2) / vals_p[:k]))

    base_q = _q_stat(mat)
    if not math.isfinite(base_q):
        return GeneStatisticPerturbationReport(
            base_statistic=Lifted.missing(MissingReason.SINGULAR_MATRIX),
            perturbed_max_delta=Lifted.missing(MissingReason.SINGULAR_MATRIX),
            relative_sensitivity=Lifted.missing(MissingReason.SINGULAR_MATRIX),
            n_perturbations=n_perturbations,
            noise_sigma=noise_sigma,
        )

    rng = np.random.default_rng(seed)
    max_delta = 0.0
    for _ in range(max(1, n_perturbations)):
        E = rng.normal(0.0, noise_sigma, size=(p, p))
        E = 0.5 * (E + E.T)
        np.fill_diagonal(E, 0.0)
        q_p = _q_stat(mat + E)
        if math.isfinite(q_p):
            max_delta = max(max_delta, abs(q_p - base_q))

    rel = max_delta / max(abs(base_q), 1e-12)
    return GeneStatisticPerturbationReport(
        base_statistic=Lifted.observed(base_q),
        perturbed_max_delta=Lifted.observed(max_delta),
        relative_sensitivity=Lifted.observed(rel),
        n_perturbations=n_perturbations,
        noise_sigma=noise_sigma,
    )


def audit_binary_design_matrix(design: np.ndarray) -> BinaryMatrixSingularityReport:
    """Guard binary SNP-to-gene or gene-set indicator design matrices against singularity."""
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
    dim = min(n_rows, n_cols)
    asymp_bound = float(0.5 ** dim)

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
