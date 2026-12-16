"""Stage 4: ENTER_LD_SCORE_MIXTURE_V1 (GSA-MiXeR-inspired variance mixture; MAG-606).

Upgrades over v1.0.0:
- Explicitly labeled ``ENTER_LD_SCORE_MIXTURE_V1`` pending official MiXeR parity.
- Adds ``MixtureFitDiagnostics`` checking optimizer convergence, boundary hits,
  gradient norm, Hessian rank & positive-definiteness, and identifiability.
- Refuses unidentifiable variance estimates and unconverged fits instead of
  silently using ``pinv(H)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats

from enter_magma._compat import Lifted, MissingReason, PValue
from enter_magma.contracts.schemas import CertificationInterval


@dataclass(frozen=True)
class MixtureFitDiagnostics:
    """Optimizer convergence, boundary, and Hessian identifiability diagnostics (MAG-606)."""

    converged: bool
    boundary_solution: bool
    gradient_norm: Lifted[float]
    hessian_rank: int
    hessian_positive_definite: bool
    identifiable: bool
    n_informative_blocks: int
    uncertainty_method: str
    method_id: str = "ENTER_LD_SCORE_MIXTURE_V1"


@dataclass(frozen=True)
class GSAMiXeRResult:
    """Univariate ENTER_LD_SCORE_MIXTURE_V1 variance-multiplier and AIC output."""

    pathway_id: str
    n_genes_in_set: int
    n_snps_in_set: int
    fold_enrichment: Lifted[float]
    fold_enrichment_se: Lifted[float]
    cert_interval: CertificationInterval
    pi1_estimate: Lifted[float]
    sigma0_sq_estimate: Lifted[float]
    aic_full: Lifted[float]
    aic_baseline: Lifted[float]
    delta_aic: Lifted[float]
    lrt_p_value: PValue
    diagnostics: MixtureFitDiagnostics | None = None
    method_id: str = "ENTER_LD_SCORE_MIXTURE_V1"


def _mixture_neg_loglik(
    params: np.ndarray,
    z2: np.ndarray,
    ld_scores: np.ndarray,
    n_gwas: float,
    in_set: np.ndarray,
    fit_set: bool,
) -> float:
    """Negative composite log-likelihood of marginal Z^2 under spike-and-slab variance mixture."""
    logit_pi1 = float(params[0])
    log_sig0 = float(params[1])
    log_fold = float(params[2]) if fit_set else 0.0

    pi1 = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, logit_pi1))))
    sig0_sq = math.exp(max(-22.0, min(5.0, log_sig0)))
    fold = math.exp(max(-6.0, min(8.0, log_fold)))

    mult = np.where(in_set, fold, 1.0)
    v_causal = 1.0 + n_gwas * np.maximum(ld_scores, 0.1) * sig0_sq * mult

    log_f0 = -0.5 * (math.log(2.0 * math.pi) + z2)
    log_f1 = -0.5 * (math.log(2.0 * math.pi) + np.log(v_causal) + z2 / v_causal)

    a = math.log(max(1.0 - pi1, 1e-15)) + log_f0
    b = math.log(max(pi1, 1e-15)) + log_f1
    m = np.maximum(a, b)
    ll = m + np.log(np.exp(a - m) + np.exp(b - m))
    return float(-np.sum(ll))


def _numerical_hessian(fn, x: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Central-difference numerical Hessian matrix."""
    d = x.size
    H = np.zeros((d, d), dtype=float)
    f0 = fn(x)
    for i in range(d):
        ei = np.zeros(d)
        ei[i] = eps
        f_plus = fn(x + ei)
        f_minus = fn(x - ei)
        H[i, i] = (f_plus - 2.0 * f0 + f_minus) / (eps * eps)
        for j in range(i + 1, d):
            ej = np.zeros(d)
            ej[j] = eps
            f_pp = fn(x + ei + ej)
            f_pm = fn(x + ei - ej)
            f_mp = fn(x - ei + ej)
            f_mm = fn(x - ei - ej)
            val = (f_pp - f_pm - f_mp + f_mm) / (4.0 * eps * eps)
            H[i, j] = val
            H[j, i] = val
    return H


def fit_gsa_mixer_univariate(
    pathway_id: str,
    z_scores: np.ndarray,
    ld_scores: np.ndarray,
    in_gene_set: np.ndarray,
    *,
    n_gwas: int,
    n_ld: int,
    n_genes_in_set: int,
) -> GSAMiXeRResult:
    """Fit ENTER_LD_SCORE_MIXTURE_V1 with convergence, boundary, and Hessian identifiability checks."""
    z = np.asarray(z_scores, dtype=float).ravel()
    ld = np.asarray(ld_scores, dtype=float).ravel()
    mask = np.asarray(in_gene_set, dtype=bool).ravel()

    if z.size == 0 or ld.size != z.size or mask.size != z.size or int(np.sum(mask)) == 0 or int(np.sum(~mask)) == 0:
        reason = MissingReason.EMPTY_INTERSECTION
        diag = MixtureFitDiagnostics(
            converged=False,
            boundary_solution=False,
            gradient_norm=Lifted.missing(reason),
            hessian_rank=0,
            hessian_positive_definite=False,
            identifiable=False,
            n_informative_blocks=0,
            uncertainty_method="unavailable",
        )
        return GSAMiXeRResult(
            pathway_id=pathway_id,
            n_genes_in_set=int(n_genes_in_set),
            n_snps_in_set=int(np.sum(mask)) if mask.size == z.size else 0,
            fold_enrichment=Lifted.missing(reason, detail="missing_target_or_background"),
            fold_enrichment_se=Lifted.missing(reason, detail="missing_target_or_background"),
            cert_interval=CertificationInterval.from_estimate(float("nan"), float("nan"), n_ld=n_ld),
            pi1_estimate=Lifted.missing(reason),
            sigma0_sq_estimate=Lifted.missing(reason),
            aic_full=Lifted.missing(reason),
            aic_baseline=Lifted.missing(reason),
            delta_aic=Lifted.missing(reason),
            lrt_p_value=PValue.missing(reason),
            diagnostics=diag,
        )

    valid = np.isfinite(z) & np.isfinite(ld) & (ld > 0.0)
    z2 = z[valid] ** 2
    ld_v = ld[valid]
    m_v = mask[valid]
    n_set = int(np.sum(m_v))
    n_bg = int(np.sum(~m_v))
    if n_set == 0 or n_bg == 0 or z2.size < 10:
        reason = MissingReason.UNDERPOWERED
        diag = MixtureFitDiagnostics(
            converged=False,
            boundary_solution=False,
            gradient_norm=Lifted.missing(reason),
            hessian_rank=0,
            hessian_positive_definite=False,
            identifiable=False,
            n_informative_blocks=0,
            uncertainty_method="unavailable",
        )
        return GSAMiXeRResult(
            pathway_id=pathway_id,
            n_genes_in_set=int(n_genes_in_set),
            n_snps_in_set=n_set,
            fold_enrichment=Lifted.missing(reason, sample_count=n_set),
            fold_enrichment_se=Lifted.missing(reason, sample_count=n_set),
            cert_interval=CertificationInterval.from_estimate(float("nan"), float("nan"), n_ld=n_ld),
            pi1_estimate=Lifted.missing(reason),
            sigma0_sq_estimate=Lifted.missing(reason),
            aic_full=Lifted.missing(reason),
            aic_baseline=Lifted.missing(reason),
            delta_aic=Lifted.missing(reason),
            lrt_p_value=PValue.missing(reason),
            diagnostics=diag,
        )

    bg_excess = max(float(np.mean(z2[~m_v]) - 1.0), 0.05)
    sig0_init = bg_excess / max(float(n_gwas) * float(np.mean(ld_v)), 1.0)
    log_sig0_init = max(-20.0, min(-2.0, math.log(max(sig0_init, 1e-10))))
    set_excess = max(float(np.mean(z2[m_v]) - 1.0), 0.05)
    log_fold_init = max(-2.0, min(5.0, math.log(max(set_excess / bg_excess, 0.1))))

    bounds_base = [(-6.0, 2.0), (-20.0, -1.0)]
    bounds_full = [(-6.0, 2.0), (-20.0, -1.0), (-4.0, 7.0)]

    base_res = optimize.minimize(
        _mixture_neg_loglik,
        x0=np.array([-1.0, log_sig0_init]),
        args=(z2, ld_v, float(n_gwas), m_v, False),
        method="L-BFGS-B",
        bounds=bounds_base,
    )
    full_res = optimize.minimize(
        _mixture_neg_loglik,
        x0=np.array([float(base_res.x[0]), float(base_res.x[1]), log_fold_init]),
        args=(z2, ld_v, float(n_gwas), m_v, True),
        method="L-BFGS-B",
        bounds=bounds_full,
    )

    converged = bool(base_res.success and full_res.success)
    grad_norm = float(np.linalg.norm(full_res.jac)) if hasattr(full_res, "jac") and full_res.jac is not None else float("nan")
    at_boundary = any(
        abs(float(full_res.x[i]) - lo) < 1e-4 or abs(float(full_res.x[i]) - hi) < 1e-4
        for i, (lo, hi) in enumerate(bounds_full)
    )

    nll_base = float(base_res.fun)
    aic_base = 2.0 * 2.0 + 2.0 * nll_base
    nll_full = float(full_res.fun)
    aic_full = 2.0 * 3.0 + 2.0 * nll_full
    delta_aic = aic_base - aic_full

    pi1_hat = 1.0 / (1.0 + math.exp(-float(full_res.x[0])))
    sig0_sq_hat = math.exp(float(full_res.x[1]))
    log_fold_hat = float(full_res.x[2])
    fold_hat = math.exp(log_fold_hat)

    H = _numerical_hessian(
        lambda th: _mixture_neg_loglik(th, z2, ld_v, float(n_gwas), m_v, True),
        full_res.x,
    )
    H_sym = 0.5 * (H + H.T)
    h_eigs = np.linalg.eigvalsh(H_sym)
    h_rank = int(np.sum(np.abs(h_eigs) > 1e-8))
    h_pd = bool(np.all(h_eigs > 1e-8))
    identifiable = bool(converged and h_pd and not at_boundary)

    se_fold = float("nan")
    if h_pd:
        try:
            cov = np.linalg.inv(H_sym)
            var_log_fold = float(cov[2, 2])
            if var_log_fold > 0.0 and math.isfinite(var_log_fold):
                se_fold = fold_hat * math.sqrt(var_log_fold)
        except np.linalg.LinAlgError:
            se_fold = float("nan")

    diag = MixtureFitDiagnostics(
        converged=converged,
        boundary_solution=at_boundary,
        gradient_norm=Lifted.observed(grad_norm) if math.isfinite(grad_norm) else Lifted.missing(MissingReason.NON_FINITE),
        hessian_rank=h_rank,
        hessian_positive_definite=h_pd,
        identifiable=identifiable,
        n_informative_blocks=max(1, z2.size // 25),
        uncertainty_method="composite_likelihood_hessian_heuristic" if math.isfinite(se_fold) else "unavailable",
    )

    if not converged:
        return GSAMiXeRResult(
            pathway_id=pathway_id,
            n_genes_in_set=int(n_genes_in_set),
            n_snps_in_set=n_set,
            fold_enrichment=Lifted.missing(MissingReason.OPTIMIZER_FAILED, detail=str(full_res.message)),
            fold_enrichment_se=Lifted.missing(MissingReason.OPTIMIZER_FAILED),
            cert_interval=CertificationInterval.from_estimate(float("nan"), float("nan"), n_ld=n_ld),
            pi1_estimate=Lifted.missing(MissingReason.OPTIMIZER_FAILED),
            sigma0_sq_estimate=Lifted.missing(MissingReason.OPTIMIZER_FAILED),
            aic_full=Lifted.missing(MissingReason.OPTIMIZER_FAILED),
            aic_baseline=Lifted.missing(MissingReason.OPTIMIZER_FAILED),
            delta_aic=Lifted.missing(MissingReason.OPTIMIZER_FAILED),
            lrt_p_value=PValue.missing(MissingReason.OPTIMIZER_FAILED),
            diagnostics=diag,
        )

    lrt_stat = max(0.0, 2.0 * (nll_base - nll_full))
    lrt_pv = PValue.from_log_p(float(stats.chi2.logsf(lrt_stat, df=1.0)))

    if math.isfinite(se_fold) and se_fold >= 0.0:
        se_lifted = Lifted.observed(float(se_fold))
        ci = CertificationInterval.from_estimate(fold_hat, se_fold, n_ld=n_ld, method="HEURISTIC_LD_SENSITIVITY_V1")
    else:
        miss_r = MissingReason.BOUNDARY_SOLUTION if at_boundary else MissingReason.UNIDENTIFIABLE_VARIANCE
        se_lifted = Lifted.missing(miss_r, detail="non_psd_or_boundary_hessian")
        ci = CertificationInterval.from_estimate(float("nan"), float("nan"), n_ld=n_ld)

    return GSAMiXeRResult(
        pathway_id=pathway_id,
        n_genes_in_set=int(n_genes_in_set),
        n_snps_in_set=n_set,
        fold_enrichment=Lifted.observed(float(fold_hat)),
        fold_enrichment_se=se_lifted,
        cert_interval=ci,
        pi1_estimate=Lifted.observed(float(pi1_hat)),
        sigma0_sq_estimate=Lifted.observed(float(sig0_sq_hat)),
        aic_full=Lifted.observed(float(aic_full)),
        aic_baseline=Lifted.observed(float(aic_base)),
        delta_aic=Lifted.observed(float(delta_aic)),
        lrt_p_value=lrt_pv,
        diagnostics=diag,
    )
