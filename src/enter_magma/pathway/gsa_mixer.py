"""Stage 4: Univariate GSA-MiXeR spike-and-slab fold-enrichment engine.

Models variant effect sizes under the causal spike-and-slab mixture
    beta_i ~ (1 - pi_1) * delta_0 + pi_1 * N(0, sigma_i^2)
where sigma_i^2 = sigma_0^2 * exp(g_i * theta_set) factorizes multiplicatively
across baseline annotations and gene-set indicators.

Outputs:
- Fold enrichment of heritability per variant in the gene set.
- Numerical Hessian-based finite-sample standard errors wrapped in an
  Oai265-B ``CertificationInterval``.
- AIC difference vs. the baseline model (resolving <10-gene pathways
  underpowered in MAGMA competitive linear regression).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats

from enter_magma._compat import Lifted, MissingReason, PValue
from enter_magma.contracts.schemas import CertificationInterval


@dataclass(frozen=True)
class GSAMiXeRResult:
    """Univariate GSA-MiXeR fold-enrichment and AIC model comparison output."""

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
    """Central-difference numerical Hessian matrix for standard error estimation."""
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
    """Fit univariate GSA-MiXeR fold enrichment, Hessian SEs, Oai265-B interval, and AIC."""
    z = np.asarray(z_scores, dtype=float).ravel()
    ld = np.asarray(ld_scores, dtype=float).ravel()
    mask = np.asarray(in_gene_set, dtype=bool).ravel()

    if z.size == 0 or ld.size != z.size or mask.size != z.size or int(np.sum(mask)) == 0:
        reason = MissingReason.EMPTY_INTERSECTION
        return GSAMiXeRResult(
            pathway_id=pathway_id,
            n_genes_in_set=int(n_genes_in_set),
            n_snps_in_set=int(np.sum(mask)) if mask.size == z.size else 0,
            fold_enrichment=Lifted.missing(reason, pathway_id=pathway_id),
            fold_enrichment_se=Lifted.missing(reason, pathway_id=pathway_id),
            cert_interval=CertificationInterval.from_estimate(float("nan"), float("nan"), n_ld=n_ld),
            pi1_estimate=Lifted.missing(reason),
            sigma0_sq_estimate=Lifted.missing(reason),
            aic_full=Lifted.missing(reason),
            aic_baseline=Lifted.missing(reason),
            delta_aic=Lifted.missing(reason),
            lrt_p_value=PValue.missing(reason),
        )

    valid = np.isfinite(z) & np.isfinite(ld) & (ld > 0.0)
    z2 = z[valid] ** 2
    ld_v = ld[valid]
    m_v = mask[valid]
    n_set = int(np.sum(m_v))
    if n_set == 0 or z2.size < 10:
        reason = MissingReason.UNDERPOWERED
        return GSAMiXeRResult(
            pathway_id=pathway_id,
            n_genes_in_set=int(n_genes_in_set),
            n_snps_in_set=n_set,
            fold_enrichment=Lifted.missing(reason, n_snps_in_set=n_set),
            fold_enrichment_se=Lifted.missing(reason, n_snps_in_set=n_set),
            cert_interval=CertificationInterval.from_estimate(float("nan"), float("nan"), n_ld=n_ld),
            pi1_estimate=Lifted.missing(reason),
            sigma0_sq_estimate=Lifted.missing(reason),
            aic_full=Lifted.missing(reason),
            aic_baseline=Lifted.missing(reason),
            delta_aic=Lifted.missing(reason),
            lrt_p_value=PValue.missing(reason),
        )

    # Moment-matched initialization so L-BFGS-B avoids flat pi1 -> 0 boundary
    bg_excess = max(float(np.mean(z2[~m_v]) - 1.0), 0.05) if int(np.sum(~m_v)) > 0 else 0.2
    sig0_init = bg_excess / max(float(n_gwas) * float(np.mean(ld_v)), 1.0)
    log_sig0_init = max(-20.0, min(-2.0, math.log(max(sig0_init, 1e-10))))
    set_excess = max(float(np.mean(z2[m_v]) - 1.0), 0.05)
    log_fold_init = max(-2.0, min(5.0, math.log(max(set_excess / bg_excess, 0.1))))

    base_res = optimize.minimize(
        _mixture_neg_loglik,
        x0=np.array([-1.0, log_sig0_init]),
        args=(z2, ld_v, float(n_gwas), m_v, False),
        method="L-BFGS-B",
        bounds=[(-6.0, 2.0), (-20.0, -1.0)],
    )
    nll_base = float(base_res.fun)
    aic_base = 2.0 * 2.0 + 2.0 * nll_base

    full_res = optimize.minimize(
        _mixture_neg_loglik,
        x0=np.array([float(base_res.x[0]), float(base_res.x[1]), log_fold_init]),
        args=(z2, ld_v, float(n_gwas), m_v, True),
        method="L-BFGS-B",
        bounds=[(-6.0, 2.0), (-20.0, -1.0), (-4.0, 7.0)],
    )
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
    try:
        cov = np.linalg.pinv(H)
        var_log_fold = float(cov[2, 2])
        if var_log_fold > 0.0 and math.isfinite(var_log_fold):
            se_fold = fold_hat * math.sqrt(var_log_fold)
        else:
            se_fold = float("nan")
    except np.linalg.LinAlgError:
        se_fold = float("nan")

    lrt_stat = max(0.0, 2.0 * (nll_base - nll_full))
    lrt_p = float(stats.chi2.sf(lrt_stat, df=1.0))

    if math.isfinite(se_fold) and se_fold >= 0.0:
        se_lifted = Lifted.observed(float(se_fold))
        ci = CertificationInterval.from_estimate(fold_hat, se_fold, n_ld=n_ld, method="gsa_mixer_hessian_oai265b")
    else:
        se_lifted = Lifted.missing(MissingReason.SINGULAR_MATRIX, reason="non_psd_hessian")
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
        lrt_p_value=PValue.from_float(lrt_p),
    )
