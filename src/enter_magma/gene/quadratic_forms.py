"""Stage 2: Multi-method weighted chi-square tail engine (MAG-403).

Supports:
- Exact single-component chi-square (closed-form reference)
- Exact equal-eigenvalue chi-square (closed-form reference)
- Liu-Tang-Zhang (2009) moment-matching approximation
- Imhof numerical characteristic-function inversion (independent reference)
- Saddlepoint tail approximation (for deep tails)
- Monte Carlo simulation oracle (registered finite validation)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import integrate, optimize, stats

from enter_magma._compat import Lifted, MissingReason, PValue


@dataclass(frozen=True)
class QuadraticFormResult:
    """Structured output from the weighted chi-square tail engine (MAG-403)."""

    p_value: PValue
    log_p_value: Lifted[float]
    algorithm: str
    numerical_error: Lifted[float]
    approximation_status: str
    convergence_status: str


def _imhof_sf(q_stat: float, lam: np.ndarray, *, limit: int = 200) -> tuple[float, float]:
    """Imhof (1961) numerical inversion of P(sum lam_j chi2_1 >= q_stat)."""
    def integrand(u: float) -> float:
        if u <= 0.0:
            return 0.0
        arg = lam * u
        theta = 0.5 * float(np.sum(np.arctan(arg))) - 0.5 * q_stat * u
        log_rho = 0.25 * float(np.sum(np.log1p(arg * arg)))
        if log_rho > 500.0:
            return 0.0
        return math.sin(theta) / (u * math.exp(log_rho))

    val, err = integrate.quad(integrand, 0.0, np.inf, limit=limit, epsabs=1e-10, epsrel=1e-8)
    p = 0.5 + val / math.pi
    return min(1.0, max(0.0, p)), float(err / math.pi)


def _liu_moment_matching(q_stat: float, lam: np.ndarray) -> tuple[float, float]:
    """Liu-Tang-Zhang (2009) moment-matching survival function and log_sf."""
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
        return 1.0, 0.0

    if delta <= 1e-12:
        log_p = float(stats.chi2.logsf(q_norm, df=l_df))
        p = float(stats.chi2.sf(q_norm, df=l_df))
    else:
        log_p = float(stats.ncx2.logsf(q_norm, df=l_df, nc=delta))
        p = float(stats.ncx2.sf(q_norm, df=l_df, nc=delta))
    return min(1.0, max(0.0, p)), min(0.0, log_p)


def _saddlepoint_sf(q_stat: float, lam: np.ndarray) -> tuple[float, float] | None:
    """Lugannani-Rice saddlepoint approximation for P(sum lam_j chi2_1 >= q_stat)."""
    mean_q = float(np.sum(lam))
    if q_stat <= mean_q:
        return None
    t_max = 0.5 / float(np.max(lam)) - 1e-9

    def k_prime(t: float) -> float:
        return float(np.sum(lam / (1.0 - 2.0 * t * lam))) - q_stat

    try:
        t_hat = optimize.brentq(k_prime, 0.0, t_max, xtol=1e-12, maxiter=200)
    except ValueError:
        return None

    k_val = -0.5 * float(np.sum(np.log1p(-2.0 * t_hat * lam)))
    k_pp = 2.0 * float(np.sum((lam / (1.0 - 2.0 * t_hat * lam)) ** 2))
    if k_pp <= 0.0:
        return None
    w_sq = 2.0 * (t_hat * q_stat - k_val)
    if w_sq <= 0.0:
        return None
    w = math.sqrt(w_sq)
    u = t_hat * math.sqrt(k_pp)
    if u <= 1e-12:
        return None
    w_star = w + math.log(u / w) / w
    log_p = float(stats.norm.logsf(w_star))
    p = float(stats.norm.sf(w_star))
    return min(1.0, max(0.0, p)), min(0.0, log_p)


def evaluate_weighted_chi2(
    q_stat: float,
    eigvals: np.ndarray,
    *,
    method: str = "auto",
    n_mc: int = 20_000,
    seed: int = 42,
) -> QuadraticFormResult:
    """Evaluate P(sum_j lam_j * chi2_1 >= q_stat) with method dispatch and log-p precision (MAG-403)."""
    lam_raw = np.asarray(eigvals, dtype=float).ravel()
    if not math.isfinite(q_stat) or lam_raw.size == 0 or not np.all(np.isfinite(lam_raw)):
        return QuadraticFormResult(
            p_value=PValue.missing(MissingReason.NON_FINITE, detail="invalid_q_or_eigvals"),
            log_p_value=Lifted.missing(MissingReason.NON_FINITE, detail="invalid_q_or_eigvals"),
            algorithm=method,
            numerical_error=Lifted.missing(MissingReason.NON_FINITE),
            approximation_status="FAILED",
            convergence_status="FAILED",
        )
    if np.any(lam_raw < -1e-6):
        return QuadraticFormResult(
            p_value=PValue.missing(MissingReason.INVALID_CORRELATION_MATRIX, detail="negative_weights_rejected"),
            log_p_value=Lifted.missing(MissingReason.INVALID_CORRELATION_MATRIX, detail="negative_weights_rejected"),
            algorithm=method,
            numerical_error=Lifted.missing(MissingReason.INVALID_CORRELATION_MATRIX),
            approximation_status="REJECTED_NEGATIVE_WEIGHTS",
            convergence_status="REJECTED",
        )

    lam = lam_raw[lam_raw > 1e-12]
    if lam.size == 0:
        return QuadraticFormResult(
            p_value=PValue.missing(MissingReason.SINGULAR_MATRIX, detail="no_positive_eigvals"),
            log_p_value=Lifted.missing(MissingReason.SINGULAR_MATRIX, detail="no_positive_eigvals"),
            algorithm=method,
            numerical_error=Lifted.missing(MissingReason.SINGULAR_MATRIX),
            approximation_status="FAILED",
            convergence_status="FAILED",
        )
    if q_stat <= 0.0:
        return QuadraticFormResult(
            p_value=PValue.from_float(1.0, log_p=0.0),
            log_p_value=Lifted.observed(0.0),
            algorithm="exact_boundary",
            numerical_error=Lifted.observed(0.0),
            approximation_status="EXACT",
            convergence_status="CONVERGED",
        )

    # Exact single-component chi-square
    if lam.size == 1:
        log_p = float(stats.chi2.logsf(q_stat / lam[0], df=1.0))
        return QuadraticFormResult(
            p_value=PValue.from_log_p(log_p),
            log_p_value=Lifted.observed(log_p),
            algorithm="exact_single_chi2",
            numerical_error=Lifted.observed(0.0),
            approximation_status="EXACT",
            convergence_status="CONVERGED",
        )

    # Exact equal-eigenvalue chi-square
    if float(np.max(lam) - np.min(lam)) <= 1e-10 * float(np.max(lam)):
        c = float(np.mean(lam))
        log_p = float(stats.chi2.logsf(q_stat / c, df=float(lam.size)))
        return QuadraticFormResult(
            p_value=PValue.from_log_p(log_p),
            log_p_value=Lifted.observed(log_p),
            algorithm="exact_equal_chi2",
            numerical_error=Lifted.observed(0.0),
            approximation_status="EXACT",
            convergence_status="CONVERGED",
        )

    if method == "imhof":
        p, err = _imhof_sf(q_stat, lam)
        pv = PValue.from_float(p)
        return QuadraticFormResult(
            p_value=pv,
            log_p_value=pv.log_p,
            algorithm="imhof_inversion",
            numerical_error=Lifted.observed(err),
            approximation_status="NUMERICAL_INVERSION",
            convergence_status="CONVERGED",
        )

    if method == "saddlepoint":
        sp = _saddlepoint_sf(q_stat, lam)
        if sp is not None:
            _, log_p = sp
            return QuadraticFormResult(
                p_value=PValue.from_log_p(log_p),
                log_p_value=Lifted.observed(log_p),
                algorithm="saddlepoint",
                numerical_error=Lifted.missing(MissingReason.NOT_PROVIDED, detail="asymptotic_approximation"),
                approximation_status="SADDLEPOINT_APPROXIMATION",
                convergence_status="CONVERGED",
            )

    if method == "monte_carlo":
        rng = np.random.default_rng(seed)
        draws = rng.chisquare(df=1.0, size=(n_mc, lam.size)) @ lam
        exc = int(np.sum(draws >= q_stat))
        p = float((1 + exc) / (n_mc + 1))
        se = math.sqrt(p * (1.0 - p) / float(n_mc + 1))
        return QuadraticFormResult(
            p_value=PValue.from_float(p),
            log_p_value=Lifted.observed(math.log(p)),
            algorithm="monte_carlo_oracle",
            numerical_error=Lifted.observed(se),
            approximation_status="SIMULATION_ORACLE",
            convergence_status="CONVERGED",
        )

    # Auto / Liu-Tang-Zhang with saddlepoint fallback for extreme tails
    p_liu, log_p_liu = _liu_moment_matching(q_stat, lam)
    if method == "auto" and log_p_liu < -30.0:
        sp = _saddlepoint_sf(q_stat, lam)
        if sp is not None:
            _, log_p_sp = sp
            return QuadraticFormResult(
                p_value=PValue.from_log_p(log_p_sp),
                log_p_value=Lifted.observed(log_p_sp),
                algorithm="saddlepoint_deep_tail",
                numerical_error=Lifted.missing(MissingReason.NOT_PROVIDED, detail="asymptotic_tail"),
                approximation_status="SADDLEPOINT_APPROXIMATION",
                convergence_status="CONVERGED",
            )

    return QuadraticFormResult(
        p_value=PValue.from_log_p(log_p_liu),
        log_p_value=Lifted.observed(log_p_liu),
        algorithm="liu_moment_matching",
        numerical_error=Lifted.missing(MissingReason.NOT_PROVIDED, detail="moment_matching_approximation"),
        approximation_status="MOMENT_APPROXIMATION",
        convergence_status="CONVERGED",
    )
