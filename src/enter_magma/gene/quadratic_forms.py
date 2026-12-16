"""Stage 2: Multi-method weighted chi-square tail engine (MAG-403 / EM-340 to EM-343).

Supports:
- Exact single-component chi-square (closed-form reference)
- Exact equal-eigenvalue chi-square (closed-form reference)
- Liu-Tang-Zhang (2009) moment-matching approximation
- Controlled Imhof (1961) numerical characteristic-function inversion with
  explicit truncation bounds and convergence diagnostics (EM-341)
- Scale-invariant log-coordinate Lugannani-Rice saddlepoint approximation
  using u = -log(1 - 2 t lambda_max) for deep tails (EM-340)
- Monte Carlo simulation oracle (registered finite validation)
"""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import integrate, optimize, stats

from enter_magma._compat import Lifted, MissingReason, PValue


@dataclass(frozen=True)
class QuadraticFormDiagnostics:
    """Explicit numerical convergence & truncation diagnostics (EM-341)."""

    algorithm: str
    converged: bool
    truncation_bound: float | None = None
    integration_error: float | None = None
    approximation_used: bool = False
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QuadraticFormResult:
    """Structured output from the weighted chi-square tail engine (MAG-403 / EM-341)."""

    p_value: PValue
    log_p_value: Lifted[float]
    algorithm: str
    numerical_error: Lifted[float]
    approximation_status: str
    convergence_status: str
    diagnostics: QuadraticFormDiagnostics | None = None


def _imhof_truncation_upper(lam: np.ndarray, target_trunc: float = 1e-11) -> tuple[float, float]:
    """Compute a finite upper integration limit U and mathematical truncation bound (EM-341).

    Using |rho(u)| >= prod_j (1 + lam_j^2 u^2)^(1/4) >= (u * prod lam_j^(1/r))^(r/2),
    for r = len(lam) >= 2 the tail integral beyond U is bounded by
    (1 / pi) * int_U^inf du / (u * prod_j (lam_j * u)^(1/2))
      = 2 / (pi * r * prod_j sqrt(lam_j) * U^(r/2)).
    """
    r = int(lam.size)
    if r <= 1:
        return 1e5, float("nan")
    geom_sqrt = float(np.exp(0.5 * np.sum(np.log(lam))))
    # Solve 2 / (pi * r * geom_sqrt * U^(r/2)) <= target_trunc
    u_bound = (2.0 / (math.pi * r * geom_sqrt * target_trunc)) ** (2.0 / r)
    u_cap = min(max(u_bound, 50.0), 1e6)
    actual_trunc = 2.0 / (math.pi * r * geom_sqrt * (u_cap ** (0.5 * r)))
    return float(u_cap), float(actual_trunc)


def _imhof_sf(
    q_stat: float,
    lam: np.ndarray,
    *,
    limit: int = 250,
) -> tuple[float, float, float, bool]:
    """Controlled Imhof (1961) numerical inversion returning (p, int_err, trunc_bound, converged)."""
    u_max, trunc_bound = _imhof_truncation_upper(lam)

    def integrand(u: float) -> float:
        if u <= 0.0:
            return 0.0
        arg = lam * u
        theta = 0.5 * float(np.sum(np.arctan(arg))) - 0.5 * q_stat * u
        log_rho = 0.25 * float(np.sum(np.log1p(arg * arg)))
        if log_rho > 500.0:
            return 0.0
        return math.sin(theta) / (u * math.exp(log_rho))

    converged = True
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", integrate.IntegrationWarning)
        val, err = integrate.quad(integrand, 0.0, u_max, limit=limit, epsabs=1e-11, epsrel=1e-9)
        if any(issubclass(w.category, integrate.IntegrationWarning) for w in caught):
            converged = False

    p = 0.5 + val / math.pi
    int_err = float(err / math.pi)
    if not math.isfinite(p) or p < -1e-6 or p > 1.0 + 1e-6:
        converged = False
    return min(1.0, max(0.0, p)), int_err, trunc_bound, converged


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
    """Scale-invariant Lugannani-Rice saddlepoint using log-coordinate u = -log(1 - 2 t lam_max) (EM-340).

    Working in u > 0 with t = -expm1(-u) / (2 lam_max) eliminates scale-dependent
    boundary offsets and evaluates dominant denominators 1 - 2 t lam_j = exp(-u)
    directly without catastrophic cancellation.
    """
    lam_max = float(np.max(lam))
    if lam_max <= 0.0:
        return None
    # Scale-invariant normalization: lam_s = lam / lam_max in (0, 1], q_s = q_stat / lam_max
    lam_s = lam / lam_max
    q_s = float(q_stat) / lam_max
    mean_s = float(np.sum(lam_s))
    if q_s <= mean_s:
        return None

    # For each j: 1 - 2 t lam_j = 1 - lam_s_j * (1 - exp(-u)) = (1 - lam_s_j) + lam_s_j * exp(-u)
    one_minus_lam = 1.0 - lam_s

    def _denoms(u_coord: float) -> np.ndarray:
        e_neg_u = math.exp(-u_coord)
        return one_minus_lam + lam_s * e_neg_u

    def k_prime_u(u_coord: float) -> float:
        d = _denoms(u_coord)
        return float(np.sum(lam_s / d)) - q_s

    # Bracket u in (0, u_hi] dynamically (works even for q_s = 1e6!)
    u_lo = 0.0
    u_hi = 1.0
    while k_prime_u(u_hi) < 0.0 and u_hi < 60.0:
        u_hi *= 2.0
    if k_prime_u(u_hi) < 0.0:
        return None

    try:
        u_hat = optimize.brentq(k_prime_u, u_lo, u_hi, xtol=1e-13, rtol=1e-13, maxiter=250)
    except ValueError:
        return None

    t_s = -math.expm1(-u_hat) * 0.5
    d = _denoms(u_hat)
    # Exact log(d_j): for lam_s_j == 1, log(d_j) == -u_hat cleanly!
    log_d = np.where(one_minus_lam <= 0.0, -u_hat, np.log(d))
    k_val = -0.5 * float(np.sum(log_d))
    k_pp = 2.0 * float(np.sum((lam_s / d) ** 2))
    if not math.isfinite(k_pp) or k_pp <= 0.0:
        return None
    w_sq = 2.0 * (t_s * q_s - k_val)
    if not math.isfinite(w_sq) or w_sq <= 0.0:
        return None
    w = math.sqrt(w_sq)
    u_lr = t_s * math.sqrt(k_pp)
    if not math.isfinite(u_lr) or u_lr <= 1e-15:
        return None
    w_star = w + math.log(u_lr / w) / w
    if not math.isfinite(w_star):
        return None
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
    """Evaluate P(sum_j lam_j * chi2_1 >= q_stat) with method dispatch and log-p precision (EM-340..343)."""
    lam_raw = np.asarray(eigvals, dtype=float).ravel()
    if not math.isfinite(q_stat) or lam_raw.size == 0 or not np.all(np.isfinite(lam_raw)):
        return QuadraticFormResult(
            p_value=PValue.missing(MissingReason.NON_FINITE, detail="invalid_q_or_eigvals"),
            log_p_value=Lifted.missing(MissingReason.NON_FINITE, detail="invalid_q_or_eigvals"),
            algorithm=method,
            numerical_error=Lifted.missing(MissingReason.NON_FINITE),
            approximation_status="FAILED",
            convergence_status="FAILED",
            diagnostics=QuadraticFormDiagnostics(algorithm=method, converged=False, fallback_reason="invalid_input"),
        )
    if np.any(lam_raw < -1e-6):
        return QuadraticFormResult(
            p_value=PValue.missing(MissingReason.INVALID_CORRELATION_MATRIX, detail="negative_weights_rejected"),
            log_p_value=Lifted.missing(MissingReason.INVALID_CORRELATION_MATRIX, detail="negative_weights_rejected"),
            algorithm=method,
            numerical_error=Lifted.missing(MissingReason.INVALID_CORRELATION_MATRIX),
            approximation_status="REJECTED_NEGATIVE_WEIGHTS",
            convergence_status="REJECTED",
            diagnostics=QuadraticFormDiagnostics(algorithm=method, converged=False, fallback_reason="negative_eigenvalues"),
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
            diagnostics=QuadraticFormDiagnostics(algorithm=method, converged=False, fallback_reason="no_positive_eigvals"),
        )
    if q_stat <= 0.0:
        return QuadraticFormResult(
            p_value=PValue.from_float(1.0, log_p=0.0),
            log_p_value=Lifted.observed(0.0),
            algorithm="exact_boundary",
            numerical_error=Lifted.observed(0.0),
            approximation_status="EXACT",
            convergence_status="CONVERGED",
            diagnostics=QuadraticFormDiagnostics(algorithm="exact_boundary", converged=True, approximation_used=False),
        )

    if lam.size == 1:
        log_p = float(stats.chi2.logsf(q_stat / lam[0], df=1.0))
        return QuadraticFormResult(
            p_value=PValue.from_log_p(log_p),
            log_p_value=Lifted.observed(log_p),
            algorithm="exact_single_chi2",
            numerical_error=Lifted.observed(0.0),
            approximation_status="EXACT",
            convergence_status="CONVERGED",
            diagnostics=QuadraticFormDiagnostics(algorithm="exact_single_chi2", converged=True, approximation_used=False),
        )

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
            diagnostics=QuadraticFormDiagnostics(algorithm="exact_equal_chi2", converged=True, approximation_used=False),
        )

    if method == "imhof":
        p, int_err, trunc_b, conv = _imhof_sf(q_stat, lam)
        if not conv:
            return QuadraticFormResult(
                p_value=PValue.missing(MissingReason.NUMERICAL_TAIL_UNRESOLVED, detail="imhof_nonconvergent"),
                log_p_value=Lifted.missing(MissingReason.NUMERICAL_TAIL_UNRESOLVED, detail="imhof_nonconvergent"),
                algorithm="imhof_inversion",
                numerical_error=Lifted.observed(int_err),
                approximation_status="NUMERICAL_TAIL_UNRESOLVED",
                convergence_status="NONCONVERGENT",
                diagnostics=QuadraticFormDiagnostics(
                    algorithm="imhof_inversion",
                    converged=False,
                    truncation_bound=trunc_b,
                    integration_error=int_err,
                    approximation_used=False,
                    fallback_reason="imhof_integration_warning",
                ),
            )
        pv = PValue.from_float(p)
        return QuadraticFormResult(
            p_value=pv,
            log_p_value=pv.log_p,
            algorithm="imhof_inversion",
            numerical_error=Lifted.observed(int_err + (trunc_b if math.isfinite(trunc_b) else 0.0)),
            approximation_status="NUMERICAL_INVERSION",
            convergence_status="CONVERGED",
            diagnostics=QuadraticFormDiagnostics(
                algorithm="imhof_inversion",
                converged=True,
                truncation_bound=trunc_b,
                integration_error=int_err,
                approximation_used=False,
            ),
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
                diagnostics=QuadraticFormDiagnostics(algorithm="saddlepoint", converged=True, approximation_used=True),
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
            diagnostics=QuadraticFormDiagnostics(algorithm="monte_carlo_oracle", converged=True, approximation_used=True),
        )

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
                diagnostics=QuadraticFormDiagnostics(
                    algorithm="saddlepoint_deep_tail",
                    converged=True,
                    approximation_used=True,
                    fallback_reason="deep_tail_log_p_below_-30",
                ),
            )

    return QuadraticFormResult(
        p_value=PValue.from_log_p(log_p_liu),
        log_p_value=Lifted.observed(log_p_liu),
        algorithm="liu_moment_matching",
        numerical_error=Lifted.missing(MissingReason.NOT_PROVIDED, detail="moment_matching_approximation"),
        approximation_status="MOMENT_APPROXIMATION",
        convergence_status="CONVERGED",
        diagnostics=QuadraticFormDiagnostics(algorithm="liu_moment_matching", converged=True, approximation_used=True),
    )
