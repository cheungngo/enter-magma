"""Dual-backend ENTER-SIS 2.1 compatibility layer.

Delegates to ``enter-core>=2.1.0`` and sibling repositories (``enter-coloc``,
``enter-ldsc``, ``enter-twas``, ``cgr-enter``) when installed, catching only
``ImportError`` so runtime errors or version mismatches are never silently
swallowed. Provides mathematically identical standalone implementations when
running without optional extras, and records operation-level ``ExecutionWitness``
provenance (MAG-104).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Final, Generic, Mapping, Sequence, TypeVar

import numpy as np

T = TypeVar("T")

BAR_INCREMENT: Final[int] = 0
MIN_ENTER_CORE_VERSION: Final[str] = "2.1.0"
MIN_SIBLING_VERSIONS: Final[dict[str, str]] = {
    "enter_core": "2.1.0",
    "cgr_enter": "8.1.0",
    "enter_twas": "3.1.0",
    "enter_coloc": "3.1.0",
    "enter_ldsc": "3.0.0",
}


def parse_version_key(version_str: str) -> tuple[tuple[int, ...], int, int]:
    """Standards-aware PEP 440 version comparison key.

    Uses ``packaging.version.Version`` when installed; otherwise parses
    major.minor.patch and prerelease/dev tags deterministically so prereleases
    sort strictly below their corresponding final release.
    """
    try:
        from packaging.version import Version  # type: ignore[import-not-found]

        v = Version(version_str)
        pre_rank = 0
        pre_num = 0
        if v.is_devrelease:
            pre_rank = -2
            pre_num = int(v.dev or 0)
        elif v.is_prerelease and v.pre is not None:
            pre_rank = -1
            pre_num = int(v.pre[1])
        return (tuple(v.release), pre_rank, pre_num)
    except Exception:
        pass

    base = version_str.split("+", 1)[0].strip()
    m = re.match(r"^(\d+(?:\.\d+)*)(?:[-.]?(dev|a|alpha|b|beta|rc)(\d*))?", base, re.IGNORECASE)
    if not m:
        return ((0, 0, 0), -3, 0)
    nums = tuple(int(p) for p in m.group(1).split("."))
    while len(nums) < 3:
        nums = nums + (0,)
    tag = (m.group(2) or "").lower()
    tag_num = int(m.group(3)) if m.group(3) else 0
    if not tag:
        return (nums, 0, 0)
    if tag == "dev":
        return (nums, -2, tag_num)
    tag_order = {"a": -1, "alpha": -1, "b": -1, "beta": -1, "rc": -1}
    return (nums, tag_order.get(tag, -1), tag_num)


def version_satisfies(installed: str, minimum: str) -> bool:
    """Return True iff ``installed`` >= ``minimum`` under PEP 440 ordering."""
    return parse_version_key(installed) >= parse_version_key(minimum)


class ExperimentalWarning(UserWarning):
    """Emitted whenever an ADR-005 quarantined experimental routine is invoked."""


class ExecutionState(str, Enum):
    """Operation-level backend execution states (MAG-104)."""

    NOT_INSTALLED = "NOT_INSTALLED"
    INSTALLED = "INSTALLED"
    VERSION_COMPATIBLE = "VERSION_COMPATIBLE"
    CAPABILITY_RESOLVED = "CAPABILITY_RESOLVED"
    DISPATCHED = "DISPATCHED"
    EXECUTED = "EXECUTED"
    VALIDATED = "VALIDATED"
    REFERENCE_COMPARED = "REFERENCE_COMPARED"


@dataclass(frozen=True)
class ExecutionWitness:
    """Auditable operation-level execution witness (MAG-104)."""

    operation: str
    requested_backend: str
    resolved_backend: str
    implementation_version: str
    execution_status: ExecutionState
    fallback_used: bool
    input_digest: str
    output_digest: str
    notes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["execution_status"] = self.execution_status.value
        return d


def digest_payload(obj: Any) -> str:
    """Compute a deterministic SHA-256 digest of inputs/outputs for execution witnesses."""
    h = hashlib.sha256()
    if isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        h.update(f"ndarray:{arr.dtype.str}:{arr.shape}:".encode("utf-8"))
        h.update(arr.tobytes())
    else:
        raw = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
        h.update(raw)
    return f"sha256:{h.hexdigest()}"


class MissingReason(str, Enum):
    """Typed missingness provenance (enforces MISS != 0.0; MAG-103)."""

    NOT_PROVIDED = "NOT_PROVIDED"
    NON_FINITE = "NON_FINITE"
    UNDERPOWERED = "UNDERPOWERED"
    RANK_DEFICIENT = "RANK_DEFICIENT"
    SINGULAR_MATRIX = "SINGULAR_MATRIX"
    BUILD_MISMATCH = "BUILD_MISMATCH"
    PALINDROMIC_AMBIGUOUS = "PALINDROMIC_AMBIGUOUS"
    MISSING_PANEL = "MISSING_PANEL"
    LOCO_VIOLATION = "LOCO_VIOLATION"
    EMPTY_INTERSECTION = "EMPTY_INTERSECTION"
    # MAG-103 expanded missingness vocabulary
    INVALID_CORRELATION_MATRIX = "INVALID_CORRELATION_MATRIX"
    LD_REFERENCE_MISMATCH = "LD_REFERENCE_MISMATCH"
    MISSING_ANNOTATION = "MISSING_ANNOTATION"
    UNSCREENED_ANNOTATION = "UNSCREENED_ANNOTATION"
    NO_ELIGIBLE_CONTROLS = "NO_ELIGIBLE_CONTROLS"
    UNIDENTIFIABLE_VARIANCE = "UNIDENTIFIABLE_VARIANCE"
    OPTIMIZER_FAILED = "OPTIMIZER_FAILED"
    BOUNDARY_SOLUTION = "BOUNDARY_SOLUTION"
    UNVERIFIED_BACKEND = "UNVERIFIED_BACKEND"
    INSUFFICIENT_NULL_SUPPORT = "INSUFFICIENT_NULL_SUPPORT"
    UNRESOLVED_GENE_ID = "UNRESOLVED_GENE_ID"
    INSUFFICIENT_DONORS = "INSUFFICIENT_DONORS"


@dataclass(frozen=True)
class Lifted(Generic[T]):
    """Witness-carrying lifted value preventing silent coercion of missingness to 0.0."""

    value: T | None
    is_missing: bool
    reason: MissingReason | None = None
    witness: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def observed(cls, value: T) -> Lifted[T]:
        if isinstance(value, (int, float, np.floating, np.integer)) and not isinstance(value, bool):
            if not math.isfinite(float(value)):
                return cls.missing(MissingReason.NON_FINITE, detail="non_finite_numeric", observed=str(value))
        return cls(value=value, is_missing=False, reason=None, witness={})

    @classmethod
    def missing(cls, reason: MissingReason | str, /, **witness: Any) -> Lifted[Any]:
        """Construct a typed missing value with standard witness metadata.

        ``reason`` is positional-only so witness keys (preferably ``detail``,
        ``source``, ``operation``, ``expected``, ``observed``, ``sample_count``,
        ``required_count``) can never trigger duplicate-argument ``TypeError``.
        """
        r = reason if isinstance(reason, MissingReason) else MissingReason(str(reason))
        return cls(value=None, is_missing=True, reason=r, witness=dict(witness))

    def unwrap(self) -> T:
        if self.is_missing or self.value is None:
            raise ValueError(
                f"Cannot unwrap missing Lifted value (reason={self.reason}, witness={self.witness})"
            )
        return self.value

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "is_missing": self.is_missing,
            "reason": self.reason.value if self.reason is not None else None,
            "witness": dict(self.witness),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Lifted[Any]:
        if bool(payload.get("is_missing", False)):
            r_raw = payload.get("reason", MissingReason.NOT_PROVIDED.value)
            return cls.missing(MissingReason(str(r_raw)), **dict(payload.get("witness", {})))
        return cls.observed(payload.get("value"))

    def __bool__(self) -> bool:
        raise TypeError("Lifted[T] cannot be coerced to bool; check .is_missing explicitly.")


class ProbabilityPrecisionStatus(str, Enum):
    """Explicit tail precision semantics (MAG-404)."""

    EXACT_ZERO = "EXACT_ZERO"
    NUMERICAL_UNDERFLOW = "NUMERICAL_UNDERFLOW"
    CENSORED_BELOW_REPORTING_THRESHOLD = "CENSORED_BELOW_REPORTING_THRESHOLD"
    LOG_PROBABILITY_AVAILABLE = "LOG_PROBABILITY_AVAILABLE"
    PROBABILITY_UNAVAILABLE = "PROBABILITY_UNAVAILABLE"


@dataclass(frozen=True)
class PValue:
    """Validated p-value in [0, 1] with optional log-space representation (MAG-404)."""

    raw: Lifted[float]
    log_p: Lifted[float] = field(default_factory=lambda: Lifted.missing(MissingReason.NOT_PROVIDED, detail="log_p_not_supplied"))
    precision_status: ProbabilityPrecisionStatus = ProbabilityPrecisionStatus.LOG_PROBABILITY_AVAILABLE

    @classmethod
    def from_float(cls, p: float, *, log_p: float | None = None) -> PValue:
        if not isinstance(p, (int, float, np.floating)) or isinstance(p, bool):
            return cls(
                Lifted.missing(MissingReason.NON_FINITE, detail="non_numeric_p", observed=repr(p)),
                log_p=Lifted.missing(MissingReason.NON_FINITE, detail="non_numeric_p"),
                precision_status=ProbabilityPrecisionStatus.PROBABILITY_UNAVAILABLE,
            )
        pf = float(p)
        if not math.isfinite(pf) or pf < 0.0 or pf > 1.0:
            return cls(
                Lifted.missing(MissingReason.NON_FINITE, detail="out_of_range_p", observed=pf),
                log_p=Lifted.missing(MissingReason.NON_FINITE, detail="out_of_range_p"),
                precision_status=ProbabilityPrecisionStatus.PROBABILITY_UNAVAILABLE,
            )
        if log_p is not None and math.isfinite(log_p) and log_p <= 0.0:
            lp_lifted = Lifted.observed(float(log_p))
            status = (
                ProbabilityPrecisionStatus.NUMERICAL_UNDERFLOW
                if pf == 0.0 and log_p < -700.0
                else ProbabilityPrecisionStatus.LOG_PROBABILITY_AVAILABLE
            )
        elif pf > 0.0:
            lp_lifted = Lifted.observed(math.log(pf))
            status = ProbabilityPrecisionStatus.LOG_PROBABILITY_AVAILABLE
        else:
            lp_lifted = Lifted.missing(MissingReason.NON_FINITE, detail="exact_zero_or_underflow_p")
            status = ProbabilityPrecisionStatus.EXACT_ZERO
        return cls(Lifted.observed(pf), log_p=lp_lifted, precision_status=status)

    @classmethod
    def from_log_p(cls, log_p: float) -> PValue:
        """Construct a PValue from natural log(p) <= 0 without losing deep-tail resolution."""
        if not isinstance(log_p, (int, float, np.floating)) or isinstance(log_p, bool):
            return cls.missing(MissingReason.NON_FINITE, detail="non_numeric_log_p")
        lpf = float(log_p)
        if not math.isfinite(lpf) or lpf > 1e-12:
            return cls.missing(MissingReason.NON_FINITE, detail="invalid_log_p", observed=lpf)
        lpf = min(0.0, lpf)
        pf = math.exp(lpf) if lpf > -745.0 else 0.0
        status = (
            ProbabilityPrecisionStatus.NUMERICAL_UNDERFLOW
            if pf == 0.0
            else ProbabilityPrecisionStatus.LOG_PROBABILITY_AVAILABLE
        )
        return cls(
            raw=Lifted.observed(min(1.0, max(0.0, pf))),
            log_p=Lifted.observed(lpf),
            precision_status=status,
        )

    @classmethod
    def missing(cls, reason: MissingReason, /, **witness: Any) -> PValue:
        return cls(
            Lifted.missing(reason, **witness),
            log_p=Lifted.missing(reason, **witness),
            precision_status=ProbabilityPrecisionStatus.PROBABILITY_UNAVAILABLE,
        )

    @property
    def is_missing(self) -> bool:
        return self.raw.is_missing

    @property
    def value(self) -> float:
        return self.raw.unwrap()

    @property
    def neg_log10(self) -> Lifted[float]:
        """Return -log10(p) using exact log_p when available."""
        if self.is_missing:
            return Lifted.missing(self.raw.reason or MissingReason.NOT_PROVIDED, detail="missing_p_for_neg_log10")
        if not self.log_p.is_missing:
            return Lifted.observed(-self.log_p.unwrap() / math.log(10.0))
        if self.value > 0.0:
            return Lifted.observed(-math.log10(self.value))
        return Lifted.missing(MissingReason.NON_FINITE, detail="exact_zero_without_log_p")


@dataclass(frozen=True)
class ExperimentalResult(Generic[T]):
    """ADR-005 quarantine wrapper: cannot promote certified ledger tiers."""

    payload: T
    method: str
    adr: str = "ADR-005"
    promotable: bool = False
    warnings_issued: tuple[str, ...] = ()


class SemanticRegistry:
    """Registry tracking ENTER-SIS 2.1 claim identifiers and stage contracts."""

    def __init__(self) -> None:
        self._entries: dict[str, dict[str, Any]] = {}

    def register(self, key: str, metadata: Mapping[str, Any]) -> None:
        self._entries[key] = dict(metadata)

    def get(self, key: str) -> dict[str, Any] | None:
        return self._entries.get(key)

    def keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._entries.keys()))


def _standalone_acat_array(
    pvalues: Sequence[float] | np.ndarray,
    weights: Sequence[float] | np.ndarray | None = None,
) -> Lifted[float]:
    """Cauchy combination test (Liu & Xie 2020) with exact tiny-p tail and p=1 protection."""
    arr = np.asarray(pvalues, dtype=float).ravel()
    if arr.size == 0:
        return Lifted.missing(MissingReason.EMPTY_INTERSECTION, sample_count=0)
    if not np.all(np.isfinite(arr)) or np.any((arr < 0.0) | (arr > 1.0)):
        return Lifted.missing(MissingReason.NON_FINITE, detail="invalid_pvalues", sample_count=int(arr.size))

    if weights is None:
        w = np.full(arr.size, 1.0 / arr.size, dtype=float)
    else:
        w = np.asarray(weights, dtype=float).ravel()
        if w.size != arr.size or not np.all(np.isfinite(w)) or np.any(w < 0.0):
            return Lifted.missing(MissingReason.NON_FINITE, detail="invalid_weights")
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            return Lifted.missing(MissingReason.NON_FINITE, detail="zero_weight_sum")
        w = w / w_sum

    if np.any(arr == 0.0):
        return Lifted.observed(0.0)

    p_eff = np.where(arr >= 1.0 - 1e-4, 1.0 - 1e-4, arr)
    is_small = p_eff < 1e-15
    t_terms = np.empty_like(p_eff)
    t_terms[~is_small] = np.tan((0.5 - p_eff[~is_small]) * math.pi)
    t_terms[is_small] = 1.0 / (p_eff[is_small] * math.pi)

    cct_stat = float(np.sum(w * t_terms))
    if cct_stat > 1e15:
        p_out = (1.0 / cct_stat) / math.pi
    else:
        p_out = 0.5 - math.atan(cct_stat) / math.pi
    p_out = min(1.0, max(0.0, p_out))
    return Lifted.observed(float(p_out))


def _standalone_bh_fdr_array(pvalues: Sequence[float] | np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR q-values preserving NaN for missing entries."""
    arr = np.asarray(pvalues, dtype=float)
    out = np.full(arr.shape, np.nan, dtype=float)
    valid_mask = np.isfinite(arr) & (arr >= 0.0) & (arr <= 1.0)
    m = int(np.sum(valid_mask))
    if m == 0:
        return out
    valid_p = arr[valid_mask]
    order = np.argsort(valid_p, kind="mergesort")
    ranked = valid_p[order]
    ranks = np.arange(1, m + 1, dtype=float)
    q = ranked * (m / ranks)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(m)
    out[valid_mask] = q[inv_order]
    return out


# Optional enter-core >= 2.1.0 delegation (strictly ImportError-scoped, capability-checked)
_ENTER_CORE_INSTALLED = False
_ENTER_CORE_COMPATIBLE = False
_ENTER_CORE_VERSION: str | None = None
_CORE_ACAT = None
_CORE_BH_FDR = None

try:
    import enter_core as _ec  # type: ignore[import-not-found]

    _ENTER_CORE_INSTALLED = True
    _ENTER_CORE_VERSION = str(getattr(_ec, "__version__", "0.0.0"))
    if version_satisfies(_ENTER_CORE_VERSION, MIN_ENTER_CORE_VERSION):
        _ENTER_CORE_COMPATIBLE = True
        _study_stats = getattr(_ec, "study_stats", None)
        if _study_stats is not None:
            _CORE_ACAT = getattr(_study_stats, "acat_array", None)
            _CORE_BH_FDR = getattr(_study_stats, "bh_fdr_array", None)
except ImportError:
    pass

_ENTER_CORE_AVAILABLE = _ENTER_CORE_COMPATIBLE and (_CORE_ACAT is not None or _CORE_BH_FDR is not None)


def acat_array_with_witness(
    pvalues: Sequence[float] | np.ndarray,
    weights: Sequence[float] | np.ndarray | None = None,
    *,
    require_core: bool = False,
) -> tuple[Lifted[float], ExecutionWitness]:
    """Cauchy combination test returning both Lifted result and ExecutionWitness (MAG-104)."""
    in_digest = digest_payload({"pvalues": np.asarray(pvalues, dtype=float).tolist(), "weights": None if weights is None else np.asarray(weights, dtype=float).tolist()})
    if require_core and _CORE_ACAT is None:
        raise RuntimeError(
            f"Requested enter-core>= {MIN_ENTER_CORE_VERSION} for combine.acat, "
            f"but capability is unavailable (installed={_ENTER_CORE_INSTALLED}, version={_ENTER_CORE_VERSION})."
        )
    if _CORE_ACAT is not None:
        res = _CORE_ACAT(pvalues, weights=weights) if weights is not None else _CORE_ACAT(pvalues)
        if isinstance(res, Lifted):
            lifted = res
        elif hasattr(res, "is_missing"):
            if res.is_missing:
                lifted = Lifted.missing(MissingReason.NON_FINITE, source="enter_core")
            else:
                lifted = Lifted.observed(float(res.unwrap()))
        else:
            lifted = Lifted.observed(float(res))
        witness = ExecutionWitness(
            operation="combine.acat",
            requested_backend="enter-core",
            resolved_backend="enter-core",
            implementation_version=_ENTER_CORE_VERSION or "unknown",
            execution_status=ExecutionState.EXECUTED,
            fallback_used=False,
            input_digest=in_digest,
            output_digest=digest_payload(lifted.to_dict()),
        )
        return lifted, witness

    lifted = _standalone_acat_array(pvalues, weights=weights)
    witness = ExecutionWitness(
        operation="combine.acat",
        requested_backend="enter-core" if _ENTER_CORE_INSTALLED else "standalone",
        resolved_backend="enter-magma.standalone",
        implementation_version="2.0.0",
        execution_status=ExecutionState.EXECUTED,
        fallback_used=_ENTER_CORE_INSTALLED,
        input_digest=in_digest,
        output_digest=digest_payload(lifted.to_dict()),
    )
    return lifted, witness


def acat_array(
    pvalues: Sequence[float] | np.ndarray,
    weights: Sequence[float] | np.ndarray | None = None,
) -> Lifted[float]:
    """Cauchy combination test delegating to enter-core>=2.1.0 when capability is resolved."""
    res, _ = acat_array_with_witness(pvalues, weights=weights)
    return res


def bh_fdr_array(pvalues: Sequence[float] | np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR delegating to enter-core>=2.1.0 when capability is resolved."""
    if _CORE_BH_FDR is not None:
        return np.asarray(_CORE_BH_FDR(pvalues), dtype=float)
    return _standalone_bh_fdr_array(pvalues)


def _probe_sibling_detail(module_name: str) -> dict[str, Any]:
    min_ver = MIN_SIBLING_VERSIONS.get(module_name, "0.0.0")
    try:
        mod = __import__(module_name)
        ver = str(getattr(mod, "__version__", "0.0.0"))
        compat = version_satisfies(ver, min_ver)
        state = ExecutionState.VERSION_COMPATIBLE if compat else ExecutionState.INSTALLED
        return {
            "installed": True,
            "version": ver,
            "min_version": min_ver,
            "version_compatible": compat,
            "state": state.value,
        }
    except ImportError:
        return {
            "installed": False,
            "version": None,
            "min_version": min_ver,
            "version_compatible": False,
            "state": ExecutionState.NOT_INSTALLED.value,
        }


def backend_info() -> dict[str, Any]:
    """Return operation-level backend and sibling-bridge capability report (MAG-104)."""
    siblings_detail = {
        name: _probe_sibling_detail(name)
        for name in ("enter_coloc", "enter_ldsc", "enter_twas", "cgr_enter")
    }
    return {
        "enter_core_installed": _ENTER_CORE_INSTALLED,
        "enter_core_compatible": _ENTER_CORE_COMPATIBLE,
        "enter_core_wired": _ENTER_CORE_AVAILABLE,
        "enter_core_version": _ENTER_CORE_VERSION,
        "min_enter_core_version": MIN_ENTER_CORE_VERSION,
        "capabilities": {
            "combine.acat": (
                ExecutionState.CAPABILITY_RESOLVED.value
                if _CORE_ACAT is not None
                else ExecutionState.NOT_INSTALLED.value
            ),
            "combine.bh_fdr": (
                ExecutionState.CAPABILITY_RESOLVED.value
                if _CORE_BH_FDR is not None
                else ExecutionState.NOT_INSTALLED.value
            ),
        },
        "siblings": {k: v["version"] for k, v in siblings_detail.items()},
        "siblings_detail": siblings_detail,
        "bar_increment": BAR_INCREMENT,
    }
