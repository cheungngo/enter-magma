"""Dual-backend ENTER-SIS 2.1 compatibility layer (v3.0.0).

Implements EM-301 through EM-305:
- Explicit submodule import via ``importlib.import_module("enter_core.study_stats")``
  rather than ``getattr(enter_core, "study_stats", None)`` (EM-301).
- Versioned result adapters for structured ``ArrayACATResult`` / ``ArrayBHResult``
  returns preserving typed missingness and log-probabilities (EM-302).
- Operation-level ``CapabilityStatus`` state machine separating installed,
  compatible, wired, probe-executed, and study-executed states (EM-303).
- Standards-compliant PEP 440 version comparison via ``packaging.version.Version``
  with explicit ``VERSION_UNPARSEABLE`` handling (EM-305).
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import math
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Final, Generic, Mapping, Sequence, TypeVar

import numpy as np
from packaging.version import InvalidVersion, Version

T = TypeVar("T")

PACKAGE_VERSION: Final[str] = "3.0.0"
BAR_INCREMENT: Final[int] = 0
MIN_ENTER_CORE_VERSION: Final[str] = "2.1.0"
MIN_SIBLING_VERSIONS: Final[dict[str, str]] = {
    "enter_core": "2.1.0",
    "cgr_enter": "8.1.0",
    "enter_twas": "3.1.0",
    "enter_coloc": "3.1.0",
    "enter_ldsc": "3.0.0",
}


class VersionUnparseableError(ValueError):
    """Raised when a package version string is not valid PEP 440 (EM-305)."""

    code: Final[str] = "VERSION_UNPARSEABLE"


class CoreAdapterError(RuntimeError):
    """Raised when a resolved enter-core callable returns an unsupported schema (EM-302)."""


def parse_version_strict(version_str: str) -> Version:
    """Parse a PEP 440 version string strictly using ``packaging.version.Version`` (EM-305)."""
    if not isinstance(version_str, str) or not version_str.strip():
        raise VersionUnparseableError(f"VERSION_UNPARSEABLE: {version_str!r}")
    try:
        return Version(version_str.strip())
    except InvalidVersion as exc:
        raise VersionUnparseableError(f"VERSION_UNPARSEABLE: {version_str!r}") from exc


def parse_version_key(version_str: str) -> Version:
    """Return a PEP 440 ``packaging.version.Version`` object for ordering (EM-305)."""
    return parse_version_strict(version_str)


def version_satisfies(
    installed: str,
    minimum: str,
    *,
    allow_prerelease: bool = True,
) -> bool:
    """Return True iff ``installed`` >= ``minimum`` under PEP 440 ordering (EM-305).

    Invalid version strings return ``False`` (never fabricated into a valid version)
    unless ``parse_version_strict`` is called directly.
    """
    try:
        v_inst = parse_version_strict(installed)
        v_min = parse_version_strict(minimum)
    except VersionUnparseableError:
        return False
    if not allow_prerelease and (v_inst.is_prerelease or v_inst.is_devrelease):
        return False
    return v_inst >= v_min


class ExperimentalWarning(UserWarning):
    """Emitted whenever an ADR-005 quarantined experimental routine is invoked."""


class CoreDiscoveryStatus(str, Enum):
    """Granular backend resolution states distinguishing absence from errors (EM-301)."""

    DISTRIBUTION_MISSING = "DISTRIBUTION_MISSING"
    VERSION_UNPARSEABLE = "VERSION_UNPARSEABLE"
    VERSION_INCOMPATIBLE = "VERSION_INCOMPATIBLE"
    SUBMODULE_MISSING = "SUBMODULE_MISSING"
    DEPENDENCY_IMPORT_FAILED = "DEPENDENCY_IMPORT_FAILED"
    CALLABLE_MISSING = "CALLABLE_MISSING"
    WIRED = "WIRED"


class CapabilityStatus(str, Enum):
    """Operation-level capability state machine (EM-303)."""

    NOT_INSTALLED = "not_installed"
    INSTALLED_INCOMPATIBLE = "installed_incompatible"
    INSTALLED_UNWIRED = "installed_unwired"
    IMPORT_FAILED = "import_failed"
    CALLABLE_MISSING = "callable_missing"
    WIRED = "wired"
    PROBE_EXECUTED = "probe_executed"
    STUDY_EXECUTED = "study_executed"
    EXECUTION_FAILED = "execution_failed"


class ExecutionState(str, Enum):
    """Operation-level backend execution states (MAG-104, backward-compatible)."""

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
    """Auditable operation-level execution witness (MAG-104 / EM-303)."""

    operation: str
    requested_backend: str
    resolved_backend: str
    implementation_version: str
    execution_status: ExecutionState
    fallback_used: bool
    input_digest: str
    output_digest: str
    notes: dict[str, Any] = field(default_factory=dict)
    capability_status: CapabilityStatus = CapabilityStatus.STUDY_EXECUTED

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["execution_status"] = self.execution_status.value
        d["capability_status"] = self.capability_status.value
        return d


@dataclass(frozen=True)
class StatisticalKernelResult:
    """Versioned adapter output for delegated or standalone statistical kernels (EM-302)."""

    operation: str
    value: Any
    missingness: Any
    backend_id: str
    backend_version: str
    witness: ExecutionWitness
    family_size: int | None = None
    log_probability: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "backend_id": self.backend_id,
            "backend_version": self.backend_version,
            "family_size": self.family_size,
            "witness": self.witness.to_dict(),
        }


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
    """Typed missingness provenance (enforces MISS != 0.0; MAG-103 / EM-355)."""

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
    # v3.0.0 additions (EM-305, EM-341, EM-355)
    VERSION_UNPARSEABLE = "VERSION_UNPARSEABLE"
    NUMERICAL_TAIL_UNRESOLVED = "NUMERICAL_TAIL_UNRESOLVED"
    DONOR_ID_UNAVAILABLE = "DONOR_ID_UNAVAILABLE"
    EMPTY_CONTROL_POOL = "EMPTY_CONTROL_POOL"
    CONTROL_MATCHING_FAILED = "CONTROL_MATCHING_FAILED"
    UNRESOLVED_BATCH_CONFOUNDING = "UNRESOLVED_BATCH_CONFOUNDING"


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
        """Construct a typed missing value with standard witness metadata."""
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
    """Explicit tail precision semantics (MAG-404 / EM-343)."""

    EXACT_ZERO = "EXACT_ZERO"
    NUMERICAL_UNDERFLOW = "NUMERICAL_UNDERFLOW"
    CENSORED_BELOW_REPORTING_THRESHOLD = "CENSORED_BELOW_REPORTING_THRESHOLD"
    LOG_PROBABILITY_AVAILABLE = "LOG_PROBABILITY_AVAILABLE"
    PROBABILITY_UNAVAILABLE = "PROBABILITY_UNAVAILABLE"
    # v3.0.0 canonical aliases (EM-343)
    OBSERVED = "OBSERVED"
    REPRESENTABLE_ONLY_IN_LOG_SPACE = "REPRESENTABLE_ONLY_IN_LOG_SPACE"
    BELOW_NUMERICAL_RESOLUTION = "BELOW_NUMERICAL_RESOLUTION"
    MONTE_CARLO_LIMITED = "MONTE_CARLO_LIMITED"
    MISSING = "MISSING"
    UNRESOLVED = "UNRESOLVED"


@dataclass(frozen=True)
class PValue:
    """Validated p-value in [0, 1] with optional log-space representation (MAG-404 / EM-343)."""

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


@dataclass(frozen=True)
class CoreBackendState:
    """Explicit operation-level enter-core discovery state (EM-301 / EM-303)."""

    installed: bool
    compatible: bool
    version: str | None
    discovery_status: CoreDiscoveryStatus
    acat_callable: Any
    bh_callable: Any
    acat_status: CapabilityStatus
    bh_status: CapabilityStatus
    import_error: str | None = None


def resolve_core_backend(min_version: str = MIN_ENTER_CORE_VERSION) -> CoreBackendState:
    """Explicitly import ``enter_core`` and ``enter_core.study_stats`` (EM-301).

    Distinguishes missing distribution, unparseable/incompatible version, missing
    submodule, transitive dependency import failure, missing callable, and wired state.
    """
    try:
        ec = importlib.import_module("enter_core")
    except ModuleNotFoundError as exc:
        if exc.name == "enter_core":
            return CoreBackendState(
                installed=False,
                compatible=False,
                version=None,
                discovery_status=CoreDiscoveryStatus.DISTRIBUTION_MISSING,
                acat_callable=None,
                bh_callable=None,
                acat_status=CapabilityStatus.NOT_INSTALLED,
                bh_status=CapabilityStatus.NOT_INSTALLED,
                import_error=None,
            )
        return CoreBackendState(
            installed=True,
            compatible=False,
            version=None,
            discovery_status=CoreDiscoveryStatus.DEPENDENCY_IMPORT_FAILED,
            acat_callable=None,
            bh_callable=None,
            acat_status=CapabilityStatus.IMPORT_FAILED,
            bh_status=CapabilityStatus.IMPORT_FAILED,
            import_error=str(exc),
        )
    except ImportError as exc:
        return CoreBackendState(
            installed=True,
            compatible=False,
            version=None,
            discovery_status=CoreDiscoveryStatus.DEPENDENCY_IMPORT_FAILED,
            acat_callable=None,
            bh_callable=None,
            acat_status=CapabilityStatus.IMPORT_FAILED,
            bh_status=CapabilityStatus.IMPORT_FAILED,
            import_error=str(exc),
        )

    raw_ver = getattr(ec, "__version__", None)
    if not raw_ver:
        try:
            raw_ver = importlib.metadata.version("enter-core")
        except importlib.metadata.PackageNotFoundError:
            raw_ver = None

    if raw_ver is None:
        return CoreBackendState(
            installed=True,
            compatible=False,
            version=None,
            discovery_status=CoreDiscoveryStatus.VERSION_UNPARSEABLE,
            acat_callable=None,
            bh_callable=None,
            acat_status=CapabilityStatus.INSTALLED_INCOMPATIBLE,
            bh_status=CapabilityStatus.INSTALLED_INCOMPATIBLE,
            import_error="Missing __version__ and distribution metadata",
        )

    ver_str = str(raw_ver)
    try:
        v_inst = parse_version_strict(ver_str)
        v_min = parse_version_strict(min_version)
    except VersionUnparseableError as exc:
        return CoreBackendState(
            installed=True,
            compatible=False,
            version=ver_str,
            discovery_status=CoreDiscoveryStatus.VERSION_UNPARSEABLE,
            acat_callable=None,
            bh_callable=None,
            acat_status=CapabilityStatus.INSTALLED_INCOMPATIBLE,
            bh_status=CapabilityStatus.INSTALLED_INCOMPATIBLE,
            import_error=str(exc),
        )

    if v_inst < v_min:
        return CoreBackendState(
            installed=True,
            compatible=False,
            version=ver_str,
            discovery_status=CoreDiscoveryStatus.VERSION_INCOMPATIBLE,
            acat_callable=None,
            bh_callable=None,
            acat_status=CapabilityStatus.INSTALLED_INCOMPATIBLE,
            bh_status=CapabilityStatus.INSTALLED_INCOMPATIBLE,
            import_error=f"enter-core {ver_str} < {min_version}",
        )

    # EM-301: Explicit submodule import — never rely on getattr(ec, "study_stats", None)
    try:
        study_stats = importlib.import_module("enter_core.study_stats")
    except ModuleNotFoundError as exc:
        if exc.name in {"enter_core.study_stats", "study_stats"}:
            return CoreBackendState(
                installed=True,
                compatible=True,
                version=ver_str,
                discovery_status=CoreDiscoveryStatus.SUBMODULE_MISSING,
                acat_callable=None,
                bh_callable=None,
                acat_status=CapabilityStatus.INSTALLED_UNWIRED,
                bh_status=CapabilityStatus.INSTALLED_UNWIRED,
                import_error=str(exc),
            )
        return CoreBackendState(
            installed=True,
            compatible=True,
            version=ver_str,
            discovery_status=CoreDiscoveryStatus.DEPENDENCY_IMPORT_FAILED,
            acat_callable=None,
            bh_callable=None,
            acat_status=CapabilityStatus.IMPORT_FAILED,
            bh_status=CapabilityStatus.IMPORT_FAILED,
            import_error=str(exc),
        )
    except ImportError as exc:
        return CoreBackendState(
            installed=True,
            compatible=True,
            version=ver_str,
            discovery_status=CoreDiscoveryStatus.DEPENDENCY_IMPORT_FAILED,
            acat_callable=None,
            bh_callable=None,
            acat_status=CapabilityStatus.IMPORT_FAILED,
            bh_status=CapabilityStatus.IMPORT_FAILED,
            import_error=str(exc),
        )

    core_acat = getattr(study_stats, "acat_array", None)
    core_bh = getattr(study_stats, "bh_fdr_array", None)
    acat_ok = callable(core_acat)
    bh_ok = callable(core_bh)

    if acat_ok and bh_ok:
        disc = CoreDiscoveryStatus.WIRED
    elif acat_ok or bh_ok:
        disc = CoreDiscoveryStatus.CALLABLE_MISSING
    else:
        disc = CoreDiscoveryStatus.CALLABLE_MISSING

    return CoreBackendState(
        installed=True,
        compatible=True,
        version=ver_str,
        discovery_status=disc,
        acat_callable=core_acat if acat_ok else None,
        bh_callable=core_bh if bh_ok else None,
        acat_status=CapabilityStatus.WIRED if acat_ok else CapabilityStatus.CALLABLE_MISSING,
        bh_status=CapabilityStatus.WIRED if bh_ok else CapabilityStatus.CALLABLE_MISSING,
        import_error=None,
    )


def _refresh_module_globals(state: CoreBackendState | None = None) -> CoreBackendState:
    global _CORE_STATE, _ENTER_CORE_INSTALLED, _ENTER_CORE_COMPATIBLE, _ENTER_CORE_VERSION
    global _CORE_ACAT, _CORE_BH_FDR, _ENTER_CORE_AVAILABLE
    st = state if state is not None else resolve_core_backend()
    _CORE_STATE = st
    _ENTER_CORE_INSTALLED = st.installed
    _ENTER_CORE_COMPATIBLE = st.compatible
    _ENTER_CORE_VERSION = st.version
    _CORE_ACAT = st.acat_callable
    _CORE_BH_FDR = st.bh_callable
    _ENTER_CORE_AVAILABLE = st.compatible and (st.acat_callable is not None or st.bh_callable is not None)
    return st


_CORE_STATE: CoreBackendState = resolve_core_backend()
_ENTER_CORE_INSTALLED: bool = _CORE_STATE.installed
_ENTER_CORE_COMPATIBLE: bool = _CORE_STATE.compatible
_ENTER_CORE_VERSION: str | None = _CORE_STATE.version
_CORE_ACAT: Any = _CORE_STATE.acat_callable
_CORE_BH_FDR: Any = _CORE_STATE.bh_callable
_ENTER_CORE_AVAILABLE: bool = _CORE_STATE.compatible and (
    _CORE_STATE.acat_callable is not None or _CORE_STATE.bh_callable is not None
)


def decode_core_acat_result(res: Any) -> tuple[Lifted[float], Lifted[float]]:
    """Versioned result adapter for enter-core ``ArrayACATResult`` / ``Lifted`` / float (EM-302).

    Returns ``(p_value_lifted, log_p_lifted)``. Raises ``CoreAdapterError`` on
    unsupported result schemas rather than silently coercing or falling back.
    """
    log_p_lifted: Lifted[float] = Lifted.missing(MissingReason.NOT_PROVIDED, detail="log_p_not_in_core_result")

    if isinstance(res, Lifted):
        if res.is_missing:
            return res, Lifted.missing(res.reason or MissingReason.NON_FINITE, source="enter_core")
        val = float(res.unwrap())
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            return Lifted.missing(MissingReason.NON_FINITE, source="enter_core", observed=val), log_p_lifted
        lp = Lifted.observed(math.log(val)) if val > 0.0 else log_p_lifted
        return Lifted.observed(val), lp

    # Structured ArrayACATResult (enter-core >= 2.1.0): exposes p_value (and optional log_p / is_missing)
    if hasattr(res, "p_value"):
        raw_p = getattr(res, "p_value")
        raw_lp = getattr(res, "log_p", None)
        if raw_lp is not None:
            if hasattr(raw_lp, "is_missing"):
                if not raw_lp.is_missing:
                    log_p_lifted = Lifted.observed(float(raw_lp.unwrap()))
            elif isinstance(raw_lp, (int, float, np.floating)) and not isinstance(raw_lp, bool):
                if math.isfinite(float(raw_lp)) and float(raw_lp) <= 0.0:
                    log_p_lifted = Lifted.observed(float(raw_lp))

        if getattr(res, "is_missing", False) is True or raw_p is None:
            return Lifted.missing(MissingReason.NON_FINITE, source="enter_core", detail="core_acat_missing"), log_p_lifted
        if isinstance(raw_p, Lifted):
            return decode_core_acat_result(raw_p)[0], log_p_lifted
        if hasattr(raw_p, "is_missing"):
            if raw_p.is_missing:
                return Lifted.missing(MissingReason.NON_FINITE, source="enter_core"), log_p_lifted
            val = float(raw_p.unwrap())
        elif isinstance(raw_p, (int, float, np.floating)) and not isinstance(raw_p, bool):
            val = float(raw_p)
        else:
            raise CoreAdapterError(f"Unsupported ArrayACATResult.p_value type: {type(raw_p).__name__}")

        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            return Lifted.missing(MissingReason.NON_FINITE, source="enter_core", observed=val), log_p_lifted
        if log_p_lifted.is_missing and val > 0.0:
            log_p_lifted = Lifted.observed(math.log(val))
        return Lifted.observed(val), log_p_lifted

    if hasattr(res, "is_missing") and hasattr(res, "unwrap"):
        if res.is_missing:
            return Lifted.missing(MissingReason.NON_FINITE, source="enter_core"), log_p_lifted
        val = float(res.unwrap())
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            return Lifted.missing(MissingReason.NON_FINITE, source="enter_core", observed=val), log_p_lifted
        lp = Lifted.observed(math.log(val)) if val > 0.0 else log_p_lifted
        return Lifted.observed(val), lp

    if isinstance(res, (int, float, np.floating, np.integer)) and not isinstance(res, bool):
        val = float(res)
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            return Lifted.missing(MissingReason.NON_FINITE, source="enter_core", observed=val), log_p_lifted
        lp = Lifted.observed(math.log(val)) if val > 0.0 else log_p_lifted
        return Lifted.observed(val), lp

    raise CoreAdapterError(f"Unsupported enter-core ACAT result schema: {type(res).__name__}")


def decode_core_bh_result(res: Any, expected_shape: tuple[int, ...]) -> tuple[np.ndarray, int]:
    """Versioned result adapter for enter-core ``ArrayBHResult`` / ndarray (EM-302).

    Returns ``(q_values_ndarray, family_size)``. Preserves NaN for missing inputs
    and raises ``CoreAdapterError`` on shape or schema mismatch.
    """
    raw_q: Any
    family_size: int | None = None

    if hasattr(res, "q_values"):
        raw_q = getattr(res, "q_values")
        fs = getattr(res, "family_size", getattr(res, "n_valid", None))
        if fs is not None:
            family_size = int(fs)
    elif isinstance(res, (np.ndarray, list, tuple)):
        raw_q = res
    else:
        raise CoreAdapterError(f"Unsupported enter-core BH result schema: {type(res).__name__}")

    try:
        arr = np.asarray(raw_q, dtype=float)
    except (TypeError, ValueError) as exc:
        raise CoreAdapterError(f"Cannot decode BH q_values to float ndarray: {exc}") from exc

    if arr.shape != expected_shape:
        if arr.size == int(np.prod(expected_shape)):
            arr = arr.reshape(expected_shape)
        else:
            raise CoreAdapterError(
                f"BH q_values shape mismatch: expected {expected_shape}, got {arr.shape}"
            )

    finite = arr[np.isfinite(arr)]
    if finite.size > 0 and (np.any(finite < -1e-12) or np.any(finite > 1.0 + 1e-12)):
        raise CoreAdapterError("Decoded BH q_values contain out-of-range probabilities outside [0, 1].")
    arr = np.where(np.isfinite(arr), np.clip(arr, 0.0, 1.0), np.nan)
    if family_size is None:
        family_size = int(np.sum(np.isfinite(arr)))
    return arr, family_size


def acat_array_with_witness(
    pvalues: Sequence[float] | np.ndarray,
    weights: Sequence[float] | np.ndarray | None = None,
    *,
    require_core: bool = False,
    is_probe: bool = False,
) -> tuple[Lifted[float], ExecutionWitness]:
    """Cauchy combination test returning both Lifted result and ExecutionWitness (EM-302/303)."""
    p_arr = np.asarray(pvalues, dtype=float)
    in_digest = digest_payload(
        {
            "pvalues": p_arr.tolist(),
            "weights": None if weights is None else np.asarray(weights, dtype=float).tolist(),
        }
    )
    cap_state = CapabilityStatus.PROBE_EXECUTED if is_probe else CapabilityStatus.STUDY_EXECUTED

    if require_core and _CORE_ACAT is None:
        raise RuntimeError(
            f"Requested enter-core>={MIN_ENTER_CORE_VERSION} for combine.acat, "
            f"but capability is unavailable (status={_CORE_STATE.discovery_status.value}, "
            f"installed={_ENTER_CORE_INSTALLED}, version={_ENTER_CORE_VERSION})."
        )

    if _CORE_ACAT is not None:
        # Runtime errors in an installed core backend MUST propagate (EM-301), never fall back!
        res = _CORE_ACAT(pvalues, weights=weights) if weights is not None else _CORE_ACAT(pvalues)
        lifted, log_p_lifted = decode_core_acat_result(res)
        witness = ExecutionWitness(
            operation="combine.acat",
            requested_backend="enter-core",
            resolved_backend="enter-core",
            implementation_version=_ENTER_CORE_VERSION or "unknown",
            execution_status=ExecutionState.EXECUTED,
            fallback_used=False,
            input_digest=in_digest,
            output_digest=digest_payload(lifted.to_dict()),
            notes={"log_p_available": not log_p_lifted.is_missing},
            capability_status=cap_state,
        )
        return lifted, witness

    lifted = _standalone_acat_array(pvalues, weights=weights)
    witness = ExecutionWitness(
        operation="combine.acat",
        requested_backend="enter-core" if _ENTER_CORE_INSTALLED else "standalone",
        resolved_backend="enter-magma.standalone",
        implementation_version=PACKAGE_VERSION,
        execution_status=ExecutionState.EXECUTED,
        fallback_used=_ENTER_CORE_INSTALLED,
        input_digest=in_digest,
        output_digest=digest_payload(lifted.to_dict()),
        notes={"discovery_status": _CORE_STATE.discovery_status.value},
        capability_status=cap_state,
    )
    return lifted, witness


def bh_fdr_array_with_witness(
    pvalues: Sequence[float] | np.ndarray,
    *,
    require_core: bool = False,
    is_probe: bool = False,
) -> tuple[np.ndarray, ExecutionWitness, int]:
    """Benjamini-Hochberg FDR returning ``(q_values, ExecutionWitness, family_size)`` (EM-302/303)."""
    p_arr = np.asarray(pvalues, dtype=float)
    in_digest = digest_payload({"pvalues": p_arr.tolist()})
    cap_state = CapabilityStatus.PROBE_EXECUTED if is_probe else CapabilityStatus.STUDY_EXECUTED

    if require_core and _CORE_BH_FDR is None:
        raise RuntimeError(
            f"Requested enter-core>={MIN_ENTER_CORE_VERSION} for combine.bh_fdr, "
            f"but capability is unavailable (status={_CORE_STATE.discovery_status.value}, "
            f"installed={_ENTER_CORE_INSTALLED}, version={_ENTER_CORE_VERSION})."
        )

    if _CORE_BH_FDR is not None:
        res = _CORE_BH_FDR(pvalues)
        q_arr, family_size = decode_core_bh_result(res, p_arr.shape)
        witness = ExecutionWitness(
            operation="combine.bh_fdr",
            requested_backend="enter-core",
            resolved_backend="enter-core",
            implementation_version=_ENTER_CORE_VERSION or "unknown",
            execution_status=ExecutionState.EXECUTED,
            fallback_used=False,
            input_digest=in_digest,
            output_digest=digest_payload(q_arr),
            notes={"family_size": family_size},
            capability_status=cap_state,
        )
        return q_arr, witness, family_size

    q_arr = _standalone_bh_fdr_array(pvalues)
    family_size = int(np.sum(np.isfinite(p_arr) & (p_arr >= 0.0) & (p_arr <= 1.0)))
    witness = ExecutionWitness(
        operation="combine.bh_fdr",
        requested_backend="enter-core" if _ENTER_CORE_INSTALLED else "standalone",
        resolved_backend="enter-magma.standalone",
        implementation_version=PACKAGE_VERSION,
        execution_status=ExecutionState.EXECUTED,
        fallback_used=_ENTER_CORE_INSTALLED,
        input_digest=in_digest,
        output_digest=digest_payload(q_arr),
        notes={"family_size": family_size, "discovery_status": _CORE_STATE.discovery_status.value},
        capability_status=cap_state,
    )
    return q_arr, witness, family_size


def acat_array(
    pvalues: Sequence[float] | np.ndarray,
    weights: Sequence[float] | np.ndarray | None = None,
) -> Lifted[float]:
    """Cauchy combination test delegating to enter-core>=2.1.0 when capability is resolved."""
    res, _ = acat_array_with_witness(pvalues, weights=weights)
    return res


def bh_fdr_array(pvalues: Sequence[float] | np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR delegating to enter-core>=2.1.0 when capability is resolved."""
    q_arr, _, _ = bh_fdr_array_with_witness(pvalues)
    return q_arr


def probe_core_operations() -> dict[str, Any]:
    """Execute synthetic probe calls for ``acat_array`` and ``bh_fdr_array`` (EM-303).

    Distinguishes ``probe_executed`` from ``study_executed`` and records whether
    fallback was used. Never silences runtime failures in an installed core backend.
    """
    ops: dict[str, Any] = {}
    sample_p = [0.01, 0.04, 0.25]

    try:
        acat_res, acat_wit = acat_array_with_witness(sample_p, is_probe=True)
        ops["acat_array"] = {
            "status": acat_wit.capability_status.value,
            "resolved_backend": acat_wit.resolved_backend,
            "fallback_used": acat_wit.fallback_used,
            "probe_value": None if acat_res.is_missing else acat_res.unwrap(),
            "study_executed": False,
            "reference_equivalence": "not_verified",
        }
    except Exception as exc:
        ops["acat_array"] = {
            "status": CapabilityStatus.EXECUTION_FAILED.value,
            "resolved_backend": "enter-core" if _CORE_ACAT is not None else "standalone",
            "fallback_used": False,
            "error": str(exc),
            "study_executed": False,
            "reference_equivalence": "not_verified",
        }

    try:
        bh_res, bh_wit, fam_n = bh_fdr_array_with_witness(sample_p, is_probe=True)
        ops["bh_fdr_array"] = {
            "status": bh_wit.capability_status.value,
            "resolved_backend": bh_wit.resolved_backend,
            "fallback_used": bh_wit.fallback_used,
            "family_size": fam_n,
            "probe_values": [None if not math.isfinite(float(x)) else float(x) for x in bh_res],
            "study_executed": False,
            "reference_equivalence": "not_verified",
        }
    except Exception as exc:
        ops["bh_fdr_array"] = {
            "status": CapabilityStatus.EXECUTION_FAILED.value,
            "resolved_backend": "enter-core" if _CORE_BH_FDR is not None else "standalone",
            "fallback_used": False,
            "error": str(exc),
            "study_executed": False,
            "reference_equivalence": "not_verified",
        }

    return {
        "backend": "enter-core",
        "installed": _ENTER_CORE_INSTALLED,
        "version": _ENTER_CORE_VERSION,
        "compatible": _ENTER_CORE_COMPATIBLE,
        "discovery_status": _CORE_STATE.discovery_status.value,
        "operations": ops,
    }


def _probe_sibling_detail(module_name: str) -> dict[str, Any]:
    min_ver = MIN_SIBLING_VERSIONS.get(module_name, "0.0.0")
    try:
        mod = importlib.import_module(module_name)
        ver = str(getattr(mod, "__version__", "0.0.0"))
        compat = version_satisfies(ver, min_ver)
        state = ExecutionState.VERSION_COMPATIBLE if compat else ExecutionState.INSTALLED
        cap_state = CapabilityStatus.WIRED if compat else CapabilityStatus.INSTALLED_INCOMPATIBLE
        return {
            "installed": True,
            "version": ver,
            "min_version": min_ver,
            "version_compatible": compat,
            "state": state.value,
            "capability_status": cap_state.value,
        }
    except ImportError:
        return {
            "installed": False,
            "version": None,
            "min_version": min_ver,
            "version_compatible": False,
            "state": ExecutionState.NOT_INSTALLED.value,
            "capability_status": CapabilityStatus.NOT_INSTALLED.value,
        }


def backend_info() -> dict[str, Any]:
    """Return operation-level backend and sibling-bridge capability report (EM-303)."""
    siblings_detail = {
        name: _probe_sibling_detail(name)
        for name in ("enter_coloc", "enter_ldsc", "enter_twas", "cgr_enter")
    }
    return {
        "enter_core_installed": _ENTER_CORE_INSTALLED,
        "enter_core_compatible": _ENTER_CORE_COMPATIBLE,
        "enter_core_wired": _ENTER_CORE_AVAILABLE,
        "enter_core_version": _ENTER_CORE_VERSION,
        "enter_core_discovery_status": _CORE_STATE.discovery_status.value,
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
        "operations": {
            "acat_array": {
                "status": _CORE_STATE.acat_status.value,
                "study_executed": False,
                "reference_equivalence": "not_verified",
            },
            "bh_fdr_array": {
                "status": _CORE_STATE.bh_status.value,
                "study_executed": False,
                "reference_equivalence": "not_verified",
            },
        },
        "siblings": {k: v["version"] for k, v in siblings_detail.items()},
        "siblings_detail": siblings_detail,
        "bar_increment": BAR_INCREMENT,
    }
