"""Dual-backend ENTER-SIS 2.0 compatibility layer.

Delegates to ``enter-core>=2.1.0`` and sibling repositories (``enter-coloc``,
``enter-ldsc``, ``enter-twas``, ``cgr-enter``) when installed, catching only
``ImportError`` so runtime errors or version mismatches are never silently
swallowed. Provides mathematically identical standalone implementations when
running without optional extras.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Final, Generic, Mapping, Sequence, TypeVar

import numpy as np

T = TypeVar("T")

BAR_INCREMENT: Final[int] = 0
MIN_ENTER_CORE_VERSION: Final[str] = "2.1.0"


def _parse_version_tuple(version_str: str) -> tuple[int, int, int]:
    cleaned = version_str.split("+", 1)[0].split("-", 1)[0]
    parts = cleaned.split(".")
    nums: list[int] = []
    for p in parts[:3]:
        digits = "".join(ch for ch in p if ch.isdigit())
        nums.append(int(digits) if digits else 0)
    while len(nums) < 3:
        nums.append(0)
    return (nums[0], nums[1], nums[2])


class ExperimentalWarning(UserWarning):
    """Emitted whenever an ADR-005 quarantined experimental routine is invoked."""


class MissingReason(str, Enum):
    """Typed missingness provenance (enforces MISS != 0.0)."""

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
                return cls.missing(MissingReason.NON_FINITE, value=str(value))
        return cls(value=value, is_missing=False, reason=None, witness={})

    @classmethod
    def missing(cls, reason: MissingReason | str, **witness: Any) -> Lifted[Any]:
        r = reason if isinstance(reason, MissingReason) else MissingReason(str(reason))
        return cls(value=None, is_missing=True, reason=r, witness=dict(witness))

    def unwrap(self) -> T:
        if self.is_missing or self.value is None:
            raise ValueError(
                f"Cannot unwrap missing Lifted value (reason={self.reason}, witness={self.witness})"
            )
        return self.value

    def __bool__(self) -> bool:
        raise TypeError("Lifted[T] cannot be coerced to bool; check .is_missing explicitly.")


@dataclass(frozen=True)
class PValue:
    """Validated p-value in [0, 1] or explicit Lifted missingness."""

    raw: Lifted[float]

    @classmethod
    def from_float(cls, p: float) -> PValue:
        if not isinstance(p, (int, float, np.floating)) or isinstance(p, bool):
            return cls(Lifted.missing(MissingReason.NON_FINITE, raw=repr(p)))
        pf = float(p)
        if not math.isfinite(pf) or pf < 0.0 or pf > 1.0:
            return cls(Lifted.missing(MissingReason.NON_FINITE, raw=pf))
        return cls(Lifted.observed(pf))

    @classmethod
    def missing(cls, reason: MissingReason, **witness: Any) -> PValue:
        return cls(Lifted.missing(reason, **witness))

    @property
    def is_missing(self) -> bool:
        return self.raw.is_missing

    @property
    def value(self) -> float:
        return self.raw.unwrap()


@dataclass(frozen=True)
class ExperimentalResult(Generic[T]):
    """ADR-005 quarantine wrapper: cannot promote certified ledger tiers."""

    payload: T
    method: str
    adr: str = "ADR-005"
    promotable: bool = False
    warnings_issued: tuple[str, ...] = ()


class SemanticRegistry:
    """Registry tracking ENTER-SIS 2.0 claim identifiers and stage contracts."""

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
    """Cauchy combination test (Liu & Xie 2020) with exact tiny-p tail and p=1 protection.

    Refuses silent zero-imputation: returns ``Lifted.missing`` if no finite
    valid p-values exist or any weight is negative/non-finite. Caps exact
    ``p == 1.0`` at ``1 - 1e-4`` so orthogonal null components cannot mask
    genuine small p-values with ``-inf`` Cauchy mass.
    """
    arr = np.asarray(pvalues, dtype=float).ravel()
    if arr.size == 0:
        return Lifted.missing(MissingReason.EMPTY_INTERSECTION, n_pvalues=0)
    if not np.all(np.isfinite(arr)) or np.any((arr < 0.0) | (arr > 1.0)):
        return Lifted.missing(MissingReason.NON_FINITE, n_pvalues=int(arr.size))

    if weights is None:
        w = np.full(arr.size, 1.0 / arr.size, dtype=float)
    else:
        w = np.asarray(weights, dtype=float).ravel()
        if w.size != arr.size or not np.all(np.isfinite(w)) or np.any(w < 0.0):
            return Lifted.missing(MissingReason.NON_FINITE, reason="invalid_weights")
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            return Lifted.missing(MissingReason.NON_FINITE, reason="zero_weight_sum")
        w = w / w_sum

    if np.any(arr == 0.0):
        return Lifted.observed(0.0)

    # Cap p == 1.0 so tan((0.5 - p)*pi) cannot explode to -inf and cancel small p-values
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


# Optional enter-core >= 2.1.0 delegation (strictly ImportError-scoped)
_ENTER_CORE_AVAILABLE = False
_ENTER_CORE_VERSION: str | None = None
_CORE_ACAT = None
_CORE_BH_FDR = None

try:
    import enter_core as _ec  # type: ignore[import-not-found]

    _ver = getattr(_ec, "__version__", "0.0.0")
    if _parse_version_tuple(_ver) >= _parse_version_tuple(MIN_ENTER_CORE_VERSION):
        _ENTER_CORE_AVAILABLE = True
        _ENTER_CORE_VERSION = _ver
        _study_stats = getattr(_ec, "study_stats", None)
        if _study_stats is not None:
            _CORE_ACAT = getattr(_study_stats, "acat_array", None)
            _CORE_BH_FDR = getattr(_study_stats, "bh_fdr_array", None)
except ImportError:
    pass


def acat_array(
    pvalues: Sequence[float] | np.ndarray,
    weights: Sequence[float] | np.ndarray | None = None,
) -> Lifted[float]:
    """Cauchy combination test delegating to enter-core>=2.1.0 when available."""
    if _CORE_ACAT is not None:
        res = _CORE_ACAT(pvalues, weights=weights) if weights is not None else _CORE_ACAT(pvalues)
        if isinstance(res, Lifted):
            return res
        return Lifted.observed(float(res))
    return _standalone_acat_array(pvalues, weights=weights)


def bh_fdr_array(pvalues: Sequence[float] | np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR delegating to enter-core>=2.1.0 when available."""
    if _CORE_BH_FDR is not None:
        return np.asarray(_CORE_BH_FDR(pvalues), dtype=float)
    return _standalone_bh_fdr_array(pvalues)


def _probe_sibling(module_name: str) -> str | None:
    try:
        mod = __import__(module_name)
        return str(getattr(mod, "__version__", "unknown"))
    except ImportError:
        return None


def backend_info() -> dict[str, Any]:
    """Return active backend and sibling-bridge availability for provenance."""
    return {
        "enter_core_wired": _ENTER_CORE_AVAILABLE,
        "enter_core_version": _ENTER_CORE_VERSION,
        "min_enter_core_version": MIN_ENTER_CORE_VERSION,
        "siblings": {
            "enter_coloc": _probe_sibling("enter_coloc"),
            "enter_ldsc": _probe_sibling("enter_ldsc"),
            "enter_twas": _probe_sibling("enter_twas"),
            "cgr_enter": _probe_sibling("cgr_enter"),
        },
        "bar_increment": BAR_INCREMENT,
    }
