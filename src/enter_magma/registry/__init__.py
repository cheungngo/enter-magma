"""Scientific Method Identity and Applicability Registry (MAG-101, MAG-102)."""

from enter_magma.registry.applicability import (
    MATHEMATICAL_APPLICABILITY_REGISTRY,
    ApplicabilityContract,
    get_applicability_contract,
)
from enter_magma.registry.methods import (
    DEFAULT_METHOD_REGISTRY,
    MethodImplementation,
    MethodRegistryEntry,
    ValidationState,
    get_method_entry,
    list_method_registry,
)

__all__ = [
    "ApplicabilityContract",
    "DEFAULT_METHOD_REGISTRY",
    "MATHEMATICAL_APPLICABILITY_REGISTRY",
    "MethodImplementation",
    "MethodRegistryEntry",
    "ValidationState",
    "get_applicability_contract",
    "get_method_entry",
    "list_method_registry",
]
