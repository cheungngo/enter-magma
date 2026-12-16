"""enter-magma: Audited ENTER-SIS 2.0 multi-stage GWAS downstream analysis package."""

from __future__ import annotations

from enter_magma._compat import (
    BAR_INCREMENT,
    ExperimentalResult,
    ExperimentalWarning,
    Lifted,
    MissingReason,
    PValue,
    SemanticRegistry,
    acat_array,
    bh_fdr_array,
    backend_info,
)
from enter_magma.contracts.schemas import (
    CertificationInterval,
    GeneEquivalenceClass,
    GeneTestContract,
    ImportedDatumCertificate,
    NullModelDisagreementReport,
    OverlapNullContract,
    SampleSizeContract,
    StageBoundaryToken,
    StudyManifestV2,
)

__version__ = "1.0.0"
SIS_VERSION = "2.0"
MIN_ENTER_CORE_VERSION = "2.1.0"

__all__ = [
    "__version__",
    "SIS_VERSION",
    "MIN_ENTER_CORE_VERSION",
    "BAR_INCREMENT",
    "Lifted",
    "MissingReason",
    "PValue",
    "ExperimentalResult",
    "ExperimentalWarning",
    "SemanticRegistry",
    "acat_array",
    "bh_fdr_array",
    "backend_info",
    "ImportedDatumCertificate",
    "CertificationInterval",
    "SampleSizeContract",
    "GeneTestContract",
    "GeneEquivalenceClass",
    "OverlapNullContract",
    "NullModelDisagreementReport",
    "StageBoundaryToken",
    "StudyManifestV2",
]
