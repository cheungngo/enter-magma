"""Stage 0: Imported-Datum Ingestion, LD Conditioning, and Cache Adapters."""

from enter_magma.ingest.cache import DriveCacheAdapter
from enter_magma.ingest.gwas import (
    GWASRecord,
    GWASStreamResult,
    detect_magic_format,
    is_palindromic_pair,
    stream_gwas_sumstats,
)
from enter_magma.ingest.ld_audit import (
    BinaryMatrixSingularityReport,
    LDCompressionAudit,
    audit_binary_design_matrix,
    audit_ld_matrix,
)

__all__ = [
    "GWASRecord",
    "GWASStreamResult",
    "detect_magic_format",
    "is_palindromic_pair",
    "stream_gwas_sumstats",
    "LDCompressionAudit",
    "BinaryMatrixSingularityReport",
    "audit_ld_matrix",
    "audit_binary_design_matrix",
    "DriveCacheAdapter",
]
