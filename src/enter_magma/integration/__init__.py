"""Cross-repository integration subpackage for ENTER-MAGMA v2.0.0."""

from enter_magma.integration.adapters import (
    CGRAdapter,
    ColocAdapter,
    CoreAdapter,
    EvidenceDependencyGraph,
    IntegrationCapability,
    IntegrationEnvelope,
    LDSCAdapter,
    MINIMUM_ECOSYSTEM_VERSIONS,
    SharedEvidenceIdentity,
    TWASAdapter,
    build_evidence_dependency_graph,
    probe_ecosystem_capabilities,
)

__all__ = [
    "MINIMUM_ECOSYSTEM_VERSIONS",
    "SharedEvidenceIdentity",
    "IntegrationCapability",
    "IntegrationEnvelope",
    "CoreAdapter",
    "TWASAdapter",
    "ColocAdapter",
    "LDSCAdapter",
    "CGRAdapter",
    "EvidenceDependencyGraph",
    "probe_ecosystem_capabilities",
    "build_evidence_dependency_graph",
]
