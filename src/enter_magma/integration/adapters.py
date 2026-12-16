"""Typed cross-repository integration adapters (MAG-901, MAG-902).

Preserves the standing ENTER invariant:
    Same GWAS + MAGMA + TWAS + Coloc + LDSC != 4 independent GWAS replications.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import importlib.metadata
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Tuple

from enter_magma._compat import (
    ExecutionState,
    ExecutionWitness,
    Lifted,
    MissingReason,
    version_satisfies,
)
from enter_magma.contracts.schemas import (
    EvidenceEdgeType,
    EvidenceLineage,
)

MINIMUM_ECOSYSTEM_VERSIONS: Mapping[str, str] = {
    "enter-core": "2.1.0",
    "cgr-enter": "8.1.0",
    "enter-twas": "3.1.0",
    "enter-coloc": "3.1.0",
    "enter-ldsc": "3.0.0",
}

_DIST_TO_MODULE: Mapping[str, str] = {
    "enter-core": "enter_core",
    "cgr-enter": "cgr_enter",
    "enter-twas": "enter_twas",
    "enter-coloc": "enter_coloc",
    "enter-ldsc": "enter_ldsc",
}


@dataclass(frozen=True)
class SharedEvidenceIdentity:
    """Canonical provenance keys to detect shared-source non-independence."""

    gwas_source_id: str
    cohort_id: str = ""
    reference_panel_id: str = ""
    molecular_dataset_id: str = ""
    annotation_source_id: str = ""
    analysis_family_id: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "gwas_source_id": self.gwas_source_id,
            "cohort_id": self.cohort_id,
            "reference_panel_id": self.reference_panel_id,
            "molecular_dataset_id": self.molecular_dataset_id,
            "annotation_source_id": self.annotation_source_id,
            "analysis_family_id": self.analysis_family_id,
        }


@dataclass(frozen=True)
class IntegrationCapability:
    """Verified runtime availability of a companion ENTER repository."""

    package_name: str
    module_name: str
    min_version: str
    installed: bool
    installed_version: Optional[str]
    compatible: bool
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "package_name": self.package_name,
            "module_name": self.module_name,
            "min_version": self.min_version,
            "installed": self.installed,
            "installed_version": self.installed_version,
            "compatible": self.compatible,
            "status": self.status,
        }


def probe_ecosystem_capabilities() -> dict[str, IntegrationCapability]:
    """Inspect companion ENTER packages without fabricating execution witnesses."""
    results: dict[str, IntegrationCapability] = {}
    for dist_name, min_ver in MINIMUM_ECOSYSTEM_VERSIONS.items():
        mod_name = _DIST_TO_MODULE[dist_name]
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            results[dist_name] = IntegrationCapability(
                package_name=dist_name,
                module_name=mod_name,
                min_version=min_ver,
                installed=False,
                installed_version=None,
                compatible=False,
                status="NOT_INSTALLED",
            )
            continue

        ver: Optional[str] = getattr(mod, "__version__", None)
        if not ver:
            try:
                ver = importlib.metadata.version(dist_name)
            except importlib.metadata.PackageNotFoundError:
                ver = "0.0.0"

        ok = version_satisfies(str(ver), min_ver)
        results[dist_name] = IntegrationCapability(
            package_name=dist_name,
            module_name=mod_name,
            min_version=min_ver,
            installed=True,
            installed_version=str(ver),
            compatible=ok,
            status="AVAILABLE" if ok else "INCOMPATIBLE_VERSION",
        )
    return results


@dataclass(frozen=True)
class EvidenceEdgeRecord:
    """Typed directed edge in the evidence dependency graph (§18.3)."""

    source_node: str
    target_node: str
    edge_type: EvidenceEdgeType
    lineage: EvidenceLineage
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_node": self.source_node,
            "target_node": self.target_node,
            "edge_type": self.edge_type.value,
            "gwas_source_id": self.lineage.gwas_source_id,
            "reference_panel_id": self.lineage.reference_panel_id,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class IntegrationEnvelope:
    """Typed return envelope for cross-repository integration calls."""

    source_package: str
    operation: str
    payload: Lifted[dict[str, Any]]
    witness: ExecutionWitness
    edge: EvidenceEdgeRecord
    identity: SharedEvidenceIdentity

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_package": self.source_package,
            "operation": self.operation,
            "payload": self.payload.to_dict(),
            "witness": {
                "operation": self.witness.operation,
                "requested_backend": self.witness.requested_backend,
                "resolved_backend": self.witness.resolved_backend,
                "implementation_version": self.witness.implementation_version,
                "execution_status": self.witness.execution_status.value,
                "fallback_used": self.witness.fallback_used,
                "notes": self.witness.notes,
            },
            "edge": self.edge.to_dict(),
            "identity": self.identity.to_dict(),
        }


def _build_adapter_envelope(
    *,
    package_name: str,
    operation: str,
    identity: SharedEvidenceIdentity,
    target_node: str,
    edge_type: EvidenceEdgeType,
    payload_data: Optional[dict[str, Any]],
    delegated: bool,
    fallback_reason: str = "",
) -> IntegrationEnvelope:
    caps = probe_ecosystem_capabilities()
    cap = caps[package_name]

    if delegated and cap.compatible and payload_data is not None:
        state = ExecutionState.EXECUTED
        lifted = Lifted.observed(payload_data)
        fallback_used = False
        resolved_backend = package_name
    elif payload_data is not None:
        state = ExecutionState.DISPATCHED
        lifted = Lifted.observed(payload_data)
        fallback_used = True
        resolved_backend = "enter-magma-standalone"
    else:
        state = ExecutionState.NOT_INSTALLED
        lifted = Lifted.missing(
            MissingReason.UNVERIFIED_BACKEND,
            package=package_name,
            operation=operation,
            status=cap.status,
        )
        fallback_used = True
        resolved_backend = "none"

    in_dig = hashlib.sha256(json.dumps(identity.to_dict(), sort_keys=True).encode("utf-8")).hexdigest()[:16]
    out_dig = hashlib.sha256(json.dumps(lifted.to_dict(), sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
    witness = ExecutionWitness(
        operation=operation,
        requested_backend=package_name,
        resolved_backend=resolved_backend,
        implementation_version=cap.installed_version or "standalone",
        execution_status=state,
        fallback_used=fallback_used,
        input_digest=in_dig,
        output_digest=out_dig,
        notes=fallback_reason,
    )
    lineage = EvidenceLineage(
        gwas_source_id=identity.gwas_source_id,
        cohort_id=identity.cohort_id,
        reference_panel_id=identity.reference_panel_id,
        molecular_dataset_id=identity.molecular_dataset_id,
        annotation_source_id=identity.annotation_source_id,
        analysis_family_id=identity.analysis_family_id or package_name,
    )
    edge = EvidenceEdgeRecord(
        source_node=identity.gwas_source_id or package_name,
        target_node=target_node,
        edge_type=edge_type,
        lineage=lineage,
        notes=f"{package_name}:{operation} ({state.value})",
    )
    return IntegrationEnvelope(
        source_package=package_name,
        operation=operation,
        payload=lifted,
        witness=witness,
        edge=edge,
        identity=identity,
    )


class CoreAdapter:
    """Typed adapter for enter-core contracts and canonical statistics."""

    package_name = "enter-core"

    @classmethod
    def check(cls, identity: SharedEvidenceIdentity) -> IntegrationEnvelope:
        cap = probe_ecosystem_capabilities()[cls.package_name]
        if cap.compatible:
            return _build_adapter_envelope(
                package_name=cls.package_name,
                operation="contract_probe",
                identity=identity,
                target_node="enter_magma_contracts",
                edge_type=EvidenceEdgeType.DIRECT_INPUT,
                payload_data={"version": cap.installed_version, "bar_increment": 0},
                delegated=True,
            )
        return _build_adapter_envelope(
            package_name=cls.package_name,
            operation="contract_probe",
            identity=identity,
            target_node="enter_magma_contracts",
            edge_type=EvidenceEdgeType.DIRECT_INPUT,
            payload_data={"version": "standalone_compat", "bar_increment": 0},
            delegated=False,
            fallback_reason=f"enter-core {cap.status}",
        )


class TWASAdapter:
    """Typed adapter for enter-twas molecular association annotations."""

    package_name = "enter-twas"

    @classmethod
    def ingest_twas_summary(
        cls,
        gene_z_scores: Mapping[str, float],
        identity: SharedEvidenceIdentity,
    ) -> IntegrationEnvelope:
        edge = (
            EvidenceEdgeType.DEPENDENT_REANALYSIS
            if identity.gwas_source_id
            else EvidenceEdgeType.DERIVED_EVIDENCE
        )
        return _build_adapter_envelope(
            package_name=cls.package_name,
            operation="ingest_twas_summary",
            identity=identity,
            target_node="twas_gene_annotations",
            edge_type=edge,
            payload_data={
                "n_genes": len(gene_z_scores),
                "gene_z_scores": dict(gene_z_scores),
                "independent_gwas_replication": False,
            },
            delegated=False,
            fallback_reason="summary_table_ingestion",
        )


class ColocAdapter:
    """Typed adapter for enter-coloc credible sets and PP.H4 localization."""

    package_name = "enter-coloc"

    @classmethod
    def ingest_coloc_evidence(
        cls,
        gene_pp_h4: Mapping[str, float],
        identity: SharedEvidenceIdentity,
    ) -> IntegrationEnvelope:
        edge = (
            EvidenceEdgeType.DEPENDENT_REANALYSIS
            if identity.gwas_source_id
            else EvidenceEdgeType.DERIVED_EVIDENCE
        )
        return _build_adapter_envelope(
            package_name=cls.package_name,
            operation="ingest_coloc_evidence",
            identity=identity,
            target_node="coloc_localization",
            edge_type=edge,
            payload_data={
                "n_genes": len(gene_pp_h4),
                "gene_pp_h4": dict(gene_pp_h4),
                "independent_gwas_replication": False,
            },
            delegated=False,
            fallback_reason="summary_table_ingestion",
        )


class LDSCAdapter:
    """Typed adapter for enter-ldsc LD-score regression outputs."""

    package_name = "enter-ldsc"

    @classmethod
    def ingest_ldsc_summary(
        cls,
        tau_star: float,
        tau_star_se: float,
        identity: SharedEvidenceIdentity,
    ) -> IntegrationEnvelope:
        edge = (
            EvidenceEdgeType.DEPENDENT_REANALYSIS
            if identity.gwas_source_id
            else EvidenceEdgeType.SHARED_REFERENCE
        )
        return _build_adapter_envelope(
            package_name=cls.package_name,
            operation="ingest_ldsc_summary",
            identity=identity,
            target_node="ldsc_heritability_partition",
            edge_type=edge,
            payload_data={
                "tau_star": float(tau_star),
                "tau_star_se": float(tau_star_se),
                "independent_gwas_replication": False,
            },
            delegated=False,
            fallback_reason="summary_table_ingestion",
        )


class CGRAdapter:
    """Typed adapter for cgr-enter study-level adjudication policies."""

    package_name = "cgr-enter"

    @classmethod
    def export_adjudication_payload(
        cls,
        study_id: str,
        identity: SharedEvidenceIdentity,
        n_independent_gwas: int,
    ) -> IntegrationEnvelope:
        return _build_adapter_envelope(
            package_name=cls.package_name,
            operation="export_adjudication_payload",
            identity=identity,
            target_node=f"cgr_adjudication:{study_id}",
            edge_type=EvidenceEdgeType.DERIVED_EVIDENCE,
            payload_data={
                "study_id": study_id,
                "n_independent_gwas": int(n_independent_gwas),
                "bar_increment": 0,
            },
            delegated=False,
            fallback_reason="standalone_adjudication_export",
        )


@dataclass(frozen=True)
class EvidenceDependencyGraph:
    """Directed typed evidence dependency graph detecting shared GWAS origin."""

    nodes: Tuple[str, ...]
    edges: Tuple[EvidenceEdgeRecord, ...]
    unique_gwas_sources: Tuple[str, ...]
    unique_reference_panels: Tuple[str, ...]
    dependent_reanalysis_edges: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": list(self.nodes),
            "edges": [e.to_dict() for e in self.edges],
            "unique_gwas_sources": list(self.unique_gwas_sources),
            "n_independent_gwas_sources": len(self.unique_gwas_sources),
            "unique_reference_panels": list(self.unique_reference_panels),
            "dependent_reanalysis_edges": self.dependent_reanalysis_edges,
        }


def build_evidence_dependency_graph(
    envelopes: Sequence[IntegrationEnvelope],
) -> EvidenceDependencyGraph:
    """Build a typed evidence dependency graph and count distinct GWAS sources."""
    node_set: list[str] = []
    edges: list[EvidenceEdgeRecord] = []
    gwas_ids: list[str] = []
    ref_ids: list[str] = []
    dep_count = 0

    for env in envelopes:
        edge = env.edge
        if edge.source_node not in node_set:
            node_set.append(edge.source_node)
        if edge.target_node not in node_set:
            node_set.append(edge.target_node)
        edges.append(edge)
        if edge.lineage.gwas_source_id and edge.lineage.gwas_source_id not in gwas_ids:
            gwas_ids.append(edge.lineage.gwas_source_id)
        if edge.lineage.reference_panel_id and edge.lineage.reference_panel_id not in ref_ids:
            ref_ids.append(edge.lineage.reference_panel_id)
        if edge.edge_type == EvidenceEdgeType.DEPENDENT_REANALYSIS:
            dep_count += 1

    return EvidenceDependencyGraph(
        nodes=tuple(node_set),
        edges=tuple(edges),
        unique_gwas_sources=tuple(gwas_ids),
        unique_reference_panels=tuple(ref_ids),
        dependent_reanalysis_edges=dep_count,
    )
