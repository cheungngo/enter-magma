"""Scientific Method Identity Registry & Multi-Dimensional Validation Progression (MAG-101 / EM-314 / EM-322)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any


class MethodImplementation(str, Enum):
    """Distinguishes official backends from native approximations and heuristics."""

    OFFICIAL_BACKEND = "official_backend"
    REFERENCE_EQUIVALENT = "reference_equivalent"
    NATIVE_REIMPLEMENTATION = "native_reimplementation"
    NATIVE_EXTENSION = "native_extension"
    APPROXIMATION = "approximation"
    HEURISTIC = "heuristic"
    EXPERIMENTAL = "experimental"


class ValidationState(str, Enum):
    """Explicit validation status for each method registry dimension."""

    VERIFIED = "VERIFIED"
    PARTIAL = "PARTIAL"
    NOT_VERIFIED = "NOT_VERIFIED"
    NOT_RUN = "NOT_RUN"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class ValidationLevel(str, Enum):
    """Presentation-level validation summary V0-V6 (EM-322); underlying axes remain separate."""

    V0 = "V0"  # Declared or documented
    V1 = "V1"  # Executable implementation
    V2 = "V2"  # Mathematical fixtures passed
    V3 = "V3"  # Registered numerical comparisons passed
    V4 = "V4"  # Statistical calibration completed within a stated domain
    V5 = "V5"  # Registered empirical reproduction completed
    V6 = "V6"  # Independent implementation or external study replication documented


@dataclass(frozen=True)
class MethodValidationRecord:
    """Multi-dimensional validation record separating implementation from evidence axes (EM-322)."""

    method_id: str
    implementation_kind: str
    numerical_equivalence: str
    statistical_calibration: str
    empirical_reproduction: str
    external_reference: str
    applicability_domain: tuple[str, ...]
    evidence_artifacts: tuple[str, ...] = ()
    validation_level: ValidationLevel = ValidationLevel.V2

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["validation_level"] = self.validation_level.value
        d["applicability_domain"] = list(self.applicability_domain)
        d["evidence_artifacts"] = list(self.evidence_artifacts)
        return d


@dataclass(frozen=True)
class MethodRegistryEntry:
    """Machine-readable scientific identity for an enter-magma estimator."""

    method_id: str
    display_name: str
    implementation_kind: MethodImplementation
    module: str
    function: str
    reference_software: str
    reference_method: str
    numerical_equivalence: ValidationState
    null_calibration: ValidationState
    empirical_reproduction: ValidationState
    claim_ceiling: tuple[str, ...]
    notes: str = ""
    validation_level: ValidationLevel = ValidationLevel.V2

    def to_validation_record(self, evidence_artifacts: tuple[str, ...] = ()) -> MethodValidationRecord:
        return MethodValidationRecord(
            method_id=self.method_id,
            implementation_kind=self.implementation_kind.value,
            numerical_equivalence=self.numerical_equivalence.value,
            statistical_calibration=self.null_calibration.value,
            empirical_reproduction=self.empirical_reproduction.value,
            external_reference=f"{self.reference_software}:{self.reference_method}",
            applicability_domain=self.claim_ceiling,
            evidence_artifacts=evidence_artifacts,
            validation_level=self.validation_level,
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["implementation_kind"] = self.implementation_kind.value
        d["numerical_equivalence"] = self.numerical_equivalence.value
        d["null_calibration"] = self.null_calibration.value
        d["empirical_reproduction"] = self.empirical_reproduction.value
        d["validation_level"] = self.validation_level.value
        return d


DEFAULT_METHOD_REGISTRY: dict[str, MethodRegistryEntry] = {
    "gene.magma.snpwise_mean.v1": MethodRegistryEntry(
        method_id="gene.magma.snpwise_mean.v1",
        display_name="MAGMA SNP-wise mean (native approximation)",
        implementation_kind=MethodImplementation.APPROXIMATION,
        module="enter_magma.gene.engine",
        function="magma_baseline_gene_test",
        reference_software="MAGMA",
        reference_method="snp-wise=mean",
        numerical_equivalence=ValidationState.NOT_VERIFIED,
        null_calibration=ValidationState.PARTIAL,
        empirical_reproduction=ValidationState.NOT_RUN,
        claim_ceiling=("gene_association",),
        notes="Uses weighted chi-square tail engine; pending official MAGMA binary parity.",
        validation_level=ValidationLevel.V2,
    ),
    "gene.magma.snpwise_top1.v1": MethodRegistryEntry(
        method_id="gene.magma.snpwise_top1.v1",
        display_name="MAGMA SNP-wise top-1 (M_eff Sidak approximation)",
        implementation_kind=MethodImplementation.APPROXIMATION,
        module="enter_magma.gene.engine",
        function="magma_baseline_gene_test",
        reference_software="MAGMA",
        reference_method="snp-wise=top",
        numerical_equivalence=ValidationState.NOT_VERIFIED,
        null_calibration=ValidationState.NOT_VERIFIED,
        empirical_reproduction=ValidationState.NOT_RUN,
        claim_ceiling=("gene_association",),
        notes="Effective-test Sidak approximation rather than exact MVN tail integration.",
        validation_level=ValidationLevel.V2,
    ),
    "gene.mbat_combo.multigamma.v2": MethodRegistryEntry(
        method_id="gene.mbat_combo.multigamma.v2",
        display_name="ENTER multi-gamma mBAT-combo",
        implementation_kind=MethodImplementation.NATIVE_EXTENSION,
        module="enter_magma.gene.engine",
        function="mbat_combo_gene_test",
        reference_software="GCTA",
        reference_method="mBAT-combo",
        numerical_equivalence=ValidationState.NOT_VERIFIED,
        null_calibration=ValidationState.PARTIAL,
        empirical_reproduction=ValidationState.NOT_RUN,
        claim_ceiling=("gene_association", "masking_compatible"),
        notes="Preserves per-gamma components and deduplication policy; distinct from official GCTA binary.",
        validation_level=ValidationLevel.V2,
    ),
    "gene.fastbat.shared_kernel.v1": MethodRegistryEntry(
        method_id="gene.fastbat.shared_kernel.v1",
        display_name="fastBAT (shared marginal quadratic-form kernel)",
        implementation_kind=MethodImplementation.APPROXIMATION,
        module="enter_magma.gene.engine",
        function="magma_baseline_gene_test",
        reference_software="GCTA",
        reference_method="fastBAT",
        numerical_equivalence=ValidationState.NOT_VERIFIED,
        null_calibration=ValidationState.PARTIAL,
        empirical_reproduction=ValidationState.NOT_RUN,
        claim_ceiling=("gene_association",),
        notes="Shares marginal quadratic-form kernel with MAGMA-mean; does not constitute independent software agreement.",
        validation_level=ValidationLevel.V2,
    ),
    "effector.pops.loco_ridge.v1": MethodRegistryEntry(
        method_id="effector.pops.loco_ridge.v1",
        display_name="ENTER LOCO ridge PoPS approximation",
        implementation_kind=MethodImplementation.APPROXIMATION,
        module="enter_magma.effector.flames",
        function="compute_pops_loco",
        reference_software="PoPS",
        reference_method="PoPS",
        numerical_equivalence=ValidationState.NOT_VERIFIED,
        null_calibration=ValidationState.NOT_VERIFIED,
        empirical_reproduction=ValidationState.NOT_RUN,
        claim_ceiling=("polygenic_priority_ranking",),
        notes="Native standardized ridge LOCO scorer with fold-level lineage digests.",
        validation_level=ValidationLevel.V2,
    ),
    "effector.enter_locus_fusion.v1": MethodRegistryEntry(
        method_id="effector.enter_locus_fusion.v1",
        display_name="ENTER Locus Fusion v1 (FLAMES-inspired heuristic)",
        implementation_kind=MethodImplementation.HEURISTIC,
        module="enter_magma.effector.flames",
        function="flames_prioritize_effectors",
        reference_software="FLAMES",
        reference_method="FLAMES",
        numerical_equivalence=ValidationState.NOT_VERIFIED,
        null_calibration=ValidationState.NOT_VERIFIED,
        empirical_reproduction=ValidationState.NOT_RUN,
        claim_ceiling=("relative_locus_ranking",),
        notes="Normalized ranking score; not a calibrated posterior probability without external ExWAS calibration.",
        validation_level=ValidationLevel.V1,
    ),
    "pathway.enter_ld_score_mixture.v1": MethodRegistryEntry(
        method_id="pathway.enter_ld_score_mixture.v1",
        display_name="ENTER LD-Score Mixture v1 (GSA-MiXeR-inspired)",
        implementation_kind=MethodImplementation.APPROXIMATION,
        module="enter_magma.pathway.gsa_mixer",
        function="fit_gsa_mixer_univariate",
        reference_software="MiXeR",
        reference_method="GSA-MiXeR",
        numerical_equivalence=ValidationState.NOT_VERIFIED,
        null_calibration=ValidationState.NOT_VERIFIED,
        empirical_reproduction=ValidationState.NOT_RUN,
        claim_ceiling=("variance_multiplier_estimate",),
        notes="Simplified two-component marginal variance mixture with convergence and Hessian identifiability checks.",
        validation_level=ValidationLevel.V2,
    ),
    "pathway.enter_overlap_null.v2": MethodRegistryEntry(
        method_id="pathway.enter_overlap_null.v2",
        display_name="ENTER Overlap-Aware Pathway Null",
        implementation_kind=MethodImplementation.NATIVE_EXTENSION,
        module="enter_magma.pathway.overlap_null",
        function="overlap_aware_pathway_test",
        reference_software="ENTER-MAGMA",
        reference_method="overlap_aware_pathway_test",
        numerical_equivalence=ValidationState.NOT_APPLICABLE,
        null_calibration=ValidationState.PARTIAL,
        empirical_reproduction=ValidationState.NOT_RUN,
        claim_ceiling=("multiplicity_conditioned_enrichment",),
        notes="Original ENTER method with streaming stratified permutations and NullSupportCertificate.",
        validation_level=ValidationLevel.V2,
    ),
    "pathway.enter_gls_competitive.v1": MethodRegistryEntry(
        method_id="pathway.enter_gls_competitive.v1",
        display_name="ENTER LD-Aware GLS Competitive Gene-Set Test",
        implementation_kind=MethodImplementation.NATIVE_REIMPLEMENTATION,
        module="enter_magma.pathway.competitive",
        function="gls_competitive_pathway_test",
        reference_software="MAGMA",
        reference_method="competitive_gls",
        numerical_equivalence=ValidationState.NOT_VERIFIED,
        null_calibration=ValidationState.PARTIAL,
        empirical_reproduction=ValidationState.NOT_RUN,
        claim_ceiling=("ld_aware_pathway_enrichment",),
        notes="GLS linear model controlling for gene length, SNP count, LD covariates, and gene covariance Sigma_G.",
        validation_level=ValidationLevel.V2,
    ),
    "cellular.scdrs.matched_control.v1": MethodRegistryEntry(
        method_id="cellular.scdrs.matched_control.v1",
        display_name="ENTER scDRS-inspired matched-control scorer",
        implementation_kind=MethodImplementation.APPROXIMATION,
        module="enter_magma.cellular.single_cell",
        function="mbat_scdrs_score",
        reference_software="scDRS",
        reference_method="scDRS",
        numerical_equivalence=ValidationState.NOT_VERIFIED,
        null_calibration=ValidationState.PARTIAL,
        empirical_reproduction=ValidationState.NOT_RUN,
        claim_ceiling=("cell_score_enrichment",),
        notes="Native mean/variance matched-control scorer with non-overlapping control-pool enforcement.",
        validation_level=ValidationLevel.V2,
    ),
    "spatial.annotation_ols.v1": MethodRegistryEntry(
        method_id="spatial.annotation_ols.v1",
        display_name="ENTER Spatial Annotation OLS (descriptive)",
        implementation_kind=MethodImplementation.APPROXIMATION,
        module="enter_magma.cellular.spatial",
        function="spatial_annotation_ols",
        reference_software="gsMap",
        reference_method="spatial_regression",
        numerical_equivalence=ValidationState.NOT_APPLICABLE,
        null_calibration=ValidationState.NOT_VERIFIED,
        empirical_reproduction=ValidationState.NOT_RUN,
        claim_ceiling=("descriptive_spatial_association",),
        notes="Direct SNP-to-spot annotation OLS without reference LD-score construction; must not be labeled S-LDSC.",
        validation_level=ValidationLevel.V1,
    ),
    "spatial.sldsc_bridge.v1": MethodRegistryEntry(
        method_id="spatial.sldsc_bridge.v1",
        display_name="ENTER Spatial Stratified LDSC Bridge",
        implementation_kind=MethodImplementation.NATIVE_REIMPLEMENTATION,
        module="enter_magma.cellular.spatial",
        function="spatial_sldsc_bridge",
        reference_software="gsMap",
        reference_method="spatial_s_ldsc",
        numerical_equivalence=ValidationState.NOT_VERIFIED,
        null_calibration=ValidationState.PARTIAL,
        empirical_reproduction=ValidationState.NOT_RUN,
        claim_ceiling=("spatial_sldsc_enrichment",),
        notes="Constructs annotation-specific LD scores l_{j,s} = sum_k r_{jk}^2 a_{k,s} with genomic block jackknife.",
        validation_level=ValidationLevel.V2,
    ),
    "geometry.gene_equivalence.v1": MethodRegistryEntry(
        method_id="geometry.gene_equivalence.v1",
        display_name="ENTER Gene Operator Equivalence Geometry",
        implementation_kind=MethodImplementation.EXPERIMENTAL,
        module="enter_magma.geometry.evidence_geometry",
        function="gene_operator_similarity",
        reference_software="ENTER-MAGMA",
        reference_method="operator_similarity",
        numerical_equivalence=ValidationState.NOT_APPLICABLE,
        null_calibration=ValidationState.NOT_VERIFIED,
        empirical_reproduction=ValidationState.NOT_RUN,
        claim_ceiling=("experimental_diagnostic",),
        notes="ADR-005 experimental diagnostic; cannot promote certified tiers.",
        validation_level=ValidationLevel.V1,
    ),
}


def get_method_entry(method_id: str) -> MethodRegistryEntry:
    if method_id not in DEFAULT_METHOD_REGISTRY:
        raise KeyError(f"Unregistered method_id: {method_id!r}")
    return DEFAULT_METHOD_REGISTRY[method_id]


def list_method_registry() -> tuple[MethodRegistryEntry, ...]:
    return tuple(DEFAULT_METHOD_REGISTRY[k] for k in sorted(DEFAULT_METHOD_REGISTRY))


def export_registry_markdown() -> str:
    """Generate a live Markdown table from DEFAULT_METHOD_REGISTRY (EM-314)."""
    lines = [
        "| Method ID | Implementation | Level | Numerical Parity | Null Calibration | Empirical Repro | Reference |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in list_method_registry():
        lines.append(
            f"| `{m.method_id}` | `{m.implementation_kind.value}` | `{m.validation_level.value}` | "
            f"`{m.numerical_equivalence.value}` | `{m.null_calibration.value}` | "
            f"`{m.empirical_reproduction.value}` | {m.reference_software} ({m.reference_method}) |"
        )
    return "\n".join(lines) + "\n"


def verify_registry_docs(markdown_text: str | Any) -> tuple[bool, list[str]]:
    """Verify that a Markdown document (or Path to one) matches every live method_id and implementation_kind (EM-314)."""
    from pathlib import Path
    if isinstance(markdown_text, Path):
        markdown_text = markdown_text.read_text(encoding="utf-8")
    missing: list[str] = []
    for m in list_method_registry():
        if m.method_id not in markdown_text:
            missing.append(f"Missing method_id in docs: {m.method_id}")
        elif m.implementation_kind.value not in markdown_text:
            missing.append(f"Missing implementation_kind {m.implementation_kind.value} for {m.method_id}")
    return (len(missing) == 0), missing
