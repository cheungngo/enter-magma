"""Scientific Method Identity Registry (MAG-101)."""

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

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["implementation_kind"] = self.implementation_kind.value
        d["numerical_equivalence"] = self.numerical_equivalence.value
        d["null_calibration"] = self.null_calibration.value
        d["empirical_reproduction"] = self.empirical_reproduction.value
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
    ),
    "geometry.gene_equivalence.v1": MethodRegistryEntry(
        method_id="geometry.gene_equivalence.v1",
        display_name="ENTER Gene Operator Equivalence Geometry",
        implementation_kind=MethodImplementation.EXPERIMENTAL,
        module="enter_magma.geometry.gene_equivalence",
        function="gene_operator_similarity",
        reference_software="ENTER-MAGMA",
        reference_method="operator_similarity",
        numerical_equivalence=ValidationState.NOT_APPLICABLE,
        null_calibration=ValidationState.NOT_VERIFIED,
        empirical_reproduction=ValidationState.NOT_RUN,
        claim_ceiling=("experimental_diagnostic",),
        notes="ADR-005 experimental diagnostic; cannot promote certified tiers.",
    ),
}


def get_method_entry(method_id: str) -> MethodRegistryEntry:
    if method_id not in DEFAULT_METHOD_REGISTRY:
        raise KeyError(f"Unregistered method_id: {method_id!r}")
    return DEFAULT_METHOD_REGISTRY[method_id]


def list_method_registry() -> tuple[MethodRegistryEntry, ...]:
    return tuple(DEFAULT_METHOD_REGISTRY[k] for k in sorted(DEFAULT_METHOD_REGISTRY))
