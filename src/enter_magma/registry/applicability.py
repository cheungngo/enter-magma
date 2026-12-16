"""Scientific Applicability Contracts for ENTER-inspired patterns (MAG-102)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ApplicabilityContract:
    """Explicit boundary between documentary inspiration and transferred proof."""

    source: str
    source_role: str  # "documentary_inspiration" | "engineering_analogy" | "proved_transfer"
    original_result: str
    adopted_pattern: tuple[str, ...]
    not_transferred: tuple[str, ...]
    verified_in_code: tuple[str, ...]
    user_supplied_assumptions: tuple[str, ...]
    unverified_assumptions: tuple[str, ...]
    permitted_interpretation: str
    genomic_proof_status: str = "NOT_ESTABLISHED"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MATHEMATICAL_APPLICABILITY_REGISTRY: dict[str, ApplicabilityContract] = {
    "Oai265-B": ApplicabilityContract(
        source="Oai265-B",
        source_role="documentary_inspiration",
        original_result="Finite-sample certification protocol for a specified qubit-memory decoder under a declared measurement contract.",
        adopted_pattern=(
            "predeclared_measurement_contract",
            "explicit_uncertainty_budget",
            "inconclusive_outcome",
        ),
        not_transferred=(
            "decoder_specific_coverage_theorem",
            "quantum_channel_error_bounds",
        ),
        verified_in_code=(
            "IntervalKind.HEURISTIC_SENSITIVITY explicit tagging",
            "coverage_verified=False on heuristic LD intervals",
        ),
        user_supplied_assumptions=("Reference LD sample size n_ld", "Ancestry compatibility"),
        unverified_assumptions=("Finite-sample genomic coverage of sqrt(2*log(2/alpha)/n_ld) inflation",),
        permitted_interpretation="Sensitivity heuristic only; must not be reported as a coverage-guaranteed confidence interval.",
        genomic_proof_status="NOT_ESTABLISHED",
    ),
    "Oai290-A": ApplicabilityContract(
        source="Oai290-A",
        source_role="engineering_analogy",
        original_result="Three-way distinction among certified, excluded, and inconclusive outcomes in a boundary-recovery problem.",
        adopted_pattern=("three_way_adjudication", "operational_non_decision_states"),
        not_transferred=("boundary_recovery_theorem_constants",),
        verified_in_code=("AdjudicationOutcome enum", "non-significant != excluded enforcement"),
        user_supplied_assumptions=("Prespecified decision thresholds",),
        unverified_assumptions=("External biological truth of model-based exclusions",),
        permitted_interpretation="Scoped model adjudication separating supported, excluded, and inconclusive outcomes.",
        genomic_proof_status="NOT_ESTABLISHED",
    ),
    "Psy03-C": ApplicabilityContract(
        source="Psy03-C",
        source_role="engineering_analogy",
        original_result="Repeated observations do not automatically provide independent statistical information.",
        adopted_pattern=("multiplicity_conditioning", "stratified_hub_gene_null"),
        not_transferred=("exact_mixing_bound_for_arbitrary_constrained_chains",),
        verified_in_code=("NullSupportCertificate", "direct stratified permutation"),
        user_supplied_assumptions=("Complete pathway collection for multiplicity counting",),
        unverified_assumptions=("Exchangeability within exact multiplicity strata under arbitrary LD",),
        permitted_interpretation="Model-sensitivity diagnostic comparing naive vs. multiplicity-conditioned enrichment.",
        genomic_proof_status="NOT_ESTABLISHED",
    ),
    "Psy03-D": ApplicabilityContract(
        source="Psy03-D",
        source_role="engineering_analogy",
        original_result="Indistinguishable representations require explicit identifiability auditing.",
        adopted_pattern=("gene_relationship_taxonomy", "quadratic_operator_similarity"),
        not_transferred=("universal_identifiability_threshold",),
        verified_in_code=("GeneRelationship enum", "no transitive overmerging of disjoint SNPs"),
        user_supplied_assumptions=("Valid LD reference matrix R",),
        unverified_assumptions=("Gaussian null validity under extreme rare-variant skew",),
        permitted_interpretation="Diagnostic distinguishing exact equivalence from partial overlap and LD connectivity.",
        genomic_proof_status="NOT_ESTABLISHED",
    ),
    "Psy04-B": ApplicabilityContract(
        source="Psy04-B",
        source_role="engineering_analogy",
        original_result="Scheduled data-boundary separation preventing downstream leakage.",
        adopted_pattern=("stage_boundary_tokens", "transitive_loco_fold_manifests"),
        not_transferred=("causal_identification_from_loco_alone",),
        verified_in_code=("LOCOCutValidator", "LOCOFoldManifest digests", "MT-036 metamorphic test"),
        user_supplied_assumptions=("Upstream feature matrices constructed without target-chromosome outcomes",),
        unverified_assumptions=("Absence of hidden trans-chromosome confounding",),
        permitted_interpretation="Computational data-leakage guard across chromosome folds.",
        genomic_proof_status="NOT_ESTABLISHED",
    ),
    "Oai280-C": ApplicabilityContract(
        source="Oai280-C",
        source_role="engineering_analogy",
        original_result="Freeze validation conditions before observing measurements.",
        adopted_pattern=("registered_study_specification", "predeclared_gamma_deduplication_policy"),
        not_transferred=("formal_logical_algebra_completeness_theorem",),
        verified_in_code=("StudySpec schema validation", "explicit GammaDuplicatePolicy"),
        user_supplied_assumptions=("User pre-registration discipline before running analyses",),
        unverified_assumptions=("Absence of informal out-of-band peeking",),
        permitted_interpretation="Configuration-level policy freezing.",
        genomic_proof_status="NOT_ESTABLISHED",
    ),
    "Oai282-A": ApplicabilityContract(
        source="Oai282-A",
        source_role="engineering_analogy",
        original_result="Finite numerical agreement on a fixture does not imply universal equivalence.",
        adopted_pattern=("multi_metric_reference_comparison", "scoped_validation_states"),
        not_transferred=("local_ward_certificate_bounds",),
        verified_in_code=("ReferenceComparisonMetrics", "ValidationState scoping"),
        user_supplied_assumptions=("Representative benchmark fixtures",),
        unverified_assumptions=("Extrapolation to untested genomic architectures",),
        permitted_interpretation="Fixture-scoped numerical parity reporting.",
        genomic_proof_status="NOT_ESTABLISHED",
    ),
}


def get_applicability_contract(source: str) -> ApplicabilityContract:
    if source not in MATHEMATICAL_APPLICABILITY_REGISTRY:
        raise KeyError(f"No applicability contract registered for {source!r}")
    return MATHEMATICAL_APPLICABILITY_REGISTRY[source]
