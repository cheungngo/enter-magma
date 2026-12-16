"""Typed ENTER-SIS 2.1 data contracts, uncertainty reports, certificates, and stage-boundary tokens."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats

from enter_magma._compat import BAR_INCREMENT, ExecutionWitness, Lifted, MissingReason, PValue


class DatumType(str, Enum):
    """Supported imported data modalities (Imported-Datum-Measure-A (ENTER-IMPORTED-DATUM-001))."""

    GWAS_SUMSTATS = "gwas_sumstats"
    LD_MATRIX = "ld_matrix"
    GTF_BUILD = "gtf_build"
    EQTL_TABLE = "eqtl_table"
    HIC_LOOPS = "hic_loops"
    BASELINE_ANNOT = "baseline_annot"
    GENE_FEATURES = "gene_features"
    SPATIAL_GSS = "spatial_gss"


class GenomeBuild(str, Enum):
    """Canonical human genome builds."""

    GRCH37 = "GRCh37"
    GRCH38 = "GRCh38"


class StageName(str, Enum):
    """Ordered causal DAG stages (Psy04-B thm:schedule)."""

    STAGE0_INGEST = "STAGE0_INGEST"
    STAGE1_MAPPING = "STAGE1_MAPPING"
    STAGE2_GENE = "STAGE2_GENE"
    STAGE3_EFFECTOR = "STAGE3_EFFECTOR"
    STAGE4_PATHWAY = "STAGE4_PATHWAY"
    STAGE5_CELLULAR = "STAGE5_CELLULAR"


_STAGE_ORDER: dict[StageName, int] = {
    StageName.STAGE0_INGEST: 0,
    StageName.STAGE1_MAPPING: 1,
    StageName.STAGE2_GENE: 2,
    StageName.STAGE3_EFFECTOR: 3,
    StageName.STAGE4_PATHWAY: 4,
    StageName.STAGE5_CELLULAR: 5,
}


class IntervalKind(str, Enum):
    """Explicit statistical provenance of an uncertainty interval (MAG-001 / §4.2)."""

    ANALYTIC_CONFIDENCE = "analytic_confidence"
    BLOCK_JACKKNIFE = "block_jackknife"
    BOOTSTRAP_PERCENTILE = "bootstrap_percentile"
    PROFILE_LIKELIHOOD = "profile_likelihood"
    SIMULATION_CALIBRATED = "simulation_calibrated"
    PERTURBATION_BOUND = "perturbation_bound"
    HEURISTIC_SENSITIVITY = "heuristic_sensitivity"
    UNAVAILABLE = "unavailable"


class AdjudicationOutcome(str, Enum):
    """Three-way scientific adjudication plus operational non-decision states (Oai290-A / §4.3)."""

    SUPPORTED_WITHIN_MODEL = "SUPPORTED_WITHIN_MODEL"
    EXCLUDED_WITHIN_MODEL = "EXCLUDED_WITHIN_MODEL"
    INCONCLUSIVE = "INCONCLUSIVE"
    NOT_TESTED = "NOT_TESTED"
    UNIDENTIFIABLE = "UNIDENTIFIABLE"
    INVALID_INPUT = "INVALID_INPUT"
    INSUFFICIENT_INFORMATION = "INSUFFICIENT_INFORMATION"
    OUTSIDE_VALIDATED_SCOPE = "OUTSIDE_VALIDATED_SCOPE"


class EvidenceEdgeType(str, Enum):
    """Typed provenance edge in the evidence dependency graph (MAG-901 / §18.3)."""

    DIRECT_INPUT = "DIRECT_INPUT"
    DERIVED_EVIDENCE = "DERIVED_EVIDENCE"
    SHARED_REFERENCE = "SHARED_REFERENCE"
    DEPENDENT_REANALYSIS = "DEPENDENT_REANALYSIS"
    EXTERNAL_REPLICATION = "EXTERNAL_REPLICATION"
    DOCUMENTARY_INSPIRATION = "DOCUMENTARY_INSPIRATION"


@dataclass(frozen=True)
class EvidenceLineage:
    """Shared evidence identifiers preventing same-GWAS double-counting (MAG-901)."""

    gwas_source_id: str
    cohort_id: str
    reference_panel_id: str
    molecular_dataset_id: str | None = None
    annotation_source_id: str | None = None
    analysis_family_id: str = "enter_magma"


@dataclass(frozen=True)
class VariantKey:
    """Canonical build-anchored variant identity independent of rsID (MAG-201)."""

    genome_build: GenomeBuild
    chromosome: str
    position: int
    reference: str
    alternate: str

    def canonical_id(self) -> str:
        chrom = self.chromosome.removeprefix("chr").removeprefix("CHR")
        return f"{self.genome_build.value}:{chrom}:{self.position}:{self.reference.upper()}:{self.alternate.upper()}"


@dataclass(frozen=True)
class VariantUniverseReport:
    """Explicit summary of variant harmonization and exclusions (MAG-201)."""

    input_records: int
    unique_variants: int
    duplicate_variants: int
    ambiguous_variants: int
    allele_mismatches: int
    reference_missing: int
    harmonized_variants: int
    excluded_by_reason: dict[str, int] = field(default_factory=dict)


def _canonical_array_digest(arr: np.ndarray) -> str:
    """Hash shape, dtype, and contiguous float64 bytes together (MAG-202)."""
    contig = np.ascontiguousarray(arr, dtype=np.float64)
    h = hashlib.sha256()
    h.update(f"shape={contig.shape};dtype={contig.dtype.str};".encode("utf-8"))
    h.update(contig.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class ImportedDatumCertificate:
    """Versioned, SHA-256 hashed imported datum certificate (Imported-Datum-Measure-A (ENTER-IMPORTED-DATUM-001))."""

    datum_type: DatumType
    sha256: str
    genome_build: GenomeBuild
    source_uri: str
    version: str
    n_samples: int | None = None
    ancestry: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_bytes(
        cls,
        payload: bytes,
        *,
        datum_type: DatumType,
        genome_build: GenomeBuild,
        source_uri: str,
        version: str = "2.0",
        n_samples: int | None = None,
        ancestry: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ImportedDatumCertificate:
        digest = hashlib.sha256(payload).hexdigest()
        return cls(
            datum_type=datum_type,
            sha256=digest,
            genome_build=genome_build,
            source_uri=source_uri,
            version=version,
            n_samples=n_samples,
            ancestry=ancestry,
            metadata=dict(metadata) if metadata is not None else {},
        )

    @classmethod
    def from_array(
        cls,
        arr: np.ndarray,
        *,
        datum_type: DatumType,
        genome_build: GenomeBuild,
        source_uri: str,
        version: str = "2.0",
        n_samples: int | None = None,
        ancestry: str | None = None,
        variant_ids: Sequence[str] | None = None,
        effect_alleles: Sequence[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ImportedDatumCertificate:
        contig = np.ascontiguousarray(arr, dtype=np.float64)
        digest = _canonical_array_digest(contig)
        meta = dict(metadata) if metadata is not None else {}
        meta["shape"] = list(contig.shape)
        meta["dtype"] = str(contig.dtype)
        if variant_ids is not None:
            meta["variant_order_sha256"] = hashlib.sha256(
                "\n".join(str(v) for v in variant_ids).encode("utf-8")
            ).hexdigest()
        if effect_alleles is not None:
            meta["allele_orientation_sha256"] = hashlib.sha256(
                "\n".join(str(a).upper() for a in effect_alleles).encode("utf-8")
            ).hexdigest()
        return cls(
            datum_type=datum_type,
            sha256=digest,
            genome_build=genome_build,
            source_uri=source_uri,
            version=version,
            n_samples=n_samples,
            ancestry=ancestry,
            metadata=meta,
        )

    def verify_array(
        self,
        arr: np.ndarray,
        *,
        variant_ids: Sequence[str] | None = None,
        effect_alleles: Sequence[str] | None = None,
    ) -> bool:
        """Verify that ``arr`` (and optional SNP/allele order) matches this certificate (MAG-202)."""
        if _canonical_array_digest(arr) != self.sha256:
            return False
        if variant_ids is not None and "variant_order_sha256" in self.metadata:
            v_hash = hashlib.sha256("\n".join(str(v) for v in variant_ids).encode("utf-8")).hexdigest()
            if v_hash != self.metadata["variant_order_sha256"]:
                return False
        if effect_alleles is not None and "allele_orientation_sha256" in self.metadata:
            a_hash = hashlib.sha256("\n".join(str(a).upper() for a in effect_alleles).encode("utf-8")).hexdigest()
            if a_hash != self.metadata["allele_orientation_sha256"]:
                return False
        return True

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        datum_type: DatumType,
        genome_build: GenomeBuild,
        version: str = "2.0",
        n_samples: int | None = None,
        ancestry: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ImportedDatumCertificate:
        p = Path(path)
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return cls(
            datum_type=datum_type,
            sha256=h.hexdigest(),
            genome_build=genome_build,
            source_uri=str(p),
            version=version,
            n_samples=n_samples,
            ancestry=ancestry,
            metadata=dict(metadata) if metadata is not None else {},
        )


@dataclass(frozen=True)
class LDReferenceCertificate:
    """Matrix-, variant-order-, and allele-bound LD reference certificate (MAG-202)."""

    file_sha256: str
    canonical_matrix_sha256: str
    variant_order_sha256: str
    allele_orientation_sha256: str
    shape: tuple[int, int]
    dtype: str
    genome_build: str
    population: str
    sample_size: int
    construction_method: str = "empirical_correlation"
    regularization: str = "none"

    @classmethod
    def from_matrix(
        cls,
        R: np.ndarray,
        variant_ids: Sequence[str],
        effect_alleles: Sequence[str],
        *,
        genome_build: GenomeBuild | str,
        population: str,
        sample_size: int,
        file_sha256: str | None = None,
        construction_method: str = "empirical_correlation",
        regularization: str = "none",
    ) -> LDReferenceCertificate:
        arr = np.ascontiguousarray(R, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise ValueError(f"LD matrix must be square 2D, got {arr.shape}")
        if len(variant_ids) != arr.shape[0] or len(effect_alleles) != arr.shape[0]:
            raise ValueError("variant_ids and effect_alleles must match matrix dimension.")
        mat_hash = _canonical_array_digest(arr)
        v_hash = hashlib.sha256("\n".join(str(v) for v in variant_ids).encode("utf-8")).hexdigest()
        a_hash = hashlib.sha256("\n".join(str(a).upper() for a in effect_alleles).encode("utf-8")).hexdigest()
        build_s = genome_build.value if isinstance(genome_build, GenomeBuild) else str(genome_build)
        return cls(
            file_sha256=file_sha256 or mat_hash,
            canonical_matrix_sha256=mat_hash,
            variant_order_sha256=v_hash,
            allele_orientation_sha256=a_hash,
            shape=(int(arr.shape[0]), int(arr.shape[1])),
            dtype=str(arr.dtype),
            genome_build=build_s,
            population=str(population),
            sample_size=int(sample_size),
            construction_method=construction_method,
            regularization=regularization,
        )

    def verify_matrix(
        self,
        R: np.ndarray,
        variant_ids: Sequence[str] | None = None,
        effect_alleles: Sequence[str] | None = None,
    ) -> bool:
        arr = np.ascontiguousarray(R, dtype=np.float64)
        if arr.shape != self.shape:
            return False
        if _canonical_array_digest(arr) != self.canonical_matrix_sha256:
            return False
        if variant_ids is not None:
            v_hash = hashlib.sha256("\n".join(str(v) for v in variant_ids).encode("utf-8")).hexdigest()
            if v_hash != self.variant_order_sha256:
                return False
        if effect_alleles is not None:
            a_hash = hashlib.sha256("\n".join(str(a).upper() for a in effect_alleles).encode("utf-8")).hexdigest()
            if a_hash != self.allele_orientation_sha256:
                return False
        return True

    def to_imported_certificate(self, source_uri: str = "memory://ld_reference") -> ImportedDatumCertificate:
        return ImportedDatumCertificate(
            datum_type=DatumType.LD_MATRIX,
            sha256=self.canonical_matrix_sha256,
            genome_build=GenomeBuild(self.genome_build),
            source_uri=source_uri,
            version="2.0",
            n_samples=self.sample_size,
            ancestry=self.population,
            metadata={
                "shape": list(self.shape),
                "dtype": self.dtype,
                "variant_order_sha256": self.variant_order_sha256,
                "allele_orientation_sha256": self.allele_orientation_sha256,
                "regularization": self.regularization,
            },
        )


def verify_build_consistency(certificates: Sequence[ImportedDatumCertificate]) -> GenomeBuild:
    """Verify all imported data share an identical genome build; fail closed on mismatch."""
    if not certificates:
        raise ValueError("Cannot verify genome build consistency on an empty certificate list.")
    builds = {c.genome_build for c in certificates}
    if len(builds) > 1:
        summary = ", ".join(f"{c.datum_type.value}={c.genome_build.value}" for c in certificates)
        raise ValueError(f"Genome build mismatch across imported datums: {summary}")
    return certificates[0].genome_build


@dataclass(frozen=True)
class UncertaintyReport:
    """Scoped uncertainty interval separating calibrated coverage from sensitivity heuristics (MAG-001)."""

    estimand: str
    interval_kind: IntervalKind
    estimate: Lifted[float]
    lower: Lifted[float]
    upper: Lifted[float]
    nominal_coverage: Lifted[float]
    coverage_verified: bool
    calibration_scope: str
    assumptions: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()


@dataclass(frozen=True)
class CertificationInterval:
    """Heuristic LD-sensitivity interval (HEURISTIC_LD_SENSITIVITY_V1; MAG-001).

    Retained for backward compatibility with v1.0.0 callers. Explicitly sets
    ``interval_kind=IntervalKind.HEURISTIC_SENSITIVITY`` and
    ``coverage_verified=False`` because documentary inspiration from Oai265-B
    does not establish finite-sample genomic coverage.
    """

    estimate: Lifted[float]
    lower: Lifted[float]
    upper: Lifted[float]
    alpha: float
    n_effective: int
    cov_error_bound: Lifted[float]
    method: str
    interval_kind: IntervalKind = IntervalKind.HEURISTIC_SENSITIVITY
    coverage_verified: bool = False

    def to_uncertainty_report(self, estimand: str) -> UncertaintyReport:
        return UncertaintyReport(
            estimand=estimand,
            interval_kind=IntervalKind.UNAVAILABLE if self.estimate.is_missing else self.interval_kind,
            estimate=self.estimate,
            lower=self.lower,
            upper=self.upper,
            nominal_coverage=Lifted.observed(1.0 - self.alpha) if not self.estimate.is_missing else Lifted.missing(MissingReason.NOT_PROVIDED),
            coverage_verified=self.coverage_verified,
            calibration_scope="uncalibrated_heuristic_ld_sensitivity",
            assumptions=("Heuristic sqrt(2*log(2/alpha)/n_ld) perturbation term",),
            limitations=("Does not carry a proved genomic coverage guarantee (MAG-001).",),
        )

    @classmethod
    def from_estimate(
        cls,
        estimate: float,
        se: float,
        *,
        n_ld: int,
        alpha: float = 0.05,
        method: str = "HEURISTIC_LD_SENSITIVITY_V1",
    ) -> CertificationInterval:
        if (
            not math.isfinite(estimate)
            or not math.isfinite(se)
            or se < 0.0
            or n_ld <= 1
            or not (0.0 < alpha < 1.0)
        ):
            return cls(
                estimate=Lifted.missing(MissingReason.NON_FINITE, observed=estimate),
                lower=Lifted.missing(MissingReason.NON_FINITE, observed=se),
                upper=Lifted.missing(MissingReason.NON_FINITE, sample_count=n_ld),
                alpha=alpha,
                n_effective=max(0, int(n_ld)),
                cov_error_bound=Lifted.missing(MissingReason.UNDERPOWERED, sample_count=n_ld),
                method=method,
                interval_kind=IntervalKind.UNAVAILABLE,
                coverage_verified=False,
            )
        z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
        cov_err = math.sqrt(2.0 * math.log(2.0 / alpha) / float(n_ld))
        half_width = z_crit * math.sqrt(se * se + (cov_err * max(abs(estimate), 1.0)) ** 2)
        return cls(
            estimate=Lifted.observed(float(estimate)),
            lower=Lifted.observed(float(estimate - half_width)),
            upper=Lifted.observed(float(estimate + half_width)),
            alpha=float(alpha),
            n_effective=int(n_ld),
            cov_error_bound=Lifted.observed(float(cov_err)),
            method=method,
            interval_kind=IntervalKind.HEURISTIC_SENSITIVITY,
            coverage_verified=False,
        )


@dataclass(frozen=True)
class SampleSizeContract:
    """Explicit GWAS sample-size provenance (compatible with enter-twas 3.1.0)."""

    trait_name: str
    trait_type: str
    n_total: int
    n_cases: int | None = None
    n_controls: int | None = None

    def __post_init__(self) -> None:
        if self.n_total <= 0:
            raise ValueError(f"n_total must be positive, got {self.n_total}")
        if self.trait_type not in {"binary", "quantitative"}:
            raise ValueError(f"trait_type must be 'binary' or 'quantitative', got {self.trait_type!r}")
        if self.trait_type == "binary":
            if self.n_cases is None or self.n_controls is None:
                raise ValueError("Binary traits require explicit n_cases and n_controls.")
            if self.n_cases <= 0 or self.n_controls <= 0:
                raise ValueError("n_cases and n_controls must be strictly positive.")

    @property
    def n_effective(self) -> float:
        if self.trait_type == "binary" and self.n_cases and self.n_controls:
            return 4.0 / (1.0 / self.n_cases + 1.0 / self.n_controls)
        return float(self.n_total)


class GeneRelationship(str, Enum):
    """Distinguished gene-pair LD/variant relationships (MAG-406)."""

    IDENTICAL_VARIANT_UNIVERSE = "identical"
    EXACT_STATISTICAL_EQUIVALENCE = "exact_equivalence"
    NEAR_EQUIVALENCE = "near_equivalence"
    PARTIAL_VARIANT_OVERLAP = "partial_overlap"
    LD_CONNECTED = "ld_connected"
    DISTINCT = "distinct"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class GeneEquivalenceClass:
    """LD-duplicate gene equivalence class with explicit relationship granularity (MAG-406)."""

    class_id: str
    genes: tuple[str, ...]
    max_pairwise_r2: float
    shared_snp_fraction: float
    representative_gene: str
    relationship: GeneRelationship = GeneRelationship.EXACT_STATISTICAL_EQUIVALENCE
    min_pairwise_overlap: float = 1.0


@dataclass(frozen=True)
class GeneTestContract:
    """Stage 2 gene-level association contract."""

    gene_id: str
    chromosome: str
    n_snps: int
    mbat_combo_p: PValue
    mbat_p: PValue
    fastbat_p: PValue
    magma_mean_p: PValue
    magma_top1_p: PValue
    masking_delta: Lifted[float]
    masking_flagged: bool
    cert_interval: CertificationInterval
    ld_certificate_sha256: str
    evidence_class: str = "unspecified"
    equivalence_class_id: str | None = None
    method_mode: str = "enter_multigamma"
    fastbat_shared_kernel: bool = True
    adjudication: AdjudicationOutcome = AdjudicationOutcome.INCONCLUSIVE
    uncertainty: UncertaintyReport | None = None
    component_records: tuple[dict[str, Any], ...] = ()
    masking_status: str = "UNIDENTIFIABLE"


@dataclass(frozen=True)
class NullSupportCertificate:
    """Null identifiability and frozen-stratum audit for permutation tests (MAG-603)."""

    n_genes: int
    n_exchangeable_genes: int
    n_frozen_genes: int
    n_multiplicity_strata: int
    n_singleton_strata: int
    n_distinct_null_statistics: int
    null_variance: Lifted[float]
    minimum_attainable_p: float
    n_exceedances: int
    status: str  # VALID_EXCHANGEABLE_NULL | PARTIALLY_FROZEN_NULL | DEGENERATE_NULL | INSUFFICIENT_NULL_SUPPORT


@dataclass(frozen=True)
class OverlapNullContract:
    """Stage 4 overlap-aware null configuration (Psy03-C + MAG-602..605)."""

    pathway_id: str
    pathway_size: int
    mean_gene_multiplicity: float
    max_gene_multiplicity: int
    n_sweeps: int
    min_theoretical_sweeps: int
    naive_p: PValue
    overlap_aware_p: PValue
    hub_driven_flag: bool
    disagreement_category: str = "UNIDENTIFIABLE"
    n_permutations: int = 200
    n_exceedances: int = 0
    minimum_attainable_p: float = 1.0 / 201.0
    resolution_limited: bool = False
    monte_carlo_ci_lower: Lifted[float] = field(default_factory=lambda: Lifted.missing(MissingReason.NOT_PROVIDED))
    monte_carlo_ci_upper: Lifted[float] = field(default_factory=lambda: Lifted.missing(MissingReason.NOT_PROVIDED))
    null_support: NullSupportCertificate | None = None


@dataclass(frozen=True)
class NullModelDisagreementReport:
    """Compares naive competitive regression vs. overlap-aware null (MAG-604)."""

    n_pathways: int
    alpha: float
    naive_significant: int
    overlap_aware_significant: int
    hub_driven_false_positives: tuple[str, ...]  # retained alias for naive_only_pathways
    disagreement_rate: float
    pathway_contracts: tuple[OverlapNullContract, ...]
    naive_only_pathways: tuple[str, ...] = ()
    overlap_aware_only_pathways: tuple[str, ...] = ()
    concordant_support_pathways: tuple[str, ...] = ()


@dataclass(frozen=True)
class StageBoundaryToken:
    """Scheduled-ancestor DAG stage boundary certificate (Psy04-B thm:schedule)."""

    stage: StageName
    ancestors: tuple[StageName, ...]
    datum_hashes: tuple[str, ...]
    loco_verified: bool = False

    def verify_predecessor(self, required_stage: StageName) -> None:
        if _STAGE_ORDER[required_stage] >= _STAGE_ORDER[self.stage]:
            raise ValueError(
                f"Causal DAG violation: {required_stage.value} is not a strict ancestor of {self.stage.value}."
            )
        if required_stage not in self.ancestors:
            raise ValueError(
                f"Missing required stage ancestor {required_stage.value} for {self.stage.value}."
            )


@dataclass(frozen=True)
class StudyManifestV2:
    """Provenance manifest aligned to study_manifest_v2.json across ENTER-SIS 2.1."""

    study_id: str
    package: str = "enter-magma"
    package_version: str = "2.0.0"
    sis_version: str = "2.1"
    bar_increment: int = BAR_INCREMENT
    created_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    datum_certificates: tuple[ImportedDatumCertificate, ...] = ()
    stage_tokens: tuple[StageBoundaryToken, ...] = ()
    execution_witnesses: tuple[ExecutionWitness, ...] = ()
    open_obligations: tuple[dict[str, str], ...] = ()
    notes: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        def _default(obj: Any) -> Any:
            if isinstance(obj, Enum):
                return obj.value
            raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

        return json.dumps(asdict(self), indent=2, sort_keys=True, default=_default)
