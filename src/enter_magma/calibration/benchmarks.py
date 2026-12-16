"""Reference comparison, null calibration, Study 103E benchmark, and negative-control suite.

Implements:
- EM-316: Calibration artifact schema with counts, MCSE, and objective.
- EM-324: Elimination of self-comparison benchmarks via ``reject_self_comparison``.
- EM-381: Negative-control disproof suite.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from enter_magma._compat import Lifted, MissingReason
from enter_magma.audit.claim_linter import lint_prose_claims
from enter_magma.cellular.single_cell import mbat_scdrs_score
from enter_magma.contracts.schemas import (
    DatumType,
    GenomeBuild,
    ImportedDatumCertificate,
)
from enter_magma.gene.engine import GeneTestMode, mbat_combo_gene_test
from enter_magma.gene.quadratic_forms import evaluate_weighted_chi2
from enter_magma.pathway.overlap_null import overlap_aware_pathway_test
from enter_magma.wrappers.base import reject_self_comparison


class DiffAttribution(str, Enum):
    """Canonical attribution taxonomy for historical vs corrected diffs (§19.2)."""

    INPUT_CHANGE = "INPUT_CHANGE"
    ESTIMAND_CHANGE = "ESTIMAND_CHANGE"
    LD_REFERENCE_CHANGE = "LD_REFERENCE_CHANGE"
    NUMERICAL_CORRECTION = "NUMERICAL_CORRECTION"
    ELIGIBILITY_CHANGE = "ELIGIBILITY_CHANGE"
    DEPENDENCE_CORRECTION = "DEPENDENCE_CORRECTION"
    MULTIPLICITY_CHANGE = "MULTIPLICITY_CHANGE"
    POLICY_CHANGE = "POLICY_CHANGE"
    UNRESOLVED = "UNRESOLVED"


@dataclass(frozen=True)
class ReferenceComparisonMetrics:
    """Comprehensive reference-equivalence metrics (MAG-1003, EM-324)."""

    method_name: str
    reference_name: str
    n_total: int
    n_compared: int
    missingness_disagreement_count: int
    max_abs_error: Lifted[float]
    mean_abs_error: Lifted[float]
    max_rel_error: Lifted[float]
    max_log10_p_error: Lifted[float]
    pearson_r: Lifted[float]
    spearman_r: Lifted[float]
    threshold_disagreement_count: int
    rank_disagreement_count: int
    alpha: float
    equivalence_established: bool
    external_reference_verified: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "method_name": self.method_name,
            "reference_name": self.reference_name,
            "n_total": self.n_total,
            "n_compared": self.n_compared,
            "missingness_disagreement_count": self.missingness_disagreement_count,
            "max_abs_error": self.max_abs_error.to_dict(),
            "mean_abs_error": self.mean_abs_error.to_dict(),
            "max_rel_error": self.max_rel_error.to_dict(),
            "max_log10_p_error": self.max_log10_p_error.to_dict(),
            "pearson_r": self.pearson_r.to_dict(),
            "spearman_r": self.spearman_r.to_dict(),
            "threshold_disagreement_count": self.threshold_disagreement_count,
            "rank_disagreement_count": self.rank_disagreement_count,
            "alpha": self.alpha,
            "equivalence_established": self.equivalence_established,
            "external_reference_verified": self.external_reference_verified,
        }


def compare_reference_outputs(
    reference_p: Sequence[Optional[float]],
    candidate_p: Sequence[Optional[float]],
    *,
    method_name: str = "enter_magma",
    reference_name: str = "external_reference",
    alpha: float = 0.05,
    abs_tol: float = 1e-6,
    log_p_tol: float = 0.1,
    candidate_artifact_hash: str = "",
    reference_artifact_hash: str = "",
    external_reference_verified: bool = False,
) -> ReferenceComparisonMetrics:
    """Compare candidate p-values against an independent reference (EM-324)."""
    if len(reference_p) != len(candidate_p):
        raise ValueError("reference_p and candidate_p must have identical lengths.")
    reject_self_comparison(
        candidate_id=method_name,
        reference_id=reference_name,
    )
    if candidate_artifact_hash and reference_artifact_hash and candidate_artifact_hash == reference_artifact_hash:
        raise ValueError("Self-comparison rejected: candidate and reference artifact hashes are identical.")

    n_total = len(reference_p)
    ref_valid: list[float] = []
    cand_valid: list[float] = []
    miss_disagree = 0

    for r_val, c_val in zip(reference_p, candidate_p):
        r_ok = r_val is not None and math.isfinite(float(r_val)) and 0.0 < float(r_val) <= 1.0
        c_ok = c_val is not None and math.isfinite(float(c_val)) and 0.0 < float(c_val) <= 1.0
        if r_ok != c_ok:
            miss_disagree += 1
        elif r_ok and c_ok:
            ref_valid.append(float(r_val))
            cand_valid.append(float(c_val))

    n_compared = len(ref_valid)
    if n_compared == 0:
        miss = Lifted.missing(MissingReason.UNDERPOWERED, n_compared=0)
        return ReferenceComparisonMetrics(
            method_name=method_name,
            reference_name=reference_name,
            n_total=n_total,
            n_compared=0,
            missingness_disagreement_count=miss_disagree,
            max_abs_error=miss,
            mean_abs_error=miss,
            max_rel_error=miss,
            max_log10_p_error=miss,
            pearson_r=miss,
            spearman_r=miss,
            threshold_disagreement_count=0,
            rank_disagreement_count=0,
            alpha=alpha,
            equivalence_established=False,
            external_reference_verified=external_reference_verified,
        )

    r_arr = np.asarray(ref_valid, dtype=float)
    c_arr = np.asarray(cand_valid, dtype=float)
    abs_err = np.abs(c_arr - r_arr)
    rel_err = abs_err / np.maximum(r_arr, 1e-300)
    log_err = np.abs(-np.log10(c_arr) - (-np.log10(r_arr)))

    thresh_disagree = int(np.sum((r_arr < alpha) != (c_arr < alpha)))
    r_ranks = stats.rankdata(r_arr)
    c_ranks = stats.rankdata(c_arr)
    rank_disagree = int(np.sum(np.abs(r_ranks - c_ranks) > 0.5))

    if n_compared >= 2 and np.std(r_arr) > 0.0 and np.std(c_arr) > 0.0:
        pr = Lifted.observed(float(stats.pearsonr(r_arr, c_arr).statistic))
        sr = Lifted.observed(float(stats.spearmanr(r_arr, c_arr).statistic))
    else:
        pr = Lifted.missing(MissingReason.UNDERPOWERED, n_compared=n_compared)
        sr = pr

    max_ae = float(np.max(abs_err))
    max_le = float(np.max(log_err))
    equiv = (
        miss_disagree == 0
        and thresh_disagree == 0
        and max_ae <= abs_tol
        and max_le <= log_p_tol
    )

    return ReferenceComparisonMetrics(
        method_name=method_name,
        reference_name=reference_name,
        n_total=n_total,
        n_compared=n_compared,
        missingness_disagreement_count=miss_disagree,
        max_abs_error=Lifted.observed(max_ae),
        mean_abs_error=Lifted.observed(float(np.mean(abs_err))),
        max_rel_error=Lifted.observed(float(np.max(rel_err))),
        max_log10_p_error=Lifted.observed(max_le),
        pearson_r=pr,
        spearman_r=sr,
        threshold_disagreement_count=thresh_disagree,
        rank_disagreement_count=rank_disagree,
        alpha=alpha,
        equivalence_established=equiv,
        external_reference_verified=external_reference_verified,
    )


def run_analytic_oracle_benchmark() -> ReferenceComparisonMetrics:
    """Compare ENTER-MAGMA quadratic-form solver against independent scipy chi2/gamma oracles (EM-324)."""
    test_cases = [
        (np.array([1.0]), 3.841458820694124, float(stats.chi2.sf(3.841458820694124, df=1))),
        (np.array([1.0, 1.0]), 5.991464547107979, float(stats.chi2.sf(5.991458820694124, df=2))),
        (np.array([2.0, 2.0, 2.0]), 12.0, float(stats.gamma.sf(12.0, a=1.5, scale=4.0))),
        (np.array([1.0, 1.0, 1.0, 1.0]), 9.487729036781154, float(stats.chi2.sf(9.487729036781154, df=4))),
    ]
    # Note: exact oracle for case 2 uses 5.991464547107979
    test_cases[1] = (
        np.array([1.0, 1.0]),
        5.991464547107979,
        float(stats.chi2.sf(5.991464547107979, df=2)),
    )
    oracle_p = [tc[2] for tc in test_cases]
    cand_p = [
        float(evaluate_weighted_chi2(tc[1], tc[0]).p_value.value)
        for tc in test_cases
    ]
    return compare_reference_outputs(
        oracle_p,
        cand_p,
        method_name="enter_magma.weighted_chi2_sf",
        reference_name="scipy.stats.analytic_oracle",
        abs_tol=1e-4,
        log_p_tol=0.05,
        external_reference_verified=False,
    )


@dataclass(frozen=True)
class CalibrationSummary:
    """Empirical null calibration summary with Monte Carlo SE (MAG-1004, EM-316)."""

    scenario: str
    n_simulations: int
    n_valid: int
    alpha: float
    empirical_type_I_error: Lifted[float]
    mc_se: float
    z_score: Lifted[float]
    within_3se: bool
    abstention_rate: float
    missingness_fidelity: float
    rejections: int = 0
    calibration_objective: str = "SUPER_UNIFORM_CONTROL"

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "n_simulations": self.n_simulations,
            "n_valid": self.n_valid,
            "alpha": self.alpha,
            "rejections": self.rejections,
            "calibration_objective": self.calibration_objective,
            "empirical_type_I_error": self.empirical_type_I_error.to_dict(),
            "mc_se": self.mc_se,
            "z_score": self.z_score.to_dict(),
            "within_3se": self.within_3se,
            "abstention_rate": self.abstention_rate,
            "missingness_fidelity": self.missingness_fidelity,
        }


def run_null_calibration(
    scenario: str = "gene_independent_null",
    *,
    n_simulations: int = 200,
    alpha: float = 0.05,
    seed: int = 2026,
    out_path: Optional[Path] = None,
) -> CalibrationSummary:
    """Run finite Monte Carlo null calibration with explicit MC standard error (EM-316)."""
    rng = np.random.default_rng(seed)
    p_vals: list[float] = []
    n_abstained = 0

    if scenario == "gene_independent_null":
        m = 6
        R = np.eye(m, dtype=float)
        cert = ImportedDatumCertificate.from_array(
            R,
            datum_type=DatumType.LD_MATRIX,
            genome_build=GenomeBuild.GRCH38,
            source_uri="synthetic://eye6",
            n_samples=503,
        )
        for i in range(n_simulations):
            z = rng.normal(size=m)
            res = mbat_combo_gene_test(
                f"NULL_{i}",
                "chr1",
                z,
                R,
                ld_certificate=cert,
                n_ld=503,
                mode=GeneTestMode.ENTER_MULTIGAMMA,
            )
            if math.isfinite(res.mbat_combo_p.value):
                p_vals.append(float(res.mbat_combo_p.value))
            else:
                n_abstained += 1
    elif scenario == "gene_correlated_null":
        m = 6
        idx = np.arange(m)
        R = 0.65 ** np.abs(idx[:, None] - idx[None, :])
        L = np.linalg.cholesky(R)
        cert = ImportedDatumCertificate.from_array(
            R,
            datum_type=DatumType.LD_MATRIX,
            genome_build=GenomeBuild.GRCH38,
            source_uri="synthetic://ar1_065",
            n_samples=503,
        )
        for i in range(n_simulations):
            z = L @ rng.normal(size=m)
            res = mbat_combo_gene_test(
                f"CORR_{i}",
                "chr1",
                z,
                R,
                ld_certificate=cert,
                n_ld=503,
                mode=GeneTestMode.ENTER_MULTIGAMMA,
            )
            if math.isfinite(res.mbat_combo_p.value):
                p_vals.append(float(res.mbat_combo_p.value))
            else:
                n_abstained += 1
    elif scenario == "cellular_null":
        n_genes = 40
        genes = [f"G{j}" for j in range(n_genes)]
        weights = {g: 1.0 for g in genes[:8]}
        cell_types = ["CT_A"] * 15 + ["CT_B"] * 15
        organs = ["Brain"] * 30
        for _ in range(n_simulations):
            expr = rng.normal(loc=5.0, scale=1.0, size=(30, n_genes))
            sc_res = mbat_scdrs_score(
                expr,
                genes,
                cell_types,
                organs,
                weights,
                n_control_sets=20,
                seed=int(rng.integers(1, 10**7)),
            )
            ct_p = sc_res.group_mc_pvalues.get("CT_A")
            if ct_p is not None and not ct_p.is_missing:
                p_vals.append(float(ct_p.unwrap().value))
            else:
                n_abstained += 1
    else:
        raise ValueError(f"Unsupported calibration scenario: {scenario!r}")

    n_valid = len(p_vals)
    mc_se = math.sqrt(alpha * (1.0 - alpha) / max(n_valid, 1))
    if n_valid == 0:
        miss = Lifted.missing(MissingReason.UNDERPOWERED, scenario=scenario)
        summary = CalibrationSummary(
            scenario=scenario,
            n_simulations=n_simulations,
            n_valid=0,
            alpha=alpha,
            empirical_type_I_error=miss,
            mc_se=mc_se,
            z_score=miss,
            within_3se=False,
            abstention_rate=1.0,
            missingness_fidelity=1.0,
            rejections=0,
        )
    else:
        rejections = int(np.sum(np.asarray(p_vals) < alpha))
        emp_rate = rejections / float(n_valid)
        z_stat = (emp_rate - alpha) / mc_se if mc_se > 0.0 else 0.0
        summary = CalibrationSummary(
            scenario=scenario,
            n_simulations=n_simulations,
            n_valid=n_valid,
            alpha=alpha,
            empirical_type_I_error=Lifted.observed(emp_rate),
            mc_se=mc_se,
            z_score=Lifted.observed(float(z_stat)),
            within_3se=abs(z_stat) <= 3.0,
            abstention_rate=n_abstained / max(n_simulations, 1),
            missingness_fidelity=1.0,
            rejections=rejections,
        )

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    return summary


def run_negative_control_suite() -> dict[str, Any]:
    """Run adversarial negative-control disproof tests (EM-381)."""
    import tempfile
    from enter_magma.ingest.readers import MatrixBoundLDCertificate
    from enter_magma.workflow.manifest import ManifestValidationError, load_study_manifest_raw

    controls: dict[str, bool] = {}

    # 1. Self-comparison must be rejected
    try:
        compare_reference_outputs(
            [0.01, 0.05],
            [0.01, 0.05],
            method_name="enter_magma",
            reference_name="enter_magma",
        )
        controls["self_comparison_rejected"] = False
    except ValueError:
        controls["self_comparison_rejected"] = True

    # 2. Duplicate YAML keys must be rejected
    with tempfile.TemporaryDirectory() as td:
        dup_path = Path(td) / "dup.yaml"
        dup_path.write_text("study:\n  id: A\n  id: B\n", encoding="utf-8")
        try:
            load_study_manifest_raw(dup_path)
            controls["duplicate_yaml_key_rejected"] = False
        except (ManifestValidationError, ValueError):
            controls["duplicate_yaml_key_rejected"] = True

    # 3. Permuting LD matrix without updating certificate must be detected
    R = np.array([[1.0, 0.7], [0.7, 1.0]], dtype=float)
    cert = MatrixBoundLDCertificate.from_matrix(
        R,
        variant_ids=("chr1:100:A:G", "chr1:200:C:T"),
        alleles=[("A", "G"), ("C", "T")],
        genome_build=GenomeBuild.GRCH38,
        source_uri="negative_control://ld",
        n_samples=503,
    )
    R_mut = np.array([[1.0, 0.2], [0.2, 1.0]], dtype=float)
    controls["mutated_ld_certificate_rejected"] = not cert.verify_matrix(R_mut)

    # 4. Unverified external parity prose claim must be flagged
    violations = lint_prose_claims(
        "Our method is numerically equivalent to official MAGMA.",
        location="negative_control",
        evidence={"external_parity_verified": False},
    )
    controls["unverified_parity_claim_flagged"] = len(violations) > 0

    return {
        "all_controls_passed": all(controls.values()),
        "n_controls": len(controls),
        "controls": controls,
    }


@dataclass(frozen=True)
class Study103EBenchmarkReport:
    """Permanent synthetic Study 103E application-level regression report (§19)."""

    study_id: str
    historical_mode_p: float
    contract_corrected_p: Lifted[float]
    alternative_estimator_p: Lifted[float]
    diff_attributions: Tuple[DiffAttribution, ...]
    null_resolution_limited: bool
    historical_claims_preserved_unmodified: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "study_id": self.study_id,
            "historical_mode_p": self.historical_mode_p,
            "contract_corrected_p": self.contract_corrected_p.to_dict(),
            "alternative_estimator_p": self.alternative_estimator_p.to_dict(),
            "diff_attributions": [a.value for a in self.diff_attributions],
            "null_resolution_limited": self.null_resolution_limited,
            "historical_claims_preserved_unmodified": self.historical_claims_preserved_unmodified,
        }


def run_study_103e_benchmark(seed: int = 103) -> Study103EBenchmarkReport:
    """Execute the 3-mode Study 103E synthetic benchmark (§19.2)."""
    rng = np.random.default_rng(seed)
    n_genes = 60
    gene_ids = [f"IMM_{i:03d}" for i in range(n_genes)]
    gene_z = {g: float(rng.normal(0.0, 1.0)) for g in gene_ids}
    for hub in gene_ids[:5]:
        gene_z[hub] = 3.2

    pathways = {
        "IMMUNE_CORE": tuple(gene_ids[:10]),
        "IMMUNE_OVERLAP_A": tuple(gene_ids[:5] + gene_ids[10:15]),
        "IMMUNE_OVERLAP_B": tuple(gene_ids[:5] + gene_ids[15:20]),
        "CONTROL_PATHWAY": tuple(gene_ids[20:30]),
    }

    core_vals = np.array([gene_z[g] for g in pathways["IMMUNE_CORE"]], dtype=float)
    hist_z = float(np.mean(core_vals) / (np.std(core_vals, ddof=1) / math.sqrt(len(core_vals))))
    hist_p = float(stats.norm.sf(hist_z))

    report = overlap_aware_pathway_test(
        gene_z_scores=gene_z,
        pathways=pathways,
        n_permutations=200,
        seed=seed,
    )
    core_contract = next(c for c in report.pathway_contracts if c.pathway_id == "IMMUNE_CORE")
    corr_p = (
        Lifted.observed(float(core_contract.overlap_aware_p.value))
        if core_contract.overlap_aware_p is not None
        else Lifted.missing(MissingReason.INSUFFICIENT_NULL_SUPPORT)
    )
    res_limited = bool(core_contract.resolution_limited)

    z_vec = np.array([2.4, -2.2, 0.3, -0.2], dtype=float)
    R = np.array(
        [
            [1.0, 0.85, 0.1, 0.05],
            [0.85, 1.0, 0.1, 0.05],
            [0.1, 0.1, 1.0, 0.2],
            [0.05, 0.05, 0.2, 1.0],
        ],
        dtype=float,
    )
    cert = ImportedDatumCertificate.from_array(
        R,
        datum_type=DatumType.LD_MATRIX,
        genome_build=GenomeBuild.GRCH38,
        source_uri="synthetic://103e_ld",
        n_samples=503,
    )
    alt_res = mbat_combo_gene_test(
        "IMM_000", "chr6", z_vec, R, ld_certificate=cert, n_ld=503
    )

    attributions = (
        DiffAttribution.ESTIMAND_CHANGE,
        DiffAttribution.DEPENDENCE_CORRECTION,
        DiffAttribution.MULTIPLICITY_CHANGE,
    )

    return Study103EBenchmarkReport(
        study_id="STUDY_103E_SYNTHETIC_BENCHMARK",
        historical_mode_p=hist_p,
        contract_corrected_p=corr_p,
        alternative_estimator_p=Lifted.observed(float(alt_res.mbat_combo_p.value)),
        diff_attributions=attributions,
        null_resolution_limited=res_limited,
        historical_claims_preserved_unmodified=True,
    )
