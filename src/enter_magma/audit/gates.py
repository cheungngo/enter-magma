"""Runtime Release Gates A through H independent of Python assert (EM-311 to EM-321, EM-402)."""

from __future__ import annotations

import json
import math
import time
import tracemalloc
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy import stats

from enter_magma._compat import (
    BAR_INCREMENT,
    CapabilityStatus,
    Lifted,
    MissingReason,
    backend_info,
    probe_core_operations,
)
from enter_magma.audit.ablation import execute_default_six_way_ablation
from enter_magma.audit.claim_linter import lint_prose_claims, lint_source_ast_ent225, lint_structured_claims
from enter_magma.cellular.single_cell import mbat_scdrs_score
from enter_magma.cellular.spatial import SpatialResourcePlan
from enter_magma.contracts.schemas import DatumType, GenomeBuild, ImportedDatumCertificate
from enter_magma.gene.engine import mbat_combo_gene_test
from enter_magma.gene.quadratic_forms import evaluate_weighted_chi2
from enter_magma.pathway.overlap_null import overlap_aware_pathway_test


class GateFailure(RuntimeError):
    """Raised when a release-critical scientific gate fails (never stripped by python -O)."""

    def __init__(self, gate_id: str, message: str) -> None:
        self.gate_id = gate_id
        self.reason = message
        super().__init__(f"{gate_id}: {message}")

    def to_dict(self) -> dict[str, str]:
        return {"gate_id": self.gate_id, "status": "FAILED", "reason": self.reason}


class GateStatus(str, Enum):
    """Explicit gate outcome distinguishing PASSED from NOT_RUN (MAG-1002)."""

    PASSED = "PASSED"
    FAILED = "FAILED"
    NOT_RUN = "NOT_RUN"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    INCONCLUSIVE = "INCONCLUSIVE"


class GateRollup(str, Enum):
    """Honest aggregate rollup separating release-ready from partial/unverified (EM-311)."""

    PASSED_RELEASE_READY = "passed_release_ready"
    PARTIAL_UNVERIFIED = "partial_unverified"
    FAILED = "failed"
    INVALID_EVIDENCE = "invalid_evidence"


class ReleaseProfile(str, Enum):
    """Frozen release verification profiles (EM-311 / §26.2)."""

    STANDALONE = "standalone"
    CORE_REQUIRED = "core-required"
    SCIENTIFICALLY_VALIDATED = "scientifically-validated"
    INTEGRATED_RELEASE = "integrated-release"


_PROFILE_REQUIRED_GATES: Mapping[ReleaseProfile, frozenset[str]] = {
    ReleaseProfile.STANDALONE: frozenset({"A", "B", "D", "F", "G", "H"}),
    ReleaseProfile.CORE_REQUIRED: frozenset({"A", "B", "D", "F", "G", "H"}),
    ReleaseProfile.SCIENTIFICALLY_VALIDATED: frozenset({"A", "B", "C", "D", "E", "F", "G", "H"}),
    ReleaseProfile.INTEGRATED_RELEASE: frozenset({"A", "B", "C", "D", "E", "F", "G", "H"}),
}


@dataclass(frozen=True)
class GateResult:
    """Structured result for one release gate (A through H) (EM-311)."""

    gate_id: str
    name: str
    status: GateStatus
    details: dict[str, Any] = field(default_factory=dict)
    required: bool = True
    executed: bool = True
    evidence_artifacts: tuple[str, ...] = ()
    checks_executed: int = 0
    failure_reasons: tuple[str, ...] = ()
    open_obligations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        d["evidence_artifacts"] = list(self.evidence_artifacts)
        d["failure_reasons"] = list(self.failure_reasons)
        d["open_obligations"] = list(self.open_obligations)
        return d


@dataclass(frozen=True)
class ReleaseReadiness:
    """Profile-bound release readiness verdict (EM-311)."""

    profile: ReleaseProfile
    rollup: GateRollup
    release_ready: bool
    open_gates: tuple[str, ...]
    failed_gates: tuple[str, ...]
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile.value,
            "status": self.rollup.value.upper(),
            "rollup": self.rollup.value,
            "release_ready": self.release_ready,
            "open_gates": list(self.open_gates),
            "failed_gates": list(self.failed_gates),
            "bar_increment": self.bar_increment,
        }


@dataclass(frozen=True)
class GateRunSummary:
    """Complete aggregated summary of a Gate A-H execution (EM-311)."""

    gates: tuple[GateResult, ...]
    readiness: ReleaseReadiness
    counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.readiness.rollup.value.upper(),
            "rollup": self.readiness.rollup.value,
            "profile": self.readiness.profile.value,
            "release_ready": self.readiness.release_ready,
            "counts": dict(self.counts),
            "open_gates": list(self.readiness.open_gates),
            "failed_gates": list(self.readiness.failed_gates),
            "bar_increment": self.readiness.bar_increment,
            "gates": [g.to_dict() for g in self.gates],
        }


def require_gate(condition: bool, *, gate_id: str, message: str) -> None:
    """Explicit runtime gate check that remains active under python -O (MAG-1001)."""
    if not condition:
        raise GateFailure(gate_id=gate_id, message=message)


def summarize_gates(
    gates: tuple[GateResult, ...],
    *,
    profile: ReleaseProfile = ReleaseProfile.SCIENTIFICALLY_VALIDATED,
) -> GateRunSummary:
    """Aggregate Gate A-H results honestly without conflating NOT_RUN with PASSED (EM-311)."""
    counts = {
        "passed": sum(1 for g in gates if g.status == GateStatus.PASSED),
        "failed": sum(1 for g in gates if g.status == GateStatus.FAILED),
        "not_run": sum(1 for g in gates if g.status == GateStatus.NOT_RUN),
        "inconclusive": sum(1 for g in gates if g.status == GateStatus.INCONCLUSIVE),
        "not_applicable": sum(1 for g in gates if g.status == GateStatus.NOT_APPLICABLE),
    }
    req_ids = _PROFILE_REQUIRED_GATES[profile]
    failed = tuple(g.gate_id for g in gates if g.status == GateStatus.FAILED)
    open_req = tuple(
        g.gate_id
        for g in gates
        if g.gate_id in req_ids and g.status in {GateStatus.NOT_RUN, GateStatus.INCONCLUSIVE}
    )
    open_all = tuple(
        g.gate_id for g in gates if g.status in {GateStatus.NOT_RUN, GateStatus.INCONCLUSIVE}
    )

    if failed:
        rollup = GateRollup.FAILED
        ready = False
    elif open_req:
        rollup = GateRollup.PARTIAL_UNVERIFIED
        ready = False
    else:
        rollup = GateRollup.PASSED_RELEASE_READY
        ready = True

    readiness = ReleaseReadiness(
        profile=profile,
        rollup=rollup,
        release_ready=ready,
        open_gates=open_all,
        failed_gates=failed,
        bar_increment=BAR_INCREMENT,
    )
    return GateRunSummary(gates=gates, readiness=readiness, counts=counts)


def run_gate_a_numerical() -> GateResult:
    """Gate A: Analytic fixtures & independent quadratic-form oracles (EM-342)."""
    R = np.array([[1.0, 0.85], [0.85, 1.0]])
    z = R @ np.array([15.0, -15.0])
    cert = ImportedDatumCertificate.from_array(
        R,
        datum_type=DatumType.LD_MATRIX,
        genome_build=GenomeBuild.GRCH38,
        source_uri="synthetic://gate_a_masking",
        n_samples=503,
        ancestry="EUR",
    )
    res = mbat_combo_gene_test("GENE_MASK", "chr1", z, R, ld_certificate=cert, n_ld=503)
    require_gate(
        (not res.mbat_combo_p.is_missing)
        and res.mbat_combo_p.value < 1e-10
        and res.mbat_combo_p.value < res.magma_mean_p.value * 1e-6,
        gate_id="A-01",
        message="Expected haplotype masking recovery (mBAT-combo << MAGMA-mean) not observed.",
    )

    rng = np.random.default_rng(7)
    gene_z = {f"G{i}": float(rng.normal(0.0, 1.0)) for i in range(200)}
    gene_z["HUB_GENE"] = 12.0
    pathways = {f"P{k}": ["HUB_GENE"] + [f"G{(k * 3 + j) % 200}" for j in range(9)] for k in range(40)}
    report = overlap_aware_pathway_test(gene_z, pathways, alpha=0.05, n_permutations=120, seed=7)
    require_gate(
        report.overlap_aware_significant <= report.naive_significant,
        gate_id="A-02",
        message="Overlap-aware null failed to control hub-gene pathway inflation.",
    )

    # EM-342 Analytical quadratic-form oracles: single, equal, scale, zero-weight, permutation
    q_single = evaluate_weighted_chi2(12.0, np.array([3.0]))
    exact_single = float(stats.chi2.sf(12.0 / 3.0, df=1.0))
    require_gate(
        abs(q_single.p_value.value - exact_single) < 1e-12,
        gate_id="A-03",
        message="Single-eigenvalue chi2 oracle mismatch.",
    )
    q_equal = evaluate_weighted_chi2(20.0, np.array([2.0, 2.0, 2.0, 2.0]))
    exact_equal = float(stats.chi2.sf(10.0, df=4.0))
    require_gate(
        abs(q_equal.p_value.value - exact_equal) < 1e-12,
        gate_id="A-04",
        message="Equal-eigenvalue chi2 oracle mismatch.",
    )
    lam = np.array([2.5, 1.1, 0.4])
    q_base = evaluate_weighted_chi2(15.0, lam)
    q_scaled = evaluate_weighted_chi2(45.0, 3.0 * lam)
    q_zero = evaluate_weighted_chi2(15.0, np.array([2.5, 1.1, 0.4, 0.0, 0.0]))
    q_perm = evaluate_weighted_chi2(15.0, np.array([0.4, 2.5, 1.1]))
    require_gate(
        abs(q_base.p_value.value - q_scaled.p_value.value) < 1e-10
        and abs(q_base.p_value.value - q_zero.p_value.value) < 1e-10
        and abs(q_base.p_value.value - q_perm.p_value.value) < 1e-10,
        gate_id="A-05",
        message="Quadratic-form scale/zero-weight/permutation invariance violated.",
    )

    return GateResult(
        gate_id="A",
        name="Numerical correctness",
        status=GateStatus.PASSED,
        details={
            "masking_p": res.mbat_combo_p.value,
            "naive_sig": report.naive_significant,
            "aware_sig": report.overlap_aware_significant,
            "oracle_checks": 5,
        },
        executed=True,
        checks_executed=5,
    )


def run_gate_b_missingness() -> GateResult:
    """Gate B: Typed missingness & non-vacuous invalid-input contracts (EM-319)."""
    require_gate(BAR_INCREMENT == 0, gate_id="B-01", message="BAR_INCREMENT must be 0.")
    lv = Lifted.missing(MissingReason.NO_ELIGIBLE_CONTROLS, detail="empty_pool")
    require_gate(
        lv.is_missing and lv.reason == MissingReason.NO_ELIGIBLE_CONTROLS,
        gate_id="B-02",
        message="Lifted.missing contract violated.",
    )
    X = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 1.0]])
    sc = mbat_scdrs_score(
        X, ["G1", "G2"], ["T", "T", "B"], ["brain", "brain", "blood"], {"G1": 1.0, "G2": 1.0}, n_control_sets=10
    )
    # EM-319: Non-emptiness guard BEFORE universal quantifier!
    require_gate(
        len(sc.group_mc_pvalues) > 0,
        gate_id="B-03a",
        message="Expected control groups were not evaluated (vacuous empty collection).",
    )
    require_gate(
        all(pv.is_missing and pv.raw.reason == MissingReason.NO_ELIGIBLE_CONTROLS for pv in sc.group_mc_pvalues.values()),
        gate_id="B-03",
        message="Target genes were reused as controls when control pool was empty.",
    )
    # Negative eigenvalue rejection in quadratic forms
    neg_q = evaluate_weighted_chi2(5.0, np.array([1.0, -0.5]))
    require_gate(
        neg_q.p_value.is_missing and neg_q.p_value.raw.reason == MissingReason.INVALID_CORRELATION_MATRIX,
        gate_id="B-04",
        message="Material negative eigenvalues were not rejected.",
    )
    return GateResult(
        gate_id="B",
        name="Missingness and contracts",
        status=GateStatus.PASSED,
        details={"groups_evaluated": len(sc.group_mc_pvalues)},
        executed=True,
        checks_executed=4,
    )


def run_gate_c_reference(reference_artifact: str | Path | Mapping[str, Any] | None = None) -> GateResult:
    """Gate C: Artifact-backed external reference comparison intake (EM-321)."""
    if reference_artifact is None:
        return GateResult(
            gate_id="C",
            name="Reference equivalence",
            status=GateStatus.NOT_RUN,
            details={"note": "No reference comparison artifact supplied; pass --reference-artifact to verify."},
            executed=False,
            checks_executed=0,
            open_obligations=("OBL-002: External reference parity comparison not run",),
        )

    art_label = str(reference_artifact) if isinstance(reference_artifact, (str, Path)) else "<in-memory>"
    data = (
        json.loads(Path(reference_artifact).read_text(encoding="utf-8"))
        if isinstance(reference_artifact, (str, Path))
        else dict(reference_artifact)
    )
    comp = data.get("comparison", {})
    ref = data.get("reference", {})
    cand = data.get("candidate", {})

    failures: list[str] = []
    n_expected = int(comp.get("n_expected", 0))
    n_compared = int(comp.get("n_compared", 0))
    n_failed = int(comp.get("n_failed", 0))
    if n_expected <= 0 or n_compared <= 0:
        failures.append("Empty reference comparison (n_expected or n_compared <= 0).")
    if n_compared < n_expected:
        failures.append(f"Incomplete reference coverage ({n_compared}/{n_expected}).")
    if n_failed > 0:
        failures.append(f"Reference comparison recorded {n_failed} failed cases.")
    if ref.get("executable_sha256") and ref.get("executable_sha256") == cand.get("implementation_sha256"):
        failures.append("Self-comparison rejected (reference and candidate digests match).")
    if data.get("candidate_path") and data.get("candidate_path") == data.get("reference_path"):
        failures.append("Self-comparison rejected (candidate_path == reference_path).")

    status = GateStatus.FAILED if failures else GateStatus.PASSED
    return GateResult(
        gate_id="C",
        name="Reference equivalence",
        status=status,
        details={
            "method_id": data.get("method_id"),
            "reference_software": ref.get("software"),
            "n_expected": n_expected,
            "n_compared": n_compared,
            "n_failed": n_failed,
        },
        executed=True,
        evidence_artifacts=(art_label,),
        checks_executed=5,
        failure_reasons=tuple(failures),
    )


def run_gate_d_ablation(*, contaminate_hic_with_fallback: bool = False) -> GateResult:
    """Gate D: Executed six-way ablation and Hi-C fallback negative control (EM-318)."""
    report = execute_default_six_way_ablation(contaminate_hic_with_fallback=contaminate_hic_with_fallback)
    failures: list[str] = []
    if report.arms_executed != 6:
        failures.append(f"Expected 6 executed ablation arms, got {report.arms_executed}.")
    if report.hic_fallback_contamination_detected:
        failures.append("Hi-C modality contaminated with positional fallback record.")
    if not report.modality_provenance_preserved:
        failures.append("Modality provenance was not preserved across ablation arms.")

    status = GateStatus.FAILED if failures else GateStatus.PASSED
    return GateResult(
        gate_id="D",
        name="Ablation and sensitivity",
        status=status,
        details=report.to_dict(),
        executed=True,
        checks_executed=6,
        failure_reasons=tuple(failures),
    )


def run_gate_e_calibration(calibration_artifact: str | Path | Mapping[str, Any] | None = None) -> GateResult:
    """Gate E: Artifact-backed statistical calibration recomputed from recorded counts (EM-316)."""
    if calibration_artifact is None:
        return GateResult(
            gate_id="E",
            name="Statistical calibration",
            status=GateStatus.NOT_RUN,
            details={"note": "Run `enter-magma calibrate --profile null --out ...` and pass --calibration-artifact."},
            executed=False,
            checks_executed=0,
            open_obligations=("OBL-003: Statistical null calibration artifact not supplied",),
        )

    art_label = str(calibration_artifact) if isinstance(calibration_artifact, (str, Path)) else "<in-memory>"
    data = (
        json.loads(Path(calibration_artifact).read_text(encoding="utf-8"))
        if isinstance(calibration_artifact, (str, Path))
        else dict(calibration_artifact)
    )

    n_sim = int(data.get("n_simulations", data.get("n_valid", 0)))
    alpha = float(data.get("nominal_alpha", data.get("alpha", 0.05)))
    objective = str(data.get("calibration_objective", "nominal_calibration")).lower()

    # Recompute empirical rate directly from rejections / n_simulations (never trust a bare status string!)
    if "rejections" in data and data["rejections"] is not None:
        rejections = int(data["rejections"])
        emp_rate = rejections / max(n_sim, 1)
    else:
        raw_emp = data.get("empirical_type1_error", data.get("empirical_type_I_error"))
        if isinstance(raw_emp, Mapping):
            if raw_emp.get("is_missing"):
                emp_rate = math.nan
            else:
                emp_rate = float(raw_emp.get("value", math.nan))
        elif raw_emp is None:
            emp_rate = math.nan
        else:
            emp_rate = float(raw_emp)
        rejections = int(round(emp_rate * n_sim)) if math.isfinite(emp_rate) else -1

    failures: list[str] = []
    if n_sim <= 0 or not math.isfinite(emp_rate):
        failures.append("Calibration artifact contains zero valid simulations or non-finite Type I error.")
        return GateResult(
            gate_id="E",
            name="Statistical calibration",
            status=GateStatus.FAILED,
            details={"n_simulations": n_sim, "alpha": alpha},
            executed=True,
            evidence_artifacts=(art_label,),
            checks_executed=1,
            failure_reasons=tuple(failures),
        )

    mc_se = math.sqrt(alpha * (1.0 - alpha) / n_sim)
    z_val = (emp_rate - alpha) / mc_se if mc_se > 0 else 0.0

    # Respect registered calibration objective (EM-316)
    if objective in {"upper_bound_type1", "conservative", "conservative_error_control"}:
        passed = emp_rate <= alpha + 3.0 * mc_se
    else:
        passed = abs(z_val) <= 3.0

    if not passed:
        failures.append(
            f"Recomputed Type I error {emp_rate:.4f} (n={n_sim}, mc_se={mc_se:.4f}, z={z_val:.2f}) "
            f"failed {objective} acceptance at alpha={alpha}."
        )

    status = GateStatus.PASSED if passed else GateStatus.FAILED
    if passed and n_sim < 100:
        status = GateStatus.INCONCLUSIVE

    return GateResult(
        gate_id="E",
        name="Statistical calibration",
        status=status,
        details={
            "n_simulations": n_sim,
            "rejections": rejections,
            "nominal_alpha": alpha,
            "recomputed_type1_error": round(emp_rate, 6),
            "recomputed_mc_se": round(mc_se, 6),
            "recomputed_z": round(z_val, 4),
            "calibration_objective": objective,
        },
        executed=True,
        evidence_artifacts=(art_label,),
        checks_executed=3,
        failure_reasons=tuple(failures),
        open_obligations=(
            ("OBL-003: Smoke simulation count < 100; run larger calibration study",)
            if status == GateStatus.INCONCLUSIVE
            else ()
        ),
    )


def run_gate_f_interoperability(*, profile: ReleaseProfile = ReleaseProfile.STANDALONE) -> GateResult:
    """Gate F: Operation-level ENTER interoperability verification (EM-317)."""
    binfo = backend_info()
    probe = probe_core_operations()
    ops = probe["operations"]
    acat_op = ops["acat_array"]
    bh_op = ops["bh_fdr_array"]

    acat_ok = acat_op["status"] == CapabilityStatus.PROBE_EXECUTED.value
    bh_ok = bh_op["status"] == CapabilityStatus.PROBE_EXECUTED.value
    core_exec_no_fallback = (
        acat_ok
        and bh_ok
        and acat_op["resolved_backend"] == "enter-core"
        and bh_op["resolved_backend"] == "enter-core"
        and not acat_op["fallback_used"]
        and not bh_op["fallback_used"]
    )

    failures: list[str] = []
    if not acat_ok:
        failures.append(f"acat_array probe failed: {acat_op.get('error', acat_op['status'])}")
    if not bh_ok:
        failures.append(f"bh_fdr_array probe failed: {bh_op.get('error', bh_op['status'])}")

    if profile in {ReleaseProfile.CORE_REQUIRED, ReleaseProfile.INTEGRATED_RELEASE} and not core_exec_no_fallback:
        failures.append(
            f"Profile '{profile.value}' requires live enter-core delegation without fallback "
            f"(discovery_status={binfo['enter_core_discovery_status']})."
        )

    status = GateStatus.FAILED if failures else GateStatus.PASSED
    return GateResult(
        gate_id="F",
        name="Cross-repository interoperability",
        status=status,
        details={
            "profile": profile.value,
            "enter_core_installed": binfo["enter_core_installed"],
            "enter_core_compatible": binfo["enter_core_compatible"],
            "enter_core_wired": binfo["enter_core_wired"],
            "enter_core_discovery_status": binfo["enter_core_discovery_status"],
            "delegation_executed_without_fallback": core_exec_no_fallback,
            "operations": ops,
        },
        executed=True,
        checks_executed=2,
        failure_reasons=tuple(failures),
    )


def run_gate_g_scalability() -> GateResult:
    """Gate G: G1 resource plan validity + G2 measured execution benchmark (EM-402)."""
    plan = SpatialResourcePlan(n_spots=100_000, n_genes=20_000, n_snps=1_000_000, memory_budget_mb=8192.0)
    require_gate(
        plan.estimated_dense_distance_mb > plan.memory_budget_mb and plan.estimated_sparse_knn_mb > 0.0,
        gate_id="G-01",
        message="SpatialResourcePlan failed to flag >80GB dense matrix.",
    )

    # G2: Measured execution scalability using tracemalloc + wall clock on a real LD gene batch
    rng = np.random.default_rng(103)
    m = 32
    A = rng.normal(size=(m, m))
    cov = A @ A.T / m + 0.5 * np.eye(m)
    d = np.sqrt(np.diag(cov))
    R = cov / np.outer(d, d)
    cert = ImportedDatumCertificate.from_array(
        R,
        datum_type=DatumType.LD_MATRIX,
        genome_build=GenomeBuild.GRCH38,
        source_uri="synthetic://gate_g_measured",
        n_samples=503,
    )
    tracemalloc.start()
    t0 = time.perf_counter()
    completed = 0
    for i in range(10):
        z = rng.normal(size=m)
        mbat_combo_gene_test(f"G_BENCH_{i}", "chr1", z, R, ld_certificate=cert, n_ld=503)
        completed += 1
    wall_s = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = peak_bytes / (1024.0 * 1024.0)

    require_gate(
        completed == 10 and peak_mb < 512.0,
        gate_id="G-02",
        message=f"Measured G2 scalability benchmark failed (completed={completed}, peak_mb={peak_mb:.2f}).",
    )
    return GateResult(
        gate_id="G",
        name="Resource scalability",
        status=GateStatus.PASSED,
        details={
            "g1_dense_100k_mb": round(plan.estimated_dense_distance_mb, 1),
            "g1_sparse_knn_mb": round(plan.estimated_sparse_knn_mb, 2),
            "g2_measured_genes": completed,
            "g2_wall_clock_seconds": round(wall_s, 4),
            "g2_peak_traced_memory_mb": round(peak_mb, 3),
        },
        executed=True,
        checks_executed=2,
    )


def run_gate_h_reporting(src_root: str | Path | None = None) -> GateResult:
    """Gate H: Non-vacuous AST traversal, structured + prose claim linting (EM-320)."""
    resolved_root = Path(src_root) if src_root is not None else Path(__file__).resolve().parents[1]
    py_files = [resolved_root] if resolved_root.is_file() else sorted(resolved_root.rglob("*.py"))
    if len(py_files) == 0:
        return GateResult(
            gate_id="H",
            name="Scientific reporting",
            status=GateStatus.FAILED,
            details={"n_source_files_scanned": 0, "n_violations": 1},
            executed=True,
            checks_executed=1,
            failure_reasons=(f"Zero Python source files found under {resolved_root}; vacuous Gate H pass rejected.",),
        )

    ast_viols = lint_source_ast_ent225(resolved_root)
    claim_viols = lint_structured_claims(
        [
            {
                "claim_id": "gate_h_check",
                "claim_type": "pathway_enrichment",
                "overlap_aware_conditioned": True,
            }
        ]
    )
    # Negative control for prose claim linter: must catch unverified claim and ignore negated claim
    neg_viols = lint_prose_claims("This method guarantees coverage.", location="gate_h_neg_control")
    safe_viols = lint_prose_claims("This method does not guarantee coverage.", location="gate_h_safe_control")

    failures: list[str] = []
    if len(ast_viols) > 0:
        failures.append(f"AST lint detected {len(ast_viols)} violation(s).")
    if len(claim_viols) > 0:
        failures.append(f"Structured claim lint detected {len(claim_viols)} violation(s).")
    if len(neg_viols) == 0:
        failures.append("Prose claim linter negative control failed to flag unsupported claim.")
    if len(safe_viols) != 0:
        failures.append("Prose claim linter falsely flagged negated claim.")

    status = GateStatus.FAILED if failures else GateStatus.PASSED
    return GateResult(
        gate_id="H",
        name="Scientific reporting",
        status=status,
        details={
            "n_source_files_scanned": len(py_files),
            "n_claim_records": 1,
            "n_negative_controls": 2,
            "ast_violations": len(ast_viols),
            "claim_violations": len(claim_viols),
            "n_violations": len(ast_viols) + len(claim_viols),
        },
        executed=True,
        checks_executed=4,
        failure_reasons=tuple(failures),
    )


def run_all_gates(
    src_root: str | Path | None = None,
    *,
    profile: ReleaseProfile = ReleaseProfile.STANDALONE,
    reference_artifact: str | Path | Mapping[str, Any] | None = None,
    calibration_artifact: str | Path | Mapping[str, Any] | None = None,
) -> tuple[GateResult, ...]:
    """Execute Release Gates A through H, distinguishing PASSED from NOT_RUN (EM-311 to EM-321)."""
    return (
        run_gate_a_numerical(),
        run_gate_b_missingness(),
        run_gate_c_reference(reference_artifact=reference_artifact),
        run_gate_d_ablation(),
        run_gate_e_calibration(calibration_artifact=calibration_artifact),
        run_gate_f_interoperability(profile=profile),
        run_gate_g_scalability(),
        run_gate_h_reporting(src_root=src_root),
    )


def format_gates_json(gates: tuple[GateResult, ...]) -> str:
    return json.dumps([g.to_dict() for g in gates], indent=2)
