"""Tests for v2.0.0 P0 repairs, ENT227-ENT246 claim linter, calibration, Companion HTML, and CLI."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from enter_magma._compat import Lifted, MissingReason, version_satisfies
from enter_magma.audit.claim_linter import lint_claims, lint_source_ast_ent225
from enter_magma.audit.gates import GateFailure, GateStatus, require_gate, run_all_gates
from enter_magma.calibration.benchmarks import (
    compare_reference_outputs,
    run_null_calibration,
    run_study_103e_benchmark,
)
from enter_magma.cellular.spatial import SpatialResourcePlan
from enter_magma.cli import main as cli_main
from enter_magma.contracts.schemas import CertificationInterval, IntervalKind
from enter_magma.gene.quadratic_forms import evaluate_weighted_chi2
from enter_magma.ingest.ld_audit import LDValidationAction, validate_ld_matrix
from enter_magma.mapping.graph import EMagmaMapper
from enter_magma.pathway.competitive import gls_competitive_pathway_test
from enter_magma.reporting.companion import (
    COMPANION_SECTIONS,
    derive_open_obligations,
)


class TestV2P0RepairsAndLinter(unittest.TestCase):
    def test_mag018_lifted_missing_positional_only_no_duplicate_kwarg(self) -> None:
        m = Lifted.missing(MissingReason.UNDERPOWERED, reason="extra_detail")
        self.assertTrue(m.is_missing)
        self.assertEqual(m.reason, MissingReason.UNDERPOWERED)
        self.assertEqual(m.witness.get("reason"), "extra_detail")

    def test_mag001_heuristic_interval_explicitly_marked(self) -> None:
        ci = CertificationInterval.from_estimate(0.02, 0.01, n_ld=503)
        self.assertEqual(ci.interval_kind, IntervalKind.HEURISTIC_SENSITIVITY)
        self.assertFalse(ci.coverage_verified)

    def test_pep440_version_comparison(self) -> None:
        self.assertTrue(version_satisfies("2.1.0", "2.1.0"))
        self.assertTrue(version_satisfies("2.1.1", "2.1.0"))
        self.assertFalse(version_satisfies("2.1.0rc1", "2.1.0"))
        self.assertTrue(version_satisfies("2.2.0rc1", "2.1.0"))

    def test_mag203_strict_ld_validation_rejects_invalid_and_separates_hashes(self) -> None:
        bad = np.array([[1.0, 2.0], [2.0, 1.0]])  # negative eigenvalue -1.0
        rep_reject, mat_reject = validate_ld_matrix(bad, n_ld=503, allow_regularization=False)
        self.assertIsNone(mat_reject)
        self.assertEqual(rep_reject.action, LDValidationAction.REJECT_NON_PSD)
        rep_reg, mat_reg = validate_ld_matrix(bad, n_ld=503, allow_regularization=True, shrinkage_lambda=0.6)
        self.assertIsNotNone(mat_reg)
        self.assertNotEqual(rep_reg.raw_matrix_sha256, rep_reg.output_matrix_sha256)

    def test_mag302_eqtl_rejects_nan_and_out_of_range_fdr(self) -> None:
        mapper = EMagmaMapper(fdr_threshold=0.05)
        g = mapper.map_eqtls(
            [
                {"snp_id": "rs1", "gene_id": "G1", "fdr": float("nan")},
                {"snp_id": "rs1", "gene_id": "G1", "fdr": -0.1},
                {"snp_id": "rs1", "gene_id": "G1", "fdr": 1.5},
            ],
            tissue_id="Brain",
        )
        self.assertEqual(len(g.edges), 0)
        self.assertEqual(len(mapper.last_excluded_records), 3)

    def test_mag403_weighted_chi2_exact_and_imhof_agree(self) -> None:
        r_exact = evaluate_weighted_chi2(7.8147279, np.array([1.0, 1.0, 1.0]), method="auto")
        r_imhof = evaluate_weighted_chi2(7.8147279, np.array([1.0, 1.0, 1.0]), method="imhof")
        self.assertAlmostEqual(r_exact.p_value.value, 0.05, places=3)
        self.assertAlmostEqual(r_imhof.p_value.value, 0.05, places=3)

    def test_mag601_ld_aware_gls_competitive_pathway(self) -> None:
        rng = np.random.default_rng(601)
        n = 30
        genes = [f"G{i}" for i in range(n)]
        z = rng.normal(size=n)
        z[:6] += 2.5
        cov = np.eye(n)
        res_list = gls_competitive_pathway_test(genes, z, {"PW1": genes[:6]}, gene_covariance=cov)
        self.assertEqual(len(res_list), 1)
        self.assertFalse(res_list[0].effect_estimate.is_missing)
        self.assertFalse(res_list[0].p_value.is_missing)
        self.assertLess(res_list[0].p_value.value, 0.05)

    def test_mag707_spatial_resource_plan_refuses_dense_overflow(self) -> None:
        plan = SpatialResourcePlan(n_spots=100_000, n_genes=20_000, n_snps=1_000_000, memory_budget_mb=8192)
        self.assertGreater(plan.estimated_dense_distance_mb, 8192.0)
        self.assertFalse(plan.within_budget())

    def test_mag1001_require_gate_raises_gate_failure(self) -> None:
        with self.assertRaises(GateFailure):
            require_gate(False, gate_id="TEST-01", message="forced failure")

    def test_ent227_through_ent246_claim_linter(self) -> None:
        claims = [
            {
                "id": "C1",
                "claimed_official_reference": True,
                "implementation_kind": "approximation",
                "claimed_guaranteed_coverage": True,
                "coverage_verified": False,
                "missing_annotation_coerced_to_zero": True,
                "claimed_calibrated_probability": True,
                "is_calibrated_probability": False,
                "positional_fallback_counted_as_hic": True,
                "claimed_sldsc": True,
                "ld_scores_constructed": False,
                "cell_count_used_as_donor_n": True,
                "artificial_se_floor_used": True,
                "documentary_inspiration_claimed_as_proof": True,
                "is_experimental": True,
                "promotes_production_tier": True,
            }
        ]
        violations = lint_claims(claims)
        rule_ids = {v.rule_id for v in violations}
        self.assertGreaterEqual(len(rule_ids), 8, f"Expected multiple ENT227-ENT246 violations, got {rule_ids}")

    def test_ent244_ast_guard_catches_assert_in_gates_or_cli(self) -> None:
        src_dir = Path(__file__).resolve().parents[1] / "src" / "enter_magma"
        violations = lint_source_ast_ent225(src_dir)
        self.assertEqual(violations, ())

    def test_mag1003_and_mag1004_calibration_and_103e_benchmark(self) -> None:
        cmp_res = compare_reference_outputs([0.01, 0.04, 0.2], [0.01, 0.04, 0.2])
        self.assertTrue(cmp_res.equivalence_established)
        cmp_bad = compare_reference_outputs([0.01, 0.04, 0.2], [0.06, 0.09, 0.25])
        self.assertFalse(cmp_bad.equivalence_established)

        cal = run_null_calibration("gene_independent_null", n_simulations=40, seed=2026)
        self.assertEqual(cal.n_valid, 40)
        self.assertGreater(cal.mc_se, 0.0)

        b103 = run_study_103e_benchmark()
        self.assertTrue(b103.historical_claims_preserved_unmodified)
        self.assertGreater(len(b103.diff_attributions), 0)

    def test_scientific_companion_html_and_cli_end_to_end(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        study_yaml = repo_root / "examples" / "study.yaml"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "results"
            self.assertEqual(cli_main(["validate", str(study_yaml)]), 0)
            self.assertEqual(cli_main(["plan", str(study_yaml)]), 0)
            self.assertEqual(cli_main(["run", str(study_yaml), "--out", str(out_dir)]), 0)
            self.assertEqual(cli_main(["verify-ledger", str(out_dir)]), 0)
            self.assertEqual(cli_main(["report", str(out_dir)]), 0)
            self.assertEqual(cli_main(["compare", str(out_dir), str(out_dir)]), 0)

            html_path = out_dir / "scientific_companion.html"
            html_text = html_path.read_text(encoding="utf-8")
            self.assertIn("ENTER-MAGMA Scientific Companion", html_text)
            for _, label in COMPANION_SECTIONS:
                self.assertIn(label, html_text)

            bundle = json.loads((out_dir / "study_ledger.json").read_text(encoding="utf-8"))
            obligations = derive_open_obligations(bundle)
            self.assertGreaterEqual(len(obligations), 7)

    def test_release_gates_a_through_h_report_not_run_honestly(self) -> None:
        reports = run_all_gates()
        gate_map = {r.gate_id: r for r in reports}
        self.assertGreaterEqual(len(gate_map), 8)
        for r in reports:
            self.assertNotEqual(r.status, GateStatus.FAILED, f"Gate {r.gate_id} failed: {r}")


if __name__ == "__main__":
    unittest.main()
