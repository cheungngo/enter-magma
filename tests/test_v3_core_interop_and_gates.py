"""Comprehensive v3.0.0 integration tests for EM-301..EM-430."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import types
import unittest
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from enter_magma._compat import (
    CoreAdapterError,
    VersionUnparseableError,
    acat_array_with_witness,
    bh_fdr_array_with_witness,
    decode_core_acat_result,
    decode_core_bh_result,
    backend_info,
    _refresh_module_globals,
    parse_version_strict,
    version_satisfies,
)
from enter_magma.audit.claim_linter import lint_document, lint_prose_claims
from enter_magma.audit.gates import (
    GateRollup,
    GateStatus,
    ReleaseProfile,
    run_all_gates,
    run_gate_c_reference,
    run_gate_e_calibration,
    run_gate_f_interoperability,
    run_gate_h_reporting,
    summarize_gates,
)
from enter_magma.calibration.benchmarks import (
    compare_reference_outputs,
    run_analytic_oracle_benchmark,
    run_negative_control_suite,
    run_null_calibration,
)
from enter_magma.cli import main as cli_main
from enter_magma.contracts.obligations import ObligationKind, ObligationStatus, ScientificObligation, compute_closure_ledger
from enter_magma.contracts.schemas import GenomeBuild
from enter_magma.gene.quadratic_forms import evaluate_weighted_chi2
from enter_magma.ingest.readers import MatrixBoundLDCertificate, read_gwas_table, read_ld_matrix, read_pathways_gmt
from enter_magma.integration.adapters import CoreAdapter, MRExchangeAdapter, SharedEvidenceIdentity
from enter_magma.registry.methods import verify_registry_docs
from enter_magma.workflow.executor import compare_study_bundles, execute_study, plan_study_resources
from enter_magma.workflow.manifest import (
    ManifestValidationError,
    StudyMode,
    load_study_manifest_raw,
    validate_and_freeze_manifest,
)


@dataclass(frozen=True)
class _FakeArrayACATResult:
    p_value: float


@dataclass(frozen=True)
class _FakeArrayBHResult:
    q_values: np.ndarray


class TestV3CoreInteropAndGates(unittest.TestCase):
    """Verify v3.0.0 core interop, honest gates, empirical execution, and governance."""

    def test_em301_em302_simulated_enter_core_delegation_and_decoders(self) -> None:
        # Verify structured decoders directly
        p_lifted, _ = decode_core_acat_result(_FakeArrayACATResult(0.0123))
        self.assertAlmostEqual(p_lifted.unwrap(), 0.0123, places=12)
        q, n_valid = decode_core_bh_result(_FakeArrayBHResult(np.array([0.02, 0.04])), (2,))
        self.assertEqual(n_valid, 2)
        np.testing.assert_allclose(q, np.array([0.02, 0.04]))
        with self.assertRaises(CoreAdapterError):
            decode_core_acat_result(object())

        # Inject a simulated enter_core + enter_core.study_stats module
        fake_root = types.ModuleType("enter_core")
        fake_root.__version__ = "2.1.0"
        fake_stats = types.ModuleType("enter_core.study_stats")
        fake_stats.acat_array = lambda p, weights=None: _FakeArrayACATResult(p_value=0.015)
        fake_stats.bh_fdr_array = lambda p: _FakeArrayBHResult(q_values=np.asarray(p, dtype=float) * 2.0)

        saved_root = sys.modules.get("enter_core")
        saved_stats = sys.modules.get("enter_core.study_stats")
        try:
            sys.modules["enter_core"] = fake_root
            sys.modules["enter_core.study_stats"] = fake_stats
            _refresh_module_globals()
            disc = backend_info()
            self.assertTrue(disc["enter_core_wired"])
            p_val, wit = acat_array_with_witness([0.01, 0.02])
            self.assertAlmostEqual(p_val.unwrap(), 0.015, places=12)
            self.assertEqual(wit.resolved_backend, "enter-core")
            self.assertFalse(wit.fallback_used)

            q_arr, q_wit, n_valid = bh_fdr_array_with_witness([0.01, 0.02])
            np.testing.assert_allclose(q_arr, np.array([0.02, 0.04]))
            self.assertEqual(q_wit.resolved_backend, "enter-core")

            ops = CoreAdapter.verify_operations(require_core=True)
            self.assertTrue(all(v.delegation_executed and not v.fallback_used for v in ops.values()))

            gf = run_gate_f_interoperability(profile=ReleaseProfile.CORE_REQUIRED)
            self.assertEqual(gf.status, GateStatus.PASSED)
        finally:
            if saved_root is None:
                sys.modules.pop("enter_core", None)
            else:
                sys.modules["enter_core"] = saved_root
            if saved_stats is None:
                sys.modules.pop("enter_core.study_stats", None)
            else:
                sys.modules["enter_core.study_stats"] = saved_stats
            _refresh_module_globals()

    def test_em305_pep440_version_comparison_and_unparseable_error(self) -> None:
        self.assertFalse(version_satisfies("2.1.0rc1", "2.1.0"))
        self.assertTrue(version_satisfies("2.1.0.post1", "2.1.0"))
        self.assertTrue(version_satisfies("2.1.0", "2.1.0rc1"))
        self.assertFalse(version_satisfies("not_a_version", "2.1.0"))
        with self.assertRaises(VersionUnparseableError):
            parse_version_strict("not_a_version")

    def test_em306_em307_duplicate_yaml_keys_and_empirical_no_synthetic_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dup = Path(tmp) / "dup.yaml"
            dup.write_text("schema_version: '2.1'\nstudy:\n  id: A\n  id: B\n", encoding="utf-8")
            with self.assertRaises((ManifestValidationError, ValueError)):
                load_study_manifest_raw(dup)

            emp = Path(tmp) / "emp.yaml"
            emp.write_text(
                "schema_version: '2.1'\nstudy:\n  id: EMP_TEST\n  mode: empirical\n  bar_increment: 0\n"
                "inputs:\n  gwas_path: missing_gwas.tsv\n",
                encoding="utf-8",
            )
            manifest = validate_and_freeze_manifest(emp, check_input_files=False)
            self.assertEqual(manifest.mode, StudyMode.EMPIRICAL)
            with self.assertRaises((FileNotFoundError, ManifestValidationError, ValueError)):
                execute_study(manifest, out_dir=Path(tmp) / "out", allow_synthetic=False)

    def test_em311_em316_em320_em321_honest_gates_and_artifacts(self) -> None:
        # Standalone profile: C and E are NOT_RUN, rollup is PASSED_RELEASE_READY with open_gates=['C','E']
        gates = run_all_gates(profile=ReleaseProfile.STANDALONE)
        summary = summarize_gates(gates, profile=ReleaseProfile.STANDALONE)
        sdict = summary.to_dict()
        self.assertEqual(sdict["open_gates"], ["C", "E"])
        self.assertEqual(sdict["failed_gates"], [])

        # Scientifically validated profile without artifacts must be PARTIAL_UNVERIFIED
        sci_summary = summarize_gates(gates, profile=ReleaseProfile.SCIENTIFICALLY_VALIDATED)
        self.assertEqual(sci_summary.readiness.rollup, GateRollup.PARTIAL_UNVERIFIED)

        # Gate F fails under core-required when enter-core is absent
        if not backend_info()["enter_core_wired"]:
            gf = run_gate_f_interoperability(profile=ReleaseProfile.CORE_REQUIRED)
            self.assertEqual(gf.status, GateStatus.FAILED)

        # Gate H fails on empty directory (non-vacuous)
        with tempfile.TemporaryDirectory() as tmp:
            gh = run_gate_h_reporting(src_root=Path(tmp))
            self.assertEqual(gh.status, GateStatus.FAILED)

            # Gate E accepts real calibration artifact and recomputes Type I error & MCSE
            cal_path = Path(tmp) / "cal.json"
            run_null_calibration("gene_independent_null", n_simulations=40, seed=123, out_path=cal_path)
            ge_low = run_gate_e_calibration(calibration_artifact=cal_path)
            self.assertEqual(ge_low.status, GateStatus.INCONCLUSIVE)
            run_null_calibration("gene_independent_null", n_simulations=200, seed=123, out_path=cal_path)
            ge = run_gate_e_calibration(calibration_artifact=cal_path)
            self.assertEqual(ge.status, GateStatus.PASSED)

            # Gate C rejects self-comparison artifact and accepts valid independent artifact
            bad_ref = Path(tmp) / "bad_ref.json"
            bad_ref.write_text(
                json.dumps(
                    {
                        "method_name": "enter_magma",
                        "reference_name": "enter_magma",
                        "n_compared": 10,
                        "missingness_disagreement_count": 0,
                        "threshold_disagreement_count": 0,
                        "max_abs_error": 0.0,
                        "max_log10_p_error": 0.0,
                    }
                ),
                encoding="utf-8",
            )
            gc_bad = run_gate_c_reference(reference_artifact=bad_ref)
            self.assertEqual(gc_bad.status, GateStatus.FAILED)

            good_ref = Path(tmp) / "good_ref.json"
            good_ref.write_text(
                json.dumps(
                    {
                        "method_id": "gene.magma.snpwise_mean.v1",
                        "reference": {"software": "MAGMA_v1.10", "executable_sha256": "ref_sha"},
                        "candidate": {"implementation_sha256": "cand_sha"},
                        "comparison": {"n_expected": 25, "n_compared": 25, "n_failed": 0},
                    }
                ),
                encoding="utf-8",
            )
            gc_good = run_gate_c_reference(reference_artifact=good_ref)
            self.assertEqual(gc_good.status, GateStatus.PASSED)

    def test_em324_self_comparison_rejected_and_analytic_oracle_passes(self) -> None:
        with self.assertRaises(ValueError):
            compare_reference_outputs([0.01, 0.05], [0.01, 0.05], method_name="m", reference_name="m")
        oracle = run_analytic_oracle_benchmark()
        self.assertTrue(oracle.equivalence_established)
        self.assertFalse(oracle.external_reference_verified)

    def test_em330_em335_em430_real_empirical_execution_resume_and_compare(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gwas = root / "gwas.tsv"
            gwas.write_text(
                "SNP\tCHR\tBP\tA1\tA2\tZ\tGENE\n"
                "rs1\t1\t100\tA\tG\t3.1\tGENE_A\n"
                "rs2\t1\t200\tC\tT\t-2.8\tGENE_A\n"
                "rs3\t1\t300\tG\tA\t0.4\tGENE_A\n",
                encoding="utf-8",
            )
            ld = root / "ld.json"
            ld.write_text(
                json.dumps({"R": [[1.0, 0.8, 0.1], [0.8, 1.0, 0.1], [0.1, 0.1, 1.0]], "variant_ids": ["1:100:A:G", "1:200:C:T", "1:300:G:A"], "alleles": [["A", "G"], ["C", "T"], ["G", "A"]]}),
                encoding="utf-8",
            )
            gmt = root / "pathways.gmt"
            gmt.write_text("PW_TEST\tdesc\tGENE_A\tGENE_B\n", encoding="utf-8")

            manifest_path = root / "emp.yaml"
            manifest_path.write_text(
                f"schema_version: '2.1'\nstudy:\n  id: EMP_REAL_01\n  mode: empirical\n  bar_increment: 0\n"
                f"inputs:\n  gwas_path: {gwas.name}\n  ld_path: {ld.name}\n  pathways_path: {gmt.name}\n"
                f"execution:\n  random_seed: 42\n  memory_mb: 4096\n",
                encoding="utf-8",
            )
            manifest = validate_and_freeze_manifest(manifest_path, check_input_files=True)
            rplan = plan_study_resources(manifest)
            self.assertEqual(rplan["study_mode"], "empirical")

            out1 = root / "out1"
            bundle1 = execute_study(manifest, out_dir=out1, allow_synthetic=False)
            self.assertEqual(bundle1["study_mode"], "empirical")
            self.assertTrue((out1 / "study_ledger.json").exists())
            self.assertTrue((out1 / "scientific_companion.html").exists())

            # Resume should succeed cleanly
            bundle2 = execute_study(manifest, out_dir=out1, allow_synthetic=False, resume=True)
            delta = compare_study_bundles(bundle1, bundle2)
            self.assertEqual(delta["gene_universe_delta"], 0)
            self.assertAlmostEqual(delta["max_gene_p_abs_delta"], 0.0, places=12)
            self.assertEqual(delta["independent_evidence_increment"], 0)

    def test_em340_em343_deep_tail_saddlepoint_and_log10_p(self) -> None:
        res = evaluate_weighted_chi2(10000.0, np.array([1.0, 0.5, 0.25]))
        self.assertTrue(math.isfinite(res.log_p_value.unwrap()))
        self.assertLess(res.log_p_value.unwrap(), -1000.0)
        self.assertGreaterEqual(res.p_value.value, 0.0)

    def test_em371_em381_em390_closure_obligations_prose_linter_and_registry_docs(self) -> None:
        # Negation-aware prose linter should not flag negated claim, but must flag positive unverified claim
        v_neg = lint_prose_claims(
            "This native approximation is not numerically equivalent to official MAGMA.",
            location="doc",
            evidence={"external_parity_verified": False},
        )
        self.assertEqual(len(v_neg), 0)
        v_pos = lint_prose_claims(
            "This method is numerically equivalent to official MAGMA.",
            location="doc",
            evidence={"external_parity_verified": False},
        )
        self.assertGreater(len(v_pos), 0)

        # Negative-control suite must pass all controls
        nc = run_negative_control_suite()
        self.assertTrue(nc["all_controls_passed"])

        # Registry docs in README.md must verify cleanly
        readme_path = Path(__file__).resolve().parents[1] / "README.md"
        ok, errs = verify_registry_docs(readme_path)
        self.assertTrue(ok, f"Registry docs mismatch: {errs}")

        # Closure ledger & obligations reopen
        bundle = {"study_id": "CL_TEST", "gates": {"C": {"status": "NOT_RUN"}, "E": {"status": "NOT_RUN"}}, "n_independent_gwas_sources": 1}
        ledger = compute_closure_ledger(bundle)
        self.assertEqual(ledger.bar_increment, 0)
        self.assertEqual(ledger.study_evidence, "SINGLE_GWAS_DISCOVERY_ONLY")
        self.assertGreaterEqual(len(ledger.meters), 8)
        ob = ScientificObligation(obligation_id="OBL-T1", kind=next(iter(ObligationKind)), statement="Parity", status=ObligationStatus.SATISFIED_WITHIN_SCOPE, required_evidence="ref_artifact")
        reopened = ob.reopen("backend_changed")
        self.assertEqual(reopened.status, ObligationStatus.REOPENED)

        # MR exchange adapter preserves non-independence
        mr_env = MRExchangeAdapter.ingest_mr_summary(
            exposure_id="EXP1",
            outcome_id="OUT1",
            instrument_set_id="IV1",
            n_instruments=12,
            beta_ivw=0.25,
            se_ivw=0.05,
            identity=SharedEvidenceIdentity(gwas_source_id="GWAS_1"),
        )
        self.assertFalse(mr_env.payload.unwrap()["independent_gwas_replication"])


if __name__ == "__main__":
    unittest.main()
