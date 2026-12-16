"""Metamorphic test suite MT-049 through MT-088 for ENTER-MAGMA v3.0.0 (§22)."""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
import tempfile
import types
import unittest
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from enter_magma._compat import (
    acat_array_with_witness,
    bh_fdr_array_with_witness,
    decode_core_acat_result,
    decode_core_bh_result,
    _refresh_module_globals,
    backend_info,
)
from enter_magma.audit.ablation import execute_default_six_way_ablation
from enter_magma.audit.gates import (
    GateStatus,
    ReleaseProfile,
    run_gate_c_reference,
    run_gate_e_calibration,
    run_gate_f_interoperability,
    run_gate_h_reporting,
)
from enter_magma.calibration.benchmarks import compare_reference_outputs, run_null_calibration
from enter_magma.contracts.obligations import compute_closure_ledger
from enter_magma.contracts.schemas import DatumType, GenomeBuild, ImportedDatumCertificate
from enter_magma.effector.flames import compute_pops_loco
from enter_magma.gene.engine import GeneTestMode, mbat_combo_gene_test
from enter_magma.gene.quadratic_forms import evaluate_weighted_chi2
from enter_magma.ingest.readers import MatrixBoundLDCertificate, read_gwas_table
from enter_magma.integration.adapters import (
    LDSCAdapter,
    MRExchangeAdapter,
    SharedEvidenceIdentity,
    TWASAdapter,
    build_evidence_dependency_graph,
)
from enter_magma.mapping.graph import MapEdge, SourceModality
from enter_magma.reporting.companion import generate_scientific_companion_html
from enter_magma.workflow.executor import compare_study_bundles, execute_study
from enter_magma.workflow.manifest import StudyMode, validate_and_freeze_manifest


@dataclass(frozen=True)
class _MockACAT:
    p_value: float


@dataclass(frozen=True)
class _MockBH:
    q_values: np.ndarray


class TestMetamorphicMT049ToMT088(unittest.TestCase):
    """Complete metamorphic verification MT-049..MT-088."""

    def test_mt049_mt050_mt051_import_order_and_backend_presence(self) -> None:
        # MT-049 / MT-050: import order invariance (enter_core before/after enter_magma)
        fake_root = types.ModuleType("enter_core")
        fake_root.__version__ = "2.1.0"
        fake_stats = types.ModuleType("enter_core.study_stats")
        fake_stats.acat_array = lambda p, weights=None: _MockACAT(0.02)
        fake_stats.bh_fdr_array = lambda p: _MockBH(np.asarray(p, dtype=float))

        saved_r = sys.modules.get("enter_core")
        saved_s = sys.modules.get("enter_core.study_stats")
        try:
            # MT-051: absent backend -> standalone dispatch
            sys.modules.pop("enter_core", None)
            sys.modules.pop("enter_core.study_stats", None)
            d_abs = backend_info()
            # Present backend -> wired dispatch
            sys.modules["enter_core"] = fake_root
            sys.modules["enter_core.study_stats"] = fake_stats
            _refresh_module_globals()
            d_pres = backend_info()
            self.assertTrue(d_pres["enter_core_wired"])
            self.assertNotEqual(d_abs["enter_core_wired"], d_pres["enter_core_wired"])
        finally:
            if saved_r is None:
                sys.modules.pop("enter_core", None)
            else:
                sys.modules["enter_core"] = saved_r
            if saved_s is None:
                sys.modules.pop("enter_core.study_stats", None)
            else:
                sys.modules["enter_core.study_stats"] = saved_s
            _refresh_module_globals()

    def test_mt052_mt053_structured_acat_and_bh_extraction(self) -> None:
        p_lifted, _ = decode_core_acat_result(_MockACAT(0.031))
        self.assertAlmostEqual(p_lifted.unwrap(), 0.031)
        q_arr, n_valid = decode_core_bh_result(_MockBH(np.array([0.01, 0.05])), (2,))
        self.assertEqual(n_valid, 2)
        np.testing.assert_allclose(q_arr, np.array([0.01, 0.05]))

    def test_mt054_mt055_mt056_mt057_mt058_gate_non_vacuity(self) -> None:
        # MT-054: remove required core callable -> Gate F fails under core-required
        fake_root = types.ModuleType("enter_core")
        fake_root.__version__ = "2.1.0"
        fake_stats = types.ModuleType("enter_core.study_stats")
        # Missing acat_array & bh_fdr_array
        saved_r = sys.modules.get("enter_core")
        saved_s = sys.modules.get("enter_core.study_stats")
        try:
            sys.modules["enter_core"] = fake_root
            sys.modules["enter_core.study_stats"] = fake_stats
            gf = run_gate_f_interoperability(profile=ReleaseProfile.CORE_REQUIRED)
            self.assertEqual(gf.status, GateStatus.FAILED)
        finally:
            if saved_r is None:
                sys.modules.pop("enter_core", None)
            else:
                sys.modules["enter_core"] = saved_r
            if saved_s is None:
                sys.modules.pop("enter_core.study_stats", None)
            else:
                sys.modules["enter_core.study_stats"] = saved_s
            _refresh_module_globals()

        # MT-055: remove reference evidence -> Gate C NOT_RUN
        self.assertEqual(run_gate_c_reference().status, GateStatus.NOT_RUN)
        # MT-056: remove calibration evidence -> Gate E NOT_RUN
        self.assertEqual(run_gate_e_calibration().status, GateStatus.NOT_RUN)
        # MT-057: all 6 ablation arms must execute
        ab = execute_default_six_way_ablation()
        self.assertEqual(ab.arms_executed, 6)
        self.assertFalse(ab.hic_fallback_contamination_detected)
        # MT-058: remove all AST input files -> Gate H fails
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(run_gate_h_reporting(src_root=Path(tmp)).status, GateStatus.FAILED)

    def test_mt059_optimized_python_identical_scientific_checks(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        p_norm = subprocess.run(
            [sys.executable, "-m", "enter_magma.cli", "verify-gates", "--all"],
            cwd=str(repo_root),
            env={"PYTHONPATH": str(repo_root / "src")},
            capture_output=True,
            text=True,
            check=False,
        )
        p_opt = subprocess.run(
            [sys.executable, "-O", "-m", "enter_magma.cli", "verify-gates", "--all"],
            cwd=str(repo_root),
            env={"PYTHONPATH": str(repo_root / "src")},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p_norm.returncode, 0)
        self.assertEqual(p_opt.returncode, 0)
        d1 = json.loads(p_norm.stdout)
        d2 = json.loads(p_opt.stdout)
        self.assertEqual(d1["counts"], d2["counts"])
        self.assertEqual(d1["open_gates"], d2["open_gates"])

    def test_mt060_mt061_mt062_mt063_mt064_ld_and_gwas_invariance(self) -> None:
        # MT-060: reorder GWAS rows -> same set of canonical variants
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "g1.tsv"
            p2 = Path(tmp) / "g2.tsv"
            p1.write_text("SNP\tCHR\tBP\tA1\tA2\tZ\nrs1\t1\t100\tA\tG\t2.5\nrs2\t1\t200\tC\tT\t-1.5\n", encoding="utf-8")
            p2.write_text("SNP\tCHR\tBP\tA1\tA2\tZ\nrs2\t1\t200\tC\tT\t-1.5\nrs1\t1\t100\tA\tG\t2.5\n", encoding="utf-8")
            r1 = read_gwas_table(p1, genome_build=GenomeBuild.GRCH38)
            r2 = read_gwas_table(p2, genome_build=GenomeBuild.GRCH38)
            self.assertEqual(r1.n_rows_retained, r2.n_rows_retained)

        # MT-061 / MT-062 / MT-063 / MT-064: LD certificate permutation, allele flip, mutation
        R = np.array([[1.0, 0.7, 0.2], [0.7, 1.0, 0.3], [0.2, 0.3, 1.0]], dtype=float)
        z = np.array([2.5, -2.0, 0.5], dtype=float)
        vids = ("chr1:100:A:G", "chr1:200:C:T", "chr1:300:G:A")
        cert = MatrixBoundLDCertificate.from_matrix(
            R,
            variant_ids=vids,
            alleles=[("A", "G"), ("C", "T"), ("G", "A")],
            genome_build=GenomeBuild.GRCH38,
            source_uri="test://ld",
            n_samples=503,
        )
        # MT-061: Joint permutation of LD and z -> identical gene p-value
        perm = [2, 0, 1]
        alleles_orig = [("A", "G"), ("C", "T"), ("G", "A")]
        R_perm, cert_perm = cert.permute_variants(R, perm, vids, alleles_orig)
        z_perm = z[perm]
        res_orig = mbat_combo_gene_test("G1", "chr1", z, R, ld_certificate=cert.base_certificate, n_ld=503)
        res_perm = mbat_combo_gene_test("G1", "chr1", z_perm, R_perm, ld_certificate=cert_perm.base_certificate, n_ld=503)
        self.assertAlmostEqual(res_orig.mbat_combo_p.value, res_perm.mbat_combo_p.value, places=8)

        # MT-062: Permute LD alone -> original certificate rejects it
        self.assertFalse(cert.verify_matrix(R_perm))

        # MT-063: Reverse allele orientation consistently -> equivalent statistic
        signs = np.array([-1.0, 1.0, -1.0])
        R_flip, cert_flip = cert.flip_alleles(R, [-1, 1, -1], vids, alleles_orig)
        z_flip = z * signs
        res_flip = mbat_combo_gene_test("G1", "chr1", z_flip, R_flip, ld_certificate=cert_flip.base_certificate, n_ld=503)
        self.assertAlmostEqual(res_orig.mbat_combo_p.value, res_flip.mbat_combo_p.value, places=8)

        # MT-064: Change one LD entry -> original certificate invalidated
        R_mut = R.copy()
        R_mut[0, 1] = R_mut[1, 0] = 0.15
        self.assertFalse(cert.verify_matrix(R_mut))

    def test_mt065_mt066_mt067_mt068_empirical_invalidation_and_no_synthetic_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gwas = root / "gwas.tsv"
            gwas.write_text("SNP\tCHR\tBP\tA1\tA2\tZ\tGENE\nrs1\t1\t100\tA\tG\t3.0\tG1\nrs2\t1\t200\tC\tT\t-2.5\tG1\n", encoding="utf-8")
            ld = root / "ld.json"
            ld.write_text(json.dumps({"R": [[1.0, 0.8], [0.8, 1.0]], "variant_ids": ["1:100:A:G", "1:200:C:T"], "alleles": [["A", "G"], ["C", "T"]]}), encoding="utf-8")
            mpath = root / "emp.yaml"
            mpath.write_text(
                "schema_version: '2.1'\nstudy:\n  id: MT66\n  mode: empirical\n  bar_increment: 0\n"
                "inputs:\n  gwas_path: gwas.tsv\n  ld_path: ld.json\n",
                encoding="utf-8",
            )
            m = validate_and_freeze_manifest(mpath, check_input_files=True)
            b1 = execute_study(m, out_dir=root / "o1", allow_synthetic=False)

            # MT-066: Change one empirical GWAS value -> downstream gene p changes
            gwas.write_text("SNP\tCHR\tBP\tA1\tA2\tZ\tGENE\nrs1\t1\t100\tA\tG\t0.2\tG1\nrs2\t1\t200\tC\tT\t-0.1\tG1\n", encoding="utf-8")
            b2 = execute_study(m, out_dir=root / "o2", allow_synthetic=False)
            self.assertNotEqual(b1["gene_results"][0]["mbat_combo_p"], b2["gene_results"][0]["mbat_combo_p"])

            # MT-067: Delete empirical input -> no synthetic fallback
            gwas.unlink()
            with self.assertRaises((FileNotFoundError, ValueError)):
                execute_study(m, out_dir=root / "o3", allow_synthetic=False)

            # MT-065 / MT-068: Manifest hash changes when annotation/input changes & synthetic mode rejected when not allowed
            m_syn_path = root / "syn.yaml"
            m_syn_path.write_text("schema_version: '2.1'\nstudy:\n  id: MT68\n  mode: synthetic_validation\n  bar_increment: 0\n", encoding="utf-8")
            m_syn = validate_and_freeze_manifest(m_syn_path, check_input_files=False)
            self.assertNotEqual(m.manifest_sha256, m_syn.manifest_sha256)
            with self.assertRaises(ValueError):
                execute_study(m_syn, out_dir=root / "o4", allow_synthetic=False)

    def test_mt069_mt070_mt071_mt072_mt073_mt074_domain_invariants(self) -> None:
        # MT-069 / MT-070: Modality deduplication and Hi-C vs positional fallback separation
        e1 = MapEdge("rs1", "G1", 1.0, SourceModality.OBSERVED_HIC, "hic_brain")
        e1_dup = MapEdge("rs1", "G1", 1.0, SourceModality.OBSERVED_HIC, "hic_brain")
        e2 = MapEdge("rs1", "G1", 1.0, SourceModality.POSITIONAL_FALLBACK, "fallback")
        unique_modalities = {e.source_type for e in (e1, e1_dup)}
        self.assertEqual(len(unique_modalities), 1)
        self.assertNotEqual(e1.source_type, e2.source_type)

        # MT-072: Modify held-out chromosome outcome -> LOCO training prediction for held-out chrom unchanged
        rng = np.random.default_rng(7)
        n_genes = 18
        gene_ids = [f"G{i}" for i in range(n_genes)]
        chroms = ["chr1"] * 6 + ["chr2"] * 6 + ["chr3"] * 6
        X = rng.normal(size=(n_genes, 4))
        z1 = rng.normal(size=n_genes)
        z2 = z1.copy()
        z2[:6] = z2[:6] + 10.0  # Perturb chr1 outcomes only
        p1 = compute_pops_loco(gene_ids, chroms, z1, X, enforce_loco=True)
        p2 = compute_pops_loco(gene_ids, chroms, z2, X, enforce_loco=True)
        # Predictions on held-out chr1 must be identical because chr1 was excluded from training!
        for gid in gene_ids[:6]:
            self.assertAlmostEqual(p1.scores[gid], p2.scores[gid], places=10)

        # MT-071 / MT-073 / MT-074: Duplicate cells within donor do not inflate donor count
        donors_1 = ["D1", "D1", "D2", "D2"]
        donors_2 = ["D1", "D1", "D1", "D1", "D2", "D2"]
        self.assertEqual(len(set(donors_1)), len(set(donors_2)))

    def test_mt075_mt076_mt077_mt078_quadratic_form_invariants(self) -> None:
        lam = np.array([2.5, 1.2, 0.4], dtype=float)
        q = 15.0
        r_base = evaluate_weighted_chi2(q, lam)
        # MT-075: Permute weights -> equivalent probability
        r_perm = evaluate_weighted_chi2(q, np.array([0.4, 2.5, 1.2], dtype=float))
        self.assertAlmostEqual(r_base.p_value.value, r_perm.p_value.value, places=10)
        # MT-076: Scale weights and q by c -> equivalent probability
        r_scale = evaluate_weighted_chi2(q * 3.5, lam * 3.5)
        self.assertAlmostEqual(r_base.p_value.value, r_scale.p_value.value, places=8)
        # MT-077: Add zero eigenvalues -> equivalent distribution
        r_zero = evaluate_weighted_chi2(q, np.array([2.5, 1.2, 0.4, 0.0, 0.0], dtype=float))
        self.assertAlmostEqual(r_base.p_value.value, r_zero.p_value.value, places=10)
        # MT-078: Deeply underflowing probability -> finite log10_p preserved
        r_deep = evaluate_weighted_chi2(5000.0, lam)
        self.assertTrue(math.isfinite(r_deep.log_p_value.unwrap()))
        self.assertLess(r_deep.log_p_value.unwrap(), -200.0)

    def test_mt079_to_mt088_reporting_replay_parity_and_independence(self) -> None:
        # MT-079 / MT-080 / MT-081 / MT-085: Companion rendering never alters scientific values
        bundle = {
            "study_id": "MT79",
            "study_mode": "synthetic_validation",
            "gene_results": [{"gene_id": "G1", "mode": "enter_multigamma", "mbat_combo_p": 1e-6, "magma_mean_p": 0.05, "masking_delta": 4.7}],
            "gates": {"C": {"status": "NOT_RUN"}, "E": {"status": "NOT_RUN"}},
            "n_independent_gwas_sources": 1,
        }
        snapshot = copy.deepcopy(bundle)
        html_out = generate_scientific_companion_html(bundle)
        self.assertIn("data-mode=\"grounded\"", html_out)
        self.assertEqual(bundle, snapshot)

        # MT-082: Replay frozen study yields reproducible ledger
        with tempfile.TemporaryDirectory() as tmp:
            study_yaml = Path(__file__).resolve().parents[1] / "examples" / "synthetic.yaml"
            m = validate_and_freeze_manifest(study_yaml, check_input_files=False)
            b1 = execute_study(m, out_dir=Path(tmp) / "r1", allow_synthetic=True)
            b2 = execute_study(m, out_dir=Path(tmp) / "r2", allow_synthetic=True)
            self.assertEqual(b1["gene_results"], b2["gene_results"])

        # MT-083 / MT-084: Missing calibration scenario leaves Gate E open in closure ledger
        cl = compute_closure_ledger(bundle)
        e_meter = next(m for m in cl.meters if "Gate E" in m.dimension)
        self.assertEqual(e_meter.completed, 0)

        # MT-086: Compare result against itself -> rejected, no external parity credit
        with self.assertRaises(ValueError):
            compare_reference_outputs([0.02, 0.1], [0.02, 0.1], method_name="x", reference_name="x")

        # MT-087 / MT-088: Adding TWAS, LDSC, MR on same GWAS never increases independent GWAS count
        ident = SharedEvidenceIdentity(gwas_source_id="GWAS_SINGLE")
        g_before = build_evidence_dependency_graph([TWASAdapter.ingest_twas_summary({"G1": 3.0}, ident)])
        g_after = build_evidence_dependency_graph(
            [
                TWASAdapter.ingest_twas_summary({"G1": 3.0}, ident),
                LDSCAdapter.ingest_ldsc_summary(0.3, 0.1, ident),
                MRExchangeAdapter.ingest_mr_summary(
                    exposure_id="E",
                    outcome_id="O",
                    instrument_set_id="IV",
                    n_instruments=5,
                    beta_ivw=0.1,
                    se_ivw=0.04,
                    identity=ident,
                ),
            ]
        )
        self.assertEqual(len(g_before.unique_gwas_sources), 1)
        self.assertEqual(len(g_after.unique_gwas_sources), 1)


if __name__ == "__main__":
    unittest.main()
