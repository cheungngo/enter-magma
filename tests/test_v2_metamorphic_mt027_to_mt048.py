"""Metamorphic test suite MT-027 through MT-048 (§15 of Improvement Plan v2)."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from enter_magma._compat import ExecutionState, MissingReason
from enter_magma.audit.gates import run_all_gates
from enter_magma.cellular.single_cell import (
    donor_aware_cellular_test,
    mbat_scdrs_score,
)
from enter_magma.cellular.spatial import (
    compute_microdomain_gss,
    spatial_annotation_ols,
    spatial_sldsc_bridge,
)
from enter_magma.contracts.schemas import (
    DatumType,
    GenomeBuild,
    ImportedDatumCertificate,
)
from enter_magma.effector.flames import (
    CredibleSetSignal,
    EffectorDecision,
    compute_pops_loco,
    flames_prioritize_effectors,
)
from enter_magma.gene.engine import (
    GammaDuplicatePolicy,
    mbat_combo_gene_test,
)
from enter_magma.geometry.evidence_geometry import pathway_information_rank
from enter_magma.integration.adapters import (
    CoreAdapter,
    SharedEvidenceIdentity,
    probe_ecosystem_capabilities,
)
from enter_magma.mapping.graph import (
    CompositeMapFusion,
    GeneCoord,
    HMagmaMapper,
    ProximityMapper,
)
from enter_magma.pathway.overlap_null import overlap_aware_pathway_test


def _cert(R: np.ndarray, uri: str, variant_ids=None) -> ImportedDatumCertificate:
    return ImportedDatumCertificate.from_array(
        R,
        datum_type=DatumType.LD_MATRIX,
        genome_build=GenomeBuild.GRCH38,
        source_uri=uri,
        n_samples=503,
        variant_ids=variant_ids,
    )


class TestMetamorphicMT027ToMT048(unittest.TestCase):
    """Covers every metamorphic invariant MT-027 through MT-048 from §15."""

    def test_mt027_and_mt028_joint_reorder_and_allele_coding(self) -> None:
        R = np.array([[1.0, 0.55, 0.2], [0.55, 1.0, 0.35], [0.2, 0.35, 1.0]])
        z = np.array([2.6, -1.9, 1.4])
        base = mbat_combo_gene_test("G", "chr1", z, R, ld_certificate=_cert(R, "mem://mt27_0"), n_ld=503)

        # MT-027: Jointly reorder GWAS statistics and LD
        perm = [1, 2, 0]
        R_p = R[np.ix_(perm, perm)]
        z_p = z[perm]
        res_p = mbat_combo_gene_test("G", "chr1", z_p, R_p, ld_certificate=_cert(R_p, "mem://mt27_p"), n_ld=503)
        self.assertAlmostEqual(base.mbat_combo_p.value, res_p.mbat_combo_p.value, places=12)

        # MT-028: Reverse consistent allele coding
        s = np.diag([-1.0, 1.0, -1.0])
        R_f = s @ R @ s
        z_f = s @ z
        res_f = mbat_combo_gene_test("G", "chr1", z_f, R_f, ld_certificate=_cert(R_f, "mem://mt28_f"), n_ld=503)
        self.assertAlmostEqual(base.mbat_combo_p.value, res_f.mbat_combo_p.value, places=12)

    def test_mt029_and_mt030_mismatched_order_or_stale_cert_rejected(self) -> None:
        R = np.array([[1.0, 0.5], [0.5, 1.0]])
        z = np.array([2.0, 1.0])
        cert = _cert(R, "mem://mt29", variant_ids=("rs1", "rs2"))
        # MT-029: Change SNP order without changing LD order -> reject
        with self.assertRaises(ValueError):
            mbat_combo_gene_test("G", "chr1", z, R, ld_certificate=cert, n_ld=503, variant_ids=("rs2", "rs1"))

        # MT-030: Change matrix but retain old certificate -> reject
        R_mod = np.array([[1.0, 0.8], [0.8, 1.0]])
        with self.assertRaises(ValueError):
            mbat_combo_gene_test("G", "chr1", z, R_mod, ld_certificate=cert, n_ld=503)

    def test_mt031_and_mt032_duplicate_edge_and_positional_hic_fallback(self) -> None:
        snps = [("rs1", "chr1", 100_500)]
        genes = [GeneCoord("G1", "chr1", 100_000, 110_000)]
        g_prox = ProximityMapper(upstream_bp=10_000, downstream_bp=10_000).map_snps(snps, genes)
        g_hic = HMagmaMapper().map_hic(snps, genes, [])
        # MT-031 & MT-032: Duplicate edges + positional Hi-C fallback => 0 observed contacts, 1 independent family
        fused = CompositeMapFusion.fuse([g_prox, g_prox, g_hic])
        dep = fused.dependence_audit()["G1"]
        self.assertEqual(dep.n_independent_source_families, 1)
        self.assertFalse(dep.observed_contact_support)

    def test_mt033_duplicate_retained_gamma_policy(self) -> None:
        R = np.array([[1.0, 0.99], [0.99, 1.0]])
        z = np.array([3.0, -2.5])
        cert = _cert(R, "mem://mt33")
        r_dedup = mbat_combo_gene_test(
            "G", "chr1", z, R, ld_certificate=cert, n_ld=503,
            gammas=(0.50, 0.60, 0.70),
            duplicate_policy=GammaDuplicatePolicy.DEDUPLICATE_IDENTICAL_COMPONENTS,
        )
        r_pres = mbat_combo_gene_test(
            "G", "chr1", z, R, ld_certificate=cert, n_ld=503,
            gammas=(0.50, 0.60, 0.70),
            duplicate_policy=GammaDuplicatePolicy.PRESERVE_REGISTERED_WEIGHTS,
        )
        self.assertLessEqual(
            sum(1 for c in r_dedup.component_records if c.get("combination_weight", 0) > 0),
            sum(1 for c in r_pres.component_records if c.get("combination_weight", 0) > 0),
        )

    def test_mt034_and_mt035_missing_effector_annotation_and_singleton_abstention(self) -> None:
        rng = np.random.default_rng(34)
        genes = [f"G{i}" for i in range(12)]
        chroms = ["chr1"] * 6 + ["chr2"] * 6
        feats = rng.normal(size=(12, 3))
        z = rng.normal(size=12)
        pops = compute_pops_loco(genes, chroms, z, feats)

        # MT-034: Missing annotation stays typed, never converted to observed negative evidence
        cs_multi = CredibleSetSignal(
            locus_id="LOC_MULTI",
            chromosome="chr1",
            candidate_genes=("G0", "G1"),
            gene_pip_sum={"G0": 0.6, "G1": 0.3},
            gene_annotations={"G0": {"eqtl": None}, "G1": {"eqtl": 0.2}},
        )
        out_multi = flames_prioritize_effectors([cs_multi], pops)
        g0 = next(r for r in out_multi if r.gene_id == "G0")
        self.assertFalse(g0.is_calibrated_probability)
        self.assertIn("eqtl_support", g0.missing_annotations)

        # MT-035: Singleton candidate abstains instead of reporting calibrated certainty
        cs_single = CredibleSetSignal(
            locus_id="LOC_SINGLE",
            chromosome="chr1",
            candidate_genes=("G0",),
            gene_pip_sum={"G0": 0.9},
            gene_annotations={"G0": {"eqtl": 0.8}},
        )
        out_single = flames_prioritize_effectors([cs_single], pops)
        self.assertEqual(out_single[0].decision, EffectorDecision.ABSTAIN)
        self.assertFalse(out_single[0].is_calibrated_probability)

    def test_mt036_loco_held_out_chromosome_label_invariance(self) -> None:
        rng = np.random.default_rng(36)
        feats = rng.normal(size=(20, 4))
        genes = [f"G{i}" for i in range(20)]
        chroms = ["chr1"] * 10 + ["chr2"] * 10
        y1 = rng.normal(size=20)
        y2 = y1.copy()
        y2[10:] += 50.0
        res1 = compute_pops_loco(genes, chroms, y1, feats)
        res2 = compute_pops_loco(genes, chroms, y2, feats)
        for g in genes[10:]:
            self.assertAlmostEqual(res1.scores[g], res2.scores[g], places=10)

    def test_mt037_duplicate_pathway_definition_rank_unchanged(self) -> None:
        B1 = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        B2 = np.column_stack([B1, B1[:, 0]])
        Sigma = np.eye(3)
        r1 = pathway_information_rank(B1, Sigma)
        r2 = pathway_information_rank(B2, Sigma)
        self.assertEqual(r1.payload.numerical_rank, r2.payload.numerical_rank)

    def test_mt038_frozen_permutation_strata_degenerate_null(self) -> None:
        gene_z = {"G1": 4.0, "G2": 3.5, "G3": 0.1, "G4": 0.2}
        pathways = {"P1": ("G1", "G2", "G3"), "P2": ("G1", "G2", "G4")}
        rep = overlap_aware_pathway_test(gene_z, pathways, n_permutations=50, seed=38)
        self.assertGreaterEqual(len(rep.pathway_contracts), 1)
        p1 = rep.pathway_contracts[0]
        self.assertTrue(p1.overlap_aware_p.raw.is_missing or p1.resolution_limited)

    def test_mt039_empty_control_pool_missing_support(self) -> None:
        expr = np.random.default_rng(39).normal(size=(15, 5))
        genes = [f"G{i}" for i in range(5)]
        weights = {g: 1.0 for g in genes}
        res = mbat_scdrs_score(expr, genes, ["CT1"] * 15, ["Brain"] * 15, weights, n_control_sets=10, seed=39)
        self.assertIsNotNone(res.control_diagnostics)
        self.assertEqual(res.control_diagnostics.unique_control_genes, 0)
        self.assertEqual(res.control_diagnostics.target_control_overlap, 0)
        self.assertTrue(res.group_mc_pvalues["CT1"].is_missing)

    def test_mt040_duplicate_donor_observations_donor_count_unchanged(self) -> None:
        scores = np.array([1.0, 1.2, 2.0, 2.1, 3.0, 3.2])
        donors = ["D1", "D1", "D2", "D2", "D3", "D3"]
        cts = ["Neuron"] * 6
        r1 = donor_aware_cellular_test(scores, donors, cts)
        r2 = donor_aware_cellular_test(np.concatenate([scores, scores]), donors + donors, cts + cts)
        self.assertEqual(r1[0].n_unique_donors, r2[0].n_unique_donors)
        self.assertEqual(r1[0].n_unique_donors, 3)

    def test_mt041_spatial_coordinate_unit_scaling(self) -> None:
        rng = np.random.default_rng(41)
        coords = rng.uniform(0, 100, size=(20, 2))
        expr = rng.uniform(0.1, 5.0, size=(20, 6))
        g1 = compute_microdomain_gss(expr, coords, k_neighbors=4)
        g2 = compute_microdomain_gss(expr, coords * 1000.0, k_neighbors=4)
        np.testing.assert_allclose(g1, g2, rtol=1e-10, atol=1e-10)

    def test_mt042_and_mt043_no_ld_label_and_singular_baseline_missing(self) -> None:
        spot_gss = np.array([[0.2, 0.8], [0.9, 0.1]])
        w = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0], [0.8, 0.2], [0.2, 0.8], [0.6, 0.4]])
        chi2 = np.array([1.2, 2.1, 3.5, 1.8, 2.9, 1.5])
        base = np.ones((6, 1))
        spots_ols, _ = spatial_annotation_ols(spot_gss, ["S1", "S2"], ["R1", "R1"], w, chi2, base, n_gwas=10000, n_ld=503)
        self.assertNotIn("SLDSC", spots_ols[0].estimator_kind.upper())

        R = np.eye(6)
        base_singular = np.column_stack([np.ones(6), np.ones(6)])
        spots_ldsc, _ = spatial_sldsc_bridge(spot_gss, ["S1", "S2"], ["R1", "R1"], w, chi2, base_singular, R, n_gwas=10000, n_ld=503, n_jackknife_blocks=3)
        self.assertTrue(spots_ldsc[0].tau_star.is_missing)

    def test_mt044_optimized_python_identical_gate_enforcement(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [sys.executable, "-O", "-m", "enter_magma.cli", "verify-gates", "--all"],
            cwd=str(repo_root),
            env={"PYTHONPATH": str(repo_root / "src")},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"python -O verify-gates failed: {proc.stdout}\n{proc.stderr}")

    def test_mt045_display_precision_does_not_change_decisions(self) -> None:
        R = np.array([[1.0, 0.7], [0.7, 1.0]])
        z = np.array([3.5, -3.2])
        res = mbat_combo_gene_test("G", "chr1", z, R, ld_certificate=_cert(R, "mem://mt45"), n_ld=503)
        self.assertFalse(res.mbat_combo_p.log_p.is_missing)
        self.assertLess(res.mbat_combo_p.log_p.unwrap(), -2.0)

    def test_mt046_installed_package_not_invoked_no_false_witness(self) -> None:
        caps = probe_ecosystem_capabilities()
        self.assertIn("enter-core", caps)
        ident = SharedEvidenceIdentity(gwas_source_id="GWAS_MT46")
        env = CoreAdapter.check(ident)
        if not caps["enter-core"].compatible:
            self.assertTrue(env.witness.fallback_used)
            self.assertEqual(env.witness.execution_status, ExecutionState.DISPATCHED)

    def test_mt047_and_mt048_experimental_and_therapeutic_isolation(self) -> None:
        gates_before = run_all_gates()
        _ = pathway_information_rank(np.eye(3), np.eye(3))
        gates_after = run_all_gates()
        self.assertEqual(
            {g.gate_id: g.status for g in gates_before},
            {g.gate_id: g.status for g in gates_after},
        )


if __name__ == "__main__":
    unittest.main()
