"""ENT221-ENT226 Claim Linter, ENT225 AST Self-Lint, and Metamorphic Tests (MT-019 to MT-026)."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import numpy as np
from scipy import stats

from enter_magma._compat import Lifted, acat_array
from enter_magma.audit.claim_linter import lint_claims, lint_source_ast_ent225
from enter_magma.contracts.schemas import DatumType, GenomeBuild, ImportedDatumCertificate
from enter_magma.effector.flames import compute_pops_loco
from enter_magma.gene.engine import mbat_combo_gene_test
from enter_magma.ingest.ld_audit import audit_ld_matrix
from enter_magma.pathway.gsa_mixer import fit_gsa_mixer_univariate
from enter_magma.pathway.overlap_null import overlap_aware_pathway_test


class TestAuditLinterAndMetamorphic(unittest.TestCase):
    def test_ent221_through_ent226_claim_linter(self) -> None:
        bad_claims = [
            {"claim_id": "c1", "claim_type": "causal_effector", "has_credible_set": False},
            {"claim_id": "c2", "claim_type": "pathway_enrichment", "overlap_aware_conditioned": False},
            {"claim_id": "c3", "claim_type": "global_cell_type_specificity", "n_organs": 1},
            {"claim_id": "c4", "claim_type": "flames_effector", "loco_enforced": False},
            {"claim_id": "c5", "claim_type": "gene_test", "zero_imputed_missing": True},
            {"claim_id": "c6", "claim_type": "spatial_region_enrichment", "aggregation_method": "fisher"},
        ]
        violations = lint_claims(bad_claims)
        rules = {v.rule_id for v in violations}
        self.assertEqual(rules, {"ENT221", "ENT222", "ENT223", "ENT224", "ENT225", "ENT226"})

        good_claims = [
            {"claim_id": "g1", "claim_type": "causal_effector", "has_credible_set": True},
            {"claim_id": "g2", "claim_type": "pathway_enrichment", "overlap_aware_conditioned": True},
            {"claim_id": "g3", "claim_type": "global_cell_type_specificity", "n_organs": 4},
            {"claim_id": "g4", "claim_type": "flames_effector", "loco_enforced": True},
            {"claim_id": "g5", "claim_type": "spatial_region_enrichment", "aggregation_method": "acat_array_cauchy"},
        ]
        self.assertEqual(len(lint_claims(good_claims)), 0)

    def test_ent225_ast_self_lint_zero_violations(self) -> None:
        src_dir = Path(__file__).resolve().parents[1] / "src" / "enter_magma"
        violations = lint_source_ast_ent225(src_dir)
        self.assertEqual(violations, (), f"Unexpected ENT225 AST violations: {violations}")

    def test_mt019_allele_flip_and_snp_order_invariance(self) -> None:
        R = np.array([[1.0, 0.6, 0.2], [0.6, 1.0, 0.4], [0.2, 0.4, 1.0]])
        z = np.array([3.2, -1.8, 2.1])
        cert = ImportedDatumCertificate.from_array(
            R, datum_type=DatumType.LD_MATRIX, genome_build=GenomeBuild.GRCH38, source_uri="mem://mt019", n_samples=503
        )
        base = mbat_combo_gene_test("G1", "chr1", z, R, ld_certificate=cert, n_ld=503)

        # Flip allele 1: z[1] -> -z[1] and row/col 1 of R negated off-diagonal
        s = np.diag([1.0, -1.0, 1.0])
        R_flip = s @ R @ s
        z_flip = s @ z
        cert_flip = ImportedDatumCertificate.from_array(
            R_flip, datum_type=DatumType.LD_MATRIX, genome_build=GenomeBuild.GRCH38, source_uri="mem://mt019_flip", n_samples=503
        )
        flipped = mbat_combo_gene_test("G1", "chr1", z_flip, R_flip, ld_certificate=cert_flip, n_ld=503)
        self.assertAlmostEqual(base.mbat_combo_p.value, flipped.mbat_combo_p.value, places=12)
        self.assertAlmostEqual(base.magma_mean_p.value, flipped.magma_mean_p.value, places=12)

        # Permute SNP order [2, 0, 1]
        perm = [2, 0, 1]
        R_perm = R[np.ix_(perm, perm)]
        z_perm = z[perm]
        cert_perm = ImportedDatumCertificate.from_array(
            R_perm, datum_type=DatumType.LD_MATRIX, genome_build=GenomeBuild.GRCH38, source_uri="mem://mt019_perm", n_samples=503
        )
        permuted = mbat_combo_gene_test("G1", "chr1", z_perm, R_perm, ld_certificate=cert_perm, n_ld=503)
        self.assertAlmostEqual(base.mbat_combo_p.value, permuted.mbat_combo_p.value, places=12)

    def test_mt020_synthetic_haplotype_masking_recovery(self) -> None:
        R = np.array([[1.0, 0.85], [0.85, 1.0]])
        z = R @ np.array([15.0, -15.0])
        cert = ImportedDatumCertificate.from_array(
            R, datum_type=DatumType.LD_MATRIX, genome_build=GenomeBuild.GRCH38, source_uri="mem://mt020", n_samples=503
        )
        res = mbat_combo_gene_test("G_MASK", "chr1", z, R, ld_certificate=cert, n_ld=503)
        self.assertLess(res.mbat_combo_p.value, res.magma_mean_p.value * 1e-6)

    def test_mt021_hub_gene_inflation_null(self) -> None:
        rng = np.random.default_rng(2026)
        gene_z = {f"G{i}": float(rng.normal(0.0, 1.0)) for i in range(250)}
        gene_z["HUB"] = 14.0
        # 50 synthetic overlapping pathways all containing HUB + random background genes
        pathways = {
            f"PW_{k}": ["HUB"] + [f"G{int(x)}" for x in rng.choice(250, size=11, replace=False)]
            for k in range(50)
        }
        report = overlap_aware_pathway_test(gene_z, pathways, alpha=0.05, n_permutations=150, seed=2026)
        # Naive MAGMA is severely inflated by HUB, whereas overlap-aware keeps FPR controlled
        self.assertGreater(report.naive_significant, 20)
        self.assertLessEqual(report.overlap_aware_significant / 50.0, 0.12)
        self.assertGreater(len(report.hub_driven_false_positives), 15)

    def test_mt022_loco_leakage_invariance(self) -> None:
        rng = np.random.default_rng(99)
        n = 60
        gids = [f"G{i}" for i in range(n)]
        chrs = [f"chr{(i % 3) + 1}" for i in range(n)]
        X = rng.normal(size=(n, 4))
        y = rng.normal(size=n)

        res1 = compute_pops_loco(gids, chrs, y, X, enforce_loco=True)
        # Massively perturb chr1 features and targets
        X_pert = X.copy()
        y_pert = y.copy()
        chr1_mask = np.array([c == "chr1" for c in chrs])
        X_pert[chr1_mask] += 1000.0
        y_pert[chr1_mask] += 1000.0
        res2 = compute_pops_loco(gids, chrs, y_pert, X_pert, enforce_loco=True)

        # Model weights applied to chr1 must be bit-for-bit identical (zero leakage!)
        np.testing.assert_allclose(res1.weights_by_chrom["chr1"], res2.weights_by_chrom["chr1"], rtol=0, atol=1e-15)

    def test_mt023_miss_not_zero_invariant(self) -> None:
        R = np.eye(3)
        z_nan = np.array([1.0, float("nan"), 2.0])
        cert = ImportedDatumCertificate.from_array(
            R, datum_type=DatumType.LD_MATRIX, genome_build=GenomeBuild.GRCH38, source_uri="mem://mt023", n_samples=500
        )
        res = mbat_combo_gene_test("G_NAN", "chr1", z_nan, R, ld_certificate=cert, n_ld=500)
        self.assertTrue(res.mbat_combo_p.is_missing)
        self.assertTrue(res.masking_delta.is_missing)
        with self.assertRaises(TypeError):
            bool(Lifted.missing("NON_FINITE"))

    def test_mt024_cauchy_vs_fisher_under_spatial_autocorrelation(self) -> None:
        # 20 perfectly autocorrelated null spots all sharing the same p = 0.08
        pvals = [0.08] * 20
        p_cauchy = acat_array(pvals).unwrap()
        # Fisher assumes independence -> catastrophic false positive (~1e-10)
        fisher_stat = -2.0 * sum(math.log(p) for p in pvals)
        p_fisher = float(stats.chi2.sf(fisher_stat, df=2 * len(pvals)))
        self.assertLess(p_fisher, 1e-6)
        self.assertAlmostEqual(p_cauchy, 0.08, places=6)

    def test_mt025_and_mt026_small_pathway_and_svd_math_verification(self) -> None:
        # MT-025: Small pathway (<10 genes) GSA-MiXeR positive Hessian SE & AIC recovery
        rng = np.random.default_rng(123)
        n_snps = 1000
        ld = rng.uniform(5.0, 20.0, size=n_snps)
        in_set = np.arange(n_snps) < 30
        z = rng.normal(0.0, 1.0, size=n_snps)
        z[in_set] = rng.normal(0.0, 4.0, size=30)
        res = fit_gsa_mixer_univariate("SMALL_6G", z, ld, in_set, n_gwas=40000, n_ld=503, n_genes_in_set=6)
        self.assertGreater(res.fold_enrichment_se.unwrap(), 0.0)
        self.assertGreater(res.delta_aic.unwrap(), 0.0)

        # MT-026: Exact analytical Cauchy identity for identical p-values + SVD error bound check
        for p in [0.5, 0.1, 1e-6, 1e-18]:
            self.assertAlmostEqual(acat_array([p, p, p]).unwrap(), p, delta=max(p * 1e-6, 1e-18))

        R = np.array([[1.0, 0.9, 0.8], [0.9, 1.0, 0.9], [0.8, 0.9, 1.0]])
        aud = audit_ld_matrix(R, n_ld=503, gamma=0.95)
        expected_eps = math.sqrt(max(1.0 - aud.retained_variance_fraction.unwrap(), 1e-12))
        self.assertAlmostEqual(aud.angular_error_bound.unwrap(), expected_eps, places=12)


if __name__ == "__main__":
    unittest.main()
