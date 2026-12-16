"""Tests for Stage 3 (FLAMES/LOCO PoPS), Stage 4 (GSA-MiXeR/Overlap Null/Cross-trait), Stage 5 (Single-Cell/Spatial), and ADR-005 Quarantine."""

from __future__ import annotations

import unittest
import warnings

import numpy as np

from enter_magma._compat import ExperimentalResult, ExperimentalWarning
from enter_magma.cellular.single_cell import (
    audit_multi_organ_atlas,
    cepo_magma_gsea,
    compute_cepo_specificity,
    mbat_scdrs_score,
)
from enter_magma.cellular.spatial import compute_microdomain_gss, gsmap_spatial_bridge
from enter_magma.effector.flames import (
    CredibleSetSignal,
    LOCOViolationError,
    compute_pops_loco,
    flames_prioritize_effectors,
)
from enter_magma.experimental.bivariate_gsa_mixer import bivariate_gsa_mixer_logo
from enter_magma.experimental.gsmap_3d import gsmap_v2_3d_spatial
from enter_magma.experimental.kpops import kpops_loco_score
from enter_magma.pathway.cross_trait import magma_cofdr_partition, magma_ddx_dissect
from enter_magma.pathway.gsa_mixer import fit_gsa_mixer_univariate
from enter_magma.pathway.overlap_null import min_coordinate_sweeps, overlap_aware_pathway_test


class TestStages3To5AndExperimental(unittest.TestCase):
    def test_stage3_loco_pops_and_flames(self) -> None:
        rng = np.random.default_rng(11)
        n_genes = 60
        gene_ids = [f"G{i}" for i in range(n_genes)]
        chroms = [f"chr{(i % 3) + 1}" for i in range(n_genes)]
        X = rng.normal(0.0, 1.0, size=(n_genes, 5))
        true_w = np.array([1.5, -1.0, 0.8, 0.0, 0.0])
        y = X @ true_w + rng.normal(0.0, 0.5, size=n_genes)

        # Non-LOCO must fail closed by default
        with self.assertRaises(LOCOViolationError):
            compute_pops_loco(gene_ids, chroms, y, X, enforce_loco=False)

        # LOCO PoPS succeeds and feeds FLAMES
        pops = compute_pops_loco(gene_ids, chroms, y, X, enforce_loco=True)
        assert not isinstance(pops, ExperimentalResult)
        self.assertTrue(pops.loco_enforced)
        self.assertEqual(len(pops.scores), n_genes)

        cs = CredibleSetSignal(
            locus_id="L1",
            chromosome="chr1",
            candidate_genes=("G0", "G3", "G6"),
            gene_pip_sum={"G0": 0.75, "G3": 0.15, "G6": 0.05},
            gene_annotations={
                "G0": {"eqtl_support": 1.0, "hic_support": 1.0},
                "G3": {"eqtl_support": 0.0},
                "G6": {},
            },
        )
        eff = flames_prioritize_effectors([cs], pops)
        self.assertEqual(len(eff), 3)
        prob_sum = sum(e.flames_probability.unwrap() for e in eff)
        self.assertAlmostEqual(prob_sum, 1.0, places=6)

    def test_stage4_gsa_mixer_and_cross_trait(self) -> None:
        rng = np.random.default_rng(22)
        n_snps = 1200
        ld = rng.uniform(5.0, 25.0, size=n_snps)
        in_set = np.zeros(n_snps, dtype=bool)
        in_set[:40] = True  # small ~5-gene pathway (40 SNPs)
        # Strong enrichment inside gene set
        z = rng.normal(0.0, 1.0, size=n_snps)
        z[in_set] = rng.normal(0.0, 3.8, size=40)

        res = fit_gsa_mixer_univariate(
            "SMALL_SYNAPSE_SET", z, ld, in_set, n_gwas=50000, n_ld=503, n_genes_in_set=5
        )
        self.assertFalse(res.fold_enrichment.is_missing)
        self.assertGreater(res.fold_enrichment.unwrap(), 2.0)
        self.assertGreater(res.delta_aic.unwrap(), 2.0)
        self.assertFalse(res.cert_interval.lower.is_missing)

        # Cross-trait cofdr & DDx
        conjfdr = {f"G{i}": (1e-4 if i < 6 else 0.6) for i in range(40)}
        ddx_z = {f"G{i}": (4.5 if 10 <= i < 16 else 0.4) for i in range(40)}
        pws = {"P_SHARED": [f"G{i}" for i in range(6)], "P_DDX": [f"G{i}" for i in range(10, 16)]}
        cofdr_res = magma_cofdr_partition(conjfdr, pws)
        ddx_res = magma_ddx_dissect(ddx_z, pws)
        self.assertEqual(cofdr_res[0].track, "shared_pleiotropic")
        self.assertEqual(ddx_res[0].track, "disorder_discriminating")

    def test_stage5_single_cell_and_spatial_gsmap(self) -> None:
        rng = np.random.default_rng(33)
        n_cells, n_genes = 60, 30
        gene_ids = [f"G{i}" for i in range(n_genes)]
        cell_types = ["Excitatory"] * 20 + ["Microglia"] * 20 + ["Astrocyte"] * 20
        organs_single = ["Brain"] * n_cells
        organs_multi = ["Brain"] * 40 + ["Liver"] * 20
        donors = [f"D{i % 6}" for i in range(n_cells)]

        X = rng.exponential(0.5, size=(n_cells, n_genes))
        # Enrich G0..G4 in Excitatory cells
        X[:20, :5] += 5.0

        cepo = compute_cepo_specificity(X, gene_ids, cell_types)
        gene_z = {f"G{i}": (4.5 if i < 5 else 0.2) for i in range(n_genes)}
        gsea = cepo_magma_gsea(gene_z, cepo, mode="continuous")
        exc_res = [r for r in gsea if r.cell_type == "Excitatory"][0]
        self.assertLess(exc_res.p_value.value, 0.05)

        scdrs = mbat_scdrs_score(
            X, gene_ids, cell_types, organs_multi, {f"G{i}": 1.0 for i in range(5)}, donor_ids=donors, n_control_sets=60
        )
        self.assertFalse(scdrs.atlas_audit.warning_flag)
        self.assertLess(scdrs.group_mc_pvalues["Excitatory"].value, 0.1)

        single_audit = audit_multi_organ_atlas(organs_single, cell_types, donor_ids=donors)
        self.assertTrue(single_audit.warning_flag)

        # Spatial gsMap bridge
        spot_coords = rng.uniform(0, 10, size=(24, 2))
        spot_expr = rng.exponential(0.5, size=(24, 10))
        spot_expr[:12, :3] += 4.0
        gss = compute_microdomain_gss(spot_expr, spot_coords, k_neighbors=4)
        W = rng.uniform(0, 1, size=(120, 10))
        base_ld = rng.uniform(5.0, 20.0, size=(120, 2))
        chi2 = 1.0 + 0.05 * base_ld[:, 0] + 4.0 * (W[:, :3].sum(axis=1))
        spots, regs = gsmap_spatial_bridge(
            gss,
            spot_ids=[f"S{i}" for i in range(24)],
            region_ids=["Layer2_3"] * 12 + ["WhiteMatter"] * 12,
            snp_to_gene_weights=W,
            gwas_chi2=chi2,
            baseline_ld_scores=base_ld,
            n_gwas=50000,
            n_ld=503,
        )
        self.assertEqual(len(spots), 24)
        self.assertEqual(len(regs), 2)
        self.assertEqual(regs[0].aggregation_method, "acat_array_cauchy")

    def test_experimental_quarantine_warnings_and_non_promotable(self) -> None:
        rng = np.random.default_rng(44)
        X = rng.normal(size=(30, 4))
        y = rng.normal(size=30)
        gids = [f"G{i}" for i in range(30)]
        chrs = [f"chr{(i % 3) + 1}" for i in range(30)]

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            k_res = kpops_loco_score(gids, chrs, y, X)
            b_res = bivariate_gsa_mixer_logo(
                rng.normal(size=100), rng.normal(size=100), {"ROI1": np.arange(100) < 30}
            )
            g3d = gsmap_v2_3d_spatial(
                rng.exponential(0.5, size=(12, 5)),
                rng.uniform(0, 5, size=(12, 3)),
                [f"S{i}" for i in range(12)],
                ["R1"] * 12,
                rng.uniform(0, 1, size=(40, 5)),
                rng.chisquare(1.0, size=40),
                rng.uniform(1, 5, size=(40, 1)),
                n_gwas=10000,
                n_ld=500,
            )
            exp_warnings = [x for x in w if issubclass(x.category, ExperimentalWarning)]
            self.assertEqual(len(exp_warnings), 3)
            self.assertFalse(k_res.promotable)
            self.assertFalse(b_res.promotable)
            self.assertFalse(g3d.promotable)


if __name__ == "__main__":
    unittest.main()
