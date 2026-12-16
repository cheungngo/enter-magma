"""Tests for Stage 1 functional mapping and Stage 2 mBAT-combo / MAGMA / LD-duplicate audit."""

from __future__ import annotations

import unittest

import numpy as np

from enter_magma.contracts.schemas import DatumType, GenomeBuild, ImportedDatumCertificate
from enter_magma.gene.engine import (
    ld_duplicate_identifiability_audit,
    magma_baseline_gene_test,
    mbat_combo_gene_test,
)
from enter_magma.mapping.graph import (
    CompositeMapFusion,
    EMagmaMapper,
    GeneCoord,
    HMagmaMapper,
    ProximityMapper,
    SourceModality,
)


class TestStage1And2(unittest.TestCase):
    def test_functional_mappers_and_evidence_decomposition(self) -> None:
        genes = [
            GeneCoord("GENE_A", "chr1", 100_000, 120_000, "+"),
            GeneCoord("GENE_B", "chr1", 500_000, 520_000, "+"),
            GeneCoord("GENE_C", "chr1", 900_000, 910_000, "-"),
        ]
        snps = [
            ("rs1", "chr1", 105_000),  # inside GENE_A
            ("rs2", "chr1", 300_000),  # distal enhancer looping to GENE_B
            ("rs3", "chr1", 700_000),  # eQTL for GENE_C
        ]
        g_prox = ProximityMapper(upstream_bp=10_000, downstream_bp=10_000).map_snps(snps, genes)
        g_eqtl = EMagmaMapper(fdr_threshold=0.05).map_eqtls(
            [
                {"snp_id": "rs1", "gene_id": "GENE_A", "fdr": 0.01},
                {"snp_id": "rs3", "gene_id": "GENE_C", "fdr": 0.02},
                {"snp_id": "rs3", "gene_id": "GENE_B", "fdr": 0.25},  # filtered out
            ],
            tissue_id="Brain_Cortex",
        )
        g_hic = HMagmaMapper().map_hic(
            snps,
            genes,
            [{"chromosome": "chr1", "anchor_start": 295_000, "anchor_end": 305_000, "target_gene_id": "GENE_B"}],
        )

        fused = CompositeMapFusion.fuse([g_prox, g_eqtl, g_hic])
        decomp = fused.evidence_decomposition()
        self.assertEqual(decomp["GENE_A"], "convergent")
        self.assertEqual(decomp["GENE_B"], "hic_only")
        self.assertEqual(decomp["GENE_C"], "eqtl_only")

        # Verify H-MAGMA fallback tagging on rs1 (inside GENE_A, no loop)
        hic_mods = {e.source_type for e in g_hic.edges if e.snp_id == "rs1"}
        self.assertEqual(hic_mods, {SourceModality.POSITIONAL_FALLBACK})

        # Leave-one-modality-out ablation produces valid subgraphs
        abl = fused.leave_one_modality_out()
        self.assertIn("without_eqtl", abl)
        self.assertIn("without_observed_hic", abl)

    def test_mbat_combo_vs_magma_and_ld_duplicate_classes(self) -> None:
        R = np.array([[1.0, 0.85], [0.85, 1.0]])
        cert = ImportedDatumCertificate.from_array(
            R,
            datum_type=DatumType.LD_MATRIX,
            genome_build=GenomeBuild.GRCH38,
            source_uri="mem://ld",
            n_samples=503,
        )
        # Opposite-effect haplotype masking: beta = [+15, -15]
        z = R @ np.array([15.0, -15.0])
        res = mbat_combo_gene_test("GENE_MASK", "chr1", z, R, ld_certificate=cert, n_ld=503)
        self.assertFalse(res.mbat_combo_p.is_missing)
        self.assertTrue(res.masking_flagged)
        self.assertLess(res.mbat_combo_p.value, 1e-10)
        self.assertGreater(res.masking_delta.unwrap(), 5.0)
        self.assertFalse(res.cert_interval.lower.is_missing)

        # Classic MAGMA baseline
        p_mean, p_top1 = magma_baseline_gene_test(z, R)
        self.assertFalse(p_mean.is_missing)
        self.assertFalse(p_top1.is_missing)

        # Psy03-D LD-duplicate equivalence class audit
        r2_mat = np.array(
            [
                [1.0, 0.92, 0.05],
                [0.92, 1.0, 0.04],
                [0.05, 0.04, 1.0],
            ]
        )
        classes = ld_duplicate_identifiability_audit(
            {"GENE_1": ["rs1"], "GENE_2": ["rs2"], "GENE_3": ["rs3"]},
            snp_r2_matrix=r2_mat,
            snp_order=["rs1", "rs2", "rs3"],
            gene_pvalues={"GENE_1": 1e-8, "GENE_2": 1e-6, "GENE_3": 0.4},
            r2_threshold=0.80,
        )
        self.assertEqual(len(classes), 1)
        self.assertEqual(classes[0].genes, ("GENE_1", "GENE_2"))
        self.assertEqual(classes[0].representative_gene, "GENE_1")


if __name__ == "__main__":
    unittest.main()
