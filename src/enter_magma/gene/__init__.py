"""Stage 2: Masking-Aware Gene-Level Association (mBAT-combo, MAGMA baseline, LD-duplicate audit)."""

from enter_magma.gene.engine import (
    compute_masking_delta,
    ld_duplicate_identifiability_audit,
    magma_baseline_gene_test,
    mbat_combo_gene_test,
    weighted_chi2_sf,
)

__all__ = [
    "weighted_chi2_sf",
    "mbat_combo_gene_test",
    "magma_baseline_gene_test",
    "compute_masking_delta",
    "ld_duplicate_identifiability_audit",
]
