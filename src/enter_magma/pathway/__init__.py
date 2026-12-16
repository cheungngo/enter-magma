"""Stage 4: Next-Generation Gene-Set, Fold-Enrichment, Overlap-Aware Null, and Cross-Trait Dissection."""

from enter_magma.pathway.cross_trait import (
    CrossTraitPathwayResult,
    magma_cofdr_partition,
    magma_ddx_dissect,
)
from enter_magma.pathway.gsa_mixer import (
    GSAMiXeRResult,
    fit_gsa_mixer_univariate,
)
from enter_magma.pathway.overlap_null import (
    min_coordinate_sweeps,
    overlap_aware_pathway_test,
)

__all__ = [
    "GSAMiXeRResult",
    "fit_gsa_mixer_univariate",
    "min_coordinate_sweeps",
    "overlap_aware_pathway_test",
    "CrossTraitPathwayResult",
    "magma_cofdr_partition",
    "magma_ddx_dissect",
]
