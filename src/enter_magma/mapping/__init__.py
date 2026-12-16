"""Stage 1: Functional SNP-to-Gene Mapping (Proximity, E-MAGMA, H-MAGMA, Composite Fusion)."""

from enter_magma.mapping.graph import (
    CompositeMapFusion,
    EMagmaMapper,
    GeneCoord,
    HMagmaMapper,
    MapEdge,
    ProximityMapper,
    SNPToGeneGraph,
    SourceModality,
)

__all__ = [
    "SourceModality",
    "GeneCoord",
    "MapEdge",
    "SNPToGeneGraph",
    "ProximityMapper",
    "EMagmaMapper",
    "HMagmaMapper",
    "CompositeMapFusion",
]
