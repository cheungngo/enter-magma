"""Stage 1: Unified bipartite SNPToGeneGraph and pluggable functional mappers.

Supports:
1. ProximityMapper (configurable upstream/downstream windows).
2. EMagmaMapper (tissue/cell-type cis-eQTL provenance + FDR threshold).
3. HMagmaMapper (3D Hi-C / PCHi-C loops with explicit exonic/promoter fallback tagging).
4. CompositeMapFusion (per-gene evidence decomposition + leave-one-modality-out ablations).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence


class SourceModality(str, Enum):
    PROXIMITY = "proximity"
    EQTL = "eqtl"
    HIC = "hic"
    HIC_EXONIC_FALLBACK = "hic_exonic_promoter_fallback"


@dataclass(frozen=True)
class GeneCoord:
    """Canonical gene coordinate record."""

    gene_id: str
    chromosome: str
    start: int
    end: int
    strand: str = "+"

    @property
    def tss(self) -> int:
        return self.start if self.strand == "+" else self.end


@dataclass(frozen=True)
class MapEdge:
    """Directed weighted edge in the bipartite SNPToGeneGraph."""

    snp_id: str
    gene_id: str
    weight: float
    source_type: SourceModality
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SNPToGeneGraph:
    """Bipartite SNP-to-gene graph (S, G, E, w, source_type)."""

    edges: tuple[MapEdge, ...]

    def snps_for_gene(self, gene_id: str) -> tuple[str, ...]:
        seen: list[str] = []
        s_set: set[str] = set()
        for e in self.edges:
            if e.gene_id == gene_id and e.snp_id not in s_set:
                seen.append(e.snp_id)
                s_set.add(e.snp_id)
        return tuple(seen)

    def genes(self) -> tuple[str, ...]:
        return tuple(sorted({e.gene_id for e in self.edges}))

    def snps(self) -> tuple[str, ...]:
        return tuple(sorted({e.snp_id for e in self.edges}))

    def filter_modalities(self, allowed: set[SourceModality]) -> SNPToGeneGraph:
        return SNPToGeneGraph(edges=tuple(e for e in self.edges if e.source_type in allowed))

    def evidence_decomposition(self) -> dict[str, str]:
        """Classify each gene into proximity_only, eqtl_only, hic_only, or convergent."""
        by_gene: dict[str, set[SourceModality]] = {}
        for e in self.edges:
            by_gene.setdefault(e.gene_id, set()).add(e.source_type)

        out: dict[str, str] = {}
        for g, mods in by_gene.items():
            # Collapse HIC fallback into HIC family while preserving provenance on edges
            families: set[str] = set()
            for m in mods:
                if m == SourceModality.PROXIMITY:
                    families.add("proximity")
                elif m == SourceModality.EQTL:
                    families.add("eqtl")
                else:
                    families.add("hic")
            if len(families) > 1:
                out[g] = "convergent"
            elif "proximity" in families:
                out[g] = "proximity_only"
            elif "eqtl" in families:
                out[g] = "eqtl_only"
            else:
                out[g] = "hic_only"
        return out

    def leave_one_modality_out(self) -> dict[str, SNPToGeneGraph]:
        """Generate automated leave-one-modality-out ablation subgraphs."""
        present = {e.source_type for e in self.edges}
        return {
            f"without_{m.value}": self.filter_modalities(present - {m})
            for m in sorted(present, key=lambda x: x.value)
        }


class ProximityMapper:
    """Configurable TSS / gene-body proximity baseline mapper."""

    def __init__(self, upstream_bp: int = 35_000, downstream_bp: int = 10_000) -> None:
        if upstream_bp < 0 or downstream_bp < 0:
            raise ValueError("Proximity windows must be non-negative.")
        self.upstream_bp = upstream_bp
        self.downstream_bp = downstream_bp

    def map_snps(
        self,
        snps: Sequence[tuple[str, str, int]],
        genes: Sequence[GeneCoord],
    ) -> SNPToGeneGraph:
        edges: list[MapEdge] = []
        by_chr: dict[str, list[GeneCoord]] = {}
        for g in genes:
            by_chr.setdefault(g.chromosome, []).append(g)

        for snp_id, chrom, pos in snps:
            for g in by_chr.get(chrom, ()):
                if g.strand == "+":
                    win_start = g.start - self.upstream_bp
                    win_end = g.end + self.downstream_bp
                else:
                    win_start = g.start - self.downstream_bp
                    win_end = g.end + self.upstream_bp
                if win_start <= pos <= win_end:
                    edges.append(
                        MapEdge(
                            snp_id=snp_id,
                            gene_id=g.gene_id,
                            weight=1.0,
                            source_type=SourceModality.PROXIMITY,
                            provenance={
                                "upstream_bp": self.upstream_bp,
                                "downstream_bp": self.downstream_bp,
                            },
                        )
                    )
        return SNPToGeneGraph(edges=tuple(edges))


class EMagmaMapper:
    """Tissue- and cell-type-specific cis-eQTL mapper (GTEx v8 / Bryois 2022)."""

    def __init__(self, fdr_threshold: float = 0.05) -> None:
        if not (0.0 < fdr_threshold <= 1.0):
            raise ValueError("fdr_threshold must lie in (0, 1].")
        self.fdr_threshold = fdr_threshold

    def map_eqtls(
        self,
        eqtl_rows: Sequence[Mapping[str, Any]],
        *,
        tissue_id: str,
        registry_source: str = "gtex_v8",
    ) -> SNPToGeneGraph:
        edges: list[MapEdge] = []
        for row in eqtl_rows:
            fdr = float(row["fdr"])
            if fdr > self.fdr_threshold:
                continue
            weight = float(row.get("weight", max(1e-6, 1.0 - fdr)))
            edges.append(
                MapEdge(
                    snp_id=str(row["snp_id"]),
                    gene_id=str(row["gene_id"]),
                    weight=weight,
                    source_type=SourceModality.EQTL,
                    provenance={
                        "tissue_id": tissue_id,
                        "fdr": fdr,
                        "fdr_threshold": self.fdr_threshold,
                        "registry_source": registry_source,
                    },
                )
            )
        return SNPToGeneGraph(edges=tuple(edges))


class HMagmaMapper:
    """3D chromatin interaction (Hi-C / PCHi-C) mapper with explicit exonic/promoter fallback."""

    def __init__(self, promoter_window_bp: int = 2_000) -> None:
        self.promoter_window_bp = promoter_window_bp

    def map_hic(
        self,
        snps: Sequence[tuple[str, str, int]],
        genes: Sequence[GeneCoord],
        hic_loops: Sequence[Mapping[str, Any]],
        *,
        tissue_id: str = "adult_brain",
    ) -> SNPToGeneGraph:
        edges: list[MapEdge] = []
        by_chr_loops: dict[str, list[Mapping[str, Any]]] = {}
        for loop in hic_loops:
            by_chr_loops.setdefault(str(loop["chromosome"]), []).append(loop)

        by_chr_genes: dict[str, list[GeneCoord]] = {}
        for g in genes:
            by_chr_genes.setdefault(g.chromosome, []).append(g)

        for snp_id, chrom, pos in snps:
            mapped_via_loop = False
            for loop in by_chr_loops.get(chrom, ()):
                if int(loop["anchor_start"]) <= pos <= int(loop["anchor_end"]):
                    edges.append(
                        MapEdge(
                            snp_id=snp_id,
                            gene_id=str(loop["target_gene_id"]),
                            weight=float(loop.get("interaction_score", 1.0)),
                            source_type=SourceModality.HIC,
                            provenance={
                                "tissue_id": tissue_id,
                                "loop_id": loop.get("loop_id", "unspecified"),
                                "fallback": False,
                            },
                        )
                    )
                    mapped_via_loop = True

            # Explicit exonic/promoter fallback tagged distinctly (never silently merged)
            if not mapped_via_loop:
                for g in by_chr_genes.get(chrom, ()):
                    in_body = g.start <= pos <= g.end
                    in_promoter = abs(pos - g.tss) <= self.promoter_window_bp
                    if in_body or in_promoter:
                        edges.append(
                            MapEdge(
                                snp_id=snp_id,
                                gene_id=g.gene_id,
                                weight=1.0,
                                source_type=SourceModality.HIC_EXONIC_FALLBACK,
                                provenance={
                                    "tissue_id": tissue_id,
                                    "fallback": True,
                                    "region": "gene_body" if in_body else "promoter",
                                },
                            )
                        )
        return SNPToGeneGraph(edges=tuple(edges))


class CompositeMapFusion:
    """Fuses multiple SNPToGeneGraph modalities while preserving full provenance."""

    @staticmethod
    def fuse(graphs: Sequence[SNPToGeneGraph]) -> SNPToGeneGraph:
        all_edges: list[MapEdge] = []
        for g in graphs:
            all_edges.extend(g.edges)
        return SNPToGeneGraph(edges=tuple(all_edges))
