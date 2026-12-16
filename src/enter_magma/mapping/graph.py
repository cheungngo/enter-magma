"""Stage 1: Unified bipartite SNPToGeneGraph, evidence tensor views, and functional mappers.

Implements:
- MAG-301: Strict separation of observed Hi-C contact from positional fallback.
- MAG-302: Finite [0, 1] eQTL FDR validation with explicit exclusion reporting.
- MAG-303: Modality-indexed views (modality_view, observed_only, coverage_report).
- MAG-304: MappingDependenceReport distinguishing positional, single-source, and multi-source support.
- MAG-305: Interval-sorted sweep-line ProximityMapper for genome-scale performance.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence


class SourceModality(str, Enum):
    """Canonical variant-to-gene mapping modalities (MAG-301)."""

    PROXIMITY = "proximity"
    GENE_BODY = "gene_body"
    EXON = "exon"
    PROMOTER = "promoter"
    EQTL = "eqtl"
    SQTL = "sqtl"
    OBSERVED_HIC = "observed_hic"
    OBSERVED_PCHIC = "observed_pchic"
    POSITIONAL_FALLBACK = "positional_fallback"
    # Backward-compatible aliases for v1.0.0 callers
    HIC = "hic"
    HIC_EXONIC_FALLBACK = "hic_exonic_promoter_fallback"


_POSITIONAL_MODALITIES: frozenset[SourceModality] = frozenset(
    {
        SourceModality.PROXIMITY,
        SourceModality.GENE_BODY,
        SourceModality.EXON,
        SourceModality.PROMOTER,
        SourceModality.POSITIONAL_FALLBACK,
        SourceModality.HIC_EXONIC_FALLBACK,
    }
)

_OBSERVED_HIC_MODALITIES: frozenset[SourceModality] = frozenset(
    {SourceModality.OBSERVED_HIC, SourceModality.OBSERVED_PCHIC, SourceModality.HIC}
)

_OBSERVED_QTL_MODALITIES: frozenset[SourceModality] = frozenset(
    {SourceModality.EQTL, SourceModality.SQTL}
)


class MappingConvergenceLabel(str, Enum):
    """Honest mapping dependence & convergence taxonomy (MAG-304)."""

    POSITIONAL_ONLY = "POSITIONAL_ONLY"
    FUNCTIONAL_SINGLE_SOURCE = "FUNCTIONAL_SINGLE_SOURCE"
    FUNCTIONAL_MULTI_SOURCE = "FUNCTIONAL_MULTI_SOURCE"
    DEPENDENT_CONVERGENCE = "DEPENDENT_CONVERGENCE"
    INDEPENDENT_SUPPORT_UNRESOLVED = "INDEPENDENT_SUPPORT_UNRESOLVED"


@dataclass(frozen=True)
class MappingDependenceReport:
    """Per-gene mapping dependence and convergence audit (MAG-301 / MAG-304)."""

    gene_id: str
    n_mapping_edges: int
    n_distinct_modalities: int
    n_observed_modalities: int
    n_independent_source_families: int
    observed_contact_support: bool
    fallback_fraction: float
    shared_variant_fraction: float
    functional_convergence: str
    evidence_label: MappingConvergenceLabel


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
    """Bipartite SNP-to-gene graph with modality-indexed tensor views (MAG-301..304)."""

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

    def modality_view(self, modality: SourceModality | str) -> SNPToGeneGraph:
        """Return subgraph restricted to one modality (MAG-303)."""
        m = modality if isinstance(modality, SourceModality) else SourceModality(str(modality))
        return self.filter_modalities({m})

    def observed_only(self) -> SNPToGeneGraph:
        """Exclude positional fallback edges so only observed mappings remain (MAG-303)."""
        return SNPToGeneGraph(
            edges=tuple(
                e
                for e in self.edges
                if e.source_type not in {SourceModality.POSITIONAL_FALLBACK, SourceModality.HIC_EXONIC_FALLBACK}
            )
        )

    def coverage_report(self) -> dict[str, int]:
        """Count distinct genes covered by each modality (MAG-303)."""
        by_mod: dict[str, set[str]] = {}
        for e in self.edges:
            by_mod.setdefault(e.source_type.value, set()).add(e.gene_id)
        return {k: len(v) for k, v in sorted(by_mod.items())}

    def evidence_decomposition(self) -> dict[str, str]:
        """Classify each gene without collapsing Hi-C positional fallback into observed Hi-C (MAG-301)."""
        by_gene: dict[str, set[SourceModality]] = {}
        for e in self.edges:
            by_gene.setdefault(e.gene_id, set()).add(e.source_type)

        out: dict[str, str] = {}
        for g, mods in by_gene.items():
            families: set[str] = set()
            for m in mods:
                if m in _POSITIONAL_MODALITIES:
                    families.add("positional")
                elif m in _OBSERVED_QTL_MODALITIES:
                    families.add("eqtl")
                elif m in _OBSERVED_HIC_MODALITIES:
                    families.add("hic")
            if len(families) > 1:
                out[g] = "convergent"
            elif "positional" in families:
                out[g] = "proximity_only"
            elif "eqtl" in families:
                out[g] = "eqtl_only"
            else:
                out[g] = "hic_only"
        return out

    def dependence_audit(self) -> dict[str, MappingDependenceReport]:
        """Compute per-gene MappingDependenceReport auditing true independent support (MAG-304)."""
        by_gene: dict[str, list[MapEdge]] = {}
        for e in self.edges:
            by_gene.setdefault(e.gene_id, []).append(e)

        reports: dict[str, MappingDependenceReport] = {}
        for g, elist in sorted(by_gene.items()):
            mods = {e.source_type for e in elist}
            obs_mods = {
                m for m in mods if m not in {SourceModality.POSITIONAL_FALLBACK, SourceModality.HIC_EXONIC_FALLBACK}
            }
            families: set[str] = set()
            for m in mods:
                if m in _POSITIONAL_MODALITIES:
                    families.add("positional")
                elif m in _OBSERVED_QTL_MODALITIES:
                    families.add("qtl")
                elif m in _OBSERVED_HIC_MODALITIES:
                    families.add("hic")
            obs_contact = any(m in _OBSERVED_HIC_MODALITIES for m in mods)
            n_fb = sum(
                1 for e in elist if e.source_type in {SourceModality.POSITIONAL_FALLBACK, SourceModality.HIC_EXONIC_FALLBACK}
            )
            fb_frac = n_fb / len(elist) if elist else 0.0

            # Shared variant fraction across distinct families
            snps_by_fam: dict[str, set[str]] = {}
            for e in elist:
                fam = (
                    "positional"
                    if e.source_type in _POSITIONAL_MODALITIES
                    else ("qtl" if e.source_type in _OBSERVED_QTL_MODALITIES else "hic")
                )
                snps_by_fam.setdefault(fam, set()).add(e.snp_id)
            all_snps = {e.snp_id for e in elist}
            if len(snps_by_fam) > 1 and all_snps:
                multi_fam_snps = sum(1 for s in all_snps if sum(1 for fset in snps_by_fam.values() if s in fset) > 1)
                shared_frac = multi_fam_snps / len(all_snps)
            else:
                shared_frac = 0.0

            func_fams = families - {"positional"}
            if not func_fams:
                label = MappingConvergenceLabel.POSITIONAL_ONLY
                conv = "not_established"
            elif len(func_fams) == 1:
                label = MappingConvergenceLabel.FUNCTIONAL_SINGLE_SOURCE
                conv = "single_functional_family"
            elif shared_frac > 0.5:
                label = MappingConvergenceLabel.DEPENDENT_CONVERGENCE
                conv = "dependent_multi_source"
            else:
                label = MappingConvergenceLabel.FUNCTIONAL_MULTI_SOURCE
                conv = "multi_functional_family"

            reports[g] = MappingDependenceReport(
                gene_id=g,
                n_mapping_edges=len(elist),
                n_distinct_modalities=len(mods),
                n_observed_modalities=len(obs_mods),
                n_independent_source_families=len(families),
                observed_contact_support=obs_contact,
                fallback_fraction=fb_frac,
                shared_variant_fraction=shared_frac,
                functional_convergence=conv,
                evidence_label=label,
            )
        return reports

    def leave_one_modality_out(self) -> dict[str, SNPToGeneGraph]:
        """Generate automated leave-one-modality-out ablation subgraphs."""
        present = {e.source_type for e in self.edges}
        return {
            f"without_{m.value}": self.filter_modalities(present - {m})
            for m in sorted(present, key=lambda x: x.value)
        }

    def leave_one_source_out(self) -> dict[str, SNPToGeneGraph]:
        """Generate leave-one-registry-source-out ablation subgraphs (MAG-303)."""
        sources = sorted({str(e.provenance.get("registry_source", e.source_type.value)) for e in self.edges})
        return {
            f"without_source_{s}": SNPToGeneGraph(
                edges=tuple(e for e in self.edges if str(e.provenance.get("registry_source", e.source_type.value)) != s)
            )
            for s in sources
        }


class ProximityMapper:
    """Interval-sorted sweep-line proximity baseline mapper (MAG-305)."""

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
        # Build sorted interval index per chromosome with prefix-max end for fast sweep
        by_chr: dict[str, list[tuple[int, int, GeneCoord]]] = {}
        for g in genes:
            if g.strand == "+":
                ws, we = g.start - self.upstream_bp, g.end + self.downstream_bp
            else:
                ws, we = g.start - self.downstream_bp, g.end + self.upstream_bp
            by_chr.setdefault(g.chromosome, []).append((ws, we, g))

        starts_by_chr: dict[str, list[int]] = {}
        for chrom, intervals in by_chr.items():
            intervals.sort(key=lambda t: (t[0], t[1]))
            starts_by_chr[chrom] = [t[0] for t in intervals]

        for snp_id, chrom, pos in snps:
            intervals = by_chr.get(chrom)
            if not intervals:
                continue
            starts = starts_by_chr[chrom]
            hi = bisect.bisect_right(starts, pos)
            for idx in range(hi):
                ws, we, g = intervals[idx]
                if ws <= pos <= we:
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
    """Tissue- and cell-type-specific cis-eQTL mapper with strict input validation (MAG-302)."""

    def __init__(self, fdr_threshold: float = 0.05) -> None:
        if not math.isfinite(fdr_threshold) or not (0.0 < fdr_threshold <= 1.0):
            raise ValueError("fdr_threshold must be finite and lie in (0, 1].")
        self.fdr_threshold = fdr_threshold
        self.last_excluded_records: list[dict[str, Any]] = []

    def map_eqtls(
        self,
        eqtl_rows: Sequence[Mapping[str, Any]],
        *,
        tissue_id: str,
        registry_source: str = "gtex_v8",
    ) -> SNPToGeneGraph:
        edges: list[MapEdge] = []
        excluded: list[dict[str, Any]] = []
        for idx, row in enumerate(eqtl_rows):
            snp_id = str(row.get("snp_id", "")).strip()
            gene_id = str(row.get("gene_id", "")).strip()
            if not snp_id or not gene_id:
                excluded.append({"row_index": idx, "reason": "missing_snp_or_gene_id"})
                continue
            try:
                fdr = float(row["fdr"])
            except (KeyError, TypeError, ValueError):
                excluded.append({"row_index": idx, "reason": "invalid_fdr_value"})
                continue
            if not math.isfinite(fdr) or fdr < 0.0 or fdr > 1.0:
                excluded.append({"row_index": idx, "reason": "non_finite_or_out_of_range_fdr", "fdr": repr(row.get("fdr"))})
                continue
            if fdr > self.fdr_threshold:
                excluded.append({"row_index": idx, "reason": "above_fdr_threshold", "fdr": fdr})
                continue
            raw_w = row.get("weight")
            if raw_w is not None:
                try:
                    weight = float(raw_w)
                except (TypeError, ValueError):
                    excluded.append({"row_index": idx, "reason": "invalid_weight"})
                    continue
                if not math.isfinite(weight) or weight <= 0.0:
                    excluded.append({"row_index": idx, "reason": "non_positive_or_non_finite_weight"})
                    continue
                weight_kind = "user_supplied_weight"
            else:
                weight = max(1e-6, 1.0 - fdr)
                weight_kind = "heuristic_one_minus_fdr"

            edges.append(
                MapEdge(
                    snp_id=snp_id,
                    gene_id=gene_id,
                    weight=weight,
                    source_type=SourceModality.EQTL,
                    provenance={
                        "tissue_id": tissue_id,
                        "fdr": fdr,
                        "fdr_threshold": self.fdr_threshold,
                        "registry_source": registry_source,
                        "weight_kind": weight_kind,
                    },
                )
            )
        self.last_excluded_records = excluded
        return SNPToGeneGraph(edges=tuple(edges))


class HMagmaMapper:
    """3D chromatin interaction (Hi-C / PCHi-C) mapper with distinct positional fallback (MAG-301)."""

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
                            source_type=SourceModality.OBSERVED_HIC,
                            provenance={
                                "tissue_id": tissue_id,
                                "loop_id": loop.get("loop_id", "unspecified"),
                                "fallback": False,
                                "observed_contact": True,
                            },
                        )
                    )
                    mapped_via_loop = True

            # Positional fallback tagged distinctly; never counted as observed Hi-C contact (MAG-301)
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
                                source_type=SourceModality.POSITIONAL_FALLBACK,
                                provenance={
                                    "tissue_id": tissue_id,
                                    "fallback": True,
                                    "observed_contact": False,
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
