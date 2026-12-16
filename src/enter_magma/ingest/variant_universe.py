"""Stage 0: Canonical VariantKey harmonization and VariantUniverseReport (MAG-201)."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from enter_magma.contracts.schemas import GenomeBuild, VariantKey, VariantUniverseReport
from enter_magma.ingest.gwas import GWASRecord, is_palindromic_pair


def harmonize_variant_universe(
    records: Sequence[GWASRecord],
    *,
    genome_build: GenomeBuild,
    reference_variants: set[str] | None = None,
) -> tuple[tuple[tuple[VariantKey, GWASRecord], ...], VariantUniverseReport]:
    """Deduplicate, check multi-allelic/nonfinite/zero-SE/reference membership (MAG-201)."""
    excluded: dict[str, int] = {}
    seen_pos_alleles: set[str] = set()
    seen_pos: dict[tuple[str, int], set[frozenset[str]]] = {}
    kept: list[tuple[VariantKey, GWASRecord]] = []
    n_dup = 0
    n_ambig = 0
    n_ref_miss = 0
    n_mismatch = 0

    for rec in records:
        chrom = rec.chromosome.removeprefix("chr").removeprefix("CHR")
        ea = rec.effect_allele.upper()
        oa = rec.other_allele.upper()
        key = VariantKey(
            genome_build=genome_build,
            chromosome=chrom,
            position=int(rec.position),
            reference=oa,
            alternate=ea,
        )
        cid = key.canonical_id()
        if cid in seen_pos_alleles:
            n_dup += 1
            excluded["duplicate_variant"] = excluded.get("duplicate_variant", 0) + 1
            continue
        seen_pos_alleles.add(cid)

        pos_key = (chrom, int(rec.position))
        allele_pair = frozenset({ea, oa})
        prev_pairs = seen_pos.setdefault(pos_key, set())
        if prev_pairs and allele_pair not in prev_pairs:
            n_mismatch += 1
            excluded["multi_allelic_or_allele_conflict"] = excluded.get("multi_allelic_or_allele_conflict", 0) + 1
            continue
        prev_pairs.add(allele_pair)

        if not rec.se.is_missing and rec.se.unwrap() <= 0.0:
            excluded["non_positive_se"] = excluded.get("non_positive_se", 0) + 1
            continue
        if rec.z_score.is_missing:
            excluded["missing_or_nonfinite_z"] = excluded.get("missing_or_nonfinite_z", 0) + 1
            continue
        if is_palindromic_pair(ea, oa) and rec.eaf.is_missing:
            n_ambig += 1
            excluded["ambiguous_palindromic"] = excluded.get("ambiguous_palindromic", 0) + 1
            continue
        if reference_variants is not None and rec.snp_id not in reference_variants and cid not in reference_variants:
            n_ref_miss += 1
            excluded["reference_panel_missing"] = excluded.get("reference_panel_missing", 0) + 1
            continue

        kept.append((key, rec))

    report = VariantUniverseReport(
        input_records=len(records),
        unique_variants=len(seen_pos_alleles),
        duplicate_variants=n_dup,
        ambiguous_variants=n_ambig,
        allele_mismatches=n_mismatch,
        reference_missing=n_ref_miss,
        harmonized_variants=len(kept),
        excluded_by_reason=excluded,
    )
    return tuple(kept), report
