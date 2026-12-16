"""Gate D: 6-way leave-one-stage-out ablation harness."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class AblationReport:
    """Structured summary of the 6-way Gate D ablation comparison."""

    mapping_proximity_vs_functional: dict[str, Any]
    gene_magma_vs_mbat_combo: dict[str, Any]
    null_naive_vs_overlap_aware: dict[str, Any]
    pathway_magma_gsea_vs_gsa_mixer: dict[str, Any]
    cellular_single_organ_vs_atlas: dict[str, Any]
    effector_non_loco_vs_loco: dict[str, Any]


def run_six_way_ablation(metrics: Mapping[str, Mapping[str, Any]]) -> AblationReport:
    """Assemble and validate the 6-way Gate D ablation ledger."""
    required = [
        "mapping_proximity_vs_functional",
        "gene_magma_vs_mbat_combo",
        "null_naive_vs_overlap_aware",
        "pathway_magma_gsea_vs_gsa_mixer",
        "cellular_single_organ_vs_atlas",
        "effector_non_loco_vs_loco",
    ]
    missing = [k for k in required if k not in metrics]
    if missing:
        raise ValueError(f"Incomplete Gate D ablation metrics; missing arms: {missing}")
    return AblationReport(
        mapping_proximity_vs_functional=dict(metrics["mapping_proximity_vs_functional"]),
        gene_magma_vs_mbat_combo=dict(metrics["gene_magma_vs_mbat_combo"]),
        null_naive_vs_overlap_aware=dict(metrics["null_naive_vs_overlap_aware"]),
        pathway_magma_gsea_vs_gsa_mixer=dict(metrics["pathway_magma_gsea_vs_gsa_mixer"]),
        cellular_single_organ_vs_atlas=dict(metrics["cellular_single_organ_vs_atlas"]),
        effector_non_loco_vs_loco=dict(metrics["effector_non_loco_vs_loco"]),
    )
