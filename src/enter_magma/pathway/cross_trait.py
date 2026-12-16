"""Stage 4: Cross-trait pathway dissection with explicit score semantics (MAG-607)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Sequence

import numpy as np
from scipy import stats

from enter_magma._compat import MissingReason, PValue, bh_fdr_array


class CrossTraitInputType(str, Enum):
    """Explicit semantic type of cross-trait gene inputs (MAG-607)."""

    RAW_P_VALUE = "RAW_P_VALUE"
    ADJUSTED_P_VALUE = "ADJUSTED_P_VALUE"
    CONDITIONAL_FDR = "CONDITIONAL_FDR"
    CONJUNCTIONAL_FDR = "CONJUNCTIONAL_FDR"
    DIRECTIONAL_Z = "DIRECTIONAL_Z"
    ABSOLUTE_Z = "ABSOLUTE_Z"
    GENE_ASSOCIATION_SCORE = "GENE_ASSOCIATION_SCORE"


@dataclass(frozen=True)
class CrossTraitPathwayResult:
    """Partitioned shared-pleiotropic (cofdr) or disorder-discriminating (DDx) pathway result."""

    pathway_id: str
    track: str
    n_genes: int
    beta_enrichment: float
    p_value: PValue
    q_value: float
    input_type: CrossTraitInputType = CrossTraitInputType.CONJUNCTIONAL_FDR
    inference_mode: str = "score_based_enrichment"
    n_censored_zeros: int = 0


def _competitive_z_enrichment(z_map: Mapping[str, float], members: Sequence[str]) -> tuple[int, float, PValue]:
    genes = [g for g, v in z_map.items() if math.isfinite(float(v))]
    m_set = set(members)
    in_z = np.array([float(z_map[g]) for g in genes if g in m_set], dtype=float)
    out_z = np.array([float(z_map[g]) for g in genes if g not in m_set], dtype=float)
    if in_z.size < 2 or out_z.size < 2:
        return int(in_z.size), float("nan"), PValue.missing(MissingReason.UNDERPOWERED, sample_count=int(in_z.size))
    diff = float(np.mean(in_z) - np.mean(out_z))
    s2 = (
        float(np.sum((in_z - np.mean(in_z)) ** 2))
        + float(np.sum((out_z - np.mean(out_z)) ** 2))
    ) / float(in_z.size + out_z.size - 2)
    if s2 <= 1e-15 or not math.isfinite(s2):
        return int(in_z.size), diff, PValue.missing(MissingReason.UNIDENTIFIABLE_VARIANCE, detail="zero_pooled_variance")
    se = math.sqrt(s2 * (1.0 / in_z.size + 1.0 / out_z.size))
    log_p = float(stats.t.logsf(diff / se, df=in_z.size + out_z.size - 2))
    return int(in_z.size), diff, PValue.from_log_p(log_p)


def magma_cofdr_partition(
    gene_conjfdr: Mapping[str, float],
    pathways: Mapping[str, Sequence[str]],
    *,
    input_type: CrossTraitInputType = CrossTraitInputType.CONJUNCTIONAL_FDR,
    zero_policy: str = "censor_missing",
    min_precision: float = 1e-15,
) -> tuple[CrossTraitPathwayResult, ...]:
    """Map conjunctional/conditional FDR scores into shared pleiotropic pathways without fabricated Z=8.0 (MAG-607)."""
    if zero_policy not in {"censor_missing", "floor_precision"}:
        raise ValueError(f"zero_policy must be 'censor_missing' or 'floor_precision', got {zero_policy!r}")

    z_map: dict[str, float] = {}
    n_censored = 0
    for g, fdr in gene_conjfdr.items():
        if not math.isfinite(fdr) or fdr < 0.0 or fdr > 1.0:
            continue
        if fdr == 0.0:
            n_censored += 1
            if zero_policy == "floor_precision":
                z_map[g] = float(stats.norm.isf(max(min_precision, 1e-300)))
            continue
        if fdr == 1.0:
            # Valid upper-bound FDR = 1.0 mapped to neutral score rather than silently dropped
            z_map[g] = float(stats.norm.isf(1.0 - 1e-12))
            continue
        z_map[g] = float(stats.norm.isf(fdr))

    raw = []
    for pid in sorted(pathways.keys()):
        n_g, beta, pv = _competitive_z_enrichment(z_map, pathways[pid])
        raw.append((pid, n_g, beta, pv))
    pvals = [r[3].value if not r[3].is_missing else float("nan") for r in raw]
    qvals = bh_fdr_array(pvals)
    return tuple(
        CrossTraitPathwayResult(
            pathway_id=pid,
            track="shared_pleiotropic",
            n_genes=n_g,
            beta_enrichment=beta,
            p_value=pv,
            q_value=float(qvals[i]),
            input_type=input_type,
            inference_mode="score_based_enrichment",
            n_censored_zeros=n_censored,
        )
        for i, (pid, n_g, beta, pv) in enumerate(raw)
    )


def magma_ddx_dissect(
    gene_ddx_z: Mapping[str, float],
    pathways: Mapping[str, Sequence[str]],
    *,
    preserve_direction: bool = False,
) -> tuple[CrossTraitPathwayResult, ...]:
    """Map case-case differential GWAS Z-scores into disorder-discriminating pathways."""
    z_map = {
        g: (float(v) if preserve_direction else abs(float(v)))
        for g, v in gene_ddx_z.items()
        if math.isfinite(float(v))
    }
    raw = []
    for pid in sorted(pathways.keys()):
        n_g, beta, pv = _competitive_z_enrichment(z_map, pathways[pid])
        raw.append((pid, n_g, beta, pv))
    pvals = [r[3].value if not r[3].is_missing else float("nan") for r in raw]
    qvals = bh_fdr_array(pvals)
    in_type = CrossTraitInputType.DIRECTIONAL_Z if preserve_direction else CrossTraitInputType.ABSOLUTE_Z
    return tuple(
        CrossTraitPathwayResult(
            pathway_id=pid,
            track="disorder_discriminating",
            n_genes=n_g,
            beta_enrichment=beta,
            p_value=pv,
            q_value=float(qvals[i]),
            input_type=in_type,
            inference_mode="score_based_enrichment",
        )
        for i, (pid, n_g, beta, pv) in enumerate(raw)
    )
