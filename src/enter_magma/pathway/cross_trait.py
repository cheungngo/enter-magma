"""Stage 4: Cross-trait pathway dissection (MAGMA-cofdr and MAGMA-DDx)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy import stats

from enter_magma._compat import MissingReason, PValue, bh_fdr_array


@dataclass(frozen=True)
class CrossTraitPathwayResult:
    """Partitioned shared-pleiotropic (cofdr) or disorder-discriminating (DDx) pathway result."""

    pathway_id: str
    track: str  # "shared_pleiotropic" or "disorder_discriminating"
    n_genes: int
    beta_enrichment: float
    p_value: PValue
    q_value: float


def _competitive_z_enrichment(z_map: Mapping[str, float], members: Sequence[str]) -> tuple[int, float, PValue]:
    genes = [g for g, v in z_map.items() if math.isfinite(float(v))]
    m_set = set(members)
    in_z = np.array([float(z_map[g]) for g in genes if g in m_set], dtype=float)
    out_z = np.array([float(z_map[g]) for g in genes if g not in m_set], dtype=float)
    if in_z.size < 2 or out_z.size < 2:
        return int(in_z.size), float("nan"), PValue.missing(MissingReason.UNDERPOWERED, n_in=int(in_z.size))
    diff = float(np.mean(in_z) - np.mean(out_z))
    s2 = (
        float(np.sum((in_z - np.mean(in_z)) ** 2))
        + float(np.sum((out_z - np.mean(out_z)) ** 2))
    ) / float(in_z.size + out_z.size - 2)
    if s2 <= 1e-15:
        return int(in_z.size), diff, PValue.from_float(1.0 if diff <= 0.0 else 0.0)
    se = math.sqrt(s2 * (1.0 / in_z.size + 1.0 / out_z.size))
    p = float(stats.t.sf(diff / se, df=in_z.size + out_z.size - 2))
    return int(in_z.size), diff, PValue.from_float(p)


def magma_cofdr_partition(
    gene_conjfdr: Mapping[str, float],
    pathways: Mapping[str, Sequence[str]],
) -> tuple[CrossTraitPathwayResult, ...]:
    """MAGMA-cofdr: map conjunctional/conditional FDR scores into shared pleiotropic pathways."""
    z_map: dict[str, float] = {}
    for g, fdr in gene_conjfdr.items():
        if math.isfinite(fdr) and 0.0 < fdr < 1.0:
            z_map[g] = float(stats.norm.isf(fdr))
        elif fdr == 0.0:
            z_map[g] = 8.0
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
        )
        for i, (pid, n_g, beta, pv) in enumerate(raw)
    )


def magma_ddx_dissect(
    gene_ddx_z: Mapping[str, float],
    pathways: Mapping[str, Sequence[str]],
) -> tuple[CrossTraitPathwayResult, ...]:
    """MAGMA-DDx: map case-case differential GWAS Z-scores into disorder-discriminating pathways."""
    abs_z = {g: abs(float(v)) for g, v in gene_ddx_z.items() if math.isfinite(float(v))}
    raw = []
    for pid in sorted(pathways.keys()):
        n_g, beta, pv = _competitive_z_enrichment(abs_z, pathways[pid])
        raw.append((pid, n_g, beta, pv))
    pvals = [r[3].value if not r[3].is_missing else float("nan") for r in raw]
    qvals = bh_fdr_array(pvals)
    return tuple(
        CrossTraitPathwayResult(
            pathway_id=pid,
            track="disorder_discriminating",
            n_genes=n_g,
            beta_enrichment=beta,
            p_value=pv,
            q_value=float(qvals[i]),
        )
        for i, (pid, n_g, beta, pv) in enumerate(raw)
    )
