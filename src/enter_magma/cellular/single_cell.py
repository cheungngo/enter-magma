"""Stage 5: Dual-direction single-cell GWAS mapping (Cepo->MAGMA-GSEA & mBAT-combo->scDRS)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy import stats

from enter_magma._compat import Lifted, MissingReason, PValue


@dataclass(frozen=True)
class AtlasBreadthAudit:
    """Multi-Organ Atlas Guard auditing atlas breadth and specificity contrast."""

    n_organs: int
    n_cell_types: int
    is_multi_organ: bool
    donor_effective_count: Lifted[float]
    warning_flag: bool
    advisory: str


@dataclass(frozen=True)
class CepoGSEAResult:
    """SC-to-GWAS Cepo cell-type specificity MAGMA-GSEA result."""

    cell_type: str
    mode: str
    beta_enrichment: Lifted[float]
    p_value: PValue
    n_genes: int


@dataclass(frozen=True)
class SCDRSResult:
    """GWAS-to-SC per-cell disease score using mBAT-combo top genes and variance-matched controls."""

    cell_scores: np.ndarray
    cell_pvalues: np.ndarray
    group_mc_pvalues: dict[str, PValue]
    n_disease_genes: int
    n_control_sets: int
    atlas_audit: AtlasBreadthAudit


def compute_donor_effective_count(donor_ids: Sequence[str] | None) -> Lifted[float]:
    """Compute Kish effective donor count D_eff = (sum n_d)^2 / sum(n_d^2) (cgr-enter 8.1.0 bridge)."""
    if donor_ids is None or len(donor_ids) == 0:
        return Lifted.missing(MissingReason.NOT_PROVIDED, reason="missing_donor_ids")
    counts: dict[str, int] = {}
    for d in donor_ids:
        counts[str(d)] = counts.get(str(d), 0) + 1
    arr = np.array(list(counts.values()), dtype=float)
    denom = float(np.sum(arr ** 2))
    if denom <= 0.0:
        return Lifted.missing(MissingReason.NON_FINITE)
    return Lifted.observed(float((np.sum(arr) ** 2) / denom))


def audit_multi_organ_atlas(
    organs: Sequence[str],
    cell_types: Sequence[str],
    donor_ids: Sequence[str] | None = None,
) -> AtlasBreadthAudit:
    """Flag single-organ datasets where control-score variance and specificity contrast degrade."""
    n_org = len(set(organs))
    n_ct = len(set(cell_types))
    d_eff = compute_donor_effective_count(donor_ids)
    is_multi = n_org >= 2
    warn = (not is_multi) or (n_ct < 3)
    advisory = (
        "Multi-organ atlas breadth verified."
        if not warn
        else f"Single-organ or narrow atlas detected (n_organs={n_org}, n_cell_types={n_ct}); global specificity claims trigger ENT223."
    )
    return AtlasBreadthAudit(
        n_organs=n_org,
        n_cell_types=n_ct,
        is_multi_organ=is_multi,
        donor_effective_count=d_eff,
        warning_flag=warn,
        advisory=advisory,
    )


def compute_cepo_specificity(
    expr_matrix: np.ndarray,
    gene_ids: Sequence[str],
    cell_types: Sequence[str],
) -> dict[str, dict[str, float]]:
    """Compute Cepo-style differential stability cell-type specificity scores."""
    X = np.asarray(expr_matrix, dtype=float)
    if X.ndim != 2 or X.shape[0] != len(cell_types) or X.shape[1] != len(gene_ids):
        raise ValueError("Shape mismatch in compute_cepo_specificity.")

    ct_arr = np.asarray(cell_types)
    unique_cts = sorted(set(cell_types))
    n_genes = len(gene_ids)

    raw_stab = np.zeros((len(unique_cts), n_genes), dtype=float)
    for i, ct in enumerate(unique_cts):
        sub = X[ct_arr == ct]
        prop_nz = np.mean(sub > 0.0, axis=0)
        mu = np.mean(sub, axis=0)
        sd = np.std(sub, axis=0)
        cv = np.where(mu > 1e-12, sd / mu, 10.0)
        raw_stab[i] = prop_nz / (1.0 + cv)

    mean_across_ct = np.mean(raw_stab, axis=0, keepdims=True)
    spec = raw_stab - mean_across_ct
    return {
        ct: {gene_ids[g]: float(spec[i, g]) for g in range(n_genes)}
        for i, ct in enumerate(unique_cts)
    }


def cepo_magma_gsea(
    gene_z_scores: Mapping[str, float],
    cepo_scores: Mapping[str, Mapping[str, float]],
    *,
    mode: str = "continuous",
    top_fraction: float = 0.10,
) -> tuple[CepoGSEAResult, ...]:
    """SC-to-GWAS: binary or continuous MAGMA-GSEA from Cepo cell-type specificity scores."""
    if mode not in {"binary", "continuous"}:
        raise ValueError(f"mode must be 'binary' or 'continuous', got {mode!r}")

    genes = sorted(g for g, v in gene_z_scores.items() if math.isfinite(float(v)))
    z = np.array([float(gene_z_scores[g]) for g in genes], dtype=float)

    out: list[CepoGSEAResult] = []
    for ct in sorted(cepo_scores.keys()):
        ct_map = cepo_scores[ct]
        shared = [i for i, g in enumerate(genes) if g in ct_map and math.isfinite(float(ct_map[g]))]
        if len(shared) < 5:
            out.append(
                CepoGSEAResult(
                    cell_type=ct,
                    mode=mode,
                    beta_enrichment=Lifted.missing(MissingReason.UNDERPOWERED, n_genes=len(shared)),
                    p_value=PValue.missing(MissingReason.UNDERPOWERED, n_genes=len(shared)),
                    n_genes=len(shared),
                )
            )
            continue

        z_s = z[shared]
        s_vec = np.array([float(ct_map[genes[i]]) for i in shared], dtype=float)
        if mode == "binary":
            cutoff = float(np.quantile(s_vec, 1.0 - top_fraction))
            x = (s_vec >= cutoff).astype(float)
        else:
            x = s_vec

        if np.std(x) <= 1e-12:
            out.append(
                CepoGSEAResult(
                    cell_type=ct,
                    mode=mode,
                    beta_enrichment=Lifted.missing(MissingReason.SINGULAR_MATRIX, cell_type=ct),
                    p_value=PValue.missing(MissingReason.SINGULAR_MATRIX, cell_type=ct),
                    n_genes=len(shared),
                )
            )
            continue

        slope, _intercept, _r, _p_two, std_err = stats.linregress(x, z_s)
        if not math.isfinite(std_err) or std_err <= 1e-15:
            pv = PValue.from_float(1.0 if slope <= 0.0 else 0.0)
        else:
            t_val = slope / std_err
            pv = PValue.from_float(float(stats.t.sf(t_val, df=len(shared) - 2)))
        out.append(
            CepoGSEAResult(
                cell_type=ct,
                mode=mode,
                beta_enrichment=Lifted.observed(float(slope)),
                p_value=pv,
                n_genes=len(shared),
            )
        )
    return tuple(out)


def mbat_scdrs_score(
    expr_matrix: np.ndarray,
    gene_ids: Sequence[str],
    cell_types: Sequence[str],
    organs: Sequence[str],
    mbat_top_gene_weights: Mapping[str, float],
    *,
    donor_ids: Sequence[str] | None = None,
    n_control_sets: int = 100,
    seed: int = 42,
) -> SCDRSResult:
    """GWAS-to-SC: scDRS per-cell disease scoring from mBAT-combo top genes with non-disease matched controls."""
    X = np.asarray(expr_matrix, dtype=float)
    n_cells, n_genes = X.shape
    if n_cells != len(cell_types) or n_genes != len(gene_ids) or n_cells != len(organs):
        raise ValueError("Shape mismatch in mbat_scdrs_score.")

    atlas_audit = audit_multi_organ_atlas(organs, cell_types, donor_ids=donor_ids)
    gene_idx = {g: i for i, g in enumerate(gene_ids)}
    dis_idx = [gene_idx[g] for g in mbat_top_gene_weights if g in gene_idx and math.isfinite(float(mbat_top_gene_weights[g]))]
    if len(dis_idx) == 0:
        return SCDRSResult(
            cell_scores=np.full(n_cells, np.nan),
            cell_pvalues=np.full(n_cells, np.nan),
            group_mc_pvalues={ct: PValue.missing(MissingReason.EMPTY_INTERSECTION) for ct in sorted(set(cell_types))},
            n_disease_genes=0,
            n_control_sets=n_control_sets,
            atlas_audit=atlas_audit,
        )

    w_dis = np.array([float(mbat_top_gene_weights[gene_ids[i]]) for i in dis_idx], dtype=float)
    w_dis = w_dis / max(float(np.sum(np.abs(w_dis))), 1e-12)

    g_mean = np.mean(X, axis=0)
    g_var = np.var(X, axis=0)
    g_sd = np.sqrt(np.maximum(g_var, 1e-12))
    X_std = (X - g_mean) / g_sd

    raw_score = X_std[:, dis_idx] @ w_dis

    # Exclude disease genes from the control pool; match nearest non-disease genes in (mean, var) space
    dis_set = set(dis_idx)
    bg_idx = np.array([i for i in range(n_genes) if i not in dis_set], dtype=int)
    if bg_idx.size == 0:
        bg_idx = np.arange(n_genes, dtype=int)

    # Standardized (mean, log1p(var)) coordinates for matched control-gene neighborhoods
    feat = np.column_stack([g_mean, np.log1p(g_var)])
    f_sd = np.std(feat, axis=0)
    f_sd = np.where(f_sd > 1e-12, f_sd, 1.0)
    feat_s = (feat - np.mean(feat, axis=0)) / f_sd
    k_pool = min(max(5, bg_idx.size // 4), bg_idx.size)

    pools: dict[int, np.ndarray] = {}
    for gi in dis_idx:
        dists = np.linalg.norm(feat_s[bg_idx] - feat_s[gi], axis=1)
        nearest = np.argpartition(dists, k_pool - 1)[:k_pool]
        pools[gi] = bg_idx[nearest]

    rng = np.random.default_rng(seed)
    ctrl_scores = np.empty((n_control_sets, n_cells), dtype=float)
    for c in range(n_control_sets):
        sampled_idx = np.empty(len(dis_idx), dtype=int)
        for pos, gi in enumerate(dis_idx):
            pool = pools[gi]
            sampled_idx[pos] = int(pool[rng.integers(0, pool.size)])
        ctrl_scores[c] = X_std[:, sampled_idx] @ w_dis

    ctrl_mu = np.mean(ctrl_scores, axis=0)
    ctrl_sd = np.std(ctrl_scores, axis=0)
    ctrl_sd = np.where(ctrl_sd > 1e-12, ctrl_sd, 1.0)
    norm_scores = (raw_score - ctrl_mu) / ctrl_sd
    norm_ctrl = (ctrl_scores - ctrl_mu) / ctrl_sd

    cell_p = (1.0 + np.sum(norm_ctrl >= norm_scores[None, :], axis=0)) / float(n_control_sets + 1)

    ct_arr = np.asarray(cell_types)
    group_p: dict[str, PValue] = {}
    for ct in sorted(set(cell_types)):
        m = ct_arr == ct
        obs_g = float(np.mean(norm_scores[m]))
        ctrl_g = np.mean(norm_ctrl[:, m], axis=1)
        p_g = float((1 + int(np.sum(ctrl_g >= obs_g))) / (n_control_sets + 1))
        group_p[ct] = PValue.from_float(p_g)

    return SCDRSResult(
        cell_scores=norm_scores,
        cell_pvalues=cell_p,
        group_mc_pvalues=group_p,
        n_disease_genes=len(dis_idx),
        n_control_sets=n_control_sets,
        atlas_audit=atlas_audit,
    )
