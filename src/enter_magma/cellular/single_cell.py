"""Stage 5: Dual-direction single-cell GWAS mapping with donor-aware inference (MAG-701..704).

Upgrades over v1.0.0:
- MAG-701: Never reuse target disease genes as negative controls when the
  control pool is empty; return ``MissingReason.NO_ELIGIBLE_CONTROLS`` and emit
  ``ControlPoolDiagnostics``.
- MAG-702: Zero-variance / zero-SE cases return ``MissingReason.UNIDENTIFIABLE_VARIANCE``
  rather than fabricating p = 0.0 or p = 1.0.
- MAG-703: ``donor_aware_cellular_test`` implements donor-balanced summaries,
  donor-level inference, and leave-one-donor-out stability.
- MAG-704: Separates atlas breadth from biological donor independence and
  independent cohort replication.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy import stats

from enter_magma._compat import Lifted, MissingReason, PValue


@dataclass(frozen=True)
class AtlasBreadthAudit:
    """Separates atlas breadth from donor independence and cohort replication (MAG-704)."""

    n_organs: int
    n_cell_types: int
    is_multi_organ: bool
    donor_effective_count: Lifted[float]
    warning_flag: bool
    advisory: str
    n_unique_donors: int = 0
    n_independent_cohorts: int = 1
    external_replication_status: str = "NOT_RUN"


@dataclass(frozen=True)
class ControlPoolDiagnostics:
    """Matched-control pool integrity audit for scDRS (MAG-701)."""

    unique_control_genes: int
    target_control_overlap: int
    control_reuse_fraction: float
    mean_match_error: Lifted[float]
    variance_match_error: Lifted[float]
    n_distinct_control_sets: int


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
    """GWAS-to-SC per-cell disease score using mBAT-combo top genes and matched controls."""

    cell_scores: np.ndarray
    cell_pvalues: np.ndarray
    group_mc_pvalues: dict[str, PValue]
    n_disease_genes: int
    n_control_sets: int
    atlas_audit: AtlasBreadthAudit
    control_diagnostics: ControlPoolDiagnostics | None = None


@dataclass(frozen=True)
class DonorCellularResult:
    """Donor-level biological replication test for a single cell type (MAG-703)."""

    cell_type: str
    n_cells: int
    n_unique_donors: int
    donor_effective_count: Lifted[float]
    donor_mean_score: Lifted[float]
    donor_se: Lifted[float]
    donor_p_value: PValue
    lodo_max_mean_shift: Lifted[float]
    replication_status: str


def compute_donor_effective_count(donor_ids: Sequence[str] | None) -> Lifted[float]:
    """Compute Kish effective donor count D_eff = (sum n_d)^2 / sum(n_d^2)."""
    if donor_ids is None or len(donor_ids) == 0:
        return Lifted.missing(MissingReason.NOT_PROVIDED, detail="missing_donor_ids")
    counts: dict[str, int] = {}
    for d in donor_ids:
        counts[str(d)] = counts.get(str(d), 0) + 1
    arr = np.array(list(counts.values()), dtype=float)
    denom = float(np.sum(arr ** 2))
    if denom <= 0.0:
        return Lifted.missing(MissingReason.NON_FINITE, detail="zero_donor_denominator")
    return Lifted.observed(float((np.sum(arr) ** 2) / denom))


def audit_multi_organ_atlas(
    organs: Sequence[str],
    cell_types: Sequence[str],
    donor_ids: Sequence[str] | None = None,
    *,
    cohort_ids: Sequence[str] | None = None,
) -> AtlasBreadthAudit:
    """Audit atlas breadth separately from donor count and independent cohort count (MAG-704)."""
    n_org = len(set(organs))
    n_ct = len(set(cell_types))
    n_don = len(set(str(d) for d in donor_ids)) if donor_ids is not None else 0
    n_coh = len(set(str(c) for c in cohort_ids)) if cohort_ids is not None else 1
    d_eff = compute_donor_effective_count(donor_ids)
    is_multi = n_org >= 2
    warn = (not is_multi) or (n_ct < 3)
    advisory = (
        f"Multi-organ atlas breadth verified (organs={n_org}, donors={n_don}, cohorts={n_coh})."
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
        n_unique_donors=n_don,
        n_independent_cohorts=n_coh,
        external_replication_status="NOT_RUN" if n_coh < 2 else "MULTI_COHORT_PRESENT",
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
    """SC-to-GWAS: binary or continuous MAGMA-GSEA refusing zero-SE significance (MAG-702)."""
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
                    beta_enrichment=Lifted.missing(MissingReason.UNDERPOWERED, sample_count=len(shared)),
                    p_value=PValue.missing(MissingReason.UNDERPOWERED, sample_count=len(shared)),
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

        if np.std(x) <= 1e-12 or np.std(z_s) <= 1e-12:
            out.append(
                CepoGSEAResult(
                    cell_type=ct,
                    mode=mode,
                    beta_enrichment=Lifted.missing(MissingReason.UNIDENTIFIABLE_VARIANCE, detail="constant_predictor_or_response"),
                    p_value=PValue.missing(MissingReason.UNIDENTIFIABLE_VARIANCE, detail="constant_predictor_or_response"),
                    n_genes=len(shared),
                )
            )
            continue

        slope, _intercept, _r, _p_two, std_err = stats.linregress(x, z_s)
        # MAG-702: Undefined/zero uncertainty MUST NOT produce p = 0.0 or p = 1.0
        if not math.isfinite(std_err) or std_err <= 1e-15:
            out.append(
                CepoGSEAResult(
                    cell_type=ct,
                    mode=mode,
                    beta_enrichment=Lifted.observed(float(slope)),
                    p_value=PValue.missing(MissingReason.UNIDENTIFIABLE_VARIANCE, detail="zero_regression_se"),
                    n_genes=len(shared),
                )
            )
            continue

        t_val = slope / std_err
        pv = PValue.from_log_p(float(stats.t.logsf(t_val, df=len(shared) - 2)))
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
    """GWAS-to-SC: scDRS scorer enforcing strict target/control separation (MAG-701, MAG-702)."""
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

    # MAG-701: Never reuse target genes as controls when non-disease pool is empty!
    dis_set = set(dis_idx)
    bg_idx = np.array([i for i in range(n_genes) if i not in dis_set], dtype=int)
    if bg_idx.size == 0:
        diag = ControlPoolDiagnostics(
            unique_control_genes=0,
            target_control_overlap=0,
            control_reuse_fraction=0.0,
            mean_match_error=Lifted.missing(MissingReason.NO_ELIGIBLE_CONTROLS),
            variance_match_error=Lifted.missing(MissingReason.NO_ELIGIBLE_CONTROLS),
            n_distinct_control_sets=0,
        )
        return SCDRSResult(
            cell_scores=np.full(n_cells, np.nan),
            cell_pvalues=np.full(n_cells, np.nan),
            group_mc_pvalues={
                ct: PValue.missing(MissingReason.NO_ELIGIBLE_CONTROLS, detail="empty_non_disease_control_pool")
                for ct in sorted(set(cell_types))
            },
            n_disease_genes=len(dis_idx),
            n_control_sets=n_control_sets,
            atlas_audit=atlas_audit,
            control_diagnostics=diag,
        )

    w_dis = np.array([float(mbat_top_gene_weights[gene_ids[i]]) for i in dis_idx], dtype=float)
    w_dis = w_dis / max(float(np.sum(np.abs(w_dis))), 1e-12)

    g_mean = np.mean(X, axis=0)
    g_var = np.var(X, axis=0)
    g_sd = np.sqrt(np.maximum(g_var, 1e-12))
    X_std = (X - g_mean) / g_sd

    raw_score = X_std[:, dis_idx] @ w_dis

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
    used_ctrl_genes: set[int] = set()
    distinct_sets: set[tuple[int, ...]] = set()
    mean_errs: list[float] = []
    var_errs: list[float] = []

    for c in range(n_control_sets):
        sampled_idx = np.empty(len(dis_idx), dtype=int)
        for pos, gi in enumerate(dis_idx):
            pool = pools[gi]
            chosen = int(pool[rng.integers(0, pool.size)])
            sampled_idx[pos] = chosen
            used_ctrl_genes.add(chosen)
        distinct_sets.add(tuple(int(x) for x in sampled_idx))
        mean_errs.append(float(np.mean(np.abs(g_mean[sampled_idx] - g_mean[dis_idx]))))
        var_errs.append(float(np.mean(np.abs(g_var[sampled_idx] - g_var[dis_idx]))))
        ctrl_scores[c] = X_std[:, sampled_idx] @ w_dis

    ctrl_mu = np.mean(ctrl_scores, axis=0)
    ctrl_sd = np.std(ctrl_scores, axis=0)
    valid_cells = ctrl_sd > 1e-12
    norm_scores = np.full(n_cells, np.nan, dtype=float)
    norm_ctrl = np.full((n_control_sets, n_cells), np.nan, dtype=float)
    norm_scores[valid_cells] = (raw_score[valid_cells] - ctrl_mu[valid_cells]) / ctrl_sd[valid_cells]
    norm_ctrl[:, valid_cells] = (ctrl_scores[:, valid_cells] - ctrl_mu[valid_cells]) / ctrl_sd[valid_cells]

    cell_p = np.full(n_cells, np.nan, dtype=float)
    if np.any(valid_cells):
        cell_p[valid_cells] = (1.0 + np.sum(norm_ctrl[:, valid_cells] >= norm_scores[None, valid_cells], axis=0)) / float(
            n_control_sets + 1
        )

    ct_arr = np.asarray(cell_types)
    group_p: dict[str, PValue] = {}
    for ct in sorted(set(cell_types)):
        m = (ct_arr == ct) & valid_cells
        if not np.any(m):
            group_p[ct] = PValue.missing(MissingReason.UNIDENTIFIABLE_VARIANCE, detail="zero_control_sd_in_cell_type")
            continue
        obs_g = float(np.mean(norm_scores[m]))
        ctrl_g = np.mean(norm_ctrl[:, m], axis=1)
        p_g = float((1 + int(np.sum(ctrl_g >= obs_g))) / (n_control_sets + 1))
        group_p[ct] = PValue.from_float(p_g)

    total_draws = n_control_sets * len(dis_idx)
    reuse_frac = 1.0 - (len(used_ctrl_genes) / float(max(total_draws, 1)))
    ctrl_diag = ControlPoolDiagnostics(
        unique_control_genes=len(used_ctrl_genes),
        target_control_overlap=len(used_ctrl_genes & dis_set),
        control_reuse_fraction=max(0.0, reuse_frac),
        mean_match_error=Lifted.observed(float(np.mean(mean_errs))),
        variance_match_error=Lifted.observed(float(np.mean(var_errs))),
        n_distinct_control_sets=len(distinct_sets),
    )

    return SCDRSResult(
        cell_scores=norm_scores,
        cell_pvalues=cell_p,
        group_mc_pvalues=group_p,
        n_disease_genes=len(dis_idx),
        n_control_sets=n_control_sets,
        atlas_audit=atlas_audit,
        control_diagnostics=ctrl_diag,
    )


def donor_aware_cellular_test(
    cell_scores: Sequence[float] | np.ndarray,
    donor_ids: Sequence[str],
    cell_types: Sequence[str],
    *,
    min_donors: int = 3,
) -> tuple[DonorCellularResult, ...]:
    """Donor-balanced biological replication test with leave-one-donor-out diagnostics (MAG-703).

    Enforces ``n_cells != n_donors``: duplicating cells from the same donor does
    not inflate biological degrees of freedom.
    """
    scores = np.asarray(cell_scores, dtype=float).ravel()
    if scores.size != len(donor_ids) or scores.size != len(cell_types):
        raise ValueError("cell_scores, donor_ids, and cell_types must have equal length.")

    ct_arr = np.asarray(cell_types)
    don_arr = np.asarray([str(d) for d in donor_ids])
    out: list[DonorCellularResult] = []

    for ct in sorted(set(cell_types)):
        m = (ct_arr == ct) & np.isfinite(scores)
        n_cells = int(np.sum(m))
        sub_donors = don_arr[m]
        sub_scores = scores[m]
        unique_donors = sorted(set(sub_donors.tolist()))
        n_don = len(unique_donors)
        d_eff = compute_donor_effective_count(sub_donors.tolist()) if n_cells > 0 else Lifted.missing(MissingReason.EMPTY_INTERSECTION)

        if n_don < min_donors:
            out.append(
                DonorCellularResult(
                    cell_type=ct,
                    n_cells=n_cells,
                    n_unique_donors=n_don,
                    donor_effective_count=d_eff,
                    donor_mean_score=Lifted.missing(MissingReason.INSUFFICIENT_DONORS, sample_count=n_don, required_count=min_donors),
                    donor_se=Lifted.missing(MissingReason.INSUFFICIENT_DONORS, sample_count=n_don, required_count=min_donors),
                    donor_p_value=PValue.missing(MissingReason.INSUFFICIENT_DONORS, sample_count=n_don, required_count=min_donors),
                    lodo_max_mean_shift=Lifted.missing(MissingReason.INSUFFICIENT_DONORS),
                    replication_status="INSUFFICIENT_DONORS",
                )
            )
            continue

        donor_means = np.array([float(np.mean(sub_scores[sub_donors == d])) for d in unique_donors], dtype=float)
        grand_mean = float(np.mean(donor_means))
        sd = float(np.std(donor_means, ddof=1))
        if sd <= 1e-15 or not math.isfinite(sd):
            out.append(
                DonorCellularResult(
                    cell_type=ct,
                    n_cells=n_cells,
                    n_unique_donors=n_don,
                    donor_effective_count=d_eff,
                    donor_mean_score=Lifted.observed(grand_mean),
                    donor_se=Lifted.missing(MissingReason.UNIDENTIFIABLE_VARIANCE, detail="zero_between_donor_sd"),
                    donor_p_value=PValue.missing(MissingReason.UNIDENTIFIABLE_VARIANCE, detail="zero_between_donor_sd"),
                    lodo_max_mean_shift=Lifted.observed(0.0),
                    replication_status="UNIDENTIFIABLE_DONOR_VARIANCE",
                )
            )
            continue

        se = sd / math.sqrt(float(n_don))
        t_stat = grand_mean / se
        pv = PValue.from_log_p(float(stats.t.logsf(t_stat, df=n_don - 1)))
        lodo_shifts = [abs(float(np.mean(np.delete(donor_means, i))) - grand_mean) for i in range(n_don)]
        out.append(
            DonorCellularResult(
                cell_type=ct,
                n_cells=n_cells,
                n_unique_donors=n_don,
                donor_effective_count=d_eff,
                donor_mean_score=Lifted.observed(grand_mean),
                donor_se=Lifted.observed(se),
                donor_p_value=pv,
                lodo_max_mean_shift=Lifted.observed(max(lodo_shifts)),
                replication_status="DONOR_LEVEL_EVALUATED",
            )
        )
    return tuple(out)
