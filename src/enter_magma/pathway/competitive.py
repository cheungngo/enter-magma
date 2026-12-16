"""Stage 4: Genuine LD-aware GLS competitive gene-set analysis (MAG-601)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy import linalg, stats

from enter_magma._compat import Lifted, MissingReason, PValue, bh_fdr_array


@dataclass(frozen=True)
class GLSCompetitiveResult:
    """Output of LD-aware GLS competitive pathway regression (MAG-601)."""

    pathway_id: str
    effect_estimate: Lifted[float]
    effect_standard_error: Lifted[float]
    gene_covariance_origin: str
    design_rank: int
    covariates: tuple[str, ...]
    n_eligible_genes: int
    n_background_genes: int
    condition_number: Lifted[float]
    p_value: PValue
    adjusted_q: Lifted[float]


def gls_competitive_pathway_test(
    gene_ids: Sequence[str],
    gene_z_scores: Sequence[float] | np.ndarray,
    pathways: Mapping[str, Sequence[str]],
    *,
    gene_covariance: np.ndarray | None = None,
    covariates: Mapping[str, Sequence[float] | np.ndarray] | None = None,
    covariance_origin: str = "identity_no_ld_supplied",
) -> tuple[GLSCompetitiveResult, ...]:
    """Fit Z = X beta + eps, Cov(eps) = Sigma_G via Cholesky-whitened GLS (MAG-601)."""
    z = np.asarray(gene_z_scores, dtype=float).ravel()
    n = len(gene_ids)
    if z.size != n:
        raise ValueError("gene_ids and gene_z_scores must have identical length.")

    valid_mask = np.isfinite(z)
    cov_names = tuple(sorted(covariates.keys())) if covariates else ()
    cov_cols: list[np.ndarray] = []
    for cname in cov_names:
        col = np.asarray(covariates[cname], dtype=float).ravel()
        if col.size != n:
            raise ValueError(f"Covariate {cname!r} length {col.size} != {n}")
        valid_mask &= np.isfinite(col)
        cov_cols.append(col)

    valid_idx = np.where(valid_mask)[0]
    n_valid = int(valid_idx.size)
    if n_valid < 5:
        return tuple(
            GLSCompetitiveResult(
                pathway_id=pid,
                effect_estimate=Lifted.missing(MissingReason.UNDERPOWERED, sample_count=n_valid),
                effect_standard_error=Lifted.missing(MissingReason.UNDERPOWERED, sample_count=n_valid),
                gene_covariance_origin=covariance_origin,
                design_rank=0,
                covariates=cov_names,
                n_eligible_genes=0,
                n_background_genes=0,
                condition_number=Lifted.missing(MissingReason.UNDERPOWERED),
                p_value=PValue.missing(MissingReason.UNDERPOWERED),
                adjusted_q=Lifted.missing(MissingReason.UNDERPOWERED),
            )
            for pid in sorted(pathways.keys())
        )

    valid_genes = [gene_ids[i] for i in valid_idx]
    gene_to_pos = {g: i for i, g in enumerate(valid_genes)}
    z_v = z[valid_idx]
    cov_mat = np.column_stack([c[valid_idx] for c in cov_cols]) if cov_cols else np.empty((n_valid, 0), dtype=float)

    # Cholesky whitening for Sigma_G (audited solver, no explicit inverse)
    if gene_covariance is not None:
        Sig = np.asarray(gene_covariance, dtype=float)[np.ix_(valid_idx, valid_idx)]
        Sig = 0.5 * (Sig + Sig.T)
        try:
            L = linalg.cholesky(Sig, lower=True)
        except linalg.LinAlgError:
            return tuple(
                GLSCompetitiveResult(
                    pathway_id=pid,
                    effect_estimate=Lifted.missing(MissingReason.INVALID_CORRELATION_MATRIX, detail="non_pd_gene_covariance"),
                    effect_standard_error=Lifted.missing(MissingReason.INVALID_CORRELATION_MATRIX),
                    gene_covariance_origin=covariance_origin,
                    design_rank=0,
                    covariates=cov_names,
                    n_eligible_genes=0,
                    n_background_genes=0,
                    condition_number=Lifted.missing(MissingReason.INVALID_CORRELATION_MATRIX),
                    p_value=PValue.missing(MissingReason.INVALID_CORRELATION_MATRIX),
                    adjusted_q=Lifted.missing(MissingReason.INVALID_CORRELATION_MATRIX),
                )
                for pid in sorted(pathways.keys())
            )
        y_w = linalg.solve_triangular(L, z_v, lower=True)
        origin = covariance_origin if covariance_origin != "identity_no_ld_supplied" else "supplied_gene_covariance"
    else:
        L = None
        y_w = z_v
        origin = "identity_no_ld_supplied"

    raw_rows: list[dict[str, object]] = []
    for pid in sorted(pathways.keys()):
        ind = np.zeros(n_valid, dtype=float)
        for m in pathways[pid]:
            if m in gene_to_pos:
                ind[gene_to_pos[m]] = 1.0
        n_in = int(np.sum(ind > 0.5))
        n_bg = n_valid - n_in
        if n_in < 2 or n_bg < 2:
            raw_rows.append(
                {
                    "pid": pid,
                    "beta": Lifted.missing(MissingReason.UNDERPOWERED, sample_count=n_in),
                    "se": Lifted.missing(MissingReason.UNDERPOWERED, sample_count=n_in),
                    "rank": 0,
                    "n_in": n_in,
                    "n_bg": n_bg,
                    "cond": Lifted.missing(MissingReason.UNDERPOWERED),
                    "p": PValue.missing(MissingReason.UNDERPOWERED, sample_count=n_in),
                }
            )
            continue

        X = np.column_stack([np.ones(n_valid), ind, cov_mat]) if cov_mat.shape[1] > 0 else np.column_stack([np.ones(n_valid), ind])
        X_w = linalg.solve_triangular(L, X, lower=True) if L is not None else X
        rank = int(np.linalg.matrix_rank(X_w))
        p_cols = X_w.shape[1]
        df = n_valid - p_cols
        if rank < p_cols or df <= 1:
            raw_rows.append(
                {
                    "pid": pid,
                    "beta": Lifted.missing(MissingReason.RANK_DEFICIENT, observed=rank, expected=p_cols),
                    "se": Lifted.missing(MissingReason.RANK_DEFICIENT),
                    "rank": rank,
                    "n_in": n_in,
                    "n_bg": n_bg,
                    "cond": Lifted.missing(MissingReason.RANK_DEFICIENT),
                    "p": PValue.missing(MissingReason.RANK_DEFICIENT),
                }
            )
            continue

        cond_num = float(np.linalg.cond(X_w))
        beta_hat, *_ = linalg.lstsq(X_w, y_w)
        resid = y_w - X_w @ beta_hat
        s2 = float((resid @ resid) / df)
        if s2 <= 1e-15 or not math.isfinite(s2):
            raw_rows.append(
                {
                    "pid": pid,
                    "beta": Lifted.observed(float(beta_hat[1])),
                    "se": Lifted.missing(MissingReason.UNIDENTIFIABLE_VARIANCE),
                    "rank": rank,
                    "n_in": n_in,
                    "n_bg": n_bg,
                    "cond": Lifted.observed(cond_num),
                    "p": PValue.missing(MissingReason.UNIDENTIFIABLE_VARIANCE),
                }
            )
            continue

        xtx_inv_e1 = linalg.solve(X_w.T @ X_w, np.eye(p_cols)[:, 1])
        se_beta = math.sqrt(max(0.0, s2 * float(xtx_inv_e1[1])))
        if se_beta <= 1e-15 or not math.isfinite(se_beta):
            pv = PValue.missing(MissingReason.UNIDENTIFIABLE_VARIANCE)
            se_l = Lifted.missing(MissingReason.UNIDENTIFIABLE_VARIANCE)
        else:
            t_stat = float(beta_hat[1]) / se_beta
            log_p = float(stats.t.logsf(t_stat, df=df))
            pv = PValue.from_log_p(log_p)
            se_l = Lifted.observed(se_beta)

        raw_rows.append(
            {
                "pid": pid,
                "beta": Lifted.observed(float(beta_hat[1])),
                "se": se_l,
                "rank": rank,
                "n_in": n_in,
                "n_bg": n_bg,
                "cond": Lifted.observed(cond_num),
                "p": pv,
            }
        )

    pvals = [r["p"].value if not r["p"].is_missing else float("nan") for r in raw_rows]  # type: ignore[union-attr]
    qvals = bh_fdr_array(pvals)
    out: list[GLSCompetitiveResult] = []
    for i, r in enumerate(raw_rows):
        q_l = Lifted.observed(float(qvals[i])) if math.isfinite(float(qvals[i])) else Lifted.missing(MissingReason.NOT_PROVIDED)
        out.append(
            GLSCompetitiveResult(
                pathway_id=str(r["pid"]),
                effect_estimate=r["beta"],  # type: ignore[arg-type]
                effect_standard_error=r["se"],  # type: ignore[arg-type]
                gene_covariance_origin=origin,
                design_rank=int(r["rank"]),  # type: ignore[arg-type]
                covariates=cov_names,
                n_eligible_genes=int(r["n_in"]),  # type: ignore[arg-type]
                n_background_genes=int(r["n_bg"]),  # type: ignore[arg-type]
                condition_number=r["cond"],  # type: ignore[arg-type]
                p_value=r["p"],  # type: ignore[arg-type]
                adjusted_q=q_l,
            )
        )
    return tuple(out)
