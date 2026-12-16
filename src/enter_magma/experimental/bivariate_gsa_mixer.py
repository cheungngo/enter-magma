"""ADR-005 Quarantined: Bivariate GSA-MiXeR local genetic correlation r_g & omnibus LoGO LRT."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Mapping

import numpy as np
from scipy import stats

from enter_magma._compat import ExperimentalResult, ExperimentalWarning, Lifted, MissingReason, PValue


@dataclass(frozen=True)
class BivariateGSAMiXeRPayload:
    local_rg_by_roi: dict[str, Lifted[float]]
    logo_llr: Lifted[float]
    logo_p_value: PValue
    n_rois: int


def bivariate_gsa_mixer_logo(
    z_trait1: np.ndarray,
    z_trait2: np.ndarray,
    roi_masks: Mapping[str, np.ndarray],
) -> ExperimentalResult[BivariateGSAMiXeRPayload]:
    """Estimate local genetic correlation r_g and omnibus LoGO log-likelihood ratio across disjoint ROIs."""
    warnings.warn(
        "bivariate_gsa_mixer_logo is EXPERIMENTAL (quarantined per ADR-005) and cannot promote certified tiers.",
        ExperimentalWarning,
        stacklevel=2,
    )
    z1 = np.asarray(z_trait1, dtype=float).ravel()
    z2 = np.asarray(z_trait2, dtype=float).ravel()
    if z1.size != z2.size:
        raise ValueError("z_trait1 and z_trait2 must have identical length.")

    local_rg: dict[str, Lifted[float]] = {}
    llr_total = 0.0
    valid_rois = 0

    for roi_id in sorted(roi_masks.keys()):
        m = np.asarray(roi_masks[roi_id], dtype=bool).ravel()
        valid = m & np.isfinite(z1) & np.isfinite(z2)
        n_r = int(np.sum(valid))
        if n_r < 5:
            local_rg[roi_id] = Lifted.missing(MissingReason.UNDERPOWERED, n_snps=n_r)
            continue
        x = z1[valid]
        y = z2[valid]
        denom = math.sqrt(float(np.sum(x * x)) * float(np.sum(y * y)))
        if denom <= 1e-12:
            local_rg[roi_id] = Lifted.missing(MissingReason.SINGULAR_MATRIX, roi_id=roi_id)
            continue
        r = max(-0.999, min(0.999, float(np.sum(x * y)) / denom))
        local_rg[roi_id] = Lifted.observed(r)
        # Bivariate normal likelihood ratio for rho != 0: -n * log(1 - r^2)
        llr_total += -float(n_r) * math.log(max(1.0 - r * r, 1e-12))
        valid_rois += 1

    if valid_rois == 0:
        logo_llr = Lifted.missing(MissingReason.EMPTY_INTERSECTION)
        logo_p = PValue.missing(MissingReason.EMPTY_INTERSECTION)
    else:
        logo_llr = Lifted.observed(float(llr_total))
        logo_p = PValue.from_float(float(stats.chi2.sf(llr_total, df=float(valid_rois))))

    return ExperimentalResult(
        payload=BivariateGSAMiXeRPayload(
            local_rg_by_roi=local_rg,
            logo_llr=logo_llr,
            logo_p_value=logo_p,
            n_rois=valid_rois,
        ),
        method="bivariate_gsa_mixer_logo",
        warnings_issued=("ADR-005 experimental quarantine",),
    )
