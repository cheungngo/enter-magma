# Known Limitations & Epistemic Boundaries (ENTER-MAGMA v3.0.0)

This document enumerates standing scientific and empirical boundaries of `enter-magma v3.0.0` (ENTER-SIS 2.1). All items remain open in the Scientific Closure Ledger until verified by external artifacts.

1. **External Binary Parity (Gate C — `NOT_RUN` by default):**
   Native implementations (`gene.magma.snpwise_mean.v1`, `gene.mbat_combo.multigamma.v2`, `effector.pops.loco_ridge.v1`, `pathway.enter_ld_score_mixture.v1`, `cellular.scdrs.matched_control.v1`, `spatial.sldsc_bridge.v1`) have not been compared against installed external reference binaries (`magma`, `gcta64`, `pops`, `FLAMES`, `mixer`, `scdrs`, `gsmap`) in standalone CI. Gate C remains `NOT_RUN` until a real external comparison artifact is supplied via `--reference-artifact`.
2. **Large-Scale Null Calibration (Gate E — `NOT_RUN` by default):**
   Gate E remains `NOT_RUN` until a registered Monte Carlo null calibration artifact (with explicit simulation counts, rejections, and Monte Carlo SE) is produced via `enter-magma calibrate --out ...` and supplied via `--calibration-artifact`.
3. **LD Uncertainty Coverage (`coverage_verified = False`):**
   Spectral perturbation intervals around finite-sample LD matrices are heuristic sensitivity bounds, not empirically verified frequentist confidence intervals.
4. **Effector Locus Fusion Calibration (`effector_probability_calibrated = False`):**
   `effector.enter_locus_fusion.v1` produces relative locus priority rankings, not calibrated posterior causal probabilities.
5. **Single-GWAS Reanalysis Independence (`BAR_INCREMENT = 0`):**
   Running gene, pathway, effector, TWAS, colocalization, LDSC, and MR analyses on the same primary GWAS summary statistics does not create independent GWAS replications (`n_independent_gwas_sources = 1`).
6. **Donor-Level Single-Cell Independence:**
   Cell counts cannot substitute for biological donor counts. Studies with `n_donors == 0` or missing donor identifiers are restricted in cellular inference.
7. **Spatial S-LDSC Verification:**
   `spatial.annotation_ols.v1` is a lightweight OLS projection; S-LDSC heritability partitioning claims require `spatial.sldsc_bridge.v1` with verified reference LD scores.
