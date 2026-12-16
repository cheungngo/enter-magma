# ADR-001: enter-magma v1.0.0 Architecture & enter.grok.me Mathematical Translation

- **Status:** Accepted (2026-12-16)
- **Repository:** `github.com/cheungngo/enter-magma`
- **ENTER-SIS Alignment:** SIS 2.0 (`MIN_ENTER_CORE_VERSION = "2.1.0"`, `BAR_INCREMENT = 0`, `MISS != 0.0`)

## Context

MAGMA-family GWAS downstream pipelines suffer from six recurring failure modes:
1. Silent imputation or genome-build drift in external LD panels, eQTL tables, and Hi-C loops.
2. Asymptotic p-values reported without finite-sample LD panel covariance error bounds.
3. Hub-gene inflation in overlapping gene-set databases and false independence among LD-duplicate genes.
4. Chromosome-level data leakage in gene-convergence models (PoPS/FLAMES).
5. Silent SVD regularization of ill-conditioned or rank-deficient LD blocks.
6. Uncalibrated permutation burn-in and singular binary SNP-to-gene / gene-set design matrices.

## Mathematical Primitives Translated from `enter.grok.me`

| Source | Principle | Implementation in `enter-magma` |
| --- | --- | --- |
| `Imported-Datum-Measure-A (ENTER-IMPORTED-DATUM-001)` | Quadratic-form measurement on a fixed splitting is an imported datum | `ImportedDatumCertificate` (SHA-256 + genome build check) in `enter_magma.contracts` & `ingest` |
| `Oai265-B (thm:main)` | Finite-sample certification interval with explicit `(1 - alpha)` coverage | `CertificationInterval` on gene tests, GSA-MiXeR fold enrichments, and spatial scores |
| `Psy03-C` & `Psy03-D` | Repeated static inputs vs. independent latent examples; label-identical parameterizations | Overlap-aware hub-conditioned null (`pathway.overlap_null`) & `GeneEquivalenceClass` (`gene.engine`) |
| `Psy04-B (thm:schedule, thm:factor)` | Scheduled-ancestor DAG and explicit cut factorization | `StageBoundaryToken` & fail-closed `LOCOCutValidator` in `effector.flames` |
| `140-01`, `140-02`, `140-06` | Streaming Gaussian regression sample complexity `Omega_A(d log(1/eps))` | `LDCompressionAudit` angular-error and rank-truncation budget in `ingest.ld_audit` |
| `238-08` & `239-01` | `Theta(log N)` coordinate-sweep mixing; `(1/2 + o(1))^n` symmetric Bernoulli singularity | Provable sweep counts in `overlap_null` and binary design-matrix singularity guard in `ingest.ld_audit` |

## Quarantine Policy (ADR-005)

Methods still under active empirical calibration—`K-PoPS` (`experimental.kpops`), `Bivariate GSA-MiXeR LoGO` (`experimental.bivariate_gsa_mixer`), and `3D GPU gsMap 2.0` (`experimental.gsmap_3d`)—are strictly quarantined behind `ExperimentalResult` and emit `ExperimentalWarning`. They cannot promote certified ledger tiers.


## Erratum (2026-12-17, EM-304 / EM-315)

- The documentary label `Host-C-Measure-A` has been replaced with the neutral identifier `Imported-Datum-Measure-A` (`ENTER-IMPORTED-DATUM-001`) to avoid implying any transferred spacetime or physical theorem.
- Interface alignment transitioned from ENTER-SIS 2.0 to **ENTER-SIS 2.1** (backward-compatible extensions for v3.0.0 operation-level execution witnesses, artifact-backed Gates C/E, and scientific closure ledgers).
