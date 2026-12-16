# Changelog

## [2.0.0] - 2026-12-16 (ENTER-SIS 2.1)

Complete scientific integrity, statistical calibration, and architecture upgrade implementing the full ENTER-MAGMA Repository Improvement Plan v2 (`MAG-001`–`MAG-018`, `MAG-101`–`MAG-1004`, `MT-027`–`MT-048`, `ENT221`–`ENT246`, §17–§20).

### Critical P0 Repairs
- **MAG-001 / MAG-102**: Marked `CertificationInterval` explicitly as `IntervalKind.HEURISTIC_LD_SENSITIVITY_V1` with `coverage_verified=False`; added `UncertaintyReport` and `MATHEMATICAL_APPLICABILITY_REGISTRY`.
- **MAG-018 / MAG-103**: Fixed duplicate-keyword `TypeError` in `Lifted.missing(reason, /, **witness)`; expanded `MissingReason` taxonomy and added `to_dict()`/`from_dict()`.
- **MAG-101 / MAG-104**: Added `DEFAULT_METHOD_REGISTRY` (13 methods) with explicit `MethodImplementation` & `ValidationState`, PEP-440 version comparison, and operation-level `ExecutionWitness`.
- **MAG-201 / MAG-202 / MAG-203**: Added canonical `VariantKey` harmonization, matrix-bound `ImportedDatumCertificate.from_array`/`verify_array`, and strict `validate_ld_matrix` rejecting material asymmetry, non-unit diagonal, and negative eigenvalues while separating $R_{\text{raw}}$ and $R_{\text{regularized}}$ hashes.
- **MAG-301 / MAG-302**: Separated `SourceModality.OBSERVED_HIC` from `SourceModality.POSITIONAL_FALLBACK`; enforced strict finite `[0, 1]` eQTL FDR validation with exclusion tracking.
- **MAG-401 / MAG-402 / MAG-403 / MAG-404**: Added `GeneTestMode`, per-gamma `component_records`, duplicate-rank weighting policy, explicit `fastbat_shared_kernel=True`, multi-method `evaluate_weighted_chi2` (exact, Liu-Tang-Zhang, Imhof, saddlepoint, MC oracle), and exact log-space `compute_masking_delta`.
- **MAG-501 / MAG-502 / MAG-503 / MAG-504**: Separated `ENTER_LOCUS_FUSION_V1` relative scores from calibrated probabilities, abstained on singleton candidates, kept missing annotations typed, and added cryptographic `LOCOFoldManifest`.
- **MAG-601 / MAG-602 / MAG-603 / MAG-606 / MAG-607**: Added Cholesky-whitened LD-aware `gls_competitive_pathway_test`, streaming stratified `overlap_aware_pathway_test` with `NullSupportCertificate` + Wilson CI, honest `DisagreementCategory` labels, `MixtureFitDiagnostics`, and removed hardcoded `Z=8.0` censorship.
- **MAG-701 / MAG-702 / MAG-703 / MAG-705 / MAG-706 / MAG-707**: Refused target-gene reuse as negative controls (`NO_ELIGIBLE_CONTROLS`) and zero-SE significance (`UNIDENTIFIABLE_VARIANCE`), added `donor_aware_cellular_test`, separated `spatial_annotation_ols` from reference-LD `spatial_sldsc_bridge` with block jackknife SE, and replaced dense distance matrices with `cKDTree` sparse k-NN + `SpatialResourcePlan`.
- **MAG-1001 / MAG-1002**: Replaced all `assert` statements in release gates and CLI with `require_gate()` (`GateFailure`) and implemented Release Gates A–H + `ENT244` AST guard.

### New Subpackages & Capabilities
- `enter_magma.registry`: Method identity & mathematical applicability registries.
- `enter_magma.geometry`: Experimental (ADR-005) gene operator similarity, pathway information rank, locus fragmentation, and multi-resolution transitions (`MAG-801`–`MAG-804`).
- `enter_magma.integration`: Typed adapters for `enter-core`, `enter-twas`, `enter-coloc`, `enter-ldsc`, `cgr-enter` with `SharedEvidenceIdentity` and `EvidenceDependencyGraph` (`MAG-901`, `MAG-902`).
- `enter_magma.calibration`: `ReferenceComparisonMetrics` beyond correlation alone (`MAG-1003`), Monte Carlo null calibration (`MAG-1004`), and permanent Study 103E synthetic benchmark (`§19`).
- `enter_magma.reporting`: Offline ENTER-MAGMA Scientific Companion HTML report with Grounded/Develop/Plain modes and dynamically derived Open Scientific Obligations (`§18`).
- Full study-facing CLI (`doctor`, `capabilities`, `validate`, `plan`, `ingest`, `audit-ld`, `map`, `gene`, `prioritize`, `pathway`, `cellular`, `spatial`, `run`, `verify-ledger`, `verify-gates --all`, `lint-ast`, `lint-claims`, `benchmark`, `calibrate`, `report`, `compare`).
