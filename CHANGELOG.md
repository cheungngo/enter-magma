# Changelog

All notable changes to `enter-magma` are documented in this file.

## [3.0.0] — 2026-12-16 (ENTER-SIS 2.1)

### Fixed & Hardened (Phase 1 — EM-301 to EM-307)
- **Live `enter-core` submodule discovery (`EM-301`, `EM-302`, `EM-303`):** Replaced `getattr(enter_core, "study_stats", None)` with explicit `importlib.import_module("enter_core.study_stats")`, added structured `ArrayACATResult` / `ArrayBHResult` decoders, `CoreDiscoveryStatus` / `CapabilityStatus` state machine, and operation-level `probe_core_operations()`.
- **Strict PEP 440 version comparison (`EM-305`):** Replaced custom version parsing with `packaging.version.Version` and `VersionUnparseableError`.
- **Standardized naming (`EM-304`, `EM-315`):** Renamed `Host-C-Measure-A` to `Imported-Datum-Measure-A (ENTER-IMPORTED-DATUM-001)` with dated erratum in `docs/ADR-001-enter-magma-architecture.md`.
- **Strict manifest parsing (`EM-306`, `EM-307`):** Added duplicate-key-rejecting YAML/JSON parser, `jsonschema` validation, and strict empirical vs synthetic study mode separation (forbidding silent synthetic fallback).

### Added (Phases 2–12 — EM-311 to EM-440)
- **Honest Release Gates A–H (`EM-311`–`EM-321`, `EM-402`):** Added `GateRollup`, `ReleaseProfile`, `summarize_gates`, analytical quadratic-form oracles in Gate A, non-vacuous Gate B, artifact-backed Gate C & Gate E (recomputing Type I error and MCSE from counts), real executed 6-arm Gate D with Hi-C positional-fallback contamination negative control, operation-level Gate F, measured `tracemalloc` Gate G, and non-vacuous Gate H.
- **Multi-dimensional validation registry & reference wrappers (`EM-314`, `EM-322`–`EM-324`):** Added `ValidationLevel` (`V0`–`V6`), `export_registry_markdown()`, `verify_registry_docs()`, 7 external tool wrappers (`GCTA`, `MAGMA`, `PoPS`, `FLAMES`, `MiXeR`, `scDRS`, `gsMap`), and `reject_self_comparison()`.
- **Production empirical executor & real genomic I/O (`EM-330`–`EM-335`, `EM-430`):** Added `read_gwas_table`, `read_ld_matrix`, `read_pathways_gmt`, `MatrixBoundLDCertificate` (with `flip_alleles` $DRD$ and `permute_variants` $PRP^\top$ child certificates), typestate `StageArtifact`, restartable `--resume`, real `plan_study_resources`, and structured `compare_study_bundles` delta ledger.
- **Deep-tail quadratic-form engine & symbolic verification (`EM-340`–`EM-344`):** Upgraded `_saddlepoint_sf` to scale-invariant log-coordinate $u = -\log(1 - 2t\lambda_{\max})$, added controlled finite-truncation `_imhof_sf`, `QuadraticFormDiagnostics`, `NUMERICAL_TAIL_UNRESOLVED`, `docs/FORMAL_BRIDGE_MAP.json`, and SymPy symbolic test suite.
- **Scientific Companion v3 & Epistemic Governance (`EM-370`–`EM-392`):** Added dynamic data-driven Companion HTML (with dynamic SVG dependency graph, Closure Ledger, Open Obligations, Grounded/Develop/Plain modes, and reference-validated filter), negation/quote-aware `lint_prose_claims`, `ClaimCeiling`, universal `lint_document`, expanded AST linter, negative-control disproof suite, `CoreAdapter.verify_operations`, and `MRExchangeAdapter`.
- **CI/CD & Colab Drive hardening (`EM-312`, `EM-313`, `EM-403`, `EM-410`):** Added 6 GitHub Actions workflows (`ci.yml`, `core-wired.yml`, `ecosystem-stack.yml`, `calibration.yml`, `reference-parity.yml`, `release.yml`) and atomic temp-staging + SHA-256 verification in `DriveCacheAdapter`.

## [2.0.0] — Previous Baseline
- Initial ENTER-SIS 2.1 six-stage computational genomics engine with 50 unit/metamorphic tests (`MT-001`–`MT-048`).
