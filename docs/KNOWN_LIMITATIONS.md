# Known Limitations & Scientific Scope

1. **Native vs External Reference Binaries**: `enter-magma` implements native Python/NumPy/SciPy estimators (`NATIVE_REFERENCE_COMPATIBLE`, `NATIVE_EXTENSION`, `NATIVE_APPROXIMATION`). Official equivalence to external C++/R binaries (GCTA, MAGMA, PoPS, FLAMES, GSA-MiXeR, scDRS, gsMap) requires running those binaries on shared inputs and evaluating `ReferenceComparisonMetrics` (Gate C).
2. **Heuristic LD Uncertainty Intervals**: `CertificationInterval` is explicitly tagged `HEURISTIC_LD_SENSITIVITY_V1` (`coverage_verified=False`).
3. **Uncalibrated Locus Effector Ranking**: `ENTER_LOCUS_FUSION_V1` outputs normalized relative locus weights, not calibrated posterior probabilities of causal effector status.
4. **Shared GWAS Origin**: Running MAGMA, mBAT-combo, TWAS, Coloc, and S-LDSC on one GWAS yields `n_independent_gwas_sources = 1` (`DEPENDENT_REANALYSIS`), not independent biological replications (`BAR_INCREMENT = 0`).
5. **Experimental Evidence Geometry**: `enter_magma.geometry` (`MAG-801`–`MAG-804`) and `enter_magma.experimental` are quarantined per ADR-005 and never alter production adjudication (`ENT246`).
