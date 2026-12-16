# Mathematical Applicability Register (MAG-102)

Every statistical estimator in `enter-magma v2.0.0` is bound to an `ApplicabilityContract` in `enter_magma.registry.applicability`. Documentary manuscripts serve only as conceptual inspiration and are never cited as transferred proofs (`ENT245`).

| Contract ID | Estimator | Core Assumptions | Forbidden Inference |
|---|---|---|---|
| `LD_EIGEN_PERTURBATION_V1` | `CertificationInterval` | Symmetric PSD LD; finite reference sample $n_{\text{LD}}$ | Guaranteed frequentist confidence interval coverage (`ENT228`) |
| `MBAT_MULTIGAMMA_V1` | `mbat_combo_gene_test` | Multivariate normal $Z \sim \mathcal{N}(0, R)$ under null; matched alleles | Unverified equivalence to GCTA binary (`ENT227`) |
| `EFFECTOR_FUSION_V1` | `flames_fusion` | Multiple locus candidates; typed missing annotations | Calibrated posterior probability of causality (`ENT230`, `ENT231`) |
| `OVERLAP_PERMUTATION_V1` | `overlap_aware_pathway_test` | Exchangeability within membership/length strata | Labeling null disagreement as proven false positive (`ENT240`) |
| `SPATIAL_SLDSC_BRIDGE_V1` | `spatial_sldsc_bridge` | Reference LD matrix supplied; non-singular baseline design | Calling direct SNP OLS "S-LDSC" (`ENT237`) |
