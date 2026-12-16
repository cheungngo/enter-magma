# enter-magma (v1.0.0)

**Audited, ENTER-SIS 2.0 aligned multi-stage gene, effector, pathway, single-cell, and spatial GWAS analysis engine.**

`enter-magma` is the sixth repository in the ENTER-SIS 2.0 computational genomics stack (`enter-core>=2.1.0`, `cgr-enter>=8.1.0`, `enter-twas>=3.1.0`, `enter-coloc>=3.1.0`, `enter-ldsc>=3.0.0`, `enter-magma>=1.0.0`). It runs both **standalone** (requiring only `numpy` and `scipy`) and **wired** to `enter-core>=2.1.0` with strict `ImportError`-scoped delegation and parity.

## Standing Invariants & `enter.grok.me` Mathematical Primitives

- **`BAR_INCREMENT = 0`** and **`MISS != 0.0`**: Missing GWAS statistics, underpowered LD blocks, and unscreened annotations are represented as witness-carrying `Lifted.missing(...)` objects—never silently coerced to `0.0`.
- **`Host-C-Measure-A`**: External LD panels, GTF builds, cis-eQTL tables, Hi-C loops, and baseline S-LDSC annotations are SHA-256 hashed and build-verified as `ImportedDatumCertificate` objects.
- **`Oai265-B (thm:main)`**: Gene tests, GSA-MiXeR fold enrichments, and spatial region scores emit finite-sample `CertificationInterval` bounds scaled by LD panel size $n_{\text{LD}}$.
- **`Psy03-C` & `Psy03-D`**: Overlap-aware hub-conditioned pathway nulls (`overlap_aware_pathway_test`) and LD-duplicate `GeneEquivalenceClass` clustering (`ld_duplicate_identifiability_audit`).
- **`Psy04-B (thm:schedule, thm:factor)`**: Causal DAG stage-boundary tokens and fail-closed Leave-One-Chromosome-Out (LOCO) cut factorization in PoPS/FLAMES.
- **`140-01 / 140-02 / 140-06` & `238-08 / 239-01`**: Explicit SVD angular-error and sample-complexity budgets (`audit_ld_matrix`), $\Theta(\log N)$ coordinate-sweep permutation mixing (`min_coordinate_sweeps`), and binary design-matrix singularity guards (`audit_binary_design_matrix`).

## Six-Stage Modular Architecture

```text
src/enter_magma/
├── contracts/     # ImportedDatumCertificate, CertificationInterval, GeneTestContract, StudyManifestV2
├── ingest/        # Stage 0: Magic-byte GWAS streamer, LD SVD budget audit, Drive Z_GWAS/Z_LD cache
├── mapping/       # Stage 1: Proximity, E-MAGMA (cis-eQTL), H-MAGMA (Hi-C), CompositeMapFusion
├── gene/          # Stage 2: mBAT-combo (primary), MAGMA baseline, masking delta, LD-duplicate classes
├── effector/      # Stage 3: FLAMES multimodal scorer, LOCO PoPS, Psy04-B cut validator
├── pathway/       # Stage 4: Univariate GSA-MiXeR, Overlap-Aware Null, MAGMA-cofdr & MAGMA-DDx
├── cellular/      # Stage 5: Cepo->MAGMA-GSEA, mBAT-combo->scDRS, Multi-Organ Guard, gsMap S-LDSC
├── audit/         # ENT221-ENT226 scientific claim linter, ENT225 AST guard, Gate D 6-way ablation
└── experimental/  # ADR-005 quarantine: K-PoPS, Bivariate GSA-MiXeR LoGO, 3D gsMap 2.0
```

## Installation & Verification

```bash
# Standalone install (zero external ENTER dependencies required)
pip install .

# Wired install with ENTER-SIS 2.0 core or full stack
pip install ".[core]"
pip install ".[stack]"

# Run unit & metamorphic tests (MT-019 to MT-026)
python -m unittest discover -s tests -v

# Run AST zero-imputation linter (ENT225) and Gate A verification
enter-magma lint-ast src/enter_magma
enter-magma verify-gates
```

## Governance

- **Claim Linter Rules (`ENT221–ENT226`)**: Enforces functional evidence for effector claims (`ENT221`), overlap-aware hub conditioning (`ENT222`), multi-organ atlas replication (`ENT223`), LOCO enforcement (`ENT224`), zero-imputation `MISS != 0.0` (`ENT225`), and Cauchy spatial aggregation (`ENT226`).
- **ADR-005 Quarantine**: `enter_magma.experimental` (`kpops_loco_score`, `bivariate_gsa_mixer_logo`, `gsmap_v2_3d_spatial`) wraps all outputs in `ExperimentalResult(promotable=False)` and emits `ExperimentalWarning`.
