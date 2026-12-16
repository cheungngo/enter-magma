# ENTER-MAGMA v3.0.0 (ENTER-SIS 2.1)

**Evidence-certified, empirically executable multi-stage GWAS downstream genomics platform.**

`enter-magma` executes variant-to-gene mapping, LD-aware quadratic-form & multi-gamma mBAT-combo gene association, LOCO effector prioritization, overlap-aware pathway testing, donor-aware single-cell enrichment, and spatial heritability/annotation analysis under explicit mathematical contracts, cryptographic provenance ledgers, and an evidence-driven offline Scientific Companion HTML report.

## Scientific architecture

1. **Stage 0 — Ingest & LD Geometry:** Build-aware canonical variant keys (`chr:pos:a1:a2`), strict duplicate-key-rejecting YAML/JSON study manifests (`jsonschema`-validated), and `MatrixBoundLDCertificate` binding matrix SHA-256, variant order, allele orientation, and child congruence transformations ($DRD$, $PRP^\top$).
2. **Stage 1 — Variant-to-Gene Mapping:** Modality-preserving edges keeping observed Hi-C/pcHi-C strictly separated from positional fallbacks.
3. **Stage 2 — Gene Association:** Deep-tail log-coordinate saddlepoint ($u = -\log(1 - 2t\lambda_{\max})$), controlled finite-truncation Imhof integration, and multi-gamma mBAT-combo with masking diagnostics.
4. **Stage 3 — Effector Prioritization:** Leave-one-chromosome-out (LOCO) ridge PoPS and uncalibrated relative locus fusion (`effector.enter_locus_fusion.v1`).
5. **Stage 4 — Pathway Analysis:** LD-aware GLS competitive testing and streaming overlap-aware permutation nulls.
6. **Stage 5 — Single-Cell & Spatial Enrichment:** Donor-aware matched-control enrichment (cell count never substitutes for biological donor count) and spatial S-LDSC bridge.

## Standing invariants

- `BAR_INCREMENT = 0` — re-analyzing the same primary GWAS across MAGMA, TWAS, Coloc, LDSC, or MR never fabricates independent GWAS replications.
- `MISS != 0.0` — missing statistics remain lifted (`Lifted[T]`), never silently coerced to `0.0` (enforced by ENT225 AST linting).
- **Zero `assert` statements in release-critical gate and CLI modules (ENT244):** identical verification under `python` and `python -O`.
- **No silent synthetic substitution:** empirical study manifests fail closed on missing or invalid inputs instead of substituting synthetic benchmarks.
- **No self-comparison parity:** external reference equivalence requires independent reference outputs (`reject_self_comparison`).

## Method registry (verified by `enter-magma registry verify-docs`)

| Method ID | Implementation | Level | Numerical Parity | Null Calibration | Empirical Repro | Reference |
|---|---|---|---|---|---|---|
| `cellular.scdrs.matched_control.v1` | `approximation` | `V2` | `NOT_VERIFIED` | `PARTIAL` | `NOT_RUN` | scDRS (scDRS) |
| `effector.enter_locus_fusion.v1` | `heuristic` | `V1` | `NOT_VERIFIED` | `NOT_VERIFIED` | `NOT_RUN` | FLAMES (FLAMES) |
| `effector.pops.loco_ridge.v1` | `approximation` | `V2` | `NOT_VERIFIED` | `NOT_VERIFIED` | `NOT_RUN` | PoPS (PoPS) |
| `gene.fastbat.shared_kernel.v1` | `approximation` | `V2` | `NOT_VERIFIED` | `PARTIAL` | `NOT_RUN` | GCTA (fastBAT) |
| `gene.magma.snpwise_mean.v1` | `approximation` | `V2` | `NOT_VERIFIED` | `PARTIAL` | `NOT_RUN` | MAGMA (snp-wise=mean) |
| `gene.magma.snpwise_top1.v1` | `approximation` | `V2` | `NOT_VERIFIED` | `NOT_VERIFIED` | `NOT_RUN` | MAGMA (snp-wise=top) |
| `gene.mbat_combo.multigamma.v2` | `native_extension` | `V2` | `NOT_VERIFIED` | `PARTIAL` | `NOT_RUN` | GCTA (mBAT-combo) |
| `geometry.gene_equivalence.v1` | `experimental` | `V1` | `NOT_APPLICABLE` | `NOT_VERIFIED` | `NOT_RUN` | ENTER-MAGMA (operator_similarity) |
| `pathway.enter_gls_competitive.v1` | `native_reimplementation` | `V2` | `NOT_VERIFIED` | `PARTIAL` | `NOT_RUN` | MAGMA (competitive_gls) |
| `pathway.enter_ld_score_mixture.v1` | `approximation` | `V2` | `NOT_VERIFIED` | `NOT_VERIFIED` | `NOT_RUN` | MiXeR (GSA-MiXeR) |
| `pathway.enter_overlap_null.v2` | `native_extension` | `V2` | `NOT_APPLICABLE` | `PARTIAL` | `NOT_RUN` | ENTER-MAGMA (overlap_aware_pathway_test) |
| `spatial.annotation_ols.v1` | `approximation` | `V1` | `NOT_APPLICABLE` | `NOT_VERIFIED` | `NOT_RUN` | gsMap (spatial_regression) |
| `spatial.sldsc_bridge.v1` | `native_reimplementation` | `V2` | `NOT_VERIFIED` | `PARTIAL` | `NOT_RUN` | gsMap (spatial_s_ldsc) |

## Execution modes

- `synthetic_validation`: Explicit benchmark & regression mode (`examples/synthetic.yaml` or `--synthetic`).
- `empirical`: Production genomic execution from real GWAS TSV, LD matrix, and GMT pathway files (`examples/empirical.yaml`). Missing inputs fail closed.

## Verification

```bash
# Install editable with dev + symbolic dependencies
pip install -e ".[dev,symbolic]"

# Run full test suite (normal and python -O)
pytest -q
python -O -m pytest -q

# Run AST lint, Release Gates A-H, negative controls, and registry doc check
enter-magma lint-ast src/
enter-magma verify-gates --all --profile standalone
enter-magma benchmark --profile negative-controls
enter-magma registry verify-docs --readme README.md

# Inspect environment, live enter-core wiring, and external reference binaries
enter-magma doctor --probe --json
```

See `docs/KNOWN_LIMITATIONS.md`, `docs/RELEASE_CRITERIA.md`, `docs/ADR-001-enter-magma-architecture.md`, and `docs/FORMAL_BRIDGE_MAP.json` for full epistemic and governance details.
