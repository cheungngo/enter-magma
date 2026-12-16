# enter-magma v2.0.0

**Audited, ENTER-SIS 2.1 multi-stage GWAS downstream analysis engine** covering canonical variant ingestion, strict LD geometry auditing, modality-preserving variant-to-gene mapping, multi-gamma mBAT-combo gene association, LOCO effector prioritization, LD-aware & overlap-aware pathway testing, donor-aware single-cell & spatial S-LDSC integration, evidence geometry, and offline Scientific Companion HTML reporting.

## Standing Scientific Invariants

- **`BAR_INCREMENT = 0`**: Downstream re-analysis never fabricates new primary GWAS replications.
- **`MISS != 0.0`**: Missingness is represented via typed `Lifted[T]` witnesses (`MissingReason`), never silently coerced to `0.0`.
- **Method Identity Honesty**: Every estimator declares its `MethodImplementation` (`OFFICIAL_REFERENCE_WRAPPER`, `NATIVE_REFERENCE_COMPATIBLE`, `NATIVE_EXTENSION`, `NATIVE_APPROXIMATION`, `EXPERIMENTAL_RESEARCH`) and `ValidationState`.
- **Matrix-Bound LD Certificates**: `ImportedDatumCertificate` binds matrix shape, dtype, raw byte SHA-256, and variant/allele hashes; mismatched matrices or variant orders are rejected (`MAG-202`).
- **Assertion-Free Release Gates**: Gates A–H use `require_gate()` (`GateFailure`) so `python -O` enforces identical scientific checks (`MAG-1001`, `ENT244`).
- **Offline Scientific Companion**: Self-contained HTML5 report with Grounded / Develop / Plain modes, typed Evidence Dependency Graph, and dynamically derived Open Scientific Obligations (`§18`).

## Quick Start

```bash
pip install -e .

# Environment, capabilities, and scientific guards
enter-magma version
enter-magma doctor
enter-magma capabilities --json

# Run full registered study workflow + offline Scientific Companion HTML
enter-magma run examples/study.yaml --out results/
enter-magma verify-ledger results/

# Run Release Gates A-H (both normal and python -O)
python -m enter_magma.cli verify-gates --all
python -O -m enter_magma.cli verify-gates --all

# Run ENT225 + ENT244 AST lint and Study 103E permanent benchmark
enter-magma lint-ast src/
enter-magma benchmark --profile 103e
enter-magma calibrate --profile null --n-sim 200
```

## Documentation

- `docs/MATHEMATICAL_APPLICABILITY_REGISTER.md` — Scoped mathematical transfer contracts (`MAG-102`).
- `docs/KNOWN_LIMITATIONS.md` — Explicit native vs external software boundaries and open obligations.
- `docs/RELEASE_CRITERIA.md` — Release Gates A–H and metamorphic test coverage (`MT-019`–`MT-048`).
- `docs/ENTER_COMPANION_CROSSWALK.md` — Grounded / Develop / Plain interpretation architecture.
- `CHANGELOG.md` — Full v1.0.0 → v2.0.0 upgrade ledger.
