# Release Criteria & Gates A–H (MAG-1002)

`enter-magma` enforces eight assertion-free release gates via `enter_magma.audit.gates.run_all_gates()` and `enter-magma verify-gates --all` (identical behavior under `python` and `python -O`).

| Gate | Domain | Requirement |
|---|---|---|
| **A** | Numerical correctness | Exact quadratic forms, log-space masking recovery, LD validation |
| **B** | Missingness & contracts | Typed `Lifted.missing`, zero-SE refusal, no target-as-control reuse |
| **C** | Reference equivalence | Explicit `NOT_RUN` unless external reference comparison is supplied |
| **D** | Ablation & sensitivity | Modality-preserving Hi-C fallback separation & six-way ablation |
| **E** | Statistical calibration | Monte Carlo null Type-I error within 3 MC SE (or explicit `NOT_RUN`) |
| **F** | Cross-repo interoperability | Operation-level `ExecutionWitness` & `EvidenceDependencyGraph` |
| **G** | Resource scalability | `SpatialResourcePlan` memory-budget enforcement |
| **H** | Scientific reporting | `ENT221`–`ENT246` claim linter + `ENT225`/`ENT244` zero AST violations |

A skipped gate is always reported as `NOT_RUN`, never `PASSED`.
