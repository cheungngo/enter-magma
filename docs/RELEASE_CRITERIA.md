# Release Criteria & Profiles (ENTER-MAGMA v3.0.0)

`enter-magma v3.0.0` separates **software release readiness**, **method validation**, and **study-level biological evidence** across four explicit release profiles (`ReleaseProfile`):

| Profile | Required Passing Gates | Permitted `NOT_RUN` Gates | Notes |
| --- | --- | --- | --- |
| `standalone` | A, B, D, F (standalone), G, H | C, E | Default local/CI profile; reports `PASSED_RELEASE_READY` with open gates `["C", "E"]` explicitly listed. |
| `core-required` | A, B, D, F (live `enter-core` delegation without fallback), G, H | C, E | Enforced in `.github/workflows/core-wired.yml`. |
| `scientifically-validated` | A, B, C (artifact-backed), D, E (artifact-backed), F, G, H | None | Requires real external binary parity (Gate C) and null calibration (Gate E) artifacts. |
| `integrated-release` | A, B, C, D, E, F (live `enter-core`), G, H | None | Full scientific + ecosystem release profile. |

## Non-Negotiable Standing Invariants
- `BAR_INCREMENT = 0`
- `MISS != 0.0` (verified by ENT225 AST linter)
- Zero Python `assert` statements in release-critical gate/CLI modules (ENT244; identical execution under `python` and `python -O`)
- No silent synthetic substitution in empirical study mode
- No self-comparison in reference parity benchmarks (`reject_self_comparison`)
