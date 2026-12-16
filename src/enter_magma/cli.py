"""Command-line interface for ENTER-MAGMA v3.0.0 (ENTER-SIS 2.1, §23).

Zero Python ``assert`` statements are permitted in this module (ENT244).
All release-critical checks execute identically under ``python`` and ``python -O``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from enter_magma import MIN_ENTER_CORE_VERSION, SIS_VERSION, __version__
from enter_magma._compat import BAR_INCREMENT, backend_info, probe_core_operations
from enter_magma.audit.claim_linter import lint_document, lint_source_ast_ent225
from enter_magma.audit.gates import (
    GateFailure,
    GateStatus,
    ReleaseProfile,
    run_all_gates,
    run_gate_a_numerical,
    summarize_gates,
)
from enter_magma.calibration.benchmarks import (
    run_analytic_oracle_benchmark,
    run_negative_control_suite,
    run_null_calibration,
    run_study_103e_benchmark,
)
from enter_magma.contracts.obligations import compute_closure_ledger
from enter_magma.integration.adapters import CoreAdapter, probe_ecosystem_capabilities
from enter_magma.registry.methods import (
    DEFAULT_METHOD_REGISTRY,
    export_registry_markdown,
    verify_registry_docs,
)
from enter_magma.reporting.companion import derive_open_obligations, generate_scientific_companion_html
from enter_magma.workflow.executor import (
    compare_study_bundles,
    execute_study,
    plan_study_resources,
)
from enter_magma.workflow.manifest import (
    ManifestValidationError,
    StudyMode,
    load_study_manifest_raw,
    validate_and_freeze_manifest,
    validate_study_manifest,
)
from enter_magma.wrappers.base import probe_reference_binaries


def _load_bundle_file(path_str: str) -> dict[str, Any]:
    p = Path(path_str)
    if p.is_dir():
        p = p / "study_ledger.json"
    return json.loads(p.read_text(encoding="utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="enter-magma",
        description="ENTER-MAGMA v3.0.0 (ENTER-SIS 2.1) evidence-certified GWAS downstream CLI",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("version", help="Print package version, SIS level, and backend status.")

    p_doc = sub.add_parser("doctor", help="Check runtime, enter-core wiring, and external binaries.")
    p_doc.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    p_doc.add_argument("--probe", action="store_true", help="Run live enter-core & binary probes.")

    p_cap = sub.add_parser("capabilities", help="Report method registry and ecosystem capabilities.")
    p_cap.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    p_cap.add_argument(
        "--require-core",
        action="store_true",
        dest="require_core",
        help="Exit non-zero if enter-core live delegation is unavailable.",
    )

    p_val = sub.add_parser("validate", help="Validate a registered study manifest (YAML/JSON).")
    p_val.add_argument("study_file", help="Path to study.yaml or study.json.")

    p_plan = sub.add_parser("plan", help="Estimate memory and runtime budget from a study manifest.")
    p_plan.add_argument("study_file", help="Path to study.yaml or study.json.")
    p_plan.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    for stage_cmd, stage_help in (
        ("ingest", "Stage 0: Validate GWAS summary statistics and canonical variant universe."),
        ("audit-ld", "Stage 0: Audit reference LD matrix geometry and spectral stability."),
        ("map", "Stage 1: Run modality-preserving variant-to-gene mapping."),
        ("gene", "Stage 2: Run multi-gamma mBAT-combo and quadratic-form gene association."),
        ("prioritize", "Stage 3: Run LOCO PoPS and ENTER locus fusion prioritization."),
        ("pathway", "Stage 4: Run LD-aware GLS and overlap-aware permutation pathway analysis."),
        ("cellular", "Stage 5: Run donor-aware single-cell enrichment analysis."),
        ("spatial", "Stage 5: Run spatial microdomain and S-LDSC bridge analysis."),
    ):
        p_st = sub.add_parser(stage_cmd, help=stage_help)
        p_st.add_argument("study_file", help="Path to study.yaml or study.json.")
        p_st.add_argument("--out", default="", help="Optional output directory.")
        p_st.add_argument("--synthetic", action="store_true", help="Explicitly allow synthetic mode.")

    p_run = sub.add_parser("run", help="Execute a complete registered ENTER-MAGMA workflow.")
    p_run.add_argument("study_file", help="Path to study.yaml or study.json.")
    p_run.add_argument("--out", required=True, help="Output directory for results and Companion HTML.")
    p_run.add_argument("--synthetic", action="store_true", help="Explicitly run in synthetic validation mode.")
    p_run.add_argument("--resume", action="store_true", help="Resume from valid stage checkpoints.")

    p_vl = sub.add_parser("verify-ledger", help="Verify cryptographic ledger integrity of a results directory.")
    p_vl.add_argument("results_dir", help="Directory containing study_ledger.json.")

    p_gates = sub.add_parser("verify-gates", help="Execute assertion-free Release Gates A-H.")
    p_gates.add_argument("--all", action="store_true", dest="run_all", help="Run all Gates A-H.")
    p_gates.add_argument(
        "--profile",
        default="standalone",
        choices=[p.value for p in ReleaseProfile],
        help="Release profile for rollup evaluation.",
    )
    p_gates.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any required gate for the profile is FAILED or NOT_RUN.",
    )
    p_gates.add_argument("--reference-artifact", default=None, help="Path to Gate C reference parity JSON.")
    p_gates.add_argument("--calibration-artifact", default=None, help="Path to Gate E calibration JSON.")

    p_ast = sub.add_parser("lint-ast", help="Run ENT225 + ENT244 AST lint over source directory.")
    p_ast.add_argument("target", nargs="?", default="src", help="Directory or Python file to lint.")

    p_claims = sub.add_parser("lint-claims", help="Run ENT221-ENT246 Scientific Claim Linter on a document.")
    p_claims.add_argument("file", help="Markdown, text, JSON, or JSONL file to lint.")
    p_claims.add_argument("--evidence", default=None, help="Optional evidence bundle JSON for claim ceilings.")

    p_bench = sub.add_parser("benchmark", help="Run Study 103E, analytic oracle, or negative-control benchmarks.")
    p_bench.add_argument(
        "--profile",
        default="reference",
        choices=["reference", "103e", "negative-controls"],
    )

    p_cal = sub.add_parser("calibrate", help="Run finite Monte Carlo null calibration.")
    p_cal.add_argument("--profile", default="null", choices=["null", "correlated", "cellular"])
    p_cal.add_argument("--n-sim", type=int, default=100, dest="n_sim")
    p_cal.add_argument("--out", default=None, help="Optional path to write calibration artifact JSON.")

    p_obl = sub.add_parser("obligations", help="List open and closed scientific obligations for a bundle.")
    p_obl.add_argument("results_dir", help="Results directory or study_ledger.json.")

    p_clo = sub.add_parser("closure", help="Compute the Scientific Closure Ledger for a bundle.")
    p_clo.add_argument("results_dir", help="Results directory or study_ledger.json.")

    p_rep = sub.add_parser("report", help="Generate offline ENTER-MAGMA Scientific Companion HTML.")
    p_rep.add_argument("results_dir", help="Results directory containing study_ledger.json.")
    p_rep.add_argument("--offline", action="store_true", default=True, help="Generate self-contained offline HTML.")

    p_cmp = sub.add_parser("compare", help="Compare baseline and candidate result bundles (EM-430).")
    p_cmp.add_argument("baseline", help="Baseline results directory or ledger JSON.")
    p_cmp.add_argument("candidate", help="Candidate results directory or ledger JSON.")

    p_rpl = sub.add_parser("replay", help="Replay a frozen study bundle into a new directory.")
    p_rpl.add_argument("results_dir", help="Existing results directory containing study_ledger.json.")
    p_rpl.add_argument("--out", required=True, help="Destination directory for replay output.")

    p_reg = sub.add_parser("registry", help="Export or verify method registry documentation.")
    p_reg.add_argument("action", choices=["export", "verify-docs"])
    p_reg.add_argument("--readme", default="README.md", help="Path to README.md for verify-docs.")

    args = parser.parse_args(argv)

    if args.cmd == "version":
        payload = {
            "package": "enter-magma",
            "version": __version__,
            "sis_version": SIS_VERSION,
            "bar_increment": BAR_INCREMENT,
            "min_enter_core": MIN_ENTER_CORE_VERSION,
            "backend": backend_info(),
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.cmd == "doctor":
        caps = {k: v.to_dict() for k, v in probe_ecosystem_capabilities().items()}
        payload: dict[str, Any] = {
            "package": "enter-magma",
            "version": __version__,
            "sis_version": SIS_VERSION,
            "python_optimize_flag": sys.flags.optimize,
            "guards_active_under_optimize": True,
            "backend": backend_info(),
            "ecosystem": caps,
        }
        if args.probe:
            payload["core_operations"] = {
                k: v.to_dict() for k, v in CoreAdapter.verify_operations(require_core=False).items()
            }
            payload["reference_binaries"] = probe_reference_binaries()
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.cmd == "capabilities":
        binfo = backend_info()
        ops = probe_core_operations()
        payload = {
            "version": __version__,
            "sis_version": SIS_VERSION,
            "backend": binfo,
            "core_operations": ops,
            "methods": {
                k: {
                    "method_id": v.method_id,
                    "implementation": v.implementation_kind.value,
                    "validation_level": v.validation_level.value,
                    "validation_state": v.numerical_equivalence.value,
                    "reference_target": v.reference_software,
                }
                for k, v in DEFAULT_METHOD_REGISTRY.items()
            },
            "ecosystem": {k: v.to_dict() for k, v in probe_ecosystem_capabilities().items()},
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        if args.require_core and not binfo.get("enter_core_wired", False):
            return 1
        return 0

    if args.cmd == "validate":
        try:
            path = Path(args.study_file)
            if not path.exists():
                print(json.dumps({"valid": False, "errors": [f"File not found: {path}"]}, indent=2))
                return 1
            raw = load_study_manifest_raw(path)
            ok, errs = validate_study_manifest(raw, base_dir=path.parent, check_input_files=False)
            print(
                json.dumps(
                    {"valid": ok, "errors": errs, "schema_version": raw.get("schema_version")},
                    indent=2,
                )
            )
            return 0 if ok else 1
        except (ManifestValidationError, ValueError) as exc:
            print(json.dumps({"valid": False, "errors": [str(exc)]}, indent=2))
            return 1

    if args.cmd == "plan":
        try:
            manifest = validate_and_freeze_manifest(Path(args.study_file), check_input_files=False)
        except (FileNotFoundError, ManifestValidationError, ValueError) as exc:
            print(json.dumps({"status": "INVALID_SPEC", "errors": [str(exc)]}, indent=2))
            return 1
        rplan = plan_study_resources(manifest)
        print(json.dumps(rplan, indent=2))
        return 0

    if args.cmd in {"ingest", "audit-ld", "map", "gene", "prioritize", "pathway", "cellular", "spatial"}:
        try:
            manifest = validate_and_freeze_manifest(Path(args.study_file), check_input_files=False)
        except (FileNotFoundError, ManifestValidationError, ValueError) as exc:
            print(json.dumps({"stage": args.cmd, "status": "INVALID_SPEC", "errors": [str(exc)]}, indent=2))
            return 1
        out_dir = Path(args.out) if args.out else Path(".enter_magma_stage_out") / manifest.study_id
        try:
            res = execute_study(
                manifest,
                out_dir=out_dir,
                allow_synthetic=args.synthetic or manifest.mode == StudyMode.SYNTHETIC_VALIDATION,
            )
        except Exception as exc:
            print(json.dumps({"stage": args.cmd, "status": "FAILED", "error": str(exc)}, indent=2))
            return 1
        print(
            json.dumps(
                {
                    "stage": args.cmd,
                    "status": "COMPLETED",
                    "study_id": res.get("study_id", manifest.study_id),
                    "mode": res.get("execution_mode", manifest.mode.value),
                    "ledger_sha256": res.get("ledger_sha256", ""),
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "run":
        try:
            manifest = validate_and_freeze_manifest(Path(args.study_file), check_input_files=False)
        except (FileNotFoundError, ManifestValidationError, ValueError) as exc:
            print(json.dumps({"status": "INVALID_SPEC", "errors": [str(exc)]}, indent=2))
            return 1
        out_dir = Path(args.out)
        try:
            res = execute_study(
                manifest,
                out_dir=out_dir,
                allow_synthetic=args.synthetic or manifest.mode == StudyMode.SYNTHETIC_VALIDATION,
                resume=args.resume,
            )
        except Exception as exc:
            print(json.dumps({"status": "FAILED", "error": str(exc)}, indent=2))
            return 1
        print(
            json.dumps(
                {
                    "status": "COMPLETED",
                    "mode": res.get("execution_mode", manifest.mode.value),
                    "ledger": str(out_dir / "study_ledger.json"),
                    "companion_html": str(out_dir / "scientific_companion.html"),
                    "ledger_sha256": res.get("ledger_sha256", ""),
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "verify-ledger":
        ledger_path = Path(args.results_dir)
        if ledger_path.is_dir():
            ledger_path = ledger_path / "study_ledger.json"
        data = json.loads(ledger_path.read_text(encoding="utf-8"))
        recorded = data.get("ledger_sha256", "")
        copy = {k: v for k, v in data.items() if k != "ledger_sha256"}
        recomputed = hashlib.sha256(json.dumps(copy, sort_keys=True, default=str).encode("utf-8")).hexdigest()
        matched = bool(recorded) and recorded == recomputed
        print(
            json.dumps(
                {"verified": matched, "recorded_sha256": recorded, "recomputed_sha256": recomputed},
                indent=2,
            )
        )
        return 0 if matched else 1

    if args.cmd == "verify-gates":
        profile = ReleaseProfile(args.profile)
        ref_path = Path(args.reference_artifact) if args.reference_artifact else None
        cal_path = Path(args.calibration_artifact) if args.calibration_artifact else None
        try:
            if args.run_all:
                reports = run_all_gates(
                    profile=profile,
                    reference_artifact=ref_path,
                    calibration_artifact=cal_path,
                )
                summary = summarize_gates(reports, profile=profile)
                summary_dict = summary.to_dict()
                print(json.dumps(summary_dict, indent=2))
                if summary_dict.get("failed_gates"):
                    return 1
                if args.strict and summary_dict.get("open_gates"):
                    return 1
                return 0
            gate_a = run_gate_a_numerical()
            print(json.dumps({"status": gate_a.status.value, "gate_a": gate_a.to_dict()}, indent=2))
            return 0 if gate_a.status == GateStatus.PASSED else 1
        except GateFailure as exc:
            print(json.dumps({"status": "FAILED", "error": str(exc)}, indent=2))
            return 1

    if args.cmd == "lint-ast":
        violations = lint_source_ast_ent225(args.target)
        for v in violations:
            print(f"[{v.rule_id}] {v.severity} {v.location}: {v.message}")
        if violations:
            return 1
        print(f"ENT225+ENT244 AST lint passed: 0 violations in {args.target}")
        return 0

    if args.cmd == "lint-claims":
        ev_map: Optional[dict[str, Any]] = None
        if args.evidence:
            ev_map = json.loads(Path(args.evidence).read_text(encoding="utf-8"))
        violations = lint_document(args.file, evidence=ev_map)
        for v in violations:
            print(f"[{v.rule_id}] {v.severity} {v.location}: {v.message}")
        return 1 if violations else 0

    if args.cmd == "benchmark":
        if args.profile == "negative-controls":
            nc = run_negative_control_suite()
            print(json.dumps({"profile": "negative-controls", **nc}, indent=2))
            return 0 if nc["all_controls_passed"] else 1
        rep_103e = run_study_103e_benchmark()
        ref_cmp = run_analytic_oracle_benchmark()
        print(
            json.dumps(
                {
                    "profile": args.profile,
                    "study_103e": rep_103e.to_dict(),
                    "analytic_oracle_comparison": ref_cmp.to_dict(),
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "calibrate":
        scen_map = {
            "null": "gene_independent_null",
            "correlated": "gene_correlated_null",
            "cellular": "cellular_null",
        }
        out_p = Path(args.out) if args.out else None
        summary = run_null_calibration(scen_map[args.profile], n_simulations=args.n_sim, out_path=out_p)
        print(json.dumps(summary.to_dict(), indent=2))
        return 0

    if args.cmd == "obligations":
        bundle = _load_bundle_file(args.results_dir)
        obs = derive_open_obligations(bundle)
        print(json.dumps({"study_id": bundle.get("study_id", "UNKNOWN"), "obligations": [o.to_dict() for o in obs]}, indent=2))
        return 0

    if args.cmd == "closure":
        bundle = _load_bundle_file(args.results_dir)
        ledger = compute_closure_ledger(bundle)
        print(json.dumps(ledger.to_dict(), indent=2))
        return 0

    if args.cmd == "report":
        res_dir = Path(args.results_dir)
        ledger_path = res_dir / "study_ledger.json" if res_dir.is_dir() else res_dir
        bundle = json.loads(ledger_path.read_text(encoding="utf-8"))
        out_html = (res_dir if res_dir.is_dir() else res_dir.parent) / "scientific_companion.html"
        generate_scientific_companion_html(bundle, output_path=out_html)
        print(json.dumps({"status": "GENERATED", "companion_html": str(out_html)}, indent=2))
        return 0

    if args.cmd == "compare":
        delta = compare_study_bundles(_load_bundle_file(args.baseline), _load_bundle_file(args.candidate))
        print(json.dumps(delta, indent=2))
        return 0

    if args.cmd == "replay":
        src_bundle = _load_bundle_file(args.results_dir)
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_ledger = out_dir / "study_ledger.json"
        out_ledger.write_text(json.dumps(src_bundle, indent=2, sort_keys=True, default=str), encoding="utf-8")
        out_html = out_dir / "scientific_companion.html"
        generate_scientific_companion_html(src_bundle, output_path=out_html)
        print(
            json.dumps(
                {
                    "status": "REPLAYED",
                    "ledger": str(out_ledger),
                    "companion_html": str(out_html),
                    "ledger_sha256": src_bundle.get("ledger_sha256", ""),
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "registry":
        if args.action == "export":
            print(export_registry_markdown())
            return 0
        ok, errs = verify_registry_docs(Path(args.readme))
        print(json.dumps({"verified": ok, "errors": errs}, indent=2))
        return 0 if ok else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
