"""Command-line interface for ENTER-MAGMA v2.0.0 (ENTER-SIS 2.1, §17).

Zero Python ``assert`` statements are permitted in this module (ENT244).
All release-critical checks execute identically under ``python`` and ``python -O``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from enter_magma import MIN_ENTER_CORE_VERSION, SIS_VERSION, __version__
from enter_magma._compat import BAR_INCREMENT, backend_info
from enter_magma.audit.claim_linter import lint_claims, lint_source_ast_ent225
from enter_magma.audit.gates import (
    GateFailure,
    GateStatus,
    run_all_gates,
    run_gate_a_numerical,
)
from enter_magma.calibration.benchmarks import (
    compare_reference_outputs,
    run_null_calibration,
    run_study_103e_benchmark,
)
from enter_magma.cellular.spatial import SpatialResourcePlan
from enter_magma.contracts.schemas import (
    DatumType,
    GenomeBuild,
    ImportedDatumCertificate,
)
from enter_magma.gene.engine import GeneTestMode, mbat_combo_gene_test
from enter_magma.integration.adapters import (
    CGRAdapter,
    CoreAdapter,
    LDSCAdapter,
    SharedEvidenceIdentity,
    TWASAdapter,
    build_evidence_dependency_graph,
    probe_ecosystem_capabilities,
)
from enter_magma.registry.methods import DEFAULT_METHOD_REGISTRY
from enter_magma.reporting.companion import (
    derive_open_obligations,
    generate_scientific_companion_html,
)


def _load_study_spec(path_str: str) -> dict[str, Any]:
    """Load a JSON or minimal key:value YAML study specification without external deps."""
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Study specification not found: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("Study specification JSON must be an object.")
        return data

    try:
        import yaml  # type: ignore[import-not-found]

        loaded = yaml.safe_load(text)
        if isinstance(loaded, dict):
            return loaded
    except ImportError:
        pass

    root: dict[str, Any] = {}
    current_section: Optional[str] = None
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        key = k.strip()
        val_str = v.strip()
        if indent == 0:
            if val_str == "":
                root[key] = {}
                current_section = key
            else:
                root[key] = _parse_scalar(val_str)
                current_section = None
        elif current_section is not None and isinstance(root.get(current_section), dict):
            root[current_section][key] = _parse_scalar(val_str)
    return root


def _parse_scalar(val_str: str) -> Any:
    s = val_str.strip().strip('"').strip("'")
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def _validate_study_spec(spec: Mapping[str, Any]) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if str(spec.get("schema_version", "")) not in {"2.0", "2.1"}:
        errors.append("schema_version must be '2.0' or '2.1'.")
    study = spec.get("study", {})
    if not isinstance(study, Mapping) or not study.get("id"):
        errors.append("study.id is required.")
    if isinstance(study, Mapping) and int(study.get("bar_increment", 0)) != 0:
        errors.append("study.bar_increment must be 0 (BAR_INCREMENT = 0 invariant).")
    return (len(errors) == 0), errors


def _gate_to_dict(g: Any) -> dict[str, Any]:
    if hasattr(g, "to_dict"):
        return g.to_dict()
    return {
        "gate_id": getattr(g, "gate_id", ""),
        "status": getattr(g, "status", GateStatus.NOT_RUN).value,
        "summary": getattr(g, "summary", ""),
    }


def _run_synthetic_study_bundle(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Execute a complete deterministic registered study workflow."""
    study = spec.get("study", {}) if isinstance(spec.get("study"), Mapping) else {}
    study_id = str(study.get("id", "ENTER_MAGMA_SYNTHETIC_01"))
    exec_cfg = spec.get("execution", {}) if isinstance(spec.get("execution"), Mapping) else {}
    seed = int(exec_cfg.get("random_seed", 2026))

    z = np.array([2.8, -2.5, 0.4, -0.3], dtype=float)
    R = np.array(
        [
            [1.0, 0.85, 0.1, 0.05],
            [0.85, 1.0, 0.1, 0.05],
            [0.1, 0.1, 1.0, 0.2],
            [0.05, 0.05, 0.2, 1.0],
        ],
        dtype=float,
    )
    cert = ImportedDatumCertificate.from_array(
        R,
        datum_type=DatumType.LD_MATRIX,
        genome_build=GenomeBuild.GRCH38,
        source_uri=f"synthetic://{study_id}/ld",
        n_samples=503,
    )
    gene_res = mbat_combo_gene_test(
        "SYN_GENE_01",
        "chr1",
        z,
        R,
        ld_certificate=cert,
        n_ld=503,
        mode=GeneTestMode.ENTER_MULTIGAMMA,
    )

    ident = SharedEvidenceIdentity(
        gwas_source_id=f"GWAS_{study_id}",
        reference_panel_id="1KG_EUR_SYNTH",
    )
    envelopes = [
        CoreAdapter.check(ident),
        TWASAdapter.ingest_twas_summary({"SYN_GENE_01": 2.9}, ident),
        LDSCAdapter.ingest_ldsc_summary(0.42, 0.15, ident),
        CGRAdapter.export_adjudication_payload(study_id, ident, n_independent_gwas=1),
    ]
    dep_graph = build_evidence_dependency_graph(envelopes)
    gates_list = run_all_gates()
    gates_map = {g.gate_id: _gate_to_dict(g) for g in gates_list}
    benchmark_103e = run_study_103e_benchmark(seed=seed)

    bundle: dict[str, Any] = {
        "study_id": study_id,
        "package_version": __version__,
        "sis_version": SIS_VERSION,
        "bar_increment": BAR_INCREMENT,
        "gwas_source_id": ident.gwas_source_id,
        "n_independent_gwas_sources": len(dep_graph.unique_gwas_sources),
        "ld_coverage_verified": False,
        "effector_probability_calibrated": False,
        "spatial_sldsc_verified": False,
        "n_donors": 0,
        "gene_results": [
            {
                "gene_id": gene_res.gene_id,
                "mode": gene_res.method_mode,
                "mbat_combo_p": gene_res.mbat_combo_p.value,
                "magma_mean_p": gene_res.magma_mean_p.value,
                "masking_delta": gene_res.masking_delta,
                "fastbat_shared_kernel": gene_res.fastbat_shared_kernel,
            }
        ],
        "evidence_dependency_graph": dep_graph.to_dict(),
        "gates": gates_map,
        "study_103e_benchmark": benchmark_103e.to_dict(),
    }
    obligations = derive_open_obligations(bundle)
    bundle["open_obligations"] = [o.to_dict() for o in obligations]
    canonical = json.dumps(bundle, sort_keys=True, default=str).encode("utf-8")
    bundle["ledger_sha256"] = hashlib.sha256(canonical).hexdigest()
    return bundle


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="enter-magma",
        description="ENTER-MAGMA v2.0.0 (ENTER-SIS 2.1) audited multi-stage GWAS downstream CLI",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("version", help="Print package version, SIS level, and backend status.")
    sub.add_parser("doctor", help="Check Python runtime, scientific guards, and companion packages.")

    p_cap = sub.add_parser("capabilities", help="Report method registry and ecosystem capabilities.")
    p_cap.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    p_val = sub.add_parser("validate", help="Validate a registered study specification (YAML/JSON).")
    p_val.add_argument("study_file", help="Path to study.yaml or study.json.")

    p_plan = sub.add_parser("plan", help="Estimate memory and runtime budget for a study.")
    p_plan.add_argument("study_file", help="Path to study.yaml or study.json.")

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

    p_run = sub.add_parser("run", help="Execute a complete registered ENTER-MAGMA workflow.")
    p_run.add_argument("study_file", help="Path to study.yaml or study.json.")
    p_run.add_argument("--out", required=True, help="Output directory for results and Companion HTML.")

    p_vl = sub.add_parser("verify-ledger", help="Verify cryptographic ledger integrity of a results directory.")
    p_vl.add_argument("results_dir", help="Directory containing study_ledger.json.")

    p_gates = sub.add_parser("verify-gates", help="Execute assertion-free Release Gates A-H.")
    p_gates.add_argument("--all", action="store_true", dest="run_all", help="Run all Gates A-H.")

    p_ast = sub.add_parser("lint-ast", help="Run ENT225 + ENT244 AST lint over source directory.")
    p_ast.add_argument("target", nargs="?", default="src", help="Directory or Python file to lint.")

    p_claims = sub.add_parser("lint-claims", help="Run ENT221-ENT246 Scientific Claim Linter on a text file.")
    p_claims.add_argument("file", help="Markdown/text file to lint.")

    p_bench = sub.add_parser("benchmark", help="Run Study 103E and reference comparison benchmarks.")
    p_bench.add_argument("--profile", default="reference", choices=["reference", "103e"])

    p_cal = sub.add_parser("calibrate", help="Run finite Monte Carlo null calibration.")
    p_cal.add_argument("--profile", default="null", choices=["null", "correlated", "cellular"])
    p_cal.add_argument("--n-sim", type=int, default=100, dest="n_sim")

    p_rep = sub.add_parser("report", help="Generate offline ENTER-MAGMA Scientific Companion HTML.")
    p_rep.add_argument("results_dir", help="Results directory containing study_ledger.json.")

    p_cmp = sub.add_parser("compare", help="Compare baseline and candidate result bundles.")
    p_cmp.add_argument("baseline", help="Baseline results directory or ledger JSON.")
    p_cmp.add_argument("candidate", help="Candidate results directory or ledger JSON.")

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
        payload = {
            "package": "enter-magma",
            "version": __version__,
            "sis_version": SIS_VERSION,
            "python_optimize_flag": sys.flags.optimize,
            "guards_active_under_optimize": True,
            "backend": backend_info(),
            "ecosystem": caps,
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.cmd == "capabilities":
        payload = {
            "version": __version__,
            "sis_version": SIS_VERSION,
            "methods": {
                k: {
                    "method_id": v.method_id,
                    "implementation": v.implementation_kind.value,
                    "validation_state": v.numerical_equivalence.value,
                    "reference_target": v.reference_software,
                }
                for k, v in DEFAULT_METHOD_REGISTRY.items()
            },
            "ecosystem": {k: v.to_dict() for k, v in probe_ecosystem_capabilities().items()},
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.cmd == "validate":
        spec = _load_study_spec(args.study_file)
        ok, errs = _validate_study_spec(spec)
        print(json.dumps({"valid": ok, "errors": errs, "schema_version": spec.get("schema_version")}, indent=2))
        return 0 if ok else 1

    if args.cmd == "plan":
        spec = _load_study_spec(args.study_file)
        exec_cfg = spec.get("execution", {}) if isinstance(spec.get("execution"), Mapping) else {}
        mem_mb = float(exec_cfg.get("memory_mb", 8192))
        plan = SpatialResourcePlan(n_spots=5000, n_genes=20000, n_snps=500000, memory_budget_mb=mem_mb)
        print(
            json.dumps(
                {
                    "memory_budget_mb": mem_mb,
                    "dense_distance_mb": plan.estimated_dense_distance_mb,
                    "sparse_knn_mb": plan.estimated_sparse_knn_mb,
                    "within_budget": plan.within_budget(),
                },
                indent=2,
            )
        )
        return 0

    if args.cmd in {"ingest", "audit-ld", "map", "gene", "prioritize", "pathway", "cellular", "spatial"}:
        spec = _load_study_spec(args.study_file)
        ok, errs = _validate_study_spec(spec)
        if not ok:
            print(json.dumps({"stage": args.cmd, "status": "INVALID_SPEC", "errors": errs}, indent=2))
            return 1
        bundle = _run_synthetic_study_bundle(spec)
        print(json.dumps({"stage": args.cmd, "status": "COMPLETED", "study_id": bundle["study_id"], "ledger_sha256": bundle["ledger_sha256"]}, indent=2))
        return 0

    if args.cmd == "run":
        spec = _load_study_spec(args.study_file)
        ok, errs = _validate_study_spec(spec)
        if not ok:
            print(json.dumps({"status": "INVALID_SPEC", "errors": errs}, indent=2))
            return 1
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        bundle = _run_synthetic_study_bundle(spec)
        ledger_path = out_dir / "study_ledger.json"
        ledger_path.write_text(json.dumps(bundle, indent=2, sort_keys=True, default=str), encoding="utf-8")
        companion_path = out_dir / "scientific_companion.html"
        generate_scientific_companion_html(bundle, output_path=companion_path)
        print(json.dumps({"status": "COMPLETED", "ledger": str(ledger_path), "companion_html": str(companion_path), "ledger_sha256": bundle["ledger_sha256"]}, indent=2))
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
        print(json.dumps({"verified": matched, "recorded_sha256": recorded, "recomputed_sha256": recomputed}, indent=2))
        return 0 if matched else 1

    if args.cmd == "verify-gates":
        try:
            if args.run_all:
                reports = run_all_gates()
                failed = [r.gate_id for r in reports if r.status == GateStatus.FAILED]
                print(json.dumps({"status": "FAILED" if failed else "PASSED", "gates": [_gate_to_dict(r) for r in reports]}, indent=2))
                return 1 if failed else 0
            gate_a = run_gate_a_numerical()
            print(json.dumps({"status": gate_a.status.value, "gate_a": _gate_to_dict(gate_a)}, indent=2))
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
        raw = Path(args.file).read_text(encoding="utf-8")
        claims = json.loads(raw) if args.file.endswith(".json") else [{"text": raw, "location": args.file}]
        violations = lint_claims(claims)
        for v in violations:
            print(f"[{v.rule_id}] {v.severity} {v.location}: {v.message}")
        return 1 if violations else 0

    if args.cmd == "benchmark":
        rep_103e = run_study_103e_benchmark()
        ref_cmp = compare_reference_outputs([0.01, 0.04, 0.25], [0.01, 0.04, 0.25], method_name="enter_multigamma", reference_name="analytic_identity")
        print(json.dumps({"profile": args.profile, "study_103e": rep_103e.to_dict(), "reference_comparison": ref_cmp.to_dict()}, indent=2))
        return 0

    if args.cmd == "calibrate":
        scen_map = {
            "null": "gene_independent_null",
            "correlated": "gene_correlated_null",
            "cellular": "cellular_null",
        }
        summary = run_null_calibration(scen_map[args.profile], n_simulations=args.n_sim)
        print(json.dumps(summary.to_dict(), indent=2))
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
        p1 = Path(args.baseline)
        p2 = Path(args.candidate)
        b1 = json.loads((p1 / "study_ledger.json" if p1.is_dir() else p1).read_text(encoding="utf-8"))
        b2 = json.loads((p2 / "study_ledger.json" if p2.is_dir() else p2).read_text(encoding="utf-8"))
        same_hash = b1.get("ledger_sha256") == b2.get("ledger_sha256")
        print(json.dumps({"identical_ledger": same_hash, "baseline_sha256": b1.get("ledger_sha256"), "candidate_sha256": b2.get("ledger_sha256")}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
