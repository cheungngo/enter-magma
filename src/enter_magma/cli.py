"""Command-line interface for enter-magma (version, lint-ast, lint-claims, verify-gates)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from enter_magma import MIN_ENTER_CORE_VERSION, SIS_VERSION, __version__, backend_info
from enter_magma.audit.claim_linter import lint_claims, lint_source_ast_ent225
from enter_magma.contracts.schemas import DatumType, GenomeBuild, ImportedDatumCertificate
from enter_magma.gene.engine import mbat_combo_gene_test
from enter_magma.pathway.overlap_null import overlap_aware_pathway_test


def _cmd_version() -> int:
    info = {
        "package": "enter-magma",
        "version": __version__,
        "sis_version": SIS_VERSION,
        "min_enter_core_version": MIN_ENTER_CORE_VERSION,
        "backend": backend_info(),
    }
    print(json.dumps(info, indent=2))
    return 0


def _cmd_lint_ast(path: str) -> int:
    violations = lint_source_ast_ent225(path)
    if violations:
        for v in violations:
            print(f"[{v.rule_id}] {v.location}: {v.message}", file=sys.stderr)
        return 1
    print(f"ENT225 AST lint passed with 0 violations on {path}")
    return 0


def _cmd_lint_claims(json_path: str) -> int:
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    claims = data if isinstance(data, list) else data.get("claims", [])
    violations = lint_claims(claims)
    if violations:
        for v in violations:
            print(f"[{v.rule_id}] {v.location}: {v.message}", file=sys.stderr)
        return 1
    print(f"ENT221-ENT226 claim lint passed with 0 violations on {json_path}")
    return 0


def _cmd_verify_gates() -> int:
    # Gate A synthetic check 1: Haplotype masking recovery (mBAT-combo << MAGMA-mean)
    R = np.array([[1.0, 0.85], [0.85, 1.0]])
    beta_std = np.array([15.0, -15.0])
    z = R @ beta_std
    cert = ImportedDatumCertificate.from_array(
        R,
        datum_type=DatumType.LD_MATRIX,
        genome_build=GenomeBuild.GRCH38,
        source_uri="synthetic://gate_a_masking",
        n_samples=503,
        ancestry="EUR",
    )
    res = mbat_combo_gene_test("GENE_MASK", "chr1", z, R, ld_certificate=cert, n_ld=503)
    assert res.mbat_combo_p.value < 1e-10 and res.mbat_combo_p.value < res.magma_mean_p.value * 1e-6

    # Gate A synthetic check 2: Hub-gene overlap inflation control
    rng = np.random.default_rng(7)
    gene_z = {f"G{i}": float(rng.normal(0.0, 1.0)) for i in range(200)}
    gene_z["HUB_GENE"] = 12.0
    pathways = {f"P{k}": ["HUB_GENE"] + [f"G{(k * 3 + j) % 200}" for j in range(9)] for k in range(40)}
    report = overlap_aware_pathway_test(gene_z, pathways, alpha=0.05, n_permutations=120, seed=7)
    assert report.overlap_aware_significant <= report.naive_significant

    print("Gate A synthetic verification PASSED (haplotype masking + hub-gene overlap null).")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="enter-magma", description="ENTER-SIS 2.0 MAGMA/mBAT-combo/FLAMES/GSA-MiXeR/scDRS/gsMap CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("version", help="Print package version and ENTER-SIS 2.0 backend status")

    p_ast = sub.add_parser("lint-ast", help="Run ENT225 zero-imputation AST linter")
    p_ast.add_argument("path", help="File or directory to inspect")

    p_claims = sub.add_parser("lint-claims", help="Run ENT221-ENT226 scientific claim linter on a JSON file")
    p_claims.add_argument("json_path", help="Path to JSON claim list")

    sub.add_parser("verify-gates", help="Run Gate A synthetic ground-truth verification checks")

    args = parser.parse_args(argv)
    if args.command == "version":
        return _cmd_version()
    if args.command == "lint-ast":
        return _cmd_lint_ast(args.path)
    if args.command == "lint-claims":
        return _cmd_lint_claims(args.json_path)
    if args.command == "verify-gates":
        return _cmd_verify_gates()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
