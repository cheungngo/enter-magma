"""Scientific Claim Linter (ENT221-ENT226) and AST Zero-Imputation Guard (ENT225)."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class LintViolation:
    """Structured ENTER-SIS 2.0 scientific claim or AST lint violation."""

    rule_id: str
    severity: str
    location: str
    message: str


def lint_claims(claims: Sequence[Mapping[str, Any]]) -> tuple[LintViolation, ...]:
    """Audit structured scientific claims against rules ENT221 through ENT226."""
    violations: list[LintViolation] = []
    for idx, c in enumerate(claims):
        cid = str(c.get("claim_id", f"claim_{idx}"))
        ctype = str(c.get("claim_type", "")).lower()

        # ENT221: Causal effector claim from proximity-only MAGMA without credible-set / eQTL / Hi-C
        if ctype == "causal_effector":
            has_cs = bool(c.get("has_credible_set", False))
            has_eqtl = bool(c.get("has_eqtl_support", False))
            has_hic = bool(c.get("has_hic_support", False))
            if not (has_cs or has_eqtl or has_hic):
                violations.append(
                    LintViolation(
                        rule_id="ENT221",
                        severity="ERROR",
                        location=cid,
                        message="Causal effector claim made solely from proximity-window MAGMA without credible-set, cis-eQTL, or Hi-C support.",
                    )
                )

        # ENT222: Pathway enrichment reported without overlap-aware hub-gene conditioning
        if ctype == "pathway_enrichment":
            if not bool(c.get("overlap_aware_conditioned", False)):
                violations.append(
                    LintViolation(
                        rule_id="ENT222",
                        severity="ERROR",
                        location=cid,
                        message="Pathway enrichment claim reported without overlap-aware multi-pathway hub-gene conditioning.",
                    )
                )

        # ENT223: Global cell-type specificity from a single-organ dataset
        if ctype == "global_cell_type_specificity":
            n_organs = int(c.get("n_organs", 1))
            replicated = bool(c.get("multi_organ_replicated", False))
            if n_organs < 2 and not replicated:
                violations.append(
                    LintViolation(
                        rule_id="ENT223",
                        severity="ERROR",
                        location=cid,
                        message="Global cell-type specificity claim from a single-organ dataset without multi-organ atlas replication.",
                    )
                )

        # ENT224: Convergence score (PoPS/K-PoPS/FLAMES) without strict LOCO exclusion
        if ctype in {"pops_convergence", "kpops_convergence", "flames_effector"}:
            if not bool(c.get("loco_enforced", False)):
                violations.append(
                    LintViolation(
                        rule_id="ENT224",
                        severity="ERROR",
                        location=cid,
                        message="Convergence score (PoPS/K-PoPS/FLAMES) computed without strict LOCO chromosome exclusion.",
                    )
                )

        # ENT225: Silent zero-fill / imputation of missing GWAS SNPs, LD blocks, or eQTL weights
        if bool(c.get("zero_imputed_missing", False)):
            violations.append(
                LintViolation(
                    rule_id="ENT225",
                    severity="ERROR",
                    location=cid,
                    message="Silent zero-fill or imputation of missing GWAS SNPs, LD blocks, or eQTL weights violates MISS != 0.0.",
                )
            )

        # ENT226: Spatial spot/region aggregation using Fisher/Stouffer instead of Cauchy
        if ctype == "spatial_region_enrichment":
            agg = str(c.get("aggregation_method", "")).lower()
            if agg in {"fisher", "stouffer"} or "cauchy" not in agg and "acat" not in agg:
                violations.append(
                    LintViolation(
                        rule_id="ENT226",
                        severity="ERROR",
                        location=cid,
                        message=f"Spatial spot/region aggregation uses {agg!r} instead of Cauchy combination (acat_array) under spatial autocorrelation.",
                    )
                )

    return tuple(violations)


def _is_zero_literal(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool) and node.value == 0


def lint_source_ast_ent225(target_path: str | Path) -> tuple[LintViolation, ...]:
    """AST static analyzer enforcing ENT225 (no silent fillna(0), nan_to_num(nan=0), or BAR_INCREMENT != 0)."""
    root = Path(target_path)
    py_files = [root] if root.is_file() else sorted(root.rglob("*.py"))
    violations: list[LintViolation] = []

    for pf in py_files:
        src = pf.read_text(encoding="utf-8")
        lines = src.splitlines()
        tree = ast.parse(src, filename=str(pf))

        for node in ast.walk(tree):
            # Allow explicit opt-out pragma on a single vetted line
            lineno = getattr(node, "lineno", 0)
            if lineno > 0 and lineno <= len(lines) and "# ent225: allow" in lines[lineno - 1]:
                continue

            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr == "fillna" and node.args and _is_zero_literal(node.args[0]):
                    violations.append(
                        LintViolation(
                            rule_id="ENT225",
                            severity="ERROR",
                            location=f"{pf}:{lineno}",
                            message="Forbidden silent fillna(0) detected; use Lifted.missing instead.",
                        )
                    )
                if attr == "nan_to_num":
                    violations.append(
                        LintViolation(
                            rule_id="ENT225",
                            severity="ERROR",
                            location=f"{pf}:{lineno}",
                            message="Forbidden np.nan_to_num() detected; missing/NaN values must remain Lifted.missing.",
                        )
                    )

            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "BAR_INCREMENT":
                        if not _is_zero_literal(node.value):
                            violations.append(
                                LintViolation(
                                    rule_id="ENT225",
                                    severity="ERROR",
                                    location=f"{pf}:{lineno}",
                                    message="BAR_INCREMENT must be strictly 0.",
                                )
                            )

    return tuple(violations)
