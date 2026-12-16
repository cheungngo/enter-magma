"""Scientific Claim Linter (ENT221-ENT246) and AST Guard (ENT225 / ENT244)."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class LintViolation:
    """Structured ENTER-SIS 2.1 scientific claim or AST lint violation."""

    rule_id: str
    severity: str
    location: str
    message: str


def lint_claims(claims: Sequence[Mapping[str, Any]]) -> tuple[LintViolation, ...]:
    """Audit structured scientific claims against rules ENT221 through ENT246 (§16)."""
    violations: list[LintViolation] = []
    for idx, c in enumerate(claims):
        cid = str(c.get("claim_id", f"claim_{idx}"))
        ctype = str(c.get("claim_type", "")).lower()

        # ENT221: Causal effector claim from proximity-only MAGMA
        if ctype == "causal_effector":
            if not (bool(c.get("has_credible_set", False)) or bool(c.get("has_eqtl_support", False)) or bool(c.get("has_hic_support", False))):
                violations.append(LintViolation("ENT221", "ERROR", cid, "Causal effector claim from proximity-only MAGMA without credible-set, cis-eQTL, or observed Hi-C support."))

        # ENT222: Pathway enrichment without overlap-aware conditioning
        if ctype == "pathway_enrichment" and not bool(c.get("overlap_aware_conditioned", False)):
            violations.append(LintViolation("ENT222", "ERROR", cid, "Pathway enrichment claim reported without overlap-aware multi-pathway hub-gene conditioning."))

        # ENT223: Global cell-type specificity from a single-organ dataset
        if ctype == "global_cell_type_specificity":
            if int(c.get("n_organs", 1)) < 2 and not bool(c.get("multi_organ_replicated", False)):
                violations.append(LintViolation("ENT223", "ERROR", cid, "Global cell-type specificity claim from a single-organ dataset without multi-organ atlas replication."))

        # ENT224: Convergence score without strict LOCO exclusion
        if ctype in {"pops_convergence", "kpops_convergence", "flames_effector"} and not bool(c.get("loco_enforced", False)):
            violations.append(LintViolation("ENT224", "ERROR", cid, "Convergence score (PoPS/K-PoPS/FLAMES) computed without strict LOCO chromosome exclusion."))

        # ENT225: Silent zero-fill / imputation of missing statistics
        if bool(c.get("zero_imputed_missing", False)):
            violations.append(LintViolation("ENT225", "ERROR", cid, "Silent zero-fill or imputation of missing GWAS SNPs, LD blocks, or eQTL weights violates MISS != 0.0."))

        # ENT226: Spatial spot/region aggregation using Fisher/Stouffer instead of Cauchy
        if ctype == "spatial_region_enrichment":
            agg = str(c.get("aggregation_method", "")).lower()
            if agg in {"fisher", "stouffer"} or ("cauchy" not in agg and "acat" not in agg):
                violations.append(LintViolation("ENT226", "ERROR", cid, f"Spatial spot/region aggregation uses {agg!r} instead of Cauchy combination (acat_array)."))

        # ENT227: Approximation represented as official reference implementation
        if bool(c.get("claimed_official_reference", False)) and str(c.get("implementation_kind", "")).lower() in {"approximation", "heuristic", "native_extension", "experimental"}:
            violations.append(LintViolation("ENT227", "ERROR", cid, "Native approximation or heuristic represented as an official reference implementation."))

        # ENT228: Heuristic interval represented as guaranteed coverage
        if bool(c.get("claimed_guaranteed_coverage", False)) and not bool(c.get("coverage_verified", False)):
            violations.append(LintViolation("ENT228", "ERROR", cid, "Heuristic sensitivity interval represented as guaranteed finite-sample coverage."))

        # ENT229: Missing biological annotation silently converted to zero
        if bool(c.get("missing_annotation_coerced_to_zero", False)):
            violations.append(LintViolation("ENT229", "ERROR", cid, "Missing biological annotation silently converted to observed zero."))

        # ENT230: Relative softmax score represented as calibrated probability
        if bool(c.get("claimed_calibrated_probability", False)) and not bool(c.get("is_calibrated_probability", False)):
            violations.append(LintViolation("ENT230", "ERROR", cid, "Uncalibrated within-locus softmax ranking score represented as a calibrated probability."))

        # ENT231: Singleton candidate represented as certain effector
        if int(c.get("n_candidate_genes", 2)) == 1 and bool(c.get("claimed_certain_effector", False)):
            violations.append(LintViolation("ENT231", "ERROR", cid, "Singleton candidate gene represented as a certain effector without competitive calibration."))

        # ENT232: Unverified LD certificate attached to statistical output
        if bool(c.get("has_ld_certificate", False)) and not bool(c.get("ld_certificate_verified", True)):
            violations.append(LintViolation("ENT232", "ERROR", cid, "Unverified LD certificate attached to statistical output without matrix digest check."))

        # ENT233: Material negative eigenvalues silently clipped
        if bool(c.get("negative_eigenvalues_silently_clipped", False)):
            violations.append(LintViolation("ENT233", "ERROR", cid, "Material negative LD eigenvalues silently clipped without explicit regularization policy."))

        # ENT234: Positional fallback counted as experimental Hi-C
        if bool(c.get("positional_fallback_counted_as_hic", False)):
            violations.append(LintViolation("ENT234", "ERROR", cid, "Positional gene-body/promoter fallback counted as experimental Hi-C contact support."))

        # ENT235: Optimizer failure ignored
        if bool(c.get("optimizer_failed", False)) and bool(c.get("reported_as_valid_fit", False)):
            violations.append(LintViolation("ENT235", "ERROR", cid, "Unconverged optimizer fit reported as a valid parameter estimate."))

        # ENT236: Artificial SE floors generate significance
        if bool(c.get("artificial_se_floor_used", False)):
            violations.append(LintViolation("ENT236", "ERROR", cid, "Artificial standard-error floor used to generate statistical significance."))

        # ENT237: Direct SNP regression represented as S-LDSC
        if bool(c.get("claimed_sldsc", False)) and not bool(c.get("ld_scores_constructed", False)):
            violations.append(LintViolation("ENT237", "ERROR", cid, "Direct SNP-annotation OLS regression represented as Spatial S-LDSC without annotation LD scores."))

        # ENT238: Target genes reused as negative controls
        if int(c.get("target_control_overlap", 0)) > 0:
            violations.append(LintViolation("ENT238", "ERROR", cid, "Target disease genes reused inside the negative-control gene pool."))

        # ENT239: Donor count replaced by cell count
        if bool(c.get("cell_count_used_as_donor_n", False)):
            violations.append(LintViolation("ENT239", "ERROR", cid, "Cell count used as biological replication sample size in place of donor count."))

        # ENT240: Null-model disagreement labeled false positive without ground truth
        if bool(c.get("labeled_false_positive_without_ground_truth", False)):
            violations.append(LintViolation("ENT240", "WARNING", cid, "Null-model disagreement labeled 'false positive' without known simulation ground truth."))

        # ENT241: Minimum permutation probability reported without resolution
        if bool(c.get("permutation_floor_hit", False)) and not bool(c.get("resolution_reported", True)):
            violations.append(LintViolation("ENT241", "WARNING", cid, "Minimum attainable permutation p-value reported without Monte Carlo resolution metadata."))

        # ENT242: FDR converted into ordinary p-value without declared assumptions
        if bool(c.get("fdr_treated_as_pvalue", False)) and not bool(c.get("score_semantics_declared", False)):
            violations.append(LintViolation("ENT242", "ERROR", cid, "Conjunctional/conditional FDR converted into ordinary p-value without declared score semantics."))

        # ENT243: Same numerical result counted as independent software agreement
        if bool(c.get("shared_kernel", False)) and bool(c.get("claimed_independent_agreement", False)):
            violations.append(LintViolation("ENT243", "ERROR", cid, "Shared numerical kernel counted as independent software agreement."))

        # ENT244: Assertion used as release-critical scientific guard
        if bool(c.get("release_gate_uses_assert", False)):
            violations.append(LintViolation("ENT244", "ERROR", cid, "Python assert statement used as a release-critical scientific guard (stripped under python -O)."))

        # ENT245: Documentary manuscript treated as transferred proof
        if bool(c.get("documentary_inspiration_claimed_as_proof", False)):
            violations.append(LintViolation("ENT245", "ERROR", cid, "Documentary mathematical inspiration represented as a transferred genomic proof."))

        # ENT246: Experimental evidence contributes to production adjudication
        if bool(c.get("is_experimental", False)) and bool(c.get("promotes_production_tier", False)):
            violations.append(LintViolation("ENT246", "ERROR", cid, "ADR-005 experimental output allowed to promote production adjudication."))

    return tuple(violations)


def _is_zero_literal(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool) and node.value == 0


def lint_source_ast_ent225(target_path: str | Path) -> tuple[LintViolation, ...]:
    """AST static analyzer enforcing ENT225 (no silent zero-fill / BAR_INCREMENT != 0) & ENT244 (no assert in gates)."""
    root = Path(target_path)
    py_files = [root] if root.is_file() else sorted(root.rglob("*.py"))
    violations: list[LintViolation] = []

    for pf in py_files:
        src = pf.read_text(encoding="utf-8")
        lines = src.splitlines()
        tree = ast.parse(src, filename=str(pf))
        is_gate_module = pf.name in {"gates.py", "cli.py"}

        for node in ast.walk(tree):
            lineno = getattr(node, "lineno", 0)
            if 0 < lineno <= len(lines) and "# ent225: allow" in lines[lineno - 1]:
                continue

            if is_gate_module and isinstance(node, ast.Assert):
                violations.append(
                    LintViolation(
                        rule_id="ENT244",
                        severity="ERROR",
                        location=f"{pf}:{lineno}",
                        message="Release-critical CLI/gate module must use require_gate() instead of Python assert.",
                    )
                )

            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr == "fillna" and node.args and _is_zero_literal(node.args[0]):
                    violations.append(LintViolation("ENT225", "ERROR", f"{pf}:{lineno}", "Forbidden silent fillna(0) detected; use Lifted.missing instead."))
                if attr == "nan_to_num":
                    violations.append(LintViolation("ENT225", "ERROR", f"{pf}:{lineno}", "Forbidden np.nan_to_num() detected; missing/NaN values must remain Lifted.missing."))

            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "BAR_INCREMENT":
                        if not _is_zero_literal(node.value):
                            violations.append(LintViolation("ENT225", "ERROR", f"{pf}:{lineno}", "BAR_INCREMENT must be strictly 0."))

    return tuple(violations)
