"""Scientific Claim Linter (ENT221-ENT246), Prose Linter (EM-390), Claim Ceilings (EM-391), and AST Guard (EM-381)."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence


class ClaimCeiling(str, Enum):
    """Maximum permissible scientific interpretation ceiling for a result (EM-391)."""

    DESCRIPTIVE = "descriptive"
    ASSOCIATION = "association"
    MODEL_CONDITIONAL = "model_conditional"
    EXPLORATORY = "exploratory"
    PRIORITIZATION = "prioritization"
    REFERENCE_VALIDATED = "reference_validated"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True)
class LintViolation:
    """Structured ENTER-SIS 2.1 scientific claim or AST lint violation."""

    rule_id: str
    severity: str
    location: str
    message: str
    required_evidence: str = ""
    evidence_status: str = ""
    suggestion: str = ""

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def lint_structured_claims(claims: Sequence[Mapping[str, Any]]) -> tuple[LintViolation, ...]:
    """Audit structured scientific claims against rules ENT221 through ENT246 (§16)."""
    violations: list[LintViolation] = []
    for idx, c in enumerate(claims):
        cid = str(c.get("claim_id", f"claim_{idx}"))
        ctype = str(c.get("claim_type", "")).lower()

        if ctype == "causal_effector":
            if not (bool(c.get("has_credible_set", False)) or bool(c.get("has_eqtl_support", False)) or bool(c.get("has_hic_support", False))):
                violations.append(LintViolation("ENT221", "ERROR", cid, "Causal effector claim from proximity-only MAGMA without credible-set, cis-eQTL, or observed Hi-C support."))

        if ctype == "pathway_enrichment" and not bool(c.get("overlap_aware_conditioned", False)):
            violations.append(LintViolation("ENT222", "ERROR", cid, "Pathway enrichment claim reported without overlap-aware multi-pathway hub-gene conditioning."))

        if ctype == "global_cell_type_specificity":
            if int(c.get("n_organs", 1)) < 2 and not bool(c.get("multi_organ_replicated", False)):
                violations.append(LintViolation("ENT223", "ERROR", cid, "Global cell-type specificity claim from a single-organ dataset without multi-organ atlas replication."))

        if ctype in {"pops_convergence", "kpops_convergence", "flames_effector"} and not bool(c.get("loco_enforced", False)):
            violations.append(LintViolation("ENT224", "ERROR", cid, "Convergence score (PoPS/K-PoPS/FLAMES) computed without strict LOCO chromosome exclusion."))

        if bool(c.get("zero_imputed_missing", False)):
            violations.append(LintViolation("ENT225", "ERROR", cid, "Silent zero-fill or imputation of missing GWAS SNPs, LD blocks, or eQTL weights violates MISS != 0.0."))

        if ctype == "spatial_region_enrichment":
            agg = str(c.get("aggregation_method", "")).lower()
            if agg in {"fisher", "stouffer"} or ("cauchy" not in agg and "acat" not in agg):
                violations.append(LintViolation("ENT226", "ERROR", cid, f"Spatial spot/region aggregation uses {agg!r} instead of Cauchy combination (acat_array)."))

        if bool(c.get("claimed_official_reference", False)) and str(c.get("implementation_kind", "")).lower() in {"approximation", "heuristic", "native_extension", "experimental"}:
            violations.append(LintViolation("ENT227", "ERROR", cid, "Native approximation or heuristic represented as an official reference implementation."))

        if bool(c.get("claimed_guaranteed_coverage", False)) and not bool(c.get("coverage_verified", False)):
            violations.append(LintViolation("ENT228", "ERROR", cid, "Heuristic sensitivity interval represented as guaranteed finite-sample coverage."))

        if bool(c.get("missing_annotation_coerced_to_zero", False)):
            violations.append(LintViolation("ENT229", "ERROR", cid, "Missing biological annotation silently converted to observed zero."))

        if bool(c.get("claimed_calibrated_probability", False)) and not bool(c.get("is_calibrated_probability", False)):
            violations.append(LintViolation("ENT230", "ERROR", cid, "Uncalibrated within-locus softmax ranking score represented as a calibrated probability."))

        if int(c.get("n_candidate_genes", 2)) == 1 and bool(c.get("claimed_certain_effector", False)):
            violations.append(LintViolation("ENT231", "ERROR", cid, "Singleton candidate gene represented as a certain effector without competitive calibration."))

        if bool(c.get("has_ld_certificate", False)) and not bool(c.get("ld_certificate_verified", True)):
            violations.append(LintViolation("ENT232", "ERROR", cid, "Unverified LD certificate attached to statistical output without matrix digest check."))

        if bool(c.get("negative_eigenvalues_silently_clipped", False)):
            violations.append(LintViolation("ENT233", "ERROR", cid, "Material negative LD eigenvalues silently clipped without explicit regularization policy."))

        if bool(c.get("positional_fallback_counted_as_hic", False)):
            violations.append(LintViolation("ENT234", "ERROR", cid, "Positional gene-body/promoter fallback counted as experimental Hi-C contact support."))

        if bool(c.get("optimizer_failed", False)) and bool(c.get("reported_as_valid_fit", False)):
            violations.append(LintViolation("ENT235", "ERROR", cid, "Unconverged optimizer fit reported as a valid parameter estimate."))

        if bool(c.get("artificial_se_floor_used", False)):
            violations.append(LintViolation("ENT236", "ERROR", cid, "Artificial standard-error floor used to generate statistical significance."))

        if bool(c.get("claimed_sldsc", False)) and not bool(c.get("ld_scores_constructed", False)):
            violations.append(LintViolation("ENT237", "ERROR", cid, "Direct SNP-annotation OLS regression represented as Spatial S-LDSC without annotation LD scores."))

        if int(c.get("target_control_overlap", 0)) > 0:
            violations.append(LintViolation("ENT238", "ERROR", cid, "Target disease genes reused inside the negative-control gene pool."))

        if bool(c.get("cell_count_used_as_donor_n", False)):
            violations.append(LintViolation("ENT239", "ERROR", cid, "Cell count used as biological replication sample size in place of donor count."))

        if bool(c.get("labeled_false_positive_without_ground_truth", False)):
            violations.append(LintViolation("ENT240", "WARNING", cid, "Null-model disagreement labeled 'false positive' without known simulation ground truth."))

        if bool(c.get("permutation_floor_hit", False)) and not bool(c.get("resolution_reported", True)):
            violations.append(LintViolation("ENT241", "WARNING", cid, "Minimum attainable permutation p-value reported without Monte Carlo resolution metadata."))

        if bool(c.get("fdr_treated_as_pvalue", False)) and not bool(c.get("score_semantics_declared", False)):
            violations.append(LintViolation("ENT242", "ERROR", cid, "Conjunctional/conditional FDR converted into ordinary p-value without declared score semantics."))

        if bool(c.get("shared_kernel", False)) and bool(c.get("claimed_independent_agreement", False)):
            violations.append(LintViolation("ENT243", "ERROR", cid, "Shared numerical kernel counted as independent software agreement."))

        if bool(c.get("release_gate_uses_assert", False)):
            violations.append(LintViolation("ENT244", "ERROR", cid, "Python assert statement used as a release-critical scientific guard (stripped under python -O)."))

        if bool(c.get("documentary_inspiration_claimed_as_proof", False)):
            violations.append(LintViolation("ENT245", "ERROR", cid, "Documentary mathematical inspiration represented as a transferred genomic proof."))

        if bool(c.get("is_experimental", False)) and bool(c.get("promotes_production_tier", False)):
            violations.append(LintViolation("ENT246", "ERROR", cid, "ADR-005 experimental output allowed to promote production adjudication."))

    return tuple(violations)


# Backward-compatible alias
lint_claims = lint_structured_claims


_NEGATION_PREFIX = re.compile(
    r"\b(?:not|never|no|without|neither|nor|cannot|can't|does\s+not|do\s+not|did\s+not|"
    r"is\s+not|are\s+not|remains?\s+unverified|unverified|refrains?\s+from|fails?\s+to|not\s+a)\b",
    re.IGNORECASE,
)

_PROSE_RULES: tuple[tuple[str, re.Pattern[str], str, str, str], ...] = (
    (
        "CLAIM_REFERENCE_EQUIVALENCE",
        re.compile(r"\b(?:equivalent\s+to\s+official\s+(?:MAGMA|GCTA|FLAMES|PoPS|scDRS|gsMap)|official\s+(?:MAGMA|GCTA)\s+equivalence)\b", re.IGNORECASE),
        "reference_parity_artifact",
        "gate_c_passed",
        "Describe the implementation as native and unverified unless a Gate C parity artifact passed.",
    ),
    (
        "CLAIM_GUARANTEED_COVERAGE",
        re.compile(r"\b(?:guarantees?\s+(?:finite[- ]sample\s+)?coverage|guaranteed\s+coverage)\b", re.IGNORECASE),
        "coverage_verification_artifact",
        "ld_coverage_verified",
        "State that sensitivity intervals are heuristic until finite-sample coverage is verified.",
    ),
    (
        "CLAIM_CALIBRATED_POSTERIOR",
        re.compile(r"\bcalibrated\s+posterior\s+probabilit(?:y|ies)\b", re.IGNORECASE),
        "posterior_calibration_artifact",
        "effector_probability_calibrated",
        "Describe within-locus scores as relative rankings unless held-out calibration is verified.",
    ),
    (
        "CLAIM_INDEPENDENT_REPLICATION",
        re.compile(r"\bindependent\s+(?:GWAS\s+)?replication\b", re.IGNORECASE),
        "distinct_gwas_sources>=2",
        "independent_gwas_replicated",
        "Confirm at least two distinct primary GWAS sources in the evidence dependency graph.",
    ),
    (
        "CLAIM_ALL_GATES_PASSED",
        re.compile(r"\ball\s+release\s+gates\s+passed\b", re.IGNORECASE),
        "release_ready_gates",
        "all_gates_passed",
        "Report exact gate counts and open gates whenever any gate is NOT_RUN or FAILED.",
    ),
    (
        "CLAIM_SLDSC_ENRICHMENT",
        re.compile(r"\b(?:spatial\s+)?S-LDSC\s+enrichment\b", re.IGNORECASE),
        "spatial_sldsc_witness",
        "spatial_sldsc_verified",
        "Verify that annotation-specific LD scores and block jackknife SE were executed.",
    ),
    (
        "CLAIM_CAUSAL_GENE",
        re.compile(r"\b(?:proven|confirmed)\s+causal\s+gene\b", re.IGNORECASE),
        "causal_evidence_bundle",
        "causal_evidence_verified",
        "Use genetic association or prioritization language unless causal evidence is attached.",
    ),
)


def _evidence_satisfies(evidence: Mapping[str, Any] | None, key: str) -> bool:
    if not evidence:
        return False
    if key == "gate_c_passed":
        gates = evidence.get("gates", {})
        return isinstance(gates, Mapping) and isinstance(gates.get("C"), Mapping) and gates["C"].get("status") == "PASSED"
    if key == "all_gates_passed":
        return bool(evidence.get("release_ready", False))
    if key == "independent_gwas_replicated":
        return int(evidence.get("n_independent_gwas_sources", 1)) >= 2
    return bool(evidence.get(key, False))


def _is_negated_or_quoted(line: str, match_start: int, match_end: int) -> bool:
    """Detect negation immediately preceding a phrase or explicit quotation/example framing (EM-390)."""
    prefix = line[max(0, match_start - 48) : match_start]
    if _NEGATION_PREFIX.search(prefix):
        return True
    suffix = line[match_end : min(len(line), match_end + 36)]
    if re.search(r"\b(?:remains?\s+unverified|is\s+not\s+established|unverified|not\s+supported)\b", suffix, re.IGNORECASE):
        return True
    # Inside straight or curly quotes on the same line (e.g. quoting a forbidden phrase)
    before_quotes = line[:match_start].count('"')
    if before_quotes % 2 == 1:
        return True
    return False


def lint_prose_claims(
    text: str,
    *,
    location: str = "<text>",
    evidence: Mapping[str, Any] | None = None,
) -> tuple[LintViolation, ...]:
    """Lint Markdown or plain-text scientific prose with negation & quotation awareness (EM-390)."""
    violations: list[LintViolation] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("```"):
            continue
        for rule_id, pattern, req_ev, ev_key, suggestion in _PROSE_RULES:
            if _evidence_satisfies(evidence, ev_key):
                continue
            for m in pattern.finditer(line):
                if _is_negated_or_quoted(line, m.start(), m.end()):
                    continue
                violations.append(
                    LintViolation(
                        rule_id=rule_id,
                        severity="ERROR",
                        location=f"{location}:{lineno}",
                        message=f"Unsupported prose claim: {m.group(0)!r}",
                        required_evidence=req_ev,
                        evidence_status="NOT_VERIFIED",
                        suggestion=suggestion,
                    )
                )
    return tuple(violations)


def lint_document(
    path: str | Path,
    *,
    evidence: Mapping[str, Any] | None = None,
) -> tuple[LintViolation, ...]:
    """Universal claim linter dispatcher supporting .json, .jsonl, .md, and .txt (EM-390)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Document not found: {p}")
    raw = p.read_text(encoding="utf-8")
    suffix = p.suffix.lower()

    if suffix == ".json":
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return lint_structured_claims(parsed)
        if isinstance(parsed, dict):
            if "claims" in parsed and isinstance(parsed["claims"], list):
                return lint_structured_claims(parsed["claims"])
            return lint_structured_claims([parsed])
        raise ValueError(f"Unsupported JSON claim payload in {p}")

    if suffix == ".jsonl":
        records = [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
        return lint_structured_claims(records)

    return lint_prose_claims(raw, location=str(p), evidence=evidence)


def _is_zero_literal(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool) and node.value == 0


def _contains_isnan_call(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Attribute) and sub.func.attr == "isnan":
                return True
            if isinstance(sub.func, ast.Name) and sub.func.id == "isnan":
                return True
    return False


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
                if attr == "where" and len(node.args) >= 3 and _contains_isnan_call(node.args[0]) and _is_zero_literal(node.args[1]):
                    violations.append(LintViolation("ENT225", "ERROR", f"{pf}:{lineno}", "Forbidden np.where(isnan(...), 0.0, ...) zero-imputation detected; preserve Lifted.missing."))

            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "BAR_INCREMENT":
                        if not _is_zero_literal(node.value):
                            violations.append(LintViolation("ENT225", "ERROR", f"{pf}:{lineno}", "BAR_INCREMENT must be strictly 0."))

    return tuple(violations)
