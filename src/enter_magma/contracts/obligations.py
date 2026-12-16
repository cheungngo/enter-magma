"""Typed scientific obligations and ENTER-inspired Scientific Closure Ledger (EM-371 to EM-380)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

from enter_magma._compat import BAR_INCREMENT


class ObligationKind(str, Enum):
    """Distinct classification of open scientific obligations (EM-372)."""

    EMPIRICAL_CHECK = "empirical_check"
    PARITY_OBLIGATION = "parity_obligation"
    STATISTICAL_CONJECTURE = "statistical_conjecture"
    EXPERIMENTAL_HYPOTHESIS = "experimental_hypothesis"


class ObligationStatus(str, Enum):
    """Lifecycle state machine for scientific obligations (EM-373)."""

    OPEN = "OPEN"
    BLOCKED = "BLOCKED"
    READY_TO_TEST = "READY_TO_TEST"
    UNDER_EVALUATION = "UNDER_EVALUATION"
    INCONCLUSIVE = "INCONCLUSIVE"
    SATISFIED_WITHIN_SCOPE = "SATISFIED_WITHIN_SCOPE"
    REFUTED = "REFUTED"
    REOPENED = "REOPENED"


@dataclass(frozen=True)
class ScientificObligation:
    """Typed scientific obligation record (EM-372/EM-373)."""

    obligation_id: str
    kind: ObligationKind
    statement: str
    status: ObligationStatus
    required_evidence: tuple[str, ...]
    existing_evidence: tuple[str, ...] = ()
    blocked_by: tuple[str, ...] = ()
    closure_rule: str = ""
    affected_claims: tuple[str, ...] = ()
    promotable: bool = False

    def reopen(self, reason: str) -> ScientificObligation:
        """Transition SATISFIED_WITHIN_SCOPE -> REOPENED when code/reference/scope changes."""
        return ScientificObligation(
            obligation_id=self.obligation_id,
            kind=self.kind,
            statement=self.statement,
            status=ObligationStatus.REOPENED,
            required_evidence=self.required_evidence,
            existing_evidence=self.existing_evidence,
            blocked_by=self.blocked_by + (reason,),
            closure_rule=self.closure_rule,
            affected_claims=self.affected_claims,
            promotable=False,
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["kind"] = self.kind.value
        d["status"] = self.status.value
        d["required_evidence"] = list(self.required_evidence)
        d["existing_evidence"] = list(self.existing_evidence)
        d["blocked_by"] = list(self.blocked_by)
        d["affected_claims"] = list(self.affected_claims)
        return d


@dataclass(frozen=True)
class ClosureMeter:
    """One non-aggregated validation dimension with explicit numerator/denominator (EM-371)."""

    dimension: str
    completed: int
    required: int
    status: str
    reason_open: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ClosureLedger:
    """Three-axis Scientific Closure Ledger separating software, method, and study evidence (EM-371)."""

    meters: tuple[ClosureMeter, ...]
    software_readiness: str
    method_validation: str
    study_evidence: str
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "meters": [m.to_dict() for m in self.meters],
            "software_readiness": self.software_readiness,
            "method_validation": self.method_validation,
            "study_evidence": self.study_evidence,
            "biological_evidence_upgrade": "NONE",
            "bar_increment": self.bar_increment,
        }


def compute_closure_ledger(study_bundle: Mapping[str, Any]) -> ClosureLedger:
    """Derive a non-conflated Scientific Closure Ledger from actual execution records (EM-371)."""
    gates = study_bundle.get("gates", {}) if isinstance(study_bundle.get("gates"), Mapping) else {}

    def _gate_ok(gid: str) -> bool:
        g = gates.get(gid, {})
        return isinstance(g, Mapping) and g.get("status") == "PASSED"

    n_indep_gwas = int(study_bundle.get("n_independent_gwas_sources", 1))
    gate_f = gates.get("F", {}) if isinstance(gates.get("F"), Mapping) else {}
    core_exec = bool(gate_f.get("details", {}).get("delegation_executed_without_fallback", False)) if isinstance(gate_f.get("details"), Mapping) else False

    meters = (
        ClosureMeter("Analytical fixtures (Gate A)", 1 if _gate_ok("A") else 0, 1, "CLOSED" if _gate_ok("A") else "OPEN"),
        ClosureMeter("Missingness controls (Gate B)", 1 if _gate_ok("B") else 0, 1, "CLOSED" if _gate_ok("B") else "OPEN"),
        ClosureMeter(
            "External reference parity (Gate C)",
            1 if _gate_ok("C") else 0,
            1,
            "CLOSED" if _gate_ok("C") else "OPEN",
            "" if _gate_ok("C") else "External binary parity artifact not supplied.",
        ),
        ClosureMeter("Registered 6-arm ablation (Gate D)", 6 if _gate_ok("D") else 0, 6, "CLOSED" if _gate_ok("D") else "OPEN"),
        ClosureMeter(
            "Null calibration (Gate E)",
            1 if _gate_ok("E") else 0,
            1,
            "CLOSED" if _gate_ok("E") else "OPEN",
            "" if _gate_ok("E") else "Registered calibration artifact not supplied.",
        ),
        ClosureMeter(
            "Core statistical wiring (Gate F)",
            2 if core_exec else 0,
            2,
            "CLOSED" if core_exec else "STANDALONE_ONLY",
            "" if core_exec else "Running standalone; enter-core live delegation not active.",
        ),
        ClosureMeter("Measured scalability (Gate G)", 2 if _gate_ok("G") else 0, 2, "CLOSED" if _gate_ok("G") else "OPEN"),
        ClosureMeter("Scientific reporting & AST (Gate H)", 1 if _gate_ok("H") else 0, 1, "CLOSED" if _gate_ok("H") else "OPEN"),
        ClosureMeter(
            "Independent GWAS sources",
            min(n_indep_gwas, 2),
            2,
            "CLOSED" if n_indep_gwas >= 2 else "OPEN",
            "" if n_indep_gwas >= 2 else "Single primary GWAS origin; no independent replication.",
        ),
    )

    sw_ok = all(_gate_ok(g) for g in ("A", "B", "D", "F", "G", "H"))
    meth_ok = _gate_ok("C") and _gate_ok("E")
    study_ok = n_indep_gwas >= 2

    return ClosureLedger(
        meters=meters,
        software_readiness="STANDALONE_READY" if sw_ok else "FAILED",
        method_validation="VALIDATED_WITHIN_SCOPE" if meth_ok else "PARTIAL_UNVERIFIED",
        study_evidence="REPLICATED" if study_ok else "SINGLE_GWAS_DISCOVERY_ONLY",
        bar_increment=BAR_INCREMENT,
    )
