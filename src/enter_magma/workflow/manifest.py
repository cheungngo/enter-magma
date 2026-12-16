"""Canonical study manifest loader, duplicate-key guard, and JSON Schema validator (EM-306 / EM-307)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

import jsonschema
import yaml


class StudyMode(str, Enum):
    """Explicit study execution modes preventing silent synthetic substitution (EM-307)."""

    EMPIRICAL = "empirical"
    SYNTHETIC_VALIDATION = "synthetic_validation"
    REFERENCE_COMPARISON = "reference_comparison"
    CALIBRATION = "calibration"


class ManifestValidationError(ValueError):
    """Raised when a study YAML/JSON manifest violates syntax, schema, or semantic rules."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = list(errors)
        super().__init__("; ".join(errors))


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that rejects duplicate mapping keys (EM-306)."""


def _construct_mapping_unique(loader: yaml.SafeLoader, node: yaml.Node, deep: bool = False) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ManifestValidationError([f"Duplicate YAML key detected: {key!r}"])
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping_unique,
)


def _schema_path() -> Path:
    here = Path(__file__).resolve()
    for parent in (here.parents[3], here.parents[2]):
        cand = parent / "schemas" / "study.schema.json"
        if cand.exists():
            return cand
    raise FileNotFoundError("schemas/study.schema.json not found.")


def load_study_manifest_raw(path: str | Path) -> dict[str, Any]:
    """Load YAML or JSON study manifest with strict duplicate-key detection (EM-306)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Study specification not found: {p}")
    text = p.read_text(encoding="utf-8")

    if p.suffix.lower() == ".json":
        def _reject_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for k, v in pairs:
                if k in out:
                    raise ManifestValidationError([f"Duplicate JSON key detected: {k!r}"])
                out[k] = v
            return out

        data = json.loads(text, object_pairs_hook=_reject_dups)
    else:
        try:
            data = yaml.load(text, Loader=_UniqueKeySafeLoader)
        except yaml.YAMLError as exc:
            raise ManifestValidationError([f"YAML syntax error: {exc}"]) from exc

    if not isinstance(data, dict):
        raise ManifestValidationError(["Study specification root must be a mapping/object."])
    return data


def normalize_study_mode(raw_mode: str | None) -> StudyMode:
    """Map declared study.mode to canonical StudyMode enum (EM-307)."""
    if raw_mode is None or raw_mode == "":
        return StudyMode.EMPIRICAL
    low = str(raw_mode).strip().lower()
    if low in {"empirical", "discovery", "replication"}:
        return StudyMode.EMPIRICAL
    if low == "synthetic_validation":
        return StudyMode.SYNTHETIC_VALIDATION
    if low == "reference_comparison":
        return StudyMode.REFERENCE_COMPARISON
    if low == "calibration":
        return StudyMode.CALIBRATION
    raise ManifestValidationError([f"Unsupported study.mode: {raw_mode!r}"])


@dataclass(frozen=True)
class FrozenStudyManifest:
    """Validated, immutable study manifest with SHA-256 digest (EM-306)."""

    study_id: str
    schema_version: str
    mode: StudyMode
    bar_increment: int
    backend_policy: str
    random_seed: int
    memory_mb: float
    inputs: Mapping[str, Any]
    raw: Mapping[str, Any]
    manifest_sha256: str
    base_dir: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "study_id": self.study_id,
            "schema_version": self.schema_version,
            "mode": self.mode.value,
            "bar_increment": self.bar_increment,
            "backend_policy": self.backend_policy,
            "random_seed": self.random_seed,
            "memory_mb": self.memory_mb,
            "inputs": dict(self.inputs),
            "manifest_sha256": self.manifest_sha256,
        }


def validate_study_manifest(
    spec: Mapping[str, Any],
    *,
    base_dir: Path | None = None,
    check_input_files: bool = False,
) -> tuple[bool, list[str]]:
    """Validate a loaded manifest against JSON Schema + semantic rules (EM-306/EM-307)."""
    errors: list[str] = []
    schema = json.loads(_schema_path().read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    for err in sorted(validator.iter_errors(dict(spec)), key=lambda e: list(e.absolute_path)):
        loc = ".".join(str(x) for x in err.absolute_path) or "<root>"
        errors.append(f"{loc}: {err.message}")

    study = spec.get("study", {})
    if isinstance(study, Mapping):
        if int(study.get("bar_increment", 0)) != 0:
            errors.append("study.bar_increment must be 0 (BAR_INCREMENT = 0 invariant).")
        raw_mode = study.get("mode")
        try:
            mode = normalize_study_mode(raw_mode)
        except ManifestValidationError as exc:
            errors.extend(exc.errors)
            mode = StudyMode.EMPIRICAL

        if mode == StudyMode.EMPIRICAL:
            inputs = spec.get("inputs", {})
            if not isinstance(inputs, Mapping) or not inputs.get("gwas_path"):
                errors.append("Empirical study mode requires inputs.gwas_path (no synthetic substitution permitted).")
            elif check_input_files:
                for key in ("gwas_path", "ld_path", "gene_annotation_path", "pathways_path", "single_cell_path", "spatial_path"):
                    val = inputs.get(key)
                    if val:
                        p = Path(str(val))
                        if not p.is_absolute() and base_dir is not None:
                            p = base_dir / p
                        if not p.exists():
                            errors.append(f"inputs.{key} does not exist: {p}")

    return (len(errors) == 0), errors


def validate_and_freeze_manifest(
    path_or_spec: str | Path | Mapping[str, Any],
    *,
    check_input_files: bool = False,
) -> FrozenStudyManifest:
    """Load, validate, and freeze a study manifest with canonical SHA-256 identity."""
    base_dir: Path | None = None
    if isinstance(path_or_spec, (str, Path)):
        p = Path(path_or_spec)
        base_dir = p.resolve().parent
        spec = load_study_manifest_raw(p)
    else:
        spec = dict(path_or_spec)

    ok, errors = validate_study_manifest(spec, base_dir=base_dir, check_input_files=check_input_files)
    if not ok:
        raise ManifestValidationError(errors)

    study = spec["study"]
    exec_cfg = spec.get("execution", {}) if isinstance(spec.get("execution"), Mapping) else {}
    inputs = spec.get("inputs", {}) if isinstance(spec.get("inputs"), Mapping) else {}
    mode = normalize_study_mode(study.get("mode"))
    canonical = json.dumps(spec, sort_keys=True, default=str).encode("utf-8")
    digest = f"sha256:{hashlib.sha256(canonical).hexdigest()}"

    return FrozenStudyManifest(
        study_id=str(study["id"]),
        schema_version=str(spec["schema_version"]),
        mode=mode,
        bar_increment=int(study["bar_increment"]),
        backend_policy=str(exec_cfg.get("backend_policy", "explicit")),
        random_seed=int(exec_cfg.get("random_seed", 2026)),
        memory_mb=float(exec_cfg.get("memory_mb", 8192.0)),
        inputs=dict(inputs),
        raw=dict(spec),
        manifest_sha256=digest,
        base_dir=base_dir,
    )
