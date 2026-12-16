"""Study manifest loading, validation, execution, and bundle comparison."""

from enter_magma.workflow.executor import (
    StageArtifact,
    compare_study_bundles,
    execute_study,
    plan_study_resources,
)
from enter_magma.workflow.manifest import (
    FrozenStudyManifest,
    ManifestValidationError,
    StudyMode,
    load_study_manifest_raw,
    normalize_study_mode,
    validate_and_freeze_manifest,
    validate_study_manifest,
)

__all__ = [
    "FrozenStudyManifest",
    "ManifestValidationError",
    "StageArtifact",
    "StudyMode",
    "compare_study_bundles",
    "execute_study",
    "load_study_manifest_raw",
    "normalize_study_mode",
    "plan_study_resources",
    "validate_and_freeze_manifest",
    "validate_study_manifest",
]
