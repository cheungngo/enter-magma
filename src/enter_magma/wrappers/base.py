"""External reference software wrappers with provenance and self-comparison guards (EM-323 / EM-324)."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return f"sha256:{h.hexdigest()}"


def reject_self_comparison(
    *,
    candidate_path: str | Path | None = None,
    reference_path: str | Path | None = None,
    candidate_id: str | None = None,
    reference_id: str | None = None,
) -> None:
    """Reject degenerate self-comparisons where candidate and reference share identity (EM-324)."""
    if candidate_path is not None and reference_path is not None:
        if Path(candidate_path).resolve() == Path(reference_path).resolve():
            raise ValueError(f"Self-comparison rejected: candidate_path == reference_path ({candidate_path}).")
    if candidate_id and reference_id and candidate_id == reference_id:
        raise ValueError(f"Self-comparison rejected: candidate_id == reference_id ({candidate_id!r}).")


@dataclass(frozen=True)
class ReferenceInstallation:
    """Detected external reference binary provenance (EM-323)."""

    software: str
    executable: str | None
    installed: bool
    version: str | None
    executable_sha256: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReferenceRunResult:
    """Audited execution record for a user-supplied external reference binary (EM-323)."""

    software: str
    installation: ReferenceInstallation
    arguments: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    workdir: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["arguments"] = list(self.arguments)
        return d


class ReferenceToolWrapper:
    """Base adapter for detecting and executing user-supplied external reference tools."""

    software_name: str = "generic"
    default_binary: str = ""
    version_flag: str = "--version"

    def __init__(self, executable: str | None = None) -> None:
        self._explicit_executable = executable

    def detect(self) -> ReferenceInstallation:
        cand = self._explicit_executable or shutil.which(self.default_binary)
        if not cand or not Path(cand).exists():
            return ReferenceInstallation(
                software=self.software_name,
                executable=None,
                installed=False,
                version=None,
                executable_sha256=None,
            )
        exe_path = Path(cand).resolve()
        ver: str | None = None
        try:
            proc = subprocess.run(
                [str(exe_path), self.version_flag],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            out = (proc.stdout or proc.stderr or "").strip().splitlines()
            ver = out[0][:120] if out else None
        except Exception:
            ver = None
        return ReferenceInstallation(
            software=self.software_name,
            executable=str(exe_path),
            installed=True,
            version=ver,
            executable_sha256=_sha256_file(exe_path),
        )

    def run(self, args: Sequence[str], *, timeout: int = 300) -> ReferenceRunResult:
        inst = self.detect()
        if not inst.installed or not inst.executable:
            raise FileNotFoundError(
                f"External reference binary '{self.default_binary}' for {self.software_name} is not installed."
            )
        with tempfile.TemporaryDirectory(prefix=f"enter_magma_ref_{self.software_name}_") as td:
            cmd = [inst.executable, *list(args)]
            proc = subprocess.run(cmd, cwd=td, capture_output=True, text=True, timeout=timeout, check=False)
            return ReferenceRunResult(
                software=self.software_name,
                installation=inst,
                arguments=tuple(args),
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                workdir=td,
            )


class GCTAWrapper(ReferenceToolWrapper):
    software_name = "GCTA"
    default_binary = "gcta64"


class MAGMAWrapper(ReferenceToolWrapper):
    software_name = "MAGMA"
    default_binary = "magma"


class PoPSWrapper(ReferenceToolWrapper):
    software_name = "PoPS"
    default_binary = "pops"


class FLAMESWrapper(ReferenceToolWrapper):
    software_name = "FLAMES"
    default_binary = "flames"


class MiXeRWrapper(ReferenceToolWrapper):
    software_name = "MiXeR"
    default_binary = "mixer"


class scDRSWrapper(ReferenceToolWrapper):
    software_name = "scDRS"
    default_binary = "scdrs"


class gsMapWrapper(ReferenceToolWrapper):
    software_name = "gsMap"
    default_binary = "gsmap"


ALL_REFERENCE_WRAPPERS: dict[str, type[ReferenceToolWrapper]] = {
    "gcta": GCTAWrapper,
    "magma": MAGMAWrapper,
    "pops": PoPSWrapper,
    "flames": FLAMESWrapper,
    "mixer": MiXeRWrapper,
    "scdrs": scDRSWrapper,
    "gsmap": gsMapWrapper,
}


def probe_reference_binaries() -> dict[str, dict[str, Any]]:
    """Detect all registered external reference installations without invoking them."""
    return {k: cls().detect().to_dict() for k, cls in ALL_REFERENCE_WRAPPERS.items()}
