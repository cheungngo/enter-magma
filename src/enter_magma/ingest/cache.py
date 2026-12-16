"""Colab/Drive cache adapter (Z_GWAS/, Z_LD/, /tmp staging) with Imported-Datum-Measure-A certificates (EM-304 / EM-403)."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from enter_magma.contracts.schemas import DatumType, GenomeBuild, ImportedDatumCertificate


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class DriveCacheAdapter:
    """Stages external GWAS and 1000G LD panels from Drive caches into local /tmp with atomic SHA-256 verification."""

    drive_root: Path
    staging_dir: Path = Path("/tmp/enter_magma_staging")
    max_cache_bytes: int | None = None

    @property
    def gwas_dir(self) -> Path:
        return self.drive_root / "Z_GWAS"

    @property
    def ld_dir(self) -> Path:
        return self.drive_root / "Z_LD"

    def stage_file(
        self,
        relative_path: str,
        *,
        datum_type: DatumType,
        genome_build: GenomeBuild,
        ancestry: str | None = None,
        n_samples: int | None = None,
        version: str = "1.0",
        expected_sha256: str | None = None,
    ) -> tuple[Path, ImportedDatumCertificate]:
        """Atomically stage a cached file to local storage, verify SHA-256, and emit an ImportedDatumCertificate."""
        base = self.gwas_dir if datum_type == DatumType.GWAS_SUMSTATS else self.ld_dir
        src = base / relative_path
        if not src.exists():
            src = self.drive_root / relative_path
        if not src.exists():
            raise FileNotFoundError(f"Cached datum not found at {src}")

        src_size = src.stat().st_size
        if self.max_cache_bytes is not None and src_size > self.max_cache_bytes:
            raise OSError(
                f"Source file {src} ({src_size} bytes) exceeds staging cache budget ({self.max_cache_bytes} bytes)."
            )

        self.staging_dir.mkdir(parents=True, exist_ok=True)
        dst = self.staging_dir / src.name
        src_digest = _sha256_file(src)

        if expected_sha256 is not None:
            clean_exp = expected_sha256.removeprefix("sha256:")
            if src_digest != clean_exp:
                raise ValueError(
                    f"Source SHA-256 mismatch for {src}: expected {clean_exp}, observed {src_digest}"
                )

        # Atomic temp-stage + verify + publish (EM-403)
        cache_hit = dst.exists() and _sha256_file(dst) == src_digest
        if not cache_hit and src.resolve() != dst.resolve():
            fd, tmp_name = tempfile.mkstemp(prefix=".stage_", suffix=".tmp", dir=str(self.staging_dir))
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                shutil.copy2(src, tmp_path)
                if _sha256_file(tmp_path) != src_digest:
                    raise IOError(f"Interrupted or corrupted transfer while staging {src}")
                os.replace(tmp_path, dst)
            except Exception:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                raise

        cert = ImportedDatumCertificate.from_file(
            dst,
            datum_type=datum_type,
            genome_build=genome_build,
            version=version,
            n_samples=n_samples,
            ancestry=ancestry,
            metadata={
                "staged_from": str(src),
                "cache_hit": cache_hit,
                "certificate_standard": "ENTER-IMPORTED-DATUM-001",
            },
        )
        return dst, cert

    def cleanup_staging(self) -> int:
        """Explicitly remove staged temporary files and return count removed (EM-403)."""
        if not self.staging_dir.exists():
            return 0
        removed = 0
        for p in list(self.staging_dir.iterdir()):
            if p.is_file():
                p.unlink(missing_ok=True)
                removed += 1
        return removed
