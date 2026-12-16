"""Colab/Drive cache adapter (Z_GWAS/, Z_LD/, /tmp staging) with Host-C-Measure-A certificates."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from enter_magma.contracts.schemas import DatumType, GenomeBuild, ImportedDatumCertificate


@dataclass(frozen=True)
class DriveCacheAdapter:
    """Stages external GWAS and 1000G LD panels from Drive caches into local /tmp with SHA-256 certificates."""

    drive_root: Path
    staging_dir: Path = Path("/tmp/enter_magma_staging")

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
    ) -> tuple[Path, ImportedDatumCertificate]:
        """Copy a cached file to local staging and emit an ImportedDatumCertificate."""
        base = self.gwas_dir if datum_type == DatumType.GWAS_SUMSTATS else self.ld_dir
        src = base / relative_path
        if not src.exists():
            src = self.drive_root / relative_path
        if not src.exists():
            raise FileNotFoundError(f"Cached datum not found at {src}")

        self.staging_dir.mkdir(parents=True, exist_ok=True)
        dst = self.staging_dir / src.name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)

        cert = ImportedDatumCertificate.from_file(
            dst,
            datum_type=datum_type,
            genome_build=genome_build,
            version=version,
            n_samples=n_samples,
            ancestry=ancestry,
            metadata={"staged_from": str(src)},
        )
        return dst, cert
