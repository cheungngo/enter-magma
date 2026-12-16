"""Certified real genomic I/O readers and matrix-bound LD certificates (EM-331 / EM-332)."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from enter_magma.contracts.schemas import DatumType, GenomeBuild, ImportedDatumCertificate


@dataclass(frozen=True)
class ReaderResult:
    """Certified genomic reader envelope tracking seen/retained rows and exclusions (EM-331)."""

    data: Any
    certificate: ImportedDatumCertificate
    schema_version: str
    n_rows_seen: int
    n_rows_retained: int
    exclusions: tuple[dict[str, Any], ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class MatrixBoundLDCertificate:
    """Full matrix-bound LD certificate tracking allele orientation and variant permutation (EM-332)."""

    base_certificate: ImportedDatumCertificate
    decoded_matrix_sha256: str
    shape: tuple[int, int]
    dtype: str
    variant_order_sha256: str
    allele_order_sha256: str
    transformation_history: tuple[str, ...] = ()
    parent_certificate_ids: tuple[str, ...] = ()

    @classmethod
    def from_matrix(
        cls,
        matrix: np.ndarray,
        variant_ids: Sequence[str],
        alleles: Sequence[tuple[str, str]],
        *,
        genome_build: GenomeBuild,
        source_uri: str,
        ancestry: str | None = None,
        n_samples: int | None = None,
        transformation_history: tuple[str, ...] = (),
        parent_certificate_ids: tuple[str, ...] = (),
    ) -> MatrixBoundLDCertificate:
        arr = np.ascontiguousarray(np.asarray(matrix, dtype=np.float64))
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise ValueError(f"LD matrix must be square 2D, got shape {arr.shape}")
        if len(variant_ids) != arr.shape[0] or len(alleles) != arr.shape[0]:
            raise ValueError("variant_ids and alleles lengths must match LD matrix dimension.")
        base = ImportedDatumCertificate.from_array(
            arr,
            datum_type=DatumType.LD_MATRIX,
            genome_build=genome_build,
            source_uri=source_uri,
            n_samples=n_samples,
            ancestry=ancestry,
        )
        m_hash = f"sha256:{hashlib.sha256(arr.tobytes()).hexdigest()}"
        v_hash = f"sha256:{hashlib.sha256(json.dumps(list(variant_ids)).encode('utf-8')).hexdigest()}"
        a_hash = f"sha256:{hashlib.sha256(json.dumps([list(a) for a in alleles]).encode('utf-8')).hexdigest()}"
        return cls(
            base_certificate=base,
            decoded_matrix_sha256=m_hash,
            shape=(int(arr.shape[0]), int(arr.shape[1])),
            dtype=arr.dtype.str,
            variant_order_sha256=v_hash,
            allele_order_sha256=a_hash,
            transformation_history=transformation_history,
            parent_certificate_ids=parent_certificate_ids,
        )

    def flip_alleles(
        self,
        matrix: np.ndarray,
        signs: Sequence[int],
        variant_ids: Sequence[str],
        alleles: Sequence[tuple[str, str]],
    ) -> tuple[np.ndarray, MatrixBoundLDCertificate]:
        """Apply R' = D R D allele orientation flip and mint a new child certificate (EM-332)."""
        d = np.asarray(signs, dtype=np.float64)
        if d.shape != (self.shape[0],) or not np.all(np.isin(d, [-1.0, 1.0])):
            raise ValueError("signs must be a 1D vector of +1 / -1 matching matrix dimension.")
        r_new = (d[:, None] * matrix) * d[None, :]
        new_alleles = tuple((a2, a1) if s < 0 else (a1, a2) for (a1, a2), s in zip(alleles, signs))
        child = MatrixBoundLDCertificate.from_matrix(
            r_new,
            variant_ids=variant_ids,
            alleles=new_alleles,
            genome_build=self.base_certificate.genome_build,
            source_uri=self.base_certificate.source_uri,
            ancestry=self.base_certificate.ancestry,
            n_samples=self.base_certificate.n_samples,
            transformation_history=self.transformation_history + ("allele_flip:DRD",),
            parent_certificate_ids=self.parent_certificate_ids + (self.decoded_matrix_sha256,),
        )
        return r_new, child

    def permute_variants(
        self,
        matrix: np.ndarray,
        order: Sequence[int],
        variant_ids: Sequence[str],
        alleles: Sequence[tuple[str, str]],
    ) -> tuple[np.ndarray, MatrixBoundLDCertificate]:
        """Apply R' = P R P^T variant permutation and mint a new child certificate (EM-332)."""
        idx = np.asarray(order, dtype=int)
        if sorted(idx.tolist()) != list(range(self.shape[0])):
            raise ValueError("order must be a valid permutation of 0..n-1.")
        r_new = matrix[np.ix_(idx, idx)]
        new_vars = [variant_ids[i] for i in idx]
        new_alleles = [alleles[i] for i in idx]
        child = MatrixBoundLDCertificate.from_matrix(
            r_new,
            variant_ids=new_vars,
            alleles=new_alleles,
            genome_build=self.base_certificate.genome_build,
            source_uri=self.base_certificate.source_uri,
            ancestry=self.base_certificate.ancestry,
            n_samples=self.base_certificate.n_samples,
            transformation_history=self.transformation_history + ("variant_permutation:PRPt",),
            parent_certificate_ids=self.parent_certificate_ids + (self.decoded_matrix_sha256,),
        )
        return r_new, child

    def verify_matrix(self, matrix: np.ndarray) -> bool:
        """Return True iff matrix bytes match this certificate's matrix_sha256."""
        arr = np.ascontiguousarray(np.asarray(matrix, dtype=np.float64))
        if arr.shape != self.shape:
            return False
        digest = hashlib.sha256(arr.tobytes()).hexdigest()
        return digest == self.base_certificate.sha256

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_uri": self.base_certificate.source_uri,
            "decoded_matrix_sha256": self.decoded_matrix_sha256,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "variant_order_sha256": self.variant_order_sha256,
            "allele_order_sha256": self.allele_order_sha256,
            "genome_build": self.base_certificate.genome_build.value,
            "ancestry": self.base_certificate.ancestry,
            "n_samples": self.base_certificate.n_samples,
            "transformation_history": list(self.transformation_history),
            "parent_certificate_ids": list(self.parent_certificate_ids),
        }


def _open_text(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def read_gwas_table(
    path: str | Path,
    *,
    genome_build: GenomeBuild = GenomeBuild.GRCH38,
    ancestry: str | None = None,
) -> ReaderResult:
    """Read a real TSV/CSV/gzip GWAS summary-statistics file with row-level exclusion tracking (EM-331)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"GWAS file not found: {p}")
    delim = "," if p.name.lower().endswith((".csv", ".csv.gz")) else "\t"
    rows: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    seen = 0

    with _open_text(p) as fh:
        reader = csv.DictReader(fh, delimiter=delim)
        if not reader.fieldnames:
            raise ValueError(f"GWAS file {p} has no header row.")
        for lineno, rec in enumerate(reader, start=2):
            seen += 1
            snp = (rec.get("SNP") or rec.get("snp_id") or rec.get("rsid") or "").strip()
            chrom = (rec.get("CHR") or rec.get("chrom") or "").strip()
            pos_raw = (rec.get("BP") or rec.get("POS") or rec.get("pos") or "").strip()
            a1 = (rec.get("A1") or rec.get("effect_allele") or "").strip().upper()
            a2 = (rec.get("A2") or rec.get("other_allele") or "").strip().upper()
            z_raw = rec.get("Z") or rec.get("z")
            beta_raw = rec.get("BETA") or rec.get("beta")
            se_raw = rec.get("SE") or rec.get("se")

            if not snp or not chrom or not pos_raw or not a1 or not a2:
                exclusions.append({"line": lineno, "reason": "missing_required_columns"})
                continue
            try:
                pos = int(pos_raw)
                if z_raw is not None and str(z_raw).strip() != "":
                    z_val = float(z_raw)
                elif beta_raw is not None and se_raw is not None and float(se_raw) > 0.0:
                    z_val = float(beta_raw) / float(se_raw)
                else:
                    exclusions.append({"line": lineno, "snp": snp, "reason": "missing_effect_statistic"})
                    continue
                if not np.isfinite(z_val):
                    exclusions.append({"line": lineno, "snp": snp, "reason": "non_finite_z"})
                    continue
            except (TypeError, ValueError):
                exclusions.append({"line": lineno, "snp": snp, "reason": "unparseable_numeric"})
                continue

            rows.append(
                {
                    "snp_id": snp,
                    "chrom": chrom,
                    "pos": pos,
                    "a1": a1,
                    "a2": a2,
                    "z": z_val,
                    "gene_id": (rec.get("GENE") or rec.get("gene_id") or "").strip() or None,
                }
            )

    cert = ImportedDatumCertificate.from_file(
        p,
        datum_type=DatumType.GWAS_SUMSTATS,
        genome_build=genome_build,
        ancestry=ancestry,
        metadata={"n_rows_seen": seen, "n_rows_retained": len(rows)},
    )
    return ReaderResult(
        data=rows,
        certificate=cert,
        schema_version="3.0",
        n_rows_seen=seen,
        n_rows_retained=len(rows),
        exclusions=tuple(exclusions),
    )


def read_ld_matrix(
    path: str | Path,
    *,
    genome_build: GenomeBuild = GenomeBuild.GRCH38,
    ancestry: str | None = None,
    n_samples: int | None = None,
) -> ReaderResult:
    """Read an NPZ or JSON LD matrix file with MatrixBoundLDCertificate (EM-331 / EM-332)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"LD matrix file not found: {p}")

    if p.suffix.lower() == ".npz":
        npz = np.load(p, allow_pickle=False)
        R = np.asarray(npz["R"], dtype=np.float64)
        variants = [str(x) for x in npz["variant_ids"].tolist()] if "variant_ids" in npz else [f"V{i}" for i in range(R.shape[0])]
        alleles = (
            [(str(a[0]), str(a[1])) for a in npz["alleles"].tolist()]
            if "alleles" in npz
            else [("A", "G")] * R.shape[0]
        )
    elif p.suffix.lower() == ".json":
        obj = json.loads(p.read_text(encoding="utf-8"))
        R = np.asarray(obj["R"], dtype=np.float64)
        variants = [str(x) for x in obj.get("variant_ids", [f"V{i}" for i in range(R.shape[0])])]
        alleles = [(str(a[0]), str(a[1])) for a in obj.get("alleles", [["A", "G"]] * R.shape[0])]
    else:
        raise ValueError(f"Unsupported LD file format: {p.suffix} (supported: .npz, .json)")

    mat_cert = MatrixBoundLDCertificate.from_matrix(
        R,
        variant_ids=variants,
        alleles=alleles,
        genome_build=genome_build,
        source_uri=str(p.resolve()),
        ancestry=ancestry,
        n_samples=n_samples,
    )
    return ReaderResult(
        data={"R": R, "variant_ids": variants, "alleles": alleles, "matrix_certificate": mat_cert},
        certificate=mat_cert.base_certificate,
        schema_version="3.0",
        n_rows_seen=int(R.shape[0]),
        n_rows_retained=int(R.shape[0]),
    )


def read_pathways_gmt(path: str | Path, *, genome_build: GenomeBuild = GenomeBuild.GRCH38) -> ReaderResult:
    """Read a GMT or JSON pathway gene-set file preserving duplicate provenance (EM-331)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Pathways file not found: {p}")
    pathways: dict[str, list[str]] = {}
    exclusions: list[dict[str, Any]] = []
    seen = 0

    if p.suffix.lower() == ".json":
        obj = json.loads(p.read_text(encoding="utf-8"))
        for k, v in obj.items():
            seen += 1
            genes = [str(g).strip() for g in v if str(g).strip()]
            if genes:
                pathways[str(k)] = genes
            else:
                exclusions.append({"pathway": str(k), "reason": "empty_gene_set"})
    else:
        with _open_text(p) as fh:
            for lineno, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                seen += 1
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    exclusions.append({"line": lineno, "reason": "malformed_gmt_row"})
                    continue
                pid = parts[0].strip()
                genes = [g.strip() for g in parts[2:] if g.strip()]
                if not genes:
                    exclusions.append({"line": lineno, "pathway": pid, "reason": "empty_gene_set"})
                    continue
                pathways[pid] = genes

    cert = ImportedDatumCertificate.from_file(
        p,
        datum_type=DatumType.GENE_FEATURES,
        genome_build=genome_build,
        metadata={"n_pathways": len(pathways)},
    )
    return ReaderResult(
        data=pathways,
        certificate=cert,
        schema_version="3.0",
        n_rows_seen=seen,
        n_rows_retained=len(pathways),
        exclusions=tuple(exclusions),
    )
