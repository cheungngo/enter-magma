"""Stage 0: Magic-byte zero-imputation GWAS streaming & QC.

Enforces:
- Magic-byte format detection (gzip, bz2, xz, zip, plain text).
- Strict ``hm_*`` column exclusivity (no mixed harmonized/raw columns).
- A/T and C/G palindromic SNP rejection for 0.42 <= EAF <= 0.58 or
  |EAF_e - EAF_g| > 0.15.
- Zero-imputation (MISS != 0.0): missing or non-finite statistics are stored
  as ``Lifted.missing(...)`` rather than coerced to 0.0.
"""

from __future__ import annotations

import bz2
import csv
import gzip
import io
import lzma
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, TextIO

from enter_magma._compat import Lifted, MissingReason
from enter_magma.contracts.schemas import (
    DatumType,
    GenomeBuild,
    ImportedDatumCertificate,
    SampleSizeContract,
)


def detect_magic_format(header_bytes: bytes) -> str:
    """Detect compression format strictly by magic bytes."""
    if header_bytes.startswith(b"\x1f\x8b"):
        return "gzip"
    if header_bytes.startswith(b"BZh"):
        return "bz2"
    if header_bytes.startswith(b"\xfd7zXZ\x00"):
        return "xz"
    if header_bytes.startswith(b"PK\x03\x04"):
        return "zip"
    return "plain"


def _open_magic_text(path: Path) -> tuple[str, TextIO]:
    with path.open("rb") as raw:
        magic = raw.read(8)
    fmt = detect_magic_format(magic)
    if fmt == "gzip":
        return fmt, gzip.open(path, "rt", encoding="utf-8", errors="replace")
    if fmt == "bz2":
        return fmt, bz2.open(path, "rt", encoding="utf-8", errors="replace")
    if fmt == "xz":
        return fmt, lzma.open(path, "rt", encoding="utf-8", errors="replace")
    if fmt == "zip":
        zf = zipfile.ZipFile(path, "r")
        members = [m for m in zf.namelist() if not m.endswith("/")]
        if not members:
            zf.close()
            raise ValueError(f"Zip archive {path} contains no data files.")
        raw_stream = zf.open(members[0], "r")
        return fmt, io.TextIOWrapper(raw_stream, encoding="utf-8", errors="replace")
    return fmt, path.open("rt", encoding="utf-8", errors="replace")


def is_palindromic_pair(a1: str, a2: str) -> bool:
    """Return True if (a1, a2) is an A/T or C/G strand-ambiguous pair."""
    pair = {a1.strip().upper(), a2.strip().upper()}
    return pair == {"A", "T"} or pair == {"C", "G"}


def _parse_lifted_float(raw: str | None) -> Lifted[float]:
    if raw is None:
        return Lifted.missing(MissingReason.NOT_PROVIDED)
    txt = raw.strip()
    if txt == "" or txt.upper() in {"NA", "NAN", "NULL", "NONE", "."}:
        return Lifted.missing(MissingReason.NOT_PROVIDED, raw=txt)
    try:
        val = float(txt)
    except ValueError:
        return Lifted.missing(MissingReason.NON_FINITE, raw=txt)
    if not math.isfinite(val):
        return Lifted.missing(MissingReason.NON_FINITE, raw=txt)
    return Lifted.observed(val)


@dataclass(frozen=True)
class GWASRecord:
    """Single validated GWAS summary-statistic variant."""

    snp_id: str
    chromosome: str
    position: int
    effect_allele: str
    other_allele: str
    beta: Lifted[float]
    se: Lifted[float]
    z_score: Lifted[float]
    p_value: Lifted[float]
    eaf: Lifted[float]
    is_palindromic: bool


@dataclass(frozen=True)
class GWASStreamResult:
    """Result of Stage 0 magic-byte GWAS streaming."""

    records: tuple[GWASRecord, ...]
    certificate: ImportedDatumCertificate
    sample_size: SampleSizeContract
    magic_format: str
    used_harmonized_columns: bool
    n_total_rows: int
    n_kept: int
    n_rejected_palindromic: int
    n_rejected_eaf_discordance: int
    n_missing_stats: int


def _resolve_columns(fieldnames: list[str]) -> tuple[bool, dict[str, str]]:
    """Enforce hm_* column exclusivity: never silently mix harmonized and raw columns."""
    cols = set(fieldnames)
    hm_core = {
        "snp": "hm_rsid",
        "chr": "hm_chrom",
        "pos": "hm_pos",
        "ea": "hm_effect_allele",
        "oa": "hm_other_allele",
        "beta": "hm_beta",
        "eaf": "hm_effect_allele_frequency",
    }
    raw_core = {
        "snp": "variant_id",
        "chr": "chromosome",
        "pos": "base_pair_location",
        "ea": "effect_allele",
        "oa": "other_allele",
        "beta": "beta",
        "eaf": "effect_allele_frequency",
    }
    # Also support standard compact GWAS headers (SNP, CHR, BP, A1, A2, BETA, SE, Z, P, EAF)
    compact_core = {
        "snp": "SNP",
        "chr": "CHR",
        "pos": "BP",
        "ea": "A1",
        "oa": "A2",
        "beta": "BETA",
        "eaf": "EAF",
    }

    has_any_hm = any(c.startswith("hm_") for c in cols)
    if has_any_hm:
        missing_hm = [v for k, v in hm_core.items() if k in {"snp", "chr", "pos", "ea", "oa", "beta"} and v not in cols]
        if missing_hm:
            raise ValueError(
                f"hm_* column exclusivity violation: partial hm_* header detected; missing {missing_hm}."
            )
        mapping = dict(hm_core)
        mapping["se"] = "standard_error" if "standard_error" in cols else "SE"
        mapping["p"] = "p_value" if "p_value" in cols else "P"
        mapping["z"] = "z_score" if "z_score" in cols else "Z"
        return True, mapping

    if {"SNP", "CHR", "BP", "A1", "A2"}.issubset(cols):
        mapping = dict(compact_core)
        mapping["se"] = "SE"
        mapping["p"] = "P"
        mapping["z"] = "Z"
        return False, mapping

    if {"variant_id", "chromosome", "base_pair_location", "effect_allele", "other_allele"}.issubset(cols):
        mapping = dict(raw_core)
        mapping["se"] = "standard_error"
        mapping["p"] = "p_value"
        mapping["z"] = "z_score"
        return False, mapping

    raise ValueError(
        f"Unrecognized GWAS header columns: {sorted(cols)}. Expected hm_* harmonized, EBI standard, or SNP/CHR/BP/A1/A2."
    )


def stream_gwas_sumstats(
    path: str | Path,
    *,
    genome_build: GenomeBuild,
    sample_size: SampleSizeContract,
    ancestry: str = "EUR",
    version: str = "1.0",
    ref_eaf_by_snp: dict[str, float] | None = None,
    palindrome_eaf_low: float = 0.42,
    palindrome_eaf_high: float = 0.58,
    max_eaf_diff: float = 0.15,
    delimiter: str = "\t",
) -> GWASStreamResult:
    """Stream and validate GWAS summary statistics with zero imputation."""
    p = Path(path)
    cert = ImportedDatumCertificate.from_file(
        p,
        datum_type=DatumType.GWAS_SUMSTATS,
        genome_build=genome_build,
        version=version,
        n_samples=sample_size.n_total,
        ancestry=ancestry,
    )

    fmt, stream = _open_magic_text(p)
    records: list[GWASRecord] = []
    n_total = 0
    n_rej_pal = 0
    n_rej_eaf = 0
    n_missing = 0

    try:
        reader = csv.DictReader(stream, delimiter=delimiter)
        if not reader.fieldnames:
            raise ValueError(f"Empty GWAS file: {p}")
        used_hm, cmap = _resolve_columns(list(reader.fieldnames))

        for row in reader:
            n_total += 1
            snp = (row.get(cmap["snp"]) or "").strip()
            chrom = (row.get(cmap["chr"]) or "").strip()
            pos_raw = (row.get(cmap["pos"]) or "").strip()
            ea = (row.get(cmap["ea"]) or "").strip().upper()
            oa = (row.get(cmap["oa"]) or "").strip().upper()
            if not snp or not chrom or not pos_raw or not ea or not oa:
                n_missing += 1
                continue
            try:
                pos = int(float(pos_raw))
            except ValueError:
                n_missing += 1
                continue

            beta = _parse_lifted_float(row.get(cmap["beta"]))
            se = _parse_lifted_float(row.get(cmap["se"]))
            z_raw = _parse_lifted_float(row.get(cmap["z"]))
            pval = _parse_lifted_float(row.get(cmap["p"]))
            eaf = _parse_lifted_float(row.get(cmap["eaf"]))

            if z_raw.is_missing and not beta.is_missing and not se.is_missing:
                se_v = se.unwrap()
                if se_v > 0.0:
                    z_score = Lifted.observed(beta.unwrap() / se_v)
                else:
                    z_score = Lifted.missing(MissingReason.NON_FINITE, se=se_v)
            else:
                z_score = z_raw

            pal = is_palindromic_pair(ea, oa)
            if pal:
                if eaf.is_missing:
                    n_rej_pal += 1
                    continue
                eaf_v = eaf.unwrap()
                if palindrome_eaf_low <= eaf_v <= palindrome_eaf_high:
                    n_rej_pal += 1
                    continue
                if ref_eaf_by_snp is not None and snp in ref_eaf_by_snp:
                    if abs(ref_eaf_by_snp[snp] - eaf_v) > max_eaf_diff:
                        n_rej_eaf += 1
                        continue
            elif ref_eaf_by_snp is not None and snp in ref_eaf_by_snp and not eaf.is_missing:
                if abs(ref_eaf_by_snp[snp] - eaf.unwrap()) > max_eaf_diff:
                    n_rej_eaf += 1
                    continue

            if z_score.is_missing:
                n_missing += 1

            records.append(
                GWASRecord(
                    snp_id=snp,
                    chromosome=chrom,
                    position=pos,
                    effect_allele=ea,
                    other_allele=oa,
                    beta=beta,
                    se=se,
                    z_score=z_score,
                    p_value=pval,
                    eaf=eaf,
                    is_palindromic=pal,
                )
            )
    finally:
        stream.close()

    return GWASStreamResult(
        records=tuple(records),
        certificate=cert,
        sample_size=sample_size,
        magic_format=fmt,
        used_harmonized_columns=used_hm,
        n_total_rows=n_total,
        n_kept=len(records),
        n_rejected_palindromic=n_rej_pal,
        n_rejected_eaf_discordance=n_rej_eaf,
        n_missing_stats=n_missing,
    )
