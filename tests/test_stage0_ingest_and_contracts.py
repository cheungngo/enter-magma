"""Tests for Stage 0 ingestion, Imported-Datum-Measure-A (ENTER-IMPORTED-DATUM-001) certificates, and LD/binary singularity audits."""

from __future__ import annotations

import bz2
import gzip
import lzma
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from enter_magma.contracts.schemas import (
    CertificationInterval,
    DatumType,
    GenomeBuild,
    ImportedDatumCertificate,
    SampleSizeContract,
    StageBoundaryToken,
    StageName,
    StudyManifestV2,
    verify_build_consistency,
)
from enter_magma.ingest.cache import DriveCacheAdapter
from enter_magma.ingest.gwas import detect_magic_format, stream_gwas_sumstats
from enter_magma.ingest.ld_audit import audit_binary_design_matrix, audit_ld_matrix


class TestStage0IngestAndContracts(unittest.TestCase):
    def _sample_tsv(self) -> str:
        return (
            "SNP\tCHR\tBP\tA1\tA2\tBETA\tSE\tP\tEAF\n"
            "rs1\t1\t1000\tA\tG\t0.15\t0.03\t5e-7\t0.30\n"
            "rs2\t1\t2000\tA\tT\t0.10\t0.02\t1e-6\t0.49\n"  # palindromic ambiguous -> rejected
            "rs3\t1\t3000\tC\tG\t0.12\t0.04\t0.002\t0.20\n"  # palindromic non-ambiguous -> kept
            "rs4\t1\t4000\tC\tT\tNA\t0.05\tNA\t0.25\n"       # missing beta -> Lifted.missing
        )

    def test_magic_byte_streaming_all_formats(self) -> None:
        raw_bytes = self._sample_tsv().encode("utf-8")
        sc = SampleSizeContract("SCZ", "binary", n_total=100000, n_cases=40000, n_controls=60000)
        self.assertAlmostEqual(sc.n_effective, 96000.0, places=4)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            p_plain = tdir / "gwas.tsv"
            p_plain.write_bytes(raw_bytes)
            p_gz = tdir / "gwas.tsv.gz"
            p_gz.write_bytes(gzip.compress(raw_bytes))
            p_bz2 = tdir / "gwas.tsv.bz2"
            p_bz2.write_bytes(bz2.compress(raw_bytes))
            p_xz = tdir / "gwas.tsv.xz"
            p_xz.write_bytes(lzma.compress(raw_bytes))
            p_zip = tdir / "gwas.zip"
            with zipfile.ZipFile(p_zip, "w") as zf:
                zf.writestr("inner.tsv", raw_bytes)

            for path, expected_fmt in [
                (p_plain, "plain"),
                (p_gz, "gzip"),
                (p_bz2, "bz2"),
                (p_xz, "xz"),
                (p_zip, "zip"),
            ]:
                res = stream_gwas_sumstats(path, genome_build=GenomeBuild.GRCH38, sample_size=sc)
                self.assertEqual(res.magic_format, expected_fmt)
                self.assertEqual(res.n_rejected_palindromic, 1)
                self.assertEqual(res.n_kept, 3)
                # rs4 has missing beta/z -> must remain Lifted.missing (MISS != 0.0)
                rs4 = [r for r in res.records if r.snp_id == "rs4"][0]
                self.assertTrue(rs4.beta.is_missing)
                self.assertTrue(rs4.z_score.is_missing)

    def test_hm_column_exclusivity_enforced(self) -> None:
        sc = SampleSizeContract("MDD", "quantitative", n_total=50000)
        bad_hm = "hm_rsid\tCHR\tBP\tA1\tA2\tBETA\tSE\nrs1\t1\t100\tA\tG\t0.1\t0.02\n"
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad_hm.tsv"
            p.write_text(bad_hm, encoding="utf-8")
            with self.assertRaises(ValueError):
                stream_gwas_sumstats(p, genome_build=GenomeBuild.GRCH38, sample_size=sc)

    def test_build_consistency_and_manifest(self) -> None:
        c1 = ImportedDatumCertificate.from_bytes(
            b"ld", datum_type=DatumType.LD_MATRIX, genome_build=GenomeBuild.GRCH38, source_uri="mem://ld"
        )
        c2 = ImportedDatumCertificate.from_bytes(
            b"eqtl", datum_type=DatumType.EQTL_TABLE, genome_build=GenomeBuild.GRCH37, source_uri="mem://eqtl"
        )
        with self.assertRaises(ValueError):
            verify_build_consistency([c1, c2])

        tok = StageBoundaryToken(
            stage=StageName.STAGE2_GENE,
            ancestors=(StageName.STAGE0_INGEST, StageName.STAGE1_MAPPING),
            datum_hashes=(c1.sha256,),
        )
        tok.verify_predecessor(StageName.STAGE1_MAPPING)
        manifest = StudyManifestV2(study_id="TEST_STUDY", datum_certificates=(c1,), stage_tokens=(tok,))
        self.assertIn("TEST_STUDY", manifest.to_json())

    def test_ld_audit_refuses_silent_regularization_and_binary_guard(self) -> None:
        R = np.eye(10)
        # n_ld < p_g with allow_shrinkage=False must fail closed (refuse silent regularization)
        audit_fail = audit_ld_matrix(R, n_ld=5, gamma=0.95, allow_shrinkage=False)
        self.assertTrue(audit_fail.refused_silent_regularization)
        self.assertTrue(audit_fail.condition_number.is_missing)

        # Sufficient n_ld emits finite-sample angular error & min samples
        audit_ok = audit_ld_matrix(R, n_ld=503, gamma=0.90)
        self.assertFalse(audit_ok.refused_silent_regularization)
        self.assertFalse(audit_ok.angular_error_bound.is_missing)
        self.assertGreater(audit_ok.min_samples_required.unwrap(), 0.0)

        # Binary matrix singularity guard (239-01)
        X = np.array([[1, 0, 1], [0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float)
        rep = audit_binary_design_matrix(X)
        self.assertFalse(rep.full_column_rank)
        self.assertIn(2, rep.collinear_columns)

    def test_drive_cache_adapter_and_oai265b_interval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "drive"
            (root / "Z_GWAS").mkdir(parents=True)
            f = root / "Z_GWAS" / "cohort.tsv"
            f.write_text("SNP\tCHR\nrs1\t1\n", encoding="utf-8")
            adapter = DriveCacheAdapter(drive_root=root, staging_dir=Path(tmp) / "stage")
            staged, cert = adapter.stage_file(
                "cohort.tsv", datum_type=DatumType.GWAS_SUMSTATS, genome_build=GenomeBuild.GRCH38
            )
            self.assertTrue(staged.exists())
            self.assertEqual(len(cert.sha256), 64)

        ci = CertificationInterval.from_estimate(2.5, 0.2, n_ld=500, alpha=0.05)
        self.assertFalse(ci.lower.is_missing)
        self.assertLess(ci.lower.unwrap(), 2.5)
        self.assertGreater(ci.upper.unwrap(), 2.5)


if __name__ == "__main__":
    unittest.main()
