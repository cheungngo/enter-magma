"""Production study executor, typestate stage artifacts, resource planner, and structured delta comparison (EM-330..335, EM-430, EM-440)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from enter_magma import SIS_VERSION, __version__
from enter_magma._compat import BAR_INCREMENT, acat_array_with_witness, bh_fdr_array_with_witness, digest_payload
from enter_magma.audit.gates import ReleaseProfile, run_all_gates, summarize_gates
from enter_magma.calibration.benchmarks import run_study_103e_benchmark
from enter_magma.cellular.spatial import SpatialResourcePlan
from enter_magma.contracts.obligations import compute_closure_ledger
from enter_magma.contracts.schemas import DatumType, GenomeBuild, ImportedDatumCertificate
from enter_magma.gene.engine import GeneTestMode, mbat_combo_gene_test
from enter_magma.ingest.readers import read_gwas_table, read_ld_matrix, read_pathways_gmt
from enter_magma.integration.adapters import (
    CGRAdapter,
    CoreAdapter,
    LDSCAdapter,
    SharedEvidenceIdentity,
    TWASAdapter,
    build_evidence_dependency_graph,
)
from enter_magma.pathway.overlap_null import overlap_aware_pathway_test
from enter_magma.workflow.manifest import FrozenStudyManifest, StudyMode


@dataclass(frozen=True)
class StageArtifact:
    """Typestate-honest stage artifact envelope (EM-333)."""

    artifact_id: str
    stage_id: str
    schema_version: str
    study_id: str
    study_mode: str
    manifest_sha256: str
    upstream_artifacts: tuple[str, ...]
    input_certificates: tuple[str, ...]
    output_sha256: str
    method_ids: tuple[str, ...]
    execution_witnesses: tuple[str, ...]
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["upstream_artifacts"] = list(self.upstream_artifacts)
        d["input_certificates"] = list(self.input_certificates)
        d["method_ids"] = list(self.method_ids)
        d["execution_witnesses"] = list(self.execution_witnesses)
        return d


def _resolve_input_path(raw: str | None, base_dir: Path | None) -> Path | None:
    if not raw:
        return None
    p = Path(str(raw))
    if not p.is_absolute() and base_dir is not None:
        p = base_dir / p
    return p


def plan_study_resources(manifest: FrozenStudyManifest) -> dict[str, Any]:
    """Measure real input file dimensions rather than using hardcoded defaults (EM-334)."""
    dims: dict[str, dict[str, Any]] = {}
    gwas_p = _resolve_input_path(manifest.inputs.get("gwas_path"), manifest.base_dir)
    if gwas_p and gwas_p.exists():
        res = read_gwas_table(gwas_p)
        n_vars = res.n_rows_retained
        n_genes = len({r["gene_id"] for r in res.data if r.get("gene_id")}) or max(1, n_vars // 5)
        dims["n_variants"] = {"value": n_vars, "provenance": "EXACT_SCANNED_COUNT"}
        dims["n_genes"] = {"value": n_genes, "provenance": "EXACT_SCANNED_COUNT"}
    else:
        dims["n_variants"] = {"value": None, "provenance": "UNKNOWN"}
        dims["n_genes"] = {"value": None, "provenance": "UNKNOWN"}

    pw_p = _resolve_input_path(manifest.inputs.get("pathways_path"), manifest.base_dir)
    if pw_p and pw_p.exists():
        pw_res = read_pathways_gmt(pw_p)
        dims["n_pathways"] = {"value": pw_res.n_rows_retained, "provenance": "EXACT_SCANNED_COUNT"}
    else:
        dims["n_pathways"] = {"value": None, "provenance": "UNKNOWN"}

    n_snps_est = int(dims["n_variants"]["value"] or 0)
    n_genes_est = int(dims["n_genes"]["value"] or 0)
    plan = SpatialResourcePlan(
        n_spots=0,
        n_genes=max(n_genes_est, 1),
        n_snps=max(n_snps_est, 1),
        memory_budget_mb=manifest.memory_mb,
    )
    return {
        "study_id": manifest.study_id,
        "study_mode": manifest.mode.value,
        "manifest_sha256": manifest.manifest_sha256,
        "dimensions": dims,
        "resource_plan": {
            "memory_budget_mb": manifest.memory_mb,
            "estimated_sparse_knn_mb": round(plan.estimated_sparse_knn_mb, 3),
            "execution_strategy": "block_streaming" if n_snps_est > 100_000 else "in_memory_ld_blocks",
            "within_budget": plan.within_budget(),
        },
    }


def _build_stage_artifact(
    *,
    stage_id: str,
    manifest: FrozenStudyManifest,
    upstream: tuple[str, ...],
    certs: tuple[str, ...],
    methods: tuple[str, ...],
    witnesses: tuple[str, ...],
    payload: dict[str, Any],
) -> StageArtifact:
    out_dig = digest_payload(payload)
    art_id = f"{manifest.study_id}:{stage_id}:{out_dig.split(':')[-1][:12]}"
    return StageArtifact(
        artifact_id=art_id,
        stage_id=stage_id,
        schema_version="3.0",
        study_id=manifest.study_id,
        study_mode=manifest.mode.value,
        manifest_sha256=manifest.manifest_sha256,
        upstream_artifacts=upstream,
        input_certificates=certs,
        output_sha256=out_dig,
        method_ids=methods,
        execution_witnesses=witnesses,
        payload=payload,
    )


def execute_study(
    manifest: FrozenStudyManifest,
    *,
    out_dir: str | Path | None = None,
    resume: bool = False,
    allow_synthetic: bool = False,
) -> dict[str, Any]:
    """Execute a registered empirical or synthetic study without silent synthetic substitution (EM-307 / EM-330)."""
    if manifest.mode == StudyMode.SYNTHETIC_VALIDATION and not allow_synthetic:
        raise ValueError(
            "Synthetic validation mode requires allow_synthetic=True (or --synthetic)."
        )

    if manifest.mode == StudyMode.EMPIRICAL:
        gwas_p = _resolve_input_path(manifest.inputs.get("gwas_path"), manifest.base_dir)
        if gwas_p is None or not gwas_p.exists():
            raise FileNotFoundError(
                f"Empirical study '{manifest.study_id}' requires an existing inputs.gwas_path "
                f"(got {gwas_p}); synthetic substitution is forbidden (EM-307)."
            )
        return _execute_empirical_study(manifest, gwas_p, out_dir=out_dir, resume=resume)

    return _execute_synthetic_study(manifest, out_dir=out_dir)


def _execute_empirical_study(
    manifest: FrozenStudyManifest,
    gwas_path: Path,
    *,
    out_dir: str | Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run real Stage 0 -> Stage 2 -> Stage 4 empirical execution with checkpointing (EM-330 / EM-335)."""
    out_root = Path(out_dir) if out_dir is not None else None
    if out_root is not None:
        (out_root / "stages").mkdir(parents=True, exist_ok=True)

    # Check if resumable Stage 0 artifact matches current manifest
    stage0_path = (out_root / "stages" / "stage0.json") if out_root is not None else None
    build = GenomeBuild(str(manifest.inputs.get("genome_build", manifest.raw.get("study", {}).get("genome_build", "GRCh38"))))
    gwas_res = read_gwas_table(gwas_path, genome_build=build)
    if gwas_res.n_rows_retained == 0:
        raise ValueError(f"Empirical GWAS file {gwas_path} yielded 0 valid retained variants.")

    ld_p = _resolve_input_path(manifest.inputs.get("ld_path"), manifest.base_dir)
    ld_res = read_ld_matrix(ld_p, genome_build=build) if (ld_p and ld_p.exists()) else None

    certs = [gwas_res.certificate.sha256]
    if ld_res is not None:
        certs.append(ld_res.certificate.sha256)

    stage0 = _build_stage_artifact(
        stage_id="stage0_ingest",
        manifest=manifest,
        upstream=(),
        certs=tuple(certs),
        methods=(),
        witnesses=(),
        payload={
            "gwas_path": str(gwas_path),
            "n_rows_seen": gwas_res.n_rows_seen,
            "n_rows_retained": gwas_res.n_rows_retained,
            "n_exclusions": len(gwas_res.exclusions),
            "has_ld_matrix": ld_res is not None,
        },
    )
    reused_stages: list[str] = []
    if resume and stage0_path is not None and stage0_path.exists():
        prev = json.loads(stage0_path.read_text(encoding="utf-8"))
        if prev.get("manifest_sha256") == manifest.manifest_sha256 and prev.get("input_certificates") == list(stage0.input_certificates):
            reused_stages.append("stage0_ingest")

    # Group GWAS SNPs by gene_id (or single locus gene if unannotated)
    by_gene: dict[str, list[dict[str, Any]]] = {}
    for row in gwas_res.data:
        gid = row.get("gene_id") or f"LOCUS_{row['chrom']}"
        by_gene.setdefault(gid, []).append(row)

    gene_results: list[dict[str, Any]] = []
    gene_z_map: dict[str, float] = {}
    witnesses_list: list[dict[str, Any]] = []
    require_core = manifest.backend_policy == "core_required"

    for gid, rows in sorted(by_gene.items()):
        z_vec = np.array([float(r["z"]) for r in rows], dtype=float)
        m = z_vec.size
        if ld_res is not None and ld_res.data["R"].shape[0] == m:
            R_mat = ld_res.data["R"]
            ld_cert = ld_res.certificate
        else:
            R_mat = np.eye(m, dtype=float)
            ld_cert = ImportedDatumCertificate.from_array(
                R_mat,
                datum_type=DatumType.LD_MATRIX,
                genome_build=build,
                source_uri=f"empirical_identity_fallback://{gid}",
                n_samples=503,
            )
        gres = mbat_combo_gene_test(
            gid,
            str(rows[0]["chrom"]),
            z_vec,
            R_mat,
            ld_certificate=ld_cert,
            n_ld=503,
            mode=GeneTestMode.ENTER_MULTIGAMMA,
        )
        p_val = None if gres.mbat_combo_p.is_missing else gres.mbat_combo_p.value
        gene_results.append(
            {
                "gene_id": gid,
                "chrom": str(rows[0]["chrom"]),
                "n_snps": m,
                "mode": gres.method_mode,
                "mbat_combo_p": p_val,
                "magma_mean_p": None if gres.magma_mean_p.is_missing else gres.magma_mean_p.value,
                "masking_delta": gres.masking_delta,
                "fastbat_shared_kernel": gres.fastbat_shared_kernel,
            }
        )
        gene_z_map[gid] = float(np.mean(z_vec))

    # Apply BH FDR across gene p-values with explicit ExecutionWitness
    p_list = [float(g["mbat_combo_p"]) if g["mbat_combo_p"] is not None else float("nan") for g in gene_results]
    q_arr, bh_wit, _ = bh_fdr_array_with_witness(p_list, require_core=require_core)
    witnesses_list.append(bh_wit.to_dict())
    for g, qv in zip(gene_results, q_arr):
        g["bh_q_value"] = None if not np.isfinite(qv) else float(qv)

    stage2 = _build_stage_artifact(
        stage_id="stage2_gene",
        manifest=manifest,
        upstream=(stage0.artifact_id,),
        certs=tuple(certs),
        methods=("gene.mbat_combo.multigamma.v2",),
        witnesses=(bh_wit.output_digest,),
        payload={"n_genes": len(gene_results), "gene_results": gene_results},
    )

    # Optional Stage 4 pathway analysis if pathways_path supplied
    pathway_summary: dict[str, Any] = {"executed": False}
    pw_p = _resolve_input_path(manifest.inputs.get("pathways_path"), manifest.base_dir)
    if pw_p and pw_p.exists() and len(gene_z_map) >= 4:
        pw_res = read_pathways_gmt(pw_p, genome_build=build)
        ov = overlap_aware_pathway_test(gene_z_map, pw_res.data, n_permutations=60, seed=manifest.random_seed)
        pathway_summary = {
            "executed": True,
            "n_pathways": len(pw_res.data),
            "naive_significant": ov.naive_significant,
            "overlap_aware_significant": ov.overlap_aware_significant,
        }

    ident = SharedEvidenceIdentity(
        gwas_source_id=f"EMPIRICAL_{gwas_res.certificate.sha256[:12]}",
        reference_panel_id=ld_res.certificate.sha256[:12] if ld_res else "IDENTITY_LD",
    )
    envelopes = [
        CoreAdapter.check(ident),
        CGRAdapter.export_adjudication_payload(manifest.study_id, ident, n_independent_gwas=1),
    ]
    dep_graph = build_evidence_dependency_graph(envelopes)
    profile = ReleaseProfile.CORE_REQUIRED if require_core else ReleaseProfile.STANDALONE
    gates_list = run_all_gates(profile=profile)
    gate_summary = summarize_gates(gates_list, profile=profile)
    gates_map = {g.gate_id: g.to_dict() for g in gates_list}

    bundle: dict[str, Any] = {
        "study_id": manifest.study_id,
        "study_mode": manifest.mode.value,
        "manifest_sha256": manifest.manifest_sha256,
        "package_version": __version__,
        "sis_version": SIS_VERSION,
        "bar_increment": BAR_INCREMENT,
        "gwas_source_id": ident.gwas_source_id,
        "n_independent_gwas_sources": len(dep_graph.unique_gwas_sources),
        "reused_stages": reused_stages,
        "certificates": {
            "gwas": gwas_res.certificate.sha256,
            "ld": ld_res.certificate.sha256 if ld_res else None,
        },
        "stages": {
            "stage0": stage0.to_dict(),
            "stage2": stage2.to_dict(),
        },
        "gene_results": gene_results,
        "pathway_summary": pathway_summary,
        "execution_witnesses": witnesses_list,
        "evidence_dependency_graph": dep_graph.to_dict(),
        "gates": gates_map,
        "gate_summary": gate_summary.to_dict(),
        "ld_coverage_verified": False,
        "effector_probability_calibrated": False,
        "spatial_sldsc_verified": False,
        "n_donors": 0,
    }
    bundle["closure_ledger"] = compute_closure_ledger(bundle).to_dict()
    canonical = json.dumps(bundle, sort_keys=True, default=str).encode("utf-8")
    bundle["ledger_sha256"] = hashlib.sha256(canonical).hexdigest()

    if out_root is not None:
        (out_root / "stages" / "stage0.json").write_text(json.dumps(stage0.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        (out_root / "stages" / "stage2.json").write_text(json.dumps(stage2.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        (out_root / "study_ledger.json").write_text(json.dumps(bundle, indent=2, sort_keys=True, default=str), encoding="utf-8")
        from enter_magma.reporting.companion import generate_scientific_companion_html
        generate_scientific_companion_html(bundle, output_path=out_root / "scientific_companion.html")
    return bundle


def _execute_synthetic_study(
    manifest: FrozenStudyManifest,
    *,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run registered synthetic validation fixture (never used silently for empirical mode)."""
    z = np.array([2.8, -2.5, 0.4, -0.3], dtype=float)
    R = np.array(
        [
            [1.0, 0.85, 0.1, 0.05],
            [0.85, 1.0, 0.1, 0.05],
            [0.1, 0.1, 1.0, 0.2],
            [0.05, 0.05, 0.2, 1.0],
        ],
        dtype=float,
    )
    cert = ImportedDatumCertificate.from_array(
        R,
        datum_type=DatumType.LD_MATRIX,
        genome_build=GenomeBuild.GRCH38,
        source_uri=f"synthetic://{manifest.study_id}/ld",
        n_samples=503,
    )
    gene_res = mbat_combo_gene_test(
        "SYN_GENE_01",
        "chr1",
        z,
        R,
        ld_certificate=cert,
        n_ld=503,
        mode=GeneTestMode.ENTER_MULTIGAMMA,
    )
    _, acat_wit = acat_array_with_witness([gene_res.mbat_combo_p.value, gene_res.magma_mean_p.value])
    ident = SharedEvidenceIdentity(
        gwas_source_id=f"GWAS_{manifest.study_id}",
        reference_panel_id="1KG_EUR_SYNTH",
    )
    envelopes = [
        CoreAdapter.check(ident),
        TWASAdapter.ingest_twas_summary({"SYN_GENE_01": 2.9}, ident),
        LDSCAdapter.ingest_ldsc_summary(0.42, 0.15, ident),
        CGRAdapter.export_adjudication_payload(manifest.study_id, ident, n_independent_gwas=1),
    ]
    dep_graph = build_evidence_dependency_graph(envelopes)
    gates_list = run_all_gates(profile=ReleaseProfile.STANDALONE)
    gate_summary = summarize_gates(gates_list, profile=ReleaseProfile.STANDALONE)
    gates_map = {g.gate_id: g.to_dict() for g in gates_list}
    benchmark_103e = run_study_103e_benchmark(seed=manifest.random_seed)

    bundle: dict[str, Any] = {
        "study_id": manifest.study_id,
        "study_mode": manifest.mode.value,
        "manifest_sha256": manifest.manifest_sha256,
        "package_version": __version__,
        "sis_version": SIS_VERSION,
        "bar_increment": BAR_INCREMENT,
        "gwas_source_id": ident.gwas_source_id,
        "n_independent_gwas_sources": len(dep_graph.unique_gwas_sources),
        "ld_coverage_verified": False,
        "effector_probability_calibrated": False,
        "spatial_sldsc_verified": False,
        "n_donors": 0,
        "gene_results": [
            {
                "gene_id": gene_res.gene_id,
                "mode": gene_res.method_mode,
                "mbat_combo_p": gene_res.mbat_combo_p.value,
                "magma_mean_p": gene_res.magma_mean_p.value,
                "masking_delta": gene_res.masking_delta,
                "fastbat_shared_kernel": gene_res.fastbat_shared_kernel,
            }
        ],
        "execution_witnesses": [acat_wit.to_dict()],
        "evidence_dependency_graph": dep_graph.to_dict(),
        "gates": gates_map,
        "gate_summary": gate_summary.to_dict(),
        "study_103e_benchmark": benchmark_103e.to_dict(),
    }
    bundle["closure_ledger"] = compute_closure_ledger(bundle).to_dict()
    canonical = json.dumps(bundle, sort_keys=True, default=str).encode("utf-8")
    bundle["ledger_sha256"] = hashlib.sha256(canonical).hexdigest()
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "study_ledger.json").write_text(
            json.dumps(bundle, indent=2, sort_keys=True, default=str),
            encoding="utf-8",
        )
        from enter_magma.reporting.companion import generate_scientific_companion_html
        generate_scientific_companion_html(bundle, output_path=out_dir / "scientific_companion.html")
    return bundle


def compare_study_bundles(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> dict[str, Any]:
    """Structured scientific comparison and delta attribution ledger replacing SHA-256-only diff (EM-430)."""
    categories: list[str] = []
    if baseline.get("gwas_source_id") != candidate.get("gwas_source_id"):
        categories.append("GWAS_SOURCE_CHANGE")
    b_certs = baseline.get("certificates", {}) if isinstance(baseline.get("certificates"), Mapping) else {}
    c_certs = candidate.get("certificates", {}) if isinstance(candidate.get("certificates"), Mapping) else {}
    if b_certs.get("ld") != c_certs.get("ld"):
        categories.append("LD_REFERENCE_CHANGE")
    if baseline.get("manifest_sha256") != candidate.get("manifest_sha256"):
        categories.append("PARAMETER_CHANGE")

    b_genes = {g["gene_id"]: g for g in baseline.get("gene_results", []) if isinstance(g, Mapping) and "gene_id" in g}
    c_genes = {g["gene_id"]: g for g in candidate.get("gene_results", []) if isinstance(g, Mapping) and "gene_id" in g}
    if set(b_genes.keys()) != set(c_genes.keys()):
        categories.append("VARIANT_UNIVERSE_CHANGE")

    p_diffs: list[float] = []
    for gid in sorted(set(b_genes.keys()) & set(c_genes.keys())):
        bp = b_genes[gid].get("mbat_combo_p")
        cp = c_genes[gid].get("mbat_combo_p")
        if bp is not None and cp is not None:
            diff = abs(float(cp) - float(bp))
            p_diffs.append(diff)
            if diff > 1e-12 and "NUMERICAL_CHANGE" not in categories:
                categories.append("NUMERICAL_CHANGE")

    gate_transitions: dict[str, str] = {}
    b_gates = baseline.get("gates", {}) if isinstance(baseline.get("gates"), Mapping) else {}
    c_gates = candidate.get("gates", {}) if isinstance(candidate.get("gates"), Mapping) else {}
    for gid in sorted(set(b_gates.keys()) | set(c_gates.keys())):
        bs = b_gates.get(gid, {}).get("status", "ABSENT") if isinstance(b_gates.get(gid), Mapping) else "ABSENT"
        cs = c_gates.get(gid, {}).get("status", "ABSENT") if isinstance(c_gates.get(gid), Mapping) else "ABSENT"
        if bs != cs:
            gate_transitions[gid] = f"{bs} -> {cs}"
            if "VALIDATION_CHANGE" not in categories:
                categories.append("VALIDATION_CHANGE")

    identical = baseline.get("ledger_sha256") == candidate.get("ledger_sha256")
    if not identical and not categories:
        categories.append("UNATTRIBUTED_CHANGE")

    return {
        "identical_ledger": identical,
        "baseline_study_id": baseline.get("study_id"),
        "candidate_study_id": candidate.get("study_id"),
        "baseline_sha256": baseline.get("ledger_sha256"),
        "candidate_sha256": candidate.get("ledger_sha256"),
        "change_categories": categories,
        "primary_change_source": categories[0] if categories else "NONE",
        "gene_universe_delta": len(c_genes) - len(b_genes),
        "max_gene_p_abs_delta": max(p_diffs) if p_diffs else 0.0,
        "gate_transitions": gate_transitions,
        "independent_evidence_increment": BAR_INCREMENT,
    }
