"""Offline ENTER-MAGMA Scientific Companion v3 HTML report generator (EM-370 / EM-371)."""

from __future__ import annotations

import html
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

from enter_magma.contracts.obligations import compute_closure_ledger
from enter_magma.registry.methods import DEFAULT_METHOD_REGISTRY


COMPANION_SECTIONS: Tuple[Tuple[str, str], ...] = (
    ("overview", "01. Overview"),
    ("inputs", "02. Method Registry and Inputs"),
    ("variant-universe", "03. Variant Universe"),
    ("ld-geometry", "04. LD Geometry"),
    ("mappings", "05. Mappings"),
    ("gene-associations", "06. Gene Associations"),
    ("effector-candidates", "07. Effector Candidates"),
    ("pathways", "08. Pathways"),
    ("single-cell", "09. Single Cell"),
    ("spatial", "10. Spatial"),
    ("connections", "11. Connections"),
    ("contradictions", "12. Contradictions"),
    ("calibration", "13. Calibration and Gates"),
    ("problems", "14. Closure and Obligations"),
    ("plain", "15. Plain Summary"),
    ("provenance", "16. Provenance Ledger"),
)


@dataclass(frozen=True)
class OpenObligation:
    """An open scientific obligation dynamically derived from execution records."""

    obligation: str
    status: str
    consequence: str
    derived_from: str

    def to_dict(self) -> dict[str, str]:
        return {
            "obligation": self.obligation,
            "status": self.status,
            "consequence": self.consequence,
            "derived_from": self.derived_from,
        }


def derive_open_obligations(
    study_bundle: Mapping[str, Any],
) -> Tuple[OpenObligation, ...]:
    """Derive open scientific obligations strictly from actual execution records (§18.4 / EM-372)."""
    obligations: list[OpenObligation] = []
    gates = study_bundle.get("gates", {})
    gate_c = gates.get("C", {}) if isinstance(gates, Mapping) else {}
    gate_e = gates.get("E", {}) if isinstance(gates, Mapping) else {}

    if gate_c.get("status") == "PASSED":
        obligations.append(OpenObligation("Official MAGMA / GCTA parity", "CLOSED", "Reference comparison executed and passed tolerance.", "gate:C"))
    else:
        obligations.append(OpenObligation("Official MAGMA / GCTA parity", "OPEN", "Native method labels required; external binary equivalence not established.", f"gate:C ({gate_c.get('status', 'NOT_RUN')})"))

    if gate_e.get("status") == "PASSED":
        obligations.append(OpenObligation("mBAT multi-gamma null calibration", "PARTIALLY_ESTABLISHED", "Registered calibration artifact passed within stated domain.", "gate:E"))
    else:
        obligations.append(OpenObligation("mBAT multi-gamma null calibration", "OPEN", "Limited validation scope until calibration profile runs.", f"gate:E ({gate_e.get('status', 'NOT_RUN')})"))

    ld_cov_verified = bool(study_bundle.get("ld_coverage_verified", False))
    obligations.append(
        OpenObligation(
            "LD uncertainty coverage",
            "CLOSED" if ld_cov_verified else "OPEN",
            "Coverage verified on registered panel." if ld_cov_verified else "Heuristic interval only (coverage_verified=False).",
            "contracts:CertificationInterval",
        )
    )

    flames_calibrated = bool(study_bundle.get("effector_probability_calibrated", False))
    obligations.append(
        OpenObligation(
            "FLAMES probability calibration",
            "CLOSED" if flames_calibrated else "OPEN",
            "Held-out calibration verified." if flames_calibrated else "Relative locus ranking only (ENTER_LOCUS_FUSION_V1); not calibrated probability.",
            "effector:flames_fusion",
        )
    )

    n_indep_gwas = int(study_bundle.get("n_independent_gwas_sources", 1))
    obligations.append(
        OpenObligation(
            "Independent pathway replication",
            "CLOSED" if n_indep_gwas >= 2 else "NOT_RUN",
            f"{n_indep_gwas} independent GWAS sources registered." if n_indep_gwas >= 2 else "No independent replication claim permitted (single GWAS origin).",
            f"evidence_graph:n_independent_gwas={n_indep_gwas}",
        )
    )

    spatial_ldsc_verified = bool(study_bundle.get("spatial_sldsc_verified", False))
    obligations.append(
        OpenObligation(
            "Spatial S-LDSC backend",
            "CLOSED" if spatial_ldsc_verified else "UNVERIFIED",
            "Annotation-specific LD scores and block jackknife verified." if spatial_ldsc_verified else "No S-LDSC claim unless spatial_sldsc_bridge executed with reference LD.",
            "cellular:spatial",
        )
    )

    n_donors = int(study_bundle.get("n_donors", 0))
    obligations.append(
        OpenObligation(
            "Donor independence",
            "PARTIALLY_ESTABLISHED" if n_donors >= 3 else "OPEN",
            f"Donor-level inference evaluated across {n_donors} donors." if n_donors >= 3 else "Restricted cellular interpretation; cell count cannot replace donor count.",
            f"cellular:n_donors={n_donors}",
        )
    )
    return tuple(obligations)


def _render_dependency_svg(study_bundle: Mapping[str, Any]) -> str:
    """Dynamically render the Evidence Dependency Graph SVG from actual bundle edges (EM-370)."""
    dep = study_bundle.get("evidence_dependency_graph", {})
    edges = dep.get("edges", []) if isinstance(dep, Mapping) else []
    gwas_id = html.escape(str(study_bundle.get("gwas_source_id", "GWAS_SOURCE_01")))
    n_indep = int(study_bundle.get("n_independent_gwas_sources", 1))

    targets: list[str] = []
    for e in edges:
        if isinstance(e, Mapping) and e.get("target_node"):
            t = str(e["target_node"])
            if t not in targets:
                targets.append(t)
    if not targets:
        targets = ["gene_association", "pathway_analysis", "cgr_adjudication"]
    targets = targets[:4]

    n_t = len(targets)
    width = 760
    step = width / (n_t + 1)
    boxes = []
    lines_top = []
    lines_bot = []
    for i, t in enumerate(targets, start=1):
        cx = int(step * i)
        label = html.escape(t[:24])
        lines_top.append(f'<line x1="380" y1="56" x2="{cx}" y2="104" stroke="#334e68" stroke-width="1.8" marker-end="url(#arrow)" />')
        boxes.append(f'<rect x="{cx - 82}" y="106" width="164" height="38" rx="6" fill="#d9e2ec" stroke="#486581" /><text x="{cx}" y="129" text-anchor="middle" fill="#102a43" font-size="11.5" font-family="sans-serif">{label}</text>')
        lines_bot.append(f'<line x1="{cx}" y1="144" x2="380" y2="190" stroke="#9fb3c8" stroke-dasharray="4 3" stroke-width="1.6" marker-end="url(#arrow)" />')

    return f"""
<svg viewBox="0 0 760 250" width="100%" role="img" aria-label="Dynamic Evidence Dependency Graph" style="max-width:760px;background:#fafbfd;border:1px solid #d9e2ec;border-radius:8px;">
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="#334e68" />
    </marker>
  </defs>
  <rect x="255" y="16" width="250" height="40" rx="6" fill="#102a43" />
  <text x="380" y="41" text-anchor="middle" fill="#ffffff" font-size="12.5" font-family="sans-serif">{gwas_id}</text>
  {"".join(lines_top)}
  {"".join(boxes)}
  {"".join(lines_bot)}
  <rect x="200" y="192" width="360" height="42" rx="6" fill="#fffbeb" stroke="#d97706" />
  <text x="380" y="217" text-anchor="middle" fill="#92400e" font-size="12" font-family="sans-serif">DEPENDENT_REANALYSIS · Independent GWAS: {n_indep} · BAR_INCREMENT=0</text>
</svg>
"""


def generate_scientific_companion_html(
    study_bundle: Mapping[str, Any],
    output_path: Optional[str | Path] = None,
) -> str:
    """Generate the offline self-contained ENTER-MAGMA v3 Scientific Companion HTML (EM-370/EM-371)."""
    study_id = html.escape(str(study_bundle.get("study_id", "ENTER_MAGMA_STUDY")))
    study_mode = html.escape(str(study_bundle.get("study_mode", "synthetic_validation")))
    sis_version = html.escape(str(study_bundle.get("sis_version", "2.1")))
    obligations = derive_open_obligations(study_bundle)
    closure = compute_closure_ledger(study_bundle)

    nav_links = "\n".join(
        f'<a href="#{sec_id}">{html.escape(label)}</a>'
        for sec_id, label in COMPANION_SECTIONS
    )

    gene_results = study_bundle.get("gene_results", [])
    if isinstance(gene_results, list) and gene_results:
        gene_rows = "\n".join(
            f"<tr><td><code>{html.escape(str(g.get('gene_id', '')))}</code></td>"
            f"<td>{html.escape(str(g.get('mode', '')))}</td>"
            f"<td>{html.escape(str(g.get('mbat_combo_p', 'MISSING')))}</td>"
            f"<td>{html.escape(str(g.get('magma_mean_p', 'MISSING')))}</td>"
            f"<td>{html.escape(str(g.get('masking_delta', '')))}</td></tr>"
            for g in gene_results
            if isinstance(g, Mapping)
        )
        gene_table = f"<table><thead><tr><th>Gene</th><th>Mode</th><th>mBAT-combo p</th><th>MAGMA-mean p</th><th>Masking Delta</th></tr></thead><tbody>{gene_rows}</tbody></table>"
    else:
        gene_table = "<p><em>No gene association records were executed in this study bundle.</em></p>"

    gates = study_bundle.get("gates", {}) if isinstance(study_bundle.get("gates"), Mapping) else {}
    gate_rows = "\n".join(
        f"<tr><td><strong>Gate {html.escape(str(gid))}</strong></td>"
        f"<td>{html.escape(str(g.get('name', '')))}</td>"
        f"<td><span class='badge badge-{html.escape(str(g.get('status', 'NOT_RUN')).lower())}'>{html.escape(str(g.get('status', 'NOT_RUN')))}</span></td>"
        f"<td>{html.escape(str(g.get('checks_executed', 0)))}</td></tr>"
        for gid, g in sorted(gates.items())
        if isinstance(g, Mapping)
    )

    closure_rows = "\n".join(
        f"<tr><td>{html.escape(m.dimension)}</td>"
        f"<td><code>{m.completed} / {m.required}</code></td>"
        f"<td><span class='badge badge-{'closed' if m.status == 'CLOSED' else 'open'}'>{html.escape(m.status)}</span></td>"
        f"<td>{html.escape(m.reason_open or 'Satisfied within scope.')}</td></tr>"
        for m in closure.meters
    )

    obligation_rows = "\n".join(
        f"<tr><td>{html.escape(o.obligation)}</td>"
        f"<td><span class='badge badge-{o.status.lower()}'>{html.escape(o.status)}</span></td>"
        f"<td>{html.escape(o.consequence)}</td>"
        f"<td><code>{html.escape(o.derived_from)}</code></td></tr>"
        for o in obligations
    )

    method_rows = "\n".join(
        f"<tr data-validated='{'yes' if m.numerical_equivalence.value == 'VERIFIED' else 'no'}'>"
        f"<td><code>{html.escape(m.method_id)}</code></td>"
        f"<td>{html.escape(m.implementation_kind.value)}</td>"
        f"<td><code>{html.escape(m.validation_level.value)}</code></td>"
        f"<td>{html.escape(m.numerical_equivalence.value)}</td>"
        f"<td>{html.escape(m.reference_software)}</td></tr>"
        for m in DEFAULT_METHOD_REGISTRY.values()
    )

    pw_sum = study_bundle.get("pathway_summary", {})
    pw_html = (
        f"<p>Executed over <strong>{pw_sum.get('n_pathways', 0)}</strong> pathways: "
        f"naive significant = {pw_sum.get('naive_significant', 0)}, "
        f"overlap-aware significant = {pw_sum.get('overlap_aware_significant', 0)}.</p>"
        if isinstance(pw_sum, Mapping) and pw_sum.get("executed")
        else "<p><em>Pathway stage was not executed in this bundle (no pathways_path supplied).</em></p>"
    )

    bundle_json = html.escape(json.dumps(dict(study_bundle), indent=2, sort_keys=True, default=str))
    dep_svg = _render_dependency_svg(study_bundle)

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>ENTER-MAGMA Scientific Companion (v3.0) — {study_id}</title>
<style>
  :root {{ --bg:#f8fafc; --fg:#102a43; --muted:#486581; --card:#ffffff; --border:#d9e2ec; --accent:#0f766e; }}
  body {{ margin:0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:var(--bg); color:var(--fg); line-height:1.55; }}
  .layout {{ display:grid; grid-template-columns:240px 1fr; min-height:100vh; }}
  nav {{ background:#0f172a; color:#f0f4f8; padding:18px 14px; position:sticky; top:0; height:100vh; overflow-y:auto; box-sizing:border-box; }}
  nav h1 {{ font-size:15px; margin:0 0 8px 0; letter-spacing:0.03em; }}
  nav a {{ display:block; color:#cbd5e1; text-decoration:none; padding:5px 8px; border-radius:5px; font-size:12.5px; }}
  nav a:hover {{ background:#1e293b; color:#ffffff; }}
  main {{ padding:24px 32px; max-width:980px; }}
  .toolbar {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center; margin-bottom:20px; padding:10px 14px; background:var(--card); border:1px solid var(--border); border-radius:8px; }}
  .mode-btn {{ border:1px solid var(--border); background:#f1f5f9; color:var(--fg); padding:6px 12px; border-radius:6px; cursor:pointer; font-weight:600; font-size:13px; }}
  .mode-btn.active {{ background:var(--accent); color:#ffffff; border-color:var(--accent); }}
  section {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:18px 22px; margin-bottom:18px; }}
  h2 {{ margin-top:0; font-size:18px; border-bottom:1px solid var(--border); padding-bottom:6px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ text-align:left; padding:8px; border-bottom:1px solid #e2e8f0; }}
  th {{ background:#f1f5f9; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:12px; font-size:11px; font-weight:700; }}
  .badge-open, .badge-unverified {{ background:#fef3c7; color:#92400e; }}
  .badge-not_run, .badge-failed {{ background:#fee2e2; color:#991b1b; }}
  .badge-partially_established {{ background:#e0f2fe; color:#075985; }}
  .badge-closed, .badge-passed {{ background:#dcfce7; color:#166534; }}
  .mode-develop, .mode-plain {{ display:none; }}
  body[data-mode="develop"] .mode-develop {{ display:block; }}
  body[data-mode="plain"] .mode-plain {{ display:block; }}
  body[data-mode="plain"] .mode-grounded {{ display:none; }}
  body[data-filter="validated"] tr[data-validated="no"] {{ display:none; }}
  pre {{ background:#0f172a; color:#e2e8f0; padding:12px; border-radius:6px; overflow-x:auto; font-size:12px; }}
</style>
</head>
<body data-mode="grounded" data-filter="all">
<div class="layout">
  <nav>
    <h1>ENTER-MAGMA v3 Companion</h1>
    <div style="font-size:11px;color:#94a3b8;margin-bottom:12px;">Study: {study_id} · Mode: {study_mode} · SIS {sis_version} · BAR_INCREMENT=0</div>
    {nav_links}
  </nav>
  <main>
    <div class="toolbar">
      <strong>Mode:</strong>
      <button class="mode-btn active" onclick="setMode('grounded', this)">Grounded</button>
      <button class="mode-btn" onclick="setMode('develop', this)">Develop</button>
      <button class="mode-btn" onclick="setMode('plain', this)">Plain</button>
      <strong style="margin-left:12px;">Filter:</strong>
      <button class="mode-btn active" onclick="setFilter('all', this)">All Methods</button>
      <button class="mode-btn" onclick="setFilter('validated', this)">Reference-Validated Only</button>
    </div>

    <section id="overview">
      <h2>01. Overview</h2>
      <div class="mode-grounded">
        <p><strong>Study:</strong> {study_id} | <strong>Execution Mode:</strong> <code>{study_mode}</code> | <strong>Software Readiness:</strong> <code>{html.escape(closure.software_readiness)}</code> | <strong>Method Validation:</strong> <code>{html.escape(closure.method_validation)}</code> | <strong>Study Evidence:</strong> <code>{html.escape(closure.study_evidence)}</code>.</p>
        <p>Standing invariants: <code>BAR_INCREMENT = 0</code>, <code>MISS != 0.0</code>. Grounded mode reports strictly executed methods and recorded artifacts.</p>
      </div>
      <div class="mode-develop">
        <p><em>Develop overlay active:</em> Exploratory diagnostics, sensitivity comparisons, and open statistical conjectures are visible alongside grounded results without promoting confirmatory tiers.</p>
      </div>
      <div class="mode-plain">
        <p>This report summarizes which genetic associations are supported by the supplied data after accounting for linkage disequilibrium and overlap. Where multiple nearby genes share genetic evidence or external parity has not been run, those limits are explicitly marked.</p>
      </div>
    </section>

    <section id="inputs">
      <h2>02. Method Registry &amp; Inputs</h2>
      <table>
        <thead><tr><th>Method ID</th><th>Implementation</th><th>Level</th><th>Numerical Parity</th><th>Reference</th></tr></thead>
        <tbody>{method_rows}</tbody>
      </table>
    </section>

    <section id="variant-universe"><h2>03. Variant Universe</h2><p>Canonical build-aware variant keys (<code>chr:pos:a1:a2</code>) and row-level exclusion tracking are recorded in Stage 0 certificates.</p></section>
    <section id="ld-geometry"><h2>04. LD Geometry</h2><p>Matrix-bound LD certificates bind matrix SHA-256, variant order, allele orientation, and child transformations (<code>DRD</code> / <code>PRP^T</code>).</p></section>
    <section id="mappings"><h2>05. Mappings</h2><p>Observed Hi-C contacts remain strictly separated from positional fallback records (enforced by Gate D negative control).</p></section>
    <section id="gene-associations"><h2>06. Gene Associations</h2>{gene_table}</section>
    <section id="effector-candidates"><h2>07. Effector Candidates</h2><p>Effector probability calibration status: <code>{html.escape(str(bool(study_bundle.get('effector_probability_calibrated', False))))}</code>.</p></section>
    <section id="pathways"><h2>08. Pathways</h2>{pw_html}</section>
    <section id="single-cell"><h2>09. Single Cell</h2><p>Registered donor count: <code>{int(study_bundle.get('n_donors', 0))}</code> (cell count never substitutes for biological donor count).</p></section>
    <section id="spatial"><h2>10. Spatial</h2><p>Spatial S-LDSC verified: <code>{html.escape(str(bool(study_bundle.get('spatial_sldsc_verified', False))))}</code>.</p></section>

    <section id="connections">
      <h2>11. Connections — Dynamic Evidence Dependency Graph</h2>
      {dep_svg}
    </section>

    <section id="contradictions"><h2>12. Contradictions &amp; Non-Independent Reanalysis</h2><p>Distinct analyses of the same primary GWAS share one genetic origin (<code>n_independent_gwas_sources = {int(study_bundle.get('n_independent_gwas_sources', 1))}</code>).</p></section>

    <section id="calibration">
      <h2>13. Calibration &amp; Release Gates A–H</h2>
      <table>
        <thead><tr><th>Gate</th><th>Name</th><th>Status</th><th>Checks Executed</th></tr></thead>
        <tbody>{gate_rows}</tbody>
      </table>
    </section>

    <section id="problems">
      <h2>14. Scientific Closure Ledger &amp; Open Obligations</h2>
      <table>
        <thead><tr><th>Dimension</th><th>Progress</th><th>Status</th><th>Explanation</th></tr></thead>
        <tbody>{closure_rows}</tbody>
      </table>
      <h3 style="margin-top:18px;font-size:15px;">Open Obligations</h3>
      <table>
        <thead><tr><th>Obligation</th><th>Status</th><th>Consequence</th><th>Derived From</th></tr></thead>
        <tbody>{obligation_rows}</tbody>
      </table>
    </section>

    <section id="plain">
      <h2>15. Plain-Language Summary</h2>
      <p>Statistical association under a registered model is not proof of biological causation. Unexecuted external parity or calibration checks remain explicitly visible in the Scientific Closure Ledger above.</p>
    </section>

    <section id="provenance">
      <h2>16. Provenance &amp; Execution Ledger</h2>
      <pre>{bundle_json}</pre>
    </section>
  </main>
</div>
<script>
function setMode(mode, btn) {{
  document.body.setAttribute('data-mode', mode);
  btn.parentElement.querySelectorAll('.mode-btn').forEach(b => {{
    if (b.getAttribute('onclick').includes('setMode')) b.classList.remove('active');
  }});
  btn.classList.add('active');
}}
function setFilter(filt, btn) {{
  document.body.setAttribute('data-filter', filt);
  btn.parentElement.querySelectorAll('.mode-btn').forEach(b => {{
    if (b.getAttribute('onclick').includes('setFilter')) b.classList.remove('active');
  }});
  btn.classList.add('active');
}}
</script>
</body>
</html>
"""
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html_doc, encoding="utf-8")
    return html_doc
