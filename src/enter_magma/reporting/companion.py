"""Offline ENTER-MAGMA Scientific Companion HTML report generator (§18).

Generates a self-contained, offline HTML5 scientific report inspired by
enter.grok.me with:
- 16 structured navigation sections (§18.1)
- Three interpretation modes: Grounded, Develop, Plain (§18.2)
- Interactive inline SVG Evidence Dependency Graph (§18.3)
- Dynamically derived Open Scientific Obligations (§18.4)
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

from enter_magma.registry.methods import DEFAULT_METHOD_REGISTRY, ValidationState


COMPANION_SECTIONS: Tuple[Tuple[str, str], ...] = (
    ("overview", "Overview"),
    ("inputs", "Inputs"),
    ("variant-universe", "Variant Universe"),
    ("ld-geometry", "LD Geometry"),
    ("mappings", "Mappings"),
    ("gene-associations", "Gene Associations"),
    ("effector-candidates", "Effector Candidates"),
    ("pathways", "Pathways"),
    ("single-cell", "Single Cell"),
    ("spatial", "Spatial"),
    ("connections", "Connections"),
    ("contradictions", "Contradictions"),
    ("calibration", "Calibration"),
    ("problems", "Problems"),
    ("plain", "Plain"),
    ("provenance", "Provenance"),
)


@dataclass(frozen=True)
class OpenObligation:
    """An open scientific obligation dynamically derived from execution records."""

    obligation: str
    status: str  # "OPEN", "NOT_RUN", "UNVERIFIED", "PARTIALLY_ESTABLISHED", "CLOSED"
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
    """Derive open scientific obligations strictly from actual execution records (§18.4)."""
    obligations: list[OpenObligation] = []

    gates = study_bundle.get("gates", {})
    gate_c = gates.get("C", {}) if isinstance(gates, Mapping) else {}
    gate_e = gates.get("E", {}) if isinstance(gates, Mapping) else {}

    # 1. Official MAGMA / GCTA parity
    if gate_c.get("status") == "PASSED":
        obligations.append(
            OpenObligation(
                obligation="Official MAGMA / GCTA parity",
                status="CLOSED",
                consequence="Reference comparison executed and passed tolerance.",
                derived_from="gate:C",
            )
        )
    else:
        obligations.append(
            OpenObligation(
                obligation="Official MAGMA / GCTA parity",
                status="OPEN",
                consequence="Native method labels required; external binary equivalence not established.",
                derived_from=f"gate:C ({gate_c.get('status', 'NOT_RUN')})",
            )
        )

    # 2. Multi-gamma null calibration
    if gate_e.get("status") == "PASSED":
        obligations.append(
            OpenObligation(
                obligation="mBAT multi-gamma null calibration",
                status="PARTIALLY_ESTABLISHED",
                consequence="Finite synthetic null check passed; genome-scale empirical calibration remains scoped.",
                derived_from="gate:E",
            )
        )
    else:
        obligations.append(
            OpenObligation(
                obligation="mBAT multi-gamma null calibration",
                status="OPEN",
                consequence="Limited validation scope until calibration profile runs.",
                derived_from=f"gate:E ({gate_e.get('status', 'NOT_RUN')})",
            )
        )

    # 3. LD uncertainty coverage
    ld_cov_verified = bool(study_bundle.get("ld_coverage_verified", False))
    obligations.append(
        OpenObligation(
            obligation="LD uncertainty coverage",
            status="CLOSED" if ld_cov_verified else "OPEN",
            consequence=(
                "Coverage verified on registered panel."
                if ld_cov_verified
                else "Heuristic interval only (coverage_verified=False)."
            ),
            derived_from="contracts:CertificationInterval",
        )
    )

    # 4. FLAMES probability calibration
    flames_calibrated = bool(study_bundle.get("effector_probability_calibrated", False))
    obligations.append(
        OpenObligation(
            obligation="FLAMES probability calibration",
            status="CLOSED" if flames_calibrated else "OPEN",
            consequence=(
                "Held-out calibration verified."
                if flames_calibrated
                else "Relative locus ranking only (ENTER_LOCUS_FUSION_V1); not calibrated probability."
            ),
            derived_from="effector:flames_fusion",
        )
    )

    # 5. Independent pathway replication
    n_indep_gwas = int(study_bundle.get("n_independent_gwas_sources", 1))
    obligations.append(
        OpenObligation(
            obligation="Independent pathway replication",
            status="CLOSED" if n_indep_gwas >= 2 else "NOT_RUN",
            consequence=(
                f"{n_indep_gwas} independent GWAS sources registered."
                if n_indep_gwas >= 2
                else "No independent replication claim permitted (single GWAS origin)."
            ),
            derived_from=f"evidence_graph:n_independent_gwas={n_indep_gwas}",
        )
    )

    # 6. Spatial S-LDSC backend
    spatial_ldsc_verified = bool(study_bundle.get("spatial_sldsc_verified", False))
    obligations.append(
        OpenObligation(
            obligation="Spatial S-LDSC backend",
            status="CLOSED" if spatial_ldsc_verified else "UNVERIFIED",
            consequence=(
                "Annotation-specific LD scores and block jackknife verified."
                if spatial_ldsc_verified
                else "No S-LDSC claim unless spatial_sldsc_bridge executed with reference LD."
            ),
            derived_from="cellular:spatial",
        )
    )

    # 7. Donor independence
    n_donors = int(study_bundle.get("n_donors", 0))
    obligations.append(
        OpenObligation(
            obligation="Donor independence",
            status="PARTIALLY_ESTABLISHED" if n_donors >= 3 else "OPEN",
            consequence=(
                f"Donor-level inference evaluated across {n_donors} donors."
                if n_donors >= 3
                else "Restricted cellular interpretation; cell count cannot replace donor count."
            ),
            derived_from=f"cellular:n_donors={n_donors}",
        )
    )

    return tuple(obligations)


def _render_dependency_svg(study_bundle: Mapping[str, Any]) -> str:
    gwas_id = html.escape(str(study_bundle.get("gwas_source_id", "GWAS_SOURCE_01")))
    n_indep = int(study_bundle.get("n_independent_gwas_sources", 1))
    return f"""
<svg viewBox="0 0 760 250" width="100%" role="img" aria-label="Evidence Dependency Graph" style="max-width:760px;background:#fafbfd;border:1px solid #d9e2ec;border-radius:8px;">
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="#334e68" />
    </marker>
  </defs>
  <rect x="275" y="16" width="210" height="40" rx="6" fill="#102a43" />
  <text x="380" y="41" text-anchor="middle" fill="#ffffff" font-size="13" font-family="sans-serif">{gwas_id}</text>

  <line x1="330" y1="56" x2="140" y2="104" stroke="#334e68" stroke-width="1.8" marker-end="url(#arrow)" />
  <line x1="380" y1="56" x2="380" y2="104" stroke="#334e68" stroke-width="1.8" marker-end="url(#arrow)" />
  <line x1="430" y1="56" x2="620" y2="104" stroke="#334e68" stroke-width="1.8" marker-end="url(#arrow)" />

  <rect x="55" y="106" width="170" height="38" rx="6" fill="#d9e2ec" stroke="#486581" />
  <text x="140" y="129" text-anchor="middle" fill="#102a43" font-size="12" font-family="sans-serif">mBAT-combo (Native)</text>

  <rect x="295" y="106" width="170" height="38" rx="6" fill="#d9e2ec" stroke="#486581" />
  <text x="380" y="129" text-anchor="middle" fill="#102a43" font-size="12" font-family="sans-serif">MAGMA-mean / GLS</text>

  <rect x="535" y="106" width="170" height="38" rx="6" fill="#d9e2ec" stroke="#486581" />
  <text x="620" y="129" text-anchor="middle" fill="#102a43" font-size="12" font-family="sans-serif">Spatial S-LDSC Bridge</text>

  <line x1="140" y1="144" x2="340" y2="190" stroke="#9fb3c8" stroke-dasharray="4 3" stroke-width="1.6" marker-end="url(#arrow)" />
  <line x1="380" y1="144" x2="380" y2="190" stroke="#9fb3c8" stroke-dasharray="4 3" stroke-width="1.6" marker-end="url(#arrow)" />
  <line x1="620" y1="144" x2="420" y2="190" stroke="#9fb3c8" stroke-dasharray="4 3" stroke-width="1.6" marker-end="url(#arrow)" />

  <rect x="215" y="192" width="330" height="42" rx="6" fill="#fffbeb" stroke="#d97706" />
  <text x="380" y="217" text-anchor="middle" fill="#92400e" font-size="12" font-family="sans-serif">DEPENDENT_REANALYSIS · Independent GWAS: {n_indep}</text>
</svg>
"""


def generate_scientific_companion_html(
    study_bundle: Mapping[str, Any],
    output_path: Optional[str | Path] = None,
) -> str:
    """Generate the offline self-contained ENTER-MAGMA Scientific Companion HTML (§18)."""
    study_id = html.escape(str(study_bundle.get("study_id", "ENTER_MAGMA_STUDY")))
    sis_version = html.escape(str(study_bundle.get("sis_version", "2.1")))
    obligations = derive_open_obligations(study_bundle)

    nav_links = "\n".join(
        f'<a href="#{sec_id}">{html.escape(label)}</a>'
        for sec_id, label in COMPANION_SECTIONS
    )

    obligation_rows = "\n".join(
        f"<tr><td>{html.escape(o.obligation)}</td>"
        f"<td><span class='badge badge-{o.status.lower()}'>{html.escape(o.status)}</span></td>"
        f"<td>{html.escape(o.consequence)}</td>"
        f"<td><code>{html.escape(o.derived_from)}</code></td></tr>"
        for o in obligations
    )

    method_rows = "\n".join(
        f"<tr><td><code>{html.escape(m.method_id)}</code></td>"
        f"<td>{html.escape(m.implementation_kind.value)}</td>"
        f"<td>{html.escape(m.numerical_equivalence.value)}</td>"
        f"<td>{html.escape(m.reference_software)}</td></tr>"
        for m in DEFAULT_METHOD_REGISTRY.values()
    )

    bundle_json = html.escape(json.dumps(dict(study_bundle), indent=2, sort_keys=True, default=str))
    dep_svg = _render_dependency_svg(study_bundle)

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>ENTER-MAGMA Scientific Companion — {study_id}</title>
<style>
  :root {{ --bg:#f8fafc; --fg:#102a43; --muted:#486581; --card:#ffffff; --border:#d9e2ec; --accent:#1d4ed8; }}
  body {{ margin:0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:var(--bg); color:var(--fg); line-height:1.55; }}
  .layout {{ display:grid; grid-template-columns:230px 1fr; min-height:100vh; }}
  nav {{ background:#102a43; color:#f0f4f8; padding:18px 14px; position:sticky; top:0; height:100vh; overflow-y:auto; box-sizing:border-box; }}
  nav h1 {{ font-size:15px; margin:0 0 10px 0; letter-spacing:0.03em; }}
  nav a {{ display:block; color:#bcccdc; text-decoration:none; padding:5px 8px; border-radius:5px; font-size:13px; }}
  nav a:hover {{ background:#243b53; color:#ffffff; }}
  main {{ padding:24px 32px; max-width:980px; }}
  .toolbar {{ display:flex; gap:10px; align-items:center; margin-bottom:20px; padding:10px 14px; background:var(--card); border:1px solid var(--border); border-radius:8px; }}
  .mode-btn {{ border:1px solid var(--border); background:#f0f4f8; color:var(--fg); padding:6px 12px; border-radius:6px; cursor:pointer; font-weight:600; font-size:13px; }}
  .mode-btn.active {{ background:var(--accent); color:#ffffff; border-color:var(--accent); }}
  section {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:18px 22px; margin-bottom:18px; }}
  h2 {{ margin-top:0; font-size:18px; border-bottom:1px solid var(--border); padding-bottom:6px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ text-align:left; padding:8px; border-bottom:1px solid #e2e8f0; }}
  th {{ background:#f0f4f8; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:12px; font-size:11px; font-weight:700; }}
  .badge-open, .badge-unverified {{ background:#fef3c7; color:#92400e; }}
  .badge-not_run {{ background:#fee2e2; color:#991b1b; }}
  .badge-partially_established {{ background:#e0f2fe; color:#075985; }}
  .badge-closed {{ background:#dcfce7; color:#166534; }}
  .mode-develop, .mode-plain {{ display:none; }}
  body[data-mode="develop"] .mode-develop {{ display:block; }}
  body[data-mode="plain"] .mode-plain {{ display:block; }}
  body[data-mode="plain"] .mode-grounded {{ display:none; }}
  pre {{ background:#0f172a; color:#e2e8f0; padding:12px; border-radius:6px; overflow-x:auto; font-size:12px; }}
</style>
</head>
<body data-mode="grounded">
<div class="layout">
  <nav>
    <h1>ENTER-MAGMA Companion</h1>
    <div style="font-size:11px;color:#9fb3c8;margin-bottom:12px;">Study: {study_id} · SIS {sis_version} · BAR_INCREMENT=0</div>
    {nav_links}
  </nav>
  <main>
    <div class="toolbar">
      <strong>Interpretation Mode:</strong>
      <button class="mode-btn active" onclick="setMode('grounded', this)">Grounded</button>
      <button class="mode-btn" onclick="setMode('develop', this)">Develop</button>
      <button class="mode-btn" onclick="setMode('plain', this)">Plain</button>
    </div>

    <section id="overview">
      <h2>Overview</h2>
      <div class="mode-grounded">
        <p><strong>Study:</strong> {study_id} | <strong>ENTER-SIS:</strong> {sis_version} | <strong>Standing Invariants:</strong> <code>BAR_INCREMENT = 0</code>, <code>MISS != 0.0</code>.</p>
        <p>Grounded mode reports strictly executed methods, validated inputs, and registered evidence without elevating approximations or heuristic scores to calibrated claims.</p>
      </div>
      <div class="mode-develop">
        <p><em>Develop overlay active:</em> Experimental evidence geometry (MAG-801–MAG-804), sensitivity analyses, and open alternative hypotheses are displayed alongside grounded outputs.</p>
      </div>
      <div class="mode-plain">
        <p>This report summarizes which genetic signals remain supported after accounting for linkage disequilibrium, variant-to-gene mapping limits, pathway overlap, and sample structure. Where multiple nearby genes share genetic information, the analysis explicitly refrains from naming a single responsible gene.</p>
      </div>
    </section>

    <section id="inputs">
      <h2>Inputs &amp; Method Identity Registry</h2>
      <table>
        <thead><tr><th>Method ID</th><th>Implementation</th><th>Validation State</th><th>Reference Target</th></tr></thead>
        <tbody>{method_rows}</tbody>
      </table>
    </section>

    <section id="variant-universe"><h2>Variant Universe</h2><p>Canonical build-aware variant keys (<code>chr:pos:a1:a2</code>) and palindrome/strand harmonization records are tracked per MAG-201.</p></section>
    <section id="ld-geometry"><h2>LD Geometry</h2><p>Raw vs regularized LD hashes are separated (MAG-203), and spectral compression is distinguished from LD reference uncertainty (MAG-204).</p></section>
    <section id="mappings"><h2>Mappings</h2><p>Observed Hi-C contacts are separated from positional fallback (MAG-301); eQTL FDR inputs are strictly validated in <code>[0, 1]</code> (MAG-302).</p></section>
    <section id="gene-associations"><h2>Gene Associations</h2><p>Multi-gamma mBAT-combo component records, log-space probabilities (MAG-404), and non-overmerging LD duplicate audits (MAG-406) are preserved.</p></section>
    <section id="effector-candidates"><h2>Effector Candidates</h2><p>LOCO feature folds are cryptographically manifested (MAG-504), missing annotations remain typed (MAG-503), and locus fusion scores are separated from calibrated probabilities (MAG-501).</p></section>
    <section id="pathways"><h2>Pathways</h2><p>Cholesky-whitened GLS competitive tests (MAG-601) and streaming overlap-aware permutation nulls with Wilson CIs (MAG-603) guard against hub inflation.</p></section>
    <section id="single-cell"><h2>Single Cell</h2><p>Target genes are never reused as negative controls (MAG-701), and biological donor counts are separated from cell counts (MAG-703).</p></section>
    <section id="spatial"><h2>Spatial</h2><p>Direct SNP OLS is separated from reference-LD spatial S-LDSC with genomic block jackknife SE (MAG-705, MAG-706).</p></section>

    <section id="connections">
      <h2>Connections — Evidence Dependency Graph</h2>
      {dep_svg}
    </section>

    <section id="contradictions"><h2>Contradictions &amp; Non-Independent Reanalysis</h2><p>Multiple methods applied to one GWAS share a single primary genetic origin and are explicitly tagged <code>DEPENDENT_REANALYSIS</code>.</p></section>
    <section id="calibration"><h2>Calibration</h2><p>Reference comparisons evaluate absolute error, relative error, log10-p error, threshold/rank/missingness disagreements (MAG-1003), and finite Monte Carlo null SE (MAG-1004).</p></section>

    <section id="problems">
      <h2>Open Scientific Obligations</h2>
      <table>
        <thead><tr><th>Obligation</th><th>Status</th><th>Consequence</th><th>Derived From</th></tr></thead>
        <tbody>{obligation_rows}</tbody>
      </table>
    </section>

    <section id="plain">
      <h2>Plain-Language Summary</h2>
      <p>Genetic association under a registered statistical model indicates statistical enrichment, not proof of biological causation. Whenever reference parity, donor independence, or probability calibration remains open, the corresponding obligation is flagged above.</p>
    </section>

    <section id="provenance">
      <h2>Provenance &amp; Execution Ledger</h2>
      <pre>{bundle_json}</pre>
    </section>
  </main>
</div>
<script>
function setMode(mode, btn) {{
  document.body.setAttribute('data-mode', mode);
  document.querySelectorAll('.mode-btn').forEach(b => b.classList.remove('active'));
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
