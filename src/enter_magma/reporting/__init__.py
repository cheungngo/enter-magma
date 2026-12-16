"""Reporting subpackage for ENTER-MAGMA v2.0.0."""

from enter_magma.reporting.companion import (
    COMPANION_SECTIONS,
    OpenObligation,
    derive_open_obligations,
    generate_scientific_companion_html,
)

__all__ = [
    "COMPANION_SECTIONS",
    "OpenObligation",
    "derive_open_obligations",
    "generate_scientific_companion_html",
]
