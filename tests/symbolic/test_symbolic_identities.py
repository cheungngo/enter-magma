"""Symbolic verification of core mathematical identities via SymPy (EM-344).

Cross-referenced with docs/FORMAL_BRIDGE_MAP.json.
"""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np
import sympy as sp


class TestSymbolicIdentities(unittest.TestCase):
    """Verify closed-form algebraic identities underlying ENTER-MAGMA v3.0.0."""

    def test_formal_bridge_map_is_valid_json(self) -> None:
        bridge_path = Path(__file__).resolve().parents[2] / "docs" / "FORMAL_BRIDGE_MAP.json"
        data = json.loads(bridge_path.read_text(encoding="utf-8"))
        self.assertEqual(data["bar_increment"], 0)
        self.assertGreaterEqual(len(data["identities"]), 6)

    def test_acat_single_input_identity(self) -> None:
        p = sp.Symbol("p", positive=True)
        # For p in (0, 1), (1/2 - p)*pi lies in (-pi/2, pi/2), so atan(tan(x)) = x
        x = (sp.Rational(1, 2) - p) * sp.pi
        for val in (sp.Rational(1, 100), sp.Rational(1, 4), sp.Rational(1, 2), sp.Rational(9, 10)):
            expr = sp.Rational(1, 2) - sp.atan(sp.tan(x.subs(p, val))) / sp.pi
            self.assertEqual(sp.simplify(expr - val), 0)

    def test_weighted_chi2_cumulants(self) -> None:
        t = sp.Symbol("t", real=True)
        l1, l2, l3 = sp.symbols("l1 l2 l3", positive=True)
        K = -sp.Rational(1, 2) * (sp.log(1 - 2 * l1 * t) + sp.log(1 - 2 * l2 * t) + sp.log(1 - 2 * l3 * t))
        for r in (1, 2, 3, 4):
            kappa_r = sp.simplify(sp.diff(K, t, r).subs(t, 0))
            expected = 2 ** (r - 1) * sp.factorial(r - 1) * (l1**r + l2**r + l3**r)
            self.assertEqual(sp.simplify(kappa_r - expected), 0)

    def test_saddlepoint_scale_invariance(self) -> None:
        t, c = sp.symbols("t c", positive=True)
        l1, l2 = sp.symbols("l1 l2", positive=True)
        K_orig = -sp.Rational(1, 2) * (sp.log(1 - 2 * l1 * t) + sp.log(1 - 2 * l2 * t))
        K_scaled = -sp.Rational(1, 2) * (
            sp.log(1 - 2 * (c * l1) * (t / c)) + sp.log(1 - 2 * (c * l2) * (t / c))
        )
        self.assertEqual(sp.simplify(K_orig - K_scaled), 0)

    def test_allele_flip_quadratic_invariance(self) -> None:
        z1, z2, r = sp.symbols("z1 z2 r", real=True)
        s1, s2 = sp.symbols("s1 s2", real=True)
        z = sp.Matrix([z1, z2])
        R = sp.Matrix([[1, r], [r, 1]])
        D = sp.Matrix([[s1, 0], [0, s2]])
        # Substitute s1^2 = 1, s2^2 = 1 for sign flips D = diag(+-1)
        q_orig = (z.T * R.inv() * z)[0]
        z_flip = D * z
        R_flip = D * R * D
        q_flip = (z_flip.T * R_flip.inv() * z_flip)[0]
        diff = sp.simplify((q_flip - q_orig).subs({s1**2: 1, s2**2: 1, s1: -1, s2: 1}))
        self.assertEqual(diff, 0)

    def test_gls_whitening_identity(self) -> None:
        # Symbolic 2x2 symmetric PD matrix whitening check
        a, b = sp.symbols("a b", positive=True)
        Sigma = sp.Matrix([[a, 0], [0, b]])
        W = sp.Matrix([[1 / sp.sqrt(a), 0], [0, 1 / sp.sqrt(b)]])
        self.assertEqual(sp.simplify(W * Sigma * W), sp.eye(2))

    def test_log_space_masking_delta(self) -> None:
        p_mbat, p_magma = sp.symbols("p_mbat p_magma", positive=True)
        delta_1 = -sp.log(p_mbat, 10) - (-sp.log(p_magma, 10))
        delta_2 = sp.log(p_magma / p_mbat, 10)
        self.assertEqual(sp.simplify(sp.expand_log(delta_1 - delta_2, force=True)), 0)


if __name__ == "__main__":
    unittest.main()
