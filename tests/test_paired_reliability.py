"""El denominador emparejado sigue al sistema original, incluso si cambia el orden del CSV."""
import unittest
import numpy as np
import pandas as pd
from comun import fiabilidad_bootstrap


class PairedReliability(unittest.TestCase):
    def test_paired_resampling(self):
        x = pd.Series(np.arange(20, dtype=float))
        y = x + np.sin(x)
        original = (x**2).sort_index(ascending=False)
        rng = np.random.default_rng(42)
        idx = rng.integers(0, len(x), (100, len(x)))
        expected = 1 - np.var((x-y).values[idx], axis=1) / (2 * np.var(original.loc[x.index].values[idx], axis=1))
        actual = fiabilidad_bootstrap(x, y, original, n_boot=100, semilla=42, emparejado=True)
        np.testing.assert_allclose(actual["fiabilidad_ic95"], np.quantile(expected, [.025, .975]))
        with self.assertRaises(ValueError):
            fiabilidad_bootstrap(x, y, original.iloc[1:], emparejado=True)
