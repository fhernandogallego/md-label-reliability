"""Pruebas de exclusión por enlace y de contrastes pareados."""
import unittest
import numpy as np
from transferencia import TIPOS, N_BINS, medidas, particiones, particiones_etiqueta, r_dentro


class Transferencia(unittest.TestCase):
    def test_sin_fuga_y_tamanos_iguales(self):
        clase = np.repeat(TIPOS, [7, 11, 5])
        test = np.arange(len(clase)) % 3 == 0
        vistos = {}
        for plan, tipo, tr, te in particiones(clase, test):
            self.assertFalse((tr & test).any())
            self.assertEqual(tr.sum(), ((clase != tipo) & ~test).sum())
            if plan == "fuera":
                self.assertFalse((clase[tr] == tipo).any())
            np.testing.assert_array_equal(te, test & (clase == tipo))
            vistos.setdefault(plan, np.zeros(len(clase), int))
            vistos[plan] += te
        self.assertEqual(len(vistos), 6)
        for cuenta in vistos.values():
            np.testing.assert_array_equal(cuenta, test.astype(int))

    def test_falta_una_clase(self):
        with self.assertRaises(ValueError):
            list(particiones(np.array(TIPOS), np.array([True, True, False])))

    def test_correlacion_y_error_por_remuestra(self):
        x = np.array([[1., 4., 7.], [1., 4., 4.]])
        ref = np.array([[1., 2., 3.], [1., 2., 2.]])
        r, mae = medidas(x, ref)
        np.testing.assert_allclose(r, [1., 1.])
        np.testing.assert_allclose(mae, [2., 4./3.])

    def test_control_de_etiquetas(self):
        rng = np.random.default_rng(0)
        clase = np.repeat(TIPOS, [300, 200, 100])
        y = rng.normal(size=len(clase)) + (clase == "carbonato")
        test = np.arange(len(clase)) % 5 == 0
        cortes = np.quantile(y[~test], np.linspace(0, 1, N_BINS + 1)[1:-1])
        b = np.searchsorted(cortes, y, side="right")
        for plan, tipo, tr, te in particiones_etiqueta(clase, test, y):
            fuera = ~test & (clase != tipo)
            self.assertFalse((tr & test).any())
            np.testing.assert_array_equal(np.bincount(b[tr], minlength=N_BINS),
                                          np.bincount(b[fuera], minlength=N_BINS))
            np.testing.assert_array_equal(te, test & (clase == tipo))

    def test_correlacion_dentro_de_clase(self):
        cls = np.array(["carbonato"]*3 + ["uretano"]*3 + ["urea"]*3)
        ref = np.array([0., 1., 2., 5., 6., 7., -3., -2., -1.])
        x = ref + np.repeat([10., -10., 0.], 3)   # Solo cambia el nivel de cada clase.
        self.assertAlmostEqual(float(r_dentro(x, ref, cls)), 1.)
        self.assertLess(np.corrcoef(x, ref)[0, 1], .5)

    def test_spearman_remuestras_con_empates(self):
        from transferencia import spearman
        from scipy.stats import spearmanr
        x = np.array([[1., 1., 4., 7.], [7., 4., 1., 1.]])
        y = np.array([[1., 2., 2., 5.], [3., 1., 2., 2.]])
        np.testing.assert_allclose(spearman(x, y), [spearmanr(a, b)[0] for a, b in zip(x, y)])
