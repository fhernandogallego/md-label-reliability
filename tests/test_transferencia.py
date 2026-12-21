"""Pruebas de exclusión por enlace y de contrastes pareados."""
import unittest
import numpy as np
from transferencia import TIPOS, medidas, particiones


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
