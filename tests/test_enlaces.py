"""Casos de control para los conectores del conjunto HTP-MD."""
import unittest
from enlaces import descriptores


class Enlaces(unittest.TestCase):
    def test_dos_extremos(self):
        for x, y, clase in [("O", "O", "carbonato"), ("O", "N", "uretano"),
                            ("N", "O", "uretano"), ("N", "N", "urea")]:
            with self.subTest(x=x, y=y):
                d = descriptores(f"[Cu]{x}CC{y}C(=O)[Au]")
                self.assertEqual(d["enlace"], clase)
                self.assertEqual(d["uretanos"], int(clase == "uretano"))
                self.assertEqual(d["carbonatos"], int(clase == "carbonato"))

    def test_otro_carbamato_en_la_unidad(self):
        d = descriptores("[Cu]OCC(NC(=O)OC)OC(=O)[Au]")
        self.assertEqual(d["enlace"], "carbonato")
        self.assertEqual(d["uretanos"], 1)

    def test_sin_carbonilo_o_conector(self):
        for smi in ["[Cu]OCCOC[Au]", "[Cu]OCCOC(=O)O"]:
            with self.assertRaises(ValueError):
                descriptores(smi)
