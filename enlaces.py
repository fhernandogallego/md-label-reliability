"""Descriptores de las unidades repetidas de HTP-MD y tipo de enlace en los conectores."""
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

PAT = {k: Chem.MolFromSmarts(s) for k, s in {
    "eter": "[OX2;!$(O[CX3]=O)]([#6])[#6]", "carbonato": "[OX2][CX3](=O)[OX2]", "uretano": "[NX3][CX3](=O)[OX2]",
    "amida": "[#6][CX3](=O)[NX3]", "amina": "[NX3;!$(N[CX3]=O);!$(N[SX4])]"}.items()}


def unidad_cerrada(smi):
    """Cierra el enlace marcado y clasifica solo ese carbonilo, incluso si hay otros en la unidad."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        raise ValueError(f"SMILES inválido: {smi}")
    def extremo(simbolo):
        marcas = [x for x in m.GetAtoms() if x.GetSymbol() == simbolo]
        if len(marcas) != 1 or marcas[0].GetDegree() != 1:
            raise ValueError(f"Conector {simbolo} ambiguo: {smi}")
        return marcas[0], marcas[0].GetNeighbors()[0]

    cu, x = extremo("Cu")
    au, carbonilo = extremo("Au")
    oxo = [v for v in carbonilo.GetBonds() if v.GetBondType() == Chem.BondType.DOUBLE
           and v.GetOtherAtom(carbonilo).GetSymbol() == "O"]
    vecinos = [v.GetOtherAtom(carbonilo).GetSymbol() for v in carbonilo.GetBonds()
               if v.GetBondType() == Chem.BondType.SINGLE and v.GetOtherAtom(carbonilo).GetIdx() != au.GetIdx()]
    if carbonilo.GetSymbol() != "C" or len(oxo) != 1 or len(vecinos) != 1:
        raise ValueError(f"Se esperaba un carbonilo terminal junto a Au: {smi}")
    # Cualquiera de las dos orientaciones N/O da el mismo carbamato.
    par = "".join(sorted((x.GetSymbol(), vecinos[0])))
    clases = {"OO": "carbonato", "NO": "uretano", "NN": "urea"}
    if par not in clases:
        raise ValueError(f"Enlace inesperado {par}: {smi}")
    a, b = x.GetIdx(), carbonilo.GetIdx()
    cadena = set(Chem.GetShortestPath(m, a, b))
    rw = Chem.RWMol(m); rw.AddBond(a, b, Chem.BondType.SINGLE)
    for i in sorted([cu.GetIdx(), au.GetIdx()], reverse=True): rw.RemoveAtom(i)
    c = rw.GetMol(); Chem.SanitizeMol(c)
    return c, len(cadena), clases[par]


def descriptores(smi):
    m, n_cadena, enlace = unidad_cerrada(smi)
    n = m.GetNumHeavyAtoms(); cuenta = lambda k: len(m.GetSubstructMatches(PAT[k]))
    return {"pesados": n, "frac_O_eter": cuenta("eter") / n, "carbonatos": cuenta("carbonato"), "uretanos": cuenta("uretano"),
            "amidas": cuenta("amida"), "aminas": cuenta("amina"), "frac_csp3": rdMolDescriptors.CalcFractionCSP3(m),
            "frac_ramificacion": 1 - n_cadena / n, "fluor": sum(a.GetSymbol() == "F" for a in m.GetAtoms()),
            "enlace": enlace}


NOMBRES = ["pesados", "frac_O_eter", "carbonatos", "uretanos", "amidas", "aminas", "frac_csp3", "frac_ramificacion", "fluor"]
