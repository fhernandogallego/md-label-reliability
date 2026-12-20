"""Química del ruido: ¿qué rasgos del monómero acompañan a un ruido de corrida mayor? (exploratorio)

Pares de réplicas de estructuras distintas: los 94 de HTP-MD (original y réplica) y los 150 propios (htpeq_c1, htpeq_c2,
resultados/etiquetas_campana.csv), 244 sistemas de cribado. Por sistema: |diferencia| de ln D end-point (ruido) y media
(nivel de movilidad). Descriptores del monómero fijados de antemano (RDKit sobre mol_smiles, sin los átomos ficticios de
los extremos, con el enlace de la cadena cerrado): átomos pesados, fracción de O de éter, carbonatos, uretanos, amidas,
aminas, fracción de carbonos sp3, fracción de átomos fuera de la cadena principal (ramificación) y flúor.
  1. Rango de |diferencia| frente a cada descriptor: Spearman y parcial (residuos de rangos tras quitar nivel y fuente),
     con p de permutación y corrección de Benjamini–Hochberg para los nueve descriptores.
  2. Puente con la heterocedasticidad del texto: Spearman de cada descriptor con el nivel en la población de cribado.
  3. Ruido por clase de cadena (enlace uretano frente a carbonato, con/sin amida, con/sin éter): σ_run y razón con IC bootstrap.
Uso: python ruido_quimica.py → resultados/ruido_quimica.json, paper/numeros_quimica.tex, paper/tabla_quimica.tex
"""
import json
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from scipy import stats
from comun import N_BOOT, SEMILLA_BOOT, ic, originales_cribado

RDLogger.DisableLog("rdApp.*")
N_PERM = 10000
T = pd.read_csv("resultados/tabla_por_trayectoria.csv")
E = pd.read_csv("resultados/estructuras.csv")[["id", "mol_smiles"]]
A = pd.read_csv("resultados/etiquetas_campana.csv")
PAT = {k: Chem.MolFromSmarts(s) for k, s in {
    "eter": "[OX2;!$(O[CX3]=O)]([#6])[#6]", "carbonato": "[OX2][CX3](=O)[OX2]", "uretano": "[NX3][CX3](=O)[OX2]",
    "amida": "[#6][CX3](=O)[NX3]", "amina": "[NX3;!$(N[CX3]=O);!$(N[SX4])]"}.items()}


def unidad_cerrada(smi):
    """Unidad repetida con el enlace de la cadena: se quitan los átomos ficticios y se unen sus vecinos (Cu–X ... C(=O)–Au
    pasa a X–C(=O)), de modo que el enlace queda como carbonato (X = O) o uretano (X = N). Devuelve también la cadena
    principal (camino más corto entre los dos vecinos) en la molécula abierta."""
    m = Chem.MolFromSmiles(smi)
    cu = next(a for a in m.GetAtoms() if a.GetSymbol() == "Cu"); au = next(a for a in m.GetAtoms() if a.GetSymbol() == "Au")
    a, b = cu.GetNeighbors()[0].GetIdx(), au.GetNeighbors()[0].GetIdx()
    cadena = set(Chem.GetShortestPath(m, a, b))
    rw = Chem.RWMol(m); rw.AddBond(a, b, Chem.BondType.SINGLE)
    for i in sorted([cu.GetIdx(), au.GetIdx()], reverse=True): rw.RemoveAtom(i)
    c = rw.GetMol(); Chem.SanitizeMol(c)
    return c, len(cadena), m.GetAtomWithIdx(a).GetSymbol()


def descriptores(smi):
    m, n_cadena, enlace = unidad_cerrada(smi)
    n = m.GetNumHeavyAtoms(); cuenta = lambda k: len(m.GetSubstructMatches(PAT[k]))
    return {"pesados": n, "frac_O_eter": cuenta("eter") / n, "carbonatos": cuenta("carbonato"), "uretanos": cuenta("uretano"),
            "amidas": cuenta("amida"), "aminas": cuenta("amina"), "frac_csp3": rdMolDescriptors.CalcFractionCSP3(m),
            "frac_ramificacion": 1 - n_cadena / n, "fluor": sum(a.GetSymbol() == "F" for a in m.GetAtoms()),
            "enlace_uretano": float(enlace == "N")}


NOMBRES = ["pesados", "frac_O_eter", "carbonatos", "uretanos", "amidas", "aminas", "frac_csp3", "frac_ramificacion", "fluor"]

# ---------- Pares (244 sistemas) ----------
cortas = T[T.ns == 5].sort_values("id")
rep = cortas.groupby("sistema").filter(lambda g: len(g) == 2).sort_values(["sistema", "id"])
g = rep.groupby("sistema").D_extremos
H = pd.DataFrame({"x": np.log(g.first()), "y": np.log(g.last()), "fuente": "htpmd"})
P = A[A.lote == "campana_htpeq"].pivot_table(index="sistema", columns="modo", values="extremos")
O = pd.DataFrame({"x": P.htpeq_c1, "y": P.htpeq_c2, "fuente": "propia"})
D = pd.concat([H, O]); D["absdif"] = (D.x - D.y).abs(); D["nivel"] = (D.x + D.y) / 2
smi = originales_cribado(T).merge(E, on="id").set_index("sistema").mol_smiles
D = D.join(pd.DataFrame([descriptores(smi[s]) for s in D.index], index=D.index))
assert len(D) == 244 and D[NOMBRES].notna().all().all()


def residuo_rangos(v, Z):
    r = stats.rankdata(v); beta, *_ = np.linalg.lstsq(Z, r, rcond=None); return r - Z @ beta


Z = np.column_stack([np.ones(len(D)), stats.rankdata(D.nivel), (D.fuente == "propia").astype(float)])
rng = np.random.default_rng(SEMILLA_BOOT)
ra = residuo_rangos(D.absdif, Z)
R = {"n_sistemas": len(D), "n_htpmd": int((D.fuente == "htpmd").sum()), "n_propios": int((D.fuente == "propia").sum()), "descriptores": {}}
pobl = originales_cribado(T).merge(E, on="id")
pobl = pobl.join(pd.DataFrame([descriptores(s) for s in pobl.mol_smiles], index=pobl.index))
pobl["nivel"] = np.log(pobl.D_extremos)
for k in NOMBRES:
    rd = residuo_rangos(D[k], Z)
    parcial = float(np.corrcoef(ra, rd)[0, 1])
    perm = np.array([np.corrcoef(rng.permutation(ra), rd)[0, 1] for _ in range(N_PERM)])
    rho, p = stats.spearmanr(D.absdif, D[k])
    R["descriptores"][k] = {"spearman_ruido": float(rho), "p_ruido": float(p), "parcial_ruido": parcial,
                            "p_parcial_perm": float((np.sum(np.abs(perm) >= abs(parcial)) + 1) / (N_PERM + 1)),
                            "spearman_nivel_poblacion": float(stats.spearmanr(pobl.nivel, pobl[k])[0]),
                            "media_poblacion": float(pobl[k].mean())}
ps = np.array([R["descriptores"][k]["p_parcial_perm"] for k in NOMBRES]); orden = np.argsort(ps)
q = np.empty(len(ps)); acum = 1.0
for i in range(len(ps) - 1, -1, -1):                              # Benjamini–Hochberg
    acum = min(acum, ps[orden[i]] * len(ps) / (i + 1)); q[orden[i]] = acum
for k, qk in zip(NOMBRES, q): R["descriptores"][k]["q_bh_parcial"] = float(qk)

# ---------- Ruido por clase de cadena ----------
sd = lambda d: float(np.sqrt(np.mean(d ** 2) / 2))
clases = {"enlace_uretano": D.enlace_uretano > 0, "amida": D.amidas > 0, "eter": D.frac_O_eter > 0}
R["clases"] = {}
dif = (D.x - D.y).to_numpy()
for nombre, sel in clases.items():
    s = sel.to_numpy(); v = sd(dif[s]) / sd(dif[~s])
    bs = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(dif), len(dif)); si = s[i]
        if si.any() and (~si).any(): bs.append(sd(dif[i][si]) / sd(dif[i][~si]))
    R["clases"][nombre] = {"n_con": int(s.sum()), "n_sin": int((~s).sum()), "sd_con": sd(dif[s]), "sd_sin": sd(dif[~s]),
                           "razon": v, "razon_ic95": ic(bs), "nivel_medio_con": float(D.nivel[s].mean()),
                           "nivel_medio_sin": float(D.nivel[~s].mean())}
json.dump(R, open("resultados/ruido_quimica.json", "w"), indent=1)

print(f"{R['n_sistemas']} sistemas ({R['n_htpmd']} HTP-MD + {R['n_propios']} propios)")
print(f"{'descriptor':18s} {'rho ruido':>9s} {'parcial':>8s} {'p perm':>7s} {'q BH':>6s} {'rho nivel (pobl.)':>18s}")
for k in NOMBRES:
    d = R["descriptores"][k]
    print(f"{k:18s} {d['spearman_ruido']:9.2f} {d['parcial_ruido']:8.2f} {d['p_parcial_perm']:7.3f} {d['q_bh_parcial']:6.2f} {d['spearman_nivel_poblacion']:18.2f}")
for nombre, c in R["clases"].items():
    print(f"clase {nombre}: σ con {c['sd_con']:.2f} (n={c['n_con']}) / sin {c['sd_sin']:.2f} (n={c['n_sin']}) = {c['razon']:.2f} "
          f"[{c['razon_ic95'][0]:.2f}, {c['razon_ic95'][1]:.2f}]; nivel medio {c['nivel_medio_con']:.2f} frente a {c['nivel_medio_sin']:.2f}")

# ---------- Macros y tabla de la información suplementaria ----------
f2 = lambda v: f"{v:.2f}"
Dd, C = R["descriptores"], R["clases"]
M = {"quimN": str(R["n_sistemas"]), "quimNHtp": str(R["n_htpmd"]), "quimNOwn": str(R["n_propios"]),
     "quimMinQ": f2(min(d["q_bh_parcial"] for d in Dd.values())),
     "quimMaxAbsPartial": f2(max(abs(d["parcial_ruido"]) for d in Dd.values())),
     "quimAmideLevel": f2(Dd["amidas"]["spearman_nivel_poblacion"]), "quimAmineLevel": f2(Dd["aminas"]["spearman_nivel_poblacion"]),
     "quimCspLevel": f2(Dd["frac_csp3"]["spearman_nivel_poblacion"]), "quimCarbLevel": f2(Dd["carbonatos"]["spearman_nivel_poblacion"]),
     "quimAmideRaw": f2(Dd["amidas"]["spearman_ruido"]), "quimAmidePartial": f2(Dd["amidas"]["parcial_ruido"]),
     "quimNPerm": f"{N_PERM:,}".replace(",", "{,}")}
for k, nom in (("amida", "Amide"), ("enlace_uretano", "Urethane"), ("eter", "Ether")):
    c = C[k]
    M[f"quim{nom}SdWith"], M[f"quim{nom}SdWithout"] = f2(c["sd_con"]), f2(c["sd_sin"])
    M[f"quim{nom}N"] = str(c["n_con"]); M[f"quim{nom}Ratio"] = f2(c["razon"])
    M[f"quim{nom}RatioLo"], M[f"quim{nom}RatioHi"] = (f2(v) for v in c["razon_ic95"])
with open("paper/numeros_quimica.tex", "w") as fh:
    fh.write("% Generado por ruido_quimica.py. No editar a mano.\n")
    for k, v in M.items(): fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
ETIQ = {"pesados": "Heavy atoms per repeat unit", "frac_O_eter": "Ether O per heavy atom", "carbonatos": "Carbonate groups",
        "uretanos": "Urethane groups", "amidas": "Amide groups", "aminas": "Amine N", "frac_csp3": "Fraction of sp$^3$ carbons",
        "frac_ramificacion": "Side-group fraction of heavy atoms", "fluor": "F atoms"}
with open("paper/tabla_quimica.tex", "w") as fh:
    fh.write("% Generado por ruido_quimica.py. No editar a mano.\n\\begin{tabular}{lrrrrr}\n\\toprule\n"
             " & Mean & $\\rho$ with & $\\rho$ with & Partial & \\\\\n"
             "Descriptor & (population) & level (population) & noise & $\\rho$ & $q$ \\\\\n\\midrule\n")
    for k in NOMBRES:
        d = Dd[k]; s = lambda v: f"{v:.2f}".replace("-0.00", "0.00")
        fh.write(f"{ETIQ[k]} & {d['media_poblacion']:.2f} & ${s(d['spearman_nivel_poblacion'])}$ & ${s(d['spearman_ruido'])}$ & "
                 f"${s(d['parcial_ruido'])}$ & {d['q_bh_parcial']:.2f} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
