"""El random forest de ml_demo.py frente a las réplicas propias (campaña de SCAYLE, 150 sistemas al azar).

Reconstruye las predicciones fuera de muestra de ml_demo.py (mismo modelo, huella, semilla y particiones por sistema;
se comprueba que la correlación global es idéntica) y las evalúa contra etiquetas que el modelo nunca vio y que no
comparten ruido con la etiqueta de entrenamiento del sistema: las dos estructuras nuevas (htpeq_c1, htpeq_c2) de los 150
sistemas de resultados/etiquetas_campana.csv. Preguntas:
  1. ¿Sube la correlación del modelo de una etiqueta a la media de dos estructuras como predice el modelo de medida,
     ρ(f, media de n) = ρ(f, una) · √(r_n / r), con r la fiabilidad de nuestras réplicas y r_n de Spearman–Brown?
     Se usan también tres estructuras independientes (original de HTP-MD + las dos nuestras).
  2. Como predictor de la media de nuestras dos estructuras, ¿vale el modelo más o menos que UNA simulación de 5 ns
     del propio sistema (la original de HTP-MD, otra estructura)? Diferencia de correlaciones con IC bootstrap por sistema.
  3. Sensibilidad: excluir los 150 sistemas juntos y comparar también el error absoluto medio de ln D.
Etiquetas end-point (las de entrenamiento del modelo). Necesita rdkit y scikit-learn (entorno .venv).
Uso: .venv/bin/python ml_replicas_propias.py → resultados/ml_replicas_propias.json, paper/numeros_ml_replicas.tex,
     paper/tabla_ml_completa.tex (tabla 2: la de ml_demo.py más las filas de la campaña)
"""
import json
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from comun import N_BOOT, SEMILLA_BOOT, ic, originales_cribado

RDLogger.DisableLog("rdApp.*")
N_PART, SEMILLA, N_BITS = 5, 20261019, 2048                  # los de ml_demo.py
T = pd.read_csv("resultados/tabla_por_trayectoria.csv")
E = pd.read_csv("resultados/estructuras.csv")[["id", "mol_smiles"]]
T = T.merge(E, on="id", how="left")
ML = json.load(open("resultados/ml_demo.json"))
RP = json.load(open("resultados/replicas_propias.json"))
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=N_BITS)
cache = {}


def huella(smi):
    if smi not in cache:
        m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        cache[smi] = gen.GetCountFingerprintAsNumPy(m).astype(np.float32) if m is not None else None
    return cache[smi]


def modelo():
    return RandomForestRegressor(n_estimators=400, max_features=0.3, min_samples_leaf=2, n_jobs=-1, random_state=SEMILLA)


# ---------- Predicciones fuera de muestra, idénticas a las de ml_demo.py (sección 1) ----------
todas_cortas = T[T.ns == 5].sort_values("id").copy()
cortas = todas_cortas[~todas_cortas.literatura].copy()
cortas["X"] = cortas.mol_smiles.map(huella); cortas = cortas[cortas.X.notna()]
cortas["y"] = np.log(cortas.D_extremos)
sis = originales_cribado(cortas).set_index("sistema")
X = np.stack(sis.X.values); y = sis.y.values; pred = np.empty(len(y)); unicos = np.arange(len(y))
for tr_g, te_g in KFold(N_PART, shuffle=True, random_state=SEMILLA).split(unicos):
    tr, te = np.isin(unicos, unicos[tr_g]), np.isin(unicos, unicos[te_g])
    pred[te] = modelo().fit(X[tr], y[tr]).predict(X[te])
pred = pd.Series(pred, index=sis.index)
assert abs(np.corrcoef(pred.values, y)[0, 1] - ML["todas"]["pearson"]) < 1e-12, "las predicciones no reproducen ml_demo.py"
pred.rename("prediccion").to_csv("resultados/ml_predicciones.csv", index_label="sistema")

# ---------- Evaluación en los 150 sistemas propios ----------
A = pd.read_csv("resultados/etiquetas_campana.csv")
P = A[A.lote.isin(["campana_htpeq", "campana_vel"])].pivot_table(index="sistema", columns="modo", values="extremos")
P = P[["htpmd_original", "vel_c1", "htpeq_c1", "htpeq_c2"]].dropna().join(pred.rename("f"), how="inner")
assert len(P) == RP["n_muestra"]
# Un solo ajuste, sin usar ningún original de los 150 sistemas como etiqueta de entrenamiento.
# El índice de sis tiene el orden de las filas de X. Alinear las predicciones por sistema.
test = sis.index.isin(P.index)
assert sis.index.is_unique and P.index.is_unique and test.sum() == len(P)
assert not set(sis.index[~test]).intersection(P.index)
pred_test = modelo().fit(X[~test], y[~test]).predict(X[test])
P["holdout"] = pd.Series(pred_test, index=sis.index[test]).reindex(P.index)
assert np.isfinite(P.holdout).all()
P.holdout.to_csv("resultados/ml_holdout.csv", index_label="sistema")
P["media2"] = P[["htpeq_c1", "htpeq_c2"]].mean(1)
P["media3"] = P[["htpmd_original", "htpeq_c1", "htpeq_c2"]].mean(1)
r1 = RP["extremos"]["propia"]["fiabilidad"]
sb = lambda r, n: n * r / (1 + (n - 1) * r)
cor = lambda a, b: float(np.corrcoef(a, b)[0, 1])


def medidas(q):
    una = np.mean([cor(q.f, q.htpeq_c1), cor(q.f, q.htpeq_c2)])
    return {"pearson_original": cor(q.f, q.htpmd_original), "pearson_vel": cor(q.f, q.vel_c1),
            "pearson_c1": cor(q.f, q.htpeq_c1), "pearson_c2": cor(q.f, q.htpeq_c2), "pearson_una_nuestra": una,
            "pearson_media2": cor(q.f, q.media2), "pearson_media3": cor(q.f, q.media3),
            "esperado_media2": una * np.sqrt(sb(r1, 2) / r1),
            "ganancia_media2": cor(q.f, q.media2) - una,
            "simulacion_original_frente_a_media2": cor(q.htpmd_original, q.media2),
            "modelo_menos_simulacion": cor(q.f, q.media2) - cor(q.htpmd_original, q.media2),
            "holdout_pearson": cor(q.holdout, q.media2),
            "holdout_delta": cor(q.holdout, q.media2) - cor(q.htpmd_original, q.media2),
            "holdout_mae": float((q.holdout - q.media2).abs().mean()),
            "simulacion_mae": float((q.htpmd_original - q.media2).abs().mean()),
            "holdout_delta_mae": float(((q.holdout - q.media2).abs() - (q.htpmd_original - q.media2).abs()).mean()),
            "spearman_modelo_media2": float(q.f.corr(q.media2, method="spearman")),
            "spearman_simulacion_media2": float(q.htpmd_original.corr(q.media2, method="spearman"))}


m = medidas(P); rng = np.random.default_rng(SEMILLA_BOOT); boot = {k: [] for k in m}
Pr = P.reset_index(drop=True)
for _ in range(N_BOOT):
    for k, v in medidas(Pr.iloc[rng.integers(0, len(Pr), len(Pr))]).items(): boot[k].append(v)
R = {"n": len(P), "n_train_holdout": int((~test).sum()), "fiabilidad_propia": r1, "fiabilidad_2_propia": sb(r1, 2), "pearson_global_ml_demo": ML["todas"]["pearson"],
     **{k: float(v) for k, v in m.items()}, **{f"{k}_ic95": ic(boot[k]) for k in m}}
R["techo_una_propia"] = float(np.sqrt(r1)); R["techo_media2_propia"] = float(np.sqrt(sb(r1, 2)))
R["esperado_simulacion_media2"] = float(np.sqrt(r1 * sb(r1, 2)))          # ρ(una corrida, media de otras dos) = √(r·r₂)
R["implicita_modelo_valor_sistema"] = float(R["pearson_una_nuestra"] / np.sqrt(r1))   # ρ(f, μ) = ρ(f, y)/√r
json.dump(R, open("resultados/ml_replicas_propias.json", "w"), indent=1)

f = lambda k: f"{R[k]:.2f} [{R[k + '_ic95'][0]:.2f}, {R[k + '_ic95'][1]:.2f}]"
print(f"n = {R['n']}; r propia {r1:.2f}, r de la media de dos {R['fiabilidad_2_propia']:.2f}")
print(f"modelo frente a: original {f('pearson_original')}, vel {f('pearson_vel')}, una estructura nuestra {f('pearson_una_nuestra')}")
print(f"  media de dos {f('pearson_media2')} (esperado {R['esperado_media2']:.2f}; ganancia {f('ganancia_media2')}), media de tres {f('pearson_media3')}")
print(f"una simulación (original) frente a la media de dos: {f('simulacion_original_frente_a_media2')} (esperado {R['esperado_simulacion_media2']:.2f}); modelo − simulación {f('modelo_menos_simulacion')}; ρ(f, μ) implícita {R['implicita_modelo_valor_sistema']:.2f}")
print(f"Spearman con la media de dos: modelo {R['spearman_modelo_media2']:.2f}, simulación {R['spearman_simulacion_media2']:.2f}")

f2 = lambda v: f"{v:.2f}"
M = {"mlOwnN": str(R["n"]), "mlHoldTrain": f"{R['n_train_holdout']:,}".replace(",", "{,}")}
for clave, nom, dec in (("holdout_pearson", "Pearson", 2), ("holdout_delta", "Delta", 2),
                        ("holdout_mae", "Mae", 3), ("simulacion_mae", "SimMae", 3),
                        ("holdout_delta_mae", "DiffMae", 3)):
    M["mlHold" + nom] = f"{R[clave]:.{dec}f}"
    for sufijo, valor in zip(("Lo", "Hi"), R[clave + "_ic95"]):
        M["mlHold" + nom + sufijo] = f"{valor:.{dec}f}"
for k, nom in (("pearson_original", "Orig"), ("pearson_una_nuestra", "One"), ("pearson_media2", "MeanTwo"), ("pearson_media3", "MeanThree"),
               ("ganancia_media2", "Gain"), ("simulacion_original_frente_a_media2", "SimMeanTwo"), ("modelo_menos_simulacion", "ModelMinusSim")):
    M[f"mlOwn{nom}"] = f2(R[k]); M[f"mlOwn{nom}Lo"], M[f"mlOwn{nom}Hi"] = (f2(v) for v in R[f"{k}_ic95"])
M["mlOwnMeanTwoExp"] = f2(R["esperado_media2"]); M["mlOwnSimExp"] = f2(R["esperado_simulacion_media2"]);
M["mlOwnModelMu"] = f2(R["implicita_modelo_valor_sistema"]); M["mlOwnRelTwo"] = f2(R["fiabilidad_2_propia"])
M["mlOwnSpModel"] = f2(R["spearman_modelo_media2"]); M["mlOwnSpSim"] = f2(R["spearman_simulacion_media2"])
with open("paper/numeros_ml_replicas.tex", "w") as fh:
    fh.write("% Generado por ml_replicas_propias.py. No editar a mano.\n")
    for k, v in M.items(): fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

# Tabla 2 del manuscrito: la de ml_demo.py más las filas de la campaña propia (paper/tabla_ml_completa.tex)
P = RP["extremos"]["propia"]; sb2 = lambda r: np.sqrt(2 * r / (1 + r))
celda = lambda v, lo, hi: f"{v:.2f} ({lo:.2f} to {hi:.2f})"
techo1 = celda(P["techo_correlacion"], *P["techo_correlacion_ic95"])
techo2 = celda(sb2(P["fiabilidad"]), *(sb2(v) for v in P["fiabilidad_ic95"]))
base = open("paper/tabla_ml.tex").read()
assert base.count("\\bottomrule") == 1 and base.count("Replicas, ") == 2
cuerpo = base.split("\\bottomrule")[0].replace("% Generado por ml_demo.py. No editar a mano.", "% Generado por ml_replicas_propias.py a partir de paper/tabla_ml.tex. No editar a mano.")
cuerpo = cuerpo.replace("Replicas, ", "Platform replicas, ").replace("Pearson $r$", "Estimate")
comb = RP["extremos"]["combinada"]
techo_combinado = celda(comb["techo_correlacion"], *comb["techo_correlacion_ic95"])
filas = [("RF vs one run (mean correlation)", celda(R["pearson_una_nuestra"], *R["pearson_una_nuestra_ic95"]), techo1),
         ("RF vs mean of two new runs", celda(R["pearson_media2"], *R["pearson_media2_ic95"]), techo2),
         ("MD vs mean of two new runs", celda(R["simulacion_original_frente_a_media2"], *R["simulacion_original_frente_a_media2_ic95"]), techo2),
         (r"Paired $\Delta$ (model minus MD)", celda(R["modelo_menos_simulacion"], *R["modelo_menos_simulacion_ic95"]), "--")]
with open("paper/tabla_ml_completa.tex", "w") as fh:
    fh.write(cuerpo + "\\midrule\n")
    fh.write(f"Single-run ceiling, pooled pairs & {comb['n_pares']} & -- & {techo_combinado} \\\\\n")
    fh.write("\\midrule\n")
    for a, b, c in filas: fh.write(f"{a} & {R['n']} & {b} & {c} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
