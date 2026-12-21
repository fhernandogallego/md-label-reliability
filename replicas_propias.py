"""Replicación independiente del ruido con una muestra aleatoria propia (campaña de SCAYLE, diciembre de 2026).

Lee resultados/etiquetas_campana.csv (ln D en Å²/ns a 5 ns, end-point y promediado en orígenes a T/2, con la deriva del
centro de masas restada; incluye las etiquetas de HTP-MD de los mismos sistemas), extraídas de las trayectorias en el
repositorio de trabajo, y resultados/etiquetas_ampliacion.csv para los 3 sistemas htpeq de la ampliación.
Diseño (semilla 20261212, fijada antes de las corridas):
  validación  20 sistemas al azar entre los replicados por HTP-MD (sin los del piloto) × 2 estructuras nuestras
              (iones redepositados al azar + equilibrado de HTP-MD, ~6 ns, + 5 ns de producción), más los 3 de la
              ampliación. Criterio previo para seguir: razón de dispersiones nuestras/HTP-MD con IC del 95 % que incluya 1
              y valor puntual entre 0,75 y 1,33.
  muestra     150 sistemas de cribado al azar, sin replicar por HTP-MD (ni del piloto) × vel_c1 (estructura original,
              velocidades nuevas) y × 2 estructuras nuestras (htpeq_c1, htpeq_c2).
Preguntas, con la definición de fiabilidad del texto (comun.fiabilidad_bootstrap; población = corridas originales de cribado):
  1. Fiabilidad de una corrida con nuestras réplicas, frente a las réplicas de HTP-MD, y combinada (94 + 150 pares).
  2. Razón de ruidos nuestras/HTP-MD (bootstrap independiente de las dos muestras) y techo √r frente al random forest.
  3. Heterocedasticidad y reparto estructura/dinámica en los mismos 150 sistemas (bootstrap conjunto por sistema).
Comprueba además que los sistemas de las etiquetas son los que elige la semilla.
Uso: python replicas_propias.py → resultados/replicas_propias.json, paper/numeros_replicas.tex, paper/tabla_replicas.tex
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
from comun import N_BOOT, SEMILLA_BOOT, ic, fiabilidad_bootstrap, originales_cribado

SEMILLA_CAMPANA, N_VALIDACION, N_MUESTRA = 20261212, 20, 150
LIM_BAJO, LIM_ALTO = 0.75, 1.33
A = pd.read_csv("resultados/etiquetas_campana.csv")
T = pd.read_csv("resultados/tabla_por_trayectoria.csv")
ampl = pd.read_csv("resultados/etiquetas_ampliacion.csv")
rf = json.load(open("resultados/ml_demo.json"))["todas"]["pearson"]


def sd_par(a, b):
    """Desviación de una corrida a partir de pares: sqrt(media((a-b)^2)/2)."""
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2) / 2))


def con_ic(P, f):
    """Valor de f(P) e intervalo percentil del 95 % por bootstrap sobre sistemas (filas de P)."""
    rng = np.random.default_rng(SEMILLA_BOOT); P = P.reset_index(drop=True); v = float(f(P))
    b = [f(P.iloc[rng.integers(0, len(P), len(P))]) for _ in range(N_BOOT)]
    return {"valor": v, "ic95": ic(np.array([x for x in b if np.isfinite(x)])), "n_sistemas": len(P)}


# ---------- 0) Los sistemas son los que elige la semilla ----------
cortas = T[T.ns == 5].sort_values("id"); es_rep = cortas.carpeta.str.contains("new_config", na=False)
orig = cortas[~es_rep].drop_duplicates("sistema").set_index("sistema"); replicados = set(cortas[es_rep].sistema)
piloto = set(pd.read_csv("resultados/etiquetas_piloto.csv").sistema)
rng = np.random.default_rng(SEMILLA_CAMPANA)
sel_val = set(rng.choice(sorted((replicados & set(orig.index)) - piloto), N_VALIDACION, replace=False))
sel_mue = set(rng.choice(sorted(set(cortas[~cortas.literatura].sistema) & set(orig.index) - replicados - piloto), N_MUESTRA, replace=False))
assert set(A[A.lote == "campana_validacion"].sistema) == sel_val, "los sistemas de validación no son los de la semilla"
assert set(A[A.modo.isin(["vel_c1", "htpeq_c1", "htpeq_c2"]) & (A.lote != "campana_validacion")].sistema) == sel_mue, \
    "los sistemas de la muestra no son los de la semilla"
larga = set(T[(T.ns == 50) & ~T.literatura].sistema)
R = {"semilla": SEMILLA_CAMPANA, "n_validacion": len(sel_val), "n_muestra": len(sel_mue),
     "muestra_con_corrida_larga": len(sel_mue & larga), "corridas_nuevas": int((~A.modo.str.startswith("htpmd_")).sum()),
     "pearson_rf": rf, "criterio_validacion": [LIM_BAJO, LIM_ALTO]}

pob = originales_cribado(T)
rep = cortas.groupby("sistema").filter(lambda g: len(g) == 2).sort_values(["sistema", "id"])
for est, col in (("extremos", "D_extremos"), ("medio", "D_medio")):
    e = {}
    # ---------- 1) Validación del generador (20 + 3 sistemas replicados por HTP-MD) ----------
    P = A[A.lote == "campana_validacion"].pivot_table(index="sistema", columns="modo", values=est)
    Q = ampl.pivot_table(index="sistema", columns="modo", values=est).rename(columns={"htpeq1": "htpeq_c1", "htpeq2": "htpeq_c2"})
    Q = Q[[m for m in ("htpeq_c1", "htpeq_c2", "htpmd_original", "htpmd_replica") if m in Q]].dropna()
    V = pd.concat([P, Q[~Q.index.isin(P.index)]])[["htpeq_c1", "htpeq_c2", "htpmd_original", "htpmd_replica"]].dropna()
    e["validacion"] = {"razon_dispersion": con_ic(V, lambda q: sd_par(q.htpeq_c1, q.htpeq_c2) / sd_par(q.htpmd_original, q.htpmd_replica)),
                       "razon_nivel_frente_a_original": con_ic(V, lambda q: np.exp((q[["htpeq_c1", "htpeq_c2"]].mean(1) - q.htpmd_original).mean()))}
    v, (lo, hi) = e["validacion"]["razon_dispersion"]["valor"], e["validacion"]["razon_dispersion"]["ic95"]
    e["validacion"]["pasa_criterio"] = bool(LIM_BAJO <= v <= LIM_ALTO and lo <= 1 <= hi)

    # ---------- 2) Muestra propia: fiabilidad, techo y razón de ruidos ----------
    M = A[A.sistema.isin(sel_mue)].pivot_table(index="sistema", columns="modo", values=est)[["htpeq_c1", "htpeq_c2", "vel_c1", "htpmd_original"]].dropna()
    g = rep.groupby("sistema")[col]; hx, hy = np.log(g.first()), np.log(g.last())
    assert len(M) == N_MUESTRA and not set(M.index) & set(hx.index)
    todas = np.log(pob[col].values)
    for k, (x, y) in {"htpmd": (hx, hy), "propia": (M.htpeq_c1, M.htpeq_c2),
                      "combinada": (pd.concat([hx, M.htpeq_c1]), pd.concat([hy, M.htpeq_c2]))}.items():
        d = fiabilidad_bootstrap(x, y, todas); r = d["fiabilidad"]
        d.update({"n_pares": len(x), "techo_correlacion": float(np.sqrt(max(r, 0))),
                  "techo_correlacion_ic95": [float(np.sqrt(max(b, 0))) for b in d["fiabilidad_ic95"]],
                  "rf_fraccion_del_techo": float(rf / np.sqrt(r)), "replicas_para_0.8": float(0.8 * (1 - r) / (0.2 * r))})
        e[k] = d
    e["propia_poblacion_de_la_muestra"] = fiabilidad_bootstrap(M.htpeq_c1, M.htpeq_c2, M.htpmd_original, emparejado=True)
    rng_r = np.random.default_rng(SEMILLA_BOOT); dp = (M.htpeq_c1 - M.htpeq_c2).to_numpy(); dh = (hx - hy).to_numpy()
    razon = lambda a, b: a.std(ddof=1) / b.std(ddof=1)
    bs = [razon(dp[rng_r.integers(0, len(dp), len(dp))], dh[rng_r.integers(0, len(dh), len(dh))]) for _ in range(N_BOOT)]
    e["razon_ruido_propia_frente_a_htpmd"] = {"valor": float(razon(dp, dh)), "ic95": ic(bs)}

    # ---------- 3) Heterocedasticidad, reparto y nivel en los mismos 150 sistemas ----------
    def lentos_rapidos(q):
        niv = (q.htpeq_c1 + q.htpeq_c2) / 2; m = niv < niv.median(); dd = q.htpeq_c1 - q.htpeq_c2
        return dd[m].std(ddof=1) / dd[~m].std(ddof=1)
    nivel = (M.htpeq_c1 + M.htpeq_c2) / 2; dif = M.htpeq_c1 - M.htpeq_c2; lento = nivel < nivel.median()
    rho, p = stats.spearmanr(dif.abs(), nivel)
    e["heterocedasticidad"] = {"spearman_absdif_vs_nivel": float(rho), "p": float(p),
                               "sd_run_lentos": float(dif[lento].std(ddof=1) / np.sqrt(2)),
                               "sd_run_rapidos": float(dif[~lento].std(ddof=1) / np.sqrt(2)),
                               "razon_lentos_rapidos": con_ic(M, lentos_rapidos)}
    # Otras mediciones del nivel, sin reutilizar las dos etiquetas de la diferencia.
    niveles = {"Original": M.htpmd_original, "Vel": M.vel_c1, "Both": (M.htpmd_original + M.vel_c1) / 2}
    h = e["heterocedasticidad"]["niveles_separados"] = {}
    for clave, proxy in niveles.items():
        rho_alt, p_alt = stats.spearmanr(dif.abs(), proxy)
        h[clave] = {"rho": float(rho_alt), "p": float(p_alt)}
    s_est2 = lambda q: max(sd_par(q.htpeq_c1, q.htpeq_c2) ** 2 - sd_par(q.vel_c1, q.htpmd_original) ** 2, 0)
    e["reparto"] = {"sd_run": con_ic(M, lambda q: sd_par(q.htpeq_c1, q.htpeq_c2)),
                    "sd_dinamica": con_ic(M, lambda q: sd_par(q.vel_c1, q.htpmd_original)),
                    "sd_estructura": con_ic(M, lambda q: np.sqrt(s_est2(q))),
                    "frac_var_estructura": con_ic(M, lambda q: s_est2(q) / sd_par(q.htpeq_c1, q.htpeq_c2) ** 2)}
    e["nivel_htpeq_frente_a_original"] = con_ic(M, lambda q: np.exp((q[["htpeq_c1", "htpeq_c2"]].mean(1) - q.htpmd_original).mean()))
    e["nivel_vel_frente_a_original"] = con_ic(M, lambda q: np.exp((q.vel_c1 - q.htpmd_original).mean()))
    R[est] = e
json.dump(R, open("resultados/replicas_propias.json", "w"), indent=1, ensure_ascii=False)

# ---------- Resumen ----------
f = lambda d, k="valor", lo="ic95": f"{d[k]:.2f} [{d[lo][0]:.2f}, {d[lo][1]:.2f}]"
for est in ("extremos", "medio"):
    e = R[est]
    print(f"\n=== {est}: validación {f(e['validacion']['razon_dispersion'])} → {'pasa' if e['validacion']['pasa_criterio'] else 'NO pasa'}; "
          f"dinámica {f(e['reparto']['sd_dinamica'])}")
    for k in ("htpmd", "propia", "combinada"):
        d = e[k]
        print(f"  {k:9s} (n={d['n_pares']}): sd_run {f(d, 'sd_run', 'sd_run_ic95')}, r {f(d, 'fiabilidad', 'fiabilidad_ic95')}, "
              f"techo {f(d, 'techo_correlacion', 'techo_correlacion_ic95')}, RF/techo {d['rf_fraccion_del_techo']:.2f}")
    print(f"  ruido propio/HTP-MD {f(e['razon_ruido_propia_frente_a_htpmd'])}; lentos/rápidos {f(e['heterocedasticidad']['razon_lentos_rapidos'])}; "
          f"estructura {f(e['reparto']['frac_var_estructura'])}")
print(f"\nmuestra: {R['n_muestra']} sistemas, {R['muestra_con_corrida_larga']} con corrida larga; {R['corridas_nuevas']} corridas nuevas")

# ---------- Macros y tabla de la información suplementaria ----------
f2 = lambda v: f"{v:.2f}"
pct = lambda v: f"{100 * v:.0f}"
Mc = {"ownN": str(R["n_muestra"]), "ownValN": str(R["extremos"]["validacion"]["razon_dispersion"]["n_sistemas"]),
      "ownValNSeed": str(R["n_validacion"]), "ownRuns": str(R["corridas_nuevas"]), "ownSeed": str(SEMILLA_CAMPANA),
      "ownLongOverlap": str(R["muestra_con_corrida_larga"]), "ownCombN": str(R["extremos"]["combinada"]["n_pares"]),
      "ownCritLo": f2(LIM_BAJO), "ownCritHi": f2(LIM_ALTO)}
Mc["ownValidationRuns"] = str(len(A.query("lote == 'campana_validacion' and modo in ['htpeq_c1','htpeq_c2']")))
Mc["ownNewRuns"] = str(len(A.query("lote == 'campana_htpeq'")))
# El fichero de ampliación también incluye las filas del piloto como controles.
piloto = pd.read_csv("resultados/etiquetas_piloto.csv")
n_ampl = int((~ampl.modo.isin(piloto.modo)).sum())
Mc["ownExtensionRuns"] = str(n_ampl)
Mc["ownTotalRuns"] = str(R["corridas_nuevas"] + n_ampl + int((~piloto.modo.str.startswith("htpmd_")).sum()))
for est, nom in (("extremos", "End"), ("medio", "Avg")):
    e = R[est]
    def tri(clave, d, k="valor", lo="ic95", fmt=f2):
        Mc[f"own{nom}{clave}"] = fmt(d[k]); Mc[f"own{nom}{clave}Lo"], Mc[f"own{nom}{clave}Hi"] = (fmt(b) for b in d[lo])
    tri("ValRatio", e["validacion"]["razon_dispersion"]); tri("ValLevel", e["validacion"]["razon_nivel_frente_a_original"])
    tri("SdDyn", e["reparto"]["sd_dinamica"]); tri("VelLevel", e["nivel_vel_frente_a_original"])
    for k, n in (("htpmd", "Htp"), ("propia", "Own"), ("combinada", "Comb")):
        tri(f"{n}Sd", e[k], "sd_run", "sd_run_ic95"); tri(f"{n}Rel", e[k], "fiabilidad", "fiabilidad_ic95")
        tri(f"{n}Ceil", e[k], "techo_correlacion", "techo_correlacion_ic95")
        Mc[f"own{nom}{n}RfFrac"] = f2(e[k]["rf_fraccion_del_techo"]); Mc[f"own{nom}{n}RepForEight"] = f"{np.ceil(e[k]['replicas_para_0.8']):.0f}"
    tri("SampleRel", e["propia_poblacion_de_la_muestra"], "fiabilidad", "fiabilidad_ic95")
    tri("IccSub", e["propia_poblacion_de_la_muestra"], "icc1_subconjunto", "icc1_subconjunto_ic95")
    tri("NoiseRatio", e["razon_ruido_propia_frente_a_htpmd"])
    h = e["heterocedasticidad"]
    Mc[f"own{nom}HetRho"] = f2(h["spearman_absdif_vs_nivel"]); Mc[f"own{nom}HetP"] = f"{h['p']:.3f}"
    for clave, alt in h["niveles_separados"].items():
        Mc[f"own{nom}Alt{clave}Rho"] = f2(alt["rho"])
        Mc[f"own{nom}Alt{clave}P"] = f"{alt['p']:.3f}"
    Mc[f"own{nom}SdSlow"] = f2(h["sd_run_lentos"]); Mc[f"own{nom}SdFast"] = f2(h["sd_run_rapidos"])
    tri("HetRatio", h["razon_lentos_rapidos"])
    tri("FracStructPct", e["reparto"]["frac_var_estructura"], fmt=pct)
    tri("Level", e["nivel_htpeq_frente_a_original"])
with open("paper/numeros_replicas.tex", "w") as fh:
    fh.write("% Generado por replicas_propias.py a partir de resultados/etiquetas_campana.csv. No editar a mano.\n")
    for k, v in Mc.items(): fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

ci = lambda nom, c: f"\\own{nom}{c}{{}} (\\own{nom}{c}Lo{{}} to \\own{nom}{c}Hi)"
filas = [
    (f"Generator check: RMS ratio, ours / HTP-MD (\\ownValN{{}} systems)", "ValRatio"),
    (f"Dynamic noise, new velocities (\\ownN{{}} systems)", "SdDyn"),
    ("Run noise $\\sigma_{\\mathrm{run}}$, HTP-MD replicas (\\nRep{} systems)", "HtpSd"),
    ("Run noise $\\sigma_{\\mathrm{run}}$, our replicas (\\ownN{} systems)", "OwnSd"),
    ("\\quad ratio, ours / HTP-MD (independent samples)", "NoiseRatio"),
    ("Reliability $r$, HTP-MD replicas", "HtpRel"),
    ("Reliability $r$, our replicas", "OwnRel"),
    ("Reliability $r$, combined (\\ownCombN{} systems)", "CombRel"),
    ("\\quad our replicas, spread of the same \\ownN{} systems", "SampleRel"),
    ("Correlation ceiling $\\sqrt r$, HTP-MD replicas", "HtpCeil"),
    ("Correlation ceiling $\\sqrt r$, our replicas", "OwnCeil"),
    ("Correlation ceiling $\\sqrt r$, combined", "CombCeil"),
    ("Structural share of variance (\\%), our replicas", "FracStructPct"),
    ("SD ratio, slower / faster half, our replicas", "HetRatio"),
    ("Level of our structures / original (geometric mean)", "Level"),
]
with open("paper/tabla_replicas.tex", "w") as fh:
    fh.write("% Generado por replicas_propias.py. No editar a mano.\n\\begin{tabular}{lrr}\n\\toprule\n & End-point & Origin-averaged \\\\\n\\midrule\n")
    for texto, c in filas: fh.write(f"{texto} & {ci('End', c)} & {ci('Avg', c)} \\\\\n")
    fh.write("Random forest (\\mlCorr) / ceiling, HTP-MD / ours / combined &\\ownEndHtpRfFrac{} / \\ownEndOwnRfFrac{} / "
             "\\ownEndCombRfFrac & -- \\\\\n")
    fh.write("Runs for $r\\ge0.8$, HTP-MD / ours / combined & \\ownEndHtpRepForEight{} / \\ownEndOwnRepForEight{} / \\ownEndCombRepForEight"
             " & \\ownAvgHtpRepForEight{} / \\ownAvgOwnRepForEight{} / \\ownAvgCombRepForEight \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
