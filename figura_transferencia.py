"""Figura pareada, tablas de sensibilidad y macros para el manuscrito y el suplemento."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

paper = Path("paper")
d = json.loads(Path("resultados/transferencia.json").read_text())
e = d["extremos"]
cab = "% Generado por figura_transferencia.py. No editar a mano.\n"


def macro(k, v):
    return r"\newcommand{\tr" + k + "}{" + str(v) + "}\n"


def estimador(k, v, n):
    return "".join(macro(k + suf, f"{x:.{n}f}") for suf, x in zip(("", "Lo", "Hi"), [v["valor"], *v["ic"]]))


def intervalo(v, n):
    val, lo, hi = [("$%.*f$" % (n, x)) for x in [v["valor"], *v["ic"]]]
    return f"{val} ({lo}, {hi})"


rf = e["rf"]
tex = cab + macro("Draws", len(rf["por_control"]))
for k, grupo in (("Excl", "fuera"), ("ExclDiff", "fuera_menos_md"), ("Matched", "control"),
                 ("SizeDiff", "fuera_menos_control"), ("BaseCal", "base_menos_cal"),
                 ("ExclCal", "fuera_menos_cal")):
    tex += estimador(k + "Corr", rf[grupo]["r"], 2) + estimador(k + "Mae", rf[grupo]["mae"], 3)
tex += estimador("CalPenalty", e["mae_calsin_menos_cal"], 3)
tex += estimador("CalMae", e["cal"]["mae"], 3)
tex += macro("FullR", f'{rf["base"]["r"]["valor"]:.3f}')
tex += macro("SingleR", f'{e["md"]["r"]["valor"]:.3f}')
tex += macro("MatchedGain", f'{rf["control_menos_md"]["r"]["valor"]:.2f}')
for k, coef in (("Slope", "pendiente"), ("Intercept", "intercepto")):
    tex += macro(k, f'{d["calibracion"]["extremos"][coef]:.3f}')
tex += macro("ControlMin", f'{min(x[0] for x in rf["por_control"]):.2f}')
tex += macro("ControlMax", f'{max(x[0] for x in rf["por_control"]):.2f}')
clases = {"carbonato": "Carbonate", "uretano": "Urethane", "urea": "Urea"}
for tipo, en in clases.items():
    g = d["por_enlace"][tipo]
    for k, pref in (("control", "RankSize"), ("etiqueta", "RankLabel")):
        tex += estimador(en + pref, g["spearman"]["fuera_menos_" + k], 3)
    tex += macro(en + "N", g["n"])
    for k in ("base", "control", "fuera"):
        tex += macro(en + k.title(), f'{g["rf_"+k][0]:.2f}')
def senal(v, n=2):
    return f"{v:+.{n}f}"


tex += macro("FullRTwo", f'{rf["base"]["r"]["valor"]:.2f}')
tex += macro("SingleRTwo", f'{e["md"]["r"]["valor"]:.2f}')
tex += estimador("LabelCorr", rf["etiqueta"]["r"], 2)
tex += estimador("LabelGain", rf["etiqueta_menos_md"]["r"], 2)
tex += estimador("LabelDiffCorr", rf["fuera_menos_etiqueta"]["r"], 2)
for k, v in (("MdWithin", e["md"]["r_dentro"]), ("FullWithin", rf["base"]["r_dentro"]),
             ("ExclWithin", rf["fuera"]["r_dentro"]), ("MatchedWithin", rf["control"]["r_dentro"]),
             ("LabelWithin", rf["etiqueta"]["r_dentro"]),
             ("SizeDiffWithin", rf["fuera_menos_control"]["r_dentro"]),
             ("LabelDiffWithin", rf["fuera_menos_etiqueta"]["r_dentro"]),
             ("ExclDiffWithin", rf["fuera_menos_md"]["r_dentro"]),
             ("FullDiffWithin", rf["base_menos_md"]["r_dentro"])):
    tex += estimador(k, v, 2)
sem = rf["fuera_semillas"]
tex += macro("Seeds", len(sem["r"]))
tex += macro("SeedMin", f'{min(sem["r"]):.2f}') + macro("SeedMax", f'{max(sem["r"]):.2f}')
tex += macro("SeedDiffMin", f'{min(sem["r_menos_md"]):.2f}') + macro("SeedDiffMax", f'{max(sem["r_menos_md"]):.2f}')
kn = e["knn"]
tex += macro("KnnFullR", f'{kn["base"]["r"]["valor"]:.2f}') + macro("KnnExclR", f'{kn["fuera"]["r"]["valor"]:.2f}')
tex += estimador("KnnFullDiff", kn["base_menos_md"]["r"], 2) + estimador("KnnExclDiff", kn["fuera_menos_md"]["r"], 2)
tex += estimador("KnnSizeDiff", kn["fuera_menos_control"]["r"], 2)
tex += estimador("CalsinMae", e["calsin"]["mae"], 3)
tex += estimador("ExclCalsinMae", rf["fuera_menos_calsin"]["mae"], 3)
tex += estimador("BaseCalsinMae", rf["base_menos_calsin"]["mae"], 3)
tex += macro("CalPairs", d["calibracion"]["n"])
for tipo, en in clases.items():
    g = d["por_enlace"][tipo]
    tex += macro(en + "Etiqueta", f'{g["rf_etiqueta"][0]:.2f}')
    tex += estimador(en + "ExclMinusControl", g["rf_fuera_menos_control"], 2)
    tex += estimador(en + "ExclMinusLabel", g["rf_fuera_menos_etiqueta"], 2)
    for k, nom in (("rf_control", "LevelControl"), ("rf_fuera", "LevelExcl"), ("rf_etiqueta", "LevelLabel"),
                   ("md", "LevelMd"), ("calsin", "LevelCalsin"), ("cal", "LevelCal")):
        tex += macro(en + nom, senal(g["nivel"][k]))
    rg = d["rango"][tipo]
    tex += macro(en + "MedTrainExcl", f'{rg["mediana_D_fuera"]:.3f}')
    tex += macro(en + "MedTest", f'{rg["mediana_D_prueba"]:.3f}')
    tex += macro(en + "AboveNinetyExcl", f'{100*rg["frac_prueba_sobre_p90_fuera"]:.0f}')
    tex += macro(en + "AboveNinetyFull", f'{100*rg["frac_prueba_sobre_p90_completo"]:.0f}')
    tex += macro(en + "CalPairs", d["calibracion"]["n_por_enlace"][tipo])
tex += macro("MedTrainFull", f'{d["rango"]["carbonato"]["mediana_D_completo"]:.3f}')
(paper / "numeros_transferencia.tex").write_text(tex)

filas = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
         r"Predictor & Training set & $\rho$ & $\rho_{\rm w}$ & MAE & $\Delta\rho$ (95\% CI) & $\Delta$MAE (95\% CI) \\",
         r"\midrule"]
for med, nombre in (("extremos", "End-point label"), ("medio", "Origin-averaged label")):
    z = d[med]
    if med == "medio":
        filas.append(r"\midrule")
    filas.append(r"\multicolumn{7}{@{}l}{\emph{" + nombre + r"}} \\")
    for nombre_md, clave in (("MD","md"), ("Calibrated MD","cal"), ("Calibrated MD", "calsin")):
        v = z[clave]
        w = f'{v["r_dentro"]["valor"]:.2f}' if "r_dentro" in v else "---"
        modo = "class held out" if clave == "calsin" else "---"
        filas.append(f'{nombre_md} & {modo} & {v["r"]["valor"]:.2f} & {w} & {v["mae"]["valor"]:.3f} & --- & --- ' + r"\\")
    for modelo, pref in (("rf", "RF"), ("ridge", "Ridge"), ("knn", "$k$NN")):
        for k, modo in (("base", "Full"), ("control", "Size matched"), ("etiqueta", "Label matched"),
                        ("fuera", "Excluded")):
            if k not in z[modelo]:
                continue
            v, c = z[modelo][k], z[modelo][k + "_menos_md"]
            filas.append(f'{pref} & {modo} & {v["r"]["valor"]:.2f} & {v["r_dentro"]["valor"]:.2f} & {v["mae"]["valor"]:.3f} & '
                         + intervalo(c["r"], 2) + " & " + intervalo(c["mae"], 3) + r" \\")
filas += [r"\bottomrule", r"\end{tabular}"]
(paper / "tabla_transferencia.tex").write_text(cab + "\n".join(filas) + "\n")

filas = [r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
         r" & & & \multicolumn{5}{c}{Pearson $\rho$ with the two-run mean} & \\",
         r"\cmidrule(lr){4-8}",
         r"Linkage & Test & Train & MD & Full & Size & Label & Excl. & Excl.\ $-$ size (95\% CI) \\",
         r"\midrule"]
for tipo, en in clases.items():
    g = d["por_enlace"][tipo]
    vals = [en, str(g["n"]), f'{d["n_train"][tipo]:,}']
    vals += [f'{g[k][0]:.2f}' for k in ("md", "rf_base", "rf_control", "rf_etiqueta", "rf_fuera")]
    vals.append(intervalo(g["rf_fuera_menos_control"], 2))
    filas.append(" & ".join(vals) + r" \\")
filas += [r"\bottomrule", r"\end{tabular}"]
(paper / "tabla_por_enlace.tex").write_text(cab + "\n".join(filas) + "\n")

filas = [r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
         r" & & \multicolumn{3}{c}{MD} & \multicolumn{4}{c}{Random forest} \\",
         r"\cmidrule(lr){3-5}\cmidrule(l){6-9}",
         r" & & & \multicolumn{2}{c}{Calibrated} & & & & \\",
         r"\cmidrule(lr){4-5}",
         r"Linkage & Test & Raw & All & Class out & Full & Size & Label & Excl. \\", r"\midrule"]
for tipo, en in clases.items():
    g = d["por_enlace"][tipo]
    niv = g["nivel"]
    vals = [en, str(g["n"])] + ["$" + senal(niv[k]) + "$" for k in ("md", "cal", "calsin", "rf_base", "rf_control", "rf_etiqueta", "rf_fuera")]
    filas.append(" & ".join(vals) + r" \\")
filas += [r"\bottomrule", r"\end{tabular}"]
(paper / "tabla_niveles.tex").write_text(cab + "\n".join(filas) + "\n")

plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.left": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8e989e", "text.color": "#192e3d", "xtick.color": "#30434b"})
fig, axes = plt.subplots(1, 3, figsize=(7.1, 3.35))
fig.subplots_adjust(left=.196, right=.985, bottom=.225, top=.82, wspace=.23)
styles = [("rf", "Random forest", "#136d88", "o", .22), ("ridge", "Ridge", "#b94c21", "s", 0.),
          ("knn", "$k$NN (Tanimoto)", "#6b7d2a", "D", -.22)]
FILAS = ("base", "control", "etiqueta", "fuera")
for i, (ax, var, comp, tit) in enumerate(zip(axes, ["r","mae","mae"], ["md","md","cal"],
        ["(a) Correlation\nvs. one run", "(b) MAE\nvs. one run", "(c) MAE\nvs. calibrated run"])):
    for y in (.5, 1.5, 2.5):
        ax.axhline(y, color="#e1e6e9", lw=.65)
    ax.axvline(0, color="#54636c", ls="--", lw=.9)
    for modelo, _, color, marca, offset in styles:
        for j, k in enumerate(FILAS):
            m = e[modelo][k + "_menos_" + comp][var]
            v, (lo, hi) = m["valor"], m["ic"]
            ax.errorbar(v, 3 - j + offset, xerr=[[v-lo], [hi-v]], marker=marca, color=color,
                        ms=4.4, elinewidth=1.2, capsize=2., markeredgecolor="white", markeredgewidth=.6)
    ax.set_ylim(-.48, 3.48)
    ax.set_title(tit, fontsize=9.5, fontweight="bold", pad=6)
    ax.set_xlim((-.28,.255) if i == 0 else (-.165,.155))
    ax.set_xticks([-.2, -.1, 0., .1, .2] if i == 0 else [-.1, 0., .1])
    ax.set_yticks([3,2,1,0], ["Full training set", "Size matched", "Label matched", "Linkage excluded"] if not i else [])
    ax.tick_params(axis="y", length=0, pad=5, labelsize=9)
    ax.tick_params(axis="x", labelsize=8, length=3)
    ax.set_xlabel(r"$\Delta\rho$   (higher is better)" if not i else r"$\Delta$MAE   (lower is better)", fontsize=8.5, labelpad=3)
handles = [Line2D([], [], marker=m, color=c, label=name, markersize=5, linewidth=1.25) for _,name,c,m,_ in styles]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.56,-.012))
for ext in ("pdf","png"):
    fig.savefig(paper / f"figures/fig_transferencia.{ext}", dpi=360,
                metadata={"CreationDate": None} if ext == "pdf" else None)
