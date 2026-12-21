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
    tex += macro(en + "N", g["n"])
    for k in ("base", "control", "fuera"):
        tex += macro(en + k.title(), f'{g["rf_"+k][0]:.2f}')
(paper / "numeros_transferencia.tex").write_text(tex)

filas = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
         r"Predictor & Training set & $\rho$ & MAE & $\Delta\rho$ (95\% CI) & $\Delta$MAE (95\% CI) \\",
         r"\midrule"]
for med, nombre in (("extremos", "End-point label"), ("medio", "Origin-averaged label")):
    z = d[med]
    if med == "medio":
        filas.append(r"\midrule")
    filas.append(r"\multicolumn{6}{@{}l}{\emph{" + nombre + r"}} \\")
    for nombre_md, clave in (("MD","md"), ("Calibrated MD","cal")):
        v = z[clave]
        filas.append(f'{nombre_md} & --- & {v["r"]["valor"]:.2f} & {v["mae"]["valor"]:.3f} & --- & --- ' + r"\\")
    for modelo, pref in (("rf", "RF"), ("ridge", "Ridge")):
        for k, modo in (("base", "Full"), ("control", "Size matched"), ("fuera", "Excluded")):
            if k not in z[modelo]:
                continue
            v, c = z[modelo][k], z[modelo][k + "_menos_md"]
            filas.append(f'{pref} & {modo} & {v["r"]["valor"]:.2f} & {v["mae"]["valor"]:.3f} & '
                         + intervalo(c["r"], 2) + " & " + intervalo(c["mae"], 3) + r" \\")
filas += [r"\bottomrule", r"\end{tabular}"]
(paper / "tabla_transferencia.tex").write_text(cab + "\n".join(filas) + "\n")

filas = [r"\begin{tabular}{@{}lrrrrrrrrrr@{}}", r"\toprule",
         r" & & & \multicolumn{2}{c}{MD} & \multicolumn{2}{c}{Full} & \multicolumn{2}{c}{Size matched} & \multicolumn{2}{c}{Excluded} \\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(l){10-11}",
         r"Linkage & Test & Train & $\rho$ & MAE & $\rho$ & MAE & $\rho$ & MAE & $\rho$ & MAE \\",
         r"\midrule"]
for tipo, en in clases.items():
    g = d["por_enlace"][tipo]
    vals = [en, str(g["n"]), f'{d["n_train"][tipo]:,}']
    for k in ("md", "rf_base", "rf_control", "rf_fuera"):
        r, m = g[k]
        vals.extend((f"{r:.2f}", f"{m:.3f}"))
    filas.append(" & ".join(vals) + r" \\")
filas += [r"\bottomrule", r"\end{tabular}"]
(paper / "tabla_por_enlace.tex").write_text(cab + "\n".join(filas) + "\n")

plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.left": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8e989e", "text.color": "#192e3d", "xtick.color": "#30434b"})
fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.85))
fig.subplots_adjust(left=.196, right=.985, bottom=.26, top=.79, wspace=.23)
styles = [("rf", "Random forest", "#136d88", "o", .145), ("ridge", "Ridge", "#b94c21", "s", -.145)]
for i, (ax, var, comp, tit) in enumerate(zip(axes, ["r","mae","mae"], ["md","md","cal"],
        ["(a) Correlation\nvs. one run", "(b) MAE\nvs. one run", "(c) MAE\nvs. calibrated run"])):
    for y in (.5, 1.5):
        ax.axhline(y, color="#e1e6e9", lw=.65)
    ax.axvline(0, color="#54636c", ls="--", lw=.9)
    for modelo, _, color, marca, offset in styles:
        for j, k in enumerate(("base", "control", "fuera")):
            m = e[modelo][k + "_menos_" + comp][var]
            v, (lo, hi) = m["valor"], m["ic"]
            ax.errorbar(v, 2 - j + offset, xerr=[[v-lo], [hi-v]], marker=marca, color=color,
                        ms=5, elinewidth=1.35, capsize=2.3, markeredgecolor="white", markeredgewidth=.65)
    ax.set_ylim(-.48, 2.48)
    ax.set_title(tit, fontsize=9.5, fontweight="bold", pad=6)
    ax.set_xlim((-.185,.255) if i == 0 else (-.165,.155))
    ax.set_xticks([-.1, 0., .1, .2] if i == 0 else [-.1, 0., .1])
    ax.set_yticks([2,1,0], ["Full training set", "Size matched", "Linkage excluded"] if not i else [])
    ax.tick_params(axis="y", length=0, pad=5, labelsize=9)
    ax.tick_params(axis="x", labelsize=8, length=3)
    ax.set_xlabel(r"$\Delta\rho$   (higher is better)" if not i else r"$\Delta$MAE   (lower is better)", fontsize=8.5, labelpad=3)
handles = [Line2D([], [], marker=m, color=c, label=name, markersize=5, linewidth=1.25) for _,name,c,m,_ in styles]
fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.56,-.012))
for ext in ("pdf","png"):
    fig.savefig(paper / f"figures/fig_transferencia.{ext}", dpi=360,
                metadata={"CreationDate": None} if ext == "pdf" else None)
