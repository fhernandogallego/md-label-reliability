"""Gráfico del índice. Mismos polímeros y misma referencia en los tres contrastes."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = json.loads(Path("resultados/transferencia.json").read_text())
n = sum(v["n"] for v in d["por_enlace"].values())
rf = d["extremos"]["rf"]
tinta, azul, naranja, gris = "#162f43", "#136d88", "#b94c21", "#536574"
plt.rcParams.update({"pdf.fonttype": 42, "text.color": tinta, "font.size": 7.3})
fig = plt.figure(figsize=(8.25/2.54, 4.45/2.54))
fig.text(.5, .916, "Random forest vs. one 5 ns MD run", ha="center", weight="bold", fontsize=8.6)
fig.text(.5, .803, f"{n} polymers   |   Mean Li⁺ ln D from two new runs as reference",
         ha="center", fontsize=6.55, color=gris)
ax = fig.add_axes([.384, .25, .472, .485])
ax.axvline(0, color=gris, ls="--", lw=.85)
for j, (k, label, c) in enumerate([("base","Full training set",azul), ("control","Size matched",azul),
                                  ("fuera","Linkage excluded",naranja)]):
    m = rf[k + "_menos_md"]["r"]
    v, (lo, hi) = m["valor"], m["ic"]
    ax.errorbar(v, 2-j, xerr=[[v-lo], [hi-v]], marker="o", color=c, ms=4.8, elinewidth=1.4,
                capsize=2, markeredgecolor="white", markeredgewidth=.55)
    ax.text(-.05, 2-j, label, ha="right", va="center", transform=ax.get_yaxis_transform(), color=c)
    ax.text(1.015, 2-j, f"{v:+.2f}", ha="left", va="center", transform=ax.get_yaxis_transform(),
            color=c, fontsize=7, weight="bold")
ax.set_xlim(-.09,.255)
ax.set_ylim(-.5, 2.5)
ax.set_xticks([0., .1, .2], ["0", "+0.1", "+0.2"])
ax.tick_params(axis="x", colors=gris, length=2, labelsize=6.8, pad=2)
ax.set_yticks([])
ax.spines[["left", "right", "top"]].set_visible(False)
ax.spines["bottom"].set_color(gris)
ax.spines["bottom"].set_linewidth(.55)
fig.text(.5, .048, "Paired difference in Pearson correlation (95% CI)", ha="center", fontsize=7)
for ext in ("pdf","png"):
    fig.savefig(f"paper/figures/toc.{ext}", dpi=600,
                metadata={"CreationDate": None} if ext == "pdf" else None)
