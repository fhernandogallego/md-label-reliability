"""Gráfico resumen (8,25 cm x 4,45 cm), esquemático pero con las cifras de los resultados.

Izquierda: correlación con la media de dos corridas nuevas (campaña propia, 150 sistemas) de UNA simulación de 5 ns del
propio sistema y del random forest de huellas, con el techo de ruido de esa referencia (√r₂ con la fiabilidad propia).
Derecha: candidatos ordenados por su primera corrida y réplicas extra concentradas cerca del corte del top 10 %
(asignación a la frontera), con el ahorro frente a cuatro réplicas uniformes.
Lee resultados/incertidumbre.json, ml_replicas_propias.json y asignacion.json.
Uso: python toc.py → paper/figures/toc.pdf y toc.png
"""
import json
import numpy as np
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

AZUL, NARANJA, VERDE, TINTA, TINTA2, REJ = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 6.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": TINTA2,
                     "axes.labelcolor": TINTA, "xtick.color": TINTA2, "ytick.color": TINTA2, "pdf.fonttype": 42,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
U = json.load(open("resultados/incertidumbre.json"))["replicas"]["D_extremos"]
MR = json.load(open("resultados/ml_replicas_propias.json"))
equivalente = json.load(open("resultados/asignacion.json"))["equivalencia"]["D_extremos|normal|0.1|4"]["presupuesto_frontera"]
r, s_run = U["fiabilidad"], U["sd_run"]; s_sis = np.sqrt(r * s_run ** 2 / (1 - r))
rng = np.random.default_rng(7)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.25 / 2.54, 4.45 / 2.54), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.42})

# --- izquierda: una simulación frente al modelo, contra una etiqueta replicada ---
vals = [MR["simulacion_original_frente_a_media2"], MR["pearson_media2"]]
ics = [MR["simulacion_original_frente_a_media2_ic95"], MR["pearson_media2_ic95"]]
x = np.arange(2)
a1.bar(x, vals, color=[REJ, AZUL], width=0.62, lw=0)
a1.errorbar(x, vals, yerr=np.array([[v - lo, hi - v] for v, (lo, hi) in zip(vals, ics)]).T, fmt="none", ecolor=TINTA2, elinewidth=0.6, capsize=1.5)
techo = MR["techo_media2_propia"]
a1.axhline(techo, color=TINTA, lw=0.6, ls=(0, (2, 2)))
a1.text(1.45, techo + 0.025, f"noise ceiling {techo:.2f}", ha="right", va="bottom", fontsize=5.4, color=TINTA)
for xi, v in zip(x, vals): a1.text(xi, v / 2, f"{v:.2f}", ha="center", va="center", fontsize=6.2, color=TINTA if xi == 0 else "white")
a1.set_xticks(x); a1.set_xticklabels(["One 5 ns\nMD run", "Fingerprint\nML model"], fontsize=5.8)
a1.set_ylim(0, 1); a1.set_yticks([0, 0.5, 1]); a1.set_ylabel("Correlation with\nmean ln D", fontsize=5.8, labelpad=1.5)
a1.set_title("Predicting a two-run mean", fontsize=6.0, pad=3)

# --- derecha: asignación adaptativa real (frontera), por tandas ---
N, k, extra_total, tanda = 40, 4, 40, 4
mu = rng.normal(0, s_sis, N)
def post(suma, n):
    prec = 1 / s_sis ** 2 + n / s_run ** 2; return (suma / s_run ** 2) / prec, 1 / np.sqrt(prec)
suma = mu + rng.normal(0, s_run, N); n = np.ones(N); orden = np.argsort(-suma)
resto = extra_total
while resto > 0:
    m, sp = post(suma, n); c = np.sort(m)[-k]; p = stats.norm.cdf((m - c) / sp)
    sel = np.argsort(-(p * (1 - p)))[:min(tanda, resto)]
    suma[sel] += mu[sel] + rng.normal(0, s_run, len(sel)); n[sel] += 1; resto -= len(sel)
x = np.arange(N)
a2.bar(x, np.ones(N), color=REJ, width=0.8, lw=0)
a2.bar(x, n[orden] - 1, bottom=1, color=NARANJA, width=0.8, lw=0)
a2.axvline(k - 0.5, color=TINTA, lw=0.6, ls=(0, (2, 2)))
a2.text(k + 0.4, n.max() + 0.9, "Top 10% cutoff", fontsize=5.4, color=TINTA, va="center")
a2.set_xticks([]); a2.set_ylim(0, n.max() + 1.6); a2.set_yticks([1, int(n.max() // 2), int(n.max())])
a2.set_xlabel("Candidates by first run"); a2.set_ylabel("Runs")
a2.text(N - 0.5, 0.55 * n.max(), f"Simulated screening\nSame recall with\n{equivalente:.1f} vs 4 runs\nper candidate", ha="right", va="center", fontsize=5.6, color=NARANJA)
a2.set_title("Rerun near the cutoff", fontsize=6.0, pad=3)

fig.subplots_adjust(left=0.15, right=0.985, bottom=0.17, top=0.90)          # tamaño exacto 8,25 x 4,45 cm (sin recorte)
fig.savefig("paper/figures/toc.pdf")
fig.savefig("paper/figures/toc.png", dpi=600)
print(f"toc: simulación {vals[0]:.2f}, modelo {vals[1]:.2f}, techo {techo:.2f}, presupuesto {equivalente:.2f}")
