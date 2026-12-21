"""Figuras de dependencia temporal y variabilidad entre réplicas, sin datos crudos."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

T = pd.read_csv('resultados/tabla_por_trayectoria.csv')
G = json.load(open('resultados/preliminar.json'))['largas']
blue, orange, green = '#2a78d6', '#eb6834', '#1baf7a'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axs=plt.subplots(1,3,figsize=(7.2,2.6),layout='constrained')
for ns,color in [(5,blue),(50,orange)]:
    x=np.sort(T.loc[T.ns==ns,'beta_medio'].dropna())
    axs[0].plot(x,np.arange(1,len(x)+1)/len(x),color=color,label=f'{ns} ns (n={len(x):,})')
axs[0].axvline(.9,color=green,ls=':',lw=1)
axs[0].axvline(1,color='0.4',ls='--',lw=1)
axs[0].set(xlabel='Effective MSD exponent β',ylabel='Cumulative fraction',xlim=(0,1.3),ylim=(0,1))
axs[0].legend(loc='lower left',frameon=True,facecolor='white',edgecolor='none',framealpha=.9,fontsize=7)
t=G['retardos_ns']
axs[1].fill_between(t,G['razon_p10'],G['razon_p90'],color=blue,alpha=.18)
axs[1].plot(t,G['razon_mediana'],color=blue,marker='o',ms=3)
axs[1].axhline(1,color='0.4',ls='--',lw=1)
axs[1].set(ylabel=r'$D_{app}(\tau)/D_{app}(25\,ns)$')
axs[2].plot(t,G['spearman_vs_25ns'],color=orange,marker='o',ms=3)
axs[2].set(ylabel='Spearman ρ with 25 ns ranking',ylim=(.85,1.01))
for ax in axs[1:]:
    ax.set_xscale('log');ax.set_xticks([.5,1,5,25],['0.5','1','5','25']);ax.set_xlabel('Observation lag τ (ns)')
for j,ax in enumerate(axs):ax.set_title(f'({chr(97+j)})',loc='left',fontsize=10)
fig.savefig('paper/figures/fig1_time_dependence.pdf');fig.savefig('paper/figures/fig1_time_dependence.png',dpi=180);plt.close(fig)
C=T[(T.ns==5)&~T.literatura].sort_values('id')
R=C.groupby('sistema').filter(lambda g:len(g)==2)
# Ambas fuentes en la misma escala. Las etiquetas de campaña ya están en ln D.
A = pd.read_csv("resultados/etiquetas_campana.csv")
P = A[A.lote.eq("campana_htpeq")].pivot(index="sistema", columns="modo", values="extremos")
pairs = [
    ("HTP-MD", np.log(R.groupby("sistema").D_extremos.first()),
     np.log(R.groupby("sistema").D_extremos.last()), blue, "o"),
    ("SCAYLE", P.htpeq_c1, P.htpeq_c2, green, "^"),
]
fig, axs = plt.subplots(1, 3, figsize=(7.8, 2.85), layout="constrained")
limits = [np.floor(min(min(x.min(), y.min()) for _, x, y, _, _ in pairs)),
          np.ceil(max(max(x.max(), y.max()) for _, x, y, _, _ in pairs))]
for j, (name, x, y, color, marker) in enumerate(pairs):
    ax = axs[j]
    diff = x - y
    sd = diff.std(ddof=1) / np.sqrt(2)
    ax.plot(limits, limits, color="0.45", ls="--", lw=1)
    ax.scatter(x, y, s=12, color=color, marker=marker, alpha=0.72, linewidth=0)
    ax.set(xlim=limits, ylim=limits, xlabel="First run, ln D", ylabel="Second run, ln D")
    ax.set_title(f"({'ab'[j]}) {name} (n = {len(x)})", loc="left", fontsize=10)
    ax.text(.95, .06, rf"$\sigma_{{\rm run}}={sd:.2f}$", transform=ax.transAxes, ha="right", fontsize=9)
    axs[2].step(np.r_[0, np.sort(diff.abs())], np.arange(len(diff)+1) / len(diff), where="post",
                color=color, ls=["-", "--"][j], label=name, lw=1.6)
axs[2].set(xlabel=r"$|\ln D_1-\ln D_2|$", ylabel="Cumulative fraction", xlim=(0, None), ylim=(0, 1.03))
axs[2].set_title("(c) Paired differences", loc="left", fontsize=10)
axs[2].legend(loc="lower right", frameon=False, fontsize=8)
for ax in axs:
    ax.tick_params(labelsize=8)
    ax.set_box_aspect(1)
fig.savefig("paper/figures/fig_noise_replicas.pdf")
fig.savefig("paper/figures/fig_noise_replicas.png", dpi=210)
plt.close(fig)
