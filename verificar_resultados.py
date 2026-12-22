"""Comprueba consistencia entre análisis independientes y entradas publicadas."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from comun import originales_cribado, N_BOOT, SEMILLA_BOOT
from piloto import calcular, diferencias, macros, validar_etiquetas

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--sin-conductividad',action='store_true',help='Auditar solo los análisis que no requieren la entrada de conductividad')
args=parser.parse_args()
def read(name):return json.loads(Path(f'resultados/{name}.json').read_text())
T=pd.read_csv('resultados/tabla_por_trayectoria.csv')
A=originales_cribado(T)
U,H,M,C,V=(read(n) for n in ['incertidumbre','techo','ml_demo','asignacion','validacion_asignacion'])
assert len(A)==U['n_poblacion']==H['n_poblacion']==M['n_sistemas']==C['N']
rep=T[T.ns.eq(5)].groupby('sistema').filter(lambda g:len(g)==2)
assert rep.sistema.nunique()==U['replicas']['n_sistemas']==V['n_replicados']
for col in ['D_extremos','D_medio']:
    g=rep.groupby('sistema')[col]
    noise=np.log(g.first()/g.last()).std(ddof=1)/np.sqrt(2)
    expected=1-noise**2/np.log(A[col]).var(ddof=1)
    assert np.isclose(U['replicas'][col]['fiabilidad'],expected)
    assert np.isclose(H[col]['fiabilidad'],expected)
    assert np.isclose(C[f'modelo_{col}']['fiabilidad'],expected)
assert V['campana']['segundas_corridas']==V['campana']['n']//2
assert 'rerun policy' in V['campana']['bootstrap']
G=read('generalidad')
assert G['n_poblacion']==len(A)
assert np.isclose(G['Li']['fiabilidad'],U['replicas']['D_medio']['fiabilidad'])
for ion in ['Li','TFSI']:
    assert 0<G[ion]['fiabilidad']<1
if not args.sin_conductividad:
    assert G['conductividad_incluida']
    D=pd.read_csv('resultados/conductividad.csv')
    assert set(D.id)==set(T.id) and D.id.is_unique and (D.cond>0).all()
    assert G['n_poblacion']==len(A)
    assert np.isclose(G['Li']['fiabilidad'],U['replicas']['D_medio']['fiabilidad'])
    for ion in ['Li','TFSI','Cond']:
        assert 0<G[ion]['fiabilidad']<1
print(f'Consistencia verificada: {len(A)} sistemas originales de cribado, {rep.sistema.nunique()} pares replicados.')
if args.sin_conductividad: print('Conductividad omitida explícitamente en esta comprobación.')

P=read('piloto_scayle')
provenance=read('piloto_scayle_procedencia')
for filename, field in [('etiquetas_piloto.csv', 'source_labels_sha256'),
                        ('piloto_scayle_referencia.json', 'source_summary_sha256')]:
    assert hashlib.sha256(Path('resultados', filename).read_bytes()).hexdigest()==provenance[field]
assert P['corridas']==provenance['completed_runs'] and P['n_sistemas']==provenance['systems']
assert provenance['per_run_inputs_included']
labels=pd.read_csv('resultados/etiquetas_piloto.csv')
validar_etiquetas(labels,T)
replicas=set(T[T.ns.eq(5) & T.carpeta.str.contains('new_config',na=False)].sistema)
largas=set(T[T.ns.eq(50) & ~T.literatura].sistema)
assert len(replicas & largas)==provenance['eligible_systems']
selected=np.random.default_rng(provenance['system_selection_seed']).choice(
    sorted(replicas & largas),provenance['systems'],replace=False)
assert set(labels.sistema)==set(selected)
recalculated=calcular(labels)
assert max(diferencias(recalculated,P))<1e-12
assert max(diferencias(P,read('piloto_scayle_referencia')))<1e-12
assert Path('paper/numeros_piloto.tex').read_text()==macros(P)
from piloto import desglose, macros_desglose
D=desglose(labels)
assert max(diferencias(D,read('piloto_desglose')))<1e-12
assert Path('paper/numeros_piloto_desglose.tex').read_text()==macros_desglose(D)
print('Piloto: 50 corridas, 20 controles, selección aleatoria, bootstrap y macros verificados desde las etiquetas.')

# Ninguna macro sin valor ("n/a") puede aparecer en la prosa del artículo o del suplementario
import re
sin_valor={m for f in Path('paper').glob('numeros*.tex')
           for m in re.findall(r'\\newcommand\{\\(\w+)\}\{n/a\}',f.read_text())}
for doc in ['paper/manuscript.tex','paper/si.tex']:
    usadas=sin_valor & set(re.findall(r'\\(\w+)',Path(doc).read_text()))
    assert not usadas,f'{doc} usa macros sin valor: {sorted(usadas)}'
print('Texto: ninguna macro sin valor (n/a) en manuscript.tex ni si.tex.')

# R1/R2: con ρ = 1 el objetivo largo reproduce la simulación principal (dentro del error Monte Carlo)
OL=read('objetivo_largo'); C0=read('asignacion')
for top in ['0.1','0.01']:
    e=OL['campanas'][f'uno|{top}']
    for b in ['1.0','4.0']:
        ref=C0['resultados'][f'D_extremos|normal|{top}|uniforme|{b}']['recall']
        assert abs(e['uniforme'][b]-ref)<0.03,(top,b,e['uniforme'][b],ref)
assert 0<OL['rho']['valor']<=1.05
DET=OL['detectabilidad']
assert not DET['metodo']['prueba_bootstrap_real_reproducida']
assert not DET['metodo']['distribucion_nula_simulada']
for top in ['0.1','0.2']:
    assert 0<=DET[top]['fraccion_sobre_umbral_196sd']<=1
    assert DET[top]['sd_entre_campanas']>0 and DET[top]['n80_aproximado']>0
assert 'r_combinado' not in M['cota_fiabilidad'] and 'techo_combinado' not in M['cota_fiabilidad']
assert np.isclose(M['cota_fiabilidad']['r_minimo_plugin'],M['todas']['pearson']**2)
print(f"Objetivo largo: ρ = {OL['rho']['valor']:.2f}; caso ρ = 1 verificado; detectabilidad identificada como aproximación, no potencia de la prueba real.")

# Ampliación: mismos sistemas que el piloto, controles iguales a la tabla de HTP-MD y macros coherentes con el JSON
EA=pd.read_csv('resultados/etiquetas_ampliacion.csv')
assert set(EA.sistema)<=set(labels.sistema)
cortas5=T[T.ns.eq(5)]
for modo,replica in [('htpmd_original',False),('htpmd_replica',True)]:
    ctl=EA[EA.modo.eq(modo)].set_index('sistema')
    src=cortas5[cortas5.carpeta.str.contains('new_config',na=False).eq(replica)].set_index('sistema').loc[ctl.index]
    assert np.allclose(ctl.extremos,np.log(src.D_extremos),atol=1e-12) and np.allclose(ctl.medio,np.log(src.D_medio),atol=1e-12)
AM=read('ampliacion')
macros_amp=Path('paper/numeros_ampliacion.tex').read_text()
assert f"\\newcommand{{\\ampTN}}{{{AM['extremos']['T393']['razon_D_393_353']['n_sistemas']}}}" in macros_amp
assert f"\\newcommand{{\\ampEndTRatio}}{{{AM['extremos']['T393']['razon_D_393_353']['valor']:.1f}}}" in macros_amp
print(f"Ampliación: {EA.sistema.nunique()} sistemas del piloto, controles HTP-MD verificados, macros coherentes.")

# Réplicas propias: controles de HTP-MD iguales a la tabla, réplicas de HTP-MD que reproducen la fiabilidad del texto,
# muestra sin solapamiento con los replicados y macros coherentes con el JSON
EC=pd.read_csv('resultados/etiquetas_campana.csv')
for modo,replica in [('htpmd_original',False),('htpmd_replica',True)]:
    ctl=EC[EC.modo.eq(modo)].drop_duplicates('sistema').set_index('sistema')
    src=cortas5[cortas5.carpeta.str.contains('new_config',na=False).eq(replica)].drop_duplicates('sistema').set_index('sistema').loc[ctl.index]
    assert np.allclose(ctl.extremos,np.log(src.D_extremos),atol=1e-12) and np.allclose(ctl.medio,np.log(src.D_medio),atol=1e-12)
assert np.isfinite(EC[['extremos','medio']]).all().all() and not EC.duplicated(['sistema','modo']).any()
RP=read('replicas_propias'); U=read('incertidumbre')['replicas']
for est,col in (('extremos','D_extremos'),('medio','D_medio')):
    assert np.isclose(RP[est]['htpmd']['fiabilidad'],U[col]['fiabilidad']) and RP[est]['htpmd']['fiabilidad_ic95']==U[col]['fiabilidad_ic95']
muestra=set(EC[EC.modo.eq('vel_c1')].sistema)
assert len(muestra)==RP['n_muestra']==150 and not muestra & set(cortas5[cortas5.carpeta.str.contains('new_config',na=False)].sistema)
macros_rep=Path('paper/numeros_replicas.tex').read_text()
assert f"\\newcommand{{\\ownEndCombRel}}{{{RP['extremos']['combinada']['fiabilidad']:.2f}}}" in macros_rep
assert f"\\newcommand{{\\ownEndOwnRel}}{{{RP['extremos']['propia']['fiabilidad']:.2f}}}" in macros_rep
print(f"Réplicas propias: {len(muestra)} sistemas nuevos, controles HTP-MD verificados, fiabilidad de HTP-MD reproducida, macros coherentes.")

# Random forest frente a las réplicas propias y química del ruido: macros coherentes con los JSON
MR=read('ml_replicas_propias'); RQ=read('ruido_quimica')
assert abs(MR['pearson_global_ml_demo']-read('ml_demo')['todas']['pearson'])<1e-12 and MR['n']==150
assert f"\\newcommand{{\\mlOwnMeanTwo}}{{{MR['pearson_media2']:.2f}}}" in Path('paper/numeros_ml_replicas.tex').read_text()
assert RQ['n_sistemas']==244 and f"\\newcommand{{\\quimMinQ}}{{{min(d['q_bh_parcial'] for d in RQ['descriptores'].values()):.2f}}}" in Path('paper/numeros_quimica.tex').read_text()
print(f"Modelo frente a réplicas propias: {MR['pearson_media2']:.2f} con la media de dos; química del ruido en {RQ['n_sistemas']} sistemas: macros coherentes.")

# Diseño y recuento: las dos fases usan las mismas 150 identidades y 20 controles adicionales.
new = EC[~EC.modo.str.startswith("htpmd_")]
assert len(new) == RP["corridas_nuevas"] == 490
assert (new.T_ns == 5).all() and (new.n_li == 50).all()
assert new.groupby(["lote", "modo"]).size().to_dict() == {
    ("campana_validacion", "htpeq_c1"): 20, ("campana_validacion", "htpeq_c2"): 20,
    ("campana_vel", "vel_c1"): 150, ("campana_htpeq", "htpeq_c1"): 150, ("campana_htpeq", "htpeq_c2"): 150}
validacion = set(EC[EC.lote == "campana_validacion"].sistema)
assert len(validacion) == 20 and validacion <= set(rep.sistema) and validacion.isdisjoint(muestra)
assert len(EC) == 490 + 2 * len(validacion) + len(muestra)
for lote, modos in [("campana_validacion", ["htpeq_c1", "htpeq_c2", "htpmd_original", "htpmd_replica"]),
                    ("campana_vel", ["vel_c1", "htpmd_original"]), ("campana_htpeq", ["htpeq_c1", "htpeq_c2"])]:
    for modo in modos:
        assert set(EC[(EC.lote == lote) & (EC.modo == modo)].sistema) == (validacion if lote == "campana_validacion" else muestra)
assert r"\newcommand{\ownTotalRuns}{574}" in macros_rep

# Recalcular el estimador y la diferencia pareada con los CSV, sin usar la función del generador.
q = EC[EC.sistema.isin(muestra)].pivot(index="sistema", columns="modo", values="extremos").sort_index()
q = q.join(pd.read_csv("resultados/ml_predicciones.csv").set_index("sistema"), validate="one_to_one")
hold = pd.read_csv("resultados/ml_holdout.csv").set_index("sistema")
assert set(hold.index) == muestra and MR["n_train_holdout"] == len(A) - len(muestra)
q = q.join(hold, validate="one_to_one")
assert np.isfinite(q.values).all()
orig = q.htpmd_original.to_numpy()
ref = (q.htpeq_c1.to_numpy() + q.htpeq_c2.to_numpy()) / 2
idx = np.random.default_rng(SEMILLA_BOOT).integers(0, len(q), (N_BOOT, len(q)))
def correlacion(x, y):
    xc = x - x.mean(axis=-1, keepdims=True)
    yc = y - y.mean(axis=-1, keepdims=True)
    return (xc * yc).sum(axis=-1) / np.sqrt((xc**2).sum(axis=-1) * (yc**2).sum(axis=-1))
def validar_cifra(clave, macro, valor, boot, dec=2):
    lo, hi = np.quantile(boot, [.025, .975])
    np.testing.assert_allclose([MR[clave], *MR[clave + "_ic95"]], [valor, lo, hi], atol=1e-12, rtol=0)
    for sufijo, dato in zip(("", "Lo", "Hi"), (valor, lo, hi)):
        assert f"\\newcommand{{\\{macro}{sufijo}}}{{{dato:.{dec}f}}}" in Path("paper/numeros_ml_replicas.tex").read_text()
sim = correlacion(orig, ref)
bsim = correlacion(orig[idx], ref[idx])
validar_cifra("simulacion_original_frente_a_media2", "mlOwnSimMeanTwo", sim, bsim)
for pred, clave, macro, delta, dm in [
        (q.prediccion, "pearson_media2", "mlOwnMeanTwo", "modelo_menos_simulacion", "mlOwnModelMinusSim"),
        (q.holdout, "holdout_pearson", "mlHoldPearson", "holdout_delta", "mlHoldDelta")]:
    x = pred.to_numpy()
    r, br = correlacion(x, ref), correlacion(x[idx], ref[idx])
    validar_cifra(clave, macro, r, br)
    validar_cifra(delta, dm, r - sim, br - bsim)
err = abs(q.holdout.to_numpy() - ref) - abs(orig - ref)
validar_cifra("holdout_delta_mae", "mlHoldDiffMae", err.mean(), err[idx].mean(axis=1), 3)
dh = np.log(rep.sort_values("id").groupby("sistema").D_extremos.agg(["first", "last"]))
dp = q.htpeq_c1 - q.htpeq_c2
for clave, dif in [("propia", dp), ("combinada", pd.concat([dh["first"] - dh["last"], dp]))]:
    fiab = 1 - dif.var(ddof=1) / (2 * np.log(A.D_extremos).var(ddof=1))
    np.testing.assert_allclose(RP["extremos"][clave]["fiabilidad"], fiab)
    np.testing.assert_allclose(RP["extremos"][clave]["techo_correlacion"], np.sqrt(fiab))
matched = 1 - dp.to_numpy()[idx].var(axis=1) / (2 * orig[idx].var(axis=1))
np.testing.assert_allclose(RP["extremos"]["propia_poblacion_de_la_muestra"]["fiabilidad_ic95"],
                           np.quantile(matched, [.025, .975]))
print("Campaña, fiabilidad y comparaciones pareadas del modelo verificadas desde los CSV.")

# Verificación independiente sobre la unidad abierta. Buscar ambos conectores por SMARTS.
from rdkit import Chem
from collections import Counter
motivos = {sym: Chem.MolFromSmarts(f"[Cu]~[{sym[0]}].[{sym[1]}]-C(=O)-[Au]")
           for sym in ("OO", "ON", "NO", "NN")}
def tipo(smi):
    mol = Chem.MolFromSmiles(smi)
    matches = [sym for sym, pat in motivos.items() if mol.HasSubstructMatch(pat)]
    assert len(matches) == 1, smi
    return {"OO": "carbonato", "ON": "uretano", "NO": "uretano", "NN": "urea"}[matches[0]]
smiles = A.merge(pd.read_csv("resultados/estructuras.csv")[["id","mol_smiles"]], on="id", validate="one_to_one")
from rdkit.Chem import rdFingerprintGenerator
gen_morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
moleculas = smiles.mol_smiles.map(Chem.MolFromSmiles)
assert moleculas.map(Chem.MolToSmiles).is_unique
assert moleculas.map(lambda mol: gen_morgan.GetCountFingerprintAsNumPy(mol).tobytes()).is_unique
clase = smiles.set_index("sistema").mol_smiles.map(tipo)
dif = pd.concat([dh["first"] - dh["last"], dp])
subgrupo = clase.loc[dif.index]
assert len(clase) == len(A) and dif.index.is_unique and len(dif) == RQ["n_sistemas"]
assert dict(Counter(clase)) == RQ["enlaces"]["poblacion"]
assert dict(Counter(subgrupo)) == RQ["enlaces"]["pares"] == {"carbonato": 142, "uretano": 59, "urea": 43}
for grupo, pref in (("carbonato", "Carbonate"), ("uretano", "Urethane"), ("urea", "Urea")):
    dato = RQ["por_enlace"][grupo]
    med = A.set_index("sistema").loc[clase[clase == grupo].index, "D_extremos"].median()
    escala = np.sqrt((dif[subgrupo == grupo]**2).mean() / 2)
    assert np.isclose(med, dato["mediana_D"]) and np.isclose(escala, dato["sd_rms"])
    assert dato["n_propia"] == (subgrupo.loc[dp.index] == grupo).sum()
    assert dato["n_plataforma"] == (subgrupo.loc[dh.index] == grupo).sum()
    assert f"\\newcommand{{\\quim{pref}Median}}{{{med:.3f}}}" in Path("paper/numeros_quimica.tex").read_text()
uretano = subgrupo.eq("uretano")
ratio = np.sqrt((dif[uretano]**2).mean() / (dif[~uretano]**2).mean())
assert uretano.sum() == RQ["clases"]["enlace_uretano"]["n_con"]
assert np.isclose(ratio, RQ["clases"]["enlace_uretano"]["razon"])
assert f"\\newcommand{{\\quimUrethaneRatio}}{{{ratio:.2f}}}" in Path("paper/numeros_quimica.tex").read_text()
ctrl = read("asignacion_control")
assert np.isclose(ctrl["modelos"]["propia"]["fiabilidad"], RP["extremos"]["propia"]["fiabilidad"])
assert ctrl["modelos"]["constante"]["b"] == 0
for modelo, pref in (("propia", "Own"), ("constante", "Flat")):
    for t, nt in (("0.01", "One"), ("0.1", "Ten")):
        row = ctrl[modelo][t]
        curve = np.maximum.accumulate(row["frontera"])
        assert curve[0] <= row["uniforme_4"] <= curve[-1]
        eq = np.interp(row["uniforme_4"], curve, ctrl["presupuestos"])
        assert np.isclose(eq, row["presupuesto"])
        assert f"\\newcommand{{\\al{pref}Eq{nt}}}{{{eq:.2f}}}" in Path("paper/numeros_asignacion.tex").read_text()
print("Enlaces terminales y sensibilidades de asignación verificados.")

# El conjunto de evaluación y los tres tamaños se comprueban con la clasificación
# independiente por SMARTS. Recalcular los contrastes desde las predicciones publicadas.
tra = read("transferencia")
tp = pd.read_csv("resultados/transferencia_predicciones.csv", index_col="sistema")
assert set(tp.index) == muestra and tp.index.is_unique and tp.index.is_monotonic_increasing
assert (clase.loc[tp.index] == tp.enlace).all()
np.testing.assert_allclose(tp.extremos_rf_base, hold.loc[tp.index, "holdout"], rtol=0, atol=1e-12)
assert tra["n_train"]["base"] == len(A) - len(tp)
for nombre, g in tp.groupby("enlace"):
    assert tra["n_train"][nombre] == ((~clase.index.isin(tp.index)) & clase.ne(nombre)).sum()
    assert tra["por_enlace"][nombre]["n"] == len(g)
    for met in ("md", "rf_base", "rf_fuera", "ridge_base", "ridge_fuera"):
        serie = g["extremos_" + met]
        np.testing.assert_allclose(tra["por_enlace"][nombre][met],
                                   [serie.corr(g.extremos_ref), (serie-g.extremos_ref).abs().mean()])
    pares = [g[f"extremos_rf_control{j}"] for j in range(1,6)]
    np.testing.assert_allclose(tra["por_enlace"][nombre]["rf_control"],
        np.mean([[p.corr(g.extremos_ref), (p-g.extremos_ref).abs().mean()] for p in pares], axis=0))
ix_tr = np.vstack([np.arange(len(tp)), np.random.default_rng(SEMILLA_BOOT).integers(
    len(tp), size=(N_BOOT, len(tp)))])
for med in ("extremos", "medio"):
    datos = EC[EC.sistema.isin(muestra)].pivot(index="sistema", columns="modo", values=med).loc[tp.index]
    media = (datos.htpeq_c1 + datos.htpeq_c2)/2
    np.testing.assert_allclose(tp[med+"_ref"], media)
    np.testing.assert_allclose(tp[med+"_md"], datos.htpmd_original)
    y_tr = media.to_numpy()[ix_tr]
    def valores(col):
        x_tr = tp[med + "_" + col].to_numpy()[ix_tr]
        return np.array([correlacion(x_tr, y_tr), np.mean(abs(x_tr-y_tr), axis=1)])
    def contrasta(res, vals):
        for k, serie in zip(("r", "mae"), vals):
            np.testing.assert_allclose([res[k]["valor"], *res[k]["ic"]],
                [serie[0], *np.percentile(serie[1:], [2.5, 97.5])], atol=1e-12, rtol=0)
    md_tr = valores("md")
    contrasta(tra[med]["md"], md_tr)
    originales = rep.loc[~rep.carpeta.str.contains("new_config"), :].set_index("sistema")
    replicas_cal = rep.loc[rep.carpeta.str.contains("new_config"), :].set_index("sistema")
    assert set(originales.index) == set(replicas_cal.index) and muestra.isdisjoint(originales.index)
    assert len(originales) == tra["calibracion"]["n"]
    x_cal = np.log(originales["D_"+med])
    y_cal = np.log(replicas_cal.loc[x_cal.index, "D_"+med])
    slope = x_cal.cov(y_cal)/x_cal.var()
    offset = y_cal.mean() - slope*x_cal.mean()
    assert slope > 0
    np.testing.assert_allclose([slope,offset], [tra["calibracion"][med][k] for k in ("pendiente","intercepto")])
    np.testing.assert_allclose(tp[med+"_cal"], slope*datos.htpmd_original+offset)
    cal_tr = valores("cal")
    contrasta(tra[med]["cal"], cal_tr)
    for met in ("rf", "ridge"):
        rf_tr = tra[med][met]
        pares = {p: valores(met+"_"+p) for p in ("base", "fuera")}
        if med == "extremos":
            sub = [valores(f"{met}_control{j}") for j in range(1,6)]
            np.testing.assert_allclose(rf_tr["por_control"], [x[:,0] for x in sub])
            pares["control"] = sum(sub)/len(sub)
        for p, vals in pares.items():
            contrasta(rf_tr[p], vals)
            contrasta(rf_tr[p+"_menos_md"], vals-md_tr)
            contrasta(rf_tr[p+"_menos_cal"], vals-cal_tr)
            if p != "fuera":
                contrasta(rf_tr["fuera_menos_"+p], pares["fuera"]-vals)
print("Contrastes por enlace, controles de tamaño y dos estimadores de difusividad verificados.")

# Contrastar las cifras que se citan en resumen, carta y discusión con sus macros.
tex_tr = Path("paper/numeros_transferencia.tex").read_text()
for key, typ, prefix, dec in (("fuera", "r", "ExclCorr", 2), ("fuera", "mae", "ExclMae", 3),
        ("fuera_menos_md", "r", "ExclDiffCorr", 2), ("control", "r", "MatchedCorr", 2),
        ("fuera_menos_control", "r", "SizeDiffCorr", 2),
        ("base_menos_cal", "mae", "BaseCalMae", 3), ("fuera_menos_cal", "mae", "ExclCalMae", 3)):
    v = tra["extremos"]["rf"][key][typ]
    for suffix, value in zip(("", "Lo", "Hi"), [v["valor"], *v["ic"]]):
        assert f"\\newcommand{{\\tr{prefix}{suffix}}}{{{value:.{dec}f}}}" in tex_tr
for name, val, dec in (("FullR", MR["holdout_pearson"], 3), ("SingleR", sim, 3),
                       ("MatchedGain", tra["extremos"]["rf"]["control_menos_md"]["r"]["valor"], 2)):
    assert f"\\newcommand{{\\tr{name}}}{{{val:.{dec}f}}}" in tex_tr
print("Monómeros, huellas y cifras de transferencia del texto verificados.")

# v1.0.22: correlación dentro de clase, calibración sin la clase de prueba, controles de
# etiquetas y niveles por clase, recalculados de forma independiente desde las predicciones.
cls_tr = tp.enlace.to_numpy()[ix_tr]
ref_tr = tp.extremos_ref.to_numpy()[ix_tr]
def dentro_v(col):
    x = tp["extremos_" + col].to_numpy()[ix_tr].copy()
    y = ref_tr.copy()
    for g in ("carbonato", "uretano", "urea"):
        m = cls_tr == g
        x = x - m * (np.where(m, x, 0).sum(1, keepdims=True) / m.sum(1, keepdims=True))
        y = y - m * (np.where(m, y, 0).sum(1, keepdims=True) / m.sum(1, keepdims=True))
    return correlacion(x, y)
def contrasta_uno(res, serie):
    np.testing.assert_allclose([res["valor"], *res["ic"]],
        [serie[0], *np.percentile(serie[1:], [2.5, 97.5])], atol=1e-12, rtol=0)
rfj = tra["extremos"]["rf"]
d_md = dentro_v("md")
d_f = dentro_v("rf_fuera")
d_c = np.mean([dentro_v(f"rf_control{j}") for j in range(1, 6)], axis=0)
d_e = np.mean([dentro_v(f"rf_etiqueta{j}") for j in range(1, 6)], axis=0)
contrasta_uno(rfj["fuera"]["r_dentro"], d_f)
contrasta_uno(rfj["fuera_menos_control"]["r_dentro"], d_f - d_c)
contrasta_uno(rfj["fuera_menos_etiqueta"]["r_dentro"], d_f - d_e)
contrasta_uno(rfj["fuera_menos_md"]["r_dentro"], d_f - d_md)
originales = rep.loc[~rep.carpeta.str.contains("new_config"), :].set_index("sistema")
replicas_cal = rep.loc[rep.carpeta.str.contains("new_config"), :].set_index("sistema")
clase_par = clase.loc[originales.index]
for med in ("extremos", "medio"):
    for g in ("carbonato", "uretano", "urea"):
        sel = clase_par.index[clase_par != g]
        xc = np.log(originales.loc[sel, "D_" + med]); yc = np.log(replicas_cal.loc[sel, "D_" + med])
        b1 = xc.cov(yc) / xc.var(); b0 = yc.mean() - b1 * xc.mean()
        fila = tp.enlace == g
        np.testing.assert_allclose(tp.loc[fila, med + "_calsin"], b1 * tp.loc[fila, med + "_md"] + b0)
assert tra["calibracion"]["n_por_enlace"] == {g: int((clase_par == g).sum()) for g in ("carbonato", "uretano", "urea")}
for g, sub in tp.groupby("enlace"):
    niv = tra["por_enlace"][g]["nivel"]
    np.testing.assert_allclose(niv["rf_fuera"], (sub.extremos_rf_fuera - sub.extremos_ref).mean())
    np.testing.assert_allclose(niv["rf_etiqueta"], np.mean([(sub[f"extremos_rf_etiqueta{j}"] - sub.extremos_ref).mean()
                                                             for j in range(1, 6)]))
assert len(rfj["fuera_semillas"]["r"]) == 5
np.testing.assert_allclose(rfj["fuera_semillas"]["r"][0], rfj["fuera"]["r"]["valor"])
for k, col in enumerate(["rf_fuera"] + [f"rf_fuera_s{i}" for i in range(2, 6)]):
    np.testing.assert_allclose(rfj["fuera_semillas"]["r"][k], tp["extremos_" + col].corr(tp.extremos_ref))
tex_tr = Path("paper/numeros_transferencia.tex").read_text()
for prefix, v in (("SizeDiffWithin", rfj["fuera_menos_control"]["r_dentro"]),
                  ("LabelDiffCorr", rfj["fuera_menos_etiqueta"]["r"]),
                  ("ExclCalsinMae", rfj["fuera_menos_calsin"]["mae"])):
    dec = 3 if "Mae" in prefix else 2
    for suffix, value in zip(("", "Lo", "Hi"), [v["valor"], *v["ic"]]):
        assert f"\\newcommand{{\\tr{prefix}{suffix}}}{{{value:.{dec}f}}}" in tex_tr, prefix
print("Correlación dentro de clase, calibración sin la clase, controles de etiquetas y semillas verificados.")

# Contrastes pareados a partir de las predicciones publicadas. Rangos medios con pandas.
def comprobar_contraste(v, serie, prefijo=None):
    vals = [serie[0], *np.percentile(serie[1:], [2.5, 97.5])]
    np.testing.assert_allclose([v["valor"], *v["ic"]], vals, rtol=0, atol=1e-12)
    if prefijo:
        for suf, val in zip(("", "Lo", "Hi"), vals):
            assert f"\\newcommand{{\\tr{prefijo}{suf}}}{{{val:.3f}}}" in tex_tr

for med in ("extremos", "medio"):
    err = lambda k: (tp[med+"_"+k] - tp[med+"_ref"]).abs().to_numpy()
    comprobar_contraste(tra[med]["mae_calsin_menos_cal"], (err("calsin")-err("cal"))[ix_tr].mean(1),
                        "CalPenalty" if med == "extremos" else None)
for grupo, nombre in (("carbonato", "Carbonate"), ("uretano", "Urethane"), ("urea", "Urea")):
    sub = tp[tp.enlace == grupo]
    n = len(sub)
    ids = np.vstack([np.arange(n), np.random.default_rng(SEMILLA_BOOT).integers(n, size=(N_BOOT, n))])
    def rangos(col):
        return pd.DataFrame(sub["extremos_"+col].to_numpy()[ids]).rank(axis=1).to_numpy()
    ref_rank = rangos("ref")
    datos = tra["por_enlace"][grupo]["spearman"]
    fuera_rank = correlacion(rangos("rf_fuera"), ref_rank)
    comprobar_contraste(datos["fuera"], fuera_rank)
    for k, suf in (("control","RankSize"), ("etiqueta","RankLabel")):
        control_rank = np.mean([correlacion(rangos(f"rf_{k}{j}"), ref_rank) for j in range(1,6)], axis=0)
        comprobar_contraste(datos[k], control_rank)
        comprobar_contraste(datos["fuera_menos_"+k], fuera_rank-control_rank, nombre+suf)
print("Spearman por clase y diferencias pareadas entre calibraciones verificados.")
