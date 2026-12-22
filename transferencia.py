"""Prueba exploratoria en los mismos polímeros con y sin su tipo de enlace en entrenamiento.

Ejecutar tras ml_replicas_propias.py. Los controles de tamaño comparten sus filas
entre modelos. El bootstrap conserva juntos referencia, simulación y predicciones.
Desde la v1.0.22 se añaden: controles con el mismo tamaño y la misma distribución de
etiquetas que cada exclusión, cinco semillas del bosque en los ajustes con exclusión,
un vecino más próximo por Tanimoto (k = 10), una calibración que deja fuera los pares
de la clase de prueba, la correlación dentro de cada clase y los desplazamientos de nivel.
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor

from comun import SEMILLA_BOOT, N_BOOT, ic, originales_cribado
from enlaces import unidad_cerrada

TIPOS = ("carbonato", "uretano", "urea")
N_CONTROLES, SEMILLA = 5, 20261221
SEMILLA_ETIQUETA, N_BINS = 20261222, 10
SEMILLAS_RF = (20261019, 20261101, 20261102, 20261103, 20261104)
MODELOS = ("rf", "ridge", "knn")
RES = Path("resultados")


def particiones(clase, test, n_controles=N_CONTROLES):
    """Máscaras en orden original. Cada trío de ajustes da una predicción por sistema."""
    rng = np.random.default_rng(SEMILLA)
    base = np.flatnonzero(~test)
    if set(clase) != set(TIPOS) or set(clase[test]) != set(TIPOS):
        raise ValueError("Falta un tipo de enlace en la muestra o hay tipos desconocidos")
    for tipo in TIPOS:
        fuera = (~test) & (clase != tipo)
        destino = test & (clase == tipo)
        yield "fuera", tipo, fuera, destino
        for j in range(n_controles):
            filas = rng.choice(base, size=fuera.sum(), replace=False)
            tr = np.zeros_like(test)
            tr[filas] = True
            yield f"control{j+1}", tipo, tr, destino


def particiones_etiqueta(clase, test, y, n_controles=N_CONTROLES):
    """Controles con el tamaño y el histograma de etiquetas de cada exclusión.

    Las clases de etiqueta son deciles del conjunto completo de entrenamiento. En cada
    decil se toman, sin reemplazo y de todas las clases, tantas filas como tiene la
    exclusión. La exclusión está contenida en el conjunto completo, así que siempre hay
    filas suficientes.
    """
    rng = np.random.default_rng(SEMILLA_ETIQUETA)
    base = ~test
    cortes = np.quantile(y[base], np.linspace(0, 1, N_BINS + 1)[1:-1])
    bin_ = np.searchsorted(cortes, y, side="right")
    for tipo in TIPOS:
        fuera = base & (clase != tipo)
        destino = test & (clase == tipo)
        for j in range(n_controles):
            tr = np.zeros_like(test)
            for b in range(N_BINS):
                disponibles = np.flatnonzero(base & (bin_ == b))
                k = int((fuera & (bin_ == b)).sum())
                tr[rng.choice(disponibles, size=k, replace=False)] = True
            yield f"etiqueta{j+1}", tipo, tr, destino


def ajustar(x, y, tr, te, metodo, semilla=SEMILLAS_RF[0]):
    if np.any(tr & te):
        raise ValueError("Solapamiento entre ajuste y evaluación")
    if metodo == "rf":
        m = RandomForestRegressor(n_estimators=400, max_features=.3, min_samples_leaf=2,
                                  n_jobs=-1, random_state=semilla)
    elif metodo == "ridge":
        m = Ridge(alpha=1., solver="cholesky")
    elif metodo == "knn":
        # Tanimoto sobre huellas binarias: distancia de Jaccard, diez vecinos, sin ajuste.
        m = KNeighborsRegressor(n_neighbors=10, metric="jaccard", algorithm="brute", n_jobs=-1)
        return m.fit(x[tr] > 0, y[tr]).predict(x[te] > 0)
    else:
        raise ValueError(metodo)
    return m.fit(x[tr], y[tr]).predict(x[te])


def predicciones():
    t = pd.read_csv(RES / "tabla_por_trayectoria.csv")
    e = pd.read_csv(RES / "estructuras.csv")[["id", "mol_smiles"]]
    s = originales_cribado(t.merge(e, on="id", how="left", validate="many_to_one")).set_index("sistema")
    a = pd.read_csv(RES / "etiquetas_campana.csv")
    a = a[a.lote.isin(["campana_htpeq", "campana_vel"])]
    h = pd.read_csv(RES / "ml_holdout.csv", index_col="sistema").holdout
    test = s.index.isin(h.index)
    assert h.index.is_unique and s.index.is_unique and test.sum() == len(h)
    assert set(a.sistema) == set(h.index)
    clase = s.mol_smiles.map(lambda smi: unidad_cerrada(smi)[-1]).to_numpy()
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    x = np.stack([gen.GetCountFingerprintAsNumPy(Chem.MolFromSmiles(sm)) for sm in s.mol_smiles]).astype(float)
    sal = pd.DataFrame({"enlace": clase[test]}, index=s.index[test])
    plan = list(particiones(clase, test))
    n = {k: int(m.sum()) for nombre, k, m, _ in plan if nombre == "fuera"}
    y_ext = np.log(s["D_extremos"].to_numpy())
    plan_etq = list(particiones_etiqueta(clase, test, y_ext))
    rango = {}
    for tipo in TIPOS:
        fuera = (~test) & (clase != tipo)
        a_tipo = y_ext[test & (clase == tipo)]
        rango[tipo] = {
            "mediana_D_completo": float(np.exp(np.median(y_ext[~test]))),
            "mediana_D_fuera": float(np.exp(np.median(y_ext[fuera]))),
            "mediana_D_prueba": float(np.exp(np.median(a_tipo))),
            "frac_prueba_sobre_p90_fuera": float(np.mean(a_tipo > np.quantile(y_ext[fuera], .9))),
            "frac_prueba_sobre_p90_completo": float(np.mean(a_tipo > np.quantile(y_ext[~test], .9))),
        }
    for medida in ("extremos", "medio"):
        y = np.log(s["D_" + medida].to_numpy())
        q = a.pivot(index="sistema", columns="modo", values=medida).loc[sal.index]
        sal[medida + "_md"] = q.htpmd_original
        sal[medida + "_ref"] = (q.htpeq_c1 + q.htpeq_c2) / 2
        np.testing.assert_allclose(y[test], q.htpmd_original, atol=1e-8)
        for modelo in MODELOS:
            pref = medida + "_" + modelo + "_"
            print("Ajustando", pref, flush=True)
            sal[pref + "base"] = ajustar(x, y, ~test, test, modelo)
            if pref == "extremos_rf_":
                np.testing.assert_allclose(sal[pref + "base"], h.loc[sal.index], atol=1e-12, rtol=0)
            planes = plan + plan_etq if medida == "extremos" else plan
            for nombre, tipo, tr, te in planes:
                if medida == "medio" and nombre != "fuera":
                    continue
                assert not (tr & test).any() and tr.sum() == n[tipo]
                sal.loc[s.index[te], pref + nombre] = ajustar(x, y, tr, te, modelo)
            if pref == "extremos_rf_":
                for i, semilla in enumerate(SEMILLAS_RF[1:], start=2):
                    for nombre, tipo, tr, te in plan:
                        if nombre == "fuera":
                            sal.loc[s.index[te], pref + f"fuera_s{i}"] = ajustar(x, y, tr, te, modelo, semilla)
    assert np.isfinite(sal.drop(columns="enlace")).all().all()
    return sal.sort_index(), {"base": int((~test).sum()), **n, "rango": rango}


def medidas(x, ref):
    """Último eje de cada matriz = sistemas."""
    a = x - x.mean(axis=-1, keepdims=True)
    b = ref - ref.mean(axis=-1, keepdims=True)
    r = (a*b).sum(axis=-1) / np.sqrt((a*a).sum(axis=-1) * (b*b).sum(axis=-1))
    return np.stack((r, np.abs(x - ref).mean(axis=-1)))


def spearman(x, ref):
    """Recalcular los rangos medios en cada remuestra, incluidas las repeticiones."""
    return medidas(rankdata(x, axis=-1), rankdata(ref, axis=-1))[0]


def resumen(v):
    return {k: {"valor": float(f[0]), "ic": ic(f[1:])} for k, f in zip(("r", "mae"), v)}


def r_dentro(x, ref, cls):
    """Correlación agrupada dentro de clase: se restan a predicción y referencia sus medias por clase."""
    xc, rc = x.astype(float).copy(), ref.astype(float).copy()
    for tipo in TIPOS:
        m = cls == tipo
        k = m.sum(axis=-1, keepdims=True)
        xc -= m * (np.where(m, x, 0).sum(axis=-1, keepdims=True) / k)
        rc -= m * (np.where(m, ref, 0).sum(axis=-1, keepdims=True) / k)
    return (xc*rc).sum(axis=-1) / np.sqrt((xc*xc).sum(axis=-1) * (rc*rc).sum(axis=-1))


def un_valor(v):
    return {"valor": float(v[0]), "ic": ic(v[1:])}


def calibrar(sal):
    """Calibrar A sin usar ninguno de los sistemas de prueba, por mínimos cuadrados."""
    t = pd.read_csv(RES / "tabla_por_trayectoria.csv")
    orig = originales_cribado(t).set_index("sistema")
    otra = t[t.ns.eq(5) & t.carpeta.str.contains("new_config", na=False)].set_index("sistema")
    pares = orig.index.intersection(otra.index)
    assert otra.index.is_unique and not len(pares.intersection(sal.index))
    smi = pd.read_csv(RES / "estructuras.csv").drop_duplicates("sistema").set_index("sistema").mol_smiles
    clase_par = smi.loc[pares].map(lambda v: unidad_cerrada(v)[-1])
    ajuste = {"n": len(pares), "n_por_enlace": {k: int((clase_par == k).sum()) for k in TIPOS}}
    for k in ("extremos", "medio"):
        x = np.log(orig.loc[pares, "D_" + k])
        y = np.log(otra.loc[pares, "D_" + k])
        a, b = np.polyfit(x, y, 1)
        ajuste[k] = {"pendiente": float(a), "intercepto": float(b)}
        sal[k + "_cal"] = a * sal[k + "_md"] + b
        # Calibración sin los pares históricos de la clase de prueba.
        sal[k + "_calsin"] = np.nan
        ajuste[k]["sin_clase"] = {}
        for tipo in TIPOS:
            m = (clase_par != tipo).to_numpy()
            a2, b2 = np.polyfit(x[m], y[m], 1)
            ajuste[k]["sin_clase"][tipo] = {"pendiente": float(a2), "intercepto": float(b2)}
            fila = sal.enlace == tipo
            sal.loc[fila, k + "_calsin"] = a2 * sal.loc[fila, k + "_md"] + b2
    return ajuste


def evaluar(sal):
    # La fila cero contiene el estimador original. Las demás son remuestras pareadas.
    n = len(sal)
    ix = np.vstack([np.arange(n), np.random.default_rng(SEMILLA_BOOT).integers(n, size=(N_BOOT, n))])
    out = {}
    for medida in ("extremos", "medio"):
        ref = sal[medida + "_ref"].to_numpy()
        def metricas(col):
            return medidas(sal[medida + "_" + col].to_numpy()[ix], ref[ix])
        md = metricas("md")
        cal = metricas("cal")
        calsin = metricas("calsin")
        out[medida] = {"md": resumen(md), "cal": resumen(cal), "calsin": resumen(calsin)}
        out[medida]["mae_calsin_menos_cal"] = un_valor(calsin[1] - cal[1])
        cls_ix = sal.enlace.to_numpy()[ix]
        def dentro(col):
            return r_dentro(sal[medida + "_" + col].to_numpy()[ix], ref[ix], cls_ix)
        md_d = dentro("md")
        out[medida]["md"]["r_dentro"] = un_valor(md_d)
        for modelo in MODELOS:
            res = {}
            pred = {k: metricas(modelo + "_" + k) for k in ("base", "fuera")}
            dent = {k: dentro(modelo + "_" + k) for k in ("base", "fuera")}
            if medida == "extremos":
                for grupo, nombre in (("control", "control"), ("etiqueta", "etiqueta")):
                    cols = [f"{modelo}_{nombre}{j+1}" for j in range(N_CONTROLES)]
                    controles = np.stack([metricas(c) for c in cols])
                    pred[grupo] = controles.mean(axis=0)
                    dent[grupo] = np.mean([dentro(c) for c in cols], axis=0)
                    res["por_" + grupo] = controles[:, :, 0].tolist()
                    res["fuera_menos_" + grupo] = resumen(pred["fuera"] - pred[grupo])
                    res["fuera_menos_" + grupo]["r_dentro"] = un_valor(dent["fuera"] - dent[grupo])
            for k, v in pred.items():
                res[k] = resumen(v)
                res[k]["r_dentro"] = un_valor(dent[k])
                res[k + "_menos_md"] = resumen(v - md)
                res[k + "_menos_md"]["r_dentro"] = un_valor(dent[k] - md_d)
                res[k + "_menos_cal"] = resumen(v - cal)
                res[k + "_menos_calsin"] = resumen(v - calsin)
            res["fuera_menos_base"] = resumen(pred["fuera"] - pred["base"])
            if medida == "extremos" and modelo == "rf":
                semillas = [metricas("rf_fuera")] + [metricas(f"rf_fuera_s{i}") for i in range(2, len(SEMILLAS_RF)+1)]
                res["fuera_semillas"] = {"r": [float(v[0, 0]) for v in semillas],
                                         "r_menos_md": [float(v[0, 0] - md[0, 0]) for v in semillas],
                                         "mae": [float(v[1, 0]) for v in semillas]}
            out[medida][modelo] = res
    out["por_enlace"] = {}
    rng = np.random.default_rng(SEMILLA_BOOT + 1)
    for tipo, g in sal.groupby("enlace"):
        ref = g.extremos_ref.to_numpy()
        out["por_enlace"][tipo] = {"n": len(g)}
        for col in ("md", "rf_base", "rf_fuera", "ridge_base", "ridge_fuera", "knn_base", "knn_fuera"):
            out["por_enlace"][tipo][col] = medidas(g["extremos_" + col].to_numpy(), ref).tolist()
        for grupo in ("control", "etiqueta"):
            modelos = [g[f"extremos_rf_{grupo}{i+1}"].to_numpy() for i in range(N_CONTROLES)]
            out["por_enlace"][tipo]["rf_" + grupo] = np.mean([medidas(x, ref) for x in modelos], axis=0).tolist()
        # Bootstrap estratificado: remuestras de los sistemas de esa clase.
        jx = np.vstack([np.arange(len(g)), rng.integers(len(g), size=(N_BOOT, len(g)))])
        def r_cls(col):
            return medidas(g["extremos_" + col].to_numpy()[jx], ref[jx])[0]
        fuera = r_cls("rf_fuera")
        for grupo in ("control", "etiqueta"):
            otro = np.mean([r_cls(f"rf_{grupo}{i+1}") for i in range(N_CONTROLES)], axis=0)
            out["por_enlace"][tipo]["rf_fuera_menos_" + grupo] = un_valor(fuera - otro)
        # Remuestreo pareado de rangos, con la semilla común para cada contraste.
        ix_s = np.vstack([np.arange(len(g)), np.random.default_rng(SEMILLA_BOOT).integers(
            len(g), size=(N_BOOT, len(g)))])
        def rho(col):
            return spearman(g["extremos_rf_" + col].to_numpy()[ix_s], ref[ix_s])
        excl = rho("fuera")
        rank = {"fuera": un_valor(excl)}
        for grupo in ("control", "etiqueta"):
            media = np.mean([rho(f"{grupo}{j+1}") for j in range(N_CONTROLES)], axis=0)
            rank[grupo] = un_valor(media)
            rank["fuera_menos_" + grupo] = un_valor(excl - media)
        out["por_enlace"][tipo]["spearman"] = rank
        # Desplazamiento medio de nivel (predicción menos referencia) en ln D.
        nivel = {c: float((g["extremos_" + c] - g.extremos_ref).mean())
                 for c in ("md", "cal", "calsin", "rf_base", "rf_fuera")}
        for grupo in ("control", "etiqueta"):
            nivel["rf_" + grupo] = float(np.mean([(g[f"extremos_rf_{grupo}{i+1}"] - g.extremos_ref).mean()
                                                  for i in range(N_CONTROLES)]))
        out["por_enlace"][tipo]["nivel"] = nivel
    return out


def guardar(tabla, tamanos):
    ajuste = calibrar(tabla)
    tabla.to_csv(RES / "transferencia_predicciones.csv")
    rango = tamanos.pop("rango")
    resultados = dict(n_train=tamanos, rango=rango, calibracion=ajuste, **evaluar(tabla))
    (RES / "transferencia.json").write_text(json.dumps(resultados, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    guardar(*predicciones())
