"""Prueba exploratoria en los mismos polímeros con y sin su tipo de enlace en entrenamiento.

Ejecutar tras ml_replicas_propias.py. Los controles de tamaño comparten sus filas
entre modelos. El bootstrap conserva juntos referencia, simulación y predicciones.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from comun import SEMILLA_BOOT, N_BOOT, ic, originales_cribado
from enlaces import unidad_cerrada

TIPOS = ("carbonato", "uretano", "urea")
N_CONTROLES, SEMILLA = 5, 20261221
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


def ajustar(x, y, tr, te, metodo):
    if np.any(tr & te):
        raise ValueError("Solapamiento entre ajuste y evaluación")
    if metodo == "rf":
        m = RandomForestRegressor(n_estimators=400, max_features=.3, min_samples_leaf=2,
                                  n_jobs=-1, random_state=20261019)
    elif metodo == "ridge":
        m = Ridge(alpha=1., solver="cholesky")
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
    for medida in ("extremos", "medio"):
        y = np.log(s["D_" + medida].to_numpy())
        q = a.pivot(index="sistema", columns="modo", values=medida).loc[sal.index]
        sal[medida + "_md"] = q.htpmd_original
        sal[medida + "_ref"] = (q.htpeq_c1 + q.htpeq_c2) / 2
        np.testing.assert_allclose(y[test], q.htpmd_original, atol=1e-8)
        for modelo in ("rf", "ridge"):
            pref = medida + "_" + modelo + "_"
            print("Ajustando", pref, flush=True)
            sal[pref + "base"] = ajustar(x, y, ~test, test, modelo)
            if pref == "extremos_rf_":
                np.testing.assert_allclose(sal[pref + "base"], h.loc[sal.index], atol=1e-12, rtol=0)
            for nombre, tipo, tr, te in plan:
                if medida == "medio" and nombre != "fuera":
                    continue
                assert not (tr & test).any() and tr.sum() == n[tipo]
                sal.loc[s.index[te], pref + nombre] = ajustar(x, y, tr, te, modelo)
    assert np.isfinite(sal.drop(columns="enlace")).all().all()
    return sal.sort_index(), {"base": int((~test).sum()), **n}


def medidas(x, ref):
    """Último eje de cada matriz = sistemas."""
    a = x - x.mean(axis=-1, keepdims=True)
    b = ref - ref.mean(axis=-1, keepdims=True)
    r = (a*b).sum(axis=-1) / np.sqrt((a*a).sum(axis=-1) * (b*b).sum(axis=-1))
    return np.stack((r, np.abs(x - ref).mean(axis=-1)))


def resumen(v):
    return {k: {"valor": float(f[0]), "ic": ic(f[1:])} for k, f in zip(("r", "mae"), v)}


def calibrar(sal):
    """Calibrar A sin usar ninguno de los sistemas de prueba, por mínimos cuadrados."""
    t = pd.read_csv(RES / "tabla_por_trayectoria.csv")
    orig = originales_cribado(t).set_index("sistema")
    otra = t[t.ns.eq(5) & t.carpeta.str.contains("new_config", na=False)].set_index("sistema")
    pares = orig.index.intersection(otra.index)
    assert otra.index.is_unique and not len(pares.intersection(sal.index))
    ajuste = {"n": len(pares)}
    for k in ("extremos", "medio"):
        x = np.log(orig.loc[pares, "D_" + k])
        y = np.log(otra.loc[pares, "D_" + k])
        a, b = np.polyfit(x, y, 1)
        ajuste[k] = {"pendiente": float(a), "intercepto": float(b)}
        sal[k + "_cal"] = a * sal[k + "_md"] + b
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
        out[medida] = {"md": resumen(md), "cal": resumen(cal)}
        for modelo in ("rf", "ridge"):
            res = {}
            pred = {k: metricas(modelo + "_" + k) for k in ("base", "fuera")}
            if medida == "extremos":
                controles = np.stack([metricas(f"{modelo}_control{j+1}") for j in range(N_CONTROLES)])
                pred["control"] = controles.mean(axis=0)
                res["por_control"] = controles[:, :, 0].tolist()
                res["fuera_menos_control"] = resumen(pred["fuera"] - pred["control"])
            for k, v in pred.items():
                res[k] = resumen(v)
                res[k + "_menos_md"] = resumen(v - md)
                res[k + "_menos_cal"] = resumen(v - cal)
            res["fuera_menos_base"] = resumen(pred["fuera"] - pred["base"])
            out[medida][modelo] = res
    out["por_enlace"] = {}
    for tipo, g in sal.groupby("enlace"):
        ref = g.extremos_ref.to_numpy()
        out["por_enlace"][tipo] = {"n": len(g)}
        for col in ("md", "rf_base", "rf_fuera", "ridge_base", "ridge_fuera"):
            out["por_enlace"][tipo][col] = medidas(g["extremos_" + col].to_numpy(), ref).tolist()
        modelos = [g[f"extremos_rf_control{i+1}"].to_numpy() for i in range(N_CONTROLES)]
        out["por_enlace"][tipo]["rf_control"] = np.mean([medidas(x, ref) for x in modelos], axis=0).tolist()
    return out


def guardar(tabla, tamanos):
    ajuste = calibrar(tabla)
    tabla.to_csv(RES / "transferencia_predicciones.csv")
    resultados = dict(n_train=tamanos, calibracion=ajuste, **evaluar(tabla))
    (RES / "transferencia.json").write_text(json.dumps(resultados, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    guardar(*predicciones())
