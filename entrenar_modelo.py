"""
Entrena Ridge y Random Forest (experimentos E1, E2 y E3), elige el mejor y guarda:
    modelo_rendimiento.joblib   -> modelo listo para usar
    modelo_meta.json            -> datos que necesita la interfaz

Uso:   python entrenar_modelo.py ruta_del_dataset.csv
"""
import json
import sys
import warnings
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ----------------------------- Parámetros -----------------------------
RUTA_CSV = sys.argv[1] if len(sys.argv) > 1 else "Cultivos_zac.csv"
CULTIVO_OBJETIVO = "Frijol"        # nombre EXACTO como aparece en la columna CULTIVO
ANIO_FIN_ENTRENAMIENTO = 2015
ANIO_INI_PRUEBA = 2016
ANIO_FIN_PRUEBA = 2024
MIN_FREQ_CAT = 10
N_SPLITS_CV = 4
SEED = 42

RUTA_MODELO = "modelo_rendimiento.joblib"
RUTA_META = "modelo_meta.json"
OBJETIVO = "RENDIMIENTO"
CAT = ["MODALIDAD", "VARIEDAD", "CICLO"]

EXPERIMENTOS = {
    "E1": {"desc": "MODALIDAD, VARIEDAD, CICLO y SUPERFICIE_SEMBRADA (log)", "num": ["SUP_LOG"]},
    "E2": {"desc": "E1 + clima", "num": ["SUP_LOG", "temp_media", "precip_total"]},
    "E3": {"desc": "E2 + AÑO + precio del año anterior",
           "num": ["SUP_LOG", "temp_media", "precip_total", "AÑO", "PRECIO_ANT_LOG"]},
}


# ----------------------------- Datos -----------------------------
def cargar_datos():
    try:
        df = pd.read_csv(RUTA_CSV)
    except UnicodeDecodeError:
        df = pd.read_csv(RUTA_CSV, encoding="latin-1")
    df.columns = df.columns.str.strip()

    df_c = df[df["CULTIVO"] == CULTIVO_OBJETIVO].copy()
    if df_c.empty:
        parecidos = [c for c in df["CULTIVO"].unique() if CULTIVO_OBJETIVO.split()[0].lower() in str(c).lower()]
        raise SystemExit(f"No hay registros de '{CULTIVO_OBJETIVO}'. Nombres parecidos: {parecidos}")
    if df_c["UNIDAD_MEDIDA"].nunique() > 1:
        raise SystemExit(f"El cultivo tiene varias unidades de medida: {df_c['UNIDAD_MEDIDA'].unique().tolist()}")

    usadas = [OBJETIVO, "SUPERFICIE_SEMBRADA", "temp_media", "precip_total", "PRECIO_MEDIO_RURAL", "AÑO"]
    for c in usadas:
        df_c[c] = pd.to_numeric(df_c[c], errors="coerce")
    df_c = df_c.dropna(subset=usadas + CAT).drop_duplicates().copy()
    df_c["AÑO"] = df_c["AÑO"].astype(int)

    # Variables derivadas
    df_c["SUP_LOG"] = np.log1p(df_c["SUPERFICIE_SEMBRADA"])
    precio_anual = df_c[df_c["PRECIO_MEDIO_RURAL"] > 0].groupby("AÑO")["PRECIO_MEDIO_RURAL"].mean()
    precio_anual = precio_anual.reindex(range(df_c["AÑO"].min(), df_c["AÑO"].max() + 1)).interpolate()
    precio_ant = precio_anual.shift(1).bfill()
    df_c["PRECIO_ANT"] = df_c["AÑO"].map(precio_ant)
    df_c["PRECIO_ANT_LOG"] = np.log(df_c["PRECIO_ANT"])
    return df_c, precio_anual


# ----------------------------- Modelos -----------------------------
def preprocesador(num, escalar):
    return ColumnTransformer([
        ("num", StandardScaler() if escalar else "passthrough", num),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=MIN_FREQ_CAT,
                              sparse_output=False), CAT)])


MODELOS = {
    "Ridge": {
        "pipe": lambda num: Pipeline([("prep", preprocesador(num, True)), ("modelo", Ridge(random_state=SEED))]),
        "grid": {"modelo__alpha": [0.01, 0.1, 1, 10, 100, 1000]}},
    "Random Forest": {
        "pipe": lambda num: Pipeline([("prep", preprocesador(num, False)),
                                      ("modelo", RandomForestRegressor(random_state=SEED, n_jobs=1))]),
        "grid": {"modelo__n_estimators": [200, 500], "modelo__max_depth": [None, 5, 10],
                 "modelo__min_samples_leaf": [1, 3, 5], "modelo__max_features": [1.0, "sqrt"]}},
}


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def cv_por_anios(anios, n_splits):
    """Validación en el tiempo: bloques de años consecutivos, solo dentro del entrenamiento."""
    bloques = np.array_split(np.sort(np.unique(anios)), n_splits + 1)
    return [(np.where(np.isin(anios, np.concatenate(bloques[:k])))[0], np.where(np.isin(anios, bloques[k]))[0])
            for k in range(1, n_splits + 1)]


def main():
    print("scikit-learn", sklearn.__version__)
    df_c, precio_anual = cargar_datos()
    tr = df_c[df_c["AÑO"] <= ANIO_FIN_ENTRENAMIENTO].sort_values("AÑO").reset_index(drop=True)
    te = df_c[df_c["AÑO"].between(ANIO_INI_PRUEBA, ANIO_FIN_PRUEBA)].sort_values("AÑO").reset_index(drop=True)
    print(f"{CULTIVO_OBJETIVO}: entrenamiento {tr['AÑO'].min()}-{tr['AÑO'].max()} ({len(tr)} registros), "
          f"prueba {te['AÑO'].min()}-{te['AÑO'].max()} ({len(te)} registros)")

    folds = cv_por_anios(tr["AÑO"].values, N_SPLITS_CV)
    filas, ajustados = [], {}
    for alg in MODELOS:
        for id_exp, cfg in EXPERIMENTOS.items():
            cols = cfg["num"] + CAT
            t0 = perf_counter()
            gs = GridSearchCV(MODELOS[alg]["pipe"](cfg["num"]), MODELOS[alg]["grid"], cv=folds,
                              scoring="neg_root_mean_squared_error", n_jobs=-1, refit=False)
            gs.fit(tr[cols], tr[OBJETIVO])
            i = int(np.argmin(gs.cv_results_["rank_test_score"]))
            modelo = clone(MODELOS[alg]["pipe"](cfg["num"])).set_params(**gs.cv_results_["params"][i])
            modelo.fit(tr[cols], tr[OBJETIVO])
            ajustados[(alg, id_exp)] = modelo
            filas.append({"Algoritmo": alg, "ID": id_exp, "RMSE_cv": -gs.cv_results_["mean_test_score"][i],
                          "RMSE_prueba": rmse(te[OBJETIVO], modelo.predict(te[cols]))})
            print(f"  {alg} {id_exp}: RMSE validación {filas[-1]['RMSE_cv']:.3f} | "
                  f"RMSE prueba {filas[-1]['RMSE_prueba']:.3f} ({perf_counter() - t0:.0f} s)")

    res = pd.DataFrame(filas)
    # Mejor experimento de cada algoritmo (por validación) y mejor algoritmo (por prueba)
    mejores = res.sort_values("RMSE_cv").groupby("Algoritmo").head(1).set_index("Algoritmo")
    alg_final = mejores["RMSE_prueba"].idxmin()
    id_exp = mejores.loc[alg_final, "ID"]
    cols = EXPERIMENTOS[id_exp]["num"] + CAT
    print(f"\nModelo elegido: {alg_final} con {id_exp} (RMSE prueba {mejores.loc[alg_final, 'RMSE_prueba']:.3f})")

    # Reentrenamiento con todos los años hasta el fin del periodo de prueba (mismos hiperparámetros)
    datos = df_c[df_c["AÑO"] <= ANIO_FIN_PRUEBA].copy()
    modelo_final = clone(ajustados[(alg_final, id_exp)]).fit(datos[cols], datos[OBJETIVO])

    crudas = {"SUP_LOG": "SUPERFICIE_SEMBRADA", "temp_media": "temp_media", "precip_total": "precip_total",
              "AÑO": "AÑO", "PRECIO_ANT_LOG": "PRECIO_ANT"}

    def valor_defecto(c):
        if c in CAT:
            return str(datos[c].mode()[0])
        if c == "AÑO":
            return int(datos["AÑO"].max()) + 1
        if c == "PRECIO_ANT_LOG":
            return round(float(precio_anual.loc[int(datos["AÑO"].max())]))
        return round(float(datos[crudas[c]].median()), 1)

    meta = {
        "cultivo": CULTIVO_OBJETIVO, "algoritmo": alg_final, "experimento": id_exp, "columnas": cols,
        "categorias": {c: sorted(datos[c].astype(str).unique().tolist()) for c in CAT},
        "defaults": {c: valor_defecto(c) for c in cols},
        "rangos": {c: [float(datos[crudas[c]].min()), float(datos[crudas[c]].max())]
                   for c in cols if c not in CAT},
        "anios_entrenamiento": f"{datos['AÑO'].min()}-{datos['AÑO'].max()}",
        "rmse_prueba": float(mejores.loc[alg_final, "RMSE_prueba"]),
        "sklearn": sklearn.__version__,
    }
    joblib.dump(modelo_final, RUTA_MODELO)
    with open(RUTA_META, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"Guardados: {RUTA_MODELO} y {RUTA_META}")


if __name__ == "__main__":
    main()
