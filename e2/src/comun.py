"""Piezas comunes de los notebooks de extras de E2 (Prophet y modelos fundacionales).

Son las mismas reglas de `e2/notebooks/e2_modelos.ipynb`, copiadas aquí para no repetirlas en cada notebook:
el esquema de evaluación (B.0), el calendario de festivos (B.4) y el modelo global LightGBM (C.1 y C.3).
El notebook principal no usa este fichero; cada notebook de extras comprueba que reproduce sus cifras.
"""
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import SeasonalNaive
from utilsforecast.evaluation import evaluate
from utilsforecast.losses import mae, mase, rmse

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "e1" / "src"))
import serie_diaria as sd  # noqa: E402

H, PASO, N_VENTANAS, ESTACION = 7, 7, 52, 7   # el esquema de E1: 7 días, 52 orígenes semanales
SN = "Seasonal naïve"
CLAVES = ["unique_id", "ds", "cutoff"]
METRICAS = [mae, rmse, partial(mase, seasonality=ESTACION)]

FESTIVOS = pd.to_datetime(list(sd.FESTIVOS))
FESTIVOS_X = ["festivo", "vispera", "postfestivo", "puente", "semana_santa", "navidad"]   # las que usa el ARIMA
VARIABLES_CAL = [*FESTIVOS_X, "festivo_hace_7", "festivo_hace_14"]                        # las que usa el LightGBM

RETARDOS = [7, 14, 21, 28]
PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, random_state=0, deterministic=True, force_col_wise=True, n_jobs=8, verbose=-1)


def excluidos(train: pd.DataFrame) -> pd.DataFrame:
    """Sensor-días que no cuentan al evaluar: los imputados y, en el total, los días de caída general de la red."""
    imputados = train.loc[train["imputado"], ["unique_id", "ds"]]
    dias_caida = train.loc[train["caida_general"], "ds"].drop_duplicates()
    return pd.concat([imputados, pd.DataFrame({"unique_id": "TOTAL", "ds": dias_caida})], ignore_index=True)


def evaluar(pred: pd.DataFrame, historico: pd.DataFrame, modelos: list, excluir: pd.DataFrame | None) -> pd.DataFrame:
    """MAE, RMSE y MASE de cada modelo, por serie y origen.

    El MASE de cada origen se escala solo con el histórico anterior a ese origen. Los sensor-días de `excluir` no cuentan.
    """
    if excluir is not None:
        pred = pred.merge(excluir, on=["unique_id", "ds"], how="left", indicator=True)
        pred = pred[pred["_merge"] == "left_only"].drop(columns="_merge")
    partes = [evaluate(g[["unique_id", "ds", "y", *modelos]], metrics=METRICAS, models=modelos,
                       train_df=historico[historico["ds"] <= origen]).assign(origen=origen)
              for origen, g in pred.groupby("cutoff")]
    return pd.concat(partes, ignore_index=True)


def con_festivo(origen: pd.Timestamp) -> bool:
    """¿Hay un festivo en la semana que se predice o en la anterior?"""
    return any((origen - pd.Timedelta(days=H) < f) and (f <= origen + pd.Timedelta(days=H)) for f in FESTIVOS)


def por_serie(ev: pd.DataFrame, modelos: list, metrica: str = "mase") -> pd.DataFrame:
    """Media de los 52 orígenes para cada serie."""
    return ev[ev["metric"] == metrica].groupby("unique_id")[modelos].mean()


def por_semana(ev: pd.DataFrame, modelos: list, metrica: str = "mase") -> pd.DataFrame:
    """Media por tipo de semana: con festivo (en la semana predicha o en la anterior) y sin festivo."""
    e = ev[ev["metric"] == metrica]
    tipo = np.where(e["origen"].map(con_festivo), "con festivo", "sin festivo")
    return e.groupby(tipo)[modelos].mean().loc[["sin festivo", "con festivo"]]


def calendario(fechas) -> pd.DataFrame:
    """Variables de calendario de cada día. Solo dependen de la fecha y de la lista de festivos: se conocen de antemano."""
    c = pd.DataFrame({"ds": pd.DatetimeIndex(fechas)})
    es_festivo = lambda dias: (c["ds"] + pd.Timedelta(days=dias)).isin(FESTIVOS)   # ¿es festivo el día que cae `dias` después?
    dia_semana = c["ds"].dt.day_of_week
    c["festivo"] = es_festivo(0).astype(int)
    c["vispera"] = (es_festivo(1) & ~es_festivo(0)).astype(int)                      # mañana es festivo
    c["postfestivo"] = (es_festivo(-1) & ~es_festivo(0)).astype(int)                 # ayer fue festivo
    c["puente"] = ((((dia_semana == 0) & es_festivo(1)) | ((dia_semana == 4) & es_festivo(-1))) & ~es_festivo(0)).astype(int)
    c["festivo_hace_7"] = es_festivo(-7).astype(int)                                 # el dato de hace una semana es de un festivo
    c["festivo_hace_14"] = es_festivo(-14).astype(int)
    # Semana Santa: del viernes anterior al lunes siguiente al Viernes Santo
    viernes_santo = [pd.Timestamp(f) for f, nombre in sd.FESTIVOS.items() if nombre == "Viernes Santo"]
    c["semana_santa"] = np.any([c["ds"].between(v - pd.Timedelta(days=7), v + pd.Timedelta(days=3)) for v in viernes_santo], axis=0).astype(int)
    mes_dia = c["ds"].dt.month * 100 + c["ds"].dt.day
    c["navidad"] = ((mes_dia >= 1222) | (mes_dia <= 107)).astype(int)                # del 22 de diciembre al 7 de enero
    return c


def rodante_liston(train_y: pd.DataFrame) -> pd.DataFrame:
    """Ventana rodante del seasonal naïve: el listón de E1."""
    sf = StatsForecast(models=[SeasonalNaive(season_length=ESTACION, alias=SN)], freq="D")
    return sf.cross_validation(df=train_y, h=H, step_size=PASO, n_windows=N_VENTANAS)[[*CLAVES, "y", SN]]


def datos_lightgbm(train: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """Tabla de entrada del modelo global: la serie, el calendario y peso cero en los días imputados."""
    assert set(cal.columns) == {"ds", *VARIABLES_CAL}   # mismas columnas y mismo orden que en e2_modelos.ipynb
    return (train[["unique_id", "ds", "y", "imputado"]].merge(cal, on="ds")
            .assign(peso=lambda d: (~d["imputado"]).astype(float)).drop(columns="imputado")
            .sort_values(["unique_id", "ds"], ignore_index=True))


def modelo_global():
    """El LightGBM recomendado en E2: retardos de 7 a 28 días, medias móviles desplazadas, calendario y escalado por serie."""
    # LightGBM se carga aquí y no al principio: en macOS no puede compartir proceso con PyTorch (dos copias de OpenMP).
    import lightgbm as lgb
    from mlforecast import MLForecast
    from mlforecast.lag_transforms import RollingMean
    from mlforecast.target_transforms import LocalStandardScaler

    return MLForecast(models={"LightGBM": lgb.LGBMRegressor(**PARAMS)}, freq="D", lags=RETARDOS,
                      lag_transforms={7: [RollingMean(7), RollingMean(28)]}, date_features=["dayofweek", "month"],
                      target_transforms=[LocalStandardScaler()])


def rodante_lightgbm(datos: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Ventana rodante del LightGBM con el esquema común. Devuelve las predicciones y los segundos de reloj."""
    t0 = time.perf_counter()
    pred = modelo_global().cross_validation(datos, n_windows=N_VENTANAS, h=H, step_size=PASO, static_features=[], weight_col="peso")
    return pred[[*CLAVES, "LightGBM"]], time.perf_counter() - t0


def semana_lightgbm(datos: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """Ajusta el LightGBM con todo `datos` y predice los 7 días siguientes (la semana de prueba de D.6)."""
    final = modelo_global().fit(datos, static_features=[], weight_col="peso")
    futuro = final.make_future_dataframe(H).merge(cal[["ds", *VARIABLES_CAL]], on="ds")
    return final.predict(H, X_df=futuro)


def en_proceso_aparte(funcion, *args):
    """Ejecuta `funcion(*args)` en un proceso nuevo. Para usar el LightGBM desde un notebook que ha cargado PyTorch."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ejecutor:
        return ejecutor.submit(funcion, *args).result()
