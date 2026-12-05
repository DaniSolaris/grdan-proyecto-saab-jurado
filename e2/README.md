# E2 · Tráfico de Madrid (hueco 4): modelos, ventana rodante y modelo global

**Integrantes:** Daniel Saab y Carlos Jurado · Análisis Avanzado de Series Temporales · GRDAN 2627

**Encargo.** Prever la intensidad diaria de tráfico a 7 días en 200 puntos urbanos de Madrid para planificar obras. En E1
quedó el listón (*seasonal naïve*); aquí se intenta batir con modelos estadísticos y con un modelo global de aprendizaje
automático, evaluados todos igual.

## Qué hay en esta carpeta

| Fichero | Qué hace |
|---|---|
| `notebooks/e2_modelos.ipynb` | Notebook de la entrega, ejecutado. Bloques A a E del enunciado |
| `notebooks/e2_prophet.ipynb` | Extra, fuera de la rúbrica: Prophet con el mismo esquema de evaluación |
| `notebooks/e2_fundacionales.ipynb` | Extra, fuera de la rúbrica: Chronos-2 y TimesFM con el mismo esquema de evaluación |
| `src/comun.py` | Reglas de evaluación, calendario y LightGBM de `e2_modelos.ipynb`, para los notebooks de extras |

El notebook reutiliza `e1/src/serie_diaria.py` para construir la serie diaria. Los datos no se versionan.

| Bloque | Contenido |
|---|---|
| **A** | Listón de E1 y las cuatro correcciones al comentario de E1 |
| **B** | ETS, ARIMA y MSTL con StatsForecast: especificación, festivos como variable externa y residuos |
| **C** | LightGBM global con MLForecast: variables, transformación del objetivo y comprobaciones de fuga |
| **D** | Comparación de todos los modelos con el mismo esquema, tiempos y semana de prueba |
| **E** | Recomendación, límites y plan para el informe final |

## Cómo reproducirlo

```bash
uv sync                                    # instala el entorno (incluye mlforecast y lightgbm)
uv run python e1/src/descarga_bruto.py     # solo si no se hizo en E1: descarga los 24 meses
```

Después se ejecuta `e1/notebooks/01_eda_calidad_y_seleccion.ipynb` (genera la lista de los 200 sensores) y, a continuación,
`e2/notebooks/e2_modelos.ipynb`.

- **En macOS**, LightGBM necesita la librería OpenMP: `brew install libomp`. En Windows y Linux no hace falta nada más.
- **Tiempo:** el notebook completo tarda unos 25 minutos en un portátil de 12 núcleos. Casi todo es la ventana rodante de los
  modelos locales en los 200 sensores.

## Esquema de evaluación

Igual que en E1 para todos los modelos: horizonte de 7 días, 52 orígenes semanales (25-oct-2025 a 17-oct-2026), paso de 7 días y
MAE, RMSE y MASE. El MASE de cada origen se escala con el histórico anterior a ese origen. Los días imputados no cuentan al
evaluar. La semana de prueba (25–31 de octubre de 2026) se mira una sola vez, al final.

## Resultados principales

| Modelo | Tipo | MASE medio (200 sensores) | MASE mediano | MASE en semanas con festivo |
|---|---|---|---|---|
| Seasonal naïve (listón de E1) | baseline | 1,02 | 0,97 | 1,61 |
| ETS | local | 0,96 | 0,93 | 1,51 |
| MSTL | local | 1,00 | 0,97 | 1,53 |
| ARIMA + festivos | local | 0,76 | 0,69 | 0,81 |
| LightGBM sin festivos | global | 0,93 | 0,80 | 1,22 |
| **LightGBM con festivos** | **global** | **0,70** | **0,58** | **0,71** |

- **Recomendación:** el modelo global (LightGBM con retardos de 7 a 28 días, calendario y festivos). Es el que menos se equivoca,
  predice una semana con festivo igual de bien que una normal y es de los más rápidos.
- **Lo que más mejora la previsión es el calendario de festivos**, más que el tipo de modelo: el mejor modelo local, que también
  lo usa, queda cerca.
- **En el total de la ciudad**, sumar las 200 predicciones del modelo global deja el error diario en el 2,9 % del nivel medio,
  frente al 6,9 % del listón.

## Decisiones

| Decisión | Por qué |
|---|---|
| `season_length = 7` en los modelos locales | El ciclo semanal domina y hay menos de dos ciclos anuales |
| Los días imputados no se evalúan ni se usan como objetivo | Copian la semana anterior y favorecerían al listón |
| ARIMA automático solo en la muestra de 10 sensores | Reajustarlo en los 200 llevaría del orden de una hora o más |
| ARIMA + festivos con órdenes fijos | Los elige `AutoARIMA` una vez, con el histórico del primer origen; los coeficientes se reestiman en cada origen |
| Retardos de 7 días o más en el modelo global | Con horizonte 7 son datos reales: el modelo nunca usa sus propias predicciones |
| Escalado por serie del objetivo | Los sensores van de 20 a 1.500 veh/h |
| Solo variables conocidas de antemano | Calendario y festivos; sin meteorología, así que no hay oráculo |
| No se modifican los datos del sensor 11018 ni los de enero de 2026 | Se diagnostican en A.3 y se avisa |

## Extra: Prophet

`notebooks/e2_prophet.ipynb` prueba Prophet (un modelo por sensor) con el mismo examen: 52 orígenes, 7 días y sin contar los días
imputados. Recalcula el listón y el LightGBM y comprueba que salen las mismas cifras que en el notebook principal.

```bash
uv sync --extra prophet     # añade Prophet al entorno; el notebook principal no lo necesita
```

Tarda unos 6 minutos en un portátil de 12 núcleos.

| Modelo | MASE medio (200 sensores) | MASE mediano | MASE del total |
|---|---|---|---|
| Seasonal naïve (listón) | 1,02 | 0,97 | 0,96 |
| Prophet como viene | 1,45 | 1,23 | 1,39 |
| Prophet + ciclo anual + festivos | 0,89 | 0,61 | 0,50 |
| ARIMA + festivos | 0,76 | 0,69 | 0,60 |
| LightGBM con festivos | 0,70 | 0,58 | 0,40 |

- **No cambia la recomendación.** Prophet no mejora al ARIMA con festivos ni alcanza al LightGBM en los 200 sensores.
- **Necesita el ciclo anual y los festivos.** Como viene, es peor que el listón.
- **Va bien en series regulares** (segundo mejor en el total de la ciudad) **y mal en las irregulares** (peor que el listón en los
  77 sensores difíciles).
- Estima el mismo efecto de un festivo que el ARIMA: en torno al 40 % menos de tráfico.

## Extra: modelos fundacionales (Chronos y TimesFM)

`notebooks/e2_fundacionales.ipynb` prueba dos modelos ya entrenados por otros, **sin ajustarlos a nuestros datos**: Chronos-2
(Amazon) y TimesFM 3.0 (Google). Cada uno, sin festivos y con festivos, con el mismo examen. Recalcula el listón y el LightGBM y
comprueba que salen las mismas cifras que en el notebook principal.

```bash
uv sync --extra fundacionales     # añade PyTorch, Chronos y TimesFM; el notebook principal no los necesita
```

- La primera vez se descargan los pesos de Hugging Face (1,7 GB). No se envía ningún dato.
- Tarda unos 13 minutos en un portátil de 12 núcleos con tarjeta gráfica.
- Para tener los dos extras a la vez: `uv sync --extra prophet --extra fundacionales`.

| Modelo | MASE medio (200 sensores) | MASE mediano | MASE en semanas con festivo | MASE del total |
|---|---|---|---|---|
| Seasonal naïve (listón) | 1,02 | 0,97 | 1,61 | 0,96 |
| LightGBM con festivos | 0,70 | 0,58 | 0,71 | 0,40 |
| Chronos-2 sin festivos | 0,71 | 0,67 | 1,02 | 0,59 |
| **Chronos-2 + festivos** | **0,63** | **0,56** | 0,73 | 0,41 |
| TimesFM + festivos | 0,65 | 0,57 | 0,82 | 0,49 |

- **Con festivos, los dos superan al LightGBM en los 200 sensores**, sobre todo en las semanas normales, en los sensores
  difíciles y en los primeros días del horizonte.
- **Sin festivos fallan en las semanas con festivo**, como el resto de modelos: el calendario sigue siendo imprescindible.
- **El LightGBM sigue siendo el mejor en las semanas con festivo** y empata con Chronos-2 en el total de la ciudad.
- **La recomendación entregada en E2 no se modifica.** Chronos-2 con festivos queda como candidato para el informe final, con
  límites: no sabemos con qué datos se entrenó, es una caja negra y depende de unos pesos externos. Los de TimesFM 3.0 son solo
  para uso no comercial.
