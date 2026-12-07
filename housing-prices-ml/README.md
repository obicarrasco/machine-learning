# Predicción de precios de viviendas (Ames Housing Dataset)

## Asignatura e integrantes del equipo

| | |
|---|---|
| **Asignatura** | MLY1101 Machine Learning · DuocUC |
| **Evaluaciones que cubre** | Evaluación 1 (corregida), Evaluación 2 y Evaluación Parcial N°3 |
| **Caso** | Caso B: predicción de precios de viviendas (Housing Prices) |
| **Equipo** | N°7 |
| **Integrantes** | Nicolás Carrasco · Martin Naranjo · Martin Corvalán |
| **Última actualización** | 03-12-2026 |

**Resultado del proyecto en una línea:** el modelo final es una **regresión Ridge** (`alpha` = 30) entrenada sobre `log1p(SalePrice)`, con R² 0,959, RMSE US$ 18.198, MAE US$ 12.590 y MAPE 7,15 % en 586 viviendas no vistas durante el entrenamiento.

> Este informe se centra en el aprendizaje **supervisado** y se complementa con una segmentación **no supervisada** (K-Means, sección [4.5](#45-aprendizaje-no-supervisado-segmentación-del-mercado-con-k-means)). El informe técnico extenso (README de EV1 a EV3) y el notebook documentan además otras partes del proyecto.

---

## Contexto

Una inmobiliaria o portal de tasación necesita estimar de forma automática y objetiva el precio de venta de una vivienda. Este proyecto construye y compara modelos de regresión sobre el *Ames Housing Dataset* (Ames, Iowa, 2006-2010).

### Metodología: CRISP-DM

El trabajo sigue **CRISP-DM** (*Cross-Industry Standard Process for Data Mining*), un proceso iterativo de seis fases que ordena un proyecto de ciencia de datos desde el problema de negocio hasta el uso del modelo. Se eligió porque obliga a definir **antes de modelar** qué significa "éxito" para el negocio, y porque permite volver a fases anteriores cuando los resultados lo exigen.

| Fase CRISP-DM | Qué se hizo | Dónde está en este informe |
|---|---|---|
| 1. Comprensión del negocio | Problema de tasación, objetivos, métricas y umbrales | [1](#1-comprensión-del-negocio) |
| 2. Comprensión de los datos | Fuente, EDA, calidad de los datos | [2](#2-comprensión-de-los-datos) |
| 3. Preparación de los datos | Limpieza, transformación, pipeline | [3](#3-preparación-de-los-datos) |
| 4. Modelado | Modelos supervisados, hiperparámetros, ensambles y segmentación con K-Means | [4](#4-modelado) |
| 5. Evaluación | Métricas, generalización, selección, sesgos y ética | [5](#5-evaluación) |
| 6. Despliegue | Pipeline guardado y recomendaciones de uso | [Conclusiones](#conclusiones-y-recomendaciones-para-el-negocio) |

**Naturaleza iterativa, un ejemplo real:** al explorar los datos se detectó que `Garage Yr Blt` usa el valor `0` para las viviendas sin garage, que no es un año real y distorsionaba el análisis. Se volvió a la fase de preparación y se documentó la decisión.

---

## Desarrollo

## 1. Comprensión del negocio

### 1.1 Descripción del problema de negocio

Hoy la tasación depende en gran medida del criterio de un agente o tasador, lo que genera:

- **Inconsistencia** entre tasaciones de propiedades similares.
- **Tiempos de respuesta lentos** para dar un precio de referencia a un cliente.
- **Dificultad para justificar** de forma cuantitativa el precio sugerido.

`SalePrice` es una variable numérica continua, por lo que es un problema de **aprendizaje supervisado de regresión**.

### 1.2 Objetivos del proyecto

**Objetivo general:** desarrollar un modelo de regresión capaz de predecir el precio de venta (`SalePrice`) de una vivienda en Ames, Iowa, a partir de sus características estructurales, de calidad y de ubicación.

**Objetivos específicos:**

1. Comprender la estructura, calidad y distribución de los datos (EDA).
2. Identificar las variables con mayor poder explicativo sobre el precio.
3. Preparar y transformar los datos (limpieza, imputación, codificación, escalado).
4. Evaluar sesgos, aspectos éticos y de privacidad.
5. Entrenar, comparar y seleccionar un modelo según métricas y umbrales definidos de antemano.
6. Optimizar hiperparámetros, evaluar técnicas de ensamble y la capacidad de generalización (EP3).
7. Dejar una base reproducible: notebook, datos e informe.

### 1.3 Criterios de éxito

El modelo se considera viable si predice el precio con un error lo bastante bajo y consistente como para servir de **referencia confiable a un tasador**, y si ese error no varía de forma desproporcionada entre segmentos (por ejemplo, entre barrios).

#### Métricas utilizadas (KPIs) y sus umbrales

Estas métricas son los **KPIs** que definen si el modelo resuelve el problema de negocio. Todas las métricas se calculan **en dólares** (las predicciones del logaritmo se devuelven a su escala original con `expm1`) y **solo sobre el conjunto de prueba**.

| Métrica | Qué mide | Por qué se usa | Umbral de aceptación |
|---|---|---|---|
| **R²** | Proporción de la variación del precio que explica el modelo | Ajuste global estandarizado | ≥ 0,80 |
| **RMSE** | Raíz del promedio de los errores al cuadrado | En dólares; penaliza más los errores grandes | ≤ US$ 30.000 |
| **MAE** | Promedio del error absoluto | Es el "error típico" esperado | ≤ US$ 20.000 |
| **MAPE** | Error absoluto como porcentaje del precio | La más intuitiva para el negocio | ≤ 12 % |

Se descartan métricas de clasificación (accuracy, F1, AUC) por no aplicar a regresión. Si ningún modelo alcanzara los umbrales, se volvería a etapas anteriores de CRISP-DM.

**Criterio adicional de selección (EP3):** como todos los modelos buenos superan los umbrales, la elección final entre ellos se decide con cinco criterios: precisión, magnitud de la mejora, consistencia, reproducibilidad y explicabilidad (sección [5.1.3](#513-selección-y-justificación-de-la-solución-óptima)).

---

## 2. Comprensión de los datos

### 2.1 Descripción de las fuentes de datos utilizadas

- **Fuente:** `Ames_Iowa_Housing_Dataset.csv`, dataset público de ventas residenciales en Ames, Iowa (EE. UU.) entre 2006 y 2010, compilado por Dean De Cock (2011).
- **Tamaño:** 2.930 filas × 82 columnas.
- **Variable objetivo:** `SalePrice` (mediana US$ 160.000; rango US$ 12.789 a US$ 755.000).
- **Predictoras:** 79 variables (36 numéricas y 43 categóricas), más los identificadores `Order` y `PID`.
- **Herramientas:** Python 3, pandas, numpy, matplotlib, seaborn, scikit-learn, scipy y Jupyter Notebook; control de versiones con Git/GitHub.
- **Herramientas colaborativas:** *GitHub* como repositorio compartido del equipo (historial de cambios, trabajo en paralelo y revisión del trabajo de los demás integrantes) y *Google Colab* para ejecutar el notebook en la nube, con las librerías ya instaladas y sin depender de la configuración de cada computador.

### 2.2 Análisis exploratorio de los datos (EDA)

**Variable objetivo.** `SalePrice` es asimétrica hacia la derecha: la mitad central de las viviendas está entre US$ 129.500 y US$ 213.500 (percentiles 25 y 75), con casos de lujo hasta US$ 755.000. Por eso se trabaja con su logaritmo.

![Distribución de SalePrice](images/distribucion_saleprice.png)

**Correlaciones con el precio.** Se calcularon Pearson (asociación lineal), Spearman y Kendall (basadas en rangos, útiles con variables ordinales o concentradas en cero):

| Variable | Pearson | Spearman | Kendall |
|---|---|---|---|
| `Overall Qual` (calidad general) | 0,80 | 0,81 | 0,67 |
| `Gr Liv Area` (área habitable) | 0,71 | 0,72 | 0,54 |
| `Garage Cars` (capacidad del garage) | 0,65 | 0,70 | 0,58 |
| `Garage Area` (área del garage) | 0,64 | 0,66 | 0,49 |
| `Total Bsmt SF` (área del sótano) | 0,63 | 0,61 | 0,44 |
| `1st Flr SF` (área del primer piso) | 0,62 | 0,58 | 0,42 |

Algunas relaciones son monótonas pero no lineales y Pearson las subestima: `Year Built` (0,56 → 0,68 en Spearman), `Open Porch SF` (0,31 → 0,48) y `Lot Area` (0,27 → 0,43).

![Pearson vs Spearman vs Kendall](images/correlaciones_pearson_spearman_kendall.png)

**Multicolinealidad entre predictoras.** Hay 17 pares con |ρ| ≥ 0,60, de los cuales 4 superan 0,80 (por ejemplo `Year Built`–`Garage Yr Blt`, 0,90; `Garage Cars`–`Garage Area`, 0,86). Además hay dependencias exactas: `Gr Liv Area` = `1st Flr SF` + `2nd Flr SF` + `Low Qual Fin SF`. Esto vuelve inestables los coeficientes individuales de un modelo lineal, lo que justifica regularizar.

![Mapa de calor de Spearman](images/heatmap_spearman_predictoras.png)

**Variables categóricas.** El precio varía mucho según el barrio (`NridgHt`, `NoRidge` y `StoneBr` concentran las viviendas más caras; `MeadowV` e `IDOTRR`, las más económicas) y crece de forma monótona con `Overall Qual`.

![Precio por barrio y por calidad](images/saleprice_por_categoria.png)

### 2.3 Calidad de los datos

- **Duplicados:** no hay filas duplicadas ni `PID` repetidos.
- **Valores nulos:** hay nulos en 27 variables, pero la mayoría significa **ausencia física del atributo**, no un dato faltante (por ejemplo `Pool QC`, 99,56 % nulo, equivale a "sin piscina").
- **Nulos reales:** `Lot Frontage` (16,72 %, ≈ 490 casos) y casos aislados de 1 o 2 registros (`Electrical`, `Garage Area`, etc.).
- **Valores atípicos:** se aplicó el criterio IQR a las 37 variables numéricas. 33 tienen al menos un atípico, pero la cantidad depende del tipo de variable (variables concentradas en cero, ordinales y códigos nominales sobre-marcan) y **no indica mala calidad**. Se eliminaron solo **3 viviendas evidentes** (`Gr Liv Area` > 4.000 pies² con `SalePrice` < US$ 300.000, todas en `Edwards` y con condición de venta `Partial`), que rompen la relación tamaño-precio.
- **Efecto de eliminar atípicos:** se comprobó empíricamente que eliminarlos de forma sistemática **empeora** los modelos.

![Valores nulos](images/valores_nulos.png)

---

## 3. Preparación de los datos

### 3.1 Preparación y transformación de los datos

**Limpieza e imputación.** Se distinguen dos tipos de nulos:

- *Estructurales* (ausencia del atributo): categóricas → `"None"` y numéricas → `0` (por ejemplo `Pool QC`, `Garage Type`, `Garage Area`).
- *Reales*: `Lot Frontage` con la mediana **por barrio** (depende de la ubicación), `Electrical` con la moda y los restantes con la mediana en el pipeline.

Se eliminan `Order` y `PID` (identificadores) y las 3 viviendas atípicas. Quedan **2.927 viviendas**.

**Transformación del objetivo.** `SalePrice_log = log1p(SalePrice)` reduce la asimetría y favorece a los modelos lineales. Es una transformación casi neutral: a 100.000 y 200.000 dólares les corresponde la misma diferencia que a 200.000 y 400.000. Los modelos se entrenan sobre el logaritmo y las métricas se calculan volviendo a dólares con `expm1`.

![Transformación logarítmica](images/transformacion_log_saleprice.png)

**Pipeline de preprocesamiento.** Un `ColumnTransformer` de scikit-learn:

- *Numéricas:* imputación con la mediana y estandarización (`StandardScaler`).
- *Categóricas:* imputación con la moda y `OneHotEncoder`.

El pipeline se ajusta **solo con el conjunto de entrenamiento** y se reajusta en cada pliegue de la validación cruzada, para evitar fuga de información. La división es **80/20** (`random_state` = 42): **2.341 viviendas de entrenamiento y 586 de prueba**. El resultado son **314 columnas** (36 numéricas escaladas + 278 variables dummy).

**Clasificación de las variables por tipo.** Se definió a mano, porque el tipo de dato no distingue, por ejemplo, un código nominal guardado como número (`MS SubClass`) de una cantidad real:

| Grupo | N° variables | Columnas tras la transformación |
|---|---|---|
| Numérica continua | 19 | 19 |
| Numérica discreta | 14 | 14 |
| Numérica ordinal (1-10) | 2 | 2 |
| Categórica ordinal | 19 | 97 |
| Categórica binaria | 2 | 4 |
| Nominal de baja dimensionalidad (3-10 niveles) | 19 | 117 |
| Nominal de alta dimensionalidad (> 10 niveles) | 4 | 61 |
| **Total** | **79** | **314** |

**Nota sobre `MS SubClass`.** Conceptualmente es una variable nominal (un código del tipo de vivienda), y por eso la tabla la cuenta entre las nominales de alta dimensionalidad. Sin embargo, en el pipeline que usan los modelos las columnas se separan por tipo de dato y `MS SubClass`, guardada como entero, entra como **numérica escalada**. Por eso el pipeline tiene 36 numéricas y 278 dummies, y no 35 y 279. Codificarla con One-Hot queda como mejora futura.

**Alternativas evaluadas.** Se probó un preprocesamiento alternativo (`log1p` en continuas asimétricas, codificación ordinal y agrupación de niveles raros; 216 columnas), que mejora ≈ 3 % el error de validación cruzada (0,1229 → 0,1192). Se mantuvo el original para que los modelos reciban exactamente las mismas variables y las diferencias se deban al algoritmo. También se evaluó **PCA**: no mejoró el error y hace perder la interpretabilidad de las variables originales, una prioridad del negocio, así que no se usa.

---

## 4. Modelado

### 4.1 Justificación de la selección de modelos supervisados

La selección compara el *trade-off* entre **interpretabilidad y desempeño predictivo**:

| Modelo | Por qué corresponde al problema |
|---|---|
| **Regresión lineal regularizada** (Ridge y Lasso; se conserva el mejor) | Línea base **interpretable**. Tras `log1p` la relación con las variables es más lineal. La regularización es necesaria: el One-Hot deja 314 columnas para 2.341 filas, con variables muy correlacionadas. |
| **Random Forest** | Ensamble por **bagging**. Captura no linealidades e interacciones (por ejemplo, calidad × barrio) sin especificarlas, y entrega importancia de variables. |
| **Gradient Boosting** | Ensamble por **boosting**. Suele dar el mejor desempeño en datos tabulares de este tamaño; es el "techo de desempeño". |
| **Voting** (EP3) | Ensamble que **combina modelos de naturaleza distinta** (uno lineal y uno de árboles), cuyos errores pueden compensarse. |

Además se usa un **árbol de decisión individual** como referencia, no como candidato, para medir cuánto aportan los ensambles.

Entre Ridge y Lasso se conserva **Ridge** por tener el menor RMSE de validación cruzada (0,1227 frente a 0,1237).

### 4.2 Detalles y características de las variables finales incluidas por modelo

Los tres modelos supervisados reciben **las mismas 314 columnas** del pipeline (36 numéricas escaladas + 278 dummies), para que la comparación sea justa.

| Modelo | Columnas de entrada | Columnas con peso distinto de 0 | Observación |
|---|---|---|---|
| **Ridge** | 314 | 314 | Regularización L2: reduce los coeficientes sin anularlos |
| **Lasso** (descartado) | 314 | 82 | Regularización L1: anula el 74 % de las columnas |
| **Random Forest** | 314 | 266 | 26 columnas acumulan el 90 % de la importancia |
| **Gradient Boosting** | 314 | 267 | 20 columnas acumulan el 90 % de la importancia |
| **Voting (Ridge + GB)** | 314 | — | Promedia las predicciones de Ridge y de Gradient Boosting |

### 4.3 Optimización de hiperparámetros mediante validación cruzada

Un **hiperparámetro** es una configuración que se fija antes de entrenar (a diferencia de los coeficientes, que el modelo aprende). Para elegirlos se usó **validación cruzada de 3 pliegues sobre el conjunto de entrenamiento**, minimizando el RMSE sobre el logaritmo del precio. El conjunto de prueba **no participa** en ninguna decisión.

**Qué se exploró.** En EV2 la búsqueda fue acotada; en EP3 se amplió:

| Modelo | Búsqueda en EV2 | Búsqueda ampliada (EP3) |
|---|---|---|
| Ridge | Grilla: `alpha` ∈ {0,1; 0,3; 1; 3; 10; 30; 100} (7 de 7) | No se amplió |
| Random Forest | Aleatoria: 5 de 27 combinaciones | Aleatoria: 15 de 160 combinaciones |
| Gradient Boosting | Grilla: 4 combinaciones (`n_estimators` × `max_depth`); el resto fijo | Aleatoria: 12 de 972 combinaciones, con 6 hiperparámetros |

**Hiperparámetros finales y qué controla cada uno:**

| Modelo | Hiperparámetro | Valor | Qué controla |
|---|---|---|---|
| Ridge | `alpha` | 30 | Fuerza de la regularización L2 (cuánto se encogen los coeficientes) |
| Random Forest | `n_estimators` | 200 | Cantidad de árboles que se promedian |
| | `max_depth` | 15 | Profundidad máxima de cada árbol |
| | `min_samples_leaf` | 2 | Mínimo de viviendas por hoja |
| | `max_features` | 0,33 | Fracción de variables que ve cada árbol en cada división |
| Gradient Boosting | `n_estimators` | 500 | Cantidad de árboles en secuencia |
| | `learning_rate` | 0,05 | Cuánto corrige cada árbol |
| | `max_depth` | 4 | Árboles poco profundos |
| | `subsample` | 0,8 | Fracción de viviendas por árbol |
| | `max_features` | 0,5 | Fracción de variables por división |

**Resultados: antes y después de optimizar.**

| Configuración | RMSE CV (log) | RMSE prueba (US$) | MAE prueba (US$) |
|---|---|---|---|
| Gradient Boosting, valores por defecto | 0,1308 | 21.583 | 13.741 |
| Gradient Boosting, EV2 | 0,1242 | 18.838 | 12.120 |
| Gradient Boosting, búsqueda ampliada | 0,1229 | 19.039 | 12.385 |
| Random Forest, valores por defecto | 0,1429 | 25.942 | 15.951 |
| Random Forest, EV2 | 0,1381 | 25.107 | 14.816 |
| Random Forest, búsqueda ampliada | 0,1373 | 24.762 | 14.803 |

**Interpretación:**

- **Optimizar frente a los valores por defecto sí aportó:** el RMSE de prueba baja 12,7 % en Gradient Boosting y 3,2 % en Random Forest.
- **Ampliar la búsqueda aportó poco:** la mejora en validación cruzada (≈ 0,001) es menor que la desviación entre pliegues (≈ 0,007), y en prueba el signo no es consistente.
- **Meseta:** las mejores configuraciones de Gradient Boosting quedaron muy cerca entre sí (0,1229 a 0,1235), por lo que el desempeño lo limitan más los datos que los hiperparámetros.
- **Decisión:** se conservaron los hiperparámetros de EV2.

### 4.4 Implementación de los modelos de Machine Learning seleccionados

Cada modelo es un `Pipeline` (preprocesador + modelo), con `random_state` = 42 en todos los procesos aleatorios.

**Técnicas de ensamble.** Un ensamble combina varios modelos para obtener una predicción más estable que la de uno solo:

| Técnica | Modelo | Cómo funciona | Qué reduce |
|---|---|---|---|
| **Bagging** | Random Forest | Árboles independientes, cada uno sobre una muestra bootstrap y con un subconjunto aleatorio de variables; se promedian | Varianza |
| **Boosting** | Gradient Boosting | Árboles poco profundos en secuencia; cada uno ajusta los errores del anterior | Sesgo |
| **Voting** | Ridge + Gradient Boosting | Promedio con pesos de las predicciones de modelos distintos | Errores no compartidos |

**Selección de los pesos del Voting.** Con pesos iguales (1-1-1) el Voting no mejoró el RMSE de prueba frente a Ridge. Se buscaron entonces pesos enteros entre 0 y 3 con **predicciones fuera de pliegue** (cada vivienda se predice con un modelo que no la vio), calculadas solo con el entrenamiento; el conjunto de prueba se usó una única vez para reportar. El resultado fue **Ridge 1, Random Forest 0, Gradient Boosting 1**: Random Forest quedó con peso cero porque es el modelo más débil y repite lo que ya aporta Gradient Boosting.

### 4.5 Aprendizaje no supervisado: segmentación del mercado con K-Means

Además de los modelos supervisados se aplicó **K-Means**, un algoritmo que agrupa las viviendas por parecido **sin usar el precio**. Su objetivo es entender cómo se organiza el mercado y servir de auditoría del modelo supervisado: si los grupos, formados solo con características físicas, resultan tener precios distintos, esas características realmente ordenan el mercado.

**Configuración.** Se usaron 9 variables estandarizadas (`Overall Qual`, `Gr Liv Area`, `Garage Cars`, `Garage Area`, `Total Bsmt SF`, `1st Flr SF`, `Year Built`, `Full Bath` y `Year Remod/Add`), con `n_clusters` = 3, `n_init` = 20 y `random_state` = 42. No se incluyó `SalePrice`, para poder validar después los segmentos con el precio, ni `Garage Yr Blt`, porque su valor 0 para "sin garage" no es un año real y distorsionaría las distancias. Se usan pocas variables porque K-Means trabaja con distancias: cada variable adicional agrega ruido y las muy correlacionadas pesan doble.

**Elección de k.** Se probaron valores de k entre 2 y 8:

| k | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| Silueta | 0,327 | 0,250 | 0,222 | 0,214 | 0,220 | 0,218 | 0,228 |

La silueta es máxima en k = 2, pero esa partición solo separa dos grandes bloques ("caro" y "barato"). Se eligió **k = 3** por criterio de negocio, porque da una escala interpretable (económica, intermedia y premium); no se afirma que 3 sea óptimo matemáticamente. La silueta moderada indica que los tipos de vivienda forman más un continuo que grupos aislados.

**Segmentos encontrados.**

| Segmento | Viviendas | Precio mediano (US$) | Perfil | Barrios más frecuentes |
|---|---|---|---|---|
| **Premium** | 516 (18 %) | 287.000 | Calidad ≈ 7,9 · ≈ 2.064 pies² habitables · garage para ≈ 2,7 autos · construcción ≈ 1996 | `NridgHt` (25 %), `Somerst` (13 %), `CollgCr` (12 %) |
| **Intermedio** | 1.077 (37 %) | 185.000 | Calidad ≈ 6,5 · ≈ 1.579 pies² · garage para 2 autos · construcción ≈ 1987 | `CollgCr` (15 %), `Gilbert` (14 %), `Somerst` (10 %) |
| **Económico** | 1.334 (46 %) | 128.000 | Calidad ≈ 5,1 · ≈ 1.209 pies² · garage más pequeño · construcción ≈ 1948 | `NAmes` (26 %), `OldTown` (16 %), `Edwards` (11 %) |

**Qué aporta al negocio.** Los tres segmentos se formaron sin conocer el precio y aun así quedan con precios medianos claramente distintos: tamaño, calidad y antigüedad separan el mercado. Además, el error del modelo supervisado se midió dentro de cada segmento (viviendas de prueba, corrida de la Evaluación 2):

| Segmento | Viviendas en prueba | MAE (US$) | MAPE (%) |
|---|---|---|---|
| Premium | 107 | 22.303 | 6,6 |
| Intermedio | 205 | 12.272 | 6,7 |
| Económico | 274 | 9.002 | 7,7 |

El error en dólares crece con el nivel de precio, pero el error relativo es parejo (6,6 % a 7,7 %, todos bajo el umbral de 12 %). **Límite:** los grupos se solapan (silueta ≈ 0,25), así que una vivienda cercana a la frontera entre dos segmentos puede pertenecer a cualquiera de ellos.

![Codo y silueta de K-Means](images/kmeans_codo_silueta.png)

![Segmentos de K-Means](images/kmeans_segmentos.png)

---

## 5. Evaluación

### 5.1 Evaluación, selección y justificación de la mejor solución analítica

#### 5.1.1 Desempeño en el conjunto de prueba y cumplimiento de los umbrales

Resultados sobre las 586 viviendas de prueba. El **árbol individual** sirve de referencia para medir el aporte de los ensambles:

| Modelo | R² | RMSE (US$) | MAE (US$) | MAPE | ¿Cumple los 4 umbrales? |
|---|---|---|---|---|---|
| Árbol individual (referencia) | 0,841 | 35.844 | 24.001 | 13,75 % | No |
| **Ridge** | 0,959 | 18.198 | 12.590 | 7,15 % | Sí |
| Random Forest (bagging) | 0,922 | 25.107 | 14.816 | 7,94 % | Sí |
| Gradient Boosting (boosting) | 0,956 | 18.838 | 12.120 | 6,65 % | Sí |
| Voting 1-1-1 | 0,958 | 18.439 | 11.836 | 6,52 % | Sí |
| Voting optimizado (1-0-1) | 0,964 | 17.015 | 11.327 | 6,38 % | Sí |

- **Aporte de los ensambles frente al árbol individual:** Random Forest reduce el RMSE 30 % (35.844 → 25.107) y Gradient Boosting 47 % (→ 18.838). La teoría se cumple: el bagging reduce la varianza y el boosting el sesgo.
- **Voting:** con pesos iguales no supera a Ridge (18.439 contra 18.198); con los pesos óptimos baja a 17.015 (−6,5 % frente a Ridge).
- **Umbrales:** todos cumplen los cuatro, salvo el árbol individual. Por eso los umbrales no bastan para elegir entre los demás.

#### 5.1.2 Capacidad de generalización

Generalizar es rendir igual con viviendas que el modelo no vio. Se evaluó con la **brecha** (R² de entrenamiento menos R² de prueba; una brecha grande indica que el modelo memoriza) y con **validación cruzada de 5 pliegues** dentro del entrenamiento:

| Modelo | R² train | R² prueba | Brecha | R² CV (5) | RMSE CV (US$) | Brecha en CV |
|---|---|---|---|---|---|---|
| Árbol individual | 1,000 | 0,841 | 0,159 | 0,759 | 37.857 | 0,241 |
| Ridge | 0,944 | 0,959 | −0,015 | 0,927 | 20.663 | 0,018 |
| Random Forest | 0,976 | 0,922 | 0,054 | 0,893 | 25.254 | 0,083 |
| Gradient Boosting | 0,987 | 0,956 | 0,032 | 0,923 | 21.354 | 0,066 |
| Voting 1-1-1 | 0,978 | 0,958 | 0,020 | 0,929 | 20.587 | 0,050 |
| Voting optimizado | 0,973 | 0,964 | 0,009 | 0,936 | 19.486 | 0,039 |

- El árbol individual sobreajusta con claridad; los demás generalizan de forma razonable.
- Ridge tiene la menor brecha en validación cruzada (0,018). Su brecha negativa en prueba (−0,015) se debe a que ese conjunto resultó algo más fácil que el entrenamiento; con otra partición podría ser positiva.

**Comparación pareada por pliegues** (¿es confiable la ventaja del Voting sobre Ridge?):

| Pliegue | RMSE Ridge (US$) | RMSE Voting opt. (US$) | Ventaja del Voting (US$) |
|---|---|---|---|
| 1 | 18.301 | 19.452 | −1.151 |
| 2 | 21.001 | 20.277 | +724 |
| 3 | 19.967 | 19.493 | +475 |
| 4 | 23.781 | 18.341 | **+5.440** |
| 5 | 20.264 | 19.866 | +398 |

El Voting gana en 4 de 5 pliegues y su ventaja media es de US$ 1.177 (5,7 % del RMSE de Ridge), pero **casi toda proviene del pliegue 4**: sin él, la ventaja media baja a unos US$ 112. La mejora existe, pero no es consistente.

#### 5.1.3 Selección y justificación de la solución óptima

Quedan dos finalistas, Ridge y el Voting optimizado. Se decidió con cinco criterios:

| Criterio | Evidencia | Favorece a |
|---|---|---|
| 1. Precisión | Voting: RMSE de prueba 17.015 frente a 18.198 (−6,5 %) y RMSE CV 19.486 frente a 20.663 (−5,7 %) | Voting |
| 2. Magnitud | La diferencia es de ≈ US$ 1.200, frente a un error típico (MAE) de ≈ US$ 12.600 | Ridge (la ventaja es pequeña) |
| 3. Consistencia | Gana en 4 de 5 pliegues, pero concentrada en el pliegue 4 | Ridge |
| 4. Reproducibilidad | Los pesos del Voting se eligieron con datos de entrenamiento; entre ejecuciones Ridge fue prácticamente idéntico (US$ 18.198) y los modelos de árboles cambiaron (Gradient Boosting 19.701 → 18.838; Voting 17.347 → 17.015) | Ridge |
| 5. Explicabilidad y mantención | Ridge es un modelo lineal legible y rápido de entrenar; el Voting suma 500 árboles | Ridge |

> **Decisión: Ridge (`alpha` = 30)**, entrenado sobre `log1p(SalePrice)`. Cumple los umbrales con holgura, generaliza bien y es explicable. El Voting optimizado queda como alternativa documentada si el negocio prioriza el error mínimo o si nuevos datos confirman su ventaja.

**¿Por qué un modelo lineal puede igualar a los de árboles?** Una explicación plausible, coherente con lo observado aunque no verificada con un experimento específico, es que tras `log1p` muchas relaciones con el precio son casi lineales, que la regularización L2 maneja bien la multicolinealidad y que con 2.341 viviendas de entrenamiento los modelos de árboles tienen poco margen para aportar más.

#### 5.1.4 Interpretabilidad: Ridge frente al Voting

**Ridge (modelo elegido).** Es un modelo lineal: la predicción del logaritmo del precio es una suma de contribuciones (`intercepto + Σ coeficiente × valor`), por lo que **cada predicción se puede explicar variable por variable**. Como el objetivo está en logaritmo, un coeficiente `b` equivale a un cambio aproximado de `(e^b − 1)` en el precio. Las numéricas están estandarizadas (efecto por cada desviación estándar) y las categóricas son dummies (0/1):

| Variable | Coeficiente | Efecto aproximado en el precio |
|---|---|---|
| `Overall Qual` (calidad general) | 0,086 | ≈ +9 % por desviación estándar |
| `Gr Liv Area` (superficie habitable) | 0,071 | ≈ +7 % por desviación estándar |
| Barrio `Crawfor` | 0,069 | ≈ +7 % |
| `Sale Condition` anormal | −0,066 | ≈ −6 % |
| `Functional` típica | 0,053 | ≈ +5 % |
| `MS Zoning` comercial | −0,051 | ≈ −5 % |
| Barrio `MeadowV` | −0,050 | ≈ −5 % |

Hallazgo de negocio: las ventas anormales (por ejemplo ejecuciones o ventas apremiadas) se asocian a precios menores, porque su precio no es el de mercado de la propiedad. Advertencias: las variables muy correlacionadas (`1st Flr SF`, `2nd Flr SF`, `Gr Liv Area`) se reparten el efecto, así que sus coeficientes no deben leerse de forma aislada; la regularización encoge los coeficientes (los vuelve estables a costa de un leve sesgo); y los coeficientes describen **asociación, no causalidad**.

![Variables más influyentes](images/importancia_variables.png)

**Voting Ridge + Gradient Boosting (modelo que quedó fuera).** Con pesos (1, 0, 1), la predicción es el promedio, en escala logarítmica, de lo que predicen Ridge y Gradient Boosting (equivale a un promedio geométrico de los dos precios). Eso lo hace **solo parcialmente interpretable**:

- La mitad lineal (Ridge) sigue siendo legible con los coeficientes de arriba.
- La otra mitad son 500 árboles encadenados, sin una fórmula única. Se puede ver su **importancia global** (20 columnas acumulan el 90 %), pero esa importancia no dice si una variable sube o baja el precio, ni cuánto.
- Por eso el efecto de una variable en el Voting **no es un coeficiente único**: depende de ambos modelos. Explicar una predicción individual exigiría herramientas adicionales, como SHAP (no implementado en este proyecto).

**Conclusión:** el Voting compra ≈ 6 % de precisión a costa de perder la explicación directa. Para un tasador que debe justificar el precio ante un cliente, un modelo cuyos efectos se leen como porcentajes pesa más que esa mejora.

#### 5.1.5 ¿Dónde se equivoca más el modelo?

**Por barrio** (21 barrios con al menos 8 ventas en prueba), el MAPE va de ≈ 4 % (`CollgCr`) a ≈ 12,5 % (`ClearCr`). `ClearCr` supera el umbral de 12 %, aunque con solo 10 ventas en prueba, por lo que es una señal a vigilar y no una conclusión firme; `NoRidge` (viviendas caras) tiene el mayor error absoluto (MAE US$ 32.457).

![Error por barrio](images/error_por_barrio.png)

**Por tramo de precio:**

| Tramo | Viviendas | Precio medio (US$) | MAE (US$) | MAPE |
|---|---|---|---|---|
| Q1 (más baratas) | 147 | 104.120 | 8.436 | 8,9 % |
| Q2 | 149 | 143.278 | 9.882 | 6,9 % |
| Q3 | 143 | 182.030 | 11.435 | 6,3 % |
| Q4 (más caras) | 147 | 303.153 | 20.550 | 6,5 % |

El error **absoluto** crece con el precio, pero el **relativo** es mayor en las viviendas baratas: un error de US$ 8.000 pesa más en una casa de US$ 100.000 que uno de US$ 20.000 en una de US$ 300.000.

### 5.2 Sesgos, limitaciones y consideraciones de ética y privacidad

**Sesgos**

- **Geográfico y temporal.** Los datos son solo de Ames, Iowa, entre 2006 y 2010 (periodo que incluye la crisis subprime). El modelo no debe generalizarse a otras ciudades ni al mercado chileno sin reentrenar con datos locales.
- **Socioeconómico vía `Neighborhood`.** El barrio tiene alto poder predictivo, por lo que el modelo podría replicar desigualdades históricas entre barrios. Debe usarse como apoyo a la decisión, no como veredicto.
- **Representatividad desigual entre barrios.** `NAmes` concentra el 15,1 % de las ventas y los 5 barrios más grandes el 45,1 %. Se midió si eso se traduce en más error y **no se observó** que los barrios con menos ventas tengan mayor error (ρ de Spearman = −0,24, p = 0,27).
- **Sesgo por variables sensibles indirectas (*proxy*).** No hay variables explícitas de raza, género o nivel socioeconómico, pero `Neighborhood` puede actuar como proxy. Por eso el error se mide desagregado por barrio.

![Representatividad del barrio vs. error](images/representatividad_barrios.png)

**Privacidad**

- El dataset **no contiene información personal identificable** (ni nombres, ni direcciones exactas, ni datos de contacto). `PID` es un número de parcela catastral público.
- Se recomienda **no cruzar** este dataset con otras fuentes (por ejemplo, registros de propietarios): la combinación de ubicación y características únicas podría identificar un inmueble y, por extensión, a su propietario.

**Consideraciones éticas de uso**

- El modelo es una **herramienta de apoyo a la tasación**, no un reemplazo del criterio de un tasador certificado.
- Conviene **transparentar las variables** que más influyen en cada predicción (el modelo lineal lo permite directamente).
- Cualquier despliegue debe incluir **monitoreo periódico** para detectar cambios en los datos (*data drift*) y sesgos emergentes.
- El uso debe respetar la normativa local de protección de datos (en Chile, la Ley N°19.628).

**Limitaciones**

- **Una sola partición de prueba** (586 viviendas): las diferencias pequeñas entre modelos no deben sobreinterpretarse.
- **División aleatoria, no temporal:** una validación por fecha de venta sería más exigente.
- **Búsqueda de hiperparámetros acotada:** 15 de 160 combinaciones en Random Forest y 12 de 972 en Gradient Boosting.
- **Ventaja del Voting no confirmada:** está concentrada en un pliegue y sus pesos se eligieron con datos de entrenamiento; falta una validación cruzada repetida o datos nuevos.
- **Variabilidad entre ejecuciones:** los modelos de árboles cambian unos cientos de dólares entre ejecuciones y versiones de scikit-learn; Ridge es prácticamente estable. Las cifras de este informe corresponden a la corrida final del notebook y difieren levemente de las de EV2 (por ejemplo, RMSE de Ridge US$ 18.198 frente a 18.170).
- **Fuga de información menor:** la mediana de `Lot Frontage` por barrio y la eliminación de las 3 viviendas atípicas se calcularon antes de dividir en entrenamiento y prueba. El efecto es mínimo.
- **Retransformación del logaritmo:** `expm1` de la predicción estima la mediana condicional y puede subestimar levemente el precio promedio.

---

## Conclusiones y recomendaciones para el negocio

### Conclusiones

1. **El proyecto cumple el criterio de éxito:** los modelos supervisados buenos superan los cuatro umbrales con holgura. El modelo final (Ridge) alcanza R² 0,959 y MAPE 7,15 % sobre viviendas no vistas.
2. **Los ensambles sí agregan valor frente a un modelo individual:** el bagging reduce el sobreajuste del árbol (RMSE −30 %) y el boosting lo reduce aún más (−47 %). La teoría se cumple.
3. **Combinar modelos solo ayuda si sus errores difieren:** el Voting con pesos iguales no superó a Ridge, y el mejor ensamble dejó fuera a Random Forest.
4. **Optimizar hiperparámetros frente a los valores por defecto mejora el modelo** (−12,7 % de RMSE en Gradient Boosting); **ampliar la búsqueda más allá de EV2 no lo mejoró.**
5. **Se eligió Ridge** porque una mejora de ≈ 6 % que depende de un solo pliegue no justifica reemplazar un modelo simple, estable y explicable por dos modelos más complejos.
6. **K-Means segmenta el mercado en tres grupos con sentido de negocio** (económico, intermedio y premium), formados sin usar el precio, y permite comprobar que el modelo supervisado se comporta de forma pareja en términos relativos en los tres.

### Recomendaciones para el negocio

1. **Usar el modelo como precio de referencia inicial** para tasadores y agentes, no como tasación final: entrega una respuesta inmediata y consistente, lo que ataca la inconsistencia y la lentitud descritas en el problema.
2. **Mostrar siempre un rango y no un número único.** Con un error típico (MAE) de ≈ US$ 12.600, presentar "US$ X ± 12.600" es más honesto que un precio exacto; para el cuarto de viviendas más caras el rango debería ser más amplio (≈ ± US$ 20.000).
3. **Derivar a revisión humana** las propiedades de alto valor, las de barrios con mayor error (`ClearCr`, `BrkSide`, `NoRidge`) y las ventas de condición anormal.
4. **No usar el modelo para decisiones con impacto directo en personas** (créditos hipotecarios, seguros) sin validación adicional.
5. **Respetar el alcance:** el modelo se entrenó con ventas de Ames, Iowa, entre 2006 y 2010; para otro mercado hay que reentrenar con datos locales.
6. **Monitorear y reentrenar:** vigilar periódicamente el error global y por barrio, y reentrenar cuando el mercado cambie.
7. **Considerar el Voting** solo si el negocio prioriza el error mínimo por sobre la explicabilidad, o si nuevos datos confirman su ventaja.

### Próximos pasos

Validación cruzada repetida con una búsqueda de hiperparámetros más amplia; probar `XGBoost` o `LightGBM`; interpretabilidad con SHAP; intervalos de predicción en lugar de predicciones puntuales; y validación temporal por fecha de venta.

---

## Anexo: estructura del proyecto y cómo ejecutarlo

```
housing-prices-ml/
├── README.md          <- este informe
├── requirements.txt   <- dependencias de Python
├── data/              <- Ames_Iowa_Housing_Dataset.csv, housing_clean.csv, ...
├── notebooks/         <- Housing_EV1_EV2.ipynb y Housing_EV3.ipynb
├── models/            <- preprocessor_pipeline.pkl y modelo_final_housing.pkl
└── images/            <- gráficos exportados
```

1. Instalar dependencias: `pip install -r requirements.txt`.
2. Verificar que `Ames_Iowa_Housing_Dataset.csv` esté en `data/`.
3. Ejecutar `notebooks/Housing_EV3.ipynb` **de arriba hacia abajo** (la ejecución completa del proyecto toma del orden de 20 a 30 minutos; las búsquedas de hiperparámetros son lo más lento).
4. Si se vuelven a leer `X_train.csv` o `X_test.csv`, usar `pd.read_csv(..., keep_default_na=False)`, para no perder la distinción entre "sin garage" (`"None"`) y dato faltante.
