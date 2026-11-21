# IA-Dermatology: Clasificación de Enfermedades Dermatológicas

Proyecto de Machine Learning para la clasificación automatizada de enfermedades eritemato-escamosas (dermatológicas) utilizando el algoritmo Gaussian Naive Bayes sobre el conjunto de datos de dermatología de UCI Machine Learning Repository.

## Conjunto de Datos

El dataset proviene del repositorio UCI Dermatology (`dermatology/dermatology.data`):
- **Instancias:** 366 muestras de pacientes.
- **Atributos:** 34 características en total (12 clínicas y 22 histopatológicas en escala 0-3, más la edad del paciente en años).
- **Tratamiento de nulos:** Los valores faltantes en la columna `age` (representados con `?` en el archivo original) se imputan con la media tras la conversión numérica.
- **Clases a clasificar:**
  1. Psoriasis (`psoriasis`)
  2. Dermatitis seborreica (`seboreic dermatitis`)
  3. Liquen plano (`lichen planus`)
  4. Pitiriasis rosada (`pityriasis rosea`)
  5. Dermatitis crónica (`cronic dermatitis`)
  6. Pitiriasis rubra pilaris (`pityriasis rubra pilaris`)

## Estructura del Proyecto

```text
ia-clasificacion-dermatologia/
├── dermatology/                  # Datos fuente y descripción de atributos
│   ├── dermatology.data
│   └── dermatology.names
├── reports/                      # Reportes y gráficos generados por el pipeline
│   ├── age_distribution.png
│   ├── class_distribution.png
│   ├── confusion_matrix.png
│   └── evaluation_report.txt
├── src/                          # Código fuente modular
│   ├── data/
│   │   ├── explorer.py           # Análisis exploratorio de datos (EDA) y gráficos
│   │   └── loader.py             # Carga y parseo del archivo CSV/data
│   ├── evaluation/
│   │   ├── cleaner.py            # Limpieza e imputación de valores faltantes
│   │   ├── scaler.py             # Escalado de características con StandardScaler
│   │   └── splitter.py           # División de datos en train y test (80/20)
│   ├── models/
│   │   ├── base_model.py         # Clase abstracta base para modelos
│   │   └── naive_bayes.py        # Implementación con GaussianNB de scikit-learn
│   ├── training/
│   │   ├── evaluator.py          # Evaluación de métricas del modelo entrenado
│   │   ├── metrics.py            # Cálculo de exactitud, reporte y matriz de confusión
│   │   └── trainer.py            # Orquestación del flujo de entrenamiento
│   └── visualization/
│       ├── plotter.py            # Generación de mapa de calor de matriz de confusión
│       └── report_generator.py   # Exportación de reporte de texto
├── .gitignore
├── LICENSE
├── main.py                       # Punto de entrada principal del pipeline
├── README.md                     # Documentación general
└── requirements.txt              # Dependencias de Python
```

## Requisitos y Stack

- **Lenguaje:** Python 3.9 o superior
- **Librerías principales:**
  - `pandas`: Manipulación y limpieza de datos tabulares
  - `scikit-learn`: División de dataset, escalado StandardScaler y modelo GaussianNB
  - `matplotlib`: Visualización de gráficos estadísticos
  - `seaborn`: Gráficos de distribución y mapa de calor
  - `numpy`: Soporte numérico y matricial

## Instalación

1. Clonar el repositorio y ubicarse en el directorio raíz:
   ```bash
   cd ia-clasificacion-dermatologia
   ```

2. Crear y activar un entorno virtual:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Instalar dependencias:
   ```bash
   pip install -r requirements.txt
   ```

## Ejecución del Pipeline

Para ejecutar el pipeline completo de análisis, entrenamiento y evaluación:

```bash
python main.py
```

### Fases de Ejecución:
1. **Análisis Exploratorio de Datos (EDA):** Carga los datos, genera estadísticas descriptivas y guarda `reports/class_distribution.png` y `reports/age_distribution.png`.
2. **Entrenamiento:** Limpia datos, divide en 80% train y 20% test, escala características y entrena el clasificador Gaussian Naive Bayes.
3. **Evaluación:** Realiza predicciones sobre el conjunto de prueba y calcula Accuracy, Classification Report y Confusion Matrix.
4. **Generación de Reportes:** Guarda `reports/evaluation_report.txt` y `reports/confusion_matrix.png`.

## Licencia

Este proyecto está distribuido bajo la licencia [Apache 2.0](LICENSE).
