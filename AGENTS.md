# Guía de Contexto para Agentes — ia-clasificacion-dermatologia

Este archivo define las directrices operativas, arquitectura, convenciones y flujos de trabajo para agentes de IA y desarrolladores en este repositorio.

## 1. Propósito del Proyecto
Clasificación multiclase automatizada de enfermedades dermatológicas (eritemato-escamosas) utilizando el algoritmo Gaussian Naive Bayes sobre el dataset de UCI Dermatology (366 instancias, 34 atributos, 6 clases diagnósticas).

## 2. Stack Tecnológico
- **Lenguaje:** Python 3.9+
- **Bibliotecas:** `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `numpy`
- **Gestión de dependencias:** `pip` / `requirements.txt`
- **Entorno:** Entornos virtuales estándar (`venv`)

## 3. Estructura del Repositorio
```text
ia-clasificacion-dermatologia/
├── dermatology/               # Datos crudos (.data) y metadatos (.names)
├── reports/                   # Gráficos y reportes de evaluación generados
├── src/
│   ├── data/                  # Carga (loader.py) y EDA (explorer.py)
│   ├── evaluation/            # Limpieza (cleaner.py), escalado (scaler.py), partición (splitter.py)
│   ├── models/                # Clase base (base_model.py) y modelo (naive_bayes.py)
│   ├── training/              # Métricas (metrics.py), evaluación (evaluator.py), entrenamiento (trainer.py)
│   └── visualization/         # Gráficos de matriz (plotter.py) y reportes de texto (report_generator.py)
├── main.py                    # Script principal de orquestación del pipeline
├── requirements.txt           # Dependencias del proyecto
└── README.md                  # Documentación pública del proyecto
```

## 4. Comandos de Desarrollo
Comandos verificados en el entorno local:

- **Instalación de dependencias:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  pip install -r requirements.txt
  ```

- **Ejecución del pipeline principal:**
  ```bash
  python main.py
  ```

- **Verificación sintáctica y compilación de bytecode:**
  ```bash
  python3 -m py_compile main.py src/*/*.py
  ```

- **Pruebas unitarias (cuando pytest esté instalado):**
  ```bash
  pytest
  ```

- **Linteo y formato (cuando flake8 / ruff estén disponibles):**
  ```bash
  flake8 src main.py
  # o con ruff:
  ruff check src main.py
  ```

## 5. Convenciones de Código
- **Estilo:** Seguir PEP 8 para nomenclatura (snake_case en funciones/variables, PascalCase en clases).
- **Docstrings:** Documentar funciones y clases siguiendo el formato Google o Sphinx con tipos y descripciones de parámetros y retorno.
- **Modularidad:** Separación estricta de responsabilidades entre carga de datos, transformación, modelado y visualización.
- **Importaciones:** Limpias y sin alias no utilizados; agrupar estándar, terceros y locales.

## 6. Reglas de Seguridad
- **Cero secretos en el repositorio:** Nunca incluir contraseñas, tokens de API, claves privadas ni credenciales en código, comentarios ni archivos versionados.
- **Variables de entorno:** Cualquier credencial o parámetro de entorno debe gestionarse mediante variables de entorno en mayúsculas (`os.getenv("VARIABLE")`).
- **Archivos `.env`:** El archivo `.env` nunca debe versionarse (ignorado en `.gitignore`). Utilizar `.env.example` con valores de muestra (`CHANGE_ME`) únicamente si se introducen configuraciones sensibles.

## 7. Flujo Git
- **Ramas de trabajo:** Todo trabajo se realiza en ramas de funcionalidad o tarea `dev/*` (e.g., `dev/feature-name`, `dev/cleanup-2026-11`).
- **Integración:** Las ramas `dev/*` se integran hacia `develop-AGENTS` mediante Pull Request / orquestador.
- **Protección:** PROHIBIDO commitear o mergear directamente a `main` o `develop`.
- **Commits:** Mensajes convencionales en inglés (`feat:`, `fix:`, `docs:`, `refactor:`, `chore:`).
