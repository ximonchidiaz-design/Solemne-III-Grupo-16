# Solemne III – Grupo 16

## Introducción a la Ciencia de Datos

### Integrante
- Simón Díaz

### Universidad
Universidad San Sebastián
Ingeniería Civil Informática

## Descripción del proyecto

Este proyecto tiene como objetivo predecir el incumplimiento de pagos de tarjetas de crédito durante el mes siguiente, utilizando técnicas de aprendizaje automático y la metodología CRISP-DM.

## Dashboard interactivo

Aplicación disponible públicamente en:

https://solemne-iii-grupo-16.streamlit.app/

## Dataset

- Nombre: Default of Credit Card Clients.
- Fuente: UCI Machine Learning Repository.
- Registros originales: 30.000.
- Muestra de trabajo: 24.000 registros (80%).
- Variables originales: 23 predictoras.
- Variables ampliadas: 26 predictoras.
- Semilla aleatoria: 16.

Fuente: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

## Metodología

El proyecto se desarrolló utilizando CRISP-DM:

1. Comprensión del problema.
2. Comprensión de los datos.
3. Preparación de los datos.
4. Modelado.
5. Evaluación.
6. Despliegue.

## Modelos utilizados

- DummyClassifier (modelo base).
- Regresión logística.
- Random Forest.
- Regresión logística mejorada.

## Resultados del modelo seleccionado

| Métrica | Resultado |
|---|---:|
| Accuracy | 68,03% |
| Precision | 38,00% |
| Recall | 70,50% |
| F1-Score | 49,38% |
| ROC-AUC | 75,13% |
| Umbral de clasificación | 0,40 |

El modelo alcanzó el criterio de éxito establecido de un recall igual o superior al 70%.

Al excluir 16 registros de prueba con patrones coincidentes con entrenamiento, el recall fue de 70,46%.

## Funcionalidades del dashboard

- Resumen general de los clientes.
- Gráficos interactivos.
- Filtro por rango de edad.
- Filtro por límite de crédito.
- Comparación de modelos.
- Matriz de confusión.
- Predicción de un nuevo registro.
- Validación de campos incompletos.

## Archivos del proyecto

- app.py: aplicación interactiva.
- Solemne_III_Grupo_16.ipynb: análisis y entrenamiento.
- modelo_credito.pkl: modelo entrenado.
- configuracion.pkl: configuración del modelo.
- datos_dashboard.csv: datos utilizados en el dashboard.
- requirements.txt: dependencias de Python.
- README.md: documentación del proyecto.

## Instalación y ejecución local

Requisito: Python 3.12.

1. Descargar o clonar el repositorio.
2. Abrir una terminal dentro de la carpeta del proyecto.
3. Instalar las dependencias:

    python -m pip install -r requirements.txt

4. Ejecutar el dashboard:

    python -m streamlit run app.py

5. Abrir en el navegador:

    http://localhost:8501

Para ejecutar el cuaderno Jupyter:

    python -m jupyter notebook

## Tecnologías utilizadas

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Plotly
- Jupyter Notebook
- Streamlit
- GitHub

## Limitaciones

Los datos corresponden a clientes de Taiwán del año 2005, por lo que no representan necesariamente a clientes actuales de Chile.

El conjunto de prueba fue consultado previamente durante el desarrollo, por lo que la evaluación no es completamente independiente.

El puntaje generado por el modelo no está calibrado como una probabilidad real de incumplimiento.

El sistema tiene fines académicos y de apoyo a la revisión preventiva humana. No debe utilizarse como único criterio para aprobar o rechazar créditos.
