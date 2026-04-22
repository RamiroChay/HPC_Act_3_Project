# HPC Unit 3: Final Project - Parallel Computing Performance Analysis

**Carrera:** Ingeniería de Datos
[cite_start]**Objetivo:** Este proyecto implementa soluciones paralelas para cuatro problemas de computación científica e ingeniería de datos, utilizando **Multiprocessing** y **MPI (mpi4py)** para evaluar la escalabilidad, el speedup y la eficiencia frente a versiones seriales[cite: 6, 7].

---

## [cite_start]📂 Estructura del Repositorio [cite: 11]

[cite_start]El repositorio está organizado de la siguiente manera para facilitar la revisión y reproducibilidad[cite: 19, 20]:

* [cite_start]`exercise_1/`: Multiplicación de matrices paralela utilizando particiones por filas y columnas[cite: 40, 47, 48].
* [cite_start]`exercise_2/`: Pipeline de procesamiento de imágenes celulares basado en el dataset DIC-C2DH-HeLa[cite: 60, 75, 80].
* [cite_start]`exercise_3/`: Autómata celular de incendios forestales impulsado por datos de NASA FIRMS con intercambio de fronteras vía MPI[cite: 84, 88, 107].
* [cite_start]`exercise_4/`: Clustering K-Means paralelo para el dataset Covertype utilizando comunicación colectiva[cite: 113, 117, 130].
* [cite_start]`docs/`: Contiene el `report.pdf` final y las gráficas de rendimiento generadas por los scripts[cite: 16, 17, 22].
* [cite_start]`requirements.txt`: Lista de dependencias necesarias para la ejecución[cite: 18].

---

## 🛠️ Requisitos del Sistema

1.  **Python 3.8+**
2.  **Microsoft MPI (MS-MPI):** Necesario para ejecutar los ejercicios de memoria distribuida (3 y 4) en entorno Windows.
    * Descarga `msmpisetup.exe` y `msmpisdk.msi` desde el [Microsoft Download Center](https://www.microsoft.com/en-us/download/details.aspx?id=105280).
3.  **Dependencias de Python:** Instalables mediante el archivo de requerimientos incluido.

---

## 🚀 Guía de Ejecución

[cite_start]Sigue estos pasos en tu terminal (Git Bash o CMD) para reproducir los experimentos y generar la evidencia de completitud[cite: 24, 27]:

### 1. Preparación del Entorno
```bash
# Clonar el repositorio
git clone <tu-url-de-github>
cd HPC_Act_3_Project

# Crear y activar entorno virtual (Recomendado)
python -m venv venv
source venv/Scripts/activate  # En Windows use: venv\Scripts\activate

# Instalar dependencias
pip install -r requirements.txt

### 2. Ejecución de Ejercicios

#Ejercicio 1: Multiplicación de Matrices
#Compara el tiempo de ejecución entre la versión serial y paralela(Multiprocessing) con matrices de tamaño creciente.
python exercise_1/matrix_mult.py
#Salida: matrix_results.csv y la gráfica comparativa exercise_1_plots.png.

#Ejercicio 2: Procesamiento de ImágenesEjecuta el pipeline de segmentación y extracción de descriptores morfológicos (área, ejes, bounding boxes).
python exercise_2/cell_processing.py
#Salida: cell_summary_report.csv y el histograma de caracterización exercise_2_morphology.png

#Ejercicio 3: Simulación de Incendios (MPI)
#Ejecuta el autómata celular distribuido con descomposición de dominio.
mpiexec -n 4 python exercise_3/fire_simulation.py
#Salida: Gráfica de balance de carga entre procesos exercise_3_load_balance.png.

#Ejercicio 4: K-Means Paralelo (MPI)
#Sincroniza centroides globales utilizando operaciones de comunicación colectiva de mpi4py.
mpiexec -n 4 python exercise_4/kmeans_mpi.py
#Salida: Gráfica de tiempos de iteración y convergencia exercise_4_iteration_times.png

###Evidencia y Resultados Cada script genera automáticamente los materiales necesarios para el reporte final:
*Logs de consola: Muestran los tiempos de ejecución, validación de corrección y el Speedup obtenido.
*Archivos de Datos: Los resultados numéricos se guardan en formato .csv para facilitar la creación de tablas de rendimiento.
*Gráficas: Se generan archivos .png que comparan las versiones seriales y paralelas, facilitando el análisis de eficiencia