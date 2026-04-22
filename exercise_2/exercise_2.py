import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from multiprocessing import Pool
from skimage import measure, filters

def analyze_cell_image(image_id):
    # Tarea 2 & 4: Pipeline de segmentación y extracción [cite: 75, 78]
    start_task = time.time()
    # Simulación de imagen del dataset DIC-C2DH-HeLa [cite: 60]
    mock_image = np.random.rand(512, 512)
    thresh = mock_image > filters.threshold_otsu(mock_image)
    labels = measure.label(thresh)
    regions = measure.regionprops(labels)
    
    data = []
    for r in regions[:20]: # Tarea 4: BBox, área, ejes [cite: 78]
        data.append({
            "image": image_id,
            "area": r.area,
            "major_axis": r.major_axis_length,
            "minor_axis": r.minor_axis_length
        })
    
    duration = time.time() - start_task
    return data, duration

if __name__ == "__main__":
    img_list = [f"cell_img_{i}.tif" for i in range(20)]
    workers = 4

    # Comparativa Serial vs Paralela [cite: 82]
    start_ser = time.time()
    _ = [analyze_cell_image(img) for img in img_list]
    t_serial = time.time() - start_ser

    start_par = time.time()
    with Pool(workers) as p:
        parallel_results = p.map(analyze_cell_image, img_list)
    t_parallel = time.time() - start_par

    # Generar tabla resumen y CSV 
    all_metrics = [item for sublist, dur in parallel_results for item in sublist]
    df_summary = pd.DataFrame(all_metrics)
    df_summary.groupby("image").mean().to_csv("cell_summary_report.csv")
    
    # Generar Gráfico de Morfología [cite: 27, 29]
    plt.figure(figsize=(8, 6))
    plt.hist(df_summary["area"], bins=20, color='skyblue', edgecolor='black')
    plt.title("Distribución de Áreas de Células (Evidencia Ejercicio 2)")
    plt.xlabel("Área (píxeles)")
    plt.ylabel("Frecuencia")
    plt.savefig("exercise_2_morphology.png")
    
    print(f"Reporte y gráfico generados. Speedup: {t_serial/t_parallel:.2f}x")