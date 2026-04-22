from mpi4py import MPI
import numpy as np
import time
import matplotlib.pyplot as plt

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

def parallel_kmeans(data_points, k, iters=10):
    centroids = data_points[:k] # Inicialización [cite: 122]
    iter_times = []
    
    for i in range(iters):
        t_start = MPI.Wtime()
        # Asignación [cite: 123, 125]
        dist = np.linalg.norm(data_points[:, np.newaxis] - centroids, axis=2)
        labels = np.argmin(dist, axis=1)
        
        # Agregación Colectiva [cite: 126, 131]
        local_sums = np.array([data_points[labels == j].sum(axis=0) if np.any(labels == j) 
                              else np.zeros(data_points.shape[1]) for j in range(k)])
        local_counts = np.array([np.sum(labels == j) for j in range(k)])
        
        total_sums = comm.allreduce(local_sums, op=MPI.SUM)
        total_counts = comm.allreduce(local_counts, op=MPI.SUM)
        
        total_counts[total_counts == 0] = 1
        centroids = total_sums / total_counts[:, np.newaxis]
        iter_times.append(MPI.Wtime() - t_start)
        
    return centroids, iter_times

# Carga de datos (Covertype mock) [cite: 117, 128]
N_total = 20000
local_N = N_total // size
my_data = np.random.rand(local_N, 54)

centroids, times = parallel_kmeans(my_data, k=7)

if rank == 0:
    # Gráfico de Tiempo por Iteración 
    plt.figure(figsize=(7, 5))
    plt.plot(range(len(times)), times, marker='o', linestyle='--', color='green')
    plt.title("Tiempo por Iteración K-Means (Ejercicio 4)")
    plt.xlabel("Número de Iteración")
    plt.ylabel("Tiempo (s)")
    plt.grid(True)
    plt.savefig("exercise_4_iteration_times.png")
    print(f"K-Means finalizado. Gráfico guardado.")