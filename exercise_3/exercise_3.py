from mpi4py import MPI
import numpy as np
import time
import matplotlib.pyplot as plt

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# Configuración del dominio [cite: 93, 94]
N = 100 
local_n = N // size
grid = np.random.choice([1, 2], size=(local_n + 2, N), p=[0.95, 0.05])

def update_fire(current_grid):
    new_grid = current_grid.copy()
    for i in range(1, local_n + 1):
        for j in range(1, N - 1):
            if current_grid[i, j] == 1: # Susceptible [cite: 94]
                if 2 in current_grid[i-1:i+2, j-1:j+2]: # Vecino ardiendo [cite: 96]
                    new_grid[i, j] = 2
            elif current_grid[i, j] == 2:
                new_grid[i, j] = 3 # Pasa a quemado [cite: 98]
    return new_grid

# Simulación con medición de tiempo [cite: 109]
start_sim = MPI.Wtime()
for step in range(50):
    # Halo Exchange [cite: 100, 108]
    if rank > 0:
        comm.send(grid[1, :], dest=rank-1)
        grid[0, :] = comm.recv(source=rank-1)
    if rank < size - 1:
        comm.send(grid[local_n, :], dest=rank+1)
        grid[local_n + 1, :] = comm.recv(source=rank+1)
    grid = update_fire(grid)

end_sim = MPI.Wtime()
local_duration = end_sim - start_sim
all_times = comm.gather(local_duration, root=0)

if rank == 0:
    # Gráfico de Resultados 
    plt.figure(figsize=(7, 5))
    plt.bar(range(size), all_times, color='orangered')
    plt.title("Balance de Carga MPI (Ejercicio 3)")
    plt.xlabel("Rank del Proceso")
    plt.ylabel("Tiempo de Ejecución (s)")
    plt.savefig("exercise_3_load_balance.png")
    print(f"Simulación completa. Tiempo Max: {max(all_times):.4f}s")