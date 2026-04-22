import numpy as np
import multiprocessing as mp
import time
import pandas as pd
import matplotlib.pyplot as plt

def row_worker(args):
    row_idx, A, B = args
    return A[row_idx, :] @ B

def run_matrix_experiment():
    results = []
    sizes = [200, 500, 1000, 1500] 
    cpus = mp.cpu_count()

    for N in sizes:
        A = np.random.rand(N, N)
        B = np.random.rand(N, N)

        # Serial
        start = time.time()
        _ = A @ B
        t_serial = time.time() - start

        # Parallel Rows
        start = time.time()
        with mp.Pool(cpus) as pool:
            _ = pool.map(row_worker, [(i, A, B) for i in range(N)])
        t_rows = time.time() - start

        results.append({
            "Size": N, 
            "T_Serial": t_serial, 
            "T_Parallel": t_rows,
            "Speedup": t_serial / t_rows
        })

    df = pd.DataFrame(results)
    df.to_csv("exercise_1_results.csv", index=False)

    # Generar Gráfica de Comparación
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(df["Size"], df["T_Serial"], label="Serial", marker='o')
    plt.plot(df["Size"], df["T_Parallel"], label="Parallel", marker='s')
    plt.title("Execution Time: Serial vs Parallel")
    plt.xlabel("Matrix Size (N x N)")
    plt.ylabel("Time (s)")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(df["Size"], df["Speedup"], color='green', marker='^')
    plt.title("Speedup Analysis")
    plt.xlabel("Matrix Size")
    plt.ylabel("Speedup Factor")
    
    plt.tight_layout()
    plt.savefig("exercise_1_plots.png")
    print("Gráficas guardadas como exercise_1_plots.png")

if __name__ == "__main__":
    run_matrix_experiment()