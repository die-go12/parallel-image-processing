"""
generar_graficos.py
Lee resultados/comparativa.csv (generado por evaluar_rendimiento.py) y produce
los graficos comparativos del informe, guardados en resultados/graficos/.

Genera:
  1. Tiempo de ejecucion vs tamano (una sub-figura por operacion, escala log).
  2. Speedup de la GPU vs tamano.
  3. Speedup del MPI vs tamano.

Uso:
    python generar_graficos.py
"""
import os
import pandas as pd
import matplotlib.pyplot as plt

CSV = "resultados/comparativa.csv"
SALIDA = "resultados/graficos"
ORDEN = ["480p", "720p", "1080p", "1440p", "4k", "8k"]
OPS = ["grises", "blur", "bordes"]


def cargar():
    if not os.path.exists(CSV):
        raise FileNotFoundError(f"No existe {CSV}. Corre primero evaluar_rendimiento.py")
    df = pd.read_csv(CSV)
    # Ordena los tamanos de menor a mayor
    df["tamano"] = pd.Categorical(df["tamano"], categories=ORDEN, ordered=True)
    return df.sort_values("tamano")


def grafico_tiempos(df):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, op in zip(axes, OPS):
        d = df[df.operacion == op]
        ax.plot(d.tamano, d.t_seq, "o-", label="Secuencial")
        ax.plot(d.tamano, d.t_mpi, "s-", label="MPI (4 proc)")
        ax.plot(d.tamano, d.t_gpu, "^-", label="GPU (CuPy)")
        ax.set_yscale("log")
        ax.set_title(f"Tiempo - {op}")
        ax.set_xlabel("Tamano de imagen")
        ax.set_ylabel("Tiempo (s, escala log)")
        ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{SALIDA}/1_tiempos.png", dpi=120, bbox_inches="tight")
    plt.close()


def grafico_speedup_gpu(df):
    plt.figure(figsize=(9, 5))
    for op in OPS:
        d = df[df.operacion == op]
        plt.plot(d.tamano, d.speedup_gpu, "o-", label=op)
    plt.yscale("log")
    plt.title("Speedup de GPU vs Secuencial")
    plt.xlabel("Tamano de imagen"); plt.ylabel("Speedup (x, escala log)")
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.savefig(f"{SALIDA}/2_speedup_gpu.png", dpi=120, bbox_inches="tight")
    plt.close()


def grafico_speedup_mpi(df):
    plt.figure(figsize=(9, 5))
    for op in OPS:
        d = df[df.operacion == op]
        plt.plot(d.tamano, d.speedup_mpi, "s-", label=op)
    plt.axhline(1.0, color="red", ls="--", label="Speedup = 1 (sin ganancia)")
    plt.title("Speedup de MPI vs Secuencial")
    plt.xlabel("Tamano de imagen"); plt.ylabel("Speedup (x)")
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.savefig(f"{SALIDA}/3_speedup_mpi.png", dpi=120, bbox_inches="tight")
    plt.close()


def main():
    os.makedirs(SALIDA, exist_ok=True)
    df = cargar()
    grafico_tiempos(df)
    grafico_speedup_gpu(df)
    grafico_speedup_mpi(df)
    print(f"Graficos guardados en {SALIDA}/")


if __name__ == "__main__":
    main()