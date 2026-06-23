"""
evaluar_rendimiento.py
Pruebas comparativas: Secuencial vs MPI vs GPU sobre varios tamanos de imagen.
Mide tiempos, calcula speedup y eficiencia, y guarda una tabla en CSV.

- CPU secuencial y GPU se miden en proceso (importando las funciones).
- MPI se mide lanzando cada filtro con mpiexec (subproceso) y con timeout,
  para no colgarse nunca por un eventual problema de comunicacion.
- Las operaciones rapidas se repiten y se toma el minimo (limpia el ruido).

Uso:
    python evaluar_rendimiento.py
"""
import sys, re, csv, subprocess, os
import numpy as np
from PIL import Image

sys.path.append("filtros")
from escala_grises import transformar_escala_grises_secuencial
from desenfoque import aplicar_desenfoque_secuencial
from deteccion_bordes import bordes_seq
from filtros_cuda import grises_gpu, desenfoque_gpu, bordes_gpu, GPU_DISPONIBLE

# Bateria de imagenes (deben existir; se generan con generar_imagenes.py)
IMAGENES = [("480p",  "imagenes_prueba/color_480p.jpg"),
            ("720p",  "imagenes_prueba/color_720p.jpg"),
            ("1080p", "imagenes_prueba/color_1080p.jpg"),
            ("1440p", "imagenes_prueba/color_1440p.jpg"),
            ("4k",    "imagenes_prueba/color_4k.jpg"),
            ("8k",    "imagenes_prueba/color_8k.jpg")]

OPERACIONES = {
    "grises": (transformar_escala_grises_secuencial, grises_gpu,     "escala_grises.py"),
    "blur":   (aplicar_desenfoque_secuencial,        desenfoque_gpu, "desenfoque.py"),
    "bordes": (bordes_seq,                            bordes_gpu,     "deteccion_bordes.py"),
}

N_PROC = 4
REPS_GPU = 15
UMBRAL_RUIDO = 0.5   # segundos: por debajo, la medicion se repite (ver medir_cpu)


def fmt(x, n=5):
    return f"{x:.{n}f}" if isinstance(x, (int, float)) else "  ---  "


def medir_cpu(func, img):
    """Mide el tiempo CPU. Si la operacion es rapida (<UMBRAL_RUIDO), la
    repite y toma el minimo para limpiar el ruido de medicion."""
    r, t = func(img)
    if t < UMBRAL_RUIDO:
        t = min([t] + [func(img)[1] for _ in range(6)])
    return t


def medir_gpu(func, img):
    """Mide el computo en GPU. Hace warm-up (descartado) y toma el minimo."""
    func(img)  # warm-up: compila kernels
    return min(func(img)[1]["computo"] for _ in range(REPS_GPU))


def medir_mpi(script, ruta):
    """Lanza el filtro con mpiexec y extrae el tiempo MPI. Con timeout."""
    cmd = f"mpiexec -n {N_PROC} python filtros/{script} --mpi {ruta}"
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True,
                           text=True, timeout=600)
    except subprocess.TimeoutExpired:
        print("  [MPI TIMEOUT - posible deadlock, se omite]")
        return None
    m = re.search(r"Tiempo[^\n]*MPI[^\d]*([\d.]+)", r.stdout)
    if m:
        return float(m.group(1))
    print("  [MPI FALLO]", (r.stderr or r.stdout).strip().splitlines()[-2:])
    return None


def main():
    filas = []
    for tam, ruta in IMAGENES:
        if not os.path.exists(ruta):
            print(f"[AVISO] Falta {ruta}, se omite. (Corre generar_imagenes.py)")
            continue
        img = np.array(Image.open(ruta).convert("RGB"))
        print(f"\n=== {tam} {img.shape} ===")
        for nombre, (f_seq, f_gpu, script) in OPERACIONES.items():
            t_seq = medir_cpu(f_seq, img)
            t_mpi = medir_mpi(script, ruta)
            t_gpu = medir_gpu(f_gpu, img) if GPU_DISPONIBLE else None
            fila = {"tamano": tam, "operacion": nombre,
                    "t_seq": t_seq, "t_mpi": t_mpi, "t_gpu": t_gpu,
                    "speedup_mpi": round(t_seq / t_mpi, 2) if t_mpi else None,
                    "speedup_gpu": round(t_seq / t_gpu, 2) if t_gpu else None,
                    "efic_mpi": round((t_seq / t_mpi) / N_PROC, 3) if t_mpi else None}
            filas.append(fila)
            print(f"  {nombre:7s}| seq {fmt(t_seq)} | mpi {fmt(t_mpi)} | "
                  f"gpu {fmt(t_gpu, 6)} | SpdGPU {fila['speedup_gpu']} | "
                  f"SpdMPI {fila['speedup_mpi']}")

    os.makedirs("resultados", exist_ok=True)
    with open("resultados/comparativa.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=filas[0].keys())
        w.writeheader()
        w.writerows(filas)
    print("\nGuardado en resultados/comparativa.csv")


if __name__ == "__main__":
    main()