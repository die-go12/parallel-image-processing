"""
main.py - script maestro
Ejecuta las 3 operaciones (grises, desenfoque, bordes) sobre una imagen,
en la modalidad elegida: secuencial, MPI o GPU.

Uso:
    python main.py --seq  imagenes_prueba/color_4k.jpg
    mpiexec -n 4 python main.py --mpi  imagenes_prueba/color_4k.jpg
    python main.py --cuda imagenes_prueba/color_4k.jpg
"""
import os
import sys
import numpy as np
from PIL import Image

# Permite importar los modulos de la carpeta filtros/
sys.path.append(os.path.join(os.path.dirname(__file__), "filtros"))

from escala_grises import (transformar_escala_grises_secuencial,
                           transformar_escala_grises_mpi)
from desenfoque import (aplicar_desenfoque_secuencial,
                        aplicar_desenfoque_mpi)
from deteccion_bordes import bordes_seq, bordes_mpi


def cargar(ruta):
    return np.array(Image.open(ruta).convert("RGB"))


def guardar(arr, nombre):
    os.makedirs("resultados", exist_ok=True)
    Image.fromarray(arr).save(f"resultados/{nombre}")


def run_seq(ruta):
    img = cargar(ruta)
    tareas = [("Escala de grises", transformar_escala_grises_secuencial, "gris_seq.jpg"),
              ("Desenfoque",       aplicar_desenfoque_secuencial,        "blur_seq.jpg"),
              ("Deteccion bordes", bordes_seq,                           "bordes_seq.jpg")]
    for etiqueta, func, salida in tareas:
        r, t = func(img)
        guardar(r, salida)
        print(f"[SEQ]  {etiqueta:18s}: {t:.6f} s -> resultados/{salida}")


def run_mpi(ruta):
    from mpi4py import MPI
    rank = MPI.COMM_WORLD.Get_rank()
    img = cargar(ruta) if rank == 0 else None   # solo el raiz carga la imagen
    tareas = [("Escala de grises", transformar_escala_grises_mpi, "gris_mpi.jpg"),
              ("Desenfoque",       aplicar_desenfoque_mpi,        "blur_mpi.jpg"),
              ("Deteccion bordes", bordes_mpi,                    "bordes_mpi.jpg")]
    for etiqueta, func, salida in tareas:
        r, t = func(img)
        if rank == 0:
            guardar(r, salida)
            print(f"[MPI]  {etiqueta:18s}: {t:.6f} s -> resultados/{salida}")


def run_cuda(ruta):
    from filtros_cuda import (grises_gpu, desenfoque_gpu, bordes_gpu,
                              GPU_DISPONIBLE)
    if not GPU_DISPONIBLE:
        print("[CUDA] No hay GPU disponible. Usa --seq o --mpi.")
        return
    img = cargar(ruta)
    tareas = [("Escala de grises", grises_gpu,     "gris_gpu.jpg"),
              ("Desenfoque",       desenfoque_gpu, "blur_gpu.jpg"),
              ("Deteccion bordes", bordes_gpu,     "bordes_gpu.jpg")]
    for etiqueta, func, salida in tareas:
        func(img)                      # warm-up
        r, t = func(img)               # medicion real
        guardar(r, salida)
        print(f"[CUDA] {etiqueta:18s}: computo {t['computo']:.6f} s "
              f"| total {t['total']:.6f} s -> resultados/{salida}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Uso: python main.py [--seq|--mpi|--cuda] <ruta_imagen>")
        sys.exit(1)

    modo, ruta = sys.argv[1], sys.argv[2]
    if modo == "--seq":
        run_seq(ruta)
    elif modo == "--mpi":
        run_mpi(ruta)
    elif modo == "--cuda":
        run_cuda(ruta)
    else:
        print(f"Modo desconocido: {modo}. Usa --seq, --mpi o --cuda.")