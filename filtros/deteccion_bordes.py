"""
deteccion_bordes.py
Detecta los bordes (contornos) de una imagen con el operador Sobel:
mide cuanto cambia el brillo en cada pixel respecto a sus vecinos.

Pasos: pasar a gris -> calcular gradientes Gx y Gy -> magnitud sqrt(Gx^2+Gy^2).

Dos modalidades:
  - Secuencial: un proceso procesa toda la imagen.
  - MPI: se reparte por filas. Como Sobel mira a los vecinos, cada proceso
    intercambia su fila de borde (halo) con sus vecinos via Sendrecv.

Nota: se usa int32 (no int16) para que Gx^2 + Gy^2 no se desborde.

Uso:
    python filtros/deteccion_bordes.py --seq imagenes_prueba/color_4k.jpg
    mpiexec -n 4 python filtros/deteccion_bordes.py --mpi imagenes_prueba/color_4k.jpg
"""
import sys
import time
import numpy as np
from mpi4py import MPI


def a_gris(img):
    """Convierte RGB a gris (la deteccion de bordes trabaja sobre el brillo)."""
    if img.ndim == 2:
        return img
    R, G, B = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    return (0.299 * R + 0.587 * G + 0.114 * B).astype(np.uint8)


def aplicar_sobel(imagen):
    """Aplica el operador Sobel (vectorizado) a una imagen en gris."""
    imagen = imagen.astype(np.int32)        # int32 evita el desborde de Gx^2+Gy^2
    p = np.pad(imagen, 1, mode="edge")      # borde replicado para no perder filas/columnas
    gx = (-p[:-2, :-2] + p[:-2, 2:]
          - 2 * p[1:-1, :-2] + 2 * p[1:-1, 2:]
          - p[2:, :-2] + p[2:, 2:])
    gy = (-p[:-2, :-2] - 2 * p[:-2, 1:-1] - p[:-2, 2:]
          + p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:])
    mag = np.sqrt(gx ** 2 + gy ** 2)
    return np.clip(mag, 0, 255).astype(np.uint8)


def bordes_seq(imagen):
    """Version secuencial: pasa a gris y aplica Sobel a toda la imagen."""
    inicio = time.perf_counter()
    resultado = aplicar_sobel(a_gris(imagen))
    return resultado, time.perf_counter() - inicio


def bordes_mpi(imagen):
    """Version distribuida con intercambio de halos por comunicacion (Sendrecv)."""
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # El raiz convierte a gris y reparte por filas
    bloques = np.array_split(a_gris(imagen), size, axis=0) if rank == 0 else None

    comm.Barrier()
    inicio = time.perf_counter()

    b = comm.scatter(bloques, root=0)        # cada proceso recibe su bloque (en gris)
    h, w = b.shape

    arriba = abajo = None
    # Intercambio de halo con el vecino de arriba y el de abajo (sin deadlock)
    if rank > 0:
        arriba = np.empty((1, w), dtype=np.uint8)
        comm.Sendrecv(np.ascontiguousarray(b[0:1]), dest=rank - 1,
                      recvbuf=arriba, source=rank - 1)
    if rank < size - 1:
        abajo = np.empty((1, w), dtype=np.uint8)
        comm.Sendrecv(np.ascontiguousarray(b[-1:]), dest=rank + 1,
                      recvbuf=abajo, source=rank + 1)

    # Bloque extendido con las filas halo
    ext = b
    if arriba is not None:
        ext = np.vstack([arriba, ext])
    if abajo is not None:
        ext = np.vstack([ext, abajo])

    local = aplicar_sobel(ext)

    # Se descartan las filas halo del resultado
    if arriba is not None:
        local = local[1:]
    if abajo is not None:
        local = local[:-1]

    bloques_finales = comm.gather(local, root=0)
    duracion = time.perf_counter() - inicio

    if rank == 0:
        return np.vstack(bloques_finales), duracion
    return None, duracion


if __name__ == "__main__":
    modo = sys.argv[1] if len(sys.argv) > 1 else "--seq"
    ruta = sys.argv[2] if len(sys.argv) > 2 else None

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    imagen = None
    if rank == 0:
        from PIL import Image
        imagen = (np.array(Image.open(ruta).convert("RGB")) if ruta
                  else np.random.randint(0, 256, (400, 600, 3), dtype=np.uint8))

    if modo == "--seq" and rank == 0:
        resultado, t = bordes_seq(imagen)
        print(f"Tiempo total de ejecución Secuencial: {t:.6f} s")
        if ruta:
            import os
            from PIL import Image
            os.makedirs("resultados", exist_ok=True)
            Image.fromarray(resultado).save("resultados/resultado_bordes.jpg")

    elif modo == "--mpi":
        resultado, t = bordes_mpi(imagen)
        if rank == 0:
            print(f"Tiempo total de ejecución MPI: {t:.6f} s")
            if ruta:
                import os
                from PIL import Image
                os.makedirs("resultados", exist_ok=True)
                Image.fromarray(resultado).save("resultados/resultado_bordes.jpg")