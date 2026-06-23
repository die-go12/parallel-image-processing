"""
desenfoque.py
Aplica un desenfoque (box blur 3x3): cada pixel se reemplaza por el promedio
de su vecindad de 3x3. Suaviza la imagen.

Dos modalidades:
  - Secuencial: un proceso recorre toda la imagen.
  - MPI: la imagen se reparte por filas. Como cada pixel necesita a sus
    vecinos de arriba y abajo, los procesos intercambian la fila del borde
    (el "halo") con sus vecinos usando Sendrecv (sin riesgo de deadlock).

Uso:
    python filtros/desenfoque.py --seq imagenes_prueba/color_4k.jpg
    mpiexec -n 4 python filtros/desenfoque.py --mpi imagenes_prueba/color_4k.jpg
"""
import sys
import time
import numpy as np
from mpi4py import MPI


def _blur_3x3(bloque, fila_ini, fila_fin):
    """Aplica el promedio 3x3 a las filas [fila_ini, fila_fin) del bloque.
    Usa ventana recortada en los limites del bloque (max/min)."""
    h, w, c = bloque.shape
    salida = np.zeros((fila_fin - fila_ini, w, c), dtype=np.uint8)
    for i in range(fila_ini, fila_fin):
        for j in range(w):
            r0, r1 = max(0, i - 1), min(h, i + 2)
            c0, c1 = max(0, j - 1), min(w, j + 2)
            salida[i - fila_ini, j] = bloque[r0:r1, c0:c1].mean(axis=(0, 1))
    return salida


def aplicar_desenfoque_secuencial(imagen):
    """Version secuencial: procesa toda la imagen de una vez."""
    inicio = time.perf_counter()
    h = imagen.shape[0]
    resultado = _blur_3x3(imagen, 0, h)
    return resultado, time.perf_counter() - inicio


def aplicar_desenfoque_mpi(imagen):
    """Version distribuida con intercambio de halos por comunicacion (Sendrecv)."""
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    bloques = np.array_split(imagen, size, axis=0) if rank == 0 else None

    comm.Barrier()
    inicio = time.perf_counter()

    b = comm.scatter(bloques, root=0)        # cada proceso recibe su bloque de filas
    h, w, c = b.shape

    arriba = abajo = None
    # Pide al vecino de ARRIBA su ultima fila (y le envia la mia) en una sola operacion
    if rank > 0:
        arriba = np.empty((1, w, c), dtype=np.uint8)
        comm.Sendrecv(np.ascontiguousarray(b[0:1]), dest=rank - 1,
                      recvbuf=arriba, source=rank - 1)
    # Lo mismo con el vecino de ABAJO
    if rank < size - 1:
        abajo = np.empty((1, w, c), dtype=np.uint8)
        comm.Sendrecv(np.ascontiguousarray(b[-1:]), dest=rank + 1,
                      recvbuf=abajo, source=rank + 1)

    # Se arma el bloque extendido con las filas halo pegadas arriba/abajo
    ext = b
    ini = 0
    if arriba is not None:
        ext = np.vstack([arriba, ext]); ini = 1
    if abajo is not None:
        ext = np.vstack([ext, abajo])

    # Se procesan solo las filas reales (las halo solo dan contexto)
    local = _blur_3x3(ext, ini, ini + h)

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
        resultado, t = aplicar_desenfoque_secuencial(imagen)
        print(f"Tiempo total de ejecución Secuencial: {t:.6f} s")
        if ruta:
            import os
            from PIL import Image
            os.makedirs("resultados", exist_ok=True)
            Image.fromarray(resultado).save("resultados/resultado_blur.jpg")

    elif modo == "--mpi":
        resultado, t = aplicar_desenfoque_mpi(imagen)
        if rank == 0:
            print(f"Tiempo total de ejecución MPI: {t:.6f} s")
            if ruta:
                import os
                from PIL import Image
                os.makedirs("resultados", exist_ok=True)
                Image.fromarray(resultado).save("resultados/resultado_blur.jpg")