"""
escala_grises.py
Convierte una imagen RGB a escala de grises con la formula de luminancia:
    Y = 0.299*R + 0.587*G + 0.114*B

Dos modalidades:
  - Secuencial: un proceso recorre toda la imagen.
  - MPI: la imagen se reparte por filas (scatter), cada proceso convierte
    su bloque y se recombina (gather).

Cada pixel se convierte de forma independiente, sin
mirar a sus vecinos.

Uso:
    python filtros/escala_grises.py --seq imagenes_prueba/color_4k.jpg
    mpiexec -n 4 python filtros/escala_grises.py --mpi imagenes_prueba/color_4k.jpg
"""
import sys
import time
import numpy as np
from mpi4py import MPI


def transformar_escala_grises_secuencial(imagen_rgb):
    """Version secuencial: aplica la luminancia a toda la imagen de una vez."""
    inicio = time.perf_counter()
    R = imagen_rgb[:, :, 0]
    G = imagen_rgb[:, :, 1]
    B = imagen_rgb[:, :, 2]
    gris = (0.299 * R + 0.587 * G + 0.114 * B).astype(np.uint8)
    return gris, time.perf_counter() - inicio


def transformar_escala_grises_mpi(imagen_rgb):
    """Version distribuida (scatter/gather, sin halos)."""
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # El proceso raiz divide la imagen en bloques de filas
    bloques = np.array_split(imagen_rgb, size, axis=0) if rank == 0 else None

    # Barrera: todos parten del mismo instante antes de cronometrar
    comm.Barrier()
    inicio = time.perf_counter()

    mi_bloque = comm.scatter(bloques, root=0)        # cada proceso recibe su parte
    R = mi_bloque[:, :, 0]
    G = mi_bloque[:, :, 1]
    B = mi_bloque[:, :, 2]
    mi_gris = (0.299 * R + 0.587 * G + 0.114 * B).astype(np.uint8)

    bloques_gris = comm.gather(mi_gris, root=0)       # se recombina en el raiz
    duracion = time.perf_counter() - inicio

    if rank == 0:
        return np.vstack(bloques_gris), duracion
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
        resultado, t = transformar_escala_grises_secuencial(imagen)
        print(f"Tiempo total de ejecución Secuencial: {t:.6f} s")
        if ruta:
            import os
            from PIL import Image
            os.makedirs("resultados", exist_ok=True)
            Image.fromarray(resultado).save("resultados/resultado_gris.jpg")

    elif modo == "--mpi":
        resultado, t = transformar_escala_grises_mpi(imagen)
        if rank == 0:
            print(f"Tiempo total de ejecución MPI: {t:.6f} s")
            if ruta:
                import os
                from PIL import Image
                os.makedirs("resultados", exist_ok=True)
                Image.fromarray(resultado).save("resultados/resultado_gris.jpg")