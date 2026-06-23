"""
filtros_cuda.py
Version en GPU (CUDA) de las 3 operaciones, usando CuPy.

Cada funcion mide el tiempo separando 3 fases:
  - subir   : transferir la imagen de la RAM (host) a la GPU (device)
  - computo : la operacion en si, dentro de la GPU
  - bajar   : traer el resultado de la GPU de vuelta a la RAM

Esta separacion es clave: en imagenes chicas, mover los datos puede costar
mas que procesarlos. Por eso se mide cada parte por separado.

Incluye deteccion automatica de GPU: si no hay GPU NVIDIA, avisa y no se
ejecuta (esto permite que la imagen Docker corra en cualquier maquina).

Uso:
    python filtros/filtros_cuda.py imagenes_prueba/color_4k.jpg
"""
import sys
import time
import numpy as np
from PIL import Image

# Deteccion de GPU: si no hay CUDA, GPU_DISPONIBLE queda en False
try:
    import cupy as cp
    GPU_DISPONIBLE = cp.cuda.runtime.getDeviceCount() > 0
except Exception:
    GPU_DISPONIBLE = False


def _sync():
    """Espera a que la GPU termine todo el trabajo pendiente.
    Imprescindible para medir tiempos reales: las operaciones en GPU son
    asincronas, asi que sin esto el cronometro daria un tiempo falso (casi 0)."""
    cp.cuda.runtime.deviceSynchronize()


def _tiempos(t0, t1, t2, t3):
    return {"subir": t1 - t0, "computo": t2 - t1,
            "bajar": t3 - t2, "total": t3 - t0}


def grises_gpu(imagen_rgb):
    """Escala de grises en GPU (formula de luminancia)."""
    _sync(); t0 = time.perf_counter()
    g = cp.asarray(imagen_rgb)                       # subir host -> GPU
    _sync(); t1 = time.perf_counter()
    r = (0.299 * g[:, :, 0] + 0.587 * g[:, :, 1] + 0.114 * g[:, :, 2]).astype(cp.uint8)
    _sync(); t2 = time.perf_counter()
    out = cp.asnumpy(r)                              # bajar GPU -> host
    _sync(); t3 = time.perf_counter()
    return out, _tiempos(t0, t1, t2, t3)


def desenfoque_gpu(imagen_rgb):
    """Desenfoque 3x3 en GPU (promedio por canal)."""
    from cupyx.scipy.ndimage import uniform_filter
    _sync(); t0 = time.perf_counter()
    g = cp.asarray(imagen_rgb).astype(cp.float32)
    _sync(); t1 = time.perf_counter()
    r = uniform_filter(g, size=(3, 3, 1), mode="nearest").astype(cp.uint8)
    _sync(); t2 = time.perf_counter()
    out = cp.asnumpy(r)
    _sync(); t3 = time.perf_counter()
    return out, _tiempos(t0, t1, t2, t3)


def bordes_gpu(imagen_rgb):
    """Deteccion de bordes (Sobel) en GPU. int32 evita el desborde."""
    _sync(); t0 = time.perf_counter()
    g = cp.asarray(imagen_rgb)
    _sync(); t1 = time.perf_counter()
    gris = (0.299 * g[:, :, 0] + 0.587 * g[:, :, 1] + 0.114 * g[:, :, 2]).astype(cp.int32)
    p = cp.pad(gris, 1, mode="edge")
    gx = (-p[:-2, :-2] + p[:-2, 2:] - 2 * p[1:-1, :-2] + 2 * p[1:-1, 2:]
          - p[2:, :-2] + p[2:, 2:])
    gy = (-p[:-2, :-2] - 2 * p[:-2, 1:-1] - p[:-2, 2:]
          + p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:])
    r = cp.clip(cp.sqrt(gx ** 2 + gy ** 2), 0, 255).astype(cp.uint8)
    _sync(); t2 = time.perf_counter()
    out = cp.asnumpy(r)
    _sync(); t3 = time.perf_counter()
    return out, _tiempos(t0, t1, t2, t3)


if __name__ == "__main__":
    if not GPU_DISPONIBLE:
        print("[AVISO] No se detecto una GPU NVIDIA con CUDA.")
        print("        Esta version (CuPy) solo corre con GPU. Usa --seq o --mpi.")
        sys.exit(0)

    ruta = sys.argv[1] if len(sys.argv) > 1 else None
    imagen = (np.array(Image.open(ruta).convert("RGB")) if ruta
              else np.random.randint(0, 256, (400, 600, 3), dtype=np.uint8))

    print(f"[GPU] {cp.cuda.runtime.getDeviceProperties(0)['name'].decode()} | imagen {imagen.shape}")

    import os
    os.makedirs("resultados", exist_ok=True)

    operaciones = [
        ("Escala de grises", grises_gpu,     "resultados/resultado_gris_gpu.jpg"),
        ("Desenfoque 3x3",   desenfoque_gpu, "resultados/resultado_blur_gpu.jpg"),
        ("Deteccion bordes", bordes_gpu,     "resultados/resultado_bordes_gpu.jpg"),
    ]
    for nombre, funcion, salida in operaciones:
        funcion(imagen)                      # warm-up: compila kernels (se descarta)
        resultado, t = funcion(imagen)       # medicion real (GPU ya caliente)
        Image.fromarray(resultado).save(salida)
        print(f"\n--- {nombre} (GPU) ---")
        print(f"  subir   host->GPU : {t['subir']:.6f} s")
        print(f"  computo en GPU    : {t['computo']:.6f} s")
        print(f"  bajar   GPU->host : {t['bajar']:.6f} s")
        print(f"  total             : {t['total']:.6f} s")