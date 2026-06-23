# ─────────────────────────────────────────────────────────────
# Imagen base con CUDA 12.x: permite usar la GPU con CuPy.
# Si se ejecuta sin GPU, la parte GPU se desactiva sola (try/except)
# y siguen funcionando las versiones secuencial y MPI.
# ─────────────────────────────────────────────────────────────
FROM nvidia/cuda:12.2.0-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

# ── 1. Dependencias del sistema: Python, pip, MPICH y compilador ──
RUN apt-get update && apt-get install -y \
    python3 python3-pip python3-dev \
    mpich libmpich-dev \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Que "python" apunte a python3
RUN ln -sf /usr/bin/python3 /usr/bin/python

WORKDIR /app

# ── 2. Dependencias de Python ──
# mpi4py se compila desde fuente (--no-binary) para enlazarlo con MPICH.
# El resto (numpy, pillow, matplotlib, pandas, cupy) se instala normal.
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --no-binary mpi4py -r requirements.txt

# ── 3. Codigo del proyecto ──
COPY . .

# Genera la bateria de imagenes desde base_8k.jpg (si esta presente)
RUN python generar_imagenes.py || echo "Sin base_8k.jpg: genera las imagenes manualmente"

RUN mkdir -p resultados imagenes_prueba

# ── 4. Punto de entrada ──
# ENTRYPOINT fijo en python; el comando se puede sobreescribir al ejecutar.
ENTRYPOINT ["python"]
CMD ["main.py", "--seq", "imagenes_prueba/color_1080p.jpg"]