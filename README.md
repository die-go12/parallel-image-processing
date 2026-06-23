# Procesamiento de Imágenes en CPU y GPU

Implementación y análisis comparativo de tres operaciones de procesamiento de
imágenes —**escala de grises**, **desenfoque** y **detección de bordes**—
ejecutadas en tres modalidades: **secuencial**, **paralela en CPU con MPI** y
**paralela en GPU con CUDA (CuPy)**.

El objetivo no es solo implementar los filtros, sino **medir y comparar** cómo
cambia su rendimiento al pasar de una ejecución secuencial a una distribuida y a
una acelerada por GPU, con imágenes de distintos tamaños.

> Proyecto del curso de **Computación Paralela y Distribuida**.

---

## 1. Demostración visual

A partir de una misma imagen de entrada, cada filtro produce un resultado distinto:

| Original | Escala de grises | Desenfoque | Detección de bordes |
|:--------:|:----------------:|:----------:|:-------------------:|
| ![](assets/ejemplo_original.jpg) | ![](assets/ejemplo_grises.jpg) | ![](assets/ejemplo_blur.jpg) | ![](assets/ejemplo_bordes.jpg) |

---

## 2. Las operaciones, paso a paso

### Escala de grises
Convierte una imagen a color en blanco y negro, combinando los tres canales según
cuánto aporta cada uno al brillo que percibe el ojo humano.

```
Imagen RGB  ─►  Y = 0.299·R + 0.587·G + 0.114·B  ─►  Imagen en gris
```

Cada píxel se calcula **de forma independiente**, sin mirar a sus vecinos. Por eso,
en la versión MPI, no hace falta comunicación entre procesos: basta repartir la
imagen (`scatter`) y recombinar el resultado (`gather`).

### Desenfoque (box blur 3×3)
Suaviza la imagen reemplazando cada píxel por el **promedio de su vecindad de 3×3**.

```
Para cada píxel  ─►  promedio de sus 9 vecinos (ventana 3×3)  ─►  píxel suavizado
```

Como necesita a los vecinos, en MPI cada proceso debe pedir la fila del borde a sus
procesos vecinos (el **halo**), mediante comunicación con `Sendrecv`.

### Detección de bordes (Sobel)
Resalta los **contornos** de los objetos midiendo dónde cambia bruscamente el brillo
entre píxeles vecinos.

```
Gris  ─►  gradientes Gx y Gy (kernels Sobel)  ─►  magnitud √(Gx²+Gy²)  ─►  bordes
```

También requiere intercambio de halos en MPI. Internamente usa `int32` para evitar
el desbordamiento numérico de `Gx² + Gy²`.

---

## 3. Las tres modalidades

| Modalidad | Cómo procesa la imagen | Tecnología |
|-----------|------------------------|------------|
| **Secuencial** | Un solo núcleo recorre toda la imagen. Es la línea base. | NumPy |
| **MPI** | La imagen se divide en franjas de filas y varios procesos trabajan a la vez. | mpi4py + MPICH |
| **GPU** | Los miles de núcleos de la tarjeta procesan todos los píxeles en paralelo. | CuPy (CUDA) |

El **mismo código de cada filtro** se ejecuta en las tres modalidades, lo que permite
una comparación justa.

---

## 4. Batería de pruebas

Todas las pruebas parten de **una sola imagen** reescalada a 6 resoluciones en
proporción 16:9. Así, la **única variable** que cambia entre pruebas es la cantidad
de píxeles, lo que permite analizar la escalabilidad de forma limpia:

![](assets/escalera.png)

| Resolución | Dimensiones | Megapíxeles |
|------------|-------------|-------------|
| 480p  | 854×480   | ~0.4 MP |
| 720p  | 1280×720  | ~0.9 MP |
| 1080p | 1920×1080 | ~2.1 MP |
| 1440p | 2560×1440 | ~3.7 MP |
| 4K    | 3840×2160 | ~8.3 MP |
| 8K    | 7680×4320 | ~33 MP  |

---

## 5. Resultados

### Tiempo de ejecución vs tamaño
Las tres modalidades, por operación (escala logarítmica porque la GPU es órdenes de
magnitud más rápida):

![](assets/1_tiempos.png)

### Aceleración (speedup) de la GPU
La GPU acelera el desenfoque hasta **~25.000×** frente al secuencial, y su ventaja
**crece con el tamaño** de la imagen. Las operaciones ya vectorizadas (grises, bordes)
muestran aceleraciones más modestas (10–40×), lo que confirma que **no todas las
operaciones se benefician igual del paralelismo**.

![](assets/2_speedup_gpu.png)

### Aceleración (speedup) del MPI
La versión MPI queda **por debajo de 1** (más lenta que la secuencial) en el entorno
de pruebas: el costo de repartir los datos y comunicar los halos supera la ganancia
del paralelismo, debido al número limitado de núcleos disponibles. La línea roja
marca el umbral de "sin ganancia".

![](assets/3_speedup_mpi.png)

---

## 6. Estructura del proyecto

```
parallel-image-processing/
├── filtros/
│   ├── escala_grises.py      # secuencial + MPI (sin halo)
│   ├── desenfoque.py         # secuencial + MPI (halo con Sendrecv)
│   ├── deteccion_bordes.py   # secuencial + MPI (halo con Sendrecv)
│   └── filtros_cuda.py       # GPU con CuPy
├── imagenes_prueba/          # imágenes de entrada (incluye base_8k.jpg)
├── resultados/               # salidas y gráficos generados
├── assets/                   # imágenes para este README
├── generar_imagenes.py       # genera la escalera desde una imagen maestra
├── main.py                   # script maestro (--seq / --mpi / --cuda)
├── evaluar_rendimiento.py    # pruebas comparativas -> comparativa.csv
├── generar_graficos.py       # genera los gráficos desde el CSV
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## 7. Requisitos

- Python 3.10+
- MPICH (`sudo apt install mpich libmpich-dev`)
- GPU NVIDIA con CUDA 12.x (solo para la versión GPU)
- Dependencias de Python: `pip install -r requirements.txt`

---

## 8. Uso paso a paso

**1. Generar la batería de imágenes** (a partir de una imagen maestra 8K):
```bash
python generar_imagenes.py                 # usa imagenes_prueba/base_8k.jpg
python generar_imagenes.py otra_imagen.jpg # o cualquier otra imagen
```

**2. Ejecutar los filtros** en la modalidad deseada:
```bash
python main.py --seq  imagenes_prueba/color_4k.jpg            # secuencial
mpiexec -n 4 python main.py --mpi imagenes_prueba/color_4k.jpg # MPI (4 procesos)
python main.py --cuda imagenes_prueba/color_4k.jpg            # GPU
```

**3. Correr las pruebas comparativas** (mide seq vs MPI vs GPU en todos los tamaños):
```bash
python evaluar_rendimiento.py     # genera resultados/comparativa.csv
```

**4. Generar los gráficos** a partir de los resultados:
```bash
python generar_graficos.py        # genera resultados/graficos/*.png
```

---

## 9. Ejecución con Docker

La imagen está publicada en Docker Hub, lista para descargar y ejecutar en
cualquier máquina Linux.

### Descargar la imagen publicada
```bash
docker pull diego12125/parallel-image-processing:latest
```

### (Alternativa) Construir la imagen localmente
```bash
docker build -t diego12125/parallel-image-processing .
```

### Ejecutar las tres modalidades
```bash
# Secuencial (cualquier máquina)
docker run --rm diego12125/parallel-image-processing \
    main.py --seq imagenes_prueba/color_4k.jpg

# MPI con 4 procesos (se sobreescribe el entrypoint a mpiexec)
docker run --rm --entrypoint mpiexec diego12125/parallel-image-processing \
    -n 4 python main.py --mpi imagenes_prueba/color_4k.jpg

# GPU (requiere máquina con GPU NVIDIA y el flag --gpus all)
docker run --rm --gpus all diego12125/parallel-image-processing \
    main.py --cuda imagenes_prueba/color_4k.jpg
```

### Comparación completa (las 3 modalidades en todos los tamaños)
```bash
# El volumen -v conserva el CSV y los gráficos en el host
docker run --rm --gpus all -v "$(pwd)/resultados:/app/resultados" \
    diego12125/parallel-image-processing evaluar_rendimiento.py
```

> **Nota para Windows:** en CMD, reemplaza `$(pwd)` por `%cd%`. El resto de los
> comandos es idéntico.


---

## 10. Decisiones técnicas y retos resueltos

- **Intercambio de halos por comunicación (`Sendrecv`)** en desenfoque y bordes,
  evitando el *deadlock* clásico de `Recv`/`Send` bloqueantes (donde todos los
  procesos esperan recibir y ninguno llega a enviar).
- **`int32` en Sobel**: evita el desbordamiento de `Gx² + Gy²`, que con `int16`
  producía valores `NaN` y artefactos negros en los bordes más marcados.
- **Warm-up y sincronización en GPU**: la primera ejecución (compilación de kernels)
  se descarta, y se sincroniza el dispositivo antes de medir, ya que las operaciones
  en GPU son asíncronas.
- **Medición robusta**: las operaciones de muy corta duración se repiten y se toma el
  tiempo mínimo, para reducir el ruido de medición del sistema.
- **MPICH en lugar de OpenMPI**: mejor comportamiento en contenedores (no requiere
  `--allow-run-as-root`) y arranque más estable.

---

## 11. Autores

- **Integrante 1** — Escala de grises y desenfoque (secuencial + MPI)
- **Integrante 2** — Detección de bordes (secuencial + MPI)
- **Integrante 3** — Filtros en GPU con CuPy, pruebas comparativas y análisis