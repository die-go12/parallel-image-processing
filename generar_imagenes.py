"""
generar_imagenes.py
Genera la bateria de imagenes de prueba en distintas resoluciones a partir
de UNA imagen de origen cualquiera.

- Recorta la imagen al centro a proporcion 16:9 (acepta cualquier proporcion).
- Ajusta a cada resolucion de la escalera.
- Parametrizable: acepta cualquier imagen como entrada.

Uso:
    python generar_imagenes.py                          # usa imagenes_prueba/base_8k.jpg
    python generar_imagenes.py ruta/a/otra_imagen.jpg   # usa la imagen indicada
"""
import os
import sys
from PIL import Image

CARPETA = "imagenes_prueba"

RESOLUCIONES = {
    "480p":  (854, 480),
    "720p":  (1280, 720),
    "1080p": (1920, 1080),
    "1440p": (2560, 1440),
    "4k":    (3840, 2160),
    "8k":    (7680, 4320),
}


def recortar_16_9(img):
    """Recorta al centro a proporcion 16:9, sin deformar la imagen."""
    w, h = img.size
    ratio = 16 / 9
    if w / h > ratio:                       # muy ancha -> recorta a los lados
        nw = int(h * ratio); left = (w - nw) // 2
        return img.crop((left, 0, left + nw, h))
    else:                                   # muy alta -> recorta arriba/abajo
        nh = int(w / ratio); top = (h - nh) // 2
        return img.crop((0, top, w, top + nh))


def main():
    origen = sys.argv[1] if len(sys.argv) > 1 else os.path.join(CARPETA, "base_8k.jpg")
    if not os.path.exists(origen):
        raise FileNotFoundError(f"No se encontro la imagen de origen: '{origen}'")

    os.makedirs(CARPETA, exist_ok=True)
    img = Image.open(origen).convert("RGB")
    print(f"Origen: {origen}  ({img.size[0]}x{img.size[1]})")

    img = recortar_16_9(img)
    print(f"Recortada a 16:9: {img.size[0]}x{img.size[1]}")

    for nombre, (w, h) in RESOLUCIONES.items():
        salida = os.path.join(CARPETA, f"color_{nombre}.jpg")
        img.resize((w, h), Image.LANCZOS).save(salida, quality=95)
        print(f"  {nombre:6s} -> {w}x{h}  ({salida})")

    print("\nListo. 6 imagenes de prueba generadas.")


if __name__ == "__main__":
    main()