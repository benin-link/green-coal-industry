#!/usr/bin/env python3
"""
Détourage du fond blanc -> PNG transparent.
Usage:  python detourer.py "Bloc de Charbon.jpg"
Sortie: bloc-charbon.png  (fond 100% transparent, bords adoucis)

Principe :
  1. Flood-fill depuis les bords -> masque du VRAI fond (évite de trouer
     les reflets blancs sur le charbon lui-même).
  2. Alpha progressif sur la zone de transition (ombre douce -> dégradé).
  3. Décontamination : on retire la frange blanche restante sur le contour.
"""
import sys, os
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

SRC = sys.argv[1] if len(sys.argv) > 1 else "Bloc de Charbon.jpg"
DST = sys.argv[2] if len(sys.argv) > 2 else "bloc-charbon.png"

UPSCALE   = 2      # travaille en 2x pour des bords plus propres
TOL       = 60     # tolérance du flood-fill (distance au blanc)
SOFT_LO   = 58     # < = totalement opaque   (le charbon est très sombre)
SOFT_HI   = 118    # > = totalement transparent (mange l'ombre grise du studio)
FEATHER   = 0.9    # rayon de lissage de l'alpha (px)

im = Image.open(SRC).convert("RGB")
if UPSCALE > 1:
    im = im.resize((im.width * UPSCALE, im.height * UPSCALE), Image.LANCZOS)

arr = np.asarray(im).astype(np.float32)
lum = arr.max(axis=2)                       # canal le plus clair = détecte le blanc

# --- 1. masque des pixels "clairs" connectés au bord de l'image -------------
light = lum > (255 - TOL)
lab, n = ndimage.label(light)
border_ids = set(lab[0, :]) | set(lab[-1, :]) | set(lab[:, 0]) | set(lab[:, -1])
border_ids.discard(0)
bg = np.isin(lab, list(border_ids))

# on élargit largement pour capter toute l'ombre douce du studio autour du sujet
bg_zone = ndimage.binary_dilation(bg, iterations=14 * UPSCALE)

# --- 2. alpha progressif dans la zone de fond ------------------------------
alpha = np.full(lum.shape, 255.0, dtype=np.float32)
ramp = np.clip((lum - SOFT_LO) / (SOFT_HI - SOFT_LO), 0, 1)
alpha[bg_zone] = (1.0 - ramp[bg_zone]) * 255.0
alpha[bg] = 0.0                              # fond franc = 0

a_img = Image.fromarray(alpha.astype(np.uint8), "L")
a_img = a_img.filter(ImageFilter.GaussianBlur(FEATHER * UPSCALE))
alpha = np.asarray(a_img).astype(np.float32)

# --- 3. décontamination : on assombrit la frange blanche résiduelle ---------
edge = (alpha > 8) & (alpha < 240)
rgb = arr.copy()
if edge.any():
    inner = alpha >= 240
    if inner.any():
        mean_in = arr[inner].mean(axis=0)
    else:
        mean_in = np.array([25.0, 20.0, 18.0])
    k = (alpha[edge] / 255.0)[:, None]
    rgb[edge] = rgb[edge] * k + mean_in[None, :] * (1 - k)

out = np.dstack([rgb.clip(0, 255).astype(np.uint8), alpha.astype(np.uint8)])
res = Image.fromarray(out, "RGBA")

# --- 4. recadrage sur le sujet + retour à la taille d'origine --------------
bbox = res.getchannel("A").point(lambda v: 255 if v > 6 else 0).getbbox()
if bbox:
    pad = 4 * UPSCALE
    bbox = (max(0, bbox[0] - pad), max(0, bbox[1] - pad),
            min(res.width, bbox[2] + pad), min(res.height, bbox[3] + pad))
    res = res.crop(bbox)
if UPSCALE > 1:
    res = res.resize((res.width // UPSCALE, res.height // UPSCALE), Image.LANCZOS)

res.save(DST)
a = np.asarray(res)[:, :, 3]
print(f"OK -> {DST}  {res.size}  transparent: {(a == 0).mean()*100:.1f}%  opaque: {(a == 255).mean()*100:.1f}%")
