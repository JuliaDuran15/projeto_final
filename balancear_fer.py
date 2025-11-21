import os
import cv2
import random
import numpy as np

DATASET_DIR = "FER/train"
TARGET = 3000


###########################################
# AUGMENTAÇÕES MANUAIS COM OPENCV
###########################################

def aug_flip(img):
    return cv2.flip(img, 1)

def aug_rotate(img, angle=15):
    h, w = img.shape
    M = cv2.getRotationMatrix2D((w//2, h//2), random.uniform(-angle, angle), 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

def aug_zoom(img, zoom=0.1):
    h, w = img.shape
    zoom_factor = 1 + random.uniform(-zoom, zoom)
    nh, nw = int(h * zoom_factor), int(w * zoom_factor)
    resized = cv2.resize(img, (nw, nh))

    # Se maior, cortar
    if zoom_factor > 1:
        startx = (nw - w) // 2
        starty = (nh - h) // 2
        return resized[starty:starty+h, startx:startx+w]
    else:
        # Se menor, preencher bordas
        result = np.zeros((h, w), dtype=img.dtype)
        result[:nh, :nw] = resized
        return result

def aug_brightness(img):
    alpha = random.uniform(0.7, 1.3)
    beta  = random.randint(-20, 20)
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

def aug_blur(img):
    return cv2.GaussianBlur(img, (3,3), 0)

def random_augment(img):
    """Aplica entre 1 e 3 aumentações aleatórias"""
    augs = [aug_flip, aug_rotate, aug_zoom, aug_brightness, aug_blur]
    ops = random.sample(augs, random.randint(1, 3))
    for op in ops:
        img = op(img)
    return img


###########################################
# 1 — CONTAR IMAGENS
###########################################

classes = sorted(os.listdir(DATASET_DIR))

print("\n=== QUANTIDADES ORIGINAIS ===")
for c in classes:
    path = os.path.join(DATASET_DIR, c)
    print(c, len(os.listdir(path)))


###########################################
# 2 — UNDER-SAMPLING (diminuir classes grandes)
###########################################

for cls in classes:
    folder = os.path.join(DATASET_DIR, cls)
    files = os.listdir(folder)

    if len(files) > TARGET:
        print(f"[UNDER] Reduzindo {cls} de {len(files)} para {TARGET}")

        keep = set(random.sample(files, TARGET))
        for f in files:
            if f not in keep:
                os.remove(os.path.join(folder, f))


###########################################
# 3 — OVER-SAMPLING (aumentar classes pequenas)
###########################################

for cls in classes:
    folder = os.path.join(DATASET_DIR, cls)
    files = os.listdir(folder)

    if len(files) < TARGET:
        need = TARGET - len(files)
        print(f"[OVER] Aumentando {cls}: precisa de +{need}")

        for i in range(need):
            base = random.choice(files)
            p = os.path.join(folder, base)

            img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            augmented = random_augment(img)

            new_name = f"aug_{i}_{base}"
            cv2.imwrite(os.path.join(folder, new_name), augmented)


###########################################
# 4 — MOSTRAR RESULTADO FINAL
###########################################

print("\n=== QUANTIDADES FINAIS ===")
for c in classes:
    print(c, len(os.listdir(os.path.join(DATASET_DIR, c))))

print("\n✔ Balanceamento concluído com sucesso! (OpenCV only)")
