import os
import cv2
import shutil

ROOT = "FER/train"

##############################################
# 1. REMOVER PASTAS DENTRO DAS CLASSES
##############################################
print("Limpando subpastas...")

for cls in os.listdir(ROOT):
    folder = os.path.join(ROOT, cls)

    # ignora arquivos que nao sao pastas
    if not os.path.isdir(folder):
        continue

    for item in os.listdir(folder):
        path = os.path.join(folder, item)

        # se for diretório → DELETA (NÃO DEVERIA EXISTIR)
        if os.path.isdir(path):
            print("Removendo subpasta:", path)
            shutil.rmtree(path)

print("✔ Subpastas removidas\n")

##############################################
# 2. REMOVER ARQUIVOS SEM EXTENSÃO / EXTENSÃO ERRADA
##############################################
print("Limpando arquivos com extensao inválida...")

VALID = (".jpg", ".jpeg", ".png")

for cls in os.listdir(ROOT):
    folder = os.path.join(ROOT, cls)
    for f in os.listdir(folder):
        p = os.path.join(folder, f)

        # somente arquivos
        if not os.path.isfile(p):
            print("Removendo item que não é arquivo:", p)
            os.remove(p)
            continue

        # checar extensão
        if not f.lower().endswith(VALID):
            print("Removendo arquivo inválido:", p)
            os.remove(p)

print("✔ Arquivos inválidos removidos\n")

##############################################
# 3. REMOVER IMAGENS CORROMPIDAS (rápido)
##############################################
print("Verificando imagens corrompidas (pode levar 20–40s)...")

for cls in os.listdir(ROOT):
    folder = os.path.join(ROOT, cls)
    for f in os.listdir(folder):
        p = os.path.join(folder, f)

        img = cv2.imread(p)
        if img is None or img.size == 0:
            print("Removendo imagem corrompida:", p)
            os.remove(p)

print("\n✔ Dataset final limpo!")
