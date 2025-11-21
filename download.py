import os
import zipfile
import shutil

# Verifica se o Kaggle está configurado
kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")
if not os.path.exists(kaggle_json):
    raise FileNotFoundError(
        "ERRO: kaggle.json não encontrado!\n"
        "Siga estes passos:\n"
        "1. Vá em https://www.kaggle.com/account\n"
        "2. Vá em API\n"
        "3. Clique em Create New API Token\n"
        "4. Coloque o arquivo kaggle.json em C:\\Users\\SEU_USUARIO\\.kaggle\\"
    )

print("✔ Kaggle configurado corretamente!")

# Nome do dataset
DATASET = "msambare/fer2013"

# Baixar usando kaggle API
print("\n📥 Baixando FER2013 do Kaggle...")
os.system(f"kaggle datasets download -d {DATASET} --force")

# O Kaggle salva como fer2013.zip
ZIP_FILE = "fer2013.zip"

if not os.path.exists(ZIP_FILE):
    raise FileNotFoundError("ERRO: fer2013.zip não foi baixado. Verifique sua internet.")

print("✔ Download concluído!")

print("\n📦 Extraindo...")
with zipfile.ZipFile(ZIP_FILE, "r") as zip_ref:
    zip_ref.extractall("FER_temp")

print("✔ Extraído!")

# Organizando pastas
if os.path.exists("FER"):
    shutil.rmtree("FER")

os.makedirs("FER/train", exist_ok=True)
os.makedirs("FER/test", exist_ok=True)

print("\n📂 Organizando estrutura...")

shutil.move("FER_temp/train", "FER/train")
shutil.move("FER_temp/test", "FER/test")

# Limpeza
shutil.rmtree("FER_temp")
os.remove("fer2013.zip")

print("\n=======================================")
print("✔ Dataset FER organizado em ./FER/")
print("✔ Estrutura pronta para treinamento!")
print("=======================================")
