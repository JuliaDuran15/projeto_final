

## 📌 Sobre o Projeto

Este projeto implementa um **pipeline completo, otimizado e automatizado** para **Reconhecimento de Emoções Faciais (FER)** usando Deep Learning.

Ele combina:

* **Transfer Learning (ResNet34 + ImageNet)**
* **SE Blocks (Squeeze-and-Excitation)**
* **Focal Loss + Label Smoothing**
* **Mixup e CutMix avançados**
* **Augmentations Albumentations**
* **OneCycleLR + Long Warmup**
* **Gradient Clipping**
* **Ensemble de 3 modelos**
* **Test-Time Augmentation (TTA)**

O objetivo é atingir alta robustez e estabilidade para classificação de emoções em imagens faciais.

---

## 📂 Estrutura do Projeto

```
PROJETO_FER/
│
├── ensemble_models2/
│      ├── model_0.pth
│      ├── model_1.pth
│      └── model_2.pth
│
├── balancear_fer.py
├── download.py
├── fix_dataset.py
├── setup_fer.bat
├── test_fer_ensemble.py
└── train_focalloss.py
```

---

# 🚀 1. Instalação Automática (Setup)

O script **setup_fer.bat** realiza automaticamente:

✔ Verifica se o Python existe, confere se a versão é 3.10.11 -> dá aviso

✔ Criação do ambiente virtual

✔ Instalação das dependências

✔ Verificação do `kaggle.json`

✔ Download do dataset FER2013

✔ Extração e organização das pastas


## ▶ Como rodar:

 Configurar o Kaggle

Para usar o download automático:

1. Baixe seu `kaggle.json` em
   [https://www.kaggle.com/account](https://www.kaggle.com/account)

2. Coloque em:

```
%USERPROFILE%\.kaggle\kaggle.json
```

3. Rode o setup.

---

Abra o terminal no diretório do projeto:

```
setup_fer.bat
```

Após completar, o ambiente estará pronto.

---

# 📥 2. Preparando o Dataset

Após o setup, execute:

1. **Fixar o formato dos arquivos**

```
python fix_dataset.py
```

2. **Balancear dataset para TARGET_PER_CLASS = 3000**

```
python balancear_fer.py
```


---


# 🧠 3. Treinamento

O treino completo com ensemble é feito pelo arquivo principal:

```
python train_focalloss.py
```

O pipeline executa automaticamente:

* Treino dos 3 modelos
* Salvamento do melhor checkpoint de cada um
* Aplicação de Mixup/CutMix
* SE-ResNet34 customizado
* OneCycleLR com warmup de 40%
* Gradient clipping

Os pesos são salvos em:

```
ensemble_models2/
```

---

# 🔍 4. Teste com Ensemble + TTA

Depois de treinar:

```
python test_fer_ensemble.py
```

Ele executa:

* Carregamento dos 3 modelos salvos
* Test-Time Augmentation (5 variações por imagem)
* Soft-Voting do ensemble
* Matriz de confusão gerada em PNG
* Classification Report completo

---

# 🧰 5. Técnicas Avançadas Implementadas

### ✓ **ResNet34 + SE Blocks**

Adiciona Squeeze-and-Excitation em todas as camadas:

* layer1 → SE(64)
* layer2 → SE(128)
* layer3 → SE(256)
* layer4 → SE(512)

### ✓ **Focal Loss**

Configuração:

```
alpha = 1.0
gamma = 2.0
label_smoothing = 0.05
```

Melhora classes difíceis e reduz overfitting.

### ✓ **Mixup (25%)**

```
alpha = 0.2
```

### ✓ **CutMix (20%)**

```
alpha = 0.5
```

### ✓ **Augmentations Albumentations**

* Affine
* Brightness/Contrast
* Hue/Saturation
* Gaussian Blur / Motion Blur
* CoarseDropout
* Resize + Normalize

### ✓ **OneCycleLR com warmup 40%**

### ✓ **Gradient Clipping**

```
max_norm = 1.0
```

### ✓ **Dropout reduzido (0.3 → 0.15 na FC)**

### ✓ **Ensemble de 3 modelos**

Soft-voting das probabilidades.

### ✓ **Test-Time Augmentation**

Predição média de:

* imagem original
* * 4 flips horizontais

---

# 📊 6. Resultados Esperados

O pipeline normalmente produz:

* **Estabilidade entre diferentes seeds**
* **Ensemble produzindo 2–4% de melhoria geral**
* **Matriz de confusão gerada automaticamente**

---

# ⚙ 7. Requisitos

* Windows 10/11
* Python 3.1.11 
* GPU NVIDIA recomendada (CUDA ativo automaticamente)

Dependências principais:

```
torch
torchvision
numpy
opencv-python
albumentations
scikit-learn
matplotlib
seaborn
tqdm
pillow
```

---

## 📥 Download Alternativo

Você pode baixar e organizar o dataset manualmente:

```
python download.py
```
---

# 🤝 Contribuições

Pull requests são bem-vindos!
Sugestões de melhoria podem ser enviadas via Issues.

---

# 📜 Licença

Este projeto está sob a licença MIT.

