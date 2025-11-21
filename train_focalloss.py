###############################################
# FER TRAINING PIPELINE - VERSÃO COMPLETA OTIMIZADA
# Combina Transfer Learning + SE Blocks + Focal Loss + 
# Mixup/CutMix + Ensemble + TTA
###############################################

import os
import random
import numpy as np
import cv2
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
from torchvision.models import ResNet34_Weights
import albumentations as A
from albumentations.pytorch import ToTensorV2

###############################################################
# CONFIGURAÇÃO
###############################################################
DATASET_DIR_TRAIN = "FER/train"
DATASET_DIR_TEST  = "FER/test"
TARGET_PER_CLASS  = 3000
BATCH_SIZE = 64
EPOCHS = 50
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224
NUM_WORKERS = 4 if DEVICE == "cuda" else 0
NUM_MODELS = 3
ENSEMBLE_MODELS_DIR = "ensemble_models2"
os.makedirs(ENSEMBLE_MODELS_DIR, exist_ok=True)


###############################################################
# 1. FOCAL LOSS (Melhor que CrossEntropy para FER)
###############################################################
class FocalLoss(nn.Module):
    """Focal Loss para lidar com desbalanceamento e classes difíceis"""
    def __init__(self, alpha=1.0, gamma=2.0, label_smoothing=0.05):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(
            inputs, targets, 
            reduction='none',
            label_smoothing=self.label_smoothing
        )
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


###############################################################
# 2. MIXUP/CUTMIX CONTROLADO
###############################################################
def apply_augmentation(x, y, device='cuda'):
    """
    Aplica Mixup OU CutMix com probabilidade controlada
    Retorna: (x_mixed, y_a, y_b, lam), use_mix
    """
    prob = random.random()
    
    if prob < 0.25:  # 25% Mixup
        alpha = 0.2
        lam = np.random.beta(alpha, alpha)
        batch_size = x.size(0)
        index = torch.randperm(batch_size).to(device)
        
        mixed_x = lam * x + (1 - lam) * x[index]
        y_a, y_b = y, y[index]
        return (mixed_x, y_a, y_b, lam), True
        
    elif prob < 0.45:  # 20% CutMix
        alpha = 0.5
        lam = np.random.beta(alpha, alpha)
        batch_size = x.size(0)
        index = torch.randperm(batch_size).to(device)
        
        # CutMix
        W, H = x.size(2), x.size(3)
        cut_rat = np.sqrt(1. - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)
        
        cx = np.random.randint(W)
        cy = np.random.randint(H)
        
        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)
        
        x[:, :, bbx1:bbx2, bby1:bby2] = x[index, :, bbx1:bbx2, bby1:bby2]
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
        
        y_a, y_b = y, y[index]
        return (x, y_a, y_b, lam), True
        
    else:  # 55% sem augmentation adicional
        return (x, y, y, 1.0), False


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Loss para Mixup/CutMix"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


###############################################################
# 3. SQUEEZE-AND-EXCITATION BLOCK
###############################################################
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


###############################################################
# 4. MODELO RESNET34 + SE BLOCKS (OTIMIZADO)
###############################################################
class SEResNet34Improved(nn.Module):
    """ResNet34 + SE Blocks com dropout reduzido"""
    def __init__(self, num_classes=7, pretrained=True, dropout=0.3):
        super().__init__()
        
        if pretrained:
            resnet = models.resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
        else:
            resnet = models.resnet34(weights=None)
        
        # Backbone
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        
        # Layers com SE blocks
        self.layer1 = nn.Sequential(resnet.layer1, SEBlock(64))
        self.layer2 = nn.Sequential(resnet.layer2, SEBlock(128))
        self.layer3 = nn.Sequential(resnet.layer3, SEBlock(256))
        self.layer4 = nn.Sequential(resnet.layer4, SEBlock(512))
        
        self.avgpool = resnet.avgpool
        
        # Classificador com dropout reduzido
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),  # 0.3 (era 0.5)
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout * 0.5),  # 0.15 (era 0.25)
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        
        return x


###############################################################
# 5. AUGMENTATIONS AVANÇADAS
###############################################################
def get_train_transforms():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Affine(
            rotate=(-15, 15),
            scale=(0.85, 1.15),
            translate_percent={"x": (-0.1, 0.1), "y": (-0.1, 0.1)},
            p=0.5
        ),
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3),
            A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20),
        ], p=0.5),
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 7)),
            A.MedianBlur(blur_limit=5),
            A.MotionBlur(blur_limit=5),
        ], p=0.3),
        A.CoarseDropout(
            num_holes_range=(1, 3),
            hole_height_range=(10, 30),
            hole_width_range=(10, 30),
            p=0.3
        ),
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

def get_test_transforms():
    return A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])


###############################################################
# 6. DATASET
###############################################################
def balance_dataset(root_dir, target):
    classes = sorted(os.listdir(root_dir))
    
    print("\n=== CONTAGEM ORIGINAL ===")
    for c in classes:
        count = len(os.listdir(os.path.join(root_dir, c)))
        print(f"{c}: {count}")

    for c in classes:
        folder = os.path.join(root_dir, c)
        files = os.listdir(folder)
        if len(files) > target:
            keep = set(random.sample(files, target))
            for f in files:
                if f not in keep:
                    os.remove(os.path.join(folder, f))

    for c in classes:
        folder = os.path.join(root_dir, c)
        files = [f for f in os.listdir(folder) if not f.startswith("aug_")]
        current = len(os.listdir(folder))
        
        if current < target:
            need = target - current
            print(f"Gerando {need} amostras para {c}...")
            
            base_images = []
            for f in files[:min(100, len(files))]:
                img = cv2.imread(os.path.join(folder, f))
                if img is not None:
                    base_images.append((img, f))
            
            for i in range(need):
                if not base_images:
                    break
                img, base_name = random.choice(base_images)
                
                if random.random() > 0.5:
                    img = cv2.flip(img, 1)
                if random.random() > 0.7:
                    h, w = img.shape[:2]
                    angle = random.uniform(-15, 15)
                    M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1)
                    img = cv2.warpAffine(img, M, (w, h))
                
                cv2.imwrite(os.path.join(folder, f"aug_{i}_{base_name}"), img)

    print("\n=== CONTAGEM FINAL ===")
    for c in classes:
        count = len(os.listdir(os.path.join(root_dir, c)))
        print(f"{c}: {count}")
    print("\n✔ Dataset balanceado!\n")


class FERDataset(Dataset):
    def __init__(self, root, transforms=None):
        self.root = root
        self.classes = sorted(os.listdir(root))
        self.transforms = transforms
        self.samples = []

        for label, cls in enumerate(self.classes):
            folder = os.path.join(root, cls)
            for f in os.listdir(folder):
                if f.lower().endswith((".png", ".jpg", ".jpeg")):
                    self.samples.append((os.path.join(folder, f), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transforms:
            img = self.transforms(image=img)["image"]

        return img, torch.tensor(label, dtype=torch.long)


###############################################################
# 7. TREINAMENTO OTIMIZADO
###############################################################
def evaluate(model, dataloader, criterion, device):
    """Avaliação padrão - Retorna Loss e Accuracy"""
    model.eval()
    total_loss, total_acc = 0, 0

    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            total_loss += loss.item()
            total_acc += (out.argmax(1) == y).float().mean().item()

    return total_loss / len(dataloader), total_acc / len(dataloader)


def train_model_improved(model, train_loader, val_loader, 
                         device='cuda', epochs=50, model_id=0):
    """
    Loop de treinamento otimizado com:
    - Focal Loss
    - Mixup/CutMix controlado
    - LR reduzido
    - Gradient clipping
    - Critério de salvamento misto (Acc OU Loss)
    """
    
    # Loss function melhorada
    criterion = FocalLoss(alpha=1.0, gamma=2.0, label_smoothing=0.05)
    
    # Learning rate menor
    LR_INITIAL = 1e-4
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=LR_INITIAL, 
        weight_decay=1e-4
    )
    
    # Scheduler com warmup mais longo
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=LR_INITIAL,
        epochs=epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.4,  # 40% warmup
        div_factor=25,
        final_div_factor=1e4,
        anneal_strategy='cos'
    )
    
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))
    
    best_val_acc = 0.0
    best_val_loss = float('inf')
    patience_counter = 0
    patience = 10

    for epoch in range(epochs):
        model.train()
        running_loss, running_acc = 0, 0

        pbar = tqdm(train_loader, desc=f"Model {model_id+1} Epoch {epoch+1}/{epochs}")

        for i, (x, y) in enumerate(pbar):
            x, y = x.to(device), y.to(device)
            
            # Aplica augmentation controlado
            (x, y_a, y_b, lam), use_mix = apply_augmentation(x, y, device)
            
            optimizer.zero_grad()

            with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                out = model(x)
                
                if use_mix:
                    loss = mixup_criterion(criterion, out, y_a, y_b, lam)
                else:
                    loss = criterion(out, y)

            # Backward com gradient clipping
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += loss.item()
            running_acc += (out.argmax(1) == y).float().mean().item()

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{(out.argmax(1) == y).float().mean().item():.4f}',
                'lr': f'{optimizer.param_groups[0]["lr"]:.6f}'
            })
        
        # Validação
        avg_train_loss = running_loss / len(train_loader)
        avg_train_acc = running_acc / len(train_loader)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        print(f"\nEpoch {epoch+1}/{epochs}")
        print(f"Train Loss: {avg_train_loss:.4f} | Train Acc: {avg_train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

        # Critério misto para salvamento
        save_model = False
        
        if val_acc > best_val_acc:
            save_model = True
        elif val_acc == best_val_acc and val_loss < best_val_loss:
            save_model = True
        
        if save_model:
            best_val_acc = val_acc
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(ENSEMBLE_MODELS_DIR, f"model_{model_id}.pth"))
            print(f"✔ Modelo {model_id+1} salvo! Val Acc: {val_acc:.4f}, Val Loss: {val_loss:.4f}")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping para modelo {model_id+1}")
                break

    return model, best_val_acc


###############################################################
# 8. TEST-TIME AUGMENTATION (TTA)
###############################################################
def tta_predict(model, dataloader, device, n_tta=5):
    """
    Predição com Test-Time Augmentation (Horizontal flips)
    n_tta: número de augmentações (original + flips)
    """
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            batch_preds = []
            
            # Original
            batch_preds.append(F.softmax(model(x), dim=1))
            
            # Horizontal flips
            for _ in range(n_tta - 1):
                x_flip = torch.flip(x, dims=[3])
                batch_preds.append(F.softmax(model(x_flip), dim=1))
            
            # Média das predições
            avg_pred = torch.stack(batch_preds).mean(dim=0)
            all_preds.append(avg_pred.cpu())
            all_labels.append(y)
    
    all_preds = torch.cat(all_preds, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    
    return all_preds, all_labels.numpy()


###############################################################
# 9. ENSEMBLE PREDICTION COM TTA
###############################################################
def ensemble_predict_tta(models, dataloader, device, n_tta=5):
    """Votação por soft voting de múltiplos modelos COM TTA"""
    all_model_probs = []
    
    for model in models:
        avg_tta_probs, _ = tta_predict(model, dataloader, device, n_tta)
        all_model_probs.append(avg_tta_probs.cpu())
    
    # Média das probabilidades entre os modelos
    ensemble_probs = torch.stack(all_model_probs).mean(dim=0)
    return ensemble_probs.argmax(dim=1).numpy()


def evaluate_ensemble_tta(models, dataloader, classes, device, n_tta=5):
    """Avaliação final com ensemble + TTA"""
    y_true = []
    for _, y in dataloader:
        y_true.extend(y.numpy())
    
    y_pred = ensemble_predict_tta(models, dataloader, device, n_tta)
    
    # Matriz de confusão
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes)
    plt.title("Matriz de Confusão - Ensemble + TTA", fontsize=16, fontweight='bold')
    plt.ylabel("Real", fontsize=12)
    plt.xlabel("Predito", fontsize=12)
    plt.tight_layout()
    plt.savefig("confusion_matrix_ensemble_tta.png", dpi=300)
    plt.show()

    print("\n" + "="*70)
    print("RELATÓRIO FINAL - ENSEMBLE + TTA")
    print("="*70)
    print(classification_report(y_true, y_pred, target_names=classes))
    print("="*70)


###############################################################
# MAIN
###############################################################
if __name__ == "__main__":
    print(f"🚀 Iniciando treinamento COMPLETO OTIMIZADO")
    print(f"Device: {DEVICE}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Modelos no Ensemble: {NUM_MODELS}")
    print(f"Técnicas: Transfer Learning + SE Blocks + Focal Loss + ")
    print(f"          Mixup/CutMix Controlado + LR Scheduler + ")
    print(f"          Gradient Clipping + Ensemble + TTA\n")

    # Balanceamento (comente após primeira execução)
    # balance_dataset(DATASET_DIR_TRAIN, TARGET_PER_CLASS)

    # Datasets
    train_ds = FERDataset(DATASET_DIR_TRAIN, transforms=get_train_transforms())
    test_ds = FERDataset(DATASET_DIR_TEST, transforms=get_test_transforms())

    train_loader = DataLoader(
        train_ds, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda"),
        persistent_workers=(NUM_WORKERS > 0)
    )
    
    test_loader = DataLoader(
        test_ds, 
        batch_size=BATCH_SIZE, 
        shuffle=False, 
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda"),
        persistent_workers=(NUM_WORKERS > 0)
    )

    num_classes = len(train_ds.classes)
    
    # Treinar ensemble de modelos
    models_list = []
    accuracies = []
    
    for i in range(NUM_MODELS):
        print(f"\n{'='*70}")
        print(f"TREINANDO MODELO {i+1}/{NUM_MODELS}")
        print(f"{'='*70}\n")
        
        # Seed diferente para cada modelo
        torch.manual_seed(42 + i)
        np.random.seed(42 + i)
        random.seed(42 + i)
        
        model = SEResNet34Improved(num_classes=num_classes, pretrained=True, dropout=0.3).to(DEVICE)
        model, best_acc = train_model_improved(
            model, train_loader, test_loader, 
            device=DEVICE, epochs=EPOCHS, model_id=i
        )
        
        models_list.append(model)
        accuracies.append(best_acc)
        
        print(f"\n✔ Modelo {i+1} concluído! Best Val Acc: {best_acc:.4f}")

    # Carregar melhores pesos
    print("\n" + "="*70)
    print("CARREGANDO MELHORES MODELOS PARA ENSEMBLE + TTA")
    print("="*70)
    
    for i, model in enumerate(models_list):
        model_path = os.path.join(ENSEMBLE_MODELS_DIR, f"model_{i}.pth")
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        print(f"✔ Modelo {i+1} carregado (Val Acc: {accuracies[i]:.4f})")

    # Avaliação final com ensemble + TTA
    print("\n" + "="*70)
    print("AVALIAÇÃO FINAL - ENSEMBLE + TTA")
    print("="*70 + "\n")
    
    evaluate_ensemble_tta(models_list, test_loader, train_ds.classes, DEVICE, n_tta=5)
    
    print("\n🎉 PIPELINE COMPLETO FINALIZADO!")
    print(f"Acurácia média individual: {np.mean(accuracies):.4f}")
    print(f"Modelos salvos em: {ENSEMBLE_MODELS_DIR}/")
    
    print("\n" + "="*70)
    print("RESUMO DAS TÉCNICAS IMPLEMENTADAS:")
    print("="*70)
    print("✓ Focal Loss (alpha=1.0, gamma=2.0, label_smoothing=0.05)")
    print("✓ Mixup: 25% com alpha=0.2")
    print("✓ CutMix: 20% com alpha=0.5")
    print("✓ Learning Rate: 1e-4 com OneCycleLR")
    print("✓ Warmup: 40% das épocas")
    print("✓ Gradient Clipping: max_norm=1.0")
    print("✓ Dropout: 0.3 (reduzido de 0.5)")
    print("✓ SE Blocks em todas as camadas")
    print("✓ Transfer Learning (ImageNet)")
    print("✓ Ensemble de 3 modelos")
    print("✓ Test-Time Augmentation (TTA)")
    print("="*70)