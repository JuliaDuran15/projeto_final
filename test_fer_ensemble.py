###############################################
# FER TEST - ENSEMBLE + TTA (Configurável)
# Testa os modelos treinados em imagens reais
###############################################

import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import random
import torchvision.models as models
from torchvision.models import ResNet34_Weights
from torchvision import transforms

##################################
# CONFIGURAÇÃO
##################################
ENSEMBLE_MODELS_DIR = "ensemble_models"
TEST_DIR = "test_images"
NUM_MODELS_AVAILABLE = 3  # Total de modelos disponíveis
USE_MODELS = 3  # ⚡ MUDE AQUI: 1 = apenas um modelo, 3 = ensemble completo
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224

# Labels FER2013
EMOTIONS = ["Raiva", "Nojo", "Medo", "Feliz", "Triste", "Surpresa", "Neutro"]

print(f"🚀 Sistema de Detecção de Emoções")
print(f"Device: {DEVICE}")
print(f"Usando: {USE_MODELS}/{NUM_MODELS_AVAILABLE} modelo(s)\n")

##################################
# SQUEEZE-AND-EXCITATION BLOCK
##################################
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


##################################
# MODELO SERESNET34
##################################
class SEResNet34Improved(nn.Module):
    def __init__(self, num_classes=7, pretrained=False, dropout=0.3):
        super().__init__()
        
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
        
        # Classificador
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout * 0.5),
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


##################################
# CARREGAR MODELOS
##################################
def load_ensemble_models(num_to_load=USE_MODELS):
    """Carrega os modelos (pode escolher quantos carregar)"""
    models_list = []
    
    print(f"📦 Carregando {num_to_load} modelo(s)...")
    for i in range(num_to_load):
        model_path = os.path.join(ENSEMBLE_MODELS_DIR, f"model_{i}.pth")
        
        if not os.path.exists(model_path):
            print(f"❌ Modelo {i} não encontrado: {model_path}")
            print(f"Execute o treinamento primeiro!")
            exit(1)
        
        model = SEResNet34Improved(num_classes=7, dropout=0.3).to(DEVICE)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.eval()
        models_list.append(model)
        print(f"✓ Modelo {i+1}/{num_to_load} carregado")
    
    print(f"\n✅ {num_to_load} modelo(s) carregado(s) com sucesso!\n")
    return models_list


##################################
# TTA (TEST-TIME AUGMENTATION)
##################################
def tta_predict_single(model, face_tensor, n_tta=5):
    """
    Aplica TTA em uma única imagem
    Retorna: probabilidades médias
    """
    batch_preds = []
    
    with torch.no_grad():
        # Original
        batch_preds.append(F.softmax(model(face_tensor), dim=1))
        
        # Horizontal flips
        for _ in range(n_tta - 1):
            face_flip = torch.flip(face_tensor, dims=[3])
            batch_preds.append(F.softmax(model(face_flip), dim=1))
    
    # Média das predições
    avg_pred = torch.stack(batch_preds).mean(dim=0)
    return avg_pred.cpu().numpy()[0]


##################################
# ENSEMBLE + TTA PREDICTION
##################################
def ensemble_tta_predict(models_list, face_tensor, n_tta=5):
    """
    Combina ensemble de modelos + TTA
    Retorna: probabilidades finais
    """
    all_probs = []
    
    for model in models_list:
        probs = tta_predict_single(model, face_tensor, n_tta)
        all_probs.append(probs)
    
    # Média entre os modelos
    final_probs = np.array(all_probs).mean(axis=0)
    return final_probs


##################################
# PRÉ-PROCESSAMENTO
##################################
def preprocess_face(face_gray):
    """
    Pré-processa o rosto para o modelo
    Converte de grayscale para RGB e aplica transformações
    """
    # Resize para IMG_SIZE x IMG_SIZE
    face_resized = cv2.resize(face_gray, (IMG_SIZE, IMG_SIZE))
    
    # Converte grayscale para RGB (3 canais)
    face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_GRAY2RGB)
    
    # Normalização ImageNet
    face_normalized = face_rgb.astype("float32") / 255.0
    
    # Aplica transformação
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    face_tensor = transform(face_normalized).unsqueeze(0).to(DEVICE)
    return face_tensor


##################################
# DETECTOR DE ROSTO
##################################
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

##################################
# FUNÇÃO DE SELEÇÃO DE IMAGEM
##################################
def list_images():
    """Lista todas as imagens disponíveis"""
    if not os.path.exists(TEST_DIR):
        print(f"❌ Pasta '{TEST_DIR}' não encontrada!")
        print(f"Crie a pasta e adicione imagens para testar.")
        exit(1)
    
    files = [f for f in os.listdir(TEST_DIR) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
    
    if not files:
        print(f"❌ Nenhuma imagem encontrada em '{TEST_DIR}/'")
        print(f"Adicione imagens (.jpg, .png, .jpeg) para testar.")
        exit(1)
    
    return sorted(files)


def get_random_image():
    """Seleciona uma imagem aleatória dentro de test_images/"""
    files = list_images()
    chosen = random.choice(files)
    return os.path.join(TEST_DIR, chosen)


def choose_image():
    """Permite ao usuário escolher uma imagem da lista"""
    files = list_images()
    
    print("\n" + "="*70)
    print("IMAGENS DISPONÍVEIS:")
    print("="*70)
    
    for i, filename in enumerate(files, 1):
        print(f"{i:3d}. {filename}")
    
    print("="*70)
    print(f"  0. [ALEATÓRIO] Escolher imagem aleatória")
    print("="*70)
    
    while True:
        try:
            choice = input(f"\nEscolha uma imagem (0-{len(files)}): ").strip()
            
            if not choice:
                continue
            
            idx = int(choice)
            
            if idx == 0:
                # Aleatório
                chosen = random.choice(files)
                print(f"🎲 Imagem aleatória selecionada: {chosen}")
                return os.path.join(TEST_DIR, chosen)
            elif 1 <= idx <= len(files):
                chosen = files[idx - 1]
                print(f"✓ Selecionado: {chosen}")
                return os.path.join(TEST_DIR, chosen)
            else:
                print(f"❌ Número inválido! Escolha entre 0 e {len(files)}")
        except ValueError:
            print("❌ Digite um número válido!")
        except KeyboardInterrupt:
            print("\n\n⚠ Cancelado pelo usuário")
            exit(0)


##################################
# VISUALIZAÇÃO COMPACTA E LIMPA
##################################
def draw_results(frame, x, y, w, h, emotion, conf, probs):
    """Desenha resultados de forma compacta e elegante"""
    # Retângulo fino ao redor do rosto
    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 1)
    
    # Calcula posição do texto (acima do rosto)
    label = f"{emotion} {conf:.0f}%"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1
    
    # Tamanho do texto para criar fundo
    (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    
    # Fundo semi-transparente para o texto
    text_x = x
    text_y = y - 8
    
    # Ajusta se o texto sair da imagem
    if text_y < text_height + 5:
        text_y = y + h + text_height + 5
    
    # Desenha retângulo de fundo
    cv2.rectangle(frame, 
                  (text_x, text_y - text_height - 3), 
                  (text_x + text_width + 4, text_y + 3), 
                  (0, 255, 0), -1)
    
    # Texto da emoção
    cv2.putText(frame, label, (text_x + 2, text_y), 
                font, font_scale, (0, 0, 0), thickness)
    
    return frame


##################################
# LOOP DE TESTE PRINCIPAL
##################################
def main():
    # Carrega modelos
    models_list = load_ensemble_models()
    
    print("="*70)
    print("INSTRUÇÕES:")
    print("="*70)
    print("• Pressione qualquer tecla para próxima imagem")
    print("• Pressione 'q' para sair")
    print("• Pressione 's' para salvar a imagem com detecção")
    print("• Pressione '+' para ampliar a visualização")
    print("• Pressione '-' para diminuir a visualização")
    print("="*70 + "\n")
    
    img_counter = 0
    zoom_scale = 1.0  # Escala de zoom
    
    while True:
        img_path = get_random_image()
        print(f"\n{'='*70}")
        print(f"Testando: {os.path.basename(img_path)}")
        print(f"{'='*70}")
        
        # Carrega imagem
        frame = cv2.imread(img_path)
        if frame is None:
            print("❌ Erro ao carregar imagem.")
            continue
        
        # Guarda dimensões originais
        original_height, original_width = frame.shape[:2]
        print(f"Dimensões originais: {original_width}x{original_height}")
        
        # Se imagem for muito pequena (como 48x48), amplia para processamento
        min_size = 200
        if original_width < min_size or original_height < min_size:
            scale_factor = max(min_size / original_width, min_size / original_height)
            new_width = int(original_width * scale_factor)
            new_height = int(original_height * scale_factor)
            frame = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
            print(f"⚠ Imagem pequena ampliada para: {new_width}x{new_height}")
        
        # Redimensiona se for muito grande para caber no monitor
        height, width = frame.shape[:2]
        max_width = 1000
        max_height = 700
        
        if width > max_width or height > max_height:
            scale_w = max_width / width if width > max_width else 1
            scale_h = max_height / height if height > max_height else 1
            scale = min(scale_w, scale_h)
            
            new_width = int(width * scale)
            new_height = int(height * scale)
            frame = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
            print(f"🖥 Imagem redimensionada para: {new_width}x{new_height}")
        
        # Converte para grayscale para detector de rosto
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detecta rostos
        faces = face_detector.detectMultiScale(gray, 1.2, 5)
        
        if len(faces) == 0:
            print("⚠ Nenhum rosto detectado!")
            cv2.putText(frame, "Nenhum rosto detectado", (50, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imshow("Resultado", frame)
            key = cv2.waitKey(0)
            if key == ord("q"):
                break
            continue
        
        print(f"✓ {len(faces)} rosto(s) detectado(s)")
        
        # Processa cada rosto
        for i, (x, y, w, h) in enumerate(faces):
            face_gray = gray[y:y+h, x:x+w]
            
            # Pré-processamento
            face_tensor = preprocess_face(face_gray)
            
            # Predição com Ensemble + TTA
            print(f"\n>> Processando rosto {i+1}/{len(faces)}...")
            probs = ensemble_tta_predict(models_list, face_tensor, n_tta=5)
            
            pred = np.argmax(probs)
            emotion = EMOTIONS[pred]
            conf = probs[pred] * 100
            
            print(f"\n🎯 Emoção detectada: {emotion} ({conf:.1f}%)")
            print("\n📊 Probabilidades completas:")
            for e, p in zip(EMOTIONS, probs):
                bar = "█" * int(p * 50)
                print(f"   {e:10s}: {bar:50s} {p*100:5.1f}%")
            
            # Desenha resultados
            frame = draw_results(frame, x, y, w, h, emotion, conf, probs)
        
        # Loop de visualização com controle de zoom
        while True:
            # Aplica zoom
            display_frame = frame.copy()
            if zoom_scale != 1.0:
                new_w = int(frame.shape[1] * zoom_scale)
                new_h = int(frame.shape[0] * zoom_scale)
                display_frame = cv2.resize(display_frame, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            
            # Adiciona informação de zoom no canto
            zoom_text = f"Zoom: {zoom_scale:.1f}x"
            cv2.putText(display_frame, zoom_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(display_frame, zoom_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
            
            # Exibe resultado
            cv2.imshow("Resultado", display_frame)
            
            key = cv2.waitKey(0)
            
            if key == ord("q"):
                cv2.destroyAllWindows()
                print("\n>> Saindo...")
                return
            elif key == ord("s"):
                output_path = f"resultado_{img_counter:03d}.jpg"
                cv2.imwrite(output_path, display_frame)
                print(f"💾 Imagem salva: {output_path}")
                img_counter += 1
            elif key == ord("+") or key == ord("="):
                zoom_scale = min(zoom_scale + 0.5, 5.0)
                print(f"🔍 Zoom: {zoom_scale:.1f}x")
            elif key == ord("-") or key == ord("_"):
                zoom_scale = max(zoom_scale - 0.5, 0.5)
                print(f"🔍 Zoom: {zoom_scale:.1f}x")
            else:
                # Próxima imagem
                break
    
    cv2.destroyAllWindows()
    print("\n✅ Finalizado!")


##################################
# MODO WEBCAM (OPCIONAL)
##################################
def test_webcam():
    """Testa com webcam em tempo real"""
    models_list = load_ensemble_models()
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Não foi possível abrir a webcam")
        return
    
    print("\n🎥 Modo Webcam ativado!")
    print("Pressione 'q' para sair\n")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detecta rostos a cada 5 frames (para performance)
        if frame_count % 5 == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(gray, 1.2, 5)
            
            for (x, y, w, h) in faces:
                face_gray = gray[y:y+h, x:x+w]
                face_tensor = preprocess_face(face_gray)
                
                # Usa TTA reduzido para tempo real (n_tta=3)
                probs = ensemble_tta_predict(models_list, face_tensor, n_tta=3)
                
                pred = np.argmax(probs)
                emotion = EMOTIONS[pred]
                conf = probs[pred] * 100
                
                frame = draw_results(frame, x, y, w, h, emotion, conf, probs)
        
        cv2.imshow("Webcam", frame)
        
        frame_count += 1
        
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("\n✅ Webcam finalizada!")


##################################
# EXECUÇÃO
##################################
if __name__ == "__main__":
    print("\n" + "="*70)
    print("ESCOLHA O MODO:")
    print("="*70)
    print("1. Testar com imagens aleatórias (padrão)")
    print("2. Testar com webcam (tempo real)")
    print("="*70)
    
    try:
        choice = input("\nDigite sua escolha (1 ou 2) [padrão: 1]: ").strip()
        
        if choice == "2":
            test_webcam()
        else:
            main()
    except KeyboardInterrupt:
        print("\n\n⚠ Interrompido pelo usuário")
    except Exception as e:
        print(f"\n❌ Erro: {e}")
        import traceback
        traceback.print_exc()