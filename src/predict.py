import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
import argparse

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.model import UNet

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_HEIGHT = 256
IMAGE_WIDTH = 256
MODEL_PATH = "saved_models/best_model.pth"

def load_model():
    print(f"Carregando modelo de {MODEL_PATH} no dispositivo {DEVICE}...")
    model = UNet(in_channels=3, out_channels=1).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    return model

def predict_single_image(image_path, model):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Imagem não encontrada: {image_path}")
    
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    original_img = image.copy()

    transform = A.Compose([
        A.Resize(height=IMAGE_HEIGHT, width=IMAGE_WIDTH),
        A.Normalize(
            mean=[0.0, 0.0, 0.0],
            std=[1.0, 1.0, 1.0],
            max_pixel_value=255.0,
        ),
        ToTensorV2(),
    ])
    
    augmented = transform(image=image)
    img_tensor = augmented["image"].unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()

    pred_mask = preds[0].squeeze().cpu().numpy()
    
    pred_mask = cv2.resize(
        pred_mask, 
        (original_img.shape[1], original_img.shape[0]), 
        interpolation=cv2.INTER_NEAREST
    )

    return original_img, pred_mask

def plot_result(original, mask, save_path="resultado_segmentacao.png"):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
    
    ax1.imshow(original)
    ax1.set_title("Imagem Original")
    ax1.axis("off")
    
    ax2.imshow(mask, cmap="gray")
    ax2.set_title("Máscara Predita (IA)")
    ax2.axis("off")
    
    ax3.imshow(original)
    ax3.imshow(mask, cmap="Reds", alpha=0.4) 
    ax3.set_title("Sobreposição (Overlay)")
    ax3.axis("off")
    
    plt.tight_layout()
    #plt.show()
    plt.savefig(save_path)
    print(f"Resultado salvo em: {save_path}")
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Inferência de Segmentação de Tumores com U-Net')
    parser.add_argument('--image', type=str, required=True, help='Caminho para o arquivo da imagem (ex: data/teste.tif)')
    
    args = parser.parse_args()
    
    if os.path.exists(args.image):
        try:
            net = load_model()
            img, result_mask = predict_single_image(args.image, net)
            plot_result(img, result_mask)
        except Exception as e:
            print(f"Ocorreu um erro durante a predição: {e}")
    else:
        print(f"Erro: O arquivo '{args.image}' não foi encontrado.")