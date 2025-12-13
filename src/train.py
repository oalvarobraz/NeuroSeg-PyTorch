import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import albumentations as A
from albumentations.pytorch import ToTensorV2
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.dataset import TumorDataset
from src.utils import get_data_dataframe, DiceLoss
from src.model import UNet
from tqdm import tqdm


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LEARNING_RATE = 1e-4
BATCH_SIZE = 16
NUM_EPOCHS = 30
IMAGE_HEIGHT = 256
IMAGE_WIDTH = 256
DATA_DIR = "data/raw/lgg-mri-segmentation/"


def get_transforms():
    train_transform = A.Compose([
        A.Resize(height=IMAGE_HEIGHT, width=IMAGE_WIDTH),
        A.Rotate(limit=35, p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.GaussNoise(p=0.1),
        A.Normalize(
            mean=[0.0, 0.0, 0.0],
            std=[1.0, 1.0, 1.0],
            max_pixel_value=255.0,
        ),
        ToTensorV2(), # Converte para Tensor do PyTorch (C, H, W)
    ])

    val_transform = A.Compose([
        A.Resize(height=IMAGE_HEIGHT, width=IMAGE_WIDTH),
        A.Normalize(
            mean=[0.0, 0.0, 0.0],
            std=[1.0, 1.0, 1.0],
            max_pixel_value=255.0
        ),
        ToTensorV2(),
    ])

    return train_transform, val_transform


def get_loaders(data_dir, batch_size, train_transform, val_transform, val_size=0.15, num_workers=2, pin_memory=True):
    df = get_data_dataframe(data_dir=data_dir)

    train_df, val_df = train_test_split(df, test_size=val_size, random_state=42)

    train_ds = TumorDataset(train_df, train_transform)
    val_ds = TumorDataset(val_df, val_transform)

    train_dataloader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
    val_dataloader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)

    return train_dataloader, val_dataloader

def check_dice_score(loader, model, device="cuda"):
    dice_score = 0
    model.eval()

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            
            preds = torch.sigmoid(model(x))
            preds = (preds > 0.5).float()
            
            dice_score += (2 * (preds * y).sum()) / ((preds + y).sum() + 1e-8)

    model.train()
    return dice_score / len(loader)

def check_accuracy(loader, model, device="cuda"):
    num_correct = 0
    num_pixels = 0
    model.eval()

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            preds = torch.sigmoid(model(x)) # Logits -> Probabilidade (0 a 1)
            preds = (preds > 0.5).float()   # Probabilidade -> Binário (0 ou 1)
            
            num_correct += (preds == y).sum()
            num_pixels += torch.numel(preds)

    accuracy = (num_correct / num_pixels) * 100
    model.train()
    return accuracy.item()

def train_fn(loader, val_loader, model, optimizer, loss_fn_bce, loss_fn_dice, scaler):
    loop = tqdm(loader)
    
    total_loss = 0
    model.train()

    for batch_idx, (data, targets) in enumerate(loop):
        data = data.to(DEVICE)
        targets = targets.float().to(DEVICE)

        with torch.amp.autocast('cuda'):
            predictions = model(data)
            loss1 = loss_fn_bce(predictions, targets)
            loss2 = loss_fn_dice(predictions, targets)
            loss = loss1 + loss2

        # Backward
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item()

        loop.set_postfix(loss=loss.item())
    
    return total_loss / len(loader)

if __name__ == '__main__':
    if not os.path.exists("saved_models"):
        os.makedirs("saved_models")

    train_transform, val_transform = get_transforms()
    
    train_loader, val_loader = get_loaders(
        DATA_DIR, 
        BATCH_SIZE, 
        train_transform, 
        val_transform
    )

    # Inicializar Modelo e Treinamento
    model = UNet(in_channels=3, out_channels=1).to(DEVICE)
    loss_fn_bce = nn.BCEWithLogitsLoss()
    loss_fn_dice = DiceLoss()
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.1, patience=3
    )

    scaler = torch.amp.GradScaler('cuda')

    best_dice = 0.0
    patience = 8
    patience_counter = 0

    print(f"Iniciando treinamento no dispositivo: {DEVICE}")

    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
        
        avg_loss = train_fn(train_loader, val_loader, model, optimizer, loss_fn_bce, loss_fn_dice, scaler)
        val_dice = check_dice_score(val_loader, model, device=DEVICE)

        scheduler.step(val_dice)
        
        print(f"Loss Médio: {avg_loss:.4f} | Val Dice Score: {val_dice:.4f}")
        print(f"LR Atual: {optimizer.param_groups[0]['lr']:.6f}")

        # Checkpoint e Early Stopping
        if val_dice > best_dice:
            best_dice = val_dice
            patience_counter = 0
            torch.save(model.state_dict(), "saved_models/best_model.pth")
            print(f"Modelo salvo! Novo Best Dice: {best_dice:.4f}")
        else:
            patience_counter += 1
            print(f"Sem melhoria. Patience: {patience_counter}/{patience}")
            
        if patience_counter >= patience:
            print("Early Stopping ativado. Parando treino.")
            break