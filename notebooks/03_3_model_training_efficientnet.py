import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, multilabel_confusion_matrix
import albumentations as A
from albumentations.pytorch import ToTensorV2
import pandas as pd
import cv2
import numpy as np
import random
import os
import glob
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# Tắt đa luồng OpenCV để tránh deadlock
cv2.setNumThreads(0)

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
set_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Thiết bị đang dùng:", device)

# 1. TỰ ĐỘNG TÌM ĐƯỜNG DẪN DỮ LIỆU
train_csv_paths = glob.glob("/kaggle/input/**/train.csv", recursive=True)
valid_paths = [p for p in train_csv_paths if "dataset_split" in p]
if not valid_paths:
    raise FileNotFoundError("Không tìm thấy dữ liệu! Vui lòng kiểm tra lại dataset.")
BASE = os.path.dirname(os.path.dirname(valid_paths[0]))

PROC = "/kaggle/working/processed" # Thay bằng đường dẫn tương đối nếu chạy local
CHECKPOINT_PATH = "/kaggle/working/checkpoint_efficientnet.pth"
BEST_MODEL_PATH = "/kaggle/working/mo_hinh_efficientnet_tot_nhat.pth"

# Xoa checkpoint cu neu chay lai tu dau
if os.path.exists(CHECKPOINT_PATH):
    os.remove(CHECKPOINT_PATH)

df_train = pd.read_csv(f"{BASE}/train/train.csv")
df_val   = pd.read_csv(f"{BASE}/val/val.csv")

class DRDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df; self.img_dir = img_dir; self.transform = transform
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = f"{self.img_dir}/{row['image_id']}.jpg"
        img = cv2.imread(img_path)
        if img is None: raise FileNotFoundError(f"Khong doc duoc anh: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        label = int(row["DR_ICDR"])
        if self.transform: img = self.transform(image=img)["image"]
        return img, label

train_transform = A.Compose([
    A.Resize(384, 384), A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.3), A.RandomRotate90(p=0.3),
    A.Affine(scale=(0.9, 1.1), translate_percent=0.05, rotate=15, p=0.5),
    A.ColorJitter(brightness=0.2, contrast=0.2, p=0.3),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), ToTensorV2()
])
val_transform = A.Compose([
    A.Resize(384, 384), A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), ToTensorV2()
])

train_dataset = DRDataset(df_train, f"{PROC}/train", train_transform)
val_dataset   = DRDataset(df_val,   f"{PROC}/val",   val_transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
val_loader   = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

# ==================== 2. HUẤN LUYỆN ====================
y_train = df_train["DR_ICDR"].values
weights = compute_class_weight(class_weight="balanced", classes=np.array([0,1,2,3,4]), y=y_train)
class_weights = torch.tensor(weights, dtype=torch.float32).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)

model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 5)
model = model.to(device)

EPOCHS = 30
optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
scaler = torch.amp.GradScaler('cuda')

start_epoch, best_acc, patience, patience_counter = 1, 0.0, 5, 0

def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for imgs, labels in tqdm(loader, desc="Train"):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        with torch.amp.autocast('cuda'):
            outputs = model(imgs)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * imgs.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total

@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    for imgs, labels in tqdm(loader, desc="Eval"):
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * imgs.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total

if __name__ == "__main__":
    print("Bắt đầu huấn luyện EfficientNet-B0...")
    for epoch in range(start_epoch, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS}")
        tl, ta = train_one_epoch(model, train_loader, criterion, optimizer)
        vl, va = evaluate(model, val_loader, criterion)
        
        scheduler.step()
        print(f"Train Loss: {tl:.4f} | Train Acc: {ta:.4f} | Val Loss: {vl:.4f} | Val Acc: {va:.4f}")

        if va > best_acc:
            best_acc = va; patience_counter = 0
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(f" -> Đã lưu mô hình tốt nhất (Val Acc: {best_acc:.4f})")
        else:
            patience_counter += 1
            print(f" -> Không cải thiện (Patience: {patience_counter}/{patience})")

        checkpoint = {
            'epoch': epoch, 'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(), 'scheduler_state_dict': scheduler.state_dict(),
            'scaler_state_dict': scaler.state_dict(), 'best_acc': best_acc, 'patience_counter': patience_counter
        }
        torch.save(checkpoint, CHECKPOINT_PATH)

        if patience_counter >= patience:
            print(f"\nEarly stopping tại epoch {epoch}")
            break

    # ==================== 3. ĐÁNH GIÁ ====================
    print("\nĐang tải mô hình tốt nhất để đánh giá...")
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

    df_test = pd.read_csv(f"{BASE}/test/test.csv")
    test_dataset = DRDataset(df_test, f"{PROC}/test", val_transform)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in tqdm(test_loader, desc="Đang dự đoán Test"):
            imgs = imgs.to(device)
            preds = model(imgs).argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    class_names = ["0 Khong co", "1 Nhe", "2 Trung binh", "3 Nang", "4 Tang sinh"]
    print("\n" + "=" * 60 + "\nBÁO CÁO PHÂN LOẠI EFFICIENTNET-B0\n" + "=" * 60)
    
    report_dict = classification_report(all_labels, all_preds, target_names=class_names, zero_division=0, digits=4, output_dict=True)
    print(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0, digits=4))

    mcm = multilabel_confusion_matrix(all_labels, all_preds)
    data_fp_fn = []
    for i in range(5):
        tn, fp, fn, tp = mcm[i].ravel()
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        data_fp_fn.append({"Muc do benh": class_names[i], "True Positive": tp, "False Positive (FP)": fp, "False Negative (FN)": fn, "True Negative": tn, "Specificity": f"{spec:.4f}"})

    df_fp_fn = pd.DataFrame(data_fp_fn)
    print("\nBẢNG PHÂN TÍCH LỖI FP/FN:\n", df_fp_fn.to_string(index=False))

    # Lưu CSV
    report_df = pd.DataFrame(report_dict).transpose()
    report_df.to_csv("/kaggle/working/classification_report_efficientnet.csv")
    df_fp_fn.to_csv("/kaggle/working/fp_fn_analysis_efficientnet.csv", index=False)

    # Vẽ Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["0", "1", "2", "3", "4"], yticklabels=["0", "1", "2", "3", "4"])
    plt.title("Confusion Matrix EfficientNet - Test Set", fontweight="bold")
    plt.tight_layout()
    plt.savefig("/kaggle/working/confusion_matrix_efficientnet.png", dpi=150)
    plt.close('all')

    # Vẽ biểu đồ FP/FN
    ax = df_fp_fn.plot(x="Muc do benh", y=["False Positive (FP)", "False Negative (FN)"], 
                       kind="bar", figsize=(10, 5), color=["#ff9999", "#66b3ff"])
    plt.title("So sanh so ca FP va FN - EfficientNet", fontweight="bold")
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    ax.get_figure().savefig("/kaggle/working/fp_fn_chart_efficientnet.png", dpi=150)
    plt.close('all')

    print("\n=> Đã xuất 2 file CSV và 2 file ảnh kết quả thành công!")
