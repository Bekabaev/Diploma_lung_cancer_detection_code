# 
# Cell 1 
!pip install -q SimpleITK albumentations segmentation-models-pytorch

# 
# cell 2
import os
import gc
import random
import numpy as np
import pandas as pd
import cv2
import SimpleITK as sitk
from glob import glob
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.cuda.amp import autocast, GradScaler

import albumentations as A
from albumentations.pytorch import ToTensorV2
from scipy import ndimage

import segmentation_models_pytorch as smp

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

LUNA16_PATH = '/kaggle/input/datasets/baoluu22022004/luna16/luna16/luna16'
ANNOTATIONS_PATH = '/kaggle/input/datasets/baoluu22022004/luna16/luna16/luna16/annotations.csv'
OUTPUT_PATH = '/kaggle/working/unet_v3'

os.makedirs(f'{OUTPUT_PATH}/dataset/images', exist_ok=True)
os.makedirs(f'{OUTPUT_PATH}/dataset/masks', exist_ok=True)

IMG_SIZE = 512
BATCH_SIZE = 8
EPOCHS = 80
LR = 3e-4

print(f"Device: {DEVICE}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# 
# cell 3
def find_mhd_files(luna_path):
    mhd_files = {}
    for pattern in [f"{luna_path}/*.mhd", f"{luna_path}/**/*.mhd",
                    f"{luna_path}/subset*/*.mhd", f"{luna_path}/subset*/subset*/*.mhd"]:
        found = glob(pattern, recursive=True)
        if found:
            for p in found:
                uid = os.path.basename(p).replace('.mhd', '')
                if os.path.exists(p.replace('.mhd', '.raw')):
                    mhd_files[uid] = p
            break
    return mhd_files

def load_ct_scan(mhd_path):
    ct = sitk.ReadImage(mhd_path)
    return sitk.GetArrayFromImage(ct), np.array(ct.GetOrigin()), np.array(ct.GetSpacing())

def world_to_voxel(world_coord, origin, spacing):
    return ((world_coord - origin) / spacing).astype(int)

def normalize_hu(image, min_hu=-1000, max_hu=400):
    image = np.clip(image, min_hu, max_hu)
    return ((image - min_hu) / (max_hu - min_hu) * 255).astype(np.uint8)

def create_nodule_mask(shape, cx, cy, diameter_pix):
    mask = np.zeros(shape, dtype=np.uint8)
    radius = max(int(diameter_pix / 2 * 1.2), 3)
    cv2.circle(mask, (int(cx), int(cy)), radius, 1, -1)
    return mask


mhd_files = find_mhd_files(LUNA16_PATH)
annotations = pd.read_csv(ANNOTATIONS_PATH)
print(f"Found {len(mhd_files)} scans, {len(annotations)} nodules")

SLICE_RANGE = 1          # ±1 adjacent slice per nodule
NEG_RATIO = 0.3          # 30% negative (empty) slices added

uids = [uid for uid in annotations['seriesuid'].unique() if uid in mhd_files]
random.shuffle(uids)

n = len(uids)
train_uids = set(uids[:int(n*0.7)])
val_uids = set(uids[int(n*0.7):int(n*0.85)])
test_uids = set(uids[int(n*0.85):])

dataset_info = []
stats = {'train': 0, 'val': 0, 'test': 0, 'failed': 0}

for uid in tqdm(uids, desc="Building dataset"):
    split = 'train' if uid in train_uids else ('val' if uid in val_uids else 'test')
    try:
        ct_array, origin, spacing = load_ct_scan(mhd_files[uid])
    except Exception:
        stats['failed'] += 1
        continue

    h_orig, w_orig = ct_array.shape[1], ct_array.shape[2]
    scale_x = IMG_SIZE / w_orig
    scale_y = IMG_SIZE / h_orig

    scan_nodules = annotations[annotations['seriesuid'] == uid]
    slice_data = {}
    positive_z = set()

    for _, nod in scan_nodules.iterrows():
        vc = world_to_voxel(np.array([nod['coordX'], nod['coordY'], nod['coordZ']]), origin, spacing)
        z_center = int(vc[2])
        radius_mm = nod['diameter_mm'] / 2
        for z_off in range(-SLICE_RANGE, SLICE_RANGE + 1):
            z = z_center + z_off
            if z < 0 or z >= ct_array.shape[0]:
                continue
            dist = abs(z_off) * spacing[2]
            if dist >= radius_mm:
                continue
            slice_r_mm = np.sqrt(max(radius_mm**2 - dist**2, 0))
            slice_d_pix = (slice_r_mm * 2) / spacing[0]
            slice_data.setdefault(z, []).append({
                'x': vc[0], 'y': vc[1], 'diameter_pix': slice_d_pix
            })
            positive_z.add(z)

    # Save positive slices
    for z, nods in slice_data.items():
        img = cv2.resize(normalize_hu(ct_array[z]), (IMG_SIZE, IMG_SIZE))
        mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
        for nd in nods:
            mask = np.maximum(mask, create_nodule_mask(
                (IMG_SIZE, IMG_SIZE),
                nd['x']*scale_x, nd['y']*scale_y, nd['diameter_pix']*scale_x))

        filename = f"{uid[:20].replace('.','_')}_z{z:04d}"
        cv2.imwrite(f"{OUTPUT_PATH}/dataset/images/{filename}.png", img)
        cv2.imwrite(f"{OUTPUT_PATH}/dataset/masks/{filename}.png", mask * 255)
        dataset_info.append({'filename': filename, 'split': split, 'uid': uid,
                             'slice': z, 'has_nodule': 1})
        stats[split] += 1

    # Add negative slices (empty ones far from any nodule)
    num_neg = max(1, int(len(slice_data) * NEG_RATIO))
    candidate_z = [z for z in range(ct_array.shape[0])
                   if all(abs(z - pz) > 5 for pz in positive_z)]
    if candidate_z:
        chosen = random.sample(candidate_z, min(num_neg, len(candidate_z)))
        for z in chosen:
            img = cv2.resize(normalize_hu(ct_array[z]), (IMG_SIZE, IMG_SIZE))
            mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
            filename = f"{uid[:20].replace('.','_')}_z{z:04d}_neg"
            cv2.imwrite(f"{OUTPUT_PATH}/dataset/images/{filename}.png", img)
            cv2.imwrite(f"{OUTPUT_PATH}/dataset/masks/{filename}.png", mask)
            dataset_info.append({'filename': filename, 'split': split, 'uid': uid,
                                 'slice': z, 'has_nodule': 0})
            stats[split] += 1

df_info = pd.DataFrame(dataset_info)
df_info.to_csv(f'{OUTPUT_PATH}/dataset/dataset_info.csv', index=False)

print(f"\n✓ Done. Train:{stats['train']}, Val:{stats['val']}, Test:{stats['test']}, Failed:{stats['failed']}")
print(f"  Positive: {df_info['has_nodule'].sum()}, Negative: {(df_info['has_nodule']==0).sum()}")

# 
# cell 4
class LungNoduleDataset(Dataset):
    def __init__(self, df, images_dir, masks_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        filename = self.df.loc[idx, 'filename']
        image = cv2.imread(f"{self.images_dir}/{filename}.png", cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(f"{self.masks_dir}/{filename}.png", cv2.IMREAD_GRAYSCALE)

        image = image.astype(np.float32) / 255.0
        mask = (mask > 127).astype(np.float32)

        if self.transform:
            out = self.transform(image=image, mask=mask)
            image = out['image']
            mask = out['mask']
        else:
            image = torch.from_numpy(image).unsqueeze(0)
            mask = torch.from_numpy(mask)

        if mask.dim() == 2:
            mask = mask.unsqueeze(0)
        return image, mask


train_tf = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=20, p=0.5),
    A.ElasticTransform(alpha=1, sigma=50, p=0.3),
    A.GaussNoise(var_limit=(0.001, 0.01), p=0.3),
    A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),
    ToTensorV2()
])
val_tf = A.Compose([ToTensorV2()])

df_info = pd.read_csv(f'{OUTPUT_PATH}/dataset/dataset_info.csv')
train_df = df_info[df_info['split']=='train'].reset_index(drop=True)
val_df = df_info[df_info['split']=='val'].reset_index(drop=True)
test_df = df_info[df_info['split']=='test'].reset_index(drop=True)
print(f"Train:{len(train_df)}, Val:{len(val_df)}, Test:{len(test_df)}")

train_ds = LungNoduleDataset(train_df, f'{OUTPUT_PATH}/dataset/images',
                              f'{OUTPUT_PATH}/dataset/masks', transform=train_tf)
val_ds = LungNoduleDataset(val_df, f'{OUTPUT_PATH}/dataset/images',
                            f'{OUTPUT_PATH}/dataset/masks', transform=val_tf)
test_ds = LungNoduleDataset(test_df, f'{OUTPUT_PATH}/dataset/images',
                             f'{OUTPUT_PATH}/dataset/masks', transform=val_tf)

# Weighted sampler: oversample positives 2x
weights = np.where(train_df['has_nodule']==1, 2.0, 1.0)
sampler = WeightedRandomSampler(weights, num_samples=len(train_df), replacement=True)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

img, msk = next(iter(train_loader))
print(f"✓ Image: {img.shape}, Mask: {msk.shape}")

# 
# cell 5
def build_model(arch='unet', encoder='resnet34'):
    if arch == 'unet':
        model = smp.Unet(
            encoder_name=encoder,
            encoder_weights='imagenet',
            in_channels=1,
            classes=1,
        )
    elif arch == 'unet++':
        model = smp.UnetPlusPlus(
            encoder_name=encoder,
            encoder_weights='imagenet',
            in_channels=1,
            classes=1,
        )
    return model

model = build_model('unet', 'resnet34').to(DEVICE)
print(f"✓ Model: U-Net with ResNet34 encoder")
print(f"  Params: {sum(p.numel() for p in model.parameters()):,}")

# Quick shape test
with torch.no_grad():
    out = model(torch.randn(1, 1, IMG_SIZE, IMG_SIZE).to(DEVICE))
    print(f"  Output shape: {out.shape}")

# 
# cell 6
class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth
    def forward(self, pred, target):
        pred = torch.sigmoid(pred).view(-1)
        target = target.view(-1)
        inter = (pred * target).sum()
        return 1 - (2. * inter + self.smooth) / (pred.sum() + target.sum() + self.smooth)


class TverskyLoss(nn.Module):
    """Like Dice but penalizes false negatives more (good for small objects)."""
    def __init__(self, alpha=0.3, beta=0.7, smooth=1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
    def forward(self, pred, target):
        pred = torch.sigmoid(pred).view(-1)
        target = target.view(-1)
        tp = (pred * target).sum()
        fp = (pred * (1 - target)).sum()
        fn = ((1 - pred) * target).sum()
        return 1 - (tp + self.smooth) / (tp + self.alpha*fp + self.beta*fn + self.smooth)


class CombinedLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.dice = DiceLoss()
        self.tversky = TverskyLoss(alpha=0.3, beta=0.7)
        self.bce = nn.BCEWithLogitsLoss()
    def forward(self, pred, target):
        return 0.4 * self.dice(pred, target) + 0.4 * self.tversky(pred, target) + 0.2 * self.bce(pred, target)


def dice_score(pred, target, threshold=0.5, smooth=1.0):
    pred = (torch.sigmoid(pred) > threshold).float().view(-1)
    target = target.view(-1)
    inter = (pred * target).sum()
    return ((2. * inter + smooth) / (pred.sum() + target.sum() + smooth)).item()


def iou_score(pred, target, threshold=0.5, smooth=1.0):
    pred = (torch.sigmoid(pred) > threshold).float().view(-1)
    target = target.view(-1)
    inter = (pred * target).sum()
    union = pred.sum() + target.sum() - inter
    return ((inter + smooth) / (union + smooth)).item()


print("✓ Losses and metrics ready")

# 
# cell 7
def train_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    total_loss, total_dice = 0.0, 0.0
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad()
        with autocast():
            outputs = model(images)
            loss = criterion(outputs, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        total_dice += dice_score(outputs, masks)

    return total_loss / len(loader), total_dice / len(loader)


def validate(model, loader, criterion, device):
    model.eval()
    total_loss, total_dice, total_iou = 0.0, 0.0, 0.0
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, masks)
            total_loss += loss.item()
            total_dice += dice_score(outputs, masks)
            total_iou += iou_score(outputs, masks)
    n = len(loader)
    return total_loss/n, total_dice/n, total_iou/n


print("✓ Train/validate functions ready")

# 
# cell 8
torch.cuda.empty_cache()
gc.collect()

model = build_model('unet', 'resnet34').to(DEVICE)
model_name = "UNet_ResNet34"

criterion = CombinedLoss()
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
scaler = GradScaler()

best_dice = 0.0
patience = 15
patience_counter = 0

history = {'train_loss':[], 'train_dice':[], 'val_loss':[], 'val_dice':[], 'val_iou':[]}

for epoch in range(EPOCHS):
    train_loss, train_dice = train_epoch(model, train_loader, criterion, optimizer, scaler, DEVICE)
    val_loss, val_dice, val_iou = validate(model, val_loader, criterion, DEVICE)
    scheduler.step()

    history['train_loss'].append(train_loss)
    history['train_dice'].append(train_dice)
    history['val_loss'].append(val_loss)
    history['val_dice'].append(val_dice)
    history['val_iou'].append(val_iou)

    lr_now = optimizer.param_groups[0]['lr']
    print(f"Epoch {epoch+1:3d}/{EPOCHS} [lr={lr_now:.2e}] | "
          f"Train L={train_loss:.4f} D={train_dice:.4f} | "
          f"Val L={val_loss:.4f} D={val_dice:.4f} IoU={val_iou:.4f}")

    if val_dice > best_dice:
        best_dice = val_dice
        torch.save(model.state_dict(), f'{OUTPUT_PATH}/{model_name}_best.pth')
        print(f"  ✓ saved (best Dice: {best_dice:.4f})")
        patience_counter = 0
    else:
        patience_counter += 1

    if patience_counter >= patience:
        print(f"\nEarly stop at epoch {epoch+1}")
        break

print(f"\n{'='*50}\nBest val Dice: {best_dice:.4f}")

# 
# cell 9
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].plot(history['train_loss'], label='Train')
axes[0].plot(history['val_loss'], label='Val')
axes[0].set_title('Loss'); axes[0].set_xlabel('Epoch'); axes[0].legend(); axes[0].grid(True)

axes[1].plot(history['train_dice'], label='Train')
axes[1].plot(history['val_dice'], label='Val')
axes[1].set_title('Dice'); axes[1].set_xlabel('Epoch'); axes[1].legend(); axes[1].grid(True)

axes[2].plot(history['val_iou'], label='Val IoU', color='green')
axes[2].set_title('IoU'); axes[2].set_xlabel('Epoch'); axes[2].legend(); axes[2].grid(True)

plt.tight_layout()
plt.savefig(f'{OUTPUT_PATH}/training_history.png', dpi=150)
plt.show()

# 
# cell 10
def tta_predict(model, image, device):
    model.eval()
    with torch.no_grad():
        p1 = torch.sigmoid(model(image.to(device)))
        p2 = torch.flip(torch.sigmoid(model(torch.flip(image, [3]).to(device))), [3])
        p3 = torch.flip(torch.sigmoid(model(torch.flip(image, [2]).to(device))), [2])
        p4 = torch.flip(torch.sigmoid(model(torch.flip(image, [2,3]).to(device))), [2,3])
        return (p1 + p2 + p3 + p4) / 4


def postprocess(mask_prob, threshold=0.5, min_size=15):
    mask = (mask_prob > threshold).astype(np.uint8)
    labeled, num = ndimage.label(mask)
    for i in range(1, num + 1):
        if (labeled == i).sum() < min_size:
            mask[labeled == i] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def evaluate_test(model, loader, device):
    model.eval()
    total_dice, total_iou, count = 0.0, 0.0, 0
    per_sample = []
    for images, masks in tqdm(loader, desc="TTA eval"):
        for i in range(images.size(0)):
            img = images[i:i+1]
            gt = masks[i].squeeze().numpy()
            prob = tta_predict(model, img, device).squeeze().cpu().numpy()
            pred = postprocess(prob, threshold=0.5, min_size=15)
            inter = (pred * gt).sum()
            dice = (2 * inter + 1) / (pred.sum() + gt.sum() + 1)
            iou = (inter + 1) / (pred.sum() + gt.sum() - inter + 1)
            total_dice += dice
            total_iou += iou
            per_sample.append({'dice': dice, 'iou': iou})
            count += 1
    return total_dice/count, total_iou/count, pd.DataFrame(per_sample)


model.load_state_dict(torch.load(f'{OUTPUT_PATH}/{model_name}_best.pth'))
test_dice, test_iou, per_sample_df = evaluate_test(model, test_loader, DEVICE)

print("\n" + "="*50)
print("FINAL TEST RESULTS (TTA + postprocessing)")
print("="*50)
print(f"Best Val Dice: {best_dice:.4f}")
print(f"Test Dice:     {test_dice:.4f}")
print(f"Test IoU:      {test_iou:.4f}")
print("="*50)

per_sample_df.to_csv(f'{OUTPUT_PATH}/per_sample_metrics.csv', index=False)

# 
# cell 11
model.eval()
samples = test_df.sample(min(6, len(test_df)), random_state=0)

fig, axes = plt.subplots(len(samples), 4, figsize=(16, 4*len(samples)))
if len(samples) == 1:
    axes = axes.reshape(1, -1)

for idx, (_, row) in enumerate(samples.iterrows()):
    fn = row['filename']
    image = cv2.imread(f"{OUTPUT_PATH}/dataset/images/{fn}.png", 0)
    mask = cv2.imread(f"{OUTPUT_PATH}/dataset/masks/{fn}.png", 0)

    img_t = torch.from_numpy(image.astype(np.float32)/255.0).unsqueeze(0).unsqueeze(0).to(DEVICE)
    prob = tta_predict(model, img_t, DEVICE).squeeze().cpu().numpy()
    pred = postprocess(prob, threshold=0.5, min_size=15)

    gt = (mask > 127).astype(np.float32)
    inter = (pred * gt).sum()
    dice = 2 * inter / (pred.sum() + gt.sum() + 1e-6)

    axes[idx, 0].imshow(image, cmap='gray'); axes[idx, 0].set_title('CT'); axes[idx, 0].axis('off')
    axes[idx, 1].imshow(mask, cmap='gray'); axes[idx, 1].set_title('GT'); axes[idx, 1].axis('off')
    axes[idx, 2].imshow(pred, cmap='gray'); axes[idx, 2].set_title('Pred'); axes[idx, 2].axis('off')

    overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    overlay[pred > 0] = [255, 0, 0]
    overlay[mask > 127] = [0, 255, 0]
    axes[idx, 3].imshow(overlay); axes[idx, 3].set_title(f'Overlay Dice={dice:.3f}'); axes[idx, 3].axis('off')

plt.tight_layout()
plt.savefig(f'{OUTPUT_PATH}/predictions.png', dpi=150)
plt.show()

# 
# cell 12
results = {
    'model': model_name,
    'encoder': 'resnet34',
    'best_val_dice': best_dice,
    'test_dice_tta': test_dice,
    'test_iou_tta': test_iou,
    'epochs_trained': len(history['train_loss']),
    'train_samples': len(train_df),
    'val_samples': len(val_df),
    'test_samples': len(test_df),
}

pd.DataFrame([results]).to_csv(f'{OUTPUT_PATH}/results.csv', index=False)
pd.DataFrame(history).to_csv(f'{OUTPUT_PATH}/training_history.csv', index=False)

print("="*60)
print("SUMMARY")
print("="*60)
for k, v in results.items():
    print(f"  {k}: {v}")
print(f"\nFiles in {OUTPUT_PATH}/:")
for f in sorted(os.listdir(OUTPUT_PATH)):
    print(f"  - {f}")

# 
# ============================================
# RESUME TRAINING from best checkpoint
# ============================================

import gc
torch.cuda.empty_cache()
gc.collect()

# Config for the resume run
CHECKPOINT_PATH = f'{OUTPUT_PATH}/UNet_ResNet34_best.pth'
ADDITIONAL_EPOCHS = 200
RESUME_LR = 5e-5        # much lower than original 3e-4 — fine-tuning
MIN_LR = 1e-7

# Rebuild model and load weights (use build_model from Cell 5)
model = build_model('unet', 'resnet34').to(DEVICE)
model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
model_name = "UNet_ResNet34"

prev_best_dice = 0.8283  # from your previous run
print(f"✓ Loaded checkpoint. Previous best val Dice: {prev_best_dice:.4f}")

# Fresh optimizer + scheduler at lower LR
criterion = CombinedLoss()
optimizer = optim.AdamW(model.parameters(), lr=RESUME_LR, weight_decay=1e-5)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=ADDITIONAL_EPOCHS, eta_min=MIN_LR)
scaler = GradScaler()

best_dice = prev_best_dice
patience = 15
patience_counter = 0

resume_history = {'train_loss':[], 'train_dice':[], 'val_loss':[], 'val_dice':[], 'val_iou':[]}

print(f"\nResuming for {ADDITIONAL_EPOCHS} more epochs at lr={RESUME_LR:.2e}")
print("="*60)

for epoch in range(ADDITIONAL_EPOCHS):
    global_epoch = 80 + epoch + 1

    train_loss, train_dice = train_epoch(model, train_loader, criterion, optimizer, scaler, DEVICE)
    val_loss, val_dice, val_iou = validate(model, val_loader, criterion, DEVICE)
    scheduler.step()

    resume_history['train_loss'].append(train_loss)
    resume_history['train_dice'].append(train_dice)
    resume_history['val_loss'].append(val_loss)
    resume_history['val_dice'].append(val_dice)
    resume_history['val_iou'].append(val_iou)

    lr_now = optimizer.param_groups[0]['lr']
    print(f"Epoch {global_epoch:3d} [lr={lr_now:.2e}] | "
          f"Train L={train_loss:.4f} D={train_dice:.4f} | "
          f"Val L={val_loss:.4f} D={val_dice:.4f} IoU={val_iou:.4f}")

    if val_dice > best_dice:
        best_dice = val_dice
        torch.save(model.state_dict(), CHECKPOINT_PATH)
        print(f"  ✓ new best: {best_dice:.4f} — saved")
        patience_counter = 0
    else:
        patience_counter += 1

    if patience_counter >= patience:
        print(f"\nEarly stop at epoch {global_epoch}")
        break

print(f"\n{'='*60}")
print(f"Done. Best val Dice overall: {best_dice:.4f}")
print(f"Improvement: {best_dice - prev_best_dice:+.4f}")

# Save the resumed history separately
pd.DataFrame(resume_history).to_csv(f'{OUTPUT_PATH}/training_history_resumed.csv', index=False)

# 
# One-time fix: truncate the corrupted merged CSV back to the original 80 epochs
import pandas as pd

df = pd.read_csv(f'{OUTPUT_PATH}/training_history.csv')
print(f"Current rows: {len(df)}")

# Keep only the first 80 (your original training run)
df.iloc[:80].to_csv(f'{OUTPUT_PATH}/training_history.csv', index=False)
print(f"Truncated to: 80 rows")

# 
# ============================================
# Merge original history + resumed history (idempotent)
# ============================================
import os
import pandas as pd
import matplotlib.pyplot as plt

MERGED_CSV = f'{OUTPUT_PATH}/training_history.csv'
ORIGINAL_CSV = f'{OUTPUT_PATH}/training_history_original.csv'

# First run: back up the original (only 80 epochs) before we ever merge it.
# On subsequent runs this file already exists, so we skip.
if not os.path.exists(ORIGINAL_CSV):
    pd.read_csv(MERGED_CSV).to_csv(ORIGINAL_CSV, index=False)
    print(f"✓ Backed up original history to {ORIGINAL_CSV}")

# Always start from the clean original + the current resume_history dict
original_df = pd.read_csv(ORIGINAL_CSV)
resumed_df = pd.DataFrame(resume_history)
full_history_df = pd.concat([original_df, resumed_df], ignore_index=True)

# Overwrite the merged CSV
full_history_df.to_csv(MERGED_CSV, index=False)

print(f"✓ Merged history: {len(original_df)} original + {len(resumed_df)} resumed = {len(full_history_df)} epochs")

# Rebuild the `history` dict
history = {col: full_history_df[col].tolist() for col in
           ['train_loss', 'train_dice', 'val_loss', 'val_dice', 'val_iou']}

fig, axes = plt.subplots(1, 3, figsize=(16, 4))

axes[0].plot(history['train_loss'], label='Train')
axes[0].plot(history['val_loss'], label='Val')
axes[0].set_title('Loss'); axes[0].set_xlabel('Epoch'); axes[0].legend(); axes[0].grid(True)

axes[1].plot(history['train_dice'], label='Train')
axes[1].plot(history['val_dice'], label='Val')
axes[1].set_title('Dice'); axes[1].set_xlabel('Epoch'); axes[1].legend(); axes[1].grid(True)

axes[2].plot(history['val_iou'], label='Val IoU', color='green')
axes[2].set_title('IoU'); axes[2].set_xlabel('Epoch'); axes[2].legend(); axes[2].grid(True)

plt.tight_layout()
plt.savefig(f'{OUTPUT_PATH}/training_history.png', dpi=150)
plt.show()

print(f"\nFinal best val Dice: {full_history_df['val_dice'].max():.4f}")
print(f"At epoch: {full_history_df['val_dice'].idxmax() + 1}")

# 
# cell 10
def tta_predict(model, image, device):
    model.eval()
    with torch.no_grad():
        p1 = torch.sigmoid(model(image.to(device)))
        p2 = torch.flip(torch.sigmoid(model(torch.flip(image, [3]).to(device))), [3])
        p3 = torch.flip(torch.sigmoid(model(torch.flip(image, [2]).to(device))), [2])
        p4 = torch.flip(torch.sigmoid(model(torch.flip(image, [2,3]).to(device))), [2,3])
        return (p1 + p2 + p3 + p4) / 4


def postprocess(mask_prob, threshold=0.5, min_size=15):
    mask = (mask_prob > threshold).astype(np.uint8)
    labeled, num = ndimage.label(mask)
    for i in range(1, num + 1):
        if (labeled == i).sum() < min_size:
            mask[labeled == i] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def evaluate_test(model, loader, device):
    model.eval()
    total_dice, total_iou, count = 0.0, 0.0, 0
    per_sample = []
    for images, masks in tqdm(loader, desc="TTA eval"):
        for i in range(images.size(0)):
            img = images[i:i+1]
            gt = masks[i].squeeze().numpy()
            prob = tta_predict(model, img, device).squeeze().cpu().numpy()
            pred = postprocess(prob, threshold=0.5, min_size=15)
            inter = (pred * gt).sum()
            dice = (2 * inter + 1) / (pred.sum() + gt.sum() + 1)
            iou = (inter + 1) / (pred.sum() + gt.sum() - inter + 1)
            total_dice += dice
            total_iou += iou
            per_sample.append({'dice': dice, 'iou': iou})
            count += 1
    return total_dice/count, total_iou/count, pd.DataFrame(per_sample)


model.load_state_dict(torch.load(f'{OUTPUT_PATH}/{model_name}_best.pth'))
test_dice, test_iou, per_sample_df = evaluate_test(model, test_loader, DEVICE)

print("\n" + "="*50)
print("FINAL TEST RESULTS (TTA + postprocessing)")
print("="*50)
print(f"Best Val Dice: {best_dice:.4f}")
print(f"Test Dice:     {test_dice:.4f}")
print(f"Test IoU:      {test_iou:.4f}")
print("="*50)

per_sample_df.to_csv(f'{OUTPUT_PATH}/per_sample_metrics.csv', index=False)

# 
model.load_state_dict(torch.load(f'{OUTPUT_PATH}/UNet_ResNet34_best.pth', map_location=DEVICE))
model.eval()
print("✓ Best weights loaded")

# 
# cell 11
model.eval()
samples = test_df.sample(min(6, len(test_df)), random_state=0)

fig, axes = plt.subplots(len(samples), 4, figsize=(16, 4*len(samples)))
if len(samples) == 1:
    axes = axes.reshape(1, -1)

for idx, (_, row) in enumerate(samples.iterrows()):
    fn = row['filename']
    image = cv2.imread(f"{OUTPUT_PATH}/dataset/images/{fn}.png", 0)
    mask = cv2.imread(f"{OUTPUT_PATH}/dataset/masks/{fn}.png", 0)

    img_t = torch.from_numpy(image.astype(np.float32)/255.0).unsqueeze(0).unsqueeze(0).to(DEVICE)
    prob = tta_predict(model, img_t, DEVICE).squeeze().cpu().numpy()
    pred = postprocess(prob, threshold=0.5, min_size=15)

    gt = (mask > 127).astype(np.float32)
    inter = (pred * gt).sum()
    dice = 2 * inter / (pred.sum() + gt.sum() + 1e-6)

    axes[idx, 0].imshow(image, cmap='gray'); axes[idx, 0].set_title('CT'); axes[idx, 0].axis('off')
    axes[idx, 1].imshow(mask, cmap='gray'); axes[idx, 1].set_title('GT'); axes[idx, 1].axis('off')
    axes[idx, 2].imshow(pred, cmap='gray'); axes[idx, 2].set_title('Pred'); axes[idx, 2].axis('off')

    overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    overlay[pred > 0] = [255, 0, 0]
    overlay[mask > 127] = [0, 255, 0]
    axes[idx, 3].imshow(overlay); axes[idx, 3].set_title(f'Overlay Dice={dice:.3f}'); axes[idx, 3].axis('off')

plt.tight_layout()
plt.savefig(f'{OUTPUT_PATH}/predictions.png', dpi=150)
plt.show()

# 



