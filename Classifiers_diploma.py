# 
# Show structure of first subset / subfolder
sub_dirs = [d for d in os.listdir(LUNA16_PATH) if os.path.isdir(f'{LUNA16_PATH}/{d}')]
if sub_dirs:
    sample_dir = f'{LUNA16_PATH}/{sub_dirs[0]}'
    print(f"\nContents of {sample_dir}:")
    print(os.listdir(sample_dir)[:10])

# 
# cell 1
from google.colab import drive
drive.mount('/content/drive')

!pip install -q SimpleITK

import os
import glob
import random
import shutil
import numpy as np
import pandas as pd
import cv2
import SimpleITK as sitk
import matplotlib.pyplot as plt
from tqdm.notebook import tqdm

import tensorflow as tf
from tensorflow.keras.applications import (
    MobileNetV3Large, EfficientNetB3, ResNet50,
)
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.layers import (Conv2D, BatchNormalization, MaxPooling2D,
                                      GlobalAveragePooling2D, Dropout, Dense,
                                      Activation, Input)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import (confusion_matrix, classification_report,
                              roc_curve, auc, precision_recall_curve)
from sklearn.utils.class_weight import compute_class_weight

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

tf.keras.mixed_precision.set_global_policy('mixed_float16')

print(f"TF {tf.__version__} | GPU: {tf.config.list_physical_devices('GPU')}")

# 
# cell 2
# Drive paths
LUNA16_PATH = '/content/drive/MyDrive/DIPLOM_all/datasets/luna16_proccessed'
ANNOT_PATH  = '/content/drive/MyDrive/DIPLOM_all/datasets/luna16/annotations_with_malignancy.csv'

# Output to Drive (persistent: trained models, metrics, history CSVs)
OUTPUT_DIR = '/content/drive/MyDrive/DIPLOM_all/new_classifiers'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Patches to Colab session disk (fast I/O, regenerated each session)
PATCHES_DIR = '/content/patches'

print(f"Drive output: {OUTPUT_DIR}")
print(f"Session patches: {PATCHES_DIR}")


def find_mhd_files(luna_path):
    mhd_files = {}
    for p in glob.glob(f"{luna_path}/**/*.mhd", recursive=True):
        uid = os.path.basename(p).replace('.mhd', '')
        if os.path.exists(p.replace('.mhd', '.raw')):
            mhd_files[uid] = p
    return mhd_files


mhd_files = find_mhd_files(LUNA16_PATH)
annotations = pd.read_csv(ANNOT_PATH)
uids_with_nodules = [uid for uid in annotations['seriesuid'].unique() if uid in mhd_files]

print(f"Scans available: {len(mhd_files)}")
print(f"Scans with annotations: {len(uids_with_nodules)}")
print(f"Total nodules: {len(annotations)}")
print(f"  Malignant: {annotations['mal_bool'].sum()}")
print(f"  Benign:    {(~annotations['mal_bool']).sum()}")

# 
# cell 3
random.seed(SEED)
uids = sorted(uids_with_nodules)
random.shuffle(uids)

n = len(uids)
train_uids = set(uids[:int(n*0.7)])
val_uids   = set(uids[int(n*0.7):int(n*0.85)])
test_uids  = set(uids[int(n*0.85):])

print(f"Train scans: {len(train_uids)}  Val: {len(val_uids)}  Test: {len(test_uids)}")

# Verify reproducibility
print(f"\nFirst 3 train UIDs: {sorted(train_uids)[:3]}")
print(f"First 3 test UIDs:  {sorted(test_uids)[:3]}")

# Save split to Drive so it persists
split_df = pd.DataFrame([
    *[{'uid': u, 'split': 'train'} for u in train_uids],
    *[{'uid': u, 'split': 'val'}   for u in val_uids],
    *[{'uid': u, 'split': 'test'}  for u in test_uids],
])
split_df.to_csv(f'{OUTPUT_DIR}/scan_split.csv', index=False)
print(f"Split saved to {OUTPUT_DIR}/scan_split.csv")

# 
# cell 4
# Clear and recreate patch directories on session disk
if os.path.exists(PATCHES_DIR):
    shutil.rmtree(PATCHES_DIR)
os.makedirs(f'{PATCHES_DIR}/benign', exist_ok=True)
os.makedirs(f'{PATCHES_DIR}/malignant', exist_ok=True)


def load_ct(mhd_path):
    ct = sitk.ReadImage(mhd_path)
    array = sitk.GetArrayFromImage(ct)
    return array, ct


def world_to_voxel_sitk(world_coord, ct_image):
    voxel = ct_image.TransformPhysicalPointToIndex(world_coord.tolist())
    return int(voxel[0]), int(voxel[1]), int(voxel[2])


def normalize_hu(image, min_hu=-1000, max_hu=400):
    image = np.clip(image, min_hu, max_hu)
    return ((image - min_hu) / (max_hu - min_hu) * 255).astype(np.uint8)


def extract_patch(slice_2d, cx, cy, size=128):
    H, W = slice_2d.shape
    half = size // 2
    y0, y1 = cy - half, cy + half
    x0, x1 = cx - half, cx + half

    src_y0 = max(0, y0); src_y1 = min(H, y1)
    src_x0 = max(0, x0); src_x1 = min(W, x1)

    if src_y0 >= src_y1 or src_x0 >= src_x1:
        return np.zeros((size, size), dtype=np.uint8)

    dst_y0 = src_y0 - y0; dst_y1 = dst_y0 + (src_y1 - src_y0)
    dst_x0 = src_x0 - x0; dst_x1 = dst_x0 + (src_x1 - src_x0)

    patch = np.zeros((size, size), dtype=np.uint8)
    patch[dst_y0:dst_y1, dst_x0:dst_x1] = slice_2d[src_y0:src_y1, src_x0:src_x1]
    return patch


def extract_3slice_rgb(volume, cx, cy, cz, size=128):
    channels = []
    for dz in [-1, 0, 1]:
        z = cz + dz
        if 0 <= z < volume.shape[0]:
            channels.append(extract_patch(normalize_hu(volume[z]), cx, cy, size=size))
        else:
            channels.append(np.zeros((size, size), dtype=np.uint8))
    return np.stack(channels, axis=-1)


PATCH_SIZE = 128
SLICE_RANGE = 1
patch_records = []
skipped = 0
extracted = 0

# Note: this runs over Drive — slow (~30 min total)
for uid in tqdm(uids_with_nodules, desc="Extracting patches from Drive"):
    split = ('train' if uid in train_uids
             else 'val' if uid in val_uids else 'test')
    try:
        volume, ct_image = load_ct(mhd_files[uid])
    except Exception:
        continue

    Z, H, W = volume.shape
    scan_nods = annotations[annotations['seriesuid'] == uid]

    for i, nod in scan_nods.iterrows():
        world = np.array([nod['coordX'], nod['coordY'], nod['coordZ']])
        try:
            cx, cy, cz = world_to_voxel_sitk(world, ct_image)
        except Exception:
            skipped += 1
            continue

        if not (0 <= cx < W and 0 <= cy < H and 0 <= cz < Z):
            skipped += 1
            continue

        label = 'malignant' if nod['mal_bool'] else 'benign'

        for z_off in range(-SLICE_RANGE, SLICE_RANGE + 1):
            patch_cz = cz + z_off
            if not (0 <= patch_cz < Z):
                continue

            patch_rgb = extract_3slice_rgb(volume, cx, cy, patch_cz, size=PATCH_SIZE)

            if patch_rgb.mean() < 5:
                continue

            fname = f"{uid[:20].replace('.','_')}_n{i}_z{z_off:+d}.png"
            out_path = f"{PATCHES_DIR}/{label}/{fname}"
            cv2.imwrite(out_path, cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2BGR))

            patch_records.append({
                'filename': fname, 'path': out_path, 'label': label,
                'split': split, 'uid': uid,
                'diameter_mm': nod['diameter_mm'],
                'mal_details': nod['mal_details'],
            })
            extracted += 1

patch_df = pd.DataFrame(patch_records)

# Save patch index to Drive (so you can recover what scans/labels each patch maps to)
patch_df.to_csv(f'{OUTPUT_DIR}/patches_index.csv', index=False)

print(f"\n✓ Extracted {extracted} patches | Skipped {skipped} bad nodules")
print(f"\nBy split × label:")
print(patch_df.groupby(['split', 'label']).size().unstack(fill_value=0))

# 
# cell 5
sample = annotations[annotations['seriesuid'].isin(uids_with_nodules)].sample(8, random_state=42)

fig, axes = plt.subplots(2, 4, figsize=(14, 7))
axes = axes.flatten()

for i, (_, nod) in enumerate(sample.iterrows()):
    uid = nod['seriesuid']
    try:
        volume, ct_image = load_ct(mhd_files[uid])
    except Exception:
        continue

    world = np.array([nod['coordX'], nod['coordY'], nod['coordZ']])
    cx, cy, cz = world_to_voxel_sitk(world, ct_image)
    spacing = np.array(ct_image.GetSpacing())

    if not (0 <= cz < volume.shape[0]):
        continue

    slice_u8 = normalize_hu(volume[cz])
    axes[i].imshow(slice_u8, cmap='gray')
    radius_pix = (nod['diameter_mm'] / 2) / spacing[0]
    circ = plt.Circle((cx, cy), radius_pix, color='red', fill=False, linewidth=2)
    axes[i].add_patch(circ)
    axes[i].plot(cx, cy, 'r+', markersize=15)
    axes[i].set_title(f"mal={nod['mal_bool']} D={nod['diameter_mm']:.1f}mm", fontsize=9)
    axes[i].axis('off')

plt.tight_layout()
plt.show()

# 
# cell 6
IMG_SIZE = 224
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE

train_df = patch_df[patch_df['split'] == 'train'].reset_index(drop=True)
val_df   = patch_df[patch_df['split'] == 'val'].reset_index(drop=True)
test_df  = patch_df[patch_df['split'] == 'test'].reset_index(drop=True)

label_map = {'benign': 0, 'malignant': 1}
CLASS_NAMES = ['Benign', 'Malignant']

for df in [train_df, val_df, test_df]:
    df['y'] = df['label'].map(label_map)

print(f"Train: {len(train_df)}  {train_df['y'].value_counts().to_dict()}")
print(f"Val:   {len(val_df)}  {val_df['y'].value_counts().to_dict()}")
print(f"Test:  {len(test_df)}  {test_df['y'].value_counts().to_dict()}")


def _load_and_preprocess(path, label, training=False):
    raw = tf.io.read_file(path)
    img = tf.io.decode_png(raw, channels=3)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    img = tf.cast(img, tf.float32)

    if training:
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_brightness(img, 0.05)
        img = tf.image.random_contrast(img, 0.95, 1.05)

    return img, label


def make_dataset(df, training=False):
    paths = df['path'].values
    labels = df['y'].values.astype(np.int32)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(df), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(lambda p, y: _load_and_preprocess(p, y, training=training),
                num_parallel_calls=AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
    return ds


def _load_flipped(path, label):
    raw = tf.io.read_file(path)
    img = tf.io.decode_png(raw, channels=3)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    img = tf.cast(img, tf.float32)
    img = tf.image.flip_left_right(img)
    return img, label


def make_tta_dataset(df):
    paths = df['path'].values
    labels = df['y'].values.astype(np.int32)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(_load_flipped, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
    return ds


train_ds = make_dataset(train_df, training=True)
val_ds   = make_dataset(val_df,   training=False)
test_ds  = make_dataset(test_df,  training=False)
test_ds_tta = make_tta_dataset(test_df)

class_weights = compute_class_weight('balanced', classes=np.array([0, 1]),
                                      y=train_df['y'].values)
class_weight_dict = dict(enumerate(class_weights))
print(f"Class weights: {class_weight_dict}")

# 
# cell 7
MODEL_CONFIGS = {
    'BaselineCNN': {
        'builder': 'custom',
        'preprocess': None,
        'lr': 1e-3,
    },
    'MobileNetV3-Large': {
        'builder': MobileNetV3Large,
        'preprocess': mobilenet_preprocess,
        'lr': 1e-4,
    },
    'EfficientNetB3': {
        'builder': EfficientNetB3,
        'preprocess': efficientnet_preprocess,
        'lr': 1e-4,
    },
    'ResNet50': {
        'builder': ResNet50,
        'preprocess': resnet_preprocess,
        'lr': 1e-4,
    },
}


def build_baseline_cnn(input_shape):
    inputs = Input(shape=input_shape)
    x = tf.keras.layers.Lambda(lambda t: t / 255.0, name='preprocess')(inputs)
    x = Conv2D(32, 3, padding='same')(x); x = BatchNormalization()(x); x = Activation('relu')(x)
    x = Conv2D(32, 3, padding='same')(x); x = BatchNormalization()(x); x = Activation('relu')(x)
    x = MaxPooling2D(2)(x)
    x = Conv2D(64, 3, padding='same')(x); x = BatchNormalization()(x); x = Activation('relu')(x)
    x = Conv2D(64, 3, padding='same')(x); x = BatchNormalization()(x); x = Activation('relu')(x)
    x = MaxPooling2D(2)(x)
    x = Conv2D(128, 3, padding='same')(x); x = BatchNormalization()(x); x = Activation('relu')(x)
    x = Conv2D(128, 3, padding='same')(x); x = BatchNormalization()(x); x = Activation('relu')(x)
    x = MaxPooling2D(2)(x)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.5)(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    out = Dense(1, activation='sigmoid', dtype='float32')(x)
    return Model(inputs, out, name='BaselineCNN')


def build_transfer_model(arch_name, input_shape):
    cfg = MODEL_CONFIGS[arch_name]
    base = cfg['builder'](
        input_shape=input_shape,
        include_top=False,
        weights='imagenet',
    )
    base.trainable = True

    inputs = Input(shape=input_shape)
    x = tf.keras.layers.Lambda(cfg['preprocess'], name='preprocess')(inputs)
    x = base(x, training=True)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    out = Dense(1, activation='sigmoid', dtype='float32')(x)
    return Model(inputs, out, name=arch_name)


def build_model(arch_name):
    input_shape = (IMG_SIZE, IMG_SIZE, 3)
    if arch_name == 'BaselineCNN':
        return build_baseline_cnn(input_shape)
    return build_transfer_model(arch_name, input_shape)

# 
# cell 8
import gc

all_histories = {}
all_test_metrics = []


def evaluate_with_tta(model, test_ds_orig, test_ds_flipped):
    y_true_orig, y_prob_orig = [], []
    for batch_x, batch_y in test_ds_orig:
        probs = model.predict(batch_x, verbose=0).flatten()
        y_prob_orig.extend(probs)
        y_true_orig.extend(batch_y.numpy())

    y_prob_flip = []
    for batch_x, _ in test_ds_flipped:
        probs = model.predict(batch_x, verbose=0).flatten()
        y_prob_flip.extend(probs)

    y_true = np.array(y_true_orig)
    y_prob = (np.array(y_prob_orig) + np.array(y_prob_flip)) / 2.0
    return y_true, y_prob


for arch_name in MODEL_CONFIGS.keys():
    print(f"\n{'='*70}")
    print(f"TRAINING: {arch_name}")
    print(f"{'='*70}")

    tf.keras.backend.clear_session()
    gc.collect()

    model = build_model(arch_name)
    lr = MODEL_CONFIGS[arch_name]['lr']
    print(f"Params: {model.count_params():,}  |  lr: {lr}")

    model.compile(
        optimizer=AdamW(learning_rate=lr, weight_decay=1e-5),
        loss='binary_crossentropy',
        metrics=['accuracy',
                 tf.keras.metrics.AUC(name='auc'),
                 tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall')],
    )

    # Save checkpoint to Drive — survives session disconnect
    ckpt_path = f'{OUTPUT_DIR}/{arch_name}_best.keras'
    callbacks = [
        EarlyStopping(monitor='val_auc', patience=25, mode='max',
                      restore_best_weights=True, verbose=1),
        ModelCheckpoint(ckpt_path, monitor='val_auc', mode='max',
                        save_best_only=True, verbose=0),
        ReduceLROnPlateau(monitor='val_auc', factor=0.5, patience=5,
                          mode='max', min_lr=1e-7, verbose=1),
    ]

    history = model.fit(
        train_ds, validation_data=val_ds,
        epochs=200, callbacks=callbacks,
        class_weight=class_weight_dict, verbose=1,
    )

    all_histories[arch_name] = history.history
    pd.DataFrame(history.history).to_csv(
        f'{OUTPUT_DIR}/{arch_name}_history.csv', index=False)

    # Evaluate with TTA
    print(f"\nEvaluating {arch_name} on test set (with TTA)...")
    model.load_weights(ckpt_path)
    y_true, y_prob = evaluate_with_tta(model, test_ds, test_ds_tta)
    y_pred = (y_prob > 0.5).astype(int)

    report = classification_report(y_true, y_pred,
                                    target_names=CLASS_NAMES,
                                    digits=4, output_dict=True)
    cm = confusion_matrix(y_true, y_pred)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    prec_c, rec_c, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(rec_c, prec_c)

    metrics = {
        'model': arch_name,
        'params': model.count_params(),
        'epochs_trained': len(history.history['loss']),
        'test_accuracy': report['accuracy'],
        'test_precision_benign': report['Benign']['precision'],
        'test_recall_benign':    report['Benign']['recall'],
        'test_f1_benign':        report['Benign']['f1-score'],
        'test_precision_malignant': report['Malignant']['precision'],
        'test_recall_malignant':    report['Malignant']['recall'],
        'test_f1_malignant':        report['Malignant']['f1-score'],
        'test_roc_auc': roc_auc,
        'test_pr_auc':  pr_auc,
    }
    all_test_metrics.append(metrics)

    np.savez(f'{OUTPUT_DIR}/{arch_name}_test_preds.npz',
             y_true=y_true, y_prob=y_prob, cm=cm)

    # Save partial comparison after each model — recoverable on disconnect
    pd.DataFrame(all_test_metrics).to_csv(
        f'{OUTPUT_DIR}/comparison_table.csv', index=False)

    print(f"  Test acc={metrics['test_accuracy']:.4f}  "
          f"AUC={roc_auc:.4f}  F1(mal)={metrics['test_f1_malignant']:.4f}")

    del model
    gc.collect()


# Ensemble
print(f"\n{'='*70}\nENSEMBLE (3 transfer models)\n{'='*70}")
ensemble_archs = ['MobileNetV3-Large', 'EfficientNetB3', 'ResNet50']
probs_list = []
for arch in ensemble_archs:
    data = np.load(f'{OUTPUT_DIR}/{arch}_test_preds.npz')
    probs_list.append(data['y_prob'])
    y_true_ref = data['y_true']

ensemble_prob = np.mean(probs_list, axis=0)
ensemble_pred = (ensemble_prob > 0.5).astype(int)

ens_report = classification_report(y_true_ref, ensemble_pred,
                                    target_names=CLASS_NAMES,
                                    digits=4, output_dict=True)
ens_cm = confusion_matrix(y_true_ref, ensemble_pred)
ens_fpr, ens_tpr, _ = roc_curve(y_true_ref, ensemble_prob)
ens_roc_auc = auc(ens_fpr, ens_tpr)
ens_prec, ens_rec, _ = precision_recall_curve(y_true_ref, ensemble_prob)
ens_pr_auc = auc(ens_rec, ens_prec)

ensemble_metrics = {
    'model': 'Ensemble (3 transfer models)',
    'params': sum(d['params'] for d in all_test_metrics if d['model'] in ensemble_archs),
    'epochs_trained': '-',
    'test_accuracy': ens_report['accuracy'],
    'test_precision_benign': ens_report['Benign']['precision'],
    'test_recall_benign':    ens_report['Benign']['recall'],
    'test_f1_benign':        ens_report['Benign']['f1-score'],
    'test_precision_malignant': ens_report['Malignant']['precision'],
    'test_recall_malignant':    ens_report['Malignant']['recall'],
    'test_f1_malignant':        ens_report['Malignant']['f1-score'],
    'test_roc_auc': ens_roc_auc,
    'test_pr_auc':  ens_pr_auc,
}
all_test_metrics.append(ensemble_metrics)

np.savez(f'{OUTPUT_DIR}/Ensemble_test_preds.npz',
         y_true=y_true_ref, y_prob=ensemble_prob, cm=ens_cm)

comparison_df = pd.DataFrame(all_test_metrics)
comparison_df.to_csv(f'{OUTPUT_DIR}/comparison_table.csv', index=False)

print(f"\n{'='*70}\nFINAL COMPARISON (Table 6.1)\n{'='*70}")
print(comparison_df[['model', 'params', 'test_accuracy', 'test_roc_auc',
                     'test_f1_malignant']].to_string(index=False))

# 
# cell 9
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
colors = ['tab:gray', 'tab:blue', 'tab:green', 'tab:red']

for color, (name, h) in zip(colors, all_histories.items()):
    axes[0].plot(h['val_loss'], label=name, color=color)
    axes[1].plot(h['val_accuracy'], label=name, color=color)
    axes[2].plot(h['val_auc'], label=name, color=color)

axes[0].set_title('Validation Loss'); axes[0].set_xlabel('Epoch')
axes[0].legend(); axes[0].grid(True, alpha=0.3)
axes[1].set_title('Validation Accuracy'); axes[1].set_xlabel('Epoch')
axes[1].legend(); axes[1].grid(True, alpha=0.3)
axes[2].set_title('Validation AUC'); axes[2].set_xlabel('Epoch')
axes[2].legend(); axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/all_models_training.png', dpi=150)
plt.show()

# 
# cell 10
import seaborn as sns

# ROC + PR
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for color, name in zip(colors, MODEL_CONFIGS.keys()):
    data = np.load(f'{OUTPUT_DIR}/{name}_test_preds.npz')
    y_t, y_p = data['y_true'], data['y_prob']
    fpr, tpr, _ = roc_curve(y_t, y_p)
    roc_auc = auc(fpr, tpr)
    axes[0].plot(fpr, tpr, color=color, label=f'{name} ({roc_auc:.3f})')
    prec_c, rec_c, _ = precision_recall_curve(y_t, y_p)
    pr_auc = auc(rec_c, prec_c)
    axes[1].plot(rec_c, prec_c, color=color, label=f'{name} ({pr_auc:.3f})')

axes[0].plot([0,1],[0,1],'k--',alpha=0.3)
axes[0].set_xlabel('FPR'); axes[0].set_ylabel('TPR')
axes[0].set_title('ROC Curves'); axes[0].legend(); axes[0].grid(alpha=0.3)
axes[1].set_xlabel('Recall'); axes[1].set_ylabel('Precision')
axes[1].set_title('PR Curves'); axes[1].legend(); axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/all_models_roc_pr.png', dpi=150)
plt.show()


# Confusion matrices
fig, axes = plt.subplots(2, 2, figsize=(11, 10))
for ax, name in zip(axes.flatten(), MODEL_CONFIGS.keys()):
    data = np.load(f'{OUTPUT_DIR}/{name}_test_preds.npz')
    sns.heatmap(data['cm'], annot=True, fmt='d', cmap='Blues', square=True,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax, cbar=False)
    ax.set_title(name); ax.set_xlabel('Predicted'); ax.set_ylabel('True')
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/all_models_confusion_matrices.png', dpi=150)
plt.show()

# 



