# vgg16_from_scratch_full.py
# =====================================================
# VGG16 FROM SCRATCH (no pretrained weights) - Full pipeline
# - per-class chunked split (train/val/test)
# - overlap-style augmentation
# - label dtype safety (int32)
# - callbacks: ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
# - accuracy & loss curves, confusion matrix, classification report
# =====================================================

import os
import random
from glob import glob
from math import floor
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.utils import shuffle as sk_shuffle

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks

# ---------------- USER CONFIG ----------------
RAW_DIR = r"C:\Users\Asus\OneDrive\Desktop\DL_PROJ\Dataset\raw-img"  # <- change if needed
IMG_SIZE = (224, 224)
BATCH_SIZE = 8            
SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

EPOCHS = 200               
LR = 1e-4

CHECKPOINT_PATH = "vgg16_scratch_best.h5"
FINAL_MODEL_PATH = "vgg16_scratch_final.h5"

CHUNK_SIZE_PER_CLASS = None   # None => use all images; set small number for debugging
# ---------------------------------------------

# Defensive: enable GPU memory growth if GPU exists
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for g in gpus:
            tf.config.experimental.set_memory_growth(g, True)
        print("GPU(s) detected. Enabled memory growth.")
    except Exception as e:
        print("Could not set memory growth:", e)
else:
    print("No GPU detected (or TensorFlow couldn't see it). Running on CPU.")

# ---------- sanity checks ----------
assert os.path.isdir(RAW_DIR), f"Dataset folder not found: {RAW_DIR}"
print("Dataset folder:", RAW_DIR)

# ---------- collect class folders and filepaths ----------
class_folders = sorted([d for d in os.listdir(RAW_DIR) if os.path.isdir(os.path.join(RAW_DIR, d))])
if len(class_folders) == 0:
    raise RuntimeError("No class subfolders found inside RAW_DIR.")
print("Classes detected:", class_folders)
num_classes = len(class_folders)

class_to_files = {}
for cid, cname in enumerate(class_folders):
    files = [p for p in glob(os.path.join(RAW_DIR, cname, "*")) if p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
    if len(files) == 0:
        raise RuntimeError(f"No images found for class {cname}")
    random.Random(SEED).shuffle(files)
    if CHUNK_SIZE_PER_CLASS is not None:
        files = files[:CHUNK_SIZE_PER_CLASS]
    class_to_files[cname] = files
    print(f"  {cname}: {len(files)} images")

# ---------- per-class chunk split (train/val/test) ----------
train_paths, train_labels = [], []
val_paths, val_labels = [], []
test_paths, test_labels = [], []

for class_idx, cname in enumerate(class_folders):
    files = class_to_files[cname]
    n = len(files)
    n_train = int(floor(TRAIN_RATIO * n))
    n_val = int(floor(VAL_RATIO * n))
    n_test = n - n_train - n_val
    start = 0
    train_subset = files[start:start + n_train]; start += n_train
    val_subset = files[start:start + n_val]; start += n_val
    test_subset = files[start:start + n_test]
    train_paths += train_subset
    train_labels += [class_idx] * len(train_subset)
    val_paths += val_subset
    val_labels += [class_idx] * len(val_subset)
    test_paths += test_subset
    test_labels += [class_idx] * len(test_subset)

# Shuffle globally while keeping correspondence
train_paths, train_labels = sk_shuffle(np.array(train_paths), np.array(train_labels), random_state=SEED)
val_paths, val_labels = sk_shuffle(np.array(val_paths), np.array(val_labels), random_state=SEED)
test_paths, test_labels = sk_shuffle(np.array(test_paths), np.array(test_labels), random_state=SEED)

print("\nSplit totals:")
print(" Train:", len(train_paths))
print(" Val:  ", len(val_paths))
print(" Test: ", len(test_paths))

# ---------- create tf.data datasets ----------
AUTOTUNE = tf.data.AUTOTUNE

def make_dataset(paths_np, labels_np, training=False, batch_size=BATCH_SIZE):
    paths_ds = tf.data.Dataset.from_tensor_slices(paths_np.astype(str))
    labels_ds = tf.data.Dataset.from_tensor_slices(labels_np.astype(np.int32))
    ds = tf.data.Dataset.zip((paths_ds, labels_ds))
    if training:
        ds = ds.shuffle(buffer_size=len(paths_np), seed=SEED, reshuffle_each_iteration=True)
    def _load(path, label):
        img = tf.io.read_file(path)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, IMG_SIZE)
        img = tf.cast(img, tf.float32)  # keep 0..255 (we will rescale in model)
        img.set_shape([IMG_SIZE[0], IMG_SIZE[1], 3])
        return img, label
    ds = ds.map(_load, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(AUTOTUNE)
    # ensure labels are int32 (defensive)
    ds = ds.map(lambda x, y: (x, tf.cast(y, tf.int32)), num_parallel_calls=AUTOTUNE)
    return ds

train_ds = make_dataset(train_paths, train_labels, training=True)
val_ds = make_dataset(val_paths, val_labels, training=False)
test_ds = make_dataset(test_paths, test_labels, training=False)

# ---------- augmentation (overlap-style) ----------
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.04),
    layers.RandomZoom(0.04),
    layers.RandomTranslation(0.04, 0.04),
    layers.RandomContrast(0.05)
], name="data_augmentation")

# ---------- build VGG16 from scratch (no pretrained weights) ----------
def build_vgg16_scratch(input_shape=(224,224,3), num_classes=10, fc_units=512, dropout_rate=0.5):
    inputs = layers.Input(shape=input_shape)
    x = data_augmentation(inputs)               # augmentation active only during training
    x = layers.Rescaling(1./255)(x)             # normalize to [0,1]
    # Block 1
    x = layers.Conv2D(64, (3,3), activation='relu', padding='same')(x)
    x = layers.Conv2D(64, (3,3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2,2))(x)
    # Block 2
    x = layers.Conv2D(128, (3,3), activation='relu', padding='same')(x)
    x = layers.Conv2D(128, (3,3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2,2))(x)
    # Block 3
    x = layers.Conv2D(256, (3,3), activation='relu', padding='same')(x)
    x = layers.Conv2D(256, (3,3), activation='relu', padding='same')(x)
    x = layers.Conv2D(256, (3,3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2,2))(x)
    # Block 4
    x = layers.Conv2D(512, (3,3), activation='relu', padding='same')(x)
    x = layers.Conv2D(512, (3,3), activation='relu', padding='same')(x)
    x = layers.Conv2D(512, (3,3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2,2))(x)
    # Block 5
    x = layers.Conv2D(512, (3,3), activation='relu', padding='same')(x)
    x = layers.Conv2D(512, (3,3), activation='relu', padding='same')(x)
    x = layers.Conv2D(512, (3,3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2,2))(x)
    # FC head (smaller than canonical to save memory)
    x = layers.Flatten()(x)
    x = layers.Dense(fc_units, activation='relu')(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(fc_units, activation='relu')(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = models.Model(inputs, outputs, name="VGG16_scratch")
    return model

model = build_vgg16_scratch(input_shape=(*IMG_SIZE, 3), num_classes=num_classes, fc_units=1024, dropout_rate=0.5)
opt = optimizers.Adam(learning_rate=LR)
model.compile(optimizer=opt, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.optimizer = tf.keras.mixed_precision.LossScaleOptimizer(model.optimizer)

model.summary()

# ---------- callbacks ----------
cb_checkpoint = callbacks.ModelCheckpoint(CHECKPOINT_PATH, monitor="val_loss", save_best_only=True, verbose=1)
cb_reduce = callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-7, verbose=1)
cb_early = callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1)

# ---------- train ----------
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[cb_checkpoint, cb_reduce, cb_early],
    verbose=1
)

# ---------- plots: accuracy & loss ----------
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.title('Accuracy'); plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title('Loss'); plt.legend()

plt.tight_layout()
plt.savefig("accuracy_loss_curves_scratch.png")
plt.show()
print("Saved: accuracy_loss_curves_scratch.png")

# ---------- evaluate on test ----------
print("\nEvaluating on test set...")
test_loss, test_acc = model.evaluate(test_ds, verbose=1)
print(f"Test Accuracy: {test_acc*100:.2f}%, Test Loss: {test_loss:.4f}")

# ---------- confusion matrix & classification report ----------
y_true = []
y_pred = []
for batch_imgs, batch_labels in test_ds:
    preds = model.predict(batch_imgs)
    y_true.extend(batch_labels.numpy())
    y_pred.extend(np.argmax(preds, axis=1))

y_true = np.array(y_true, dtype=np.int32)
y_pred = np.array(y_pred, dtype=np.int32)

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_folders, yticklabels=class_folders)
plt.title("Confusion Matrix")
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix_scratch.png")
plt.show()
print("Saved: confusion_matrix_scratch.png")

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_folders))

# ---------- final save ----------
model.save(FINAL_MODEL_PATH)
print(f"Saved final model to: {FINAL_MODEL_PATH}")
