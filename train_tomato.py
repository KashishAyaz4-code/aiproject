"""
train_tomato.py
---------------
Trains a MobileNetV2-based classifier on 3 tomato flower stages:
    Bud | Anthesis | Post-Anthesis

When the max softmax confidence of any prediction falls below
UNKNOWN_THRESHOLD the prediction is treated as "Unknown / Not a Target".

Usage:
    python train_tomato.py

Outputs:
    tomato_stage_model.h5   – trained Keras model
    tomato_model_config.json – saved class names + threshold
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# ─────────────────────────────────────────────
#  Paths & constants
# ─────────────────────────────────────────────
TRAIN_DIR  = 'tomato_dataset/tomato-flower/train/images'   # has Bud/ Anthesis/ Post-Anthesis/
IMG_SIZE   = (224, 224)
BATCH_SIZE = 8
EPOCHS     = 40
STEPS_PER_EPOCH = 100
VALIDATION_STEPS = 25
UNKNOWN_THRESHOLD = 0.75   # Much stricter: top prediction must be > 75%

CLASSES = ['Anthesis', 'Bud', 'Post-Anthesis']   # alphabetical (Keras sorts dirs)

MODEL_PATH  = 'tomato_stage_model.h5'
CONFIG_PATH = 'tomato_model_config.json'

# ─────────────────────────────────────────────
#  Sanity check
# ─────────────────────────────────────────────
if not os.path.exists(TRAIN_DIR):
    raise FileNotFoundError(
        f"Training directory not found: {TRAIN_DIR}\n"
        "Make sure the tomato_dataset folder is in the project root."
    )

# Verify all 3 class folders exist
for cls in CLASSES:
    cls_path = os.path.join(TRAIN_DIR, cls)
    if not os.path.isdir(cls_path):
        raise FileNotFoundError(
            f"Class folder missing: {cls_path}\n"
            "Run organize_tomato.py first if images are not yet sorted."
        )
    n = len([f for f in os.listdir(cls_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    print(f"  {cls}: {n} images")

# ─────────────────────────────────────────────
#  Data generators (80 / 20 split from train)
# ─────────────────────────────────────────────
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=25,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    zoom_range=0.2,
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=[0.8, 1.2],
    validation_split=0.20
)

val_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.20
)

print("\nLoading training data …")
train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

print("Loading validation data …")
val_gen = val_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

NUM_CLASSES  = train_gen.num_classes
CLASS_INDICES = train_gen.class_indices          # {'Anthesis': 0, 'Bud': 1, 'Post-Anthesis': 2}
IDX_TO_CLASS  = {v: k for k, v in CLASS_INDICES.items()}

print(f"\nClasses detected: {CLASS_INDICES}")
print(f"Training samples : {train_gen.samples}")
print(f"Validation samples: {val_gen.samples}")

# ─────────────────────────────────────────────
#  Model: MobileNetV2 + custom head
# ─────────────────────────────────────────────
print("\nBuilding model …")
base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

# Full fine-tuning: Unfreeze all layers for maximum accuracy
for layer in base.layers:
    layer.trainable = True

x = base.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
output = Dense(NUM_CLASSES, activation='softmax')(x)

model = Model(inputs=base.input, outputs=output)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5), # Lower learning rate for full fine-tuning
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=['accuracy']
)

model.summary()

# ─────────────────────────────────────────────
#  Callbacks
# ─────────────────────────────────────────────
callbacks = [
    EarlyStopping(
        monitor='val_accuracy',
        patience=4,
        restore_best_weights=True,
        verbose=1
    ),
    ModelCheckpoint(
        MODEL_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

# ─────────────────────────────────────────────
#  Train
# ─────────────────────────────────────────────
print("\nStarting training …\n")
history = model.fit(
    train_gen,
    steps_per_epoch=STEPS_PER_EPOCH,
    validation_data=val_gen,
    validation_steps=VALIDATION_STEPS,
    epochs=EPOCHS,
    callbacks=callbacks
)

# ─────────────────────────────────────────────
#  Evaluate & report best accuracy
# ─────────────────────────────────────────────
best_val_acc = max(history.history['val_accuracy'])
print(f"\nBest validation accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")

# Save final model (best weights already restored by EarlyStopping)
model.save(MODEL_PATH)
print(f"Model saved → {MODEL_PATH}")

# ─────────────────────────────────────────────
#  Save config (class mapping + threshold)
# ─────────────────────────────────────────────
config = {
    "class_indices": CLASS_INDICES,
    "idx_to_class":  {str(k): v for k, v in IDX_TO_CLASS.items()},
    "unknown_threshold": UNKNOWN_THRESHOLD,
    "num_classes": NUM_CLASSES,
    "img_size": list(IMG_SIZE),
    "model_path": MODEL_PATH
}
with open(CONFIG_PATH, 'w') as f:
    json.dump(config, f, indent=2)
print(f"Config saved  → {CONFIG_PATH}")

# ─────────────────────────────────────────────
#  Quick self-test on one batch
# ─────────────────────────────────────────────
print("\nRunning quick self-test …")
val_gen.reset()
X_batch, y_batch = next(val_gen)
preds = model.predict(X_batch, verbose=0)

correct = 0
for i in range(len(preds)):
    conf     = float(np.max(preds[i]))
    pred_idx = int(np.argmax(preds[i]))
    true_idx = int(np.argmax(y_batch[i]))
    pred_cls = IDX_TO_CLASS[pred_idx] if conf >= UNKNOWN_THRESHOLD else "Unknown / Not a Target"
    true_cls = IDX_TO_CLASS[true_idx]
    match    = "✓" if pred_cls == true_cls else "✗"
    correct += (pred_cls == true_cls)
    print(f"  [{match}] True: {true_cls:<15} Pred: {pred_cls:<25} Conf: {conf:.3f}")

print(f"\nSelf-test accuracy: {correct}/{len(preds)} = {correct/len(preds)*100:.1f}%")
print("\n✅ Training complete!\n")
