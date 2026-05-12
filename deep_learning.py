import numpy as np
import random
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split, KFold
from tensorflow.keras.applications import VGG16, EfficientNetB3, DenseNet121, ResNet50, ResNet152V2
from tensorflow.keras.layers import Input, GlobalAveragePooling2D, Concatenate, Dropout, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.losses import Huber
from tensorflow.keras.metrics import MeanAbsoluteError
from tensorflow.keras.callbacks import EarlyStopping

# Placeholder for missing functions in provided code
def create_model(base_model):
    input_left = Input(shape=(224, 224, 3))
    input_right = Input(shape=(224, 224, 3))
    
    encoded_left = base_model(input_left)
    encoded_right = base_model(input_right)
    
    pooled_left = GlobalAveragePooling2D()(encoded_left)
    pooled_right = GlobalAveragePooling2D()(encoded_right)
    
    merged = Concatenate()([pooled_left, pooled_right])
    dropout = Dropout(0.5)(merged)
    output = Dense(1)(dropout)
    
    return Model(inputs=[input_left, input_right], outputs=output)

def custom_loss(y_true, y_pred):
    return tf.reduce_mean(tf.square(y_true - y_pred))

# Set random seeds for reproducibility
seed_value = 42
np.random.seed(seed_value)
random.seed(seed_value)
tf.random.set_seed(seed_value)

# Define the base models
base_models = {
    'VGG16': VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3)),
    'EfficientNet': EfficientNetB3(weights='imagenet', include_top=False, input_shape=(224, 224, 3)),
    'DenseNet': DenseNet121(weights='imagenet', include_top=False, input_shape=(224, 224, 3)),
    'ResNet50': ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3)),
    'ResNet152V2': ResNet152V2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
}

# --- DATA PREPARATION ---
# Note: The tomato dataset needs to be converted to a CSV format for this specific script
# This is a placeholder. You need to create 'train_data' and 'test_data' DataFrames.
try:
    # Attempting to load a placeholder or error out gracefully
    train_data = pd.read_csv('dataset_metadata.csv') 
    train_data, test_data = train_test_split(train_data, test_size=0.2, random_state=42)
except FileNotFoundError:
    print("Error: 'dataset_metadata.csv' not found. This script requires a CSV mapping images to 'normalized_score'.")
    train_data = pd.DataFrame()
    test_data = pd.DataFrame()

if train_data.empty:
    exit(1)

# Set up the K-fold cross-validation
kfold = KFold(n_splits=5, shuffle=True, random_state=42)

avg_train_losses = []
avg_val_losses = []
df_predictions = pd.DataFrame()

# Loop over each base model name
for base_model_name, base_model in base_models.items():
    train_losses_fold = []
    val_losses_fold = []
    test_losses_fold = []
    test_mae_fold = []
    fold_predictions = []

    # Loop over each fold
    for fold, (train_index, val_index) in enumerate(kfold.split(train_data), 1):
        print(f"Fold: {fold} | Model: {base_model_name}")

        train_data_fold = train_data.iloc[train_index]
        val_data_fold = train_data.iloc[val_index]

        datagen = ImageDataGenerator(
            rescale=1.0 / 255.0,
            rotation_range=10,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True
        )

        # Set up generators (Requires images to be in paths specified in the CSV)
        train_generator = datagen.flow_from_dataframe(
            dataframe=train_data_fold, x_col='Left_image', y_col='normalized_score',
            batch_size=8, seed=42, shuffle=True, class_mode='raw', target_size=(224, 224)
        )

        train_generator_right = datagen.flow_from_dataframe(
            dataframe=train_data_fold, x_col='Right_image', y_col='normalized_score',
            batch_size=8, seed=42, shuffle=True, class_mode='raw', target_size=(224, 224)
        )

        val_generator = datagen.flow_from_dataframe(
            dataframe=val_data_fold, x_col='Left_image', y_col='normalized_score',
            batch_size=8, seed=42, shuffle=True, class_mode='raw', target_size=(224, 224)
        )

        val_generator_right = datagen.flow_from_dataframe(
            dataframe=val_data_fold, x_col='Right_image', y_col='normalized_score',
            batch_size=8, seed=42, shuffle=True, class_mode='raw', target_size=(224, 224)
        )

        model = create_model(base_model)
        model.compile(optimizer='adam', loss=custom_loss, metrics=[MeanAbsoluteError()])
        early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

        # Training (Using one batch for demonstration, adjust as needed)
        train_images_left, train_labels_left = next(train_generator)
        train_images_right, train_labels_right = next(train_generator_right)
        val_images_left, val_labels_left = next(val_generator)
        val_images_right, val_labels_right = next(val_generator_right)

        history = model.fit(
            [train_images_left, train_images_right], train_labels_right,  
            validation_data=([val_images_left, val_images_right], val_labels_right),
            epochs=5, verbose=2, callbacks=[early_stopping]
        )

        train_losses_fold.append(history.history['loss'])
        val_losses_fold.append(history.history['val_loss'])

        # Save weights locally
        model.save_weights(f'model_{base_model_name}_fold{fold}.h5')

        print(f"Complete training for Fold {fold} | Model: {base_model_name}")

print("Training cycle finished.")
