import os
import tensorflow as tf
from tensorflow.keras.models import load_model
from transformers import pipeline

print("Attempting to load Sentiment pipeline...")
try:
    sentiment_pipeline = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
    print("Sentiment pipeline loaded.")
except Exception as e:
    print(f"Error loading Sentiment pipeline: {e}")

print("Attempting to load Tomato model...")
TOMATO_MODEL_PATH = 'tomato_stage_model.h5'
if os.path.exists(TOMATO_MODEL_PATH):
    try:
        tomato_model = load_model(TOMATO_MODEL_PATH)
        print("Tomato model loaded.")
    except Exception as e:
        print(f"Error loading Tomato model: {e}")
else:
    print("Tomato model file not found.")
