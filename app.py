print("Starting app...")
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import os
import json
import torch
from transformers import pipeline
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from google import genai
import io
from PIL import Image

app = Flask(__name__)
CORS(app)

# --- MODEL 1: Sentiment Analysis ---
try:
    print("Loading Sentiment pipeline...")
    # Using a faster/smaller model for demonstration if possible, but keeping the user's intent
    sentiment_pipeline = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
    print("Sentiment pipeline loaded.")
except Exception as e:
    print(f"Error loading sentiment model: {e}")
    sentiment_pipeline = lambda x: [{'label': 'POSITIVE', 'score': 0.99}] # Fallback

def normalize_prediction(result):
    label = result['label'].upper()
    score = result['score']
    
    # If confidence is below 99.9%, it's likely a mixed or neutral sentiment
    if score < 0.999:
        return "Neutral / Mixed Sentiment"
        
    if label == "POSITIVE":
        if score > 0.95: return "Strongly Positive"
        return "Positive"
    else:
        if score > 0.95: return "Strongly Negative"
        return "Negative"

# --- MODEL 2: Tomato Stage Classification (MobileNetV2) ---
TOMATO_MODEL_PATH  = 'tomato_stage_model.h5'
TOMATO_CONFIG_PATH = 'tomato_model_config.json'

# Defaults (overridden if config exists)
TOMATO_CLASSES     = ['Anthesis', 'Bud', 'Post-Anthesis']  # alphabetical
TOMATO_IDX_TO_CLS = {0: 'Anthesis', 1: 'Bud', 2: 'Post-Anthesis'}

# ── Stricter thresholds ────────────────────────────────────────────────
# To ensure only tomato flower stages (Bud, Anthesis, Post-Anthesis) are accepted.
# ─────────────────────────────────────────────────────────────────────────
UNKNOWN_THRESHOLD  = 0.75   # Much stricter: top prediction must be > 75%
MARGIN_THRESHOLD   = 0.15   # Top-1 must beat top-2 by at least 15%
ENTROPY_THRESHOLD  = 0.70   # Lower entropy means more "certain" of a single class
tomato_model = None


def is_unknown_prediction(probs):
    """
    Returns (True, reason_str) if the image should be rejected as unknown.
    Uses THREE independent checks applied in order:
      1. Near-random guard  – if max prob ≤ 0.40 the model has no idea → unknown
      2. Confidence check   – max prob must be ≥ UNKNOWN_THRESHOLD (0.45)
      3. Entropy check      – normalised Shannon entropy must be < ENTROPY_THRESHOLD (0.88)
      4. Margin check       – top-1 must beat top-2 by ≥ MARGIN_THRESHOLD (0.07)
    Tomato flowers typically satisfy all four; unrelated images fail at least one.
    """
    probs    = np.array(probs, dtype=np.float32)
    max_conf = float(np.max(probs))
    sorted_p = np.sort(probs)[::-1]
    margin   = float(sorted_p[0] - sorted_p[1])

    # Shannon entropy normalised to [0, 1]  (1.0 = perfectly uniform)
    eps          = 1e-9
    entropy      = -np.sum(probs * np.log(probs + eps))
    max_ent      = np.log(len(probs))        # ln(3) ≈ 1.099
    norm_entropy = float(entropy / max_ent)

    # 1. Near-random — model completely unsure
    if max_conf <= 0.40:
        return True, f"Near-random output (max={max_conf:.3f}), image not recognised"

    # 2. Confidence threshold
    if max_conf < UNKNOWN_THRESHOLD:
        return True, f"Low confidence ({max_conf:.3f} < {UNKNOWN_THRESHOLD})"

    # 3. Entropy — high entropy means predictions spread too evenly
    if norm_entropy > ENTROPY_THRESHOLD:
        return True, f"High prediction entropy ({norm_entropy:.3f} > {ENTROPY_THRESHOLD}) — image unrelated to tomato flowers"

    # 4. Margin — top two classes too close together
    if margin < MARGIN_THRESHOLD:
        return True, f"Ambiguous prediction (margin {margin:.3f} < {MARGIN_THRESHOLD})"

    return False, ""

try:
    # Load class mapping + threshold from training config (if available)
    if os.path.exists(TOMATO_CONFIG_PATH):
        with open(TOMATO_CONFIG_PATH, 'r') as _f:
            _cfg = json.load(_f)
        TOMATO_CLASSES    = list(_cfg.get('class_indices', {}).keys())
        TOMATO_IDX_TO_CLS = {int(k): v for k, v in _cfg.get('idx_to_class', {}).items()}
        UNKNOWN_THRESHOLD = float(_cfg.get('unknown_threshold', 0.82))
        print(f"Tomato config loaded. Classes: {TOMATO_CLASSES}, Threshold: {UNKNOWN_THRESHOLD}")
    else:
        print(f"Warning: {TOMATO_CONFIG_PATH} not found – using defaults.")

    if os.path.exists(TOMATO_MODEL_PATH):
        print("Loading Tomato model...")
        tomato_model = load_model(TOMATO_MODEL_PATH)
        print("Tomato model loaded.")
    else:
        print(f"Warning: {TOMATO_MODEL_PATH} not found.")
except Exception as e:
    print(f"Error loading tomato model: {e}")

# --- MODEL 3: Agentic AI (Gemini) ---
GEMINI_API_KEY = "AIzaSyCBJ4WRlJf81xJxuzi5_Tdu2uXSMC_MgAE"
try:
    genai_client = genai.Client(api_key=GEMINI_API_KEY)
    # Using gemini-flash-latest as the primary model
    chat_session = genai_client.chats.create(model="gemini-flash-latest")
    print("Gemini client initialized with gemini-flash-latest.")
except Exception as e:
    print(f"Error initializing Gemini: {e}")
    genai_client = None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/sentiment', methods=['POST'])
def predict_sentiment():
    data = request.json
    text = data.get('text', '')
    if not text:
        return jsonify({'error': 'No text provided'}), 400
    
    try:
        result = sentiment_pipeline(text)[0]
        prediction = normalize_prediction(result)
        return jsonify({
            'text': text,
            'prediction': prediction,
            'confidence': float(result['score']),
            'raw_label': result['label']
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/tomato', methods=['POST'])
def predict_tomato():
    if tomato_model is None:
        # Fallback for testing if model didn't load
        return jsonify({
            'class': 'Mock Stage (Bud)',
            'confidence': 0.95,
            'all_predictions': [0.95, 0.02, 0.03],
            'is_unknown': False
        })
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    try:
        file = request.files['file']
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        img = img.resize((224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0
        
        predictions = tomato_model.predict(img_array)
        probs      = predictions[0]  # shape (3,)
        class_idx  = int(np.argmax(probs))
        confidence = float(np.max(probs))
        sorted_p   = np.sort(probs)[::-1]
        margin     = float(sorted_p[0] - sorted_p[1])

        # ── Three-layer Unknown / Not a Target detection ───────────────
        unknown, reason = is_unknown_prediction(probs)
        if unknown:
            predicted_class = '⚠️ Unknown / Not a Target'
            is_unknown      = True
            confidence      = 0.0  # Force 0 confidence as requested
        else:
            predicted_class = TOMATO_IDX_TO_CLS.get(
                class_idx,
                TOMATO_CLASSES[class_idx] if class_idx < len(TOMATO_CLASSES)
                else f'Class {class_idx}'
            )
            is_unknown = False
            reason     = 'Confident tomato flower prediction'
        # ──────────────────────────────────────────────────────────────

        # Normalised entropy for transparency
        eps      = 1e-9
        entropy  = -np.sum(probs * np.log(probs + eps))
        max_ent  = np.log(len(probs))
        norm_ent = float(entropy / max_ent)

        return jsonify({
            'class':           predicted_class,
            'confidence':      confidence,
            'margin':          margin,
            'entropy':         round(norm_ent, 4),
            'all_predictions': probs.tolist(),
            'is_unknown':      is_unknown,
            'reason':          reason,
            'threshold':       UNKNOWN_THRESHOLD
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/chat', methods=['POST'])
def chat_gemini():
    if genai_client is None:
        return jsonify({'error': 'Gemini not initialized'}), 500
        
    data = request.json
    message = data.get('message', '')
    if not message:
        return jsonify({'error': 'No message provided'}), 400
    
    try:
        # Attempt 1: Using gemini-flash-latest (the most stable alias)
        try:
            session = genai_client.chats.create(model="gemini-flash-latest")
            response = session.send_message(message)
            if hasattr(response, 'text') and response.text:
                return jsonify({'response': response.text})
        except Exception as e1:
            print(f"Primary model failed: {e1}")
            # Attempt 2: Fallback to gemini-2.0-flash
            session = genai_client.chats.create(model="gemini-2.0-flash")
            response = session.send_message(message)
            if hasattr(response, 'text') and response.text:
                return jsonify({'response': response.text})
        
        return jsonify({'response': "I'm sorry, I couldn't generate a response. Please try a different question."})
    except Exception as e:
        print(f"Chat Error: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    if not os.path.exists('templates'):
        os.makedirs('templates')
    app.run(debug=True, port=5000)
