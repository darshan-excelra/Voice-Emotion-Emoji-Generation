# src/emotion_detection.py
import os, pickle, numpy as np
from tensorflow.keras.models import load_model
from feature_extraction import extract_features

class EmotionDetector:
    def __init__(self, model_path="models/emotion_model.h5",
                 encoder_path="models/label_encoder.pkl", scaler_path="models/scaler.pkl"):
        base = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.model = load_model(os.path.join(base, model_path))
        with open(os.path.join(base, encoder_path), "rb") as f:
            self.encoder = pickle.load(f)
        with open(os.path.join(base, scaler_path), "rb") as f:
            self.scaler = pickle.load(f)

    def predict(self, wav_path):
        feat = extract_features(wav_path, n_mfcc=40, max_len=200)   # (200,40)
        x_flat = feat.reshape(1, -1)
        x_scaled = self.scaler.transform(x_flat)
        x_in = x_scaled.reshape(1, feat.shape[0], feat.shape[1], 1)
        preds = self.model.predict(x_in)[0]
        idx = int(preds.argmax())
        emotion = self.encoder.inverse_transform([idx])[0]
        probs = { self.encoder.classes_[i]: float(preds[i]) for i in range(len(preds)) }
        return emotion, probs


# Test run
if __name__ == "__main__":
    print("Model path:", MODEL_PATH)
    print("Encoder path:", ENCODER_PATH)
