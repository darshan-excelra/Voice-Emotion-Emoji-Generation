# predict_one.py
import os, librosa, numpy as np, pickle, tensorflow as tf
BASE = os.path.abspath(".")
MODEL = os.path.join(BASE, "models", "emotion_model.h5")
ENC = os.path.join(BASE, "models", "label_encoder.pkl")
SCALER = os.path.join(BASE, "models", "scaler.pkl")

# choose a wav you know
wav = r"data\RAVDESS\Actor_01\03-01-03-01-01-01-01.wav"

model = tf.keras.models.load_model(MODEL)
le = pickle.load(open(ENC,"rb"))
scaler = pickle.load(open(SCALER,"rb"))

y,sr = librosa.load(wav, sr=22050)
mf = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
max_len = 200
if mf.shape[1] < max_len:
    mf = np.pad(mf, ((0,0),(0,max_len-mf.shape[1])), mode='constant')
else:
    mf = mf[:, :max_len]
X = mf.T  # (200,40)
X_flat = X.reshape(1,-1)
X_scaled = scaler.transform(X_flat)
X_scaled = X_scaled.reshape(1, X.shape[0], X.shape[1], 1)
preds = model.predict(X_scaled)[0]
print("probs:", np.round(preds,4))
print("sum", preds.sum())
idx = preds.argmax()
print("pred label:", le.inverse_transform([idx])[0], "prob:", preds[idx])
