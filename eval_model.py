# src/eval_model.py
import os, numpy as np, pickle
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf

BASE = os.path.dirname(os.path.abspath(__file__))   # Correct base

X = np.load(os.path.join(BASE,"data","preprocessed","features.npy"), allow_pickle=True)
y = np.load(os.path.join(BASE,"data","preprocessed","emotions.npy"), allow_pickle=True).astype(str)
with open(os.path.join(BASE,"models","label_encoder.pkl"), "rb") as f:
    le = pickle.load(f)

# stack if needed
if X.ndim == 1 and hasattr(X[0],"__len__"):
    X = np.stack(X)

# scale using saved scaler
with open(os.path.join(BASE,"models","scaler.pkl"), "rb") as f:
    scaler = pickle.load(f)
X = scaler.transform(X)
X = X.reshape((X.shape[0], X.shape[1], 1))

model = tf.keras.models.load_model(os.path.join(BASE,"models","emotion_model.h5"))

y_enc = le.transform(y)
preds = model.predict(X)
y_pred = preds.argmax(axis=1)

print(classification_report(y_enc, y_pred, target_names=list(le.classes_)))
