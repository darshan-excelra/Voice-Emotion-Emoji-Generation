# debug_model.py
import os, numpy as np, pickle, traceback
import tensorflow as tf

BASE = os.path.abspath(".")
FEATS = os.path.join(BASE, "data", "preprocessed", "features.npy")
LABS  = os.path.join(BASE, "data", "preprocessed", "emotions.npy")
MODEL = os.path.join(BASE, "models", "emotion_model.h5")
ENC   = os.path.join(BASE, "models", "label_encoder.pkl")

def safe_load(path):
    print("Exists:", path, os.path.exists(path))
    if os.path.exists(path):
        try:
            if path.endswith(".npy"):
                a = np.load(path, allow_pickle=True)
                print(" -> shape:", getattr(a, "shape", None), "dtype:", a.dtype)
                return a
            elif path.endswith(".pkl"):
                with open(path, "rb") as f:
                    return pickle.load(f)
            else:
                return None
        except Exception as e:
            print("Failed to load", path, ":", e)
            traceback.print_exc()
            return None
    return None

print("== Files ==")
X = safe_load(FEATS)
y = safe_load(LABS)
le = safe_load(ENC)
print("Model file exists:", os.path.exists(MODEL))

# If features loaded, show a few feature vectors
if X is not None and X.size > 0:
    print("\nFirst 3 feature vectors:")
    for i in range(min(3, X.shape[0])):
        print(i, X[i][:8])
else:
    print("\nWARNING: features.npy is EMPTY or missing.")

# labels
if y is not None:
    unique, counts = np.unique(y, return_counts=True)
    print("\nLabel distribution:")
    for u, c in zip(unique, counts):
        print(f"  {u}: {c}")
else:
    print("\nWARNING: emotions.npy not found.")

# prediction test
if os.path.exists(MODEL) and X is not None and X.size > 0:
    print("\nLoading model...")
    model = tf.keras.models.load_model(MODEL)

    x0 = X[0]
    if x0.ndim == 1:
        x0 = x0.reshape(1, -1)

    preds = model.predict(x0)[0]
    print("\nRaw preds:", preds)
    print("Sum = ", preds.sum())

    if le is not None:
        print("Classes:", list(le.classes_))
        top = int(preds.argmax())
        print("Top index:", top)
        print("Emotion predicted:", le.inverse_transform([top])[0])
    else:
        print("Label encoder missing.")
else:
    print("\nCannot run model test.")
