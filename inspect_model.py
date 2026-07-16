# inspect_model.py
import os, numpy as np, pickle, glob, traceback
import tensorflow as tf
import librosa

BASE = os.path.abspath(".")
MODEL_P = os.path.join(BASE, "models", "emotion_model.h5")
ENC_P   = os.path.join(BASE, "models", "label_encoder.pkl")
SCALER_P= os.path.join(BASE, "models", "scaler.pkl")
DATA_DIR = os.path.join(BASE, "data", "RAVDESS")
TEST_FILES = []

# choose up to 6 WAVs from RAVDESS (change if you use other location)
for root,_,files in os.walk(DATA_DIR):
    for f in files:
        if f.lower().endswith(".wav"):
            TEST_FILES.append(os.path.join(root,f))
        if len(TEST_FILES) >= 6:
            break
    if len(TEST_FILES) >= 6:
        break

# fallback: add any temp.wav in project root used by UI
if os.path.exists(os.path.join(BASE, "temp.wav")):
    TEST_FILES.insert(0, os.path.join(BASE, "temp.wav"))

print("MODEL:", MODEL_P, "exists:", os.path.exists(MODEL_P))
print("ENCODER:", ENC_P, "exists:", os.path.exists(ENC_P))
print("SCALER:", SCALER_P, "exists:", os.path.exists(SCALER_P))
print("Number of test files found:", len(TEST_FILES))
if TEST_FILES:
    print("examples:", TEST_FILES[:3])

# load encoder
le = None
if os.path.exists(ENC_P):
    with open(ENC_P, "rb") as f:
        le = pickle.load(f)
    print("LabelEncoder classes (order):", list(le.classes_))
else:
    print("Label encoder missing")

# load scaler
scaler = None
if os.path.exists(SCALER_P):
    with open(SCALER_P, "rb") as f:
        scaler = pickle.load(f)
    try:
        print("Scaler mean shape:", getattr(scaler, "mean_", None) and np.array(scaler.mean_).shape)
        print("Scaler mean (first 8):", np.array(scaler.mean_)[:8])
    except Exception as e:
        print("Could not read scaler mean:", e)
else:
    print("Scaler missing (inference will use raw features)")

# load model
model = None
if os.path.exists(MODEL_P):
    model = tf.keras.models.load_model(MODEL_P)
    print("Loaded model. Input shape:", model.input_shape, "Output units:", model.output_shape)
else:
    print("Model missing — need to train first")

# feature extraction helper: adjust to your extractor if different
def extract_mfcc_mean(path, n_mfcc=40):
    y, sr = librosa.load(path, sr=22050, mono=True)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return np.mean(mfcc.T, axis=0)

# run predictions on a few files
if model is not None and len(TEST_FILES)>0:
    for f in TEST_FILES[:6]:
        try:
            feats = extract_mfcc_mean(f)
            print("\nFILE:", os.path.relpath(f, BASE))
            print(" raw feat (first 8):", feats[:8])
            # apply scaler if present
            if scaler is not None:
                feats_s = scaler.transform(feats.reshape(1,-1))
                print(" scaled feat (first 8):", feats_s[0][:8])
                x = feats_s
            else:
                x = feats.reshape(1,-1)
            # reshape to model input if needed
            if len(model.input_shape)==3 and x.ndim==2:
                x = x.reshape((1, x.shape[1], 1))
            preds = model.predict(x)[0]
            print(" raw preds (all):", np.round(preds, 4))
            print(" sum preds:", float(preds.sum()))
            top = int(preds.argmax())
            print(" top_index:", top, " top_label:", (le.inverse_transform([top])[0] if le is not None else top), " prob:", float(preds[top]))
        except Exception as e:
            print(" FAILED for file", f, ":", e)
            traceback.print_exc()

else:
    print("Model or test files missing — nothing to predict.")
