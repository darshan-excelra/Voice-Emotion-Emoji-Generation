# src/model_training.py
import os, numpy as np, pickle
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, BatchNormalization, Flatten, Dense, Dropout, InputLayer
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

BASE = os.path.dirname(os.path.dirname(__file__))
FEAT_PATH = os.path.join(BASE, "data", "preprocessed", "features.npy")
LAB_PATH  = os.path.join(BASE, "data", "preprocessed", "emotions.npy")
MODELS_DIR = os.path.join(BASE, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

if not (os.path.exists(FEAT_PATH) and os.path.exists(LAB_PATH)):
    raise FileNotFoundError("Run feature_extraction.py first. Missing features or labels.")

X = np.load(FEAT_PATH, allow_pickle=True)
y = np.load(LAB_PATH, allow_pickle=True).astype(str)

# ensure numpy array
if X.ndim == 1 and hasattr(X[0], "__len__"):
    X = np.stack(X)

print("Loaded features shape:", X.shape)
print("Loaded labels shape:", y.shape)

# flatten per-sample for scaler, then reshape back
n_samples, tsteps, n_mfcc = X.shape
X_flat = X.reshape(n_samples, -1)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_flat)
with open(os.path.join(MODELS_DIR, "scaler.pkl"), "wb") as f:
    pickle.dump(scaler, f)

# restore shape and add channel dim
X_scaled = X_scaled.reshape(n_samples, tsteps, n_mfcc, 1)

le = LabelEncoder()
y_enc = le.fit_transform(y)
with open(os.path.join(MODELS_DIR, "label_encoder.pkl"), "wb") as f:
    pickle.dump(le, f)

num_classes = len(np.unique(y_enc))
print("Num classes:", num_classes)

# split
X_train, X_val, y_train, y_val = train_test_split(X_scaled, y_enc, test_size=0.15, random_state=42, stratify=y_enc)
print("Train/Val shapes:", X_train.shape, X_val.shape)

# build 2D CNN
def build_model(input_shape, num_classes):
    model = Sequential()
    model.add(InputLayer(input_shape=input_shape))
    model.add(Conv2D(32, (3,3), activation="relu", padding="same"))
    model.add(BatchNormalization())
    model.add(MaxPooling2D((2,2)))
    model.add(Conv2D(64, (3,3), activation="relu", padding="same"))
    model.add(BatchNormalization())
    model.add(MaxPooling2D((2,2)))
    model.add(Conv2D(128, (3,3), activation="relu", padding="same"))
    model.add(BatchNormalization())
    model.add(MaxPooling2D((2,2)))
    model.add(Flatten())
    model.add(Dense(256, activation="relu"))
    model.add(Dropout(0.5))
    model.add(Dense(num_classes, activation="softmax"))
    return model

input_shape = (tsteps, n_mfcc, 1)
model = build_model(input_shape, num_classes)
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

ckpt = os.path.join(MODELS_DIR, "emotion_model.h5")
callbacks = [
    ModelCheckpoint(ckpt, monitor="val_accuracy", save_best_only=True, verbose=1),
    EarlyStopping(monitor="val_accuracy", patience=8, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, verbose=1)
]

EPOCHS = 40    # increase for better results
BATCH_SIZE = 32

history = model.fit(X_train, y_train,
                    validation_data=(X_val, y_val),
                    epochs=EPOCHS,
                    batch_size=BATCH_SIZE,
                    callbacks=callbacks)

# final save (ModelCheckpoint already saved best)
model.save(ckpt)
print("Saved model to:", ckpt)
print("Saved label encoder and scaler to models/")
