# src/feature_extraction.py
import os
import librosa
import numpy as np

# ---------------------------------------
# NEW MFCC SEQUENCE FEATURE EXTRACTOR
# ---------------------------------------
def extract_features(path, n_mfcc=40, max_len=200):
    """
    Extract MFCC time-series (200x40) for emotion recognition.
    """
    try:
        y, sr = librosa.load(path, sr=22050)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)

        # pad / trim to fixed length
        if mfcc.shape[1] < max_len:
            pad = max_len - mfcc.shape[1]
            mfcc = np.pad(mfcc, ((0, 0), (0, pad)), mode='constant')
        else:
            mfcc = mfcc[:, :max_len]

        return mfcc.T   # shape: (200,40)

    except Exception as e:
        print("Error extracting MFCC:", e)
        return None

# ---------------------------------------
# BACKWARD COMPATIBILITY
# (Fixes your 'extract_mfcc not defined' error)
# ---------------------------------------
extract_mfcc = extract_features


# ---------------------------------------
# MAIN EXTRACTION SCRIPT
# ---------------------------------------
def main():
    BASE_DIR = os.path.dirname(os.path.dirname(__file__))
    DATA_DIR = os.path.join(BASE_DIR, "data", "RAVDESS")
    OUT_DIR = os.path.join(BASE_DIR, "data", "preprocessed")

    os.makedirs(OUT_DIR, exist_ok=True)

    features = []
    emotions = []

    print("Scanning files in:", DATA_DIR)

    # Loop through all WAVs
    for root, dirs, files in os.walk(DATA_DIR):
        for file in files:
            if file.lower().endswith(".wav"):
                path = os.path.join(root, file)

                # EXTRACT label from filename
                parts = file.split("-")
                if len(parts) < 3:
                    print("Skipping bad file:", file)
                    continue

                emotion_id = int(parts[2])
                emotion_map = {
                    1: "neutral",
                    2: "calm",
                    3: "happy",
                    4: "sad",
                    5: "angry",
                    6: "fearful",
                    7: "disgust",
                    8: "surprised",
                }
                emotion = emotion_map.get(emotion_id, None)
                if emotion is None:
                    print("Unknown emotion in:", file)
                    continue

                # --- Extract features ---
                feat = extract_features(path)
                if feat is None:
                    print("Error processing", file)
                    continue

                features.append(feat)
                emotions.append(emotion)

    # Convert & save
    features = np.array(features)       # shape (N,200,40)
    emotions = np.array(emotions)

    print("Total samples:", len(features))
    print("Feature array shape:", features.shape)

    np.save(os.path.join(OUT_DIR, "features.npy"), features)
    np.save(os.path.join(OUT_DIR, "emotions.npy"), emotions)

    print("\nSaved features and emotions to:", OUT_DIR)


# Run script
if __name__ == "__main__":
    main()
