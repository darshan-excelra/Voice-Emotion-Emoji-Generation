# src/chat_system.py
import os
import tempfile
import traceback
from flask import Flask, request, jsonify, render_template

# make sure the templates folder is resolved relative to project root
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
TEMPLATES = os.path.join(BASE_DIR, "templates")

app = Flask(__name__, template_folder=TEMPLATES)

# --- load your detector and mapper (they should use absolute paths internally) ---
from emotion_detection import EmotionDetector
from emoji_mapper import EmojiMapper

# instantiate once at module-level
try:
    detector = EmotionDetector()   # must load model + encoder + scaler inside that class
    print("EmotionDetector loaded.")
except Exception as e:
    detector = None
    print("Warning: EmotionDetector failed to initialize:", e)

try:
    mapper = EmojiMapper()
    print("EmojiMapper loaded.")
except Exception as e:
    mapper = None
    print("Warning: EmojiMapper failed to initialize:", e)

# optional: pydub (ffmpeg) for conversion if you need to support non-wav uploads
try:
    from pydub import AudioSegment  # noqa: F401
    PYDUB_AVAILABLE = True
except Exception:
    PYDUB_AVAILABLE = False

@app.route("/")
def home():
    return render_template("chat.html")


@app.route("/api/detect-emotion", methods=["POST"])
def detect():
    # Defensive checks
    if detector is None:
        return jsonify({"error": "Server error: model not loaded"}), 500
    if mapper is None:
        return jsonify({"error": "Server error: emoji mapper not loaded"}), 500

    audio_file = request.files.get("audio")
    if not audio_file:
        return jsonify({"error": "No audio file uploaded"}), 400

    tmp_dir = tempfile.mkdtemp()
    in_path = os.path.join(tmp_dir, audio_file.filename)

    try:
        # save incoming file
        audio_file.save(in_path)

        # OPTIONAL: convert to WAV if EmotionDetector expects WAV
        # if not in_path.lower().endswith(".wav") and PYDUB_AVAILABLE:
        #     wav_path = os.path.join(tmp_dir, "converted.wav")
        #     try:
        #         audio = AudioSegment.from_file(in_path)
        #         audio.export(wav_path, format="wav")
        #         in_path = wav_path
        #     except Exception:
        #         # conversion failed -> continue and try to let detector handle it or return error
        #         pass

        # call your detector (should return (emotion_str, probs_dict))
        emotion, probs = detector.predict(in_path)

        # map to emoji
        emoji = mapper.get_emoji(emotion)

        return jsonify({
            "emotion": emotion,
            "emoji": emoji,
            "probs": probs
        }), 200

    except Exception as e:
        tb = traceback.format_exc()
        return jsonify({"error": "Prediction failed", "detail": str(e), "trace": tb}), 500

    finally:
        # cleanup
        try:
            if os.path.exists(in_path):
                os.remove(in_path)
            # try to remove tmp_dir if empty
            if os.path.isdir(tmp_dir):
                try:
                    os.rmdir(tmp_dir)
                except OSError:
                    # dir not empty or removal failed, ignore
                    pass
        except Exception:
            pass


if __name__ == "__main__":
    # Run from project root so relative paths behave consistently
    os.chdir(BASE_DIR)
    app.run(host="127.0.0.1", port=5000, debug=True)
