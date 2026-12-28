# Voice Emotion Recognition & Emoji Generation

## Project Overview
A deep learning-based application that identifies human emotions from voice recordings and displays corresponding emojis.

## Features
- Voice recording through microphone.
- Audio file upload.
- Speech emotion recognition.
- Emoji generation based on detected emotions.
- Emotion confidence scores.
- Recent detection history.

## Technologies Used
- Python
- TensorFlow / Keras
- Flask
- Librosa
- NumPy
- Scikit-learn
- HTML, CSS and JavaScript

## Model
The project uses a trained deep learning model with MFCC audio features to classify emotions.

## Supported Emotions
- Happy
- Sad
- Angry
- Calm
- Neutral
- Fearful
- Disgust
- Surprised

## How to Run

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install dependencies using `pip install -r requirements.txt`.
4. Start the application:

```bash
python src/chat_system.py
```

5. Open `http://127.0.0.1:5000` in your browser.

## Author
Darshan R

GitHub: https://github.com/darshan-excelra

## Screenshots

### 1. Application Home Page
![Home Page](screenshots/empty.png)

### 2. Voice Recording Detection
![Record Detection](screenshots/record-detection.png)

### 3. Audio Upload Detection
![Upload Detection](screenshots/upload-detection.png)