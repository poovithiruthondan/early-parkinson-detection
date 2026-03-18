from flask import Flask, render_template, request
import pickle
import numpy as np
import requests
import os
import librosa
import pandas as pd

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = "uploads"

# =========================
# Ensure folders exist
# =========================
os.makedirs("uploads", exist_ok=True)

# =========================
# Load ML Model & Scaler
# =========================
try:
    model = pickle.load(open("models/model.pkl", "rb"))
    scaler = pickle.load(open("models/scaler.pkl", "rb"))
    print("✅ Model Loaded Successfully")
except Exception as e:
    print("❌ Model Loading Failed:", e)
    model = None
    scaler = None

# =========================
# ThingSpeak Config
# =========================
CHANNEL_ID = "3270249"
READ_API_KEY = "VLAAPWNEZNKUS7FD"

# =========================
# HOME
# =========================
@app.route("/")
def home():
    return render_template("home.html")

# =========================
# DASHBOARD (Live IoT)
# =========================
@app.route("/dashboard")
def dashboard():
    feeds = []
    try:
        url = f"https://api.thingspeak.com/channels/{CHANNEL_ID}/feeds.json?api_key={READ_API_KEY}&results=20"
        response = requests.get(url, timeout=5)
        data = response.json()
        feeds = data.get("feeds", [])
    except Exception as e:
        print("ThingSpeak Error:", e)

    return render_template("dashboard.html", feeds=feeds)

# =========================
# ANALYTICS (Future AI Graph)
# =========================
@app.route("/analytics")
def analytics():
    pulse_data = []
    future_prediction = 0

    try:
        url = f"https://api.thingspeak.com/channels/{CHANNEL_ID}/feeds.json?api_key={READ_API_KEY}&results=50"
        response = requests.get(url, timeout=5)
        data = response.json()

        df = pd.DataFrame(data.get("feeds", []))

        if "field3" in df:
            df["field3"] = pd.to_numeric(df["field3"], errors="coerce")
            pulse = df["field3"].dropna()

            if len(pulse) > 5:
                future_prediction = pulse.rolling(5).mean().iloc[-1]

            pulse_data = list(pulse.tail(20))

    except Exception as e:
        print("Analytics Error:", e)

    return render_template("analytics.html",
                           pulse=pulse_data,
                           future=round(float(future_prediction), 2))

# =========================
# ML PREDICTION (22 Features)
# =========================
@app.route("/predict", methods=["GET", "POST"])
def predict():
    result = None
    error = None

    if request.method == "POST":

        if model is None or scaler is None:
            error = "Model not loaded properly."
            return render_template("predict.html", result=result, error=error)

        try:
            values = []

            for i in range(22):
                val = request.form.get(f"feature{i}")
                values.append(float(val))

            arr = np.array(values).reshape(1, -1)
            arr = scaler.transform(arr)
            prediction = model.predict(arr)

            result = "⚠️ High Parkinson Risk" if prediction[0] == 1 else "✅ Healthy"

        except Exception as e:
            error = f"Prediction Error: {str(e)}"

    return render_template("predict.html", result=result, error=error)

# =========================
# AUDIO BASED PREDICTION
# =========================
@app.route("/audio", methods=["GET", "POST"])
def audio():
    result = None
    error = None

    if request.method == "POST":

        if model is None or scaler is None:
            error = "Model not loaded properly."
            return render_template("audio.html", result=result, error=error)

        try:
            file = request.files.get("audio")

            if not file or file.filename == "":
                error = "No file selected"
            else:
                path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
                file.save(path)

                # Extract MFCC Features
                y, sr = librosa.load(path, duration=5)
                mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=22).T, axis=0)

                mfcc = mfcc.reshape(1, -1)
                mfcc = scaler.transform(mfcc)

                prediction = model.predict(mfcc)
                result = "⚠️ High Parkinson Risk" if prediction[0] == 1 else "✅ Healthy"

        except Exception as e:
            error = f"Audio Processing Error: {str(e)}"

    return render_template("audio.html", result=result, error=error)

# =========================
# RUN SERVER
# =========================
if __name__ == "__main__":
    app.run(debug=True)