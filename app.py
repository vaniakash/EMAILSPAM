"""
Email Spam Detection System - Flask Web App
Run: python app.py
"""
import os, pickle
from flask import Flask, request, jsonify, render_template
from train_model import train_and_save

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")

def load_model():
    if not os.path.exists(MODEL_PATH):
        print("[*] No model found. Training now...")
        return train_and_save()
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

model = load_model()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "No text provided"}), 400

    prediction = model.predict([text])[0]
    proba = model.predict_proba([text])[0]
    classes = model.classes_.tolist()
    confidence = dict(zip(classes, [round(p * 100, 2) for p in proba]))

    return jsonify({
        "prediction": prediction,
        "label": "🚨 SPAM" if prediction == "spam" else "✅ HAM (Legitimate)",
        "confidence": confidence,
        "spam_pct": confidence.get("spam", 0),
        "ham_pct": confidence.get("ham", 0),
    })

@app.route("/retrain", methods=["POST"])
def retrain():
    global model
    model = train_and_save()
    return jsonify({"status": "Model retrained successfully!"})

if __name__ == "__main__":
    print("\n🚀 Email Detection System running at http://127.0.0.1:5000\n")
    app.run(debug=False, port=5000)
