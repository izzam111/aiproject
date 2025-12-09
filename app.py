from flask import Flask, request, render_template, jsonify
import os
import joblib
import pandas as pd
from features import extract_features

# --- Flask App Setup ---
app = Flask(__name__)

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "rf_resume_model.joblib")

# Load trained model
model = joblib.load(MODEL_PATH)
print(f"Model loaded from: {MODEL_PATH}")


# --- Helper Function: Get Improvement Tips ---
def generate_tips(features):
    tips = []

    if features.get('total_words', 0) < 50:
        tips.append("Add more content to your resume (at least 50 words).")

    if features.get('keyword_count', 0) < 2:
        tips.append("Include more relevant keywords for your field.")

    if features.get('total_sentences', 0) < 3:
        tips.append("Add more structured sentences with clear achievements.")

    return tips


# --- Routes ---
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    resume_text = request.form.get("resume_text", "")

    if not resume_text.strip():
        return jsonify({"error": "Resume text cannot be empty."}), 400

    # Extract features
    features = extract_features(resume_text)

    # ---- FIX: If extract_features() returns a LIST, convert to DICT ----
    if isinstance(features, list):
        try:
            feature_names = model.feature_names_in_   # sklearn stores names here
            features = dict(zip(feature_names, features))
        except:
            return jsonify({"error": "Model feature names unavailable."}), 500

    # Ensure it's a dictionary
    if not isinstance(features, dict):
        return jsonify({"error": "Feature extraction failed."}), 500

    # Create dataframe for model
    features_df = pd.DataFrame([features])

    # Predict score
    score = model.predict(features_df)[0]

    # Generate tips
    tips = generate_tips(features)

    return jsonify({
        "predicted_score": round(score, 2),
        "improvement_tips": tips
    })


# --- Run App ---
if __name__ == "__main__":
    app.run(debug=True)
