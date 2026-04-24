from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request


MODEL_PATH = Path("models/diabetes_model.joblib")
FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Cholesterol",
    "HbA1c",
]

app = Flask(__name__)


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file not found. Run 'python train.py' first."
        )
    return joblib.load(MODEL_PATH)


model = load_model()

GENERAL_PRECAUTIONS = [
    "Limit sugar and refined carbohydrates, and choose high-fiber meals.",
    "Exercise at least 30 minutes most days (walking, cycling, or light cardio).",
    "Monitor glucose, blood pressure, and cholesterol regularly.",
    "Stay hydrated and avoid smoking and excessive alcohol intake.",
    "Use this tool as support only, and follow medical advice for diagnosis.",
]

HIGH_RISK_PRECAUTIONS = [
    "Book a doctor consultation soon for proper diagnosis and a personalized care plan.",
    "Track fasting and post-meal glucose daily and maintain a log.",
    "Reduce sugary drinks, white bread, and processed snacks immediately.",
    "Aim for regular exercise and weight management under guidance.",
    "Ask your doctor about HbA1c testing schedule and medication requirements.",
]

LOW_RISK_PRECAUTIONS = [
    "Continue balanced meals with controlled sugar and portion sizes.",
    "Maintain physical activity to keep insulin sensitivity healthy.",
    "Sleep 7-8 hours and manage stress to support blood sugar control.",
    "Repeat screening tests periodically, especially with family history.",
    "Seek medical advice if symptoms like excessive thirst or fatigue appear.",
]


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probability = None
    error = None
    risk_level = "General"
    precautions = GENERAL_PRECAUTIONS

    defaults = {
        "Pregnancies": "1",
        "Glucose": "130",
        "BloodPressure": "80",
        "SkinThickness": "20",
        "Insulin": "85",
        "BMI": "29.0",
        "DiabetesPedigreeFunction": "0.6",
        "Age": "45",
        "Cholesterol": "210",
        "HbA1c": "6.4",
    }

    if request.method == "POST":
        try:
            values = {}
            for col in FEATURE_COLUMNS:
                raw = request.form.get(col, defaults[col])
                values[col] = float(raw)
                defaults[col] = raw

            input_df = pd.DataFrame([values])
            pred = int(model.predict(input_df)[0])
            prob = float(model.predict_proba(input_df)[0][1])
            prediction = "High chance of diabetes" if pred == 1 else "Low chance of diabetes"
            probability = f"{prob * 100:.2f}%"
            if pred == 1:
                risk_level = "High Risk Precautions"
                precautions = HIGH_RISK_PRECAUTIONS
            else:
                risk_level = "Low Risk Maintenance Tips"
                precautions = LOW_RISK_PRECAUTIONS
        except ValueError:
            error = "Please enter valid numeric values in all fields."
        except Exception as exc:
            error = f"Prediction failed: {exc}"

    return render_template(
        "index.html",
        prediction=prediction,
        probability=probability,
        error=error,
        values=defaults,
        risk_level=risk_level,
        precautions=precautions,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
