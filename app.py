# app.py
from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load trained model
model_path = os.path.join("model", "stress_model.pkl")
model = joblib.load(model_path)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        hours_studied = float(request.form["hours_studied"])
        sleep_hours = float(request.form["sleep_hours"])

        # Prepare input
        features = np.array([[hours_studied, sleep_hours]])
        prediction = model.predict(features)[0]

        return render_template("result.html", 
                               hours_studied=hours_studied,
                               sleep_hours=sleep_hours,
                               prediction=prediction)
    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == "__main__":
    app.run(debug=True)
