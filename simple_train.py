# simple_train.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib
import os

# Load dataset
data_path = os.path.join("data", "student_stress.csv")
df = pd.read_csv(data_path)

# Assume dataset has columns: ["hours_studied", "sleep_hours", "stress_level"]
X = df[["hours_studied", "sleep_hours"]]
y = df["stress_level"]   # Labels: Low, Medium, High

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Simple pipeline with scaling + logistic regression
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000))
])

# Train model
pipeline.fit(X_train, y_train)

# Save model
os.makedirs("model", exist_ok=True)
joblib.dump(pipeline, os.path.join("model", "stress_model.pkl"))

print("✅ Model trained and saved as model/stress_model.pkl")
