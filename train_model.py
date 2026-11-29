import os
from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# File locations are resolved from this script so it works from any directory.
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "crop_recomendation.csv"
MODEL_FILE = BASE_DIR / "models" / "crop_recommendation_model.pkl"

# Create models directory if it does not exist
MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)

# Load dataset
data = pd.read_csv(DATA_FILE)

# Input features
features = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall"
]

# Target variable
target = "label"

X = data[features]
y = data[target]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Model training completed.")
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Save model
joblib.dump(model, MODEL_FILE)

print(f"Model saved to: {MODEL_FILE}")