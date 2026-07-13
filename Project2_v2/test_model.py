from pathlib import Path
import joblib

MODEL_PATH = Path("models/final_tess_model.joblib")

print(f"Looking for model at: {MODEL_PATH.resolve()}")

model = joblib.load(MODEL_PATH)

print("✅ Model loaded successfully")
print(type(model))