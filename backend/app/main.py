import os
import tempfile
import shutil
import tensorflow as tf
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from .utils import preprocess_uploaded_file

MODEL_PATH = os.getenv("MODEL_PATH", "../models/deepfake_cnn_lstm.h5")

app = FastAPI(title="Deepfake AI Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None

@app.on_event("startup")
def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        model = tf.keras.models.load_model(MODEL_PATH)
        print("Model loaded:", MODEL_PATH)
    else:
        print("Warning: model not found. Train the model first:", MODEL_PATH)

@app.get("/")
def home():
    return {"message": "Deepfake AI Detection API is running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    global model

    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded. Train model first.")

    suffix = os.path.splitext(file.filename)[1].lower()
    allowed = [".mp4", ".avi", ".mov", ".mkv", ".jpg", ".jpeg", ".png"]
    if suffix not in allowed:
        raise HTTPException(status_code=400, detail="Only video or image files are supported.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        input_tensor = preprocess_uploaded_file(tmp_path)
        probability = float(model.predict(input_tensor)[0][0])
        label = "Fake" if probability >= 0.5 else "Real"
        confidence = probability if label == "Fake" else 1 - probability

        return {
            "filename": file.filename,
            "prediction": label,
            "fake_probability": round(probability * 100, 2),
            "confidence": round(confidence * 100, 2)
        }
    finally:
        os.remove(tmp_path)
