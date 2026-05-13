# Deepfake AI Detection System Using CNN-LSTM

This project contains:
- backend: FastAPI API for image/video prediction
- ml: training and preprocessing scripts
- frontend: React upload UI

## Dataset structure

Create:

dataset/
  train/
    real/
    fake/
  val/
    real/
    fake/
  test/
    real/
    fake/

Put videos inside real/fake folders.

## Train model

cd ml
python train_cnn_lstm.py --dataset ../dataset --epochs 10

Model will be saved in:

models/deepfake_cnn_lstm.h5

## Run backend

cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload

API docs:

http://127.0.0.1:8000/docs

## Run frontend

cd frontend
npm install
npm run dev
