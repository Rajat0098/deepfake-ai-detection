import argparse
import os
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from preprocess import load_video_dataset, MAX_FRAMES, IMG_SIZE

def build_cnn_lstm_model():
    cnn_base = EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        pooling="avg"
    )
    cnn_base.trainable = False

    frame_input = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    features = cnn_base(frame_input)
    features = layers.Dense(256, activation="relu")(features)
    frame_model = models.Model(frame_input, features)

    video_input = layers.Input(shape=(MAX_FRAMES, IMG_SIZE, IMG_SIZE, 3))
    encoded_frames = layers.TimeDistributed(frame_model)(video_input)

    x = layers.LSTM(128, return_sequences=False)(encoded_frames)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    output = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(video_input, output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
    )
    return model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=2)
    args = parser.parse_args()

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_video_dataset(args.dataset)

    print("Train:", X_train.shape, y_train.shape)
    print("Val:", X_val.shape, y_val.shape)
    print("Test:", X_test.shape, y_test.shape)

    if len(X_train) == 0:
        raise ValueError("No training videos found. Check dataset folder structure.")

    model = build_cnn_lstm_model()
    model.summary()

    os.makedirs("../models", exist_ok=True)

    callbacks = [
        ModelCheckpoint("../models/deepfake_cnn_lstm.h5", save_best_only=True, monitor="val_accuracy", mode="max"),
        EarlyStopping(patience=4, restore_best_weights=True, monitor="val_loss")
    ]

    validation_data = (X_val, y_val) if len(X_val) else None

    model.fit(
        X_train,
        y_train,
        validation_data=validation_data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks
    )

    model.save("../models/deepfake_cnn_lstm_final.h5")

    if len(X_test):
        preds = (model.predict(X_test) > 0.5).astype(int).reshape(-1)
        print(confusion_matrix(y_test, preds))
        print(classification_report(y_test, preds, target_names=["Real", "Fake"]))

if __name__ == "__main__":
    main()
