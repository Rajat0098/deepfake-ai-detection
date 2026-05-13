import cv2
import numpy as np
import os

IMG_SIZE = 224
MAX_FRAMES = 20

def preprocess_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("Invalid image file")

    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = image / 255.0

    frames = np.array([image for _ in range(MAX_FRAMES)], dtype=np.float32)
    return np.expand_dims(frames, axis=0)

def preprocess_video(video_path):
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        raise ValueError("Invalid video file")

    frame_indexes = np.linspace(0, total_frames - 1, MAX_FRAMES).astype(int)
    frames = []

    for idx in frame_indexes:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        success, frame = cap.read()
        if not success:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.2, 5)

        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
            frame = frame[y:y+h, x:x+w]

        frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = frame / 255.0
        frames.append(frame)

    cap.release()

    while len(frames) < MAX_FRAMES:
        frames.append(frames[-1] if frames else np.zeros((IMG_SIZE, IMG_SIZE, 3)))

    frames = np.array(frames[:MAX_FRAMES], dtype=np.float32)
    return np.expand_dims(frames, axis=0)

def preprocess_uploaded_file(file_path):
    ext = os.path.splitext(file_path)[1].lower()

    if ext in [".jpg", ".jpeg", ".png"]:
        return preprocess_image(file_path)

    return preprocess_video(file_path)
