import cv2
import numpy as np
from pathlib import Path

IMG_SIZE = 224
MAX_FRAMES = 20


def extract_faces_from_video(video_path, max_frames=MAX_FRAMES, img_size=IMG_SIZE):

    face_cascade = cv2.CascadeClassifier(
        str(Path(cv2.__file__).parent / "data" / "haarcascade_frontalface_default.xml")
    )

    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        return []

    frame_indexes = np.linspace(0, total_frames - 1, max_frames).astype(int)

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

            face = frame[y:y + h, x:x + w]

        else:
            face = frame

        face = cv2.resize(face, (img_size, img_size))

        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

        face = face / 255.0

        frames.append(face)

    cap.release()

    while len(frames) < max_frames:

        if len(frames) > 0:
            frames.append(frames[-1])

        else:
            frames.append(np.zeros((img_size, img_size, 3)))

    return np.array(frames[:max_frames], dtype=np.float32)


def load_video_dataset(dataset_dir):

    dataset_dir = Path(dataset_dir)

    def load_split(split):

        X = []
        y = []

        for label_name, label in [("real", 0), ("fake", 1)]:

            folder = dataset_dir / split / label_name

            if not folder.exists():
                continue

            for video_path in folder.glob("*"):

                if video_path.suffix.lower() not in [".mp4", ".avi", ".mov", ".mkv"]:
                    continue

                frames = extract_faces_from_video(video_path)

                X.append(frames)

                y.append(label)

        return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)

    return (
        load_split("train"),
        load_split("val"),
        load_split("test"),
    )