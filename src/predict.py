import numpy as np
import cv2
from tensorflow.keras.models import load_model
from PIL import Image

# ── Config ──────────────────────────────────────────────
MODEL_PATH = "models/traffic_sign_model.keras"
IMG_SIZE = (224, 224)
CLASS_NAMES = ["no_entry", "pedestrian_crossing", "stop"]

SIGN_MEANINGS = {
    "stop": "STOP — You must come to a complete stop.",
    "no_entry": "NO ENTRY — Do not enter this road.",
    "pedestrian_crossing": "PEDESTRIAN CROSSING — Watch for people crossing."
}

# ── Load Model Once ──────────────────────────────────────
model = load_model(MODEL_PATH)
print("✅ Model loaded successfully.")

# ── Predict from a PIL Image ─────────────────────────────
def predict_image(pil_image):
    """Takes a PIL image, returns (class_name, confidence, meaning)"""
    img = pil_image.resize(IMG_SIZE)
    img_array = np.array(img) / 255.0

    # Handle grayscale images
    if img_array.ndim == 2:
        img_array = np.stack([img_array] * 3, axis=-1)
    # Handle RGBA images
    if img_array.shape[-1] == 4:
        img_array = img_array[:, :, :3]

    img_array = np.expand_dims(img_array, axis=0)  # add batch dim

    predictions = model.predict(img_array, verbose=0)
    class_idx = np.argmax(predictions[0])
    confidence = float(predictions[0][class_idx]) * 100
    class_name = CLASS_NAMES[class_idx]
    meaning = SIGN_MEANINGS[class_name]

    return class_name, confidence, meaning


# ── Predict from a video file ────────────────────────────
def predict_video(video_path, output_path="output_video.avi", frame_skip=5):
    """
    Reads a video file, runs prediction every `frame_skip` frames,
    draws label on frame, saves annotated video.
    Returns list of (frame_number, class_name, confidence)
    """
    cap = cv2.VideoCapture(video_path)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = int(cap.get(cv2.CAP_PROP_FPS)) or 25

    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    results = []
    frame_count = 0
    last_label = ""
    last_conf = 0.0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Only predict every N frames (saves time)
        if frame_count % frame_skip == 0:
            pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            class_name, confidence, _ = predict_image(pil_img)
            last_label = class_name
            last_conf = confidence
            results.append((frame_count, class_name, confidence))

        # Draw label on every frame
        label_text = f"{last_label.upper()} ({last_conf:.1f}%)"
        cv2.rectangle(frame, (0, 0), (width, 40), (0, 0, 0), -1)
        cv2.putText(frame, label_text, (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        out.write(frame)
        frame_count += 1

    cap.release()
    out.release()
    print(f"✅ Annotated video saved to {output_path}")
    return results


# ── Quick test (run this file directly to verify) ────────
if __name__ == "__main__":
    from PIL import Image as PILImage
    import sys

    if len(sys.argv) > 1:
        img = PILImage.open(sys.argv[1])
        name, conf, meaning = predict_image(img)
        print(f"\n🪧 Sign     : {name}")
        print(f"📊 Confidence: {conf:.2f}%")
        print(f"💬 Meaning  : {meaning}")
    else:
        print("Usage: python src/predict.py path/to/image.jpg")