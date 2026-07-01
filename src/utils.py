import cv2
import numpy as np
from PIL import Image

# Sign display colors (BGR for OpenCV)
SIGN_COLORS = {
    "stop": (0, 0, 220),               # red
    "no_entry": (0, 60, 200),          # dark red
    "pedestrian_crossing": (200, 140, 0)  # blue-orange
}

def pil_to_cv2(pil_image):
    """Convert PIL image to OpenCV BGR format."""
    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

def cv2_to_pil(cv2_image):
    """Convert OpenCV BGR image to PIL RGB format."""
    return Image.fromarray(cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB))

def draw_prediction_box(cv2_image, class_name, confidence):
    """
    Draws a colored label box on an OpenCV image.
    Returns annotated image.
    """
    img = cv2_image.copy()
    h, w = img.shape[:2]
    color = SIGN_COLORS.get(class_name, (0, 200, 0))

    label = f"{class_name.replace('_', ' ').upper()}  {confidence:.1f}%"

    # Background bar
    cv2.rectangle(img, (0, 0), (w, 45), color, -1)
    cv2.putText(img, label, (10, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return img

def format_sign_name(raw_name: str) -> str:
    """Converts 'no_entry' → 'No Entry'"""
    return raw_name.replace("_", " ").title()