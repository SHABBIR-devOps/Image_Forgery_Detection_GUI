import cv2
import numpy as np
from PIL import Image, ImageChops, ImageEnhance
import os

def ela_detection(image_path, scale=20, threshold_value=15):
    """
    Perform Error Level Analysis (ELA) on the given image.
    Returns a binary mask (numpy array) highlighting potential tampered areas.
    
    Parameters:
    - image_path: path to input image
    - scale: brightness enhancement factor
    - threshold_value: threshold for binary mask
    """
    # Ensure temp folder exists
    if not os.path.exists("temp"):
        os.makedirs("temp")

    temp_path = os.path.join("temp", "ela_temp.jpg")

    # Open original image and save as JPEG to induce compression
    original = Image.open(image_path).convert("RGB")
    original.save(temp_path, "JPEG", quality=90)

    # Re-open compressed image
    compressed = Image.open(temp_path)

    # Calculate difference and enhance brightness
    diff = ImageChops.difference(original, compressed)
    diff = ImageEnhance.Brightness(diff).enhance(scale)

    # Convert to numpy array and grayscale
    ela_np = np.array(diff)
    gray = cv2.cvtColor(ela_np, cv2.COLOR_RGB2GRAY)

    # Threshold to get binary mask
    _, thresh = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY)

    return thresh
