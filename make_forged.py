import cv2
import os

INPUT_DIR = "input_image"
OUTPUT_DIR = "output_image"

# Create output folder if it does not exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

image_count = 0

# Loop through all images in input folder
for filename in os.listdir(INPUT_DIR):
    if filename.lower().endswith((".jpg", ".jpeg", ".png")):

        input_path = os.path.join(INPUT_DIR, filename)
        output_path = os.path.join(OUTPUT_DIR, filename)

        # Read image
        img = cv2.imread(input_path)

        if img is None:
            print(f"Cannot read image: {filename}")
            continue

        height, width, _ = img.shape

        # Check minimum image size for safe processing
        if height < 150 or width < 150:
            print(f"Image too small, skipped: {filename}")
            continue

        # Copy–move forgery simulation
        patch = img[20:120, 20:120].copy()
        img[height - 140: height - 40, width - 140: width - 40] = patch

        # Save forged image to output folder
        cv2.imwrite(output_path, img)
        image_count += 1

        print(f"Saved: {output_path}")

print(f"\n Total {image_count} images saved to output folder")
