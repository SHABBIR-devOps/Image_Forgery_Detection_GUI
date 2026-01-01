import cv2
import numpy as np
from scipy.spatial import cKDTree

def copy_move_detection(image_path, block_size=16, threshold=12, step=8):
    """
    Copy-Move Forgery Detection using DCT features and KDTree (fast)
    
    Parameters:
        image_path (str): path to input image
        block_size (int): size of block for DCT
        threshold (float): distance threshold to consider blocks similar
        step (int): step size for overlapping blocks
    
    Returns:
        mask (numpy.ndarray): binary mask with detected forged regions
    """
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Image not found or cannot be opened.")
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    features = []
    positions = []

    # Step 1: Extract DCT features
    
    for y in range(0, h - block_size + 1, step):
        for x in range(0, w - block_size + 1, step):
            block = gray[y:y+block_size, x:x+block_size]
            dct = cv2.dct(np.float32(block))
            feature = dct[:4, :4].flatten()  # top-left 4x4 coefficients
            features.append(feature)
            positions.append((x, y))

    features = np.array(features)
    positions = np.array(positions)

    # Step 2: KDTree for fast neighbor search

    tree = cKDTree(features)
    pairs = tree.query_pairs(r=threshold)

    mask = np.zeros((h, w), dtype=np.uint8)

    for i, j in pairs:
        x1, y1 = positions[i]
        x2, y2 = positions[j]
        if abs(x1 - x2) > block_size or abs(y1 - y2) > block_size:
            mask[y1:y1+block_size, x1:x1+block_size] = 255
            mask[y2:y2+block_size, x2:x2+block_size] = 255

    # Step 3: Morphological cleanup

    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return mask

# ------------------- Example Usage -------------------
if __name__ == "__main__":
    image_path = "test_image.jpg"  
    mask = copy_move_detection(image_path, block_size=16, threshold=12, step=8)

    # Highlight detected regions in red

    img = cv2.imread(image_path)
    img[mask==255] = [0,0,255]

    # Show result

    cv2.imshow("Copy-Move Forgery Detection", img)
    cv2.imshow("Mask", mask)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Optional: save output

    cv2.imwrite("cmfd_result.png", img)
    cv2.imwrite("cmfd_mask.png", mask)
