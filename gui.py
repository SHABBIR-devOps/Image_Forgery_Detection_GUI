import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from scipy.spatial import cKDTree

# Import ELA function from ela.py
from ela import ela_detection

# ---------------- Copy-Move Detection Function ----------------
def copy_move_detection_fast(image_path, block_size=16, threshold=12, step=8):
    img = cv2.imread(image_path)
    if img is None:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    features = []
    positions = []

    for y in range(0, h - block_size + 1, step):
        for x in range(0, w - block_size + 1, step):
            block = gray[y:y+block_size, x:x+block_size]
            dct = cv2.dct(np.float32(block))
            feature = dct[:4, :4].flatten()
            features.append(feature)
            positions.append((x, y))

    features = np.array(features)
    positions = np.array(positions)

    tree = cKDTree(features)
    pairs = tree.query_pairs(r=threshold)

    mask = np.zeros((h, w), dtype=np.uint8)

    for i, j in pairs:
        x1, y1 = positions[i]
        x2, y2 = positions[j]
        if abs(x1 - x2) > block_size or abs(y1 - y2) > block_size:
            mask[y1:y1+block_size, x1:x1+block_size] = 255
            mask[y2:y2+block_size, x2:x2+block_size] = 255

    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return mask

# ---------------- GUI Class ----------------
class ForgeryDetectionGUI:
    def __init__(self, master):
        self.master = master
        self.master.title("Image Forgery Detection System")
        self.master.geometry("900x500")
        self.master.resizable(False, False)

        self.img_path = ""
        self.original_img = None

        # ---------------- Buttons ----------------
        btn_frame = tk.Frame(master)
        btn_frame.pack(pady=10)

        tk.Button(btn_frame, text="Upload Image", command=self.open_image, width=20, bg="lightblue").grid(row=0, column=0, padx=5)
        tk.Button(btn_frame, text="Run Copy-Move", command=self.detect_copy_move, width=20, bg="lightgreen").grid(row=0, column=1, padx=5)
        tk.Button(btn_frame, text="Run ELA", command=self.run_ela, width=20, bg="grey").grid(row=0, column=2, padx=5)
        tk.Button(btn_frame, text="Clear", command=self.clear_all, width=20, bg="lightgrey").grid(row=0, column=3, padx=5)

        # ---------------- Image Labels ----------------
        self.img_label = tk.Label(master)
        self.img_label.pack(side="left", padx=10, pady=10)

        self.result_label = tk.Label(master)
        self.result_label.pack(side="right", padx=10, pady=10)

        # ---------------- Status ----------------
        self.status_label = tk.Label(master, text="Status: Waiting for image...", fg="blue")
        self.status_label.pack(pady=5)

    # ---------------- Image Functions ----------------
    def open_image(self):
        self.img_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png")])
        if self.img_path:
            self.original_img = cv2.imread(self.img_path)
            if self.original_img is None:
                messagebox.showerror("Error", "Failed to read the selected image!")
                return
            self.display_image(self.original_img, self.img_label)
            self.status_label.config(text=f"Status: Loaded {self.img_path}", fg="blue")

    def display_image(self, img, label, max_size=(400, 400)):
        h, w = img.shape[:2]
        ratio = min(max_size[0]/w, max_size[1]/h)
        new_size = (int(w*ratio), int(h*ratio))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb).resize(new_size)
        photo = ImageTk.PhotoImage(img_pil)
        label.config(image=photo)
        label.image = photo

    # ---------------- Detection Functions ----------------
    def detect_copy_move(self):
        if not self.img_path:
            messagebox.showwarning("Warning", "Please select an image first!")
            return

        mask = copy_move_detection_fast(self.img_path, block_size=16, threshold=12, step=8)
        if mask is None:
            messagebox.showerror("Error", "Failed to process image for Copy-Move!")
            return

        overlay = self.original_img.copy()
        overlay[mask==255] = [0,0,255]
        alpha = 0.5
        output = cv2.addWeighted(overlay, alpha, self.original_img, 1-alpha, 0)

        self.display_image(output, self.result_label)
        self.status_label.config(text="Status: Copy-Move detection completed", fg="green")

    def run_ela(self):
        if not self.img_path:
            messagebox.showwarning("Warning", "Please select an image first!")
            return

        try:
            mask = ela_detection(self.img_path)
            ela_img_pil = Image.fromarray(mask).convert("L")
            ela_img_resized = ela_img_pil.resize((400,400))
            photo = ImageTk.PhotoImage(ela_img_resized)

            self.result_label.config(image=photo)
            self.result_label.image = photo
            self.status_label.config(text="Status: ELA completed (B&W)", fg="purple")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to perform ELA!\n{e}")

    def clear_all(self):
        self.img_label.config(image='')
        self.result_label.config(image='')
        self.status_label.config(text="Status: Waiting for image...", fg="blue")
        self.img_path = ""
        self.original_img = None
