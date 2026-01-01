import cv2
from PIL import Image, ImageTk

def prepare_image(img, size=(280, 280)):
    img = cv2.resize(img, size)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return ImageTk.PhotoImage(Image.fromarray(img))
