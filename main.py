import tkinter as tk
from gui import ForgeryDetectionGUI  # matches the class name in gui.py

if __name__ == "__main__":
    root = tk.Tk()
    app = ForgeryDetectionGUI(root)
    root.mainloop()
