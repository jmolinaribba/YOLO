"""
train_app.py - All-in-one GUI to build a dataset and train a YOLO model.

Workflow (one tab per step):
    1. Classes  -> define the objects you want to detect
    2. Capture  -> take pictures with your camera
    3. Label    -> draw a box around each object in each picture
    4. Train    -> train YOLO (PyTorch) and get a .pt model in <project>/models/

Run:   python train_app.py
"""
import json
import logging
import os
import queue
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import cv2
from PIL import Image, ImageTk

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
PALETTE = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
           "#00a8a8", "#c8a000", "#f032e6", "#808000", "#008080"]
ANSI = re.compile(r"\x1b\[[0-9;]*m")


# --------------------------------------------------------------------------- #
#  Dataset / project handling (no GUI here)
# --------------------------------------------------------------------------- #
class Project:
    """Folder layout:  images/  labels/  models/  classes.txt  (+ dataset_yolo/, runs/ when training)"""

    def __init__(self, root):
        self.root = Path(root)
        self.img_dir = self.root / "images"
        self.lbl_dir = self.root / "labels"
        self.model_dir = self.root / "models"
        for d in (self.img_dir, self.lbl_dir, self.model_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.classes_file = self.root / "classes.txt"
        self.classes = []
        if self.classes_file.exists():
            lines = self.classes_file.read_text(encoding="utf-8").splitlines()
            self.classes = [l.strip() for l in lines if l.strip()]

    def save_classes(self):
        self.classes_file.write_text("\n".join(self.classes), encoding="utf-8")

    def images(self):
        return sorted(p for p in self.img_dir.iterdir() if p.suffix.lower() in IMG_EXT)

    def label_path(self, img):
        return self.lbl_dir / (img.stem + ".txt")

    def read_boxes(self, img):
        """Returns a list of [class, x_center, y_center, w, h] (normalized 0-1)."""
        lp, boxes = self.label_path(img), []
        if lp.exists():
            for line in lp.read_text().splitlines():
                parts = line.split()
                if len(parts) == 5:
                    try:
                        boxes.append([int(parts[0])] + [float(v) for v in parts[1:]])
                    except ValueError:
                        pass
        return boxes

    def write_boxes(self, img, boxes):
        lp = self.label_path(img)
        if boxes:
            lp.write_text("\n".join(f"{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
                                    for c, x, y, w, h in boxes))
        elif lp.exists():
            lp.unlink()

    def count_class_usage(self, idx):
        return sum(1 for img in self.images() for b in self.read_boxes(img) if b[0] == idx)

    def remove_class(self, idx):
        """Remove a class, delete its boxes and shift the ids of the following classes."""
        for img in self.images():
            boxes = self.read_boxes(img)
            if not boxes:
                continue
            new = []
            for b in boxes:
                if b[0] == idx:
                    continue
                if b[0] > idx:
                    b[0] -= 1
                new.append(b)
            if new != boxes:
                self.write_boxes(img, new)
        del self.classes[idx]
        self.save_classes()

    def labeled_images(self):
        return [i for i in self.images() if self.read_boxes(i)]

    def build_dataset(self, val_frac=0.2):
        """Split labeled images into train/val and write data.yaml (YOLO format)."""
        labeled = self.labeled_images()
        if len(labeled) < 2:
            raise ValueError("Label at least 2 images before training (more is much better).")
        used = {b[0] for i in labeled for b in self.read_boxes(i)}
        if max(used) >= len(self.classes):
            raise ValueError("Some labels use a class that no longer exists. Review your labels.")

        random.Random(42).shuffle(labeled)
        n_val = min(max(1, round(len(labeled) * val_frac)), len(labeled) - 1)
        val, train = labeled[:n_val], labeled[n_val:]

        out = self.root / "dataset_yolo"
        if out.exists():
            shutil.rmtree(out)
        for split, items in (("train", train), ("val", val)):
            (out / "images" / split).mkdir(parents=True)
            (out / "labels" / split).mkdir(parents=True)
            for img in items:
                shutil.copy2(img, out / "images" / split / img.name)
                shutil.copy2(self.label_path(img), out / "labels" / split / (img.stem + ".txt"))

        names = "\n".join(f"  {i}: {json.dumps(n)}" for i, n in enumerate(self.classes))
        yaml_path = out / "data.yaml"
        yaml_path.write_text(
            f"path: {json.dumps(out.as_posix())}\ntrain: images/train\nval: images/val\nnames:\n{names}\n",
            encoding="utf-8")
        return yaml_path, len(train), len(val)


class QueueLogHandler(logging.Handler):
    """Sends Ultralytics log messages to the GUI through a queue."""

    def __init__(self, q):
        super().__init__()
        self.q = q

    def emit(self, record):
        try:
            self.q.put(("log", self.format(record)))
        except Exception:
            pass


def open_folder(path):
    path = str(path)
    if sys.platform.startswith("win"):
        os.startfile(path)
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])


# --------------------------------------------------------------------------- #
#  Main application
# --------------------------------------------------------------------------- #
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("YOLO Trainer - capture, label, train")
        self.geometry("1150x740")
        self.minsize(950, 620)

        # state
        self.project = None
        self.cap = None
        self.current_frame = None
        self.last_auto = 0.0
        self.imgs, self.cur, self.cur_pil, self.boxes = [], None, None, []
        self.scale, self.off = 1.0, (0, 0)
        self.drag_start, self.temp = None, None
        self._photo_key, self.photo = None, None
        self.q = queue.Queue()
        self.stop_flag = threading.Event()
        self.train_thread = None

        self._build_ui()
        self.bind("<Key>", self.on_key)
        self.bind("<space>", self.on_space)
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.open_project(Path(__file__).resolve().parent / "my_project")
        self.after(100, self._poll_queue)

    # ------------------------------------------------------------------ UI --
    def _build_ui(self):
        top = ttk.Frame(self, padding=6)
        top.pack(fill="x")
        ttk.Label(top, text="Project folder:").pack(side="left")
        self.proj_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.proj_var, state="readonly").pack(
            side="left", fill="x", expand=True, padx=6)
        ttk.Button(top, text="Open / New...", command=self.choose_project).pack(side="left")

        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=6, pady=6)
        tabs = []
        for title in ("1. Classes", "2. Capture", "3. Label", "4. Train"):
            f = ttk.Frame(self.nb, padding=8)
            self.nb.add(f, text=title)
            tabs.append(f)
        self._build_classes_tab(tabs[0])
        self._build_capture_tab(tabs[1])
        self._build_label_tab(tabs[2])
        self._build_train_tab(tabs[3])
        self.nb.bind("<<NotebookTabChanged>>", self.on_tab_changed)

    # -- tab 1: classes
    def _build_classes_tab(self, f):
        ttk.Label(f, text="Define the objects you want to detect (e.g. cat, dog, bottle).\n"
                          "Then go to the next tab to capture pictures.",
                  justify="left").pack(anchor="w", pady=(0, 10))
        row = ttk.Frame(f)
        row.pack(anchor="w")
        self.class_entry = ttk.Entry(row, width=30)
        self.class_entry.pack(side="left")
        self.class_entry.bind("<Return>", lambda e: self.add_class())
        ttk.Button(row, text="Add class", command=self.add_class).pack(side="left", padx=6)
        ttk.Button(row, text="Remove selected", command=self.remove_class).pack(side="left")

        self.class_lb = tk.Listbox(f, height=14, width=40, exportselection=False,
                                   font=("TkDefaultFont", 11))
        self.class_lb.pack(anchor="w", pady=10)

    # -- tab 2: capture
    def _build_capture_tab(self, f):
        ctrl = ttk.Frame(f)
        ctrl.pack(fill="x", pady=(0, 6))
        ttk.Label(ctrl, text="Camera index:").pack(side="left")
        self.cam_idx = tk.IntVar(value=0)
        ttk.Spinbox(ctrl, from_=0, to=10, width=4, textvariable=self.cam_idx).pack(side="left", padx=4)
        self.btn_cam = ttk.Button(ctrl, text="Start camera", command=self.toggle_camera, takefocus=False)
        self.btn_cam.pack(side="left", padx=4)
        self.btn_cap = ttk.Button(ctrl, text="Capture (Space)", command=self.capture,
                                  state="disabled", takefocus=False)
        self.btn_cap.pack(side="left", padx=4)

        self.auto_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(ctrl, text="Auto-capture every", variable=self.auto_var,
                        takefocus=False).pack(side="left", padx=(16, 2))
        self.auto_sec = tk.DoubleVar(value=1.0)
        ttk.Spinbox(ctrl, from_=0.2, to=30, increment=0.2, width=5,
                    textvariable=self.auto_sec).pack(side="left")
        ttk.Label(ctrl, text="sec").pack(side="left", padx=2)
        self.count_var = tk.StringVar()
        ttk.Label(ctrl, textvariable=self.count_var).pack(side="right")

        ttk.Label(f, text="Tip: take 100+ pictures per class, changing angle, distance, lighting and background.",
                  foreground="#555").pack(anchor="w")
        self.preview = tk.Canvas(f, bg="#222", highlightthickness=0)
        self.preview.pack(fill="both", expand=True, pady=6)

    # -- tab 3: label
    def _build_label_tab(self, f):
        left = ttk.Frame(f, width=230)
        left.pack(side="left", fill="y", padx=(0, 8))
        left.pack_propagate(False)
        ttk.Label(left, text="Class to draw (keys 1-9)").pack(anchor="w")
        self.lbl_class_lb = tk.Listbox(left, height=6, exportselection=False,
                                       font=("TkDefaultFont", 11))
        self.lbl_class_lb.pack(fill="x")
        ttk.Label(left, text="Images  ([x] = labeled)").pack(anchor="w", pady=(10, 0))
        fr = ttk.Frame(left)
        fr.pack(fill="both", expand=True)
        self.img_lb = tk.Listbox(fr, exportselection=False)
        sb = ttk.Scrollbar(fr, command=self.img_lb.yview)
        self.img_lb.config(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.img_lb.pack(side="left", fill="both", expand=True)
        self.img_lb.bind("<<ListboxSelect>>", self.on_img_select)
        ttk.Button(left, text="Delete this image", command=self.delete_image).pack(fill="x", pady=(6, 0))

        right = ttk.Frame(f)
        right.pack(side="left", fill="both", expand=True)
        bar = ttk.Frame(right)
        bar.pack(fill="x", pady=(0, 4))
        ttk.Button(bar, text="< Prev (A)", command=lambda: self.go(-1)).pack(side="left")
        ttk.Button(bar, text="Next (D) >", command=lambda: self.go(1)).pack(side="left", padx=4)
        ttk.Button(bar, text="Undo last box (Z)", command=self.undo_box).pack(side="left", padx=(16, 4))
        ttk.Button(bar, text="Clear all boxes", command=self.clear_boxes).pack(side="left")
        ttk.Label(right, text="Drag with the mouse = draw box   |   Right-click a box = delete it   |   "
                              "Labels are saved automatically",
                  foreground="#555").pack(side="bottom", anchor="w", pady=(4, 0))
        self.canvas = tk.Canvas(right, bg="#222", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self.redraw())
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<Button-3>", self.on_right_click)
        self.canvas.bind("<Button-2>", self.on_right_click)

    # -- tab 4: train
    def _build_train_tab(self, f):
        opts = ttk.LabelFrame(f, text="Training settings", padding=8)
        opts.pack(fill="x")

        def field(r, c, text, widget):
            ttk.Label(opts, text=text).grid(row=r, column=c * 2, sticky="e", padx=(10, 4), pady=3)
            widget.grid(row=r, column=c * 2 + 1, sticky="w")

        self.model_var = tk.StringVar(value="yolov8n.pt")
        field(0, 0, "Base model:", ttk.Combobox(opts, textvariable=self.model_var, width=12, state="readonly",
                                               values=("yolov8n.pt", "yolov8s.pt", "yolov8m.pt")))
        self.epochs_var = tk.IntVar(value=50)
        field(0, 1, "Epochs:", ttk.Spinbox(opts, from_=1, to=1000, width=7, textvariable=self.epochs_var))
        self.imgsz_var = tk.IntVar(value=640)
        field(0, 2, "Image size:", ttk.Combobox(opts, textvariable=self.imgsz_var, width=7, state="readonly",
                                               values=(320, 416, 512, 640)))
        self.batch_var = tk.IntVar(value=8)
        field(1, 0, "Batch size:", ttk.Spinbox(opts, from_=1, to=128, width=7, textvariable=self.batch_var))
        self.val_var = tk.IntVar(value=20)
        field(1, 1, "Validation %:", ttk.Spinbox(opts, from_=10, to=40, width=7, textvariable=self.val_var))
        self.name_var = tk.StringVar(value="my_model")
        field(1, 2, "Output name:", ttk.Entry(opts, textvariable=self.name_var, width=14))

        self.summary_var = tk.StringVar()
        ttk.Label(f, textvariable=self.summary_var).pack(anchor="w", pady=(8, 0))

        btns = ttk.Frame(f)
        btns.pack(fill="x", pady=8)
        self.btn_start = ttk.Button(btns, text="Start training", command=self.start_training)
        self.btn_start.pack(side="left")
        self.btn_stop = ttk.Button(btns, text="Stop after this epoch", command=self.stop_training,
                                   state="disabled")
        self.btn_stop.pack(side="left", padx=6)
        ttk.Button(btns, text="Open models folder",
                   command=lambda: open_folder(self.project.model_dir)).pack(side="left")

        self.progress = ttk.Progressbar(f, mode="determinate")
        self.progress.pack(fill="x")
        self.status_var = tk.StringVar(value="Idle")
        ttk.Label(f, textvariable=self.status_var).pack(anchor="w", pady=2)

        fr = ttk.Frame(f)
        fr.pack(fill="both", expand=True)
        self.log_txt = tk.Text(fr, height=12, state="disabled", wrap="word", font=("Courier", 9))
        sb = ttk.Scrollbar(fr, command=self.log_txt.yview)
        self.log_txt.config(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.log_txt.pack(side="left", fill="both", expand=True)

    # ------------------------------------------------------------ project ---
    def choose_project(self):
        if self.train_thread and self.train_thread.is_alive():
            messagebox.showwarning("Busy", "Wait for the training to finish first.")
            return
        path = filedialog.askdirectory(title="Choose or create a project folder",
                                       initialdir=str(self.project.root.parent))
        if path:
            self.save_current_labels()
            self.open_project(path)

    def open_project(self, path):
        self.stop_camera()
        self.project = Project(path)
        self.proj_var.set(str(self.project.root))
        self.cur, self.cur_pil, self.boxes, self.imgs = None, None, [], []
        self.img_lb.delete(0, "end")
        self.canvas.delete("all")
        self.refresh_classes()
        self.update_count()
        self.update_train_summary()

    def on_tab_changed(self, _=None):
        self.save_current_labels()
        idx = self.nb.index("current")
        if idx != 1:
            self.stop_camera()
        if idx == 1:
            self.update_count()
        elif idx == 2:
            self.refresh_image_list()
            self.after(50, self.redraw)
        elif idx == 3:
            self.update_train_summary()

    # ------------------------------------------------------------ classes ---
    def refresh_classes(self):
        for lb in (self.class_lb, self.lbl_class_lb):
            sel = lb.curselection()
            lb.delete(0, "end")
            for i, n in enumerate(self.project.classes):
                lb.insert("end", f"[{i + 1}] {n}")
                lb.itemconfig(i, foreground=PALETTE[i % len(PALETTE)])
            if sel and sel[0] < len(self.project.classes):
                lb.selection_set(sel[0])
        if self.project.classes and not self.lbl_class_lb.curselection():
            self.lbl_class_lb.selection_set(0)

    def add_class(self):
        name = self.class_entry.get().strip()
        if not name:
            return
        if name in self.project.classes:
            messagebox.showwarning("Duplicate", f"Class '{name}' already exists.")
            return
        self.project.classes.append(name)
        self.project.save_classes()
        self.class_entry.delete(0, "end")
        self.refresh_classes()

    def remove_class(self):
        sel = self.class_lb.curselection()
        if not sel:
            return
        i = sel[0]
        name = self.project.classes[i]
        n = self.project.count_class_usage(i)
        msg = f"Remove class '{name}'?"
        if n:
            msg += f"\n\n{n} labeled box(es) use it and will be deleted."
        if not messagebox.askyesno("Remove class", msg):
            return
        self.save_current_labels()
        self.project.remove_class(i)
        if self.cur is not None and self.cur < len(self.imgs):
            self.boxes = self.project.read_boxes(self.imgs[self.cur])
        self.refresh_classes()

    # ------------------------------------------------------------ capture ---
    def toggle_camera(self):
        if self.cap:
            self.stop_camera()
            return
        cap = cv2.VideoCapture(int(self.cam_idx.get()))
        if not cap.isOpened():
            messagebox.showerror("Camera", "Could not open the camera. Try another index.")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap = cap
        self.last_auto = time.time()
        self.btn_cam.config(text="Stop camera")
        self.btn_cap.config(state="normal")
        self._update_preview()

    def stop_camera(self):
        if self.cap:
            self.cap.release()
            self.cap = None
        self.current_frame = None
        self.btn_cam.config(text="Start camera")
        self.btn_cap.config(state="disabled")
        self.preview.delete("all")

    def _update_preview(self):
        if not self.cap:
            return
        ok, frame = self.cap.read()
        if ok:
            self.current_frame = frame
            if self.auto_var.get():
                try:
                    interval = float(self.auto_sec.get())
                except tk.TclError:
                    interval = 1.0
                if time.time() - self.last_auto >= interval:
                    self.capture()
            w, h = max(self.preview.winfo_width(), 50), max(self.preview.winfo_height(), 50)
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            img.thumbnail((w, h))
            self.preview_photo = ImageTk.PhotoImage(img)
            self.preview.delete("all")
            self.preview.create_image(w // 2, h // 2, image=self.preview_photo)
        self.after(30, self._update_preview)

    def capture(self):
        if self.current_frame is None:
            return
        name = f"img_{time.strftime('%Y%m%d_%H%M%S')}_{int(time.time() * 1000) % 1000:03d}.jpg"
        ok, buf = cv2.imencode(".jpg", self.current_frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if ok:
            buf.tofile(str(self.project.img_dir / name))   # works with non-ASCII paths too
        self.last_auto = time.time()
        self.update_count()

    def update_count(self):
        self.count_var.set(f"Images in project: {len(self.project.images())}")

    def on_space(self, e):
        try:
            w = self.focus_get()
        except KeyError:
            w = None
        if isinstance(w, (tk.Entry, tk.Text)):
            return
        if self.nb.index("current") == 1 and self.cap:
            self.capture()

    # -------------------------------------------------------------- label ---
    def _img_label(self, p):
        return ("[x] " if self.project.label_path(p).exists() else "[ ] ") + p.name

    def refresh_image_list(self):
        cur_path = self.imgs[self.cur] if (self.cur is not None and self.cur < len(self.imgs)) else None
        self.imgs = self.project.images()
        self.img_lb.delete(0, "end")
        for p in self.imgs:
            self.img_lb.insert("end", self._img_label(p))
        if cur_path in self.imgs:
            self.cur = self.imgs.index(cur_path)
            self.img_lb.selection_set(self.cur)
        else:
            self.cur, self.cur_pil, self.boxes = None, None, []
            if self.imgs:
                self.load_image(0)
            else:
                self.redraw()

    def on_img_select(self, _=None):
        sel = self.img_lb.curselection()
        if sel and sel[0] != self.cur:
            self.load_image(sel[0])

    def load_image(self, idx):
        self.save_current_labels()
        p = self.imgs[idx]
        try:
            self.cur_pil = Image.open(p).convert("RGB")
        except Exception as ex:
            messagebox.showerror("Image", f"Could not open {p.name}:\n{ex}")
            return
        self.cur = idx
        self.boxes = self.project.read_boxes(p)
        self.img_lb.selection_clear(0, "end")
        self.img_lb.selection_set(idx)
        self.img_lb.see(idx)
        self._photo_key = None
        self.redraw()

    def save_current_labels(self):
        if self.cur is None or self.cur >= len(self.imgs) or self.cur_pil is None:
            return
        p = self.imgs[self.cur]
        self.project.write_boxes(p, self.boxes)
        text = self._img_label(p)
        if self.img_lb.get(self.cur) != text:
            self.img_lb.delete(self.cur)
            self.img_lb.insert(self.cur, text)
            self.img_lb.selection_set(self.cur)

    def go(self, delta):
        if not self.imgs:
            return
        idx = 0 if self.cur is None else min(max(self.cur + delta, 0), len(self.imgs) - 1)
        if idx != self.cur:
            self.load_image(idx)

    def selected_class(self):
        sel = self.lbl_class_lb.curselection()
        return sel[0] if sel else None

    def redraw(self):
        c = self.canvas
        c.delete("all")
        if self.cur_pil is None:
            c.create_text(c.winfo_width() // 2, c.winfo_height() // 2, fill="#aaa",
                          text="No images yet.\nCapture some in tab 2.")
            return
        cw, ch = max(c.winfo_width(), 50), max(c.winfo_height(), 50)
        iw, ih = self.cur_pil.size
        s = min(cw / iw, ch / ih)
        dw, dh = max(int(iw * s), 1), max(int(ih * s), 1)
        self.scale, self.off = s, ((cw - dw) // 2, (ch - dh) // 2)
        if self._photo_key != (self.cur, dw, dh):
            self.photo = ImageTk.PhotoImage(self.cur_pil.resize((dw, dh), Image.BILINEAR))
            self._photo_key = (self.cur, dw, dh)
        ox, oy = self.off
        c.create_image(ox, oy, anchor="nw", image=self.photo)
        for cls, x, y, w, h in self.boxes:
            x1, y1 = ox + (x - w / 2) * dw, oy + (y - h / 2) * dh
            x2, y2 = ox + (x + w / 2) * dw, oy + (y + h / 2) * dh
            col = PALETTE[cls % len(PALETTE)]
            c.create_rectangle(x1, y1, x2, y2, outline=col, width=2)
            name = self.project.classes[cls] if cls < len(self.project.classes) else f"#{cls}"
            c.create_text(x1 + 4, y1 + 3, anchor="nw", text=name, fill=col,
                          font=("TkDefaultFont", 10, "bold"))

    def on_press(self, e):
        if self.cur_pil is not None:
            self.drag_start, self.temp = (e.x, e.y), None

    def on_drag(self, e):
        if not self.drag_start:
            return
        if self.temp:
            self.canvas.delete(self.temp)
        cls = self.selected_class() or 0
        self.temp = self.canvas.create_rectangle(
            *self.drag_start, e.x, e.y, outline=PALETTE[cls % len(PALETTE)], width=2, dash=(4, 2))

    def on_release(self, e):
        if not self.drag_start:
            return
        x0, y0 = self.drag_start
        self.drag_start = None
        if self.temp:
            self.canvas.delete(self.temp)
            self.temp = None
        cls = self.selected_class()
        if cls is None:
            messagebox.showinfo("Select a class", "Create a class in tab 1 and select it on the left.")
            return
        iw, ih = self.cur_pil.size
        ox, oy = self.off
        dw, dh = iw * self.scale, ih * self.scale

        def norm(px, py):
            return min(max((px - ox) / dw, 0), 1), min(max((py - oy) / dh, 0), 1)

        nx0, ny0 = norm(x0, y0)
        nx1, ny1 = norm(e.x, e.y)
        xa, xb = sorted((nx0, nx1))
        ya, yb = sorted((ny0, ny1))
        if (xb - xa) * dw < 6 or (yb - ya) * dh < 6:      # ignore accidental clicks
            return
        self.boxes.append([cls, (xa + xb) / 2, (ya + yb) / 2, xb - xa, yb - ya])
        self.save_current_labels()
        self.redraw()

    def on_right_click(self, e):
        if self.cur_pil is None:
            return
        iw, ih = self.cur_pil.size
        ox, oy = self.off
        nx, ny = (e.x - ox) / (iw * self.scale), (e.y - oy) / (ih * self.scale)
        hits = [i for i, b in enumerate(self.boxes)
                if abs(nx - b[1]) <= b[3] / 2 and abs(ny - b[2]) <= b[4] / 2]
        if hits:
            del self.boxes[min(hits, key=lambda i: self.boxes[i][3] * self.boxes[i][4])]
            self.save_current_labels()
            self.redraw()

    def undo_box(self):
        if self.boxes:
            self.boxes.pop()
            self.save_current_labels()
            self.redraw()

    def clear_boxes(self):
        if self.boxes and messagebox.askyesno("Clear", "Delete all boxes of this image?"):
            self.boxes = []
            self.save_current_labels()
            self.redraw()

    def delete_image(self):
        if self.cur is None or not messagebox.askyesno("Delete", "Delete this image and its labels?"):
            return
        p, old = self.imgs[self.cur], self.cur
        self.cur, self.cur_pil, self.boxes = None, None, []
        p.unlink(missing_ok=True)
        self.project.label_path(p).unlink(missing_ok=True)
        self.refresh_image_list()
        if self.imgs:
            self.load_image(min(old, len(self.imgs) - 1))

    def on_key(self, e):
        if self.nb.index("current") != 2:
            return
        try:
            if isinstance(self.focus_get(), (tk.Entry, tk.Text)):
                return
        except KeyError:
            return
        k = e.keysym.lower()
        if k in ("a", "left"):
            self.go(-1)
        elif k in ("d", "right"):
            self.go(1)
        elif k == "z":
            self.undo_box()
        elif k.isdigit() and k != "0":
            i = int(k) - 1
            if i < len(self.project.classes):
                self.lbl_class_lb.selection_clear(0, "end")
                self.lbl_class_lb.selection_set(i)

    # -------------------------------------------------------------- train ---
    def update_train_summary(self):
        total = len(self.project.images())
        labeled = len(self.project.labeled_images())
        self.summary_var.set(f"Classes: {len(self.project.classes)}   |   "
                             f"Labeled images: {labeled} of {total}")

    def log(self, text):
        self.log_txt.config(state="normal")
        self.log_txt.insert("end", ANSI.sub("", text) + "\n")
        self.log_txt.see("end")
        self.log_txt.config(state="disabled")

    def start_training(self):
        if self.train_thread and self.train_thread.is_alive():
            return
        self.save_current_labels()
        try:
            epochs, imgsz, batch = int(self.epochs_var.get()), int(self.imgsz_var.get()), int(self.batch_var.get())
            val_frac = int(self.val_var.get()) / 100
        except (tk.TclError, ValueError):
            messagebox.showerror("Settings", "Please check the numeric training settings.")
            return
        name = re.sub(r"[^A-Za-z0-9_-]", "_", self.name_var.get().strip()) or "my_model"
        out = self.project.model_dir / f"{name}.pt"
        if out.exists() and not messagebox.askyesno("Overwrite?", f"{out.name} already exists. Overwrite it?"):
            return
        try:
            yaml_path, ntr, nva = self.project.build_dataset(val_frac)
        except Exception as ex:
            messagebox.showerror("Dataset", str(ex))
            return

        cfg = dict(data=str(yaml_path), model=self.model_var.get(), epochs=epochs, imgsz=imgsz,
                   batch=batch, name=name, project=str(self.project.root / "runs"), out=out)
        self.stop_flag.clear()
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.progress.config(value=0, maximum=epochs)
        self.status_var.set("Starting...")
        self.log(f"--- New training: {ntr} train / {nva} validation images, "
                 f"{len(self.project.classes)} classes ---")
        self.train_thread = threading.Thread(target=self._train_worker, args=(cfg,), daemon=True)
        self.train_thread.start()

    def stop_training(self):
        self.stop_flag.set()
        self.status_var.set("Stopping after the current epoch...")

    def _train_worker(self, cfg):
        handler = None
        LOGGER = None
        try:
            self.q.put(("log", "Loading PyTorch / Ultralytics (can take a while the first time)..."))
            import torch
            from ultralytics import YOLO
            from ultralytics.utils import LOGGER as _L
            LOGGER = _L
            handler = QueueLogHandler(self.q)
            LOGGER.addHandler(handler)

            if torch.cuda.is_available():
                device = "0"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
                self.q.put(("log", "No GPU found: training on CPU will be slow. Use a small model / few epochs."))
            self.q.put(("log", f"Device: {device}"))

            model = YOLO(cfg["model"])      # downloads pretrained weights the first time

            def on_epoch_end(trainer):
                m = trainer.metrics or {}
                self.q.put(("progress", trainer.epoch + 1, trainer.epochs, m.get("metrics/mAP50(B)")))
                if self.stop_flag.is_set():
                    trainer.stop = True

            model.add_callback("on_fit_epoch_end", on_epoch_end)
            model.train(data=cfg["data"], epochs=cfg["epochs"], imgsz=cfg["imgsz"], batch=cfg["batch"],
                        device=device, workers=0 if os.name == "nt" else 2,
                        project=cfg["project"], name=cfg["name"], plots=False)

            best = Path(model.trainer.best)
            if not best.exists():
                best = Path(model.trainer.last)
            shutil.copy2(best, cfg["out"])
            self.q.put(("done", str(cfg["out"])))
        except Exception as ex:
            import traceback
            self.q.put(("log", traceback.format_exc()))
            self.q.put(("error", str(ex)))
        finally:
            if handler and LOGGER:
                LOGGER.removeHandler(handler)

    def _poll_queue(self):
        for _ in range(300):
            try:
                msg = self.q.get_nowait()
            except queue.Empty:
                break
            kind = msg[0]
            if kind == "log":
                self.log(msg[1])
            elif kind == "progress":
                _, ep, total, map50 = msg
                self.progress.config(maximum=total, value=ep)
                extra = f"   |   mAP50: {map50:.3f}" if map50 is not None else ""
                self.status_var.set(f"Epoch {ep}/{total}{extra}")
            elif kind == "done":
                self._finish(msg[1], None)
            elif kind == "error":
                self._finish(None, msg[1])
        self.after(100, self._poll_queue)

    def _finish(self, out, err):
        self.btn_start.config(state="normal")
        self.btn_stop.config(state="disabled")
        if err:
            self.status_var.set("Training failed (see log)")
            messagebox.showerror("Training failed", err)
        else:
            self.status_var.set("Finished")
            self.log(f"Model saved to: {out}")
            messagebox.showinfo("Training finished",
                                f"Your model is ready:\n{out}\n\nLoad it in detect_app.py.")

    # -------------------------------------------------------------- close ---
    def on_close(self):
        if self.train_thread and self.train_thread.is_alive():
            if not messagebox.askyesno("Quit", "Training is still running. Quit anyway?"):
                return
        self.save_current_labels()
        self.stop_camera()
        self.destroy()


if __name__ == "__main__":      # the guard matters on Windows (multiprocessing)
    App().mainloop()
