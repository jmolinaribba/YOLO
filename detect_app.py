"""
detect_app.py - GUI for real-time object detection with a trained YOLO model (.pt).

Run:   python detect_app.py
Then:  Browse... -> choose your .pt (e.g. my_project/models/my_model.pt) -> Load model -> Start camera
"""
import queue
import threading
import time
from collections import Counter
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
from PIL import Image, ImageTk

BASE = Path(__file__).resolve().parent


class DetectApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("YOLO Detector - real time")
        self.geometry("1150x720")
        self.minsize(900, 560)

        # shared state (worker thread <-> GUI)
        self.model, self.device, self.loading = None, "cpu", False
        self.worker = None
        self.stop_evt = threading.Event()
        self.lock = threading.Lock()
        self.latest, self.frame_id, self.shown_id = None, 0, -1
        self.stats = (0.0, {})
        self.conf, self.iou, self.imgsz = 0.4, 0.5, 640
        self.recording = False
        self.events = queue.Queue()
        self.photo = None

        self._build_ui()
        self._prefill_model()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(15, self._tick)

    # ------------------------------------------------------------------ UI --
    def _build_ui(self):
        # row 1: model
        r1 = ttk.Frame(self, padding=(8, 8, 8, 2))
        r1.pack(fill="x")
        ttk.Label(r1, text="Model (.pt):").pack(side="left")
        self.model_var = tk.StringVar()
        ttk.Entry(r1, textvariable=self.model_var).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(r1, text="Browse...", command=self.browse).pack(side="left")
        ttk.Button(r1, text="Load model", command=self.load_clicked).pack(side="left", padx=4)
        ttk.Button(r1, text="Use demo model (COCO)", command=self.load_demo).pack(side="left")

        # row 2: controls
        r2 = ttk.Frame(self, padding=(8, 2, 8, 6))
        r2.pack(fill="x")
        ttk.Label(r2, text="Camera:").pack(side="left")
        self.cam_idx = tk.IntVar(value=0)
        ttk.Spinbox(r2, from_=0, to=10, width=4, textvariable=self.cam_idx).pack(side="left", padx=4)
        self.btn_start = ttk.Button(r2, text="Start camera", command=self.toggle_camera, state="disabled")
        self.btn_start.pack(side="left", padx=4)

        ttk.Label(r2, text="Confidence:").pack(side="left", padx=(16, 2))
        self.conf_lbl = ttk.Label(r2, text="0.40", width=4)
        ttk.Scale(r2, from_=0.05, to=0.95, value=0.4, length=130,
                  command=self._on_conf).pack(side="left")
        self.conf_lbl.pack(side="left")

        ttk.Label(r2, text="Overlap (IoU):").pack(side="left", padx=(12, 2))
        self.iou_lbl = ttk.Label(r2, text="0.50", width=4)
        ttk.Scale(r2, from_=0.1, to=0.9, value=0.5, length=130,
                  command=self._on_iou).pack(side="left")
        self.iou_lbl.pack(side="left")

        self.btn_snap = ttk.Button(r2, text="Snapshot", command=self.snapshot)
        self.btn_snap.pack(side="left", padx=(16, 4))
        self.btn_rec = ttk.Button(r2, text="Record", command=self.toggle_record)
        self.btn_rec.pack(side="left")

        # status bar
        self.status_var = tk.StringVar(value="Load a model to begin.")
        ttk.Label(self, textvariable=self.status_var, relief="sunken", anchor="w",
                  padding=(6, 2)).pack(side="bottom", fill="x")

        # main area
        main = ttk.Frame(self, padding=(8, 0, 8, 6))
        main.pack(fill="both", expand=True)
        side = ttk.Frame(main, width=210)
        side.pack(side="right", fill="y", padx=(8, 0))
        side.pack_propagate(False)
        self.fps_var = tk.StringVar(value="FPS: -")
        ttk.Label(side, textvariable=self.fps_var, font=("TkDefaultFont", 12, "bold")).pack(anchor="w")
        ttk.Label(side, text="Detected now:").pack(anchor="w", pady=(12, 2))
        self.counts_var = tk.StringVar(value="-")
        ttk.Label(side, textvariable=self.counts_var, justify="left",
                  font=("TkDefaultFont", 11)).pack(anchor="w")

        self.canvas = tk.Canvas(main, bg="#111", highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)

    def _on_conf(self, v):
        self.conf = float(v)
        self.conf_lbl.config(text=f"{self.conf:.2f}")

    def _on_iou(self, v):
        self.iou = float(v)
        self.iou_lbl.config(text=f"{self.iou:.2f}")

    def set_status(self, text):
        self.status_var.set(text)

    # --------------------------------------------------------------- model --
    def _prefill_model(self):
        models = sorted((BASE / "my_project" / "models").glob("*.pt"),
                        key=lambda p: p.stat().st_mtime, reverse=True)
        if models:
            self.model_var.set(str(models[0]))

    def browse(self):
        start = BASE / "my_project" / "models"
        path = filedialog.askopenfilename(
            title="Choose a trained model", initialdir=str(start if start.exists() else BASE),
            filetypes=[("PyTorch model", "*.pt"), ("All files", "*.*")])
        if path:
            self.model_var.set(path)
            self.load_model(path)

    def load_clicked(self):
        path = self.model_var.get().strip()
        if not path or not Path(path).is_file():
            messagebox.showerror("Model", "Choose a valid .pt file first.")
            return
        self.load_model(path)

    def load_demo(self):
        self.model_var.set("yolov8n.pt")
        self.load_model("yolov8n.pt")       # downloads the first time (needs internet)

    def load_model(self, path):
        if self.loading:
            return
        self.stop_camera()
        self.loading, self.model = True, None
        self.btn_start.config(state="disabled")
        self.set_status("Loading model... (the first time can take a while)")
        threading.Thread(target=self._load_worker, args=(path,), daemon=True).start()

    def _load_worker(self, path):
        try:
            import numpy as np
            import torch
            from ultralytics import YOLO
            if torch.cuda.is_available():
                device = "0"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
            model = YOLO(path)
            model.predict(np.zeros((320, 320, 3), dtype=np.uint8), device=device, verbose=False)  # warm-up
            self.events.put(("loaded", model, device, path))
        except Exception as ex:
            self.events.put(("load_error", str(ex)))

    # -------------------------------------------------------------- camera --
    def toggle_camera(self):
        if self.worker:
            self.stop_camera()
        else:
            self.start_camera()

    def start_camera(self):
        if self.model is None:
            messagebox.showinfo("Model", "Load a model first.")
            return
        cap = cv2.VideoCapture(int(self.cam_idx.get()))
        if not cap.isOpened():
            messagebox.showerror("Camera", "Could not open the camera. Try another index.")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.stop_evt.clear()
        self.worker = threading.Thread(target=self._loop, args=(cap,), daemon=True)
        self.worker.start()
        self.btn_start.config(text="Stop camera")
        self.set_status(f"Running on device: {self.device}")

    def stop_camera(self):
        self.stop_evt.set()
        if self.worker:
            self.worker.join(timeout=3)
            self.worker = None
        self.recording = False
        self.btn_rec.config(text="Record")
        self.btn_start.config(text="Start camera")
        with self.lock:
            self.latest = None
        self.canvas.delete("all")
        self.fps_var.set("FPS: -")
        self.counts_var.set("-")

    def _loop(self, cap):
        """Worker thread: read frame -> run YOLO -> publish annotated frame."""
        writer, fps, prev = None, 0.0, time.time()
        try:
            while not self.stop_evt.is_set():
                ok, frame = cap.read()
                if not ok:
                    self.events.put(("status", "Camera stopped delivering frames."))
                    break
                res = self.model.predict(frame, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
                                         device=self.device, verbose=False)[0]
                annotated = res.plot()
                counts = Counter(res.names[int(c)] for c in res.boxes.cls.tolist())

                now = time.time()
                fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6) if fps else 1 / max(now - prev, 1e-6)
                prev = now

                if self.recording:
                    if writer is None:
                        h, w = annotated.shape[:2]
                        rec_dir = BASE / "recordings"
                        rec_dir.mkdir(exist_ok=True)
                        path = rec_dir / f"rec_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
                        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
                        self.events.put(("status", f"Recording to {path}"))
                    writer.write(annotated)
                elif writer:
                    writer.release()
                    writer = None
                    self.events.put(("status", "Recording saved in the 'recordings' folder."))

                with self.lock:
                    self.latest = annotated
                    self.frame_id += 1
                    self.stats = (fps, dict(counts))
        except Exception as ex:
            self.events.put(("status", f"Error: {ex}"))
        finally:
            cap.release()
            if writer:
                writer.release()

    # ------------------------------------------------------- GUI refresh ----
    def _tick(self):
        # events coming from worker threads
        while True:
            try:
                ev = self.events.get_nowait()
            except queue.Empty:
                break
            if ev[0] == "loaded":
                _, self.model, self.device, path = ev
                self.loading = False
                self.btn_start.config(state="normal")
                names = ", ".join(self.model.names.values())
                self.set_status(f"Model loaded ({Path(path).name}) on {self.device}. Classes: {names}")
            elif ev[0] == "load_error":
                self.loading = False
                self.set_status("Could not load the model.")
                messagebox.showerror("Model", ev[1])
            elif ev[0] == "status":
                self.set_status(ev[1])

        # draw newest frame
        with self.lock:
            frame, fid, (fps, counts) = self.latest, self.frame_id, self.stats
        if frame is not None and fid != self.shown_id:
            self.shown_id = fid
            cw, ch = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
            h, w = frame.shape[:2]
            s = min(cw / w, ch / h)
            small = cv2.resize(frame, (max(int(w * s), 1), max(int(h * s), 1)))
            self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
            self.canvas.delete("all")
            self.canvas.create_image(cw // 2, ch // 2, image=self.photo)
            self.fps_var.set(f"FPS: {fps:.1f}")
            self.counts_var.set("\n".join(f"{k}: {v}" for k, v in sorted(counts.items())) or "nothing")
        self.after(15, self._tick)

    # ------------------------------------------------------------ actions ---
    def snapshot(self):
        with self.lock:
            frame = None if self.latest is None else self.latest.copy()
        if frame is None:
            self.set_status("Start the camera first.")
            return
        d = BASE / "snapshots"
        d.mkdir(exist_ok=True)
        path = d / f"snap_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
        ok, buf = cv2.imencode(".jpg", frame)
        if ok:
            buf.tofile(str(path))
            self.set_status(f"Snapshot saved: {path}")

    def toggle_record(self):
        if not self.worker:
            self.set_status("Start the camera first.")
            return
        self.recording = not self.recording
        self.btn_rec.config(text="Stop recording" if self.recording else "Record")

    def on_close(self):
        self.stop_camera()
        self.destroy()


if __name__ == "__main__":
    DetectApp().mainloop()
