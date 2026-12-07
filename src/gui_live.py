import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tkinter import ttk, filedialog

import cv2
import torch
from PIL import Image, ImageTk

from gui import PerceptionApp, ROOT, MUTED
from depth import CameraCalibration, estimate_bbox_distance


class LivePerceptionApp(PerceptionApp):

    def __init__(self):

        self.ready = False
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.device_label = (
            torch.cuda.get_device_name(0)
            if self.device != "cpu" else "CPU"
        )
        self.source = None
        self.frame = None
        self.detections = []
        self.photo = None

        self.executor = ThreadPoolExecutor(max_workers=1)

        self.future = None
        self.pending = None
        self.request_id = 0
        self.requested_model = None

        self.detector = None
        self.detector_id = None

        super().__init__()

        self.title(
            "ENGR 4170 - AGV Perception System"
        )

        ttk.Button(
            self.controls,
            text="Open Image",
            command=self.open_image
        ).grid(
            row=8, column=0, columnspan=2,
            sticky="ew", pady=6
        )

        ttk.Button(
            self.controls,
            text="Load Test Image (bus.jpg)",
            command=lambda: self.load_image(
                ROOT / "bus.jpg"
            )
        ).grid(
            row=9, column=0, columnspan=2,
            sticky="ew", pady=6
        )

        self.ready = True

        self.status.set(
            f"Ready | {self.device_label} | Static image mode"
        )

        self.protocol("WM_DELETE_WINDOW", self.close_app)

        self.after(50, self.poll_worker)

    # =====================================
    # IMAGE INPUT
    # =====================================

    def open_image(self):

        path = filedialog.askopenfilename(
            title="Select detection image",
            initialdir=str(ROOT),
            filetypes=[
                ("Images", "*.jpg *.jpeg *.png *.bmp"),
                ("All files", "*.*")
            ]
        )

        if path:
            self.load_image(Path(path))

    def load_image(self, path):

        self.source = Path(path)

        self.focus_set()
        self.request_inference()

    # =====================================
    # BACKGROUND INFERENCE WORKER
    # =====================================

    def request_inference(self):

        if self.source is None:
            return

        self.request_id += 1

        self.requested_model = self.active_model.get()

        self.pending = (
            self.request_id,
            self.source,
            self.requested_model,
            float(self.parameters["confidence"])
        )

        self.frame = None
        self.detections = []

        for value in self.stat_values.values():
            value.set("--")

        self.render_frame()

        self.status.set(
            f"Processing {self.requested_model} | "
            f"{self.source.name} | {self.device_label}"
        )

    def infer_image(self, job):

        # Import and initialize the detector in the worker.
        from detector import Detector

        request_id, path, experiment, confidence = job

        frame = cv2.imread(str(path))

        if frame is None:
            raise RuntimeError(f"Cannot open image: {path}")

        # Keep only one active model.
        if self.detector_id != experiment:

            self.detector = None
            self.detector_id = None

            self.detector = Detector(
                experiment,
                device=self.device
            )

            self.detector_id = experiment

            # Warm up newly loaded models.
            self.detector.predict(
                frame,
                confidence=confidence
            )

        if self.device != "cpu":
            torch.cuda.synchronize(self.device)

        start = time.perf_counter()

        detections = self.detector.predict(
            frame,
            confidence=confidence
        )

        if self.device != "cpu":
            torch.cuda.synchronize(self.device)

        latency = (
            time.perf_counter() - start
        ) * 1000

        return (
            request_id,
            experiment,
            frame,
            detections,
            latency
        )

    def poll_worker(self):

        if self.future is not None and self.future.done():

            try:

                result = self.future.result()

                request_id, experiment, frame, detections, latency = result

                # Ignore outdated results after model changes.
                if request_id == self.request_id:

                    self.frame = frame
                    self.detections = detections

                    self.stat_values["Live FPS"].set("N/A")

                    self.stat_values["Latency"].set(
                        f"{latency:.1f} ms"
                    )

                    self.stat_values["Pedestrians"].set(
                        str(sum(
                            d.class_id == 0
                            for d in detections
                        ))
                    )

                    self.stat_values["Obstacles"].set(
                        str(sum(
                            d.class_id == 1
                            for d in detections
                        ))
                    )

                    self.render_frame()

                    self.status.set(
                        f"{experiment} | {self.device_label} | "
                        f"{len(detections)} detections"
                    )

            except Exception as error:

                self.status.set(
                    f"Inference error: {error}"
                )

                print("INFERENCE ERROR:", error)

            self.future = None

        if self.future is None and self.pending is not None:

            job = self.pending
            self.pending = None

            self.future = self.executor.submit(
                self.infer_image, job
            )

        self.after(50, self.poll_worker)

    # =====================================
    # CALIBRATION
    # =====================================

    def get_calibration(self):

        try:

            return CameraCalibration(
                height_m=float(
                    self.parameters["camera_height"]
                ),
                pitch_deg=float(
                    self.parameters["camera_pitch"]
                ),
                fy_px=float(
                    self.parameters["focal_length"]
                ),
                cy_px=float(
                    self.parameters["principal_point"]
                )
            )

        except (ValueError, TypeError):
            return None

    def apply_calibration(self):

        valid = [
            self.validate_input(key)
            for key in self.variables
        ]

        self.focus_set()

        if not all(valid):
            return

        if self.get_calibration() is None:

            self.status.set(
                "Calibration incomplete - distance unavailable"
            )

        else:

            self.status.set(
                "Calibration updated - "
                "distance estimates are provisional"
            )

        self.render_frame()

    def validate_input(self, key):

        previous = self.parameters[key]

        valid = super().validate_input(key)

        if (
            valid
            and self.ready
            and previous != self.parameters[key]
        ):

            if key == "confidence":
                self.request_inference()
            else:
                self.render_frame()

        return valid

    # =====================================
    # MODEL SWITCHING
    # =====================================

    def model_changed(self, event=None):

        super().model_changed(event)

        if (
            self.ready
            and self.source is not None
            and self.active_model.get() != self.requested_model
        ):
            self.request_inference()

    # =====================================
    # BOUNDING BOX VISUALIZATION
    # =====================================

    def draw_placeholder(self, event):

        self.render_frame()

    def render_frame(self):

        self.camera.delete("all")

        canvas_width = max(1, self.camera.winfo_width())
        canvas_height = max(1, self.camera.winfo_height())

        if self.frame is None:

            self.photo = None

            message = (
                "Processing input..."
                if self.source is not None else
                "Select an input source\n\n"
                "Webcam | Image | Video"
            )

            self.camera.create_text(
                canvas_width / 2,
                canvas_height / 2,
                text=message,
                fill=MUTED,
                font=("Segoe UI", 14),
                justify="center"
            )

            return

        height, width = self.frame.shape[:2]

        # Preserve image aspect ratio.
        scale = min(
            canvas_width / width,
            canvas_height / height
        )

        display_width = max(1, int(width * scale))
        display_height = max(1, int(height * scale))

        if min(display_width, display_height) < 10:
            return

        # Resize first, then draw annotations.
        # This prevents labels shrinking with the source image.
        image = cv2.resize(
            self.frame,
            (display_width, display_height),
            interpolation=cv2.INTER_AREA
            if scale < 1 else cv2.INTER_LINEAR
        )

        calibration = self.get_calibration()

        thickness = max(2, round(display_height / 350))

        font_scale = max(
            0.50, min(0.85, display_height / 650)
        )

        colors = {
            0: (255, 150, 40),
            1: (0, 165, 255)
        }

        labels = []

        for detection in self.detections:

            bx1, by1, bx2, by2 = detection.bbox

            x1 = max(0, min(display_width - 1, round(bx1 * scale)))
            y1 = max(0, min(display_height - 1, round(by1 * scale)))
            x2 = max(0, min(display_width - 1, round(bx2 * scale)))
            y2 = max(0, min(display_height - 1, round(by2 * scale)))

            color = colors[detection.class_id]

            cv2.rectangle(
                image,
                (x1, y1), (x2, y2),
                color, thickness
            )

            label = (
                f"{detection.name.capitalize()} "
                f"{detection.confidence:.0%}"
            )

            lines = [label]

            if getattr(self, "mode", "image") == "camera":

                distance = None

                if calibration is not None:

                    distance = estimate_bbox_distance(
                        detection.bbox,
                        width,
                        height,
                        calibration
                    )

                lines.append(
                    f"Distance: {distance:.2f} m"
                    if distance is not None
                    else "Distance: N/A"
                )

            labels.append((x1, y1, lines, color))

            cv2.circle(
                image,
                ((x1 + x2) // 2, y2),
                3,
                (0, 255, 255),
                -1
            )

        # Draw labels after all bounding boxes.
        for x, y, lines, color in labels:

            sizes = [
                cv2.getTextSize(
                    line,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, 1
                )[0]
                for line in lines
            ]

            label_width = max(w for w, h in sizes) + 10
            line_height = max(h for w, h in sizes) + 8
            label_height = line_height * len(lines) + 4

            x = max(
                0, min(x, display_width - label_width)
            )

            top = y - label_height

            if top < 0:
                top = y

            top = max(
                0, min(top, display_height - label_height)
            )

            cv2.rectangle(
                image,
                (x, top),
                (
                    min(display_width - 1, x + label_width),
                    min(display_height - 1, top + label_height)
                ),
                (20, 20, 20),
                -1
            )

            for index, line in enumerate(lines):

                baseline = (
                    top + (index + 1) * line_height - 4
                )

                cv2.putText(
                    image,
                    line,
                    (x + 5, baseline),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    color,
                    1,
                    cv2.LINE_AA
                )

        rgb = cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB
        )

        self.photo = ImageTk.PhotoImage(
            Image.fromarray(rgb), master=self
        )

        self.camera.create_image(
            canvas_width / 2,
            canvas_height / 2,
            image=self.photo,
            anchor="center"
        )

    def close_app(self):

        self.executor.shutdown(
            wait=False,
            cancel_futures=True
        )

        self.destroy()


if __name__ == "__main__":

    app = LivePerceptionApp()
    app.mainloop()
