import math
import time
from collections import deque
from pathlib import Path
from tkinter import ttk, filedialog

import cv2
import torch

from gui_live import LivePerceptionApp, ROOT
from detector import Detector


class StreamingPerceptionApp(LivePerceptionApp):

    def __init__(self):

        self.mode = "idle"
        self.session = 0
        self.capture = None
        self.capture_key = None
        self.release_needed = False

        self.needs_frame = False
        self.next_frame_at = 0.0
        self.last_submit = 0.0
        self.frame_times = deque(maxlen=30)
        self.running_job = None

        super().__init__()

        camera_button = self.controls.grid_slaves(
            row=7, column=0
        )[0]

        camera_button.configure(
            text="Start Webcam",
            state="normal",
            command=self.start_camera
        )

        ttk.Button(
            self.controls,
            text="Open Video",
            command=self.open_video
        ).grid(
            row=10, column=0, columnspan=2,
            sticky="ew", pady=6
        )

        ttk.Button(
            self.controls,
            text="Stop Input",
            command=self.stop_source
        ).grid(
            row=11, column=0, columnspan=2,
            sticky="ew", pady=6
        )

        self.status.set(
            f"Ready | {self.device_label} | Select input"
        )

    # =====================================
    # INPUT SOURCE MANAGEMENT
    # =====================================

    def load_image(self, path):

        self.start_source("image", Path(path))

    def start_camera(self):

        self.start_source("camera", 0)

    def open_video(self):

        path = filedialog.askopenfilename(
            title="Select video",
            initialdir=str(ROOT / "runs"),
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv"),
                ("All files", "*.*")
            ]
        )

        if path:
            self.start_source("video", Path(path))

    def start_source(self, mode, source):

        self.session += 1
        self.mode = mode
        self.source = source

        self.focus_set()
        self.request_inference()

    def stop_source(self):

        self.request_id += 1
        self.session += 1

        self.mode = "idle"
        self.source = None
        self.needs_frame = False
        self.release_needed = True

        self.frame = None
        self.detections = []
        self.frame_times.clear()

        for value in self.stat_values.values():
            value.set("--")

        self.render_frame()
        self.focus_set()

        self.status.set("Input stopped")

    def request_inference(self):

        if self.source is None:
            return

        self.request_id += 1
        self.requested_model = self.active_model.get()

        self.needs_frame = True
        self.next_frame_at = 0.0

        self.frame = None
        self.detections = []
        self.frame_times.clear()

        for value in self.stat_values.values():
            value.set("--")

        self.render_frame()

        self.status.set(
            f"Initializing {self.requested_model} | "
            f"{self.mode} | {self.device_label}"
        )

    # =====================================
    # CAPTURE MANAGEMENT - WORKER THREAD
    # =====================================

    def release_capture(self):

        if self.capture is not None:
            self.capture.release()

        self.capture = None
        self.capture_key = None

    def open_capture(self, mode, source, session):

        key = (mode, str(source), session)

        if self.capture_key == key:
            return

        self.release_capture()

        if mode == "camera":

            capture = cv2.VideoCapture(
                int(source), cv2.CAP_DSHOW
            )

            if not capture.isOpened():

                capture.release()
                capture = cv2.VideoCapture(int(source))

            if capture.isOpened():

                capture.set(
                    cv2.CAP_PROP_FRAME_WIDTH, 1280
                )

                capture.set(
                    cv2.CAP_PROP_FRAME_HEIGHT, 720
                )

                capture.set(
                    cv2.CAP_PROP_BUFFERSIZE, 1
                )

        else:

            capture = cv2.VideoCapture(str(source))

        if not capture.isOpened():

            capture.release()

            raise RuntimeError(
                f"Cannot open {mode}: {source}"
            )

        self.capture = capture
        self.capture_key = key

    # =====================================
    # UNIFIED FRAME PROCESSING
    # =====================================

    def process_frame(self, job):

        request_id, mode, source, session, experiment, confidence = job

        source_fps = None

        if mode == "image":

            self.release_capture()

            frame = cv2.imread(str(source))

            if frame is None:
                raise RuntimeError("Unable to read image")

        else:

            self.open_capture(mode, source, session)

            success, frame = self.capture.read()

            if not success:

                self.release_capture()

                if mode == "video":
                    return None

                raise RuntimeError(
                    "Webcam frame acquisition failed"
                )

            if mode == "video":

                fps = self.capture.get(
                    cv2.CAP_PROP_FPS
                )

                if math.isfinite(fps) and 0 < fps <= 240:
                    source_fps = fps

        # Load only the selected model.
        if self.detector_id != experiment:

            self.detector = None
            self.detector_id = None

            self.detector = Detector(
                experiment,
                device=self.device
            )

            self.detector.predict(
                frame,
                confidence=confidence
            )

            self.detector_id = experiment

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

        return frame, detections, latency, source_fps

    # =====================================
    # GUI UPDATE LOOP
    # =====================================

    def poll_worker(self):

        if self.future is not None and self.future.done():

            job = self.running_job

            try:

                result = self.future.result()

                if job is not None:

                    request_id = job[0]

                    if request_id == self.request_id:

                        if result is None:

                            self.mode = "idle"
                            self.source = None
                            self.needs_frame = False

                            self.stat_values[
                                "Live FPS"
                            ].set("N/A")

                            self.status.set(
                                "Video playback completed"
                            )

                        else:

                            frame, detections, latency, source_fps = result

                            self.frame = frame
                            self.detections = detections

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

                            now = time.perf_counter()

                            if self.mode == "image":

                                self.stat_values[
                                    "Live FPS"
                                ].set("N/A")

                            else:

                                self.frame_times.append(now)

                                if len(self.frame_times) >= 2:

                                    elapsed = (
                                        self.frame_times[-1]
                                        - self.frame_times[0]
                                    )

                                    if elapsed > 0:

                                        fps = (
                                            len(self.frame_times) - 1
                                        ) / elapsed

                                        self.stat_values[
                                            "Live FPS"
                                        ].set(f"{fps:.1f}")

                            if source_fps:

                                self.next_frame_at = (
                                    self.last_submit
                                    + 1.0 / source_fps
                                )

                            height, width = frame.shape[:2]

                            self.status.set(
                                f"{self.requested_model} | "
                                f"{self.device_label} | "
                                f"{self.mode} | "
                                f"{width}x{height} | "
                                f"{len(detections)} detections"
                            )

            except Exception as error:

                if job is None or job[0] == self.request_id:

                    self.stop_source()

                    self.status.set(
                        f"Input error: {error}"
                    )

                print("INPUT ERROR:", error)

            self.future = None
            self.running_job = None

        if self.future is None:

            if self.release_needed:

                self.release_needed = False

                self.future = self.executor.submit(
                    self.release_capture
                )

            elif self.mode != "idle":

                continuous = self.mode in (
                    "camera", "video"
                )

                now = time.perf_counter()

                if (
                    (continuous or self.needs_frame)
                    and now >= self.next_frame_at
                ):

                    job = (
                        self.request_id,
                        self.mode,
                        self.source,
                        self.session,
                        self.active_model.get(),
                        float(self.parameters["confidence"])
                    )

                    self.running_job = job
                    self.needs_frame = False
                    self.last_submit = now

                    self.future = self.executor.submit(
                        self.process_frame, job
                    )

        self.after(10, self.poll_worker)

    # =====================================
    # CALIBRATION SAFETY
    # =====================================

    def get_calibration(self):

        # Webcam calibration must not be applied
        # to unrelated images or video recordings.
        if self.mode != "camera":
            return None

        return super().get_calibration()

    def close_app(self):

        # Capture and detector operations remain serialized.
        self.executor.submit(self.release_capture)

        self.executor.shutdown(
            wait=False,
            cancel_futures=False
        )

        self.destroy()


if __name__ == "__main__":

    app = StreamingPerceptionApp()
    app.mainloop()
