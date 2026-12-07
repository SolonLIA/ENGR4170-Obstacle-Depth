import csv
import tempfile
from pathlib import Path
import json
import platform
from datetime import datetime
from tkinter import ttk, messagebox, filedialog
import tkinter as tk

import cv2
import torch
import ultralytics
from PIL import ImageTk

from gui_persistent import PersistentApp, STATE, save_json
from gui_validation import calculate_errors
from gui import ROOT
from depth import estimate_bbox_distance


EXPORTS = ROOT / "runs/exports"
EXPORT_SETTINGS = STATE / "export_settings.json"


class ExportApp(PersistentApp):

    def __init__(self):

        super().__init__()

        self.export_dir = EXPORTS
        self.export_notice = ""
        self.restore_export_directory()

        self.build_export_section()

        if self.export_notice:
            self.export_status.set(self.export_notice)

        self.update_system_information()

    # =====================================
    # EXPORT INTERFACE
    # =====================================

    def build_export_section(self):

        panel = self.analysis_panels["export"]

        for widget in panel.winfo_children():
            widget.destroy()

        ttk.Label(
            panel,
            text="Experimental Data Export",
            style="Panel.TLabel",
            font=("Segoe UI", 13, "bold")
        ).pack(anchor="w", pady=(0, 10))

        ttk.Label(
            panel,
            text="Export directory",
            style="Panel.TLabel"
        ).pack(anchor="w", pady=(8, 4))

        self.export_directory_var = tk.StringVar(
            value=str(self.export_dir)
        )

        directory_field = ttk.Entry(
            panel,
            textvariable=self.export_directory_var,
            state="readonly"
        )

        directory_field.pack(fill="x", pady=4)

        directory_field.bind(
            "<MouseWheel>", self.scroll_dashboard
        )

        directory_controls = ttk.Frame(
            panel, style="Panel.TFrame"
        )

        directory_controls.pack(fill="x", pady=6)

        ttk.Button(
            directory_controls,
            text="Browse Directory",
            command=self.browse_export_directory
        ).pack(side="left", fill="x", expand=True, padx=(0, 4))

        ttk.Button(
            directory_controls,
            text="Reset to Default",
            command=self.reset_export_directory
        ).pack(side="left", fill="x", expand=True, padx=(4, 0))

        buttons = [
            (
                "Export Current Detection Frame and CSV",
                self.export_detection
            ),
            (
                "Export Distance Validation Results",
                self.export_validation
            ),
            (
                "Open Export Directory",
                self.open_export_directory
            )
        ]

        for text, command in buttons:

            ttk.Button(
                panel,
                text=text,
                command=command
            ).pack(fill="x", pady=5)

        self.export_status = tk.StringVar(
            value="No data exported in this session."
        )

        ttk.Label(
            panel,
            textvariable=self.export_status,
            style="Panel.TLabel",
            wraplength=700
        ).pack(anchor="w", pady=12)

        ttk.Separator(
            panel, orient="horizontal"
        ).pack(fill="x", pady=12)

        ttk.Label(
            panel,
            text="System Information",
            style="Panel.TLabel",
            font=("Segoe UI", 13, "bold")
        ).pack(anchor="w", pady=8)

        self.system_information = tk.StringVar()

        ttk.Label(
            panel,
            textvariable=self.system_information,
            style="Panel.TLabel",
            justify="left",
            wraplength=800
        ).pack(anchor="w", pady=8)

    # =====================================
    # COMMON EXPORT UTILITIES
    # =====================================


    def check_export_directory(self, directory):

        if not directory.is_dir():
            raise OSError(
                f"Directory unavailable: {directory}"
            )

        # Verify write permission without leaving test files.
        with tempfile.NamedTemporaryFile(dir=directory):
            pass

    def restore_export_directory(self):

        data = self.read_json(EXPORT_SETTINGS)
        saved = data.get("custom_directory")

        if not saved:
            return

        try:

            directory = Path(saved)

            if not directory.is_absolute():
                raise OSError("Invalid saved directory")

            self.check_export_directory(directory)

            self.export_dir = directory

        except (OSError, ValueError, TypeError):

            self.export_dir = EXPORTS

            self.export_notice = (
                "Saved export directory unavailable. "
                "Using default directory."
            )

    def set_export_directory(self, directory, custom):

        try:

            directory = Path(directory)

            directory.mkdir(
                parents=True, exist_ok=True
            )

            self.check_export_directory(directory)

            save_json(
                EXPORT_SETTINGS,
                {
                    "custom_directory": (
                        str(directory) if custom else None
                    )
                }
            )

        except (OSError, ValueError) as error:

            self.report_error(error)
            return

        self.export_dir = directory

        self.export_directory_var.set(str(directory))

        message = f"Export directory updated: {directory}"

        self.export_status.set(message)
        self.status.set(message)

        self.focus_set()

    def browse_export_directory(self):

        initial = self.export_dir

        if not initial.is_dir():
            initial = ROOT

        selected = filedialog.askdirectory(
            parent=self,
            title="Select export directory",
            initialdir=str(initial),
            mustexist=True
        )

        if selected:
            self.set_export_directory(
                Path(selected), custom=True
            )

    def reset_export_directory(self):

        self.set_export_directory(
            EXPORTS, custom=False
        )

    def create_export_directory(self, prefix):

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        directory = self.export_dir / f"{prefix}_{timestamp}"

        directory.mkdir(parents=True, exist_ok=False)

        return directory

    def report_export(self, directory):

        message = f"Export saved: {directory}"

        self.export_status.set(message)
        self.status.set(message)

    def report_error(self, error):

        message = str(error)

        self.export_status.set(message)

        messagebox.showwarning(
            "Export unavailable",
            message,
            parent=self
        )

    # =====================================
    # DETECTION FRAME EXPORT
    # =====================================

    def export_detection(self):

        self.focus_set()

        if (
            self.frame is None
            or self.photo is None
            or self.mode == "idle"
        ):

            self.report_error(
                "Load an image or start a video/webcam first."
            )

            return

        try:

            directory = self.create_export_directory(
                "detection"
            )

            # Save the annotated preview currently displayed.
            preview = ImageTk.getimage(self.photo)

            preview.save(
                directory / "annotated_frame.png"
            )

            height, width = self.frame.shape[:2]

            calibration = self.get_calibration()

            timestamp = (
                datetime.now().astimezone().isoformat()
            )

            fields = [
                "timestamp",
                "experiment",
                "source_mode",
                "class",
                "original_class",
                "confidence",
                "x1",
                "y1",
                "x2",
                "y2",
                "estimated_distance_m"
            ]

            with (
                directory / "detections.csv"
            ).open(
                "w",
                encoding="utf-8",
                newline=""
            ) as file:

                writer = csv.DictWriter(
                    file, fieldnames=fields
                )

                writer.writeheader()

                for detection in self.detections:

                    x1, y1, x2, y2 = detection.bbox

                    distance = None

                    if calibration is not None:

                        distance = estimate_bbox_distance(
                            detection.bbox,
                            width,
                            height,
                            calibration
                        )

                    writer.writerow({
                        "timestamp": timestamp,
                        "experiment": self.active_model.get(),
                        "source_mode": self.mode,
                        "class": detection.name,
                        "original_class": detection.original_class,
                        "confidence": detection.confidence,
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "estimated_distance_m": distance
                    })

            metadata = {
                "timestamp": timestamp,
                "experiment": self.active_model.get(),
                "device": self.device_label,
                "source_mode": self.mode,
                "source": str(self.source),
                "frame_width": width,
                "frame_height": height,
                "confidence_threshold": float(
                    self.parameters["confidence"]
                ),
                "detection_count": len(self.detections),
                "latency_display": self.stat_values[
                    "Latency"
                ].get(),
                "fps_display": self.stat_values[
                    "Live FPS"
                ].get(),
                "calibration_valid": (
                    calibration is not None
                ),
                "camera_parameters": (
                    self.parameters.copy()
                    if calibration is not None else None
                )
            }

            (
                directory / "metadata.json"
            ).write_text(
                json.dumps(metadata, indent=4),
                encoding="utf-8"
            )

            self.report_export(directory)

        except Exception as error:

            self.report_error(error)

    # =====================================
    # DISTANCE VALIDATION EXPORT
    # =====================================

    def export_validation(self):

        self.focus_set()

        if not self.validation_samples:

            self.report_error(
                "No physical distance measurements recorded."
            )

            return

        try:

            directory = self.create_export_directory(
                "distance_validation"
            )

            samples = self.validation_samples

            fields = list(samples[0].keys())

            with (
                directory / "measurements.csv"
            ).open(
                "w",
                encoding="utf-8",
                newline=""
            ) as file:

                writer = csv.DictWriter(
                    file, fieldnames=fields
                )

                writer.writeheader()
                writer.writerows(samples)

            statistics = calculate_errors(samples)

            report = {
                "sample_count": len(samples),
                "experiment": samples[0]["experiment"],
                "statistics": statistics,
                "samples": samples
            }

            (
                directory / "validation_report.json"
            ).write_text(
                json.dumps(report, indent=4),
                encoding="utf-8"
            )

            self.distance_figure.savefig(
                directory / "distance_validation.png",
                dpi=200,
                facecolor=self.distance_figure.get_facecolor()
            )

            self.report_export(directory)

        except Exception as error:

            self.report_error(error)

    # =====================================
    # EXPORT DIRECTORY
    # =====================================

    def open_export_directory(self):

        import os

        try:

            self.export_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            os.startfile(str(self.export_dir))

        except OSError as error:

            self.report_error(error)

    # =====================================
    # SYSTEM INFORMATION
    # =====================================

    def update_system_information(self):

        cuda_version = (
            torch.version.cuda or "Unavailable"
        )

        if self.device != "cpu":

            properties = (
                torch.cuda.get_device_properties(0)
            )

            memory = (
                properties.total_memory / 1024**3
            )

            gpu_memory = f"{memory:.2f} GiB"

            capability = (
                f"{properties.major}.{properties.minor}"
            )

        else:

            gpu_memory = "N/A"
            capability = "N/A"

        resolution = (
            f"{self.frame.shape[1]} x {self.frame.shape[0]}"
            if self.frame is not None else "N/A"
        )

        calibration = (
            f"{self.calibration_resolution[0]} x "
            f"{self.calibration_resolution[1]}"
            if self.calibration_resolution else "Not calibrated"
        )

        self.system_information.set(
            "\n".join([
                f"Operating system: {platform.system()} "
                f"{platform.release()}",
                f"Python: {platform.python_version()}",
                f"PyTorch: {torch.__version__}",
                f"Ultralytics: {ultralytics.__version__}",
                f"OpenCV: {cv2.__version__}",
                f"PyTorch CUDA runtime: {cuda_version}",
                f"Inference device: {self.device_label}",
                f"GPU memory: {gpu_memory}",
                f"CUDA compute capability: {capability}",
                f"Active experiment: {self.active_model.get()}",
                f"Input mode: {self.mode}",
                f"Input resolution: {resolution}",
                f"Calibration resolution: {calibration}",
                f"Validation samples: {len(self.validation_samples)}",
                f"Project directory: {ROOT}",
                f"Export directory: {self.export_dir}"
            ])
        )

        self.after(
            1000,
            self.update_system_information
        )


if __name__ == "__main__":

    app = ExportApp()
    app.mainloop()
