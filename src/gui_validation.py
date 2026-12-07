import math
import sys
from datetime import datetime
from tkinter import ttk
import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from gui_dashboard import DashboardApp
from gui import PANEL, FG
from depth import estimate_bbox_distance


def calculate_errors(samples):

    if not samples:
        return None

    errors = np.array([
        s["estimated_m"] - s["reference_m"]
        for s in samples
    ])

    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "bias": float(np.mean(errors))
    }


class ValidationApp(DashboardApp):

    def __init__(self):

        self.validation_samples = []
        self.validation_snapshot = None
        self.validation_signature = None
        self.validation_photo = None

        super().__init__()

        self.build_distance_validation()

        ttk.Button(
            self.controls,
            text="Freeze Frame for Distance Validation",
            command=self.freeze_validation_frame
        ).grid(
            row=12, column=0, columnspan=2,
            sticky="ew", pady=6
        )

    # =====================================
    # VALIDATION INTERFACE
    # =====================================

    def build_distance_validation(self):

        panel = self.analysis_panels["distance"]

        for widget in panel.winfo_children():
            widget.destroy()

        ttk.Label(
            panel,
            text="Physical Ground-Plane Distance Validation",
            style="Panel.TLabel",
            font=("Segoe UI", 13, "bold")
        ).pack(anchor="w")

        ttk.Label(
            panel,
            text=(
                "Use independent tape-measured reference distances. "
                "Keep the camera pose and calibration fixed."
            ),
            style="Panel.TLabel",
            wraplength=650
        ).pack(anchor="w", pady=8)

        ttk.Button(
            panel,
            text="Freeze Current Webcam Frame",
            command=self.freeze_validation_frame
        ).pack(fill="x", pady=6)

        self.validation_status = tk.StringVar(
            value="Awaiting calibrated webcam input."
        )

        ttk.Label(
            panel,
            textvariable=self.validation_status,
            style="Panel.TLabel",
            wraplength=650
        ).pack(anchor="w", pady=8)

        self.snapshot_label = ttk.Label(
            panel,
            text="No validation frame captured",
            style="Panel.TLabel"
        )

        self.snapshot_label.pack(anchor="w", pady=10)

        controls = ttk.Frame(
            panel, style="Panel.TFrame"
        )

        controls.pack(fill="x", pady=8)
        controls.columnconfigure(1, weight=1)

        self.target = tk.StringVar()
        self.reference = tk.StringVar()
        self.estimated = tk.StringVar(value="-- m")

        ttk.Label(
            controls,
            text="Detected object",
            style="Panel.TLabel"
        ).grid(row=0, column=0, sticky="w", pady=6)

        self.target_selector = ttk.Combobox(
            controls,
            textvariable=self.target,
            state="readonly"
        )

        self.target_selector.grid(
            row=0, column=1, sticky="ew", padx=12
        )

        self.target_selector.bind(
            "<<ComboboxSelected>>", self.update_target
        )

        self.target_selector.bind(
            "<MouseWheel>", self.scroll_dashboard
        )

        ttk.Label(
            controls,
            text="Reference distance (m)",
            style="Panel.TLabel"
        ).grid(row=1, column=0, sticky="w", pady=6)

        reference_entry = ttk.Entry(
            controls, textvariable=self.reference
        )

        reference_entry.grid(
            row=1, column=1, sticky="ew", padx=12
        )

        reference_entry.bind(
            "<MouseWheel>", self.scroll_dashboard
        )

        reference_entry.bind(
            "<Return>", lambda e: self.commit_reference()
        )

        self.entries["validation_reference"] = reference_entry

        ttk.Label(
            controls,
            text="Estimated distance",
            style="Panel.TLabel"
        ).grid(row=2, column=0, sticky="w", pady=6)

        ttk.Label(
            controls,
            textvariable=self.estimated,
            style="Panel.TLabel",
            font=("Segoe UI", 16, "bold")
        ).grid(row=2, column=1, sticky="w", padx=12)

        self.record_button = ttk.Button(
            controls,
            text="Record Measurement",
            command=self.record_measurement,
            state="disabled"
        )

        self.record_button.grid(
            row=3, column=0, columnspan=2,
            sticky="ew", pady=8
        )

        # Results table.
        columns = [
            "sample", "model", "class",
            "reference", "estimated", "error"
        ]

        headings = [
            "Sample", "Model", "Object",
            "Reference (m)", "Estimated (m)", "Error (m)"
        ]

        self.distance_table = ttk.Treeview(
            panel,
            columns=columns,
            show="headings",
            height=6
        )

        for key, heading in zip(columns, headings):

            self.distance_table.heading(
                key, text=heading
            )

            self.distance_table.column(
                key, width=110, minwidth=65,
                anchor="center"
            )

        self.distance_table.pack(fill="x", pady=10)

        self.distance_table.bind(
            "<MouseWheel>", self.scroll_dashboard
        )

        self.error_summary = tk.StringVar()

        ttk.Label(
            panel,
            textvariable=self.error_summary,
            style="Panel.TLabel",
            font=("Segoe UI", 13, "bold"),
            wraplength=650
        ).pack(anchor="w", pady=12)

        ttk.Button(
            panel,
            text="Remove Last Measurement",
            command=self.remove_last_measurement
        ).pack(fill="x", pady=4)

        # Reference versus estimated distance graph.
        self.distance_figure = Figure(
            figsize=(10, 4),
            dpi=100,
            facecolor=PANEL,
            layout="constrained"
        )

        self.distance_canvas = FigureCanvasTkAgg(
            self.distance_figure,
            master=panel
        )

        widget = self.distance_canvas.get_tk_widget()

        widget.pack(fill="x", pady=12)

        widget.bind(
            "<MouseWheel>", self.scroll_dashboard
        )

        self.refresh_distance_results()

    # =====================================
    # CAPTURE FROZEN VALIDATION FRAME
    # =====================================

    def freeze_validation_frame(self):

        self.focus_set()

        self.validation_snapshot = None
        self.validation_photo = None
        self.snapshot_label.configure(
            image="", text="No validation frame captured"
        )

        self.target_selector.configure(values=[])
        self.target.set("")
        self.reference.set("")
        self.estimated.set("-- m")
        self.record_button.configure(state="disabled")

        def reject(message):

            self.validation_status.set(message)
            self.status.set(message)

        if self.mode != "camera" or self.frame is None:

            reject(
                "Validation requires an active webcam frame."
            )

            return

        calibration = self.get_calibration()

        if calibration is None:

            reject("Complete camera calibration first.")
            return

        frame = self.frame.copy()
        height, width = frame.shape[:2]

        if not 0 <= calibration.cy_px < height:

            reject("Principal point outside camera frame.")
            return

        targets = []

        for detection in self.detections:

            distance = estimate_bbox_distance(
                detection.bbox,
                width,
                height,
                calibration
            )

            if distance is None:
                continue

            targets.append({
                "class": detection.name,
                "confidence": detection.confidence,
                "bbox": detection.bbox,
                "estimated_m": distance
            })

        if not targets:

            reject("No valid distance estimates in frame.")
            return

        experiment = self.active_model.get()

        signature = (
            experiment,
            width,
            height,
            calibration.height_m,
            calibration.pitch_deg,
            calibration.fy_px,
            calibration.cy_px
        )

        self.validation_snapshot = {
            "timestamp": datetime.now().astimezone().isoformat(),
            "experiment": experiment,
            "frame_width": width,
            "frame_height": height,
            "camera_height_m": calibration.height_m,
            "camera_pitch_deg": calibration.pitch_deg,
            "fy_px": calibration.fy_px,
            "cy_px": calibration.cy_px,
            "confidence_threshold": float(
                self.parameters["confidence"]
            ),
            "signature": signature,
            "targets": targets
        }

        options = []

        # Render numbered targets for unambiguous selection.
        for index, target in enumerate(targets, 1):

            x1, y1, x2, y2 = map(
                int, target["bbox"]
            )

            color = (0, 255, 255)

            cv2.rectangle(
                frame, (x1, y1), (x2, y2),
                color, 3
            )

            cv2.putText(
                frame,
                f"#{index} {target['class']}",
                (x1, max(25, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, color, 2
            )

            cv2.circle(
                frame,
                ((x1 + x2) // 2, y2),
                5, color, -1
            )

            options.append(
                f"#{index} - {target['class']} | "
                f"{target['confidence']:.0%}"
            )

        scale = min(1.0, 620 / width, 400 / height)

        preview = cv2.resize(
            frame,
            (
                max(1, round(width * scale)),
                max(1, round(height * scale))
            )
        )

        rgb = cv2.cvtColor(
            preview, cv2.COLOR_BGR2RGB
        )

        self.validation_photo = ImageTk.PhotoImage(
            Image.fromarray(rgb), master=self
        )

        self.snapshot_label.configure(
            image=self.validation_photo,
            text=""
        )

        self.target_selector.configure(values=options)
        self.target_selector.current(0)

        self.update_target()

        self.record_button.configure(state="normal")

        message = (
            f"Frame frozen | {experiment} | "
            f"{width}x{height} | "
            f"{len(targets)} valid targets"
        )

        self.validation_status.set(message)
        self.status.set(message)

    # =====================================
    # RECORD PHYSICAL MEASUREMENT
    # =====================================

    def commit_reference(self):

        self.focus_set()
        return "break"

    def update_target(self, event=None):

        snapshot = self.validation_snapshot

        if snapshot is None:
            return

        index = self.target_selector.current()

        if 0 <= index < len(snapshot["targets"]):

            target = snapshot["targets"][index]

            self.estimated.set(
                f"{target['estimated_m']:.3f} m"
            )

        self.focus_set()

    def record_measurement(self):

        self.focus_set()

        snapshot = self.validation_snapshot

        if snapshot is None:
            return

        index = self.target_selector.current()

        if not 0 <= index < len(snapshot["targets"]):
            return

        try:

            reference = float(self.reference.get())

            if not math.isfinite(reference):
                raise ValueError

            if not 0 < reference <= 20:
                raise ValueError

        except ValueError:

            self.validation_status.set(
                "Enter a valid reference distance: 0-20 m."
            )

            return

        signature = snapshot["signature"]

        if (
            self.validation_signature is not None
            and signature != self.validation_signature
        ):

            self.validation_status.set(
                "Model or calibration changed. "
                "Keep one fixed configuration per validation run."
            )

            return

        target = snapshot["targets"][index]

        estimated = target["estimated_m"]

        sample = {
            key: value
            for key, value in snapshot.items()
            if key not in ("targets", "signature")
        }

        sample.update({
            "sample": len(self.validation_samples) + 1,
            "object_class": target["class"],
            "object_confidence": target["confidence"],
            "bbox": list(target["bbox"]),
            "reference_m": reference,
            "estimated_m": estimated,
            "error_m": estimated - reference
        })

        self.validation_samples.append(sample)
        self.validation_signature = signature

        # One independent measurement per captured frame.
        self.validation_snapshot = None

        self.record_button.configure(state="disabled")

        self.reference.set("")

        self.validation_status.set(
            "Measurement recorded. "
            "Freeze another frame for the next sample."
        )

        self.refresh_distance_results()

    def remove_last_measurement(self):

        if self.validation_samples:
            self.validation_samples.pop()

        if not self.validation_samples:
            self.validation_signature = None

        self.refresh_distance_results()
        self.focus_set()

    # =====================================
    # UPDATE VALIDATION STATISTICS
    # =====================================

    def refresh_distance_results(self):

        for item in self.distance_table.get_children():
            self.distance_table.delete(item)

        for sample in self.validation_samples:

            self.distance_table.insert(
                "", "end",
                values=(
                    sample["sample"],
                    sample["experiment"],
                    sample["object_class"],
                    f"{sample['reference_m']:.3f}",
                    f"{sample['estimated_m']:.3f}",
                    f"{sample['error_m']:+.3f}"
                )
            )

        statistics = calculate_errors(
            self.validation_samples
        )

        figure = self.distance_figure
        figure.clear()

        ax = figure.add_subplot(111)
        self.style_axis(ax)

        ax.set_xlabel("Reference distance (m)")
        ax.set_ylabel("Estimated distance (m)")
        ax.set_title("Physical Distance Validation")
        ax.grid(alpha=0.2)

        maximum = 5.0

        if statistics is not None:

            references = [
                s["reference_m"]
                for s in self.validation_samples
            ]

            estimates = [
                s["estimated_m"]
                for s in self.validation_samples
            ]

            maximum = max(
                maximum,
                max(references + estimates) * 1.1
            )

            ax.scatter(
                references,
                estimates,
                color="#3985df",
                s=55,
                label="Measured samples"
            )

            self.error_summary.set(
                f"Samples: {len(references)} | "
                f"MAE: {statistics['mae']:.3f} m | "
                f"RMSE: {statistics['rmse']:.3f} m | "
                f"Bias: {statistics['bias']:+.3f} m"
            )

        else:

            self.error_summary.set(
                "Samples: 0 | MAE: -- | "
                "RMSE: -- | Bias: --"
            )

            ax.text(
                0.5, 0.8,
                "Awaiting physical measurements",
                transform=ax.transAxes,
                ha="center",
                color=FG
            )

        ax.plot(
            [0, maximum],
            [0, maximum],
            "--",
            color="#aebed0",
            label="Ideal estimation"
        )

        ax.set_xlim(0, maximum)
        ax.set_ylim(0, maximum)
        ax.set_aspect("equal", adjustable="box")

        self.style_legend(ax)

        self.distance_canvas.draw_idle()


def self_test():

    samples = [
        {"reference_m": 1.0, "estimated_m": 1.1},
        {"reference_m": 2.0, "estimated_m": 1.8},
        {"reference_m": 3.0, "estimated_m": 3.1}
    ]

    result = calculate_errors(samples)

    assert abs(result["mae"] - 0.4 / 3) < 1e-9
    assert abs(result["rmse"] - math.sqrt(0.02)) < 1e-9
    assert abs(result["bias"]) < 1e-9

    assert calculate_errors([]) is None

    print("MAE:", round(result["mae"], 6))
    print("RMSE:", round(result["rmse"], 6))
    print("Bias:", round(result["bias"], 6))

    print("DISTANCE VALIDATION STATISTICS TEST PASSED")


if __name__ == "__main__":

    if "--self-test" in sys.argv:
        self_test()
    else:
        app = ValidationApp()
        app.mainloop()
