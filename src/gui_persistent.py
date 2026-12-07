import json
from datetime import datetime
from tkinter import ttk, messagebox

from gui_validation import ValidationApp
from gui import ROOT


STATE = ROOT / "runs/local_state"
SETTINGS = STATE / "camera_settings.json"
MEASUREMENTS = STATE / "distance_measurements.json"


def save_json(path, data):

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8"
    )

    temporary.replace(path)


class PersistentApp(ValidationApp):

    def __init__(self):

        self.calibration_resolution = None
        self.restoring_settings = True

        super().__init__()

        self.restore_settings()
        self.restore_measurements()

        self.restoring_settings = False

        panel = self.analysis_panels["distance"]

        ttk.Button(
            panel,
            text="New Validation Run - Archive Current Measurements",
            command=self.new_validation_run
        ).pack(fill="x", pady=8)

        self.status.set(
            f"Ready | {self.device_label} | Local settings restored"
        )

    # =====================================
    # CAMERA SETTINGS
    # =====================================

    def restore_settings(self):

        data = self.read_json(SETTINGS)

        values = data.get("parameters", {})

        valid = True

        for key in self.variables:

            if key in values:

                self.variables[key].set(str(values[key]))

                if not self.validate_input(key):
                    valid = False

        resolution = data.get("calibration_resolution")

        if (
            valid
            and isinstance(resolution, list)
            and len(resolution) == 2
            and all(
                isinstance(v, int) and v > 0
                for v in resolution
            )
        ):

            self.calibration_resolution = tuple(resolution)

    def save_settings(self):

        save_json(
            SETTINGS,
            {
                "parameters": self.parameters.copy(),
                "calibration_resolution": (
                    self.calibration_resolution
                )
            }
        )

    def validate_input(self, key):

        previous = self.parameters[key]

        valid = super().validate_input(key)

        if (
            valid
            and not self.restoring_settings
            and previous != self.parameters[key]
            and key != "confidence"
        ):

            if self.mode != "camera" or self.frame is None:

                # Edited without a known camera resolution.
                self.calibration_resolution = None

        return valid

    def apply_calibration(self):

        valid = [
            self.validate_input(key)
            for key in self.variables
        ]

        self.focus_set()

        if not all(valid):
            return

        calibration = super().get_calibration()

        if (
            self.mode == "camera"
            and self.frame is not None
            and calibration is not None
        ):

            height, width = self.frame.shape[:2]

            if not 0 <= calibration.cy_px < height:

                self.status.set(
                    "Invalid principal point for current camera"
                )

                return

            self.calibration_resolution = (
                width, height
            )

            message = (
                f"Calibration saved | {width}x{height}"
            )

        else:

            message = (
                "Settings saved | "
                "Apply calibration with active webcam"
            )

        try:

            self.save_settings()

        except OSError as error:

            self.status.set(f"Save error: {error}")
            return

        self.render_frame()
        self.status.set(message)

    def get_calibration(self):

        calibration = super().get_calibration()

        if calibration is None or self.frame is None:
            return None

        height, width = self.frame.shape[:2]

        if self.calibration_resolution != (width, height):
            return None

        return calibration

    # =====================================
    # VALIDATION DATA PERSISTENCE
    # =====================================

    def measurement_data(self):

        return {
            "signature": self.validation_signature,
            "samples": self.validation_samples
        }

    def save_measurements(self):

        try:

            save_json(
                MEASUREMENTS,
                self.measurement_data()
            )

            return True

        except OSError as error:

            self.validation_status.set(
                f"Measurement save error: {error}"
            )

            return False

    def restore_measurements(self):

        data = self.read_json(MEASUREMENTS)

        samples = data.get("samples", [])
        signature = data.get("signature")

        if not samples or signature is None:
            return

        self.validation_samples = samples

        self.validation_signature = tuple(signature)

        self.refresh_distance_results()

        self.validation_status.set(
            f"{len(samples)} previous measurements restored"
        )

    def freeze_validation_frame(self):

        super().freeze_validation_frame()

        if self.validation_snapshot is not None:

            # Also keep detection threshold fixed
            # throughout an individual validation run.
            snapshot = self.validation_snapshot

            snapshot["signature"] += (
                snapshot["confidence_threshold"],
            )

    def record_measurement(self):

        previous_count = len(self.validation_samples)

        super().record_measurement()

        if len(self.validation_samples) != previous_count:

            if self.save_measurements():

                self.validation_status.set(
                    "Measurement recorded and saved locally."
                )

    def remove_last_measurement(self):

        super().remove_last_measurement()
        self.save_measurements()

    # =====================================
    # START A NEW VALIDATION RUN
    # =====================================

    def new_validation_run(self):

        if self.validation_samples:

            confirmed = messagebox.askyesno(
                "New validation run",
                "Archive existing measurements and start a new run?"
            )

            if not confirmed:
                return

            timestamp = datetime.now().strftime(
                "%Y%m%d_%H%M%S_%f"
            )

            archive = (
                STATE / "archives" /
                f"validation_{timestamp}.json"
            )

            try:

                save_json(
                    archive,
                    self.measurement_data()
                )

            except OSError as error:

                self.validation_status.set(
                    f"Archive error: {error}"
                )

                return

        self.validation_samples = []
        self.validation_signature = None
        self.validation_snapshot = None

        self.validation_photo = None

        self.snapshot_label.configure(
            image="",
            text="No validation frame captured"
        )

        self.target_selector.configure(values=[])
        self.target.set("")
        self.reference.set("")
        self.estimated.set("-- m")

        self.record_button.configure(state="disabled")

        self.refresh_distance_results()

        if self.save_measurements():

            self.validation_status.set(
                "New validation run ready"
            )

        self.focus_set()

    # =====================================
    # APPLICATION SHUTDOWN
    # =====================================

    def close_app(self):

        for key in self.variables:
            self.validate_input(key)

        try:

            self.save_settings()

            if not self.save_measurements():

                messagebox.showwarning(
                    "Save warning",
                    "Distance measurements could not be saved."
                )

        except OSError as error:

            messagebox.showwarning(
                "Save warning",
                str(error)
            )

        super().close_app()


if __name__ == "__main__":

    app = PersistentApp()
    app.mainloop()
