from pathlib import Path
import ctypes
import json
import math
import sys
import tkinter as tk
from tkinter import ttk

# Support both Python scripts and standalone executables.
ROOT = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parents[1]
)
RESULTS = ROOT / "results"

# Windows native DPI awareness.
if sys.platform == "win32":
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(
            ctypes.c_void_p(-4)
        )
    except (AttributeError, OSError):
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except (AttributeError, OSError):
            pass

BG = "#151b25"
PANEL = "#232d3c"
FIELD = "#344359"
FG = "#e5edf6"
MUTED = "#aebed0"
ACCENT = "#397fc2"

EXPERIMENTS = {
    "B1": ("Pretrained", 416, None, None),
    "B2": ("Pretrained", 640, None, None),
    "P1": ("Prompt-adjusted", 416, None, None),
    "P2": ("Prompt-adjusted", 640, None, None),
    "W1": ("Fine-tuned", 640, 1523, 0.0005),
    "W2": ("Fine-tuned", 640, 3047, 0.0001),
    "W3": ("Fine-tuned", 640, 1523, 0.0001),
    "W4": ("Fine-tuned", 640, 3047, 0.0005)
}


class PerceptionApp(tk.Tk):

    def __init__(self):

        super().__init__()

        self.title("ENGR 4170 - AGV Perception System")
        self.configure(bg=BG)
        self.minsize(800, 500)

        self.geometry(
            f"{int(self.winfo_screenwidth() * 0.9)}x"
            f"{int(self.winfo_screenheight() * 0.85)}"
        )

        if sys.platform == "win32":
            self.state("zoomed")

        self.active_model = tk.StringVar(value="B2")
        self.status = tk.StringVar(value="Ready")

        self.parameters = {
            "camera_height": "",
            "camera_pitch": "30.0",
            "focal_length": "",
            "principal_point": "",
            "confidence": "0.25"
        }

        self.variables = {}
        self.entries = {}
        self.compact = None

        self.configure_styles()
        self.build_interface()
        self.refresh_results()

        self.bind_all("<MouseWheel>", self.scroll_dashboard)
        self.bind_all("<Button-1>", self.release_focus, add="+")
        self.bind("<F11>", self.toggle_fullscreen)
        self.bind("<Escape>", lambda e:
                  self.attributes("-fullscreen", False))

    # =====================================
    # STYLES
    # =====================================

    def configure_styles(self):

        self.option_add("*Font", "{Segoe UI} 10")

        style = ttk.Style(self)
        style.theme_use("clam")

        style.configure(
            ".", background=BG,
            foreground=FG, font=("Segoe UI", 10)
        )

        style.configure("TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("TLabel", background=BG, foreground=FG)

        style.configure(
            "Panel.TLabel", background=PANEL, foreground=FG
        )

        style.configure(
            "Title.TLabel", font=("Segoe UI", 18, "bold")
        )

        style.configure(
            "Section.TLabel", font=("Segoe UI", 13, "bold")
        )

        style.configure(
            "TButton", background=FIELD,
            foreground=FG, padding=8
        )

        style.map(
            "TButton", background=[("active", ACCENT)]
        )

        style.configure(
            "TEntry", fieldbackground=FIELD,
            foreground=FG, insertcolor=FG
        )

        style.configure(
            "TCombobox", fieldbackground=FIELD,
            background=FIELD, foreground=FG
        )

        style.map(
            "TCombobox",
            fieldbackground=[("readonly", FIELD)],
            foreground=[("readonly", FG)]
        )

        style.configure(
            "Treeview", background=PANEL,
            fieldbackground=PANEL,
            foreground=FG, rowheight=30
        )

        style.configure(
            "Treeview.Heading",
            background=FIELD, foreground=FG
        )

        style.map(
            "Treeview",
            background=[("selected", ACCENT)],
            foreground=[("selected", "#ffffff")]
        )

    # =====================================
    # MAIN SCROLLABLE PAGE
    # =====================================

    def build_interface(self):

        header = ttk.Frame(self, padding=14)
        header.pack(fill="x")

        ttk.Label(
            header,
            text="ENGR 4170 | AGV Perception System",
            style="Title.TLabel", font=("Segoe UI", 22, "bold")
        ).pack(side="left")

        ttk.Label(
            header, text="100% | v0.1"
        ).pack(side="right")

        container = ttk.Frame(self)
        container.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(
            container, bg=BG, highlightthickness=0
        )

        scrollbar = ttk.Scrollbar(
            container, orient="vertical",
            command=self.canvas.yview
        )

        scrollbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

        self.canvas.configure(yscrollcommand=scrollbar.set)

        self.content = ttk.Frame(self.canvas, padding=16)

        self.content_id = self.canvas.create_window(
            (0, 0), window=self.content, anchor="nw"
        )

        self.content.bind(
            "<Configure>",
            lambda e: self.canvas.configure(
                scrollregion=self.canvas.bbox("all")
            )
        )

        self.build_live_section()
        self.build_comparison_section()
        self.build_analysis_sections()

        self.canvas.bind("<Configure>", self.resize_dashboard)

        footer = ttk.Frame(self, padding=10)
        footer.pack(fill="x")

        ttk.Label(
            footer, textvariable=self.status
        ).pack(side="left")

    def section_title(self, title):

        ttk.Label(
            self.content,
            text=title,
            style="Section.TLabel", font=("Segoe UI", 16, "bold")
        ).pack(anchor="w", pady=(16, 8))

    # =====================================
    # LIVE DETECTION AND CALIBRATION
    # =====================================

    def build_live_section(self):

        self.section_title("01 - Live Detection and Calibration")

        self.live_layout = ttk.Frame(self.content)
        self.live_layout.pack(fill="x")

        self.live_layout.columnconfigure(0, weight=3)
        self.live_layout.columnconfigure(1, weight=2)

        self.camera_panel = ttk.Frame(
            self.live_layout, style="Panel.TFrame", padding=12
        )

        self.camera_panel.grid(
            row=0, column=0, sticky="nsew", padx=(0, 10)
        )

        self.camera = tk.Canvas(
            self.camera_panel, bg="#101620",
            height=360, width=320, highlightthickness=0
        )

        self.camera.pack(fill="both", expand=True)
        self.camera.bind("<Configure>", self.draw_placeholder)

        self.controls = ttk.Frame(
            self.live_layout, style="Panel.TFrame", padding=16
        )

        self.controls.grid(row=0, column=1, sticky="nsew")
        self.controls.columnconfigure(1, weight=1)

        ttk.Label(
            self.controls, text="Active experiment",
            style="Panel.TLabel"
        ).grid(row=0, column=0, sticky="w", pady=6)

        self.model_selector = ttk.Combobox(
            self.controls,
            values=list(EXPERIMENTS),
            textvariable=self.active_model,
            state="readonly"
        )

        self.model_selector.grid(
            row=0, column=1, sticky="ew", padx=(12, 0)
        )

        self.model_selector.bind(
            "<<ComboboxSelected>>", self.model_changed
        )

        self.model_selector.bind(
            "<MouseWheel>", self.scroll_dashboard
        )

        fields = [
            ("Camera height (m)", "camera_height"),
            ("Camera pitch (deg)", "camera_pitch"),
            ("Vertical focal length (px)", "focal_length"),
            ("Principal point cy (px)", "principal_point"),
            ("Confidence threshold", "confidence")
        ]

        for row, (label, key) in enumerate(fields, 1):

            ttk.Label(
                self.controls, text=label,
                style="Panel.TLabel"
            ).grid(row=row, column=0, sticky="w", pady=6)

            variable = tk.StringVar(value=self.parameters[key])

            entry = ttk.Entry(
                self.controls, textvariable=variable, width=16
            )

            entry.grid(
                row=row, column=1,
                sticky="ew", padx=(12, 0)
            )

            self.variables[key] = variable
            self.entries[key] = entry

            entry.bind(
                "<Return>",
                lambda e, k=key: self.commit_input(k)
            )

            entry.bind(
                "<FocusOut>",
                lambda e, k=key: self.validate_input(k)
            )

            entry.bind("<MouseWheel>", self.scroll_dashboard)

        ttk.Button(
            self.controls, text="Apply Calibration",
            command=self.apply_calibration
        ).grid(
            row=6, column=0, columnspan=2,
            sticky="ew", pady=(12, 6)
        )

        ttk.Button(
            self.controls,
            text="Start Camera - Pending Integration",
            state="disabled"
        ).grid(
            row=7, column=0, columnspan=2,
            sticky="ew", pady=6
        )

        stats = ttk.Frame(self.content)
        stats.pack(fill="x", pady=12)

        self.stat_values = {}

        for i, title in enumerate([
            "Live FPS", "Latency", "Pedestrians", "Obstacles"
        ]):

            panel = ttk.Frame(
                stats, style="Panel.TFrame", padding=12
            )

            panel.grid(
                row=0, column=i, sticky="nsew", padx=3
            )

            stats.columnconfigure(i, weight=1)

            ttk.Label(
                panel, text=title, style="Panel.TLabel"
            ).pack(anchor="w")

            value = tk.StringVar(value="--")
            self.stat_values[title] = value

            ttk.Label(
                panel, textvariable=value,
                style="Panel.TLabel",
                font=("Segoe UI", 22, "bold")
            ).pack(anchor="w")

    def draw_placeholder(self, event):

        self.camera.delete("all")

        self.camera.create_text(
            event.width / 2, event.height / 2,
            text="LIVE CAMERA PREVIEW\n\nInference not connected",
            fill=MUTED, font=("Segoe UI", 14),
            justify="center"
        )

    # =====================================
    # EXPERIMENT COMPARISON
    # =====================================

    def build_comparison_section(self):

        self.section_title("02 - Experimental Configuration Comparison")

        ttk.Label(
            self.content,
            text="Held-out evaluation: 1,537 images | "
                 "7,972 objects | Confidence = 0.25 for P/R/F1 | "
                 "IoU = 0.50 for matching"
        ).pack(anchor="w")

        ttk.Button(
            self.content, text="Refresh Experiment Results",
            command=self.refresh_results
        ).pack(anchor="e", pady=6)

        columns = [
            "id", "method", "size", "images", "lr",
            "precision", "recall", "f1",
            "map50", "map95", "latency"
        ]

        headings = [
            "ID", "Method", "Input", "Train Images",
            "Learning Rate", "Precision", "Recall",
            "F1", "mAP50", "mAP50-95", "Latency (ms)"
        ]

        widths = [45, 135, 65, 90, 100, 80, 75, 75, 75, 85, 105]

        table_frame = ttk.Frame(self.content)
        table_frame.pack(fill="x")

        self.table = ttk.Treeview(
            table_frame, columns=columns,
            show="headings", height=8, selectmode="browse"
        )

        for key, heading, width in zip(columns, headings, widths):

            self.table.heading(key, text=heading)
            self.table.column(
                key, width=width, minwidth=width,
                anchor="center"
            )

        horizontal = ttk.Scrollbar(
            table_frame, orient="horizontal",
            command=self.table.xview
        )

        self.table.configure(xscrollcommand=horizontal.set)

        self.table.pack(fill="x")
        horizontal.pack(fill="x")

        self.table.bind(
            "<<TreeviewSelect>>", self.table_model_selected
        )

        self.table.bind("<MouseWheel>", self.scroll_dashboard)

        self.details = ttk.Label(
            self.content, text="", justify="left", padding=12
        )

        self.details.pack(fill="x")

    def read_json(self, path):

        try:
            return json.loads(
                path.read_text(encoding="utf-8-sig")
            )
        except (OSError, UnicodeError, json.JSONDecodeError):
            return {}

    def refresh_results(self):

        for item in self.table.get_children():
            self.table.delete(item)

        for exp_id, config in EXPERIMENTS.items():

            method, size, images, lr = config

            report = self.read_json(
                RESULTS / exp_id / "heldout_metrics.json"
            )

            metrics = report.get("overall", {})

            def percent(key):

                value = metrics.get(key)

                return (
                    f"{value * 100:.2f}%"
                    if value is not None else "--"
                )

            latency = report.get("mean_latency_ms")

            self.table.insert(
                "", "end", iid=exp_id,
                values=(
                    exp_id, method, size,
                    images if images is not None else "N/A",
                    f"{lr:.4f}" if lr is not None else "N/A",
                    percent("precision"),
                    percent("recall"),
                    percent("f1"),
                    percent("map50"),
                    percent("map50_95"),
                    f"{latency:.2f}" if latency is not None else "--"
                )
            )

        self.model_changed()
        self.status.set("Held-out evaluation results refreshed")

    def model_changed(self, event=None):

        exp_id = self.active_model.get()

        if exp_id not in EXPERIMENTS:
            return

        if self.table.selection() != (exp_id,):
            self.table.selection_set(exp_id)

        method, size, images, lr = EXPERIMENTS[exp_id]

        report = self.read_json(
            RESULTS / exp_id / "development_metrics.json"
        )

        config = self.read_json(
            RESULTS / exp_id / "configuration.json"
        )

        evaluation = self.read_json(
            RESULTS / exp_id / "heldout_metrics.json"
        )

        settings = config.get("training_settings", {})
        duration = report.get("training_duration_seconds")

        duration_text = (
            f"{duration / 60:.2f} min"
            if duration is not None else "Pending"
        )

        if images is None:
            duration_text = "N/A"

        self.details.configure(
            text=(
                f"Selected configuration: {exp_id}\n"
                f"Architecture: YOLOv8s-WorldV2\n"
                f"Method: {method}\n"
                f"Input resolution: {size}\n"
                f"Training images: {images if images else 'N/A'}\n"
                f"Learning rate: {lr if lr else 'N/A'}\n"
                f"Epochs: {settings.get('epochs', 'N/A')}\n"
                f"Batch size: {settings.get('batch', 'N/A')}\n"
                f"Training duration: {duration_text}\n"
                f"Training status: {config.get('status', 'N/A')}\n"
                f"Held-out evaluation: "
                f"{'Completed' if evaluation else 'Pending'}\n"
                f"Evaluation images: "
                f"{evaluation.get('evaluation_images', 'N/A')}\n"
                f"Benchmark GPU: "
                f"{evaluation.get('gpu', 'N/A')}"
            )
        )

        if event is not None:
            self.focus_set()

        self.status.set(f"{exp_id} selected")

    def table_model_selected(self, event):

        selected = self.table.selection()

        if selected and self.active_model.get() != selected[0]:
            self.active_model.set(selected[0])
            self.model_changed()

    # =====================================
    # ADDITIONAL ANALYSIS SECTIONS
    # =====================================

    def build_analysis_sections(self):

        sections = [
            ("03 - Detailed Performance Analysis",
             "Training curves, metric comparisons and environmental analysis."),
            ("04 - Monocular Distance Validation",
             "Reference measurements, estimated distances, MAE and RMSE."),
            ("05 - Representative Failure Cases",
             "False positives, missed detections and distance limitations."),
            ("06 - Data Export and System Information",
             "Screenshots, CSV logs and deployment information.")
        ]

        for title, description in sections:

            self.section_title(title)

            panel = ttk.Frame(
                self.content, style="Panel.TFrame", padding=20
            )

            panel.pack(fill="x", pady=(0, 8))

            ttk.Label(
                panel, text=description, style="Panel.TLabel"
            ).pack(anchor="w")

            ttk.Label(
                panel, text="Pending integration",
                style="Panel.TLabel"
            ).pack(anchor="w", pady=(15, 30))

    # =====================================
    # INPUT VALIDATION AND FOCUS
    # =====================================

    def validate_input(self, key):

        value = self.variables[key].get().strip()

        optional = {
            "camera_height", "focal_length", "principal_point"
        }

        if not value and key in optional:
            self.parameters[key] = ""
            return True

        limits = {
            "camera_height": (0.001, 100.0),
            "camera_pitch": (-89.0, 89.0),
            "focal_length": (1.0, 100000.0),
            "principal_point": (0.0, 100000.0),
            "confidence": (0.01, 1.0)
        }

        low, high = limits[key]

        try:
            number = float(value)

            if not math.isfinite(number) or not low <= number <= high:
                raise ValueError

        except ValueError:

            self.variables[key].set(self.parameters[key])
            self.status.set(f"Invalid {key}: previous value restored")
            return False

        self.parameters[key] = value
        return True

    def commit_input(self, key):

        if self.validate_input(key):
            self.status.set(f"{key} updated")

        self.focus_set()
        return "break"

    def apply_calibration(self):

        valid = [
            self.validate_input(key) for key in self.variables
        ]

        self.focus_set()

        if all(valid):
            self.status.set(
                "Parameters accepted - distance module pending"
            )

    def release_focus(self, event):

        focused = self.focus_get()

        if focused in self.entries.values():
            if event.widget not in self.entries.values():
                if event.widget != self.model_selector:
                    self.focus_set()

    def scroll_dashboard(self, event):

        steps = int(event.delta / 120)

        if steps == 0:
            steps = 1 if event.delta > 0 else -1

        self.canvas.yview_scroll(-steps * 3, "units")
        return "break"

    # =====================================
    # RESPONSIVE LAYOUT
    # =====================================

    def resize_dashboard(self, event):

        self.canvas.itemconfigure(
            self.content_id, width=event.width
        )

        compact = event.width < 1100

        if compact != self.compact:

            self.compact = compact

            if compact:

                self.camera_panel.grid_configure(
                    row=0, column=0, columnspan=2, padx=0
                )

                self.controls.grid_configure(
                    row=1, column=0,
                    columnspan=2, pady=(10, 0)
                )

            else:

                self.camera_panel.grid_configure(
                    row=0, column=0,
                    columnspan=1, padx=(0, 10)
                )

                self.controls.grid_configure(
                    row=0, column=1,
                    columnspan=1, pady=0
                )

        camera_width = (
            event.width - 65 if compact
            else int(event.width * 0.58)
        )

        camera_height = max(
            240, min(600, int(camera_width * 9 / 16))
        )

        self.camera.configure(height=camera_height)

    def toggle_fullscreen(self, event=None):

        current = bool(self.attributes("-fullscreen"))
        self.attributes("-fullscreen", not current)


if __name__ == "__main__":

    app = PerceptionApp()
    app.mainloop()
