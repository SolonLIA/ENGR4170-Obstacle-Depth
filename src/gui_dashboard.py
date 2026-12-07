import csv
from PIL import Image, ImageTk
from gui import ROOT
import numpy as np
from tkinter import ttk

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from gui_stream import StreamingPerceptionApp
from gui import RESULTS, EXPERIMENTS, PANEL, FG, MUTED


FIGURES = RESULTS / "figures"

COLORS = [
    "#3985df",
    "#e5a044",
    "#4dbb91",
    "#b088e5"
]


class DashboardApp(StreamingPerceptionApp):

    def build_analysis_sections(self):

        self.section_title("03 - Detailed Performance Analysis")

        panel = ttk.Frame(
            self.content,
            style="Panel.TFrame",
            padding=12
        )

        panel.pack(fill="x")

        self.figures = {}
        self.analysis_panels = {}

        for key, title, height in [
            ("overall", "Overall Held-out Performance", 3.6),
            ("environment", "Environmental Robustness", 4.2),
            ("training", "Training Convergence", 3.8)
        ]:

            ttk.Label(
                panel,
                text=title,
                style="Panel.TLabel",
                font=("Segoe UI", 12, "bold")
            ).pack(anchor="w", pady=(12, 6))

            figure = Figure(
                figsize=(11, height),
                dpi=100,
                facecolor=PANEL,
                layout="constrained"
            )

            canvas = FigureCanvasTkAgg(
                figure, master=panel
            )

            widget = canvas.get_tk_widget()
            widget.pack(fill="x", pady=(0, 12))

            widget.bind(
                "<MouseWheel>", self.scroll_dashboard
            )

            self.figures[key] = (figure, canvas)

        sections = [
            ("distance", "04 - Monocular Distance Validation",
             "Reference measurements, estimated distances, MAE and RMSE."),
            ("failures", "05 - Representative Failure Cases",
             "False positives, missed detections and distance limitations."),
            ("export", "06 - Data Export and System Information",
             "Screenshots, CSV logs and deployment information.")
        ]

        for key, title, description in sections:

            self.section_title(title)

            panel = ttk.Frame(
                self.content,
                style="Panel.TFrame",
                padding=20
            )

            panel.pack(fill="x", pady=(0, 8))

            self.analysis_panels[key] = panel

            ttk.Label(
                panel,
                text=description,
                style="Panel.TLabel"
            ).pack(anchor="w")

            ttk.Label(
                panel,
                text="Pending integration",
                style="Panel.TLabel"
            ).pack(anchor="w", pady=(15, 30))


        self.build_failure_gallery()

    # =====================================
    # REPRESENTATIVE FAILURE CASES
    # =====================================

    def build_failure_gallery(self):

        panel = self.analysis_panels["failures"]

        for widget in panel.winfo_children():
            widget.destroy()

        records = self.read_json(
            ROOT / "runs/failure_cases/index.json"
        )

        self.failure_images = []
        self.failure_photos = []
        self.failure_captions = []
        self.failure_width = 0

        ttk.Label(
            panel,
            text="B2 versus W2 | Confidence: 0.25 | "
                 "Matching IoU: 0.50",
            style="Panel.TLabel",
            font=("Segoe UI", 12, "bold")
        ).pack(anchor="w", pady=(0, 8))

        ttk.Label(
            panel,
            text="Selected illustrative cases, not random samples.",
            style="Panel.TLabel"
        ).pack(anchor="w", pady=(0, 10))

        if not isinstance(records, list) or not records:

            ttk.Label(
                panel,
                text="Failure case data unavailable.",
                style="Panel.TLabel"
            ).pack(anchor="w")

            return

        legend = ttk.Frame(
            panel, style="Panel.TFrame"
        )

        legend.pack(fill="x", pady=8)

        for text, color in [
            ("TP - Correct detection", "#50d250"),
            ("FP - False positive", "#ffa500"),
            ("FN - Missed ground truth", "#ff5555")
        ]:

            ttk.Label(
                legend,
                text=text,
                foreground=color,
                style="Panel.TLabel"
            ).pack(side="left", padx=(0, 24))

        for record in records:

            ttk.Separator(
                panel, orient="horizontal"
            ).pack(fill="x", pady=12)

            title = (
                f"Case {record['case']:02d} - "
                f"{record['condition'].upper()}"
            )

            ttk.Label(
                panel,
                text=title,
                style="Panel.TLabel",
                font=("Segoe UI", 13, "bold")
            ).pack(anchor="w", pady=(6, 8))

            b2 = record["B2"]
            w2 = record["W2"]

            text = (
                f"B2: TP={b2['TP']} | "
                f"FP={b2['FP']} | FN={b2['FN']}     "
                f"W2: TP={w2['TP']} | "
                f"FP={w2['FP']} | FN={w2['FN']}"
            )

            caption = ttk.Label(
                panel,
                text=text,
                style="Panel.TLabel"
            )

            caption.pack(anchor="w", pady=4)
            self.failure_captions.append(caption)

            ttk.Label(
                panel,
                text=(
                    f"Recovered by W2: "
                    f"{record['recovered_by_W2']} | "
                    f"Lost by W2: "
                    f"{record['lost_by_W2']}"
                ),
                style="Panel.TLabel"
            ).pack(anchor="w", pady=(0, 8))

            image_path = (
                ROOT / record["comparison_image"]
            )

            try:

                with Image.open(image_path) as image:
                    original = image.convert("RGB")

            except OSError:

                ttk.Label(
                    panel,
                    text=f"Image unavailable: {image_path.name}",
                    style="Panel.TLabel"
                ).pack(anchor="w")

                continue

            label = ttk.Label(
                panel, style="Panel.TLabel"
            )

            label.pack(fill="x", pady=(0, 12))

            self.failure_images.append(
                (label, original)
            )

        panel.bind(
            "<Configure>",
            self.resize_failure_gallery,
            add="+"
        )

        self.after_idle(
            self.resize_failure_gallery
        )

    def resize_failure_gallery(self, event=None):

        panel = self.analysis_panels["failures"]

        width = panel.winfo_width() - 48

        if width < 100:
            return

        if width == self.failure_width:
            return

        self.failure_width = width

        photos = []

        for label, original in self.failure_images:

            scale = min(
                2.0, width / original.width
            )

            size = (
                max(1, round(original.width * scale)),
                max(1, round(original.height * scale))
            )

            resized = original.resize(
                size,
                Image.Resampling.LANCZOS
            )

            photo = ImageTk.PhotoImage(
                resized, master=self
            )

            label.configure(image=photo, anchor="center")
            photos.append(photo)

        self.failure_photos = photos

        for caption in self.failure_captions:
            caption.configure(wraplength=width)

    # =====================================
    # PLOT STYLING
    # =====================================

    def style_axis(self, ax):

        ax.set_facecolor("#151b25")
        ax.tick_params(colors=FG)

        ax.xaxis.label.set_color(FG)
        ax.yaxis.label.set_color(FG)
        ax.title.set_color(FG)

        for spine in ax.spines.values():
            spine.set_color("#526074")

        ax.set_axisbelow(True)

    def style_legend(self, ax):

        legend = ax.legend(
            facecolor=PANEL,
            edgecolor="#526074",
            labelcolor=FG,
            fontsize=9
        )

        return legend

    # =====================================
    # LOAD EVALUATION RESULTS
    # =====================================

    def refresh_results(self):

        super().refresh_results()

        reports = {
            exp: self.read_json(
                RESULTS / exp / "heldout_metrics.json"
            )
            for exp in EXPERIMENTS
        }

        self.plot_overall(reports)
        self.plot_environment(reports)
        self.plot_training()

        FIGURES.mkdir(parents=True, exist_ok=True)

        for key, (figure, canvas) in self.figures.items():

            canvas.draw_idle()

            figure.savefig(
                FIGURES / f"{key}.png",
                dpi=180,
                facecolor=figure.get_facecolor()
            )

        self.status.set(
            "Evaluation results and performance graphs refreshed"
        )

    # =====================================
    # OVERALL COMPARISON
    # =====================================

    def plot_overall(self, reports):

        figure, canvas = self.figures["overall"]
        figure.clear()

        ax = figure.add_subplot(111)
        self.style_axis(ax)

        ids = list(EXPERIMENTS)
        positions = np.arange(len(ids))
        width = 0.24

        metrics = [
            ("map50", "mAP50"),
            ("map50_95", "mAP50-95"),
            ("f1", "F1")
        ]

        for index, (key, label) in enumerate(metrics):

            values = [
                reports[exp].get("overall", {}).get(
                    key, np.nan
                ) * 100
                for exp in ids
            ]

            ax.bar(
                positions + (index - 1) * width,
                values,
                width,
                label=label,
                color=COLORS[index]
            )

        ax.set_xticks(positions, ids)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Performance (%)")
        ax.set_title(
            "Comparison across all eight configurations"
        )

        ax.grid(axis="y", alpha=0.2)

        self.style_legend(ax)

    # =====================================
    # ENVIRONMENTAL HEATMAP
    # =====================================

    def plot_environment(self, reports):

        figure, canvas = self.figures["environment"]
        figure.clear()

        ax = figure.add_subplot(111)
        self.style_axis(ax)

        ids = list(EXPERIMENTS)

        conditions = [
            "mixed", "normal", "fog",
            "night", "rain", "snow"
        ]

        matrix = np.array([
            [
                reports[exp].get(
                    "environmental", {}
                ).get(
                    condition, {}
                ).get("map50", np.nan) * 100

                for condition in conditions
            ]
            for exp in ids
        ])

        heatmap = ax.imshow(
            np.ma.masked_invalid(matrix),
            cmap="viridis",
            vmin=0,
            vmax=100,
            aspect="auto"
        )

        ax.set_xticks(
            range(len(conditions)),
            [c.capitalize() for c in conditions]
        )

        ax.set_yticks(range(len(ids)), ids)

        ax.set_title("Environmental mAP50 (%)")

        for row in range(len(ids)):

            for col in range(len(conditions)):

                value = matrix[row, col]

                if np.isfinite(value):

                    ax.text(
                        col, row,
                        f"{value:.1f}%",
                        ha="center",
                        va="center",
                        color=(
                            "black" if value >= 65
                            else "white"
                        ),
                        fontsize=10
                    )

        colorbar = figure.colorbar(
            heatmap, ax=ax, pad=0.02
        )

        colorbar.set_label("mAP50 (%)", color=FG)
        colorbar.ax.tick_params(colors=FG)

    # =====================================
    # TRAINING CURVES
    # =====================================

    def plot_training(self):

        figure, canvas = self.figures["training"]
        figure.clear()

        ax1, ax2 = figure.subplots(1, 2)

        self.style_axis(ax1)
        self.style_axis(ax2)

        plotted = False

        for index, exp in enumerate([
            "W1", "W2", "W3", "W4"
        ]):

            path = (
                RESULTS / exp / "training_history.csv"
            )

            if not path.is_file():
                continue

            with path.open(
                encoding="utf-8-sig",
                newline=""
            ) as file:

                rows = [
                    {k.strip(): v for k, v in row.items()}
                    for row in csv.DictReader(file)
                ]

            if not rows:
                continue

            epochs = np.array([
                float(row["epoch"]) for row in rows
            ])

            if epochs[0] == 0:
                epochs += 1

            map50 = [
                float(row["metrics/mAP50(B)"]) * 100
                for row in rows
            ]

            cls_loss = [
                float(row["train/cls_loss"])
                for row in rows
            ]

            ax1.plot(
                epochs, map50,
                marker="o",
                markersize=4,
                color=COLORS[index],
                label=exp
            )

            ax2.plot(
                epochs, cls_loss,
                marker="o",
                markersize=4,
                color=COLORS[index],
                label=exp
            )

            plotted = True

        ax1.set_title("Development-validation mAP50")
        ax1.set_ylabel("mAP50 (%)")
        ax1.set_ylim(0, 100)

        ax2.set_title("Training classification loss")
        ax2.set_ylabel("Classification loss")

        for ax in (ax1, ax2):

            ax.set_xlabel("Epoch")
            ax.set_xticks(range(1, 11))
            ax.grid(alpha=0.2)

            if plotted:
                self.style_legend(ax)
            else:
                ax.text(
                    0.5, 0.5,
                    "Training history unavailable",
                    transform=ax.transAxes,
                    ha="center",
                    color=MUTED
                )


if __name__ == "__main__":

    app = DashboardApp()
    app.mainloop()
