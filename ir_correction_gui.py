"""Tkinter GUI for time-/potential-resolved iR correction."""

from __future__ import annotations

import contextlib
import os
import re
import subprocess
import sys
import threading
import traceback
from pathlib import Path

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
except ModuleNotFoundError as exc:
    if exc.name != "_tkinter":
        raise
    print("This Python environment does not include Tkinter (_tkinter is missing).")
    raise SystemExit(1)


def configure_matplotlib_cache() -> None:
    app_dir = Path(__file__).resolve().parent
    if not os.environ.get("XDG_CACHE_HOME"):
        xdg_cache_dir = app_dir / ".cache"
        try:
            xdg_cache_dir.mkdir(exist_ok=True)
        except OSError:
            pass
        else:
            os.environ["XDG_CACHE_HOME"] = str(xdg_cache_dir)
    if os.environ.get("MPLCONFIGDIR"):
        return
    cache_dir = app_dir / ".matplotlib-cache"
    try:
        cache_dir.mkdir(exist_ok=True)
    except OSError:
        return
    os.environ["MPLCONFIGDIR"] = str(cache_dir)


configure_matplotlib_cache()

import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ir_correction_analysis import (
    EXPORT_DPI,
    IRCorrectionSettings,
    POTENTIAL_METHOD_COLUMNS,
    PlotAxisSpec,
    SUPPORTED_INPUT_SUFFIXES,
    available_potential_methods,
    calculate_tafel_fit,
    ensure_supported_input_path,
    export_processed_data,
    plot_processed_signals,
    plot_tafel,
    process_ir_correction,
)


SIGNAL_COLUMNS = (
    "E_app (V)",
    "E_edl (V)",
    "E_edl manual R_u (V)",
    "Current (A)",
    "Current Density (A/cm2)",
    "R_u (Ω)",
)

MAX_PLOT_AXES = 4
PLOT_EXCLUDED_COLUMNS = {
    "R_u stderr (Ω)",
    "R_u Manual (Ω)",
    "Elapsed Time Source",
    "ru_points",
    "ru_fit_r_squared",
    "ru_fit_rmse",
}
AUTHOR_TEXT = "Weiran Zheng (Guangdong Technion - Israel Institute of Technology)"
COPYRIGHT_TEXT = "© 2026 Weiran Zheng. MIT License."
LICENSE_TEXT = (
    "Open-access research software. Recommended license: MIT License. "
    "The MIT License permits reuse, modification, distribution, and inclusion "
    "with the software, provided the copyright and license notice are retained."
)


def parse_optional_float(text: str) -> float | None:
    value = str(text).strip()
    if not value:
        return None
    return float(value)


class ScrolledFrame(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        canvas = tk.Canvas(self, borderwidth=0, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=canvas.yview)
        self.inner = ttk.Frame(canvas)
        window = canvas.create_window((0, 0), window=self.inner, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        def on_configure(_event=None):
            canvas.configure(scrollregion=canvas.bbox("all"))
            canvas.itemconfigure(window, width=canvas.winfo_width())

        self.inner.bind("<Configure>", on_configure)
        canvas.bind("<Configure>", on_configure)


class IRCorrectionApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Time-/Potential-Resolved iR Correction")
        self.geometry("1180x760")
        self.minsize(980, 650)

        self.processed: pd.DataFrame | None = None
        self.current_figure = None
        self.worker_thread: threading.Thread | None = None

        self.input_var = tk.StringVar()
        self.output_var = tk.StringVar(value=str(Path.cwd() / "output" / "ir_correction"))
        self.status_var = tk.StringVar(value="Ready")
        self.summary_var = tk.StringVar(value="Load a tr-EIA or staircase EIS file to begin.")

        self.potential_offset_var = tk.StringVar(value="0")
        self.time_unit_var = tk.StringVar(value="minutes")
        self.start_zero_var = tk.BooleanVar(value=True)
        self.filter_positive_frequency_var = tk.BooleanVar(value=True)
        self.filter_nonpositive_z_imag_var = tk.BooleanVar(value=False)
        self.hf_mode_var = tk.StringVar(value="intercept")
        self.hf_points_var = tk.StringVar(value="3")
        self.hf_min_frequency_var = tk.StringVar(value="")
        self.manual_ru_var = tk.StringVar(value="")
        self.area_var = tk.StringVar(value="")

        self.x_mode_var = tk.StringVar(value="Time series")
        self.overlay_var = tk.BooleanVar(value=True)
        self.show_ru_error_bars_var = tk.BooleanVar(value=True)
        self.plot_axis_count_var = tk.StringVar(value="1")
        self.figure_width_var = tk.StringVar(value="8.5")
        self.figure_height_var = tk.StringVar(value="")
        self.marker_style_var = tk.StringVar(value="o")
        self.marker_size_var = tk.StringVar(value="3.0")
        self.plot_axis_rows: list[dict[str, object]] = []
        self.tafel_method_var = tk.StringVar(value="E_edl (100% iR-corrected, R_u)")
        self.tafel_current_density_var = tk.BooleanVar(value=False)
        self.tafel_min_potential_var = tk.StringVar(value="")
        self.tafel_max_potential_var = tk.StringVar(value="")
        self.tafel_min_current_var = tk.StringVar(value="")
        self.tafel_max_current_var = tk.StringVar(value="")

        self._build_ui()

    def _build_ui(self) -> None:
        header = ttk.Frame(self, padding=(12, 10, 12, 6))
        header.pack(fill="x")
        header.columnconfigure(0, weight=1)
        ttk.Label(header, text="Time-/Potential-Resolved iR Correction", font=("TkDefaultFont", 16, "bold")).grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(header, text=COPYRIGHT_TEXT, foreground="#555").grid(row=0, column=1, sticky="e")

        controls = ttk.Frame(self, padding=(12, 0, 12, 10))
        controls.pack(fill="x")
        button_row = ttk.Frame(controls)
        button_row.pack(side="left")
        ttk.Button(button_row, text="Process Data", command=self.process_data).pack(side="left")
        ttk.Button(button_row, text="Export Processed Data", command=self.export_data).pack(side="left", padx=(8, 0))
        ttk.Button(button_row, text="Save Current Figure", command=self.save_current_figure).pack(side="left", padx=(8, 0))
        ttk.Button(button_row, text="Open Output Folder", command=self.open_output_folder).pack(side="left", padx=(8, 0))
        ttk.Label(controls, textvariable=self.status_var).pack(side="right")

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        self.input_tab = ScrolledFrame(self.notebook)
        self.notebook.add(self.input_tab, text="Input & Correction")
        self.tafel_tab = ScrolledFrame(self.notebook)
        self.notebook.add(self.tafel_tab, text="Tafel")
        self.preview_tab = ttk.Frame(self.notebook, padding=(8, 8))
        self.notebook.add(self.preview_tab, text="Figure & Visualization")
        self.about_tab = ttk.Frame(self.notebook, padding=(12, 12))
        self.notebook.add(self.about_tab, text="About & License")

        self._build_input_tab(self.input_tab.inner)
        self._build_tafel_tab(self.tafel_tab.inner)
        self._build_preview_tab(self.preview_tab)
        self._build_about_tab(self.about_tab)

    def _section(self, parent, title: str, row: int) -> ttk.LabelFrame:
        section = ttk.LabelFrame(parent, text=title, padding=(10, 8))
        section.grid(row=row, column=0, sticky="ew", pady=(0, 10))
        section.grid_columnconfigure(1, weight=1)
        parent.grid_columnconfigure(0, weight=1)
        return section

    def _entry(self, parent, row: int, label: str, variable: tk.StringVar, width: int = 28, hint: str = "") -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=3)
        ttk.Entry(parent, textvariable=variable, width=width).grid(row=row, column=1, sticky="ew", pady=3)
        if hint:
            ttk.Label(parent, text=hint, foreground="#555").grid(row=row, column=2, sticky="w", padx=(8, 0))

    def _build_input_tab(self, parent) -> None:
        files = self._section(parent, "Step 1 - Files", 0)
        self._entry(files, 0, "Input file", self.input_var, width=80, hint="Delimited .txt or .csv EIS table")
        ttk.Button(files, text="Browse", command=self.browse_input).grid(row=0, column=3, padx=(8, 0))
        self._entry(files, 1, "Output folder", self.output_var, width=80)
        ttk.Button(files, text="Browse", command=self.browse_output).grid(row=1, column=3, padx=(8, 0))

        correction = self._section(parent, "Step 2 - Correction Settings", 1)
        self._entry(correction, 0, "Potential offset / V", self.potential_offset_var, hint="Added before correction.")
        ttk.Label(correction, text="Time unit").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=3)
        ttk.Combobox(
            correction,
            textvariable=self.time_unit_var,
            values=("seconds", "minutes", "hours"),
            state="readonly",
            width=25,
        ).grid(row=1, column=1, sticky="w", pady=3)
        ttk.Checkbutton(correction, text="Start plotted time from zero", variable=self.start_zero_var).grid(
            row=2, column=1, sticky="w", pady=3
        )
        ttk.Checkbutton(correction, text="Keep only positive-frequency points", variable=self.filter_positive_frequency_var).grid(
            row=3, column=1, sticky="w", pady=3
        )
        ttk.Checkbutton(correction, text="Keep only Z Imag <= 0", variable=self.filter_nonpositive_z_imag_var).grid(
            row=4, column=1, sticky="w", pady=3
        )

        hf = self._section(parent, "Step 3 - R_u", 2)
        ttk.Label(
            hf,
            text=(
                "Recommended method: real-axis intercept from the highest-frequency impedance points. "
                "It estimates R_u at Z Imag = 0 and reports regression uncertainty when available."
            ),
            wraplength=860,
            justify="left",
            foreground="#555",
        ).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 8))
        ttk.Label(hf, text="Mode").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=3)
        ttk.Combobox(
            hf,
            textvariable=self.hf_mode_var,
            values=("intercept", "mean_real", "median_real"),
            state="readonly",
            width=25,
        ).grid(row=1, column=1, sticky="w", pady=3)
        self._entry(hf, 2, "Highest-frequency points", self.hf_points_var, hint="Use enough points for a stable intercept, usually 3-5.")
        self._entry(hf, 3, "Minimum frequency / Hz", self.hf_min_frequency_var, hint="Blank uses the highest points available.")
        self._entry(hf, 4, "Manual R_u / Ω", self.manual_ru_var, hint="Optional comparison correction.")
        ttk.Label(hf, text="iR compensation").grid(row=5, column=0, sticky="w", padx=(0, 8), pady=3)
        ttk.Label(hf, text="100% R_u correction (E - I x R_u)", foreground="#555").grid(
            row=5, column=1, sticky="w", pady=3
        )
        self._entry(hf, 6, "Electrode area / cm^2", self.area_var, hint="Optional, used for current density and Tafel.")

        summary = self._section(parent, "Processed Data Summary", 3)
        ttk.Label(summary, textvariable=self.summary_var, wraplength=850, justify="left").grid(
            row=0, column=0, columnspan=3, sticky="w"
        )
        self.table_preview = tk.Text(summary, height=12, wrap="none", state="disabled")
        self.table_preview.grid(row=1, column=0, columnspan=3, sticky="nsew", pady=(8, 0))
        summary.grid_rowconfigure(1, weight=1)

    def _build_plot_tab(self, parent) -> None:
        settings = self._section(parent, "Plot Settings", 0)
        ttk.Label(settings, text="Number of axes").grid(row=0, column=0, sticky="w", padx=(0, 8), pady=3)
        axis_count = ttk.Combobox(
            settings,
            textvariable=self.plot_axis_count_var,
            values=tuple(str(value) for value in range(1, MAX_PLOT_AXES + 1)),
            state="readonly",
            width=8,
        )
        axis_count.grid(row=0, column=1, sticky="w", pady=3)
        axis_count.bind("<<ComboboxSelected>>", lambda _event: self._refresh_plot_axis_rows())
        ttk.Checkbutton(settings, text="Overlay selected Y signals on each axis", variable=self.overlay_var).grid(
            row=1, column=1, sticky="w", pady=3
        )
        ttk.Checkbutton(settings, text="Show R_u error bars", variable=self.show_ru_error_bars_var).grid(
            row=2, column=1, sticky="w", pady=3
        )
        ttk.Label(settings, text="Figure width / in").grid(row=3, column=0, sticky="w", padx=(0, 8), pady=3)
        ttk.Entry(settings, textvariable=self.figure_width_var, width=10).grid(row=3, column=1, sticky="w", pady=3)
        ttk.Label(settings, text="Figure height / in").grid(row=4, column=0, sticky="w", padx=(0, 8), pady=3)
        ttk.Entry(settings, textvariable=self.figure_height_var, width=10).grid(row=4, column=1, sticky="w", pady=3)
        ttk.Label(settings, text="Leave height blank for automatic height from the number of axes.", foreground="#555").grid(
            row=5, column=1, sticky="w", pady=(0, 3)
        )
        ttk.Label(settings, text="Marker style").grid(row=6, column=0, sticky="w", padx=(0, 8), pady=3)
        ttk.Combobox(
            settings,
            textvariable=self.marker_style_var,
            values=("o", "s", "^", "v", "D", "x", "+", "*", ".", "None"),
            state="readonly",
            width=10,
        ).grid(row=6, column=1, sticky="w", pady=3)
        ttk.Label(settings, text="Marker size").grid(row=7, column=0, sticky="w", padx=(0, 8), pady=3)
        ttk.Entry(settings, textvariable=self.marker_size_var, width=10).grid(row=7, column=1, sticky="w", pady=3)

        axes = self._section(parent, "Axes", 1)
        ttk.Label(
            axes,
            text="Choose the X column and one or more Y columns for each axis. The Y label updates from the selection and can be edited.",
            wraplength=900,
            justify="left",
        ).grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self.plot_axes_container = ttk.Frame(axes)
        self.plot_axes_container.grid(row=1, column=0, sticky="ew")
        ttk.Button(axes, text="Plot Selected Axes", command=self.plot_signals).grid(row=2, column=0, sticky="w", pady=(8, 0))
        self._create_plot_axis_rows()

    def _plot_column_options(self) -> tuple[str, ...]:
        if self.processed is not None:
            return tuple(
                column
                for column in self.processed.columns
                if pd.api.types.is_numeric_dtype(self.processed[column]) and column not in PLOT_EXCLUDED_COLUMNS
            )
        defaults = ("Elapsed Time (s)", "Time (min)", *SIGNAL_COLUMNS)
        return tuple(dict.fromkeys(defaults))

    def _default_x_column(self, columns: tuple[str, ...]) -> str:
        time_columns = [column for column in columns if column.startswith("Time (")]
        if time_columns:
            return time_columns[0]
        if "Elapsed Time (s)" in columns:
            return "Elapsed Time (s)"
        return columns[0] if columns else ""

    def _create_plot_axis_rows(self) -> None:
        columns = self._plot_column_options()
        default_y_columns = [
            ("E_app (V)", "E_edl (V)"),
            ("Current (A)",),
            ("R_u (Ω)",),
            ("Current Density (A/cm2)",),
        ]
        for axis_idx in range(MAX_PLOT_AXES):
            frame = ttk.LabelFrame(self.plot_axes_container, text=f"Axis {axis_idx + 1}", padding=(8, 6))
            frame.grid(row=axis_idx, column=0, sticky="ew", pady=(0, 8))
            frame.grid_columnconfigure(1, weight=1)

            x_var = tk.StringVar(value=self._default_x_column(columns))
            y_label_var = tk.StringVar()
            ttk.Label(frame, text="X column").grid(row=0, column=0, sticky="w", padx=(0, 8), pady=3)
            x_combo = ttk.Combobox(frame, textvariable=x_var, values=columns, state="readonly", width=42)
            x_combo.grid(row=0, column=1, sticky="ew", pady=3)

            ttk.Label(frame, text="Y label").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=3)
            ttk.Entry(frame, textvariable=y_label_var, width=42).grid(row=1, column=1, sticky="ew", pady=3)

            ttk.Label(frame, text="Y columns").grid(row=2, column=0, sticky="nw", padx=(0, 8), pady=3)
            y_listbox = tk.Listbox(frame, selectmode="extended", height=7, exportselection=False)
            y_listbox.grid(row=2, column=1, sticky="ew", pady=3)
            for column in columns:
                y_listbox.insert("end", column)
            for column in default_y_columns[axis_idx]:
                if column in columns:
                    y_listbox.selection_set(columns.index(column))
            y_listbox.bind("<<ListboxSelect>>", lambda _event, idx=axis_idx: self._sync_axis_label(idx))

            x_min_var = tk.StringVar()
            x_max_var = tk.StringVar()
            y_min_var = tk.StringVar()
            y_max_var = tk.StringVar()
            y_colors_var = tk.StringVar()
            custom_y_var = tk.StringVar()
            custom_label_var = tk.StringVar()
            custom_color_var = tk.StringVar()
            ttk.Label(frame, text="X min / max").grid(row=3, column=0, sticky="w", padx=(0, 8), pady=3)
            limits_frame = ttk.Frame(frame)
            limits_frame.grid(row=3, column=1, sticky="ew", pady=3)
            ttk.Entry(limits_frame, textvariable=x_min_var, width=10).pack(side="left")
            ttk.Entry(limits_frame, textvariable=x_max_var, width=10).pack(side="left", padx=(6, 0))
            ttk.Label(frame, text="Y min / max").grid(row=4, column=0, sticky="w", padx=(0, 8), pady=3)
            y_limits_frame = ttk.Frame(frame)
            y_limits_frame.grid(row=4, column=1, sticky="ew", pady=3)
            ttk.Entry(y_limits_frame, textvariable=y_min_var, width=10).pack(side="left")
            ttk.Entry(y_limits_frame, textvariable=y_max_var, width=10).pack(side="left", padx=(6, 0))
            ttk.Label(frame, text="Signal colors").grid(row=5, column=0, sticky="w", padx=(0, 8), pady=3)
            ttk.Entry(frame, textvariable=y_colors_var, width=42).grid(row=5, column=1, sticky="ew", pady=3)
            ttk.Label(frame, text="Custom Y equation").grid(row=6, column=0, sticky="w", padx=(0, 8), pady=3)
            ttk.Entry(frame, textvariable=custom_y_var, width=42).grid(row=6, column=1, sticky="ew", pady=3)
            ttk.Label(frame, text="Custom label / color").grid(row=7, column=0, sticky="w", padx=(0, 8), pady=3)
            custom_frame = ttk.Frame(frame)
            custom_frame.grid(row=7, column=1, sticky="ew", pady=3)
            ttk.Entry(custom_frame, textvariable=custom_label_var, width=24).pack(side="left", fill="x", expand=True)
            ttk.Entry(custom_frame, textvariable=custom_color_var, width=12).pack(side="left", padx=(6, 0))
            ttk.Label(
                frame,
                text="Equation variables: E_app, E_edl, I, j, R_u, Segment, t; NumPy as np. Example: I * 1000",
                foreground="#555",
                wraplength=460,
            ).grid(row=8, column=1, sticky="w", pady=(0, 3))

            self.plot_axis_rows.append(
                {
                    "frame": frame,
                    "x_var": x_var,
                    "x_combo": x_combo,
                    "y_label_var": y_label_var,
                    "y_listbox": y_listbox,
                    "x_min_var": x_min_var,
                    "x_max_var": x_max_var,
                    "y_min_var": y_min_var,
                    "y_max_var": y_max_var,
                    "y_colors_var": y_colors_var,
                    "custom_y_var": custom_y_var,
                    "custom_label_var": custom_label_var,
                    "custom_color_var": custom_color_var,
                }
            )
            self._sync_axis_label(axis_idx)
        self._refresh_plot_axis_rows()

    def _refresh_plot_axis_rows(self) -> None:
        active_count = self._plot_axis_count()
        for axis_idx, row in enumerate(self.plot_axis_rows):
            frame = row["frame"]
            if not isinstance(frame, ttk.LabelFrame):
                continue
            if axis_idx < active_count:
                frame.grid()
            else:
                frame.grid_remove()

    def _plot_axis_count(self) -> int:
        try:
            count = int(self.plot_axis_count_var.get())
        except ValueError:
            count = 1
        return max(1, min(MAX_PLOT_AXES, count))

    def _update_plot_column_options(self) -> None:
        columns = self._plot_column_options()
        default_x = self._default_x_column(columns)
        for axis_idx, row in enumerate(self.plot_axis_rows):
            x_var = row["x_var"]
            x_combo = row["x_combo"]
            y_listbox = row["y_listbox"]
            if not isinstance(x_var, tk.StringVar) or not isinstance(x_combo, ttk.Combobox):
                continue
            if not isinstance(y_listbox, tk.Listbox):
                continue

            selected_y = set(self._selected_listbox_values(y_listbox))
            x_combo.configure(values=columns)
            if x_var.get() not in columns:
                x_var.set(default_x)

            y_listbox.delete(0, "end")
            for column in columns:
                y_listbox.insert("end", column)
            for idx, column in enumerate(columns):
                if column in selected_y:
                    y_listbox.selection_set(idx)
            if not y_listbox.curselection():
                for fallback in self._default_y_columns_for_axis(axis_idx):
                    if fallback in columns:
                        y_listbox.selection_set(columns.index(fallback))
            self._sync_axis_label(axis_idx)

    def _default_y_columns_for_axis(self, axis_idx: int) -> tuple[str, ...]:
        defaults = (
            ("E_app (V)", "E_edl (V)"),
            ("Current (A)",),
            ("R_u (Ω)",),
            ("Current Density (A/cm2)",),
        )
        return defaults[axis_idx] if axis_idx < len(defaults) else ()

    def _selected_listbox_values(self, listbox: tk.Listbox) -> list[str]:
        return [listbox.get(idx) for idx in listbox.curselection()]

    def _default_plot_label(self, column: str) -> str:
        labels = {
            "E_app (V)": "E_app / V vs RHE",
            "E_edl (V)": "E_edl / V vs RHE",
            "E_edl manual R_u (V)": "E_edl / V vs RHE",
            "Current (A)": "I / mA",
            "Current Density (A/cm2)": "j / mA cm^-2",
            "R_u (Ω)": "R_u / Ω",
            "Elapsed Time (s)": "t / s",
            "Time (min)": "t / min",
            "Time (h)": "t / h",
            "Segment": "Segment",
        }
        return labels.get(column, column)

    def _sync_axis_label(self, axis_idx: int) -> None:
        if axis_idx >= len(self.plot_axis_rows):
            return
        row = self.plot_axis_rows[axis_idx]
        y_label_var = row["y_label_var"]
        y_listbox = row["y_listbox"]
        if not isinstance(y_label_var, tk.StringVar) or not isinstance(y_listbox, tk.Listbox):
            return
        selected = self._selected_listbox_values(y_listbox)
        if len(selected) == 1:
            y_label_var.set(self._default_plot_label(selected[0]))
        elif selected:
            y_label_var.set("Multiple y axes")
        else:
            y_label_var.set("")

    def _build_tafel_tab(self, parent) -> None:
        settings = self._section(parent, "Tafel Fit", 0)
        ttk.Label(settings, text="Correction method").grid(row=0, column=0, sticky="w", padx=(0, 8), pady=3)
        self.tafel_method_combo = ttk.Combobox(
            settings,
            textvariable=self.tafel_method_var,
            values=tuple(POTENTIAL_METHOD_COLUMNS),
            state="readonly",
            width=32,
        )
        self.tafel_method_combo.grid(row=0, column=1, sticky="w", pady=3)
        ttk.Checkbutton(settings, text="Use current density (log10 |j|)", variable=self.tafel_current_density_var).grid(
            row=1, column=1, sticky="w", pady=3
        )
        self._entry(settings, 2, "Min potential / V", self.tafel_min_potential_var)
        self._entry(settings, 3, "Max potential / V", self.tafel_max_potential_var)
        self._entry(settings, 4, "Min |I| or |j|", self.tafel_min_current_var)
        self._entry(settings, 5, "Max |I| or |j|", self.tafel_max_current_var)
        ttk.Button(settings, text="Calculate Tafel Slope", command=self.calculate_tafel).grid(
            row=6, column=1, sticky="w", pady=(8, 0)
        )

        self.tafel_result_var = tk.StringVar(value="Tafel result will appear here.")
        ttk.Label(settings, textvariable=self.tafel_result_var, wraplength=800, justify="left").grid(
            row=7, column=0, columnspan=3, sticky="w", pady=(8, 0)
        )

    def _build_preview_tab(self, parent) -> None:
        paned = ttk.PanedWindow(parent, orient="horizontal")
        paned.pack(fill="both", expand=True)

        plot_controls = ScrolledFrame(paned)
        paned.add(plot_controls, weight=1)
        self._build_plot_tab(plot_controls.inner)

        output_panel = ttk.Frame(paned)
        paned.add(output_panel, weight=3)

        output_controls = ttk.Frame(output_panel, padding=(0, 0, 0, 8))
        output_controls.pack(fill="x")
        ttk.Button(output_controls, text="Export PNG", command=lambda: self.save_figure_as("png")).pack(side="left")
        ttk.Button(output_controls, text="Export PDF", command=lambda: self.save_figure_as("pdf")).pack(side="left", padx=(8, 0))
        ttk.Button(output_controls, text="Export As...", command=self.save_current_figure).pack(side="left", padx=(8, 0))

        self.figure_frame = ttk.Frame(output_panel)
        self.figure_frame.pack(fill="both", expand=True)
        self.figure_canvas: FigureCanvasTkAgg | None = None
        self.toolbar: NavigationToolbar2Tk | None = None
        ttk.Label(self.figure_frame, text="Plots will appear here after processing.").pack(expand=True)

    def _build_about_tab(self, parent) -> None:
        ttk.Label(parent, text="Time-/Potential-Resolved iR Correction", font=("TkDefaultFont", 16, "bold")).pack(
            anchor="w", pady=(0, 8)
        )
        ttk.Label(parent, text=f"Author: {AUTHOR_TEXT}", font=("TkDefaultFont", 11, "bold")).pack(
            anchor="w", pady=(0, 8)
        )
        about_text = (
            "This GUI is intended as open-access supporting information for a research publication.\n\n"
            f"{LICENSE_TEXT}\n\n"
            "If this software supports published results, cite the associated paper and retain the "
            "author, copyright, and license notice when sharing the software."
        )
        ttk.Label(parent, text=about_text, wraplength=920, justify="left").pack(anchor="w", fill="x")

    def browse_input(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose tr-EIA or staircase EIS file",
            filetypes=[("EIS tables", "*.txt *.csv")],
        )
        if path:
            self.input_var.set(path)

    def browse_output(self) -> None:
        path = filedialog.askdirectory(title="Choose output folder")
        if path:
            self.output_var.set(path)

    def settings_from_ui(self) -> IRCorrectionSettings:
        points = int(self.hf_points_var.get())
        if points < 1:
            raise ValueError("Highest-frequency points must be at least 1.")
        return IRCorrectionSettings(
            potential_offset_v=float(self.potential_offset_var.get()),
            time_unit=self.time_unit_var.get(),
            start_time_at_zero=bool(self.start_zero_var.get()),
            filter_positive_frequency=bool(self.filter_positive_frequency_var.get()),
            filter_nonpositive_z_imag=bool(self.filter_nonpositive_z_imag_var.get()),
            high_frequency_mode=self.hf_mode_var.get(),
            high_frequency_points=points,
            high_frequency_min_frequency_hz=parse_optional_float(self.hf_min_frequency_var.get()),
            manual_ru_ohm=parse_optional_float(self.manual_ru_var.get()),
            electrode_area_cm2=parse_optional_float(self.area_var.get()),
        )

    def process_data(self) -> None:
        if self.worker_thread and self.worker_thread.is_alive():
            messagebox.showinfo("Processing", "Processing is already running.")
            return
        input_path = self.input_var.get().strip()
        if not input_path:
            messagebox.showerror("Missing input", "Choose an input file first.")
            return
        try:
            ensure_supported_input_path(input_path)
        except (ValueError, FileNotFoundError) as exc:
            supported = ", ".join(sorted(SUPPORTED_INPUT_SUFFIXES))
            messagebox.showerror("Invalid input file", f"{exc}\n\nSupported formats: {supported}")
            return
        try:
            settings = self.settings_from_ui()
        except Exception as exc:
            messagebox.showerror("Invalid settings", str(exc))
            return

        self.status_var.set("Processing...")
        self.worker_thread = threading.Thread(target=self._process_worker, args=(input_path, settings), daemon=True)
        self.worker_thread.start()

    def _process_worker(self, input_path: str, settings: IRCorrectionSettings) -> None:
        try:
            processed = process_ir_correction(input_path, settings)
        except Exception as exc:
            details = traceback.format_exc()
            message = f"{exc}\n\n{details}"
            self.after(0, lambda message=message: self._show_error("Processing failed", message))
            return
        self.after(0, lambda: self._set_processed(processed))

    def _set_processed(self, processed: pd.DataFrame) -> None:
        self.processed = processed
        self.status_var.set("Processed")
        methods = available_potential_methods(processed)
        self.tafel_method_combo.configure(values=tuple(methods))
        if self.tafel_method_var.get() not in methods and methods:
            self.tafel_method_var.set(methods[0])
        self._update_plot_column_options()
        ru_min = processed["R_u (Ω)"].min()
        ru_max = processed["R_u (Ω)"].max()
        ru_source = processed["ru_source"].mode().iloc[0] if "ru_source" in processed else "intercept"
        fit_r2 = ""
        if "ru_fit_r_squared" in processed:
            median_r2 = pd.to_numeric(processed["ru_fit_r_squared"], errors="coerce").median()
            if pd.notna(median_r2):
                fit_r2 = f" Median intercept-fit R^2: {median_r2:.4f}."
        time_note = ""
        if "Elapsed Time Source" in processed and (processed["Elapsed Time Source"] == "segment_index").all():
            time_note = " No elapsed time column was found; plots use segment index as the time axis."
        self.summary_var.set(
            f"Processed {len(processed)} EIS segment(s). "
            f"R_u range: {ru_min:.6g} to {ru_max:.6g} Ω. "
            f"R_u source: {ru_source}.{fit_r2} "
            "Automatic correction uses 100% iR compensation (E - I x R_u)."
            f"{time_note}"
        )
        self._update_table_preview()
        self.notebook.select(self.preview_tab)
        self.plot_signals()

    def _update_table_preview(self) -> None:
        if self.processed is None:
            return
        preview = self.processed.head(20).to_string(index=False, max_cols=10)
        self.table_preview.configure(state="normal")
        self.table_preview.delete("1.0", "end")
        self.table_preview.insert("1.0", preview)
        self.table_preview.configure(state="disabled")

    def plot_signals(self) -> None:
        if self.processed is None:
            messagebox.showinfo("No data", "Process data before plotting.")
            return
        try:
            plot_data = self._processed_with_custom_y()
            axis_specs = self._plot_axis_specs_from_ui(plot_data)
            if not axis_specs:
                messagebox.showerror("No axes", "Choose at least one X column, Y column, or custom Y equation.")
                return
            fig = plot_processed_signals(
                plot_data,
                overlay=bool(self.overlay_var.get()),
                axis_specs=axis_specs,
                show_ru_error_bars=bool(self.show_ru_error_bars_var.get()),
                figure_size=self._plot_figure_size(len(axis_specs)),
                marker_style=self._plot_marker_style(),
                marker_size=self._plot_marker_size(),
            )
        except Exception as exc:
            messagebox.showerror("Plot failed", str(exc))
            return
        self._show_figure(fig)
        self.status_var.set("Plot updated")

    def _plot_axis_specs_from_ui(self, plot_data: pd.DataFrame) -> list[PlotAxisSpec]:
        if plot_data is None:
            return []
        columns = set(plot_data.columns)
        specs: list[PlotAxisSpec] = []
        for axis_idx, row in enumerate(self.plot_axis_rows[: self._plot_axis_count()]):
            x_var = row["x_var"]
            y_label_var = row["y_label_var"]
            y_listbox = row["y_listbox"]
            if not isinstance(x_var, tk.StringVar) or not isinstance(y_label_var, tk.StringVar):
                continue
            if not isinstance(y_listbox, tk.Listbox):
                continue
            x_column = x_var.get()
            y_columns = [column for column in self._selected_listbox_values(y_listbox) if column in columns]
            custom_column = self._custom_y_column_name(axis_idx)
            if custom_column in columns:
                y_columns.append(custom_column)
            if x_column not in columns or not y_columns:
                continue
            y_label = y_label_var.get().strip() or None
            y_labels = [self._default_plot_label(column) for column in y_columns]
            if len(y_columns) == 1 and y_label:
                y_labels[0] = y_label
            custom_label_var = row.get("custom_label_var")
            if custom_column in y_columns and isinstance(custom_label_var, tk.StringVar) and custom_label_var.get().strip():
                y_labels[y_columns.index(custom_column)] = custom_label_var.get().strip()
            y_colors = self._parse_color_list(row.get("y_colors_var"))
            custom_color_var = row.get("custom_color_var")
            if custom_column in y_columns and isinstance(custom_color_var, tk.StringVar) and custom_color_var.get().strip():
                while len(y_colors) < len(y_columns):
                    y_colors.append(None)
                y_colors[y_columns.index(custom_column)] = custom_color_var.get().strip()
            x_limits = self._limits_from_vars(row.get("x_min_var"), row.get("x_max_var"))
            y_limits = [self._limits_from_vars(row.get("y_min_var"), row.get("y_max_var")) for _ in y_columns]
            if self.overlay_var.get():
                specs.append(
                    PlotAxisSpec(
                        x_column=x_column,
                        y_columns=y_columns,
                        y_label=y_label,
                        y_labels=y_labels,
                        y_colors=y_colors,
                        x_limits=x_limits,
                        y_limits=y_limits,
                    )
                )
            else:
                for y_idx, y_column in enumerate(y_columns):
                    specs.append(
                        PlotAxisSpec(
                            x_column=x_column,
                            y_columns=[y_column],
                            y_label=y_labels[y_idx],
                            y_labels=[y_labels[y_idx]],
                            y_colors=[y_colors[y_idx] if y_idx < len(y_colors) else None],
                            x_limits=x_limits,
                            y_limits=[y_limits[y_idx]],
                        )
                    )
        return specs

    def _processed_with_custom_y(self) -> pd.DataFrame:
        if self.processed is None:
            return pd.DataFrame()
        plot_data = self.processed.copy()
        for axis_idx, row in enumerate(self.plot_axis_rows[: self._plot_axis_count()]):
            custom_y_var = row.get("custom_y_var")
            if not isinstance(custom_y_var, tk.StringVar):
                continue
            expression = custom_y_var.get().strip()
            if not expression:
                continue
            plot_data[self._custom_y_column_name(axis_idx)] = self._evaluate_custom_y(plot_data, expression)
        return plot_data

    def _custom_y_column_name(self, axis_idx: int) -> str:
        return f"Custom Y {axis_idx + 1}"

    def _evaluate_custom_y(self, data: pd.DataFrame, expression: str) -> pd.Series:
        variables = self._equation_variables(data)
        try:
            result = pd.eval(expression, local_dict=variables, engine="python")
        except Exception as exc:
            raise ValueError(f"Custom Y equation failed: {expression}\n{exc}") from exc
        if not isinstance(result, pd.Series):
            result = pd.Series(result, index=data.index)
        return pd.to_numeric(result, errors="coerce")

    def _equation_variables(self, data: pd.DataFrame) -> dict[str, object]:
        variables: dict[str, object] = {"np": np}
        aliases = {
            "E_app": "E_app (V)",
            "E_edl": "E_edl (V)",
            "E_edl_manual": "E_edl manual R_u (V)",
            "I": "Current (A)",
            "j": "Current Density (A/cm2)",
            "R_u": "R_u (Ω)",
            "Segment": "Segment",
        }
        time_columns = [column for column in data.columns if str(column).startswith("Time (")]
        if time_columns:
            aliases["t"] = time_columns[0]
        elif "Elapsed Time (s)" in data.columns:
            aliases["t"] = "Elapsed Time (s)"
        for name, column in aliases.items():
            if column in data.columns:
                variables[name] = pd.to_numeric(data[column], errors="coerce")
        return variables

    def _parse_color_list(self, var) -> list[str | None]:
        if not isinstance(var, tk.StringVar):
            return []
        return [color.strip() or None for color in var.get().split(",") if color.strip()]

    def _limits_from_vars(self, min_var, max_var) -> tuple[float | None, float | None] | None:
        min_value = parse_optional_float(min_var.get()) if isinstance(min_var, tk.StringVar) else None
        max_value = parse_optional_float(max_var.get()) if isinstance(max_var, tk.StringVar) else None
        if min_value is None and max_value is None:
            return None
        return (min_value, max_value)

    def _plot_figure_size(self, axis_count: int) -> tuple[float, float] | None:
        width = parse_optional_float(self.figure_width_var.get())
        height = parse_optional_float(self.figure_height_var.get())
        if width is None and height is None:
            return None
        if width is None:
            width = 8.5
        if width <= 0:
            raise ValueError("Figure width must be positive.")
        if height is None:
            height = max(3.4, 3.0 * axis_count)
        if height <= 0:
            raise ValueError("Figure height must be positive.")
        return (width, height)

    def _plot_marker_style(self) -> str:
        marker = self.marker_style_var.get().strip()
        return "None" if marker == "None" else marker or "o"

    def _plot_marker_size(self) -> float:
        marker_size = parse_optional_float(self.marker_size_var.get())
        if marker_size is None:
            return 3.0
        if marker_size < 0:
            raise ValueError("Marker size must be zero or positive.")
        return marker_size

    def calculate_tafel(self) -> None:
        if self.processed is None:
            messagebox.showinfo("No data", "Process data before calculating a Tafel slope.")
            return
        try:
            fit = calculate_tafel_fit(
                self.processed,
                self.tafel_method_var.get(),
                use_current_density=bool(self.tafel_current_density_var.get()),
                min_potential_v=parse_optional_float(self.tafel_min_potential_var.get()),
                max_potential_v=parse_optional_float(self.tafel_max_potential_var.get()),
                min_abs_current=parse_optional_float(self.tafel_min_current_var.get()),
                max_abs_current=parse_optional_float(self.tafel_max_current_var.get()),
            )
            fig = plot_tafel(self.processed, fit, use_current_density=bool(self.tafel_current_density_var.get()))
        except Exception as exc:
            messagebox.showerror("Tafel fit failed", str(exc))
            return
        self.tafel_result_var.set(
            f"{fit.method}: slope = {fit.slope_mv_dec:.3f} mV/dec, "
            f"intercept = {fit.intercept_v:.6g} V, R^2 = {fit.r_squared:.5f}, "
            f"n = {fit.point_count} point(s)."
        )
        self._show_figure(fig)
        self.notebook.select(self.preview_tab)

    def _show_figure(self, fig) -> None:
        for child in self.figure_frame.winfo_children():
            child.destroy()
        if self.current_figure is not None:
            with contextlib.suppress(Exception):
                plt.close(self.current_figure)
        self.current_figure = fig
        self.figure_canvas = FigureCanvasTkAgg(fig, master=self.figure_frame)
        self.figure_canvas.draw()
        self.figure_canvas.get_tk_widget().pack(fill="both", expand=True)
        self.toolbar = NavigationToolbar2Tk(self.figure_canvas, self.figure_frame)
        self.toolbar.update()
        self.toolbar.pack(fill="x")

    def export_data(self) -> None:
        if self.processed is None:
            messagebox.showinfo("No data", "Process data before exporting.")
            return
        output_dir = Path(self.output_var.get()).expanduser()
        default_path = output_dir / self._prefixed_filename("ir_corrected_processed_data.csv")
        path = filedialog.asksaveasfilename(
            title="Export processed data",
            initialdir=str(output_dir),
            initialfile=default_path.name,
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv"), ("Tab-delimited text", "*.txt")],
        )
        if not path:
            return
        try:
            saved = export_processed_data(self.processed, path)
        except Exception as exc:
            messagebox.showerror("Export failed", str(exc))
            return
        self.status_var.set(f"Exported {saved.name}")
        messagebox.showinfo("Export complete", f"Saved processed data to:\n{saved}")

    def save_current_figure(self) -> None:
        if self.current_figure is None:
            messagebox.showinfo("No figure", "Create a plot before saving a figure.")
            return
        output_dir = Path(self.output_var.get()).expanduser()
        output_dir.mkdir(parents=True, exist_ok=True)
        path = filedialog.asksaveasfilename(
            title="Save current figure",
            initialdir=str(output_dir),
            initialfile=self._prefixed_filename("ir_correction_plot.png"),
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")],
        )
        if not path:
            return
        try:
            self.current_figure.savefig(path, dpi=EXPORT_DPI, bbox_inches="tight")
        except Exception as exc:
            messagebox.showerror("Save failed", str(exc))
            return
        self.status_var.set(f"Saved {Path(path).name}")

    def save_figure_as(self, file_format: str) -> None:
        if self.current_figure is None:
            messagebox.showinfo("No figure", "Create a plot before exporting a figure.")
            return
        file_format = file_format.lower().strip(".")
        if file_format not in {"png", "pdf"}:
            messagebox.showerror("Unsupported format", "Choose PNG or PDF.")
            return
        output_dir = Path(self.output_var.get()).expanduser()
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / self._prefixed_filename(f"ir_correction_plot.{file_format}")
        try:
            save_kwargs = {"bbox_inches": "tight"}
            if file_format == "png":
                save_kwargs["dpi"] = EXPORT_DPI
            self.current_figure.savefig(path, **save_kwargs)
        except Exception as exc:
            messagebox.showerror("Export failed", str(exc))
            return
        self.status_var.set(f"Exported {path.name}")
        messagebox.showinfo("Export complete", f"Saved figure to:\n{path}")

    def _export_prefix(self) -> str:
        input_path = self.input_var.get().strip()
        if not input_path:
            return "ir_correction"
        stem = Path(input_path).stem.strip()
        safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
        return safe_stem or "ir_correction"

    def _prefixed_filename(self, filename: str) -> str:
        return f"{self._export_prefix()}_{filename}"

    def open_output_folder(self) -> None:
        output_dir = Path(self.output_var.get()).expanduser()
        output_dir.mkdir(parents=True, exist_ok=True)
        if sys.platform == "darwin":
            subprocess.run(["open", str(output_dir)], check=False)
        elif sys.platform.startswith("win"):
            subprocess.run(["explorer", str(output_dir)], check=False)
        else:
            subprocess.run(["xdg-open", str(output_dir)], check=False)

    def _show_error(self, title: str, message: str) -> None:
        self.status_var.set("Error")
        messagebox.showerror(title, message)


def main() -> None:
    app = IRCorrectionApp()
    app.mainloop()


if __name__ == "__main__":
    main()
