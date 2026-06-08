"""Standalone time-/potential-resolved iR-correction utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import os
import re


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

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TICK_LABEL_SIZE = 6.0
AXIS_LABEL_SIZE = 6.5
FRAME_LINEWIDTH = 0.3
DISPLAY_DPI = 100
EXPORT_DPI = 600
PLOT_FONT_FAMILY = ["Arial", "Helvetica", "Verdana", "DejaVu Sans"]
PLOT_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": PLOT_FONT_FAMILY,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "figure.dpi": DISPLAY_DPI,
    "savefig.dpi": EXPORT_DPI,
    "axes.grid": False,
    "axes.grid.axis": "y",
    "axes.labelsize": AXIS_LABEL_SIZE,
    "legend.fontsize": AXIS_LABEL_SIZE,
    "axes.titlesize": AXIS_LABEL_SIZE,
    "xtick.top": False,
    "ytick.right": False,
    "xtick.labelsize": TICK_LABEL_SIZE,
    "ytick.labelsize": TICK_LABEL_SIZE,
    "xtick.color": "k",
    "ytick.color": "k",
    "lines.linewidth": 0.5,
    "lines.markersize": 3,
    "lines.markeredgewidth": 0.25,
    "lines.markeredgecolor": "k",
    "axes.linewidth": FRAME_LINEWIDTH,
    "xtick.major.width": FRAME_LINEWIDTH,
    "ytick.major.width": FRAME_LINEWIDTH,
    "xtick.minor.width": FRAME_LINEWIDTH,
    "ytick.minor.width": FRAME_LINEWIDTH,
    "scatter.edgecolors": "k",
    "axes.edgecolor": "black",
    "axes.labelcolor": "black",
    "axes.unicode_minus": True,
    "axes.spines.left": True,
    "axes.spines.bottom": True,
    "axes.spines.right": True,
    "axes.spines.top": True,
    "legend.frameon": False,
}

TIME_UNIT_FACTORS = {
    "seconds": (1.0, "s"),
    "minutes": (60.0, "min"),
    "hours": (3600.0, "h"),
}

INPUT_COLUMN_ALIASES = {
    "Frequency(Hz)": ("Frequency(Hz)", "Frequency (Hz)", "frequency", "freq", "f"),
    "Z Real": ("Z Real", "Zre", "Z Re", "Re(Z)", "real z", "z real", "z'", "real"),
    "Z Imag": ("Z Imag", "Zim", "Z Im", "Im(Z)", "imag z", "z imag", "z''", "imag"),
    "E(V)": ("E(V)", "E (V)", "Potential (V)", "potential", "Voltage (V)", "voltage", "e"),
    "I(A)": ("I(A)", "I (A)", "Current (A)", "current", "i"),
    "Elapsed Time(s)": ("Elapsed Time(s)", "Elapsed Time (s)", "Time (s)", "time", "elapsed time"),
    "Segment #": ("Segment #", "Segment", "segment number", "segment index", "cycle"),
}

POTENTIAL_METHOD_COLUMNS = {
    "E_app (applied potential)": "E_app (V)",
    "E_edl (100% iR-corrected, R_u)": "E_edl (V)",
    "E_edl manual R_u": "E_edl manual R_u (V)",
}


@dataclass
class IRCorrectionSettings:
    potential_offset_v: float = 0.0
    time_unit: str = "minutes"
    start_time_at_zero: bool = True
    filter_positive_frequency: bool = True
    filter_nonpositive_z_imag: bool = False
    high_frequency_mode: str = "intercept"
    high_frequency_points: int = 3
    high_frequency_min_frequency_hz: float | None = None
    manual_ru_ohm: float | None = None
    electrode_area_cm2: float | None = None


@dataclass
class TafelFitResult:
    method: str
    potential_column: str
    slope_mv_dec: float
    intercept_v: float
    r_squared: float
    point_count: int
    tafel_table: pd.DataFrame


@dataclass
class PlotAxisSpec:
    x_column: str
    y_columns: list[str]
    y_label: str | None = None
    title: str | None = None
    y_labels: list[str | None] | None = None
    y_colors: list[str | None] | None = None
    x_limits: tuple[float | None, float | None] | None = None
    y_limits: list[tuple[float | None, float | None] | None] | None = None


def normalize_column_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def input_column_keys(name: str) -> set[str]:
    text = str(name).strip()
    keys = {normalize_column_key(text)}
    without_units = re.sub(r"\([^)]*\)", "", text).strip()
    if without_units:
        keys.add(normalize_column_key(without_units))
    return {key for key in keys if key}


def find_input_column(columns, aliases: tuple[str, ...]) -> str | None:
    lookup: dict[str, str] = {}
    for column in columns:
        for key in input_column_keys(column):
            lookup.setdefault(key, column)
    for alias in aliases:
        for key in input_column_keys(alias):
            column = lookup.get(key)
            if column is not None:
                return column
    return None


def read_text_table(path: Path) -> pd.DataFrame:
    """Read delimited or whitespace-separated electrochemical ASCII data."""
    with path.open("r", errors="replace") as handle:
        lines = handle.readlines()

    header_index = 0
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        tokens = re.split(r"\t|,|;|\s{2,}", stripped)
        if any(re.search(r"[A-Za-z]", token) for token in tokens):
            header_index = idx
            break

    sample = lines[header_index] if lines else ""
    if "\t" in sample:
        sep: str | None = "\t"
    elif "," in sample:
        sep = ","
    elif ";" in sample:
        sep = ";"
    else:
        sep = None

    if sep is None:
        return pd.read_csv(path, sep=r"\s+", engine="python", skiprows=header_index)
    return pd.read_csv(path, sep=sep, skiprows=header_index)


def read_versa_ascii(path: Path) -> pd.DataFrame:
    """Use versaparse when available for VersaStudio ASCII exports."""
    try:
        import versaparse
    except ModuleNotFoundError as exc:
        raise ValueError(
            "This file does not look like a simple delimited table, and versaparse is not installed. "
            "Install versaparse or export the data as .txt/.csv with frequency, Zre, Zim, potential, current, and optionally time/segment columns."
        ) from exc

    experiment = versaparse.VersaData(str(path))
    experiment.get_segments_list()
    return experiment.filter_data({"Frequency(Hz)": lambda x: x > 0})


def maybe_add_impedance_components(table: pd.DataFrame) -> pd.DataFrame:
    if "Z Real" in table.columns and "Z Imag" in table.columns:
        return table
    magnitude_col = find_input_column(table.columns, ("z", "|z|", "Z", "Z Magnitude", "impedance magnitude"))
    phase_col = find_input_column(table.columns, ("phase", "Phase", "phase (deg)", "Phase (deg)", "Phase of Z"))
    if magnitude_col is None or phase_col is None:
        return table
    magnitude = pd.to_numeric(table[magnitude_col], errors="coerce")
    phase_rad = np.deg2rad(pd.to_numeric(table[phase_col], errors="coerce"))
    table = table.copy()
    table["Z Real"] = magnitude * np.cos(phase_rad)
    table["Z Imag"] = magnitude * np.sin(phase_rad)
    return table


def normalize_input_table(raw_table: pd.DataFrame) -> pd.DataFrame:
    table = raw_table.copy()
    table.columns = [str(column).strip() for column in table.columns]
    rename_map = {}
    for target, aliases in INPUT_COLUMN_ALIASES.items():
        if target in table.columns:
            continue
        source = find_input_column(table.columns, aliases)
        if source is not None:
            rename_map[source] = target
    if rename_map:
        table = table.rename(columns=rename_map)
    table = maybe_add_impedance_components(table)

    required = ["Frequency(Hz)", "Z Real", "Z Imag", "E(V)", "I(A)"]
    missing = [column for column in required if column not in table.columns]
    if missing:
        raise ValueError(
            "Input file is missing required column(s): "
            + ", ".join(missing)
            + ". Expected columns like frequency, Zre, Zim, potential, current, and optionally elapsed time/segment."
        )

    optional_numeric = [column for column in ("Elapsed Time(s)", "Segment #", "Segment") if column in table.columns]
    for column in required + optional_numeric:
        table[column] = pd.to_numeric(table[column], errors="coerce")
    table = table.dropna(subset=required).copy()
    if table.empty:
        raise ValueError("No usable numeric EIS rows remained after reading the input file.")

    if "Segment #" not in table.columns:
        table["Segment #"] = infer_segments(table)
    if "Elapsed Time(s)" not in table.columns:
        table["Elapsed Time(s)"] = table.groupby("Segment #", sort=False).ngroup().astype(float)
        table["Elapsed Time Source"] = "segment_index"
    else:
        table = table.dropna(subset=["Elapsed Time(s)"]).copy()
        if table.empty:
            raise ValueError("No usable numeric rows remained after reading elapsed time values.")
        table["Elapsed Time Source"] = "input"
    return table


def infer_segments(table: pd.DataFrame) -> pd.Series:
    frequencies = pd.to_numeric(table["Frequency(Hz)"], errors="coerce").to_numpy(dtype=float)
    if frequencies.size == 0:
        return pd.Series(dtype=int)
    segment_ids = np.zeros(frequencies.size, dtype=int)
    current_segment = 0
    for idx in range(1, frequencies.size):
        previous = frequencies[idx - 1]
        current = frequencies[idx]
        if np.isfinite(previous) and np.isfinite(current) and current > previous:
            current_segment += 1
        segment_ids[idx] = current_segment
    return pd.Series(segment_ids, index=table.index)


def read_input_data_table(input_path: str | Path) -> pd.DataFrame:
    path = Path(input_path)
    try:
        return normalize_input_table(read_text_table(path))
    except Exception as text_error:
        try:
            return normalize_input_table(read_versa_ascii(path))
        except Exception as versa_error:
            raise ValueError(f"Could not read input file as table or Versa ASCII.\nTable error: {text_error}\nVersa error: {versa_error}") from versa_error


def load_eis_table(input_path: str | Path, settings: IRCorrectionSettings) -> pd.DataFrame:
    table = read_input_data_table(input_path)
    if settings.filter_positive_frequency:
        table = table[table["Frequency(Hz)"] > 0].copy()
    if settings.filter_nonpositive_z_imag:
        table = table[table["Z Imag"] <= 0].copy()
    if table.empty:
        raise ValueError("No usable rows remained after input filtering.")

    table["E(V)"] = pd.to_numeric(table["E(V)"], errors="coerce") + float(settings.potential_offset_v)
    table["I(A)"] = pd.to_numeric(table["I(A)"], errors="coerce")
    table["Segment"] = table.groupby("Segment #", sort=False).ngroup()
    return table


def calculate_ir_corrected_potential(potential_values, current_values, resistance_values) -> np.ndarray:
    potential = pd.to_numeric(pd.Series(potential_values), errors="coerce").to_numpy(dtype=float)
    current = pd.to_numeric(pd.Series(current_values), errors="coerce").to_numpy(dtype=float)
    resistance = pd.to_numeric(pd.Series(resistance_values), errors="coerce").to_numpy(dtype=float)
    return potential - current * resistance


def select_high_frequency_points(
    frequencies,
    z_real,
    z_imag,
    points: int,
    min_frequency_hz: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    frequencies = np.asarray(frequencies, dtype=float)
    z_real = np.asarray(z_real, dtype=float)
    z_imag = np.asarray(z_imag, dtype=float)
    finite = np.isfinite(frequencies) & (frequencies > 0) & np.isfinite(z_real) & np.isfinite(z_imag)
    if min_frequency_hz is not None:
        above_min = finite & (frequencies >= min_frequency_hz)
        if np.any(above_min):
            finite = above_min
    if not np.any(finite):
        raise ValueError("No finite positive-frequency impedance points are available.")
    order = np.argsort(frequencies[finite])[::-1][:points]
    return z_real[finite][order], z_imag[finite][order]


def estimate_high_frequency_ru(
    frequencies,
    z_real,
    z_imag,
    settings: IRCorrectionSettings,
) -> dict[str, Any]:
    mode = str(settings.high_frequency_mode).lower().strip()
    if mode not in {"intercept", "mean_real", "median_real"}:
        raise ValueError("High-frequency mode must be intercept, mean_real, or median_real.")
    points = int(settings.high_frequency_points)
    if points < 1:
        raise ValueError("High-frequency point count must be at least 1.")

    real_values, imag_values = select_high_frequency_points(
        frequencies,
        z_real,
        z_imag,
        points,
        settings.high_frequency_min_frequency_hz,
    )
    mean_real = float(np.mean(real_values))
    median_real = float(np.median(real_values))
    real_stderr = float(np.std(real_values, ddof=1) / np.sqrt(real_values.size)) if real_values.size > 1 else np.nan

    intercept = np.nan
    intercept_stderr = np.nan
    fit_slope = np.nan
    fit_r_squared = np.nan
    fit_rmse = np.nan
    if real_values.size >= 2 and np.ptp(imag_values) > np.finfo(float).eps:
        fit_slope, intercept_value = np.polyfit(imag_values, real_values, deg=1)
        intercept = float(intercept_value)
        fitted = fit_slope * imag_values + intercept
        residuals = real_values - fitted
        ss_res = float(np.sum(residuals**2))
        ss_tot = float(np.sum((real_values - np.mean(real_values)) ** 2))
        fit_r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
        fit_rmse = float(np.sqrt(ss_res / real_values.size))
        if real_values.size >= 3:
            sxx = float(np.sum((imag_values - np.mean(imag_values)) ** 2))
            if sxx > 0:
                residual_variance = ss_res / (real_values.size - 2)
                intercept_stderr = float(np.sqrt(residual_variance * (1.0 / real_values.size + np.mean(imag_values) ** 2 / sxx)))

    source = mode
    if mode == "mean_real":
        ru_value = mean_real
        stderr = real_stderr
    elif mode == "median_real":
        ru_value = median_real
        stderr = real_stderr
    elif np.isfinite(intercept):
        ru_value = intercept
        stderr = intercept_stderr if np.isfinite(intercept_stderr) else real_stderr
    else:
        ru_value = mean_real
        stderr = real_stderr
        source = "mean_real_fallback"

    return {
        "R_u (Ω)": float(ru_value),
        "R_u stderr (Ω)": stderr,
        "ru_points": int(real_values.size),
        "ru_fit_r_squared": fit_r_squared,
        "ru_fit_rmse": fit_rmse,
        "ru_source": source,
    }


def process_ir_correction(input_path: str | Path, settings: IRCorrectionSettings) -> pd.DataFrame:
    """Return one processed row per EIS segment with R_u and potentials."""
    table = load_eis_table(input_path, settings)
    rows: list[dict[str, Any]] = []

    for segment_id, segment in table.groupby("Segment", sort=False):
        freqs = pd.to_numeric(segment["Frequency(Hz)"], errors="coerce").to_numpy(dtype=float)
        z_real = pd.to_numeric(segment["Z Real"], errors="coerce").to_numpy(dtype=float)
        z_imag = pd.to_numeric(segment["Z Imag"], errors="coerce").to_numpy(dtype=float)
        hf = estimate_high_frequency_ru(freqs, z_real, z_imag, settings)
        potential = float(pd.to_numeric(segment["E(V)"], errors="coerce").mean())
        current = float(pd.to_numeric(segment["I(A)"], errors="coerce").mean())
        elapsed_time = float(pd.to_numeric(segment["Elapsed Time(s)"], errors="coerce").min())
        time_source = str(segment["Elapsed Time Source"].iloc[0]) if "Elapsed Time Source" in segment else "input"
        ru_hf = float(hf["R_u (Ω)"])

        row: dict[str, Any] = {
            "Segment": int(segment_id),
            "Elapsed Time (s)": elapsed_time,
            "Elapsed Time Source": time_source,
            "E_app (V)": potential,
            "Current (A)": current,
            "R_u (Ω)": ru_hf,
            "E_edl (V)": float(calculate_ir_corrected_potential([potential], [current], [ru_hf])[0]),
            **hf,
        }

        if settings.manual_ru_ohm is not None:
            row["R_u Manual (Ω)"] = float(settings.manual_ru_ohm)
            row["E_edl manual R_u (V)"] = float(
                calculate_ir_corrected_potential([potential], [current], [settings.manual_ru_ohm])[0]
            )

        if settings.electrode_area_cm2 and settings.electrode_area_cm2 > 0:
            row["Current Density (A/cm2)"] = current / settings.electrode_area_cm2
        rows.append(row)

    result = pd.DataFrame(rows)
    if result.empty:
        raise RuntimeError("No R_u results were generated.")

    if not (result["Elapsed Time Source"] == "segment_index").all():
        plot_time, label = time_axis(result["Elapsed Time (s)"], settings)
        result[f"Time ({label})"] = plot_time
        sort_column = "Elapsed Time (s)"
    else:
        result = result.drop(columns=["Elapsed Time (s)"])
        sort_column = "Segment"
    return result.sort_values(sort_column).reset_index(drop=True)


def time_axis(values: pd.Series, settings: IRCorrectionSettings) -> tuple[pd.Series, str]:
    divisor, label = TIME_UNIT_FACTORS.get(settings.time_unit, TIME_UNIT_FACTORS["minutes"])
    numeric = pd.to_numeric(values, errors="coerce")
    if settings.start_time_at_zero and numeric.notna().any():
        numeric = numeric - numeric.min()
    return numeric / divisor, label


def export_processed_data(processed: pd.DataFrame, output_path: str | Path) -> Path:
    path = Path(output_path)
    if path.suffix.lower() not in {".csv", ".txt", ".tsv"}:
        path = path.with_suffix(".csv")
    sep = "\t" if path.suffix.lower() in {".txt", ".tsv"} else ","
    path.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(path, index=False, sep=sep)
    return path


def available_potential_methods(processed: pd.DataFrame) -> list[str]:
    return [name for name, column in POTENTIAL_METHOD_COLUMNS.items() if column in processed.columns]


def calculate_tafel_fit(
    processed: pd.DataFrame,
    method: str,
    use_current_density: bool = False,
    min_potential_v: float | None = None,
    max_potential_v: float | None = None,
    min_abs_current: float | None = None,
    max_abs_current: float | None = None,
) -> TafelFitResult:
    """Fit E = a + b log10(|I|), returning b as mV/dec."""
    potential_column = POTENTIAL_METHOD_COLUMNS.get(method, method)
    if potential_column not in processed.columns:
        raise ValueError(f"Potential method {method!r} is not available.")

    abs_current_column = "Current Density (A/cm2)" if use_current_density else "Current (A)"
    log_column = "log10 |j|" if use_current_density else "log10 |I|"
    if abs_current_column not in processed.columns:
        raise ValueError("Current-density Tafel fitting requires a positive electrode area.")
    table = processed[[potential_column, abs_current_column]].copy()
    table["abs_current_for_filter"] = pd.to_numeric(table[abs_current_column], errors="coerce").abs()
    table[log_column] = np.log10(table["abs_current_for_filter"].replace(0, np.nan))
    table = table.replace([np.inf, -np.inf], np.nan).dropna(subset=[potential_column, log_column])

    if min_potential_v is not None:
        table = table[table[potential_column] >= min_potential_v]
    if max_potential_v is not None:
        table = table[table[potential_column] <= max_potential_v]
    if min_abs_current is not None:
        table = table[table["abs_current_for_filter"] >= min_abs_current]
    if max_abs_current is not None:
        table = table[table["abs_current_for_filter"] <= max_abs_current]

    if len(table) < 2:
        raise ValueError("Tafel fitting needs at least two finite points after filtering.")

    x = table[log_column].to_numpy(dtype=float)
    y = table[potential_column].to_numpy(dtype=float)
    slope_v_dec, intercept_v = np.polyfit(x, y, deg=1)
    fitted = slope_v_dec * x + intercept_v
    ss_res = float(np.sum((y - fitted) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    out = table.copy()
    out["Tafel Fit E (V)"] = fitted
    return TafelFitResult(
        method=method,
        potential_column=potential_column,
        slope_mv_dec=float(slope_v_dec * 1000.0),
        intercept_v=float(intercept_v),
        r_squared=float(r_squared),
        point_count=int(len(table)),
        tafel_table=out,
    )


def plot_processed_signals(
    processed: pd.DataFrame,
    x_mode: str | None = None,
    signals: list[str] | None = None,
    overlay: bool = True,
    title: str | None = None,
    axis_specs: list[PlotAxisSpec] | None = None,
    show_ru_error_bars: bool = True,
    figure_size: tuple[float, float] | None = None,
    marker_style: str = "o",
    marker_size: float = 3.0,
):
    specs = axis_specs or default_plot_axis_specs(processed, x_mode, signals or [], overlay)
    specs = [
        PlotAxisSpec(
            spec.x_column,
            [column for column in spec.y_columns if column in processed.columns],
            spec.y_label,
            spec.title,
            spec.y_labels,
            spec.y_colors,
            spec.x_limits,
            spec.y_limits,
        )
        for spec in specs
        if spec.x_column in processed.columns
    ]
    specs = [spec for spec in specs if spec.y_columns]
    if not specs:
        raise ValueError("Choose at least one valid X/Y axis combination to plot.")

    with plt.rc_context(PLOT_RC):
        figsize = figure_size or (8.5, max(3.4, 3.0 * len(specs)))
        fig, axes = plt.subplots(len(specs), 1, figsize=figsize, squeeze=False)
        axes = axes.ravel()
        has_multi_y = False
        color_cycle = plt.cm.tab10.colors
        for ax, spec in zip(axes, specs):
            plot_axis_spec(ax, processed, spec, show_ru_error_bars, marker_style, marker_size, color_cycle)
            has_multi_y = has_multi_y or len(spec.y_columns) > 1
        if title:
            fig.suptitle(title, fontsize=AXIS_LABEL_SIZE)
        if has_multi_y:
            fig.tight_layout(rect=(0, 0, 0.86, 1))
        else:
            fig.tight_layout()
    return fig


def plot_axis_spec(
    ax,
    processed: pd.DataFrame,
    spec: PlotAxisSpec,
    show_ru_error_bars: bool,
    marker_style: str,
    marker_size: float,
    color_cycle,
) -> None:
    plot_df = processed.dropna(subset=[spec.x_column]).sort_values(spec.x_column)
    _x_values, x_label = plot_values_and_label(plot_df, spec.x_column)
    axes_for_legend = []
    for signal_idx, y_column in enumerate(spec.y_columns):
        signal_df = plot_df.dropna(subset=[y_column])
        if signal_df.empty:
            continue
        signal_x, _x_label = plot_values_and_label(signal_df, spec.x_column)
        signal_y, y_label = plot_values_and_label(signal_df, y_column)
        target_ax = ax if signal_idx == 0 else create_right_axis(ax, signal_idx)
        color = axis_signal_value(spec.y_colors, signal_idx) or color_cycle[signal_idx % len(color_cycle)]
        display_label = axis_signal_value(spec.y_labels, signal_idx) or y_label
        plot_signal_with_optional_errorbar(
            target_ax,
            signal_df,
            signal_x,
            signal_y,
            y_column,
            show_ru_error_bars,
            marker_style,
            marker_size,
            color,
            display_label,
        )
        target_ax.set_ylabel(display_label if len(spec.y_columns) > 1 else spec.y_label or display_label, fontsize=AXIS_LABEL_SIZE)
        apply_limits(target_ax, axis_signal_value(spec.y_limits, signal_idx), axis="y")
        apply_axis_style(target_ax, color if len(spec.y_columns) > 1 else None, "left" if signal_idx == 0 else "right")
        axes_for_legend.append(target_ax)
    ax.set_xlabel(x_label, fontsize=AXIS_LABEL_SIZE)
    apply_limits(ax, spec.x_limits, axis="x")
    ax.grid(False)
    handles = []
    labels = []
    for legend_ax in axes_for_legend:
        axis_handles, axis_labels = legend_ax.get_legend_handles_labels()
        handles.extend(axis_handles)
        labels.extend(axis_labels)
    if handles:
        ax.legend(handles, labels, frameon=False, loc="best", fontsize=TICK_LABEL_SIZE, handlelength=1.4)
    if not axes_for_legend:
        apply_axis_style(ax)


def create_right_axis(host_ax, signal_idx: int):
    ax = host_ax.twinx()
    ax.spines["right"].set_position(("axes", 1.0 + 0.12 * (signal_idx - 1)))
    ax.set_frame_on(True)
    ax.patch.set_visible(False)
    return ax


def axis_signal_value(values, index: int):
    if not values or index >= len(values):
        return None
    return values[index]


def apply_limits(ax, limits, axis: str) -> None:
    if not limits:
        return
    lower, upper = limits
    if lower is None and upper is None:
        return
    if axis == "x":
        current_lower, current_upper = ax.get_xlim()
        ax.set_xlim(current_lower if lower is None else lower, current_upper if upper is None else upper)
    else:
        current_lower, current_upper = ax.get_ylim()
        ax.set_ylim(current_lower if lower is None else lower, current_upper if upper is None else upper)


def default_plot_axis_specs(
    processed: pd.DataFrame,
    x_mode: str | None,
    signals: list[str],
    overlay: bool,
) -> list[PlotAxisSpec]:
    if not signals:
        raise ValueError("Choose at least one signal to plot.")
    x_column = resolve_x_column(processed, x_mode or "Time series")
    valid_signals = [signal for signal in signals if signal in processed.columns]
    if overlay:
        return [PlotAxisSpec(x_column=x_column, y_columns=valid_signals)]
    return [PlotAxisSpec(x_column=x_column, y_columns=[signal], y_label=signal) for signal in valid_signals]


def plot_signal_with_optional_errorbar(
    ax,
    plot_df: pd.DataFrame,
    x_values: pd.Series,
    y_values: pd.Series,
    y_column: str,
    show_ru_error_bars: bool,
    marker_style: str,
    marker_size: float,
    color: str,
    display_label: str,
) -> None:
    if show_ru_error_bars and y_column == "R_u (Ω)" and "R_u stderr (Ω)" in plot_df.columns:
        yerr = pd.to_numeric(plot_df["R_u stderr (Ω)"], errors="coerce")
        if yerr.notna().any():
            ax.errorbar(
                x_values,
                y_values,
                yerr=yerr,
                marker=marker_style,
                markersize=marker_size,
                markeredgewidth=0.25,
                markeredgecolor="k",
                linewidth=0.5,
                capsize=3,
                elinewidth=FRAME_LINEWIDTH,
                color=color,
                label=display_label,
            )
            return
    ax.plot(
        x_values,
        y_values,
        marker=marker_style,
        markersize=marker_size,
        markeredgewidth=0.25,
        markeredgecolor="k",
        linewidth=0.5,
        color=color,
        label=display_label,
    )


def default_y_axis_label(y_columns: list[str]) -> str:
    if len(y_columns) == 1:
        return y_columns[0]
    return "Signal value"


def plot_values_and_label(plot_df: pd.DataFrame, column: str) -> tuple[pd.Series, str]:
    values = pd.to_numeric(plot_df[column], errors="coerce")
    if column == "E_app (V)":
        return values, r"$E_{\mathrm{app}}$ / V vs RHE"
    if column == "E_edl (V)":
        return values, r"$E_{\mathrm{edl}}$ / V vs RHE"
    if column == "E_edl manual R_u (V)":
        return values, r"$E_{\mathrm{edl}}$ / V vs RHE"
    if column == "Current (A)":
        return values * 1000.0, "I / mA"
    if column == "Current Density (A/cm2)":
        return values * 1000.0, r"j / mA cm$^{-2}$"
    if column == "R_u (Ω)":
        return values, "R_u / Ω"
    if column == "Elapsed Time (s)":
        return values, "t / s"
    if column == "Time (min)":
        return values, "t / min"
    if column == "Time (h)":
        return values, "t / h"
    if column == "Segment":
        return values, "Segment"
    return values, x_axis_label(column)


def apply_axis_style(ax, color: str | None = None, y_axis_side: str = "left") -> None:
    tick_color = color or "black"
    ax.tick_params(axis="x", which="both", labelsize=TICK_LABEL_SIZE, width=FRAME_LINEWIDTH, colors="black")
    ax.tick_params(axis="y", which="both", labelsize=TICK_LABEL_SIZE, width=FRAME_LINEWIDTH, colors=tick_color)
    ax.yaxis.label.set_size(AXIS_LABEL_SIZE)
    ax.xaxis.label.set_size(AXIS_LABEL_SIZE)
    if color is not None:
        ax.yaxis.label.set_color(color)
        ax.spines[y_axis_side].set_color(color)
    for spine in ax.spines.values():
        spine.set_linewidth(FRAME_LINEWIDTH)


def plot_tafel(processed: pd.DataFrame, fit: TafelFitResult, use_current_density: bool = False):
    log_column = "log10 |j|" if use_current_density else "log10 |I|"
    abs_current_column = "Current Density (A/cm2)" if use_current_density else "Current (A)"
    if abs_current_column not in processed.columns:
        raise ValueError("Current-density Tafel plotting requires a positive electrode area.")
    with plt.rc_context(PLOT_RC):
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        base = processed[[fit.potential_column, abs_current_column]].copy()
        base[log_column] = np.log10(pd.to_numeric(base[abs_current_column], errors="coerce").abs().replace(0, np.nan))
        base = base.replace([np.inf, -np.inf], np.nan).dropna(subset=[fit.potential_column, log_column])
        ax.scatter(base[log_column], base[fit.potential_column], color="0.65", label="All points")
        ax.scatter(
            fit.tafel_table[log_column],
            fit.tafel_table[fit.potential_column],
            color=plt.cm.tab10.colors[0],
            label="Fit points",
        )
        fit_df = fit.tafel_table.sort_values(log_column)
        ax.plot(fit_df[log_column], fit_df["Tafel Fit E (V)"], color=plt.cm.tab10.colors[3], label="Linear fit")
        ax.set_xlabel("log10 |j|" if use_current_density else "log10 |I|")
        ax.set_ylabel(fit.potential_column)
        ax.grid(False)
        apply_axis_style(ax)
        ax.legend(frameon=False, loc="best", fontsize=AXIS_LABEL_SIZE)
        fig.tight_layout()
    return fig


def resolve_x_column(processed: pd.DataFrame, x_mode: str) -> str:
    if x_mode == "Potential series":
        return "E_app (V)"
    if x_mode == "Corrected potential series":
        return "E_edl (V)"
    time_columns = [column for column in processed.columns if str(column).startswith("Time (")]
    return time_columns[0] if time_columns else "Elapsed Time (s)"


def x_axis_label(column: str) -> str:
    return column
