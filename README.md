# Time-/Potential-Resolved iR Correction GUI

This is a standalone GUI application for processing tr-EIA or staircase EIS data
into time-/potential-resolved electrochemical traces with high-frequency
solution resistance correction.

It is intentionally independent from the tr-EIA pipeline source code. The app
contains its own input parser, high-frequency `R_u` estimator, plotting tools,
export path, and Tafel analysis.

Author: Weiran Zheng (Guangdong Technion - Israel Institute of Technology)

License: MIT License. This software is intended as open-access supporting
information for a research publication. If this software supports published
results, cite the associated paper and retain the author, copyright, and license
notice when sharing the software.

## Features

- Load `.txt`, `.csv`, `.tsv`, `.asc`, `.ascii`, or VersaStudio-style ASCII
  files.
- Normalize common column names for frequency, impedance, potential, current,
  elapsed time, and segment.
- Estimate `R_u` from high-frequency impedance. The recommended default is the
  real-axis intercept method, which estimates the ohmic resistance at
  `Z Imag = 0` and reports fit diagnostics.
- Export processed data with `E_app` (applied potential), `E_edl`
  (iR-corrected potential), current, optional current density, and `R_u`.
- Apply 100% high-frequency iR compensation as `E - I x R_u`.
- Plot selected signals against configurable X columns in the
  Figure & Visualization tab.
- Build up to four plot axes, each with its own X column, selected Y columns,
  and editable Y-axis label.
- Overlay multiple Y signals on one axis or split them into separate axes.
- Control visualization figure width and height in inches.
- Configure marker style and marker size.
- Use manuscript-style plotting defaults based on the supplied rcParams:
  Arial-first font preference, inward ticks, 600 dpi export,
  6.0 pt tick labels, 6.5 pt axis labels, 0.3 pt frame/tick lines, tab10
  colors, no grid, and formatted labels such as `E / V vs RHE` and `I / mA`.
- Overlayed signals use separate y-axes with tick/axis-label colors matched to
  the corresponding signal color.
- Add a custom Y signal from a math equation using variables such as `E_app`,
  `E_edl`, `I`, `j`, `R_u`, `Segment`, and `t`; custom labels, colors, and
  x/y limits can be set per plot axis.
- Export figures directly as PNG or PDF.
- Show error bars for high-frequency `R_u` from the segment-level standard
  error when available.
- Calculate Tafel slopes using uncorrected, high-frequency corrected, manual
  `R_u` potentials.

## Expected Table Columns

Delimited input tables should contain columns equivalent to:

```text
Frequency(Hz), Z Real, Z Imag, E(V), I(A)
```

Common variants such as `frequency`, `Zre`, `Zim`, `Potential (V)`,
`Current (A)`, `Time (s)`, and `Segment` are accepted. `Elapsed Time(s)` and
`Segment #` are optional. If no segment column is present, the app infers
segments from frequency resets. If no elapsed-time column is present, the app
uses segment index as the plotting/order axis.

If magnitude/phase are present instead of real/imaginary impedance, the app will
try to convert them into `Z Real` and `Z Imag`.

## Run

From this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run_ir_correction_gui.py
```

For VersaStudio ASCII files that are not simple delimited tables, also install
the optional parser:

```bash
python -m pip install -r requirements-optional.txt
```

On Windows:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run_ir_correction_gui.py
```

## Outputs

The processed data table includes one row per EIS segment:

- `Elapsed Time (s)` and plotted `Time (...)` when elapsed time is present
- `Segment`, used as the plotting/order axis when elapsed time is absent
- `Elapsed Time Source`
- `E_app (V)`: average applied potential from the raw EIS segment, after the
  optional offset if one is entered
- `Current (A)`
- `R_u (Ω)`
- `R_u stderr (Ω)`, used for `R_u` error bars
- `E_edl (V)`: 100% iR-corrected potential
- optional manual corrected potential, only when manual `R_u` is entered
- optional `Current Density (A/cm2)`, only when electrode area is entered
- compact `R_u` diagnostics, including point count, source, intercept-fit
  `R^2`, and RMSE

Figures can be exported directly as PNG or PDF from the Figure & Visualization
tab, or saved through the "Export As..." dialog.
