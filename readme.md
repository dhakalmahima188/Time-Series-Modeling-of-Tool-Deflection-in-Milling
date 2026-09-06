## Overview

This project contains data from milling-force experiments. The main measurement
data is stored in `Neue Versuchsreihe/Messungen`.

## Folder and File Names

- `Versuchsreihe` means series of experiments.
- `Bilder` contains images or photos.
- `Messungen` means measurements and contains the main milling experiments.
- `Modal` contains modal-analysis measurements for different tools.
- `KuK` is an abbreviation whose exact meaning is not documented in this
    project. Its files appear to contain separate force-measurement or
    calibration tests.
- `Kraftmod` likely refers to a force model (`Kraftmodell`) or force-related
    measurement data.
- `KraftüberKraft` literally means “force over force”. These files likely
    contain force comparison or calibration measurements in the X, Y, and Z
    directions.
- `Drehzahl` means rotational speed, usually spindle speed in revolutions per
    minute (`rpm`).

## Measurement File Formats

Each experiment may have the following files:

- `.tdms`: original measurement data recorded with National Instruments
    hardware.
- `.tdms_index`: companion index file used with the TDMS recording.
- `.npz`: NumPy data exported for faster analysis.
- `_filtered.npz`: filtered force and displacement signals.
- `_filtered_deflections.npz`: processed deflection data.

The dataset contains approximately 31.3 GB of measurement files, including
265 raw TDMS recordings and their index files.

## Filename Convention

For example:

`Kraftmod_fz0,05_Drehzahl12595_Ae1_Wz26_V1`

This describes the experiment parameters:

- `fz0,05`: feed per tooth, likely `0.05`.
- `Drehzahl12595`: spindle speed, likely `12,595 rpm`.
- `Ae1`: experiment or tool parameter `Ae = 1`.
- `Wz26`: experiment or tool parameter `Wz = 26`.
- `V1`: measurement repetition or version 1.

The NPZ measurement data commonly contains `t` (time), `fx`, `fy`, and `fz`
(force components), plus `dx` and `dy` (displacement or deflection
components).

## Analysis Findings

The analysis in `data_visualization.ipynb` currently summarizes 264 base NPZ
measurements. For the representative measurement
`Kraftmod_fz0,05_Drehzahl12595_Ae1_Wz26_V1..npz`:

- There are 512,349 samples covering approximately 5.12348 seconds.
- The sampling interval is approximately 0.00001 seconds.
- The available signals are `t`, `fx`, `fy`, `fz`, `dx`, and `dy`.
- No missing values were detected in these signals.
- The measurement contains a clear cutting interval: the force is close to
    its background level before and after machining, and much larger during the
    active interval.
- The resultant force reaches approximately 176.6 in the stored force units.
    Its distribution is strongly skewed because many samples belong to the
    low-force background period while fewer samples belong to the cutting
    period.
- In this example, `fx` and `fy` are strongly positively correlated, with a
    correlation of approximately 0.73. `dx` is positively correlated with the
    force components, while `dy` is negatively correlated. Correlation shows
    co-movement, not causation.

The grouped comparison plots show these broad patterns:

- Mean and peak resultant force increase as feed per tooth increases from
    `0.05` to `0.10` for each plotted spindle speed.
- The `15,614 rpm` groups have the highest average forces in the feed
    comparison, while the `4,016 rpm` groups generally have the lowest.
- For the tool groups where the values are available, average force generally
    decreases as `Wz` increases from `26` to `30`.
- Increasing `Ae` is associated with higher average and peak force in the
    grouped results: `Ae = 3` is generally above `Ae = 2`, which is above
    `Ae = 1`.

These are descriptive patterns, not proof that one parameter causes the
change. Feed, spindle speed, `Ae`, `Wz`, and the number of available tests are
not perfectly balanced in every group. For a controlled conclusion, compare
measurements while keeping the other experimental parameters fixed.
