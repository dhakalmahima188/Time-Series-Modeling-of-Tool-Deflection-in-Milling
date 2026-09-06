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

## KuK and Modal Findings

The notebook also contains guided visualizations for the KuK and Modal folders.

### KuK

The example file `Kraftmod_Abdrücken2.tdms` contains two groups:
`Test Information` and `Log`. The `Log` group contains 3,650,365 samples and
these eight channels:

- `Fx`, `Fy`, `Fz`: three force directions.
- `Acc_Sensor`: acceleration or vibration response.
- `Eddy1`, `Eddy2`: displacement-sensor signals.
- `HammerKraftueKraft`: force-over-force or calibration-related signal.
- `Impulshammer`: impact-hammer signal.

The KuK plot shows long regions where force is close to a stable level, with
rapid transitions between force states. The three force channels do not have
the same shape or size, which indicates that the load changes by direction.
The acceleration signal fluctuates throughout the recording, while the eddy
signals remain much smaller in their stored numeric values. These values must
not be compared as physical magnitudes until their units and calibration are
confirmed.

### Modal measurements

The example `Kraftmod_Modal_Werkzeug18_test1.npz` contains `time`, `hammer`,
and `acc` arrays. It has 2,158,403 samples covering approximately 21.58402
seconds. The time spacing is `0.00001` seconds, corresponding to an estimated
100,000 samples per second.

The hammer signal shows repeated short impacts. Each impact produces a visible
acceleration response, making this a structural-vibration or modal test rather
than a normal cutting-force recording. The largest absolute acceleration in
the example is approximately `23,559` in the stored signal units at about
`16.37133` seconds.

The FFT visualization shows several frequency bands. The strongest calculated
peaks in this example are clustered around approximately `19.9` to `20.0 kHz`.
These are candidate resonant or dominant-response frequencies, not confirmed
tool natural frequencies. Confirmation requires sensor calibration, known
units, suitable impact-window processing, and comparison with other modal
tests.

## Physics Background

The project connects two physical topics: cutting forces during milling and
the vibration response of the tool and machine.

### Milling forces

A rotating tool removes material from the workpiece. Each cutting tooth enters
and leaves the material repeatedly, so the cutting force changes over time.
The spindle speed is represented by `Drehzahl`. If the spindle speed is `n`
revolutions per minute, the rotation frequency is:

```text
f_rotation = n / 60
```

For a tool with `z` teeth, the tooth-passing frequency is:

```text
f_tooth = z * n / 60
```

This periodic tooth engagement is one reason the force and vibration signals
are not constant.

### Feed per tooth

`fz` is feed per tooth. It describes how far the workpiece advances while one
tooth cuts. The approximate feed velocity is:

```text
v_feed = fz * z * n / 60
```

A larger feed per tooth usually produces a thicker chip. Removing a thicker
chip generally requires more cutting force, which is consistent with the
observed increase in force from `fz = 0.05` to `fz = 0.10`.

### Force components

`fx`, `fy`, and `fz` in the measurement arrays are force components in three
coordinate directions. Their combined magnitude is calculated as:

```text
F = sqrt(Fx^2 + Fy^2 + Fz^2)
```

The force depends on chip thickness, tool geometry, cutting depth, material,
spindle speed, tool runout, and vibration. Therefore, force peaks and signal
shape can change even when the nominal cutting parameters look similar.

### Deflection and structural stiffness

The tool, holder, spindle, and workpiece are not perfectly rigid. A force can
produce displacement or deflection according to the simplified relationship:

```text
deflection = force / stiffness
```

The `dx` and `dy` signals are therefore useful for studying how the structure
moves under load. A more complete simplified model is a mass-spring-damper:

```text
m * acceleration + c * velocity + k * displacement = force(t)
```

Here, `m` is effective mass, `c` is damping, and `k` is stiffness.

### Modal measurements and resonance

In a modal test, the impact hammer provides a short input force and the
accelerometer records the tool response. The frequency spectrum helps identify
frequencies where the structure responds strongly.

For a simple mass-spring system, the natural frequency is approximately:

```text
f_n = (1 / (2 * pi)) * sqrt(k / m)
```

If the tooth-passing frequency is close to a natural frequency, resonance can
produce larger vibration, force peaks, tool wear, and poor surface quality.
The approximately `19.9-20.0 kHz` region found in the example is therefore a
candidate dominant-response region, not yet a confirmed natural frequency.

### How the datasets fit together

The physical chain being investigated is:

```text
spindle rotation
    -> periodic tooth engagement
    -> changing chip thickness
    -> cutting force
    -> tool and workpiece deflection
    -> vibration
```

The `Messungen` files mainly describe cutting forces under different
conditions. The `KuK` files provide force, displacement, acceleration, and
hammer-related signals that appear useful for calibration or mechanical
characterization. The `Modal` files characterize the dynamic response of the
tool. Together, these datasets can help connect machining parameters to both
force generation and vibration behaviour.

The exact units and the precise meanings of `Ae`, `Wz`, and `KuK` are not fully
documented in the current project. Physical conclusions should therefore use
relative trends until the experimental setup documentation confirms those
definitions and calibrations.
