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

## Relevance of the Attached Paper

The attached paper, *Reduction of experimental efforts for predicting milling
stability affected by concept drift using transfer learning on multiple machine
tools*, is relevant as a methodology and physics reference. It is not a direct
description of this exact dataset.

### What the paper studies

The paper predicts milling stability and chatter behaviour while reducing the
number of required cutting experiments. Its reference experiment used:

- four-fluted, 12 mm end mills,
- AISI 4140 workpiece material,
- spindle speeds from approximately 4,000 to 8,000 rpm,
- feed per tooth of `0.08 mm`,
- fixed axial depth of cut of `4.6 mm`,
- varying radial depth of cut `ae`,
- several tool-wear states, and
- two different machine tools.

The reference machine used 1,037 milling experiments. The second machine used
1,065 experiments for evaluation, while the transfer-learning procedure showed
that 173 additional tests could provide a useful adaptation in the reported
case. This represented an 83.32% reduction compared with repeating the full
experimental effort.

The paper's central physical idea is that stability depends not only on the
nominal cutting parameters, but also on the dynamic behaviour of the specific
machine, spindle, tool holder, and tool. It uses modal or frequency-response
information, spindle speed, radial engagement, tool wear, and measured
vibration or acoustic signals to predict stable and unstable cutting regions.

### How the paper maps to this project

| Paper concept | Related project data | Current status |
| --- | --- | --- |
| Spindle speed `n` | `Drehzahl` in filenames | Available; rotation frequency is calculated in the notebook. |
| Feed per tooth | `fz` in filenames | Available; useful for chip-load and force comparisons. |
| Radial engagement `ae` | `Ae` in filenames | Related field exists, but its exact physical definition is not confirmed. |
| Tool geometry or tool identity | `Wz` and `Ae` groups | Available as grouping fields, but their meanings require project documentation. |
| Cutting load | `fx`, `fy`, `fz` | Available in the measurement NPZ files. |
| Structural movement | `dx`, `dy`, KuK eddy channels | Available, but units and calibration are not yet verified. |
| Dynamic behaviour / FRF | Modal `hammer` and `acc` signals | Available; the notebook estimates a rough response-to-input spectrum. |
| Tool wear `sw` | No clearly named wear field found | Missing or not yet identified. |
| Stable/chatter label | No validated label found | Missing; it must be derived from vibration or force data. |
| Machine identity | No explicit machine field in the shown filenames | Missing for transfer-learning analysis. |

The paper therefore suggests a possible future direction for this project:
combine machining parameters, force features, modal features, and validated
stability labels to predict force or chatter behaviour with fewer experiments.
Before that is possible, the parameter definitions, sensor units, tool and
machine identities, and wear information must be established.

### Paper-informed notebook analysis

The final section of `data_visualization.ipynb` documents this comparison and
creates an audit table. It also reports these directly observed values:

- 264 base NPZ measurements were parsed successfully.
- Feed levels are `0.05`, `0.075`, and `0.10`.
- Spindle speeds are `4,016`, `8,630`, `12,595`, `15,614`, and `18,000 rpm`.
- `Ae` levels are `1`, `2`, and `3`; `Wz` values range from `21` to `30`.
- Rotation frequencies range from approximately `66.93` to `300 Hz`.
- The modal example has a 100 kHz sample rate.
- The rough modal response-to-hammer spectrum has strong candidate bands near
    `19.8-20.0 kHz` and `48.9-49.2 kHz`.

The last two frequency bands are not confirmed natural frequencies. The
calculation uses the ratio of acceleration-spectrum amplitude to
hammer-spectrum amplitude, but a proper FRF requires calibrated sensors,
consistent impact windows, known units, and appropriate modal-analysis
processing. Similarly, the current force plots show load patterns but do not
by themselves prove stable or unstable milling.

## Questions and Answers

This section records the main questions asked while exploring the project.

### What data is in the project?

The project contains milling-force measurements, KuK TDMS recordings, modal
impact tests, filtered NPZ files, and supporting information. The main signals
are time, three force components, displacement or deflection, acceleration,
and hammer-related signals.

### What do `Versuchsreihe`, `Bilder`, `KuK`, `Messungen`, `Kraftmod`,
`KraftueberKraft`, and `Drehzahl` mean?

`Versuchsreihe` means experiment series, `Bilder` means images, and `Messungen`
means measurements. `Kraftmod` likely refers to force-model data.
`KraftueberKraft` means force-over-force and appears related to force
comparison or calibration. `Drehzahl` means spindle rotational speed in rpm.
The exact meaning of `KuK` is not documented in the current files.

### What do the measurement filename values mean?

In a name such as
`Kraftmod_fz0,05_Drehzahl12595_Ae1_Wz26_V1`, `fz` is the feed per tooth,
`Drehzahl` is spindle speed, `Ae` and `Wz` are experiment or tool grouping
parameters, and `V1` identifies a repetition or version. The exact physical
definitions of `Ae` and `Wz` still need confirmation.

### What visualizations were added?

The notebook now shows signal summaries, time-series plots, moving averages,
resultant force, histograms, correlations, comparisons by feed and spindle
speed, KuK channels, modal impact responses, FFT spectra, and a rough
response-to-hammer spectrum. It also audits the experimental parameter
coverage and maps project variables to the attached milling-stability paper.

### What is the physics behind the data?

Rotating teeth remove material and generate changing cutting forces. Feed per
tooth affects chip thickness and usually increases force. Force can produce
tool and workpiece deflection, while periodic cutting forces can excite
structural vibration. Modal tests measure the structure's response to an
impact and help identify candidate resonant frequencies.

### Why is the attached milling-stability paper relevant?

The paper studies stable and unstable milling, chatter, tool wear, machine
dynamics, frequency-response information, and transfer learning between
machines. This project contains related building blocks: spindle speed, feed,
force, displacement, acceleration, and modal data. However, explicit wear
labels, machine identifiers, validated stable/chatter labels, and calibrated
frequency-response functions have not yet been identified here.

### What are the roles of `Acc_Sensor`, `Eddy1`, `Eddy2`, `Fx`, `Fy`, `Fz`,
and `HammerKraftueKraft`?

- `Acc_Sensor` measures acceleration or vibration.
- `Eddy1` and `Eddy2` are non-contact displacement or deflection sensor
    channels.
- `Fx`, `Fy`, and `Fz` are force components in three directions.
- `HammerKraftueKraft` is probably a hammer-force or force-comparison signal
    used for calibration or mechanical characterization.

Together, the channels describe applied load, structural movement, and
vibration response. Their exact units, directions, and calibration must be
confirmed from the experimental setup documentation.

### What is still needed to understand the experiment completely?

The most useful missing information is the sensor calibration, channel units
and directions, tool tooth count, definitions of `Ae` and `Wz`, machine and
tool identifiers, tool-wear measurements, cutting-depth definitions, and a
validated method for labeling stable cutting versus chatter.

## Experimental Design from the Setup Notes

The following details come from the experimental planning notes for the
Schaftfräser (end-mill) tests. They provide the physical meaning of several
filename parameters that were previously uncertain.

### Tools 26-30: helix-angle variation

These are repeat tests with analogous end mills. Tools 26-30 vary the helix
angle (`Drallwinkel`). The planned parameter levels are:

| Tool | Spindle speed (1/min) | Feed per tooth `fz` (mm) | Radial engagement `ae` (mm) |
| --- | ---: | ---: | ---: |
| 26 | 4,016 | 0.05 | 1 |
| 27 | 8,630 | 0.075 | 2 |
| 28 | 12,595 | 0.10 | 3 |
| 29 | 15,614 | varies by test | varies by test |
| 30 | 18,000 | varies by test | varies by test |

The full factorial plan is `5 * 5 * 3 * 3 = 225` experiments. The notes
specify an overhang length of `32.5 mm`, radial engagement from `1` to `4 mm`
measured from the lower tool end, axial depth of cut `ap = 3 mm`, and 7075
aluminium as the workpiece material.

### Tools 21-25: rake-angle variation

Tools 21-25 vary the rake angle (`Spanwinkel`) while the helix angle is held
constant at `13.7 degrees`. The planned parameter combinations include:

| Tool | Spindle speed (1/min) | Feed per tooth `fz` (mm) |
| --- | ---: | ---: |
| 21 | 15,614 | 0.05 |
| 22 | 8,630 | 0.075 |
| 23 | varies by test | 0.10 |
| 24 | varies by test | varies by test |
| 25 | varies by test | varies by test |

The notes specify `5 * 3 * 2 = 30` experiments. Other conditions follow the
first experimental series, except that `ae` is fixed at `3 mm`.

### Eddy-position validation tests

Additional tests use tool 29 with changed Eddy-sensor positions to validate the
tool bending line (the deflection shape along the tool):

| Tool | Spindle speed (1/min) | Feed per tooth `fz` (mm) | `ae` (mm) |
| --- | ---: | ---: | ---: |
| 29 | 8,630 | 0.05 | 1 |
| 29 | 15,614 | 0.10 | 3 |

The notes report 8 validation experiments in total. In these tests the Eddy
measurement height is `10 mm` from the clamping point, corresponding to
`22.5 mm` from the lower reference shown in the setup notes. In the main tests,
the Eddy measurement height is `6.5 mm` from the clamping point, corresponding
to `26 mm` in the stated reference system.

`Eddy2` is transverse to the feed direction and `Eddy1` is parallel to the
feed direction. This orientation is important when interpreting `dx` and
`dy`-type deflection signals.

### Tool geometry

| Tools | Rake angle (degrees) | Clearance angle (degrees) | Helix angle (degrees) |
| --- | ---: | ---: | ---: |
| 21 | 8.8 | 11.6 | 13.7 |
| 22 | 10.2 | 12.7 | 13.7 |
| 23 | 11.6 | 11.6 | 13.7 |
| 24 | 13.0 | 11.6 | 13.7 |
| 25 | 14.4 | 11.6 | 13.7 |
| 26 | 9.6 | 13.1 | 9.0 |
| 27 | 9.6 | 13.1 | 12.5 |
| 28 | 9.6 | 13.1 | 15.9 |
| 29 | 9.6 | 13.1 | 19.3 |
| 30 | 9.6 | 13.1 | 22.7 |

The notes describe the tools as having two cutting edges and `r = 3.94`;
the exact meaning and unit of `r` should be confirmed from the tool drawing.
Tools 16-20 for aluminium and tools 1-14 for 42CrMo4 were not used because
their cutting-edge rounding was considered too large for the intended
simulation.

### Sensor and dynamic measurements

The Eddy sensors were initially linearized. The linearization error was
recorded in `Linearisierung Eddys.xlsx`, and ISF Eddy sensors were used. An
acceleration sensor was used for frequency-response determination. These
details connect the cutting-force measurements to the modal and vibration
analysis described earlier in this README.

### What is the role of feed per tooth, spindle speed, `Ae`, `Wz`, and force?

![alt text](image.png)
![alt text](image-1.png)

- **Feed per tooth (`fz` in a filename):** the distance advanced for each
    cutting tooth. A larger feed usually creates a thicker chip and therefore
    requires more cutting force. In this dataset, the grouped results generally
    show higher mean and peak force at larger feed values.
- **Spindle speed (`Drehzahl`):** the rotational speed of the tool in rpm. It
    determines how often the teeth engage with the workpiece and therefore the
    frequency of the periodic cutting excitation. Speed also affects cutting
    time, dynamic behaviour, and possible resonance, so force does not have to
    increase monotonically with speed.
- **`Ae`:** a grouping parameter in the filenames. In milling literature,
    `ae` commonly means radial depth of cut or radial engagement. The paper uses
    this meaning, but the exact meaning of `Ae` in this project still needs to
    be confirmed. Changing engagement changes the tool-workpiece contact and
    the amount of material removed, which can change force.
- **`Wz`:** another grouping parameter for tool or experiment conditions. Its
    exact physical meaning is not documented in the current project. It may
    identify a tool geometry, tool state, or workpiece condition, so comparisons
    should currently be described as differences between `Wz` groups rather
    than assigned a specific physical interpretation.
- **Force (`Fx`, `Fy`, `Fz`):** the measured load in three coordinate
    directions. The resultant force is estimated by
    `sqrt(Fx^2 + Fy^2 + Fz^2)`. Force is the response variable that shows how
    strongly the cutting process loads the tool, workpiece, and machine.

There are two different uses of the letters `fz`/`Fz`: lowercase `fz` in a
filename means feed per tooth, while uppercase `Fz` is the force component in
the Z direction. They are different physical quantities.

### Why are these questions recorded here?

The questions document the learning path through the project. Keeping them in
the README makes the notebook easier to use for new analysis and preserves the
assumptions and open uncertainties that should be checked before drawing
engineering conclusions.

## Milling Data versus Text Classification

Text classification and milling analysis can both use supervised learning, but
their inputs and targets are different.

| Text classification | Milling-data analysis |
| --- | --- |
| Input is a sequence of words or tokens. | Input is a time-ordered sequence of sensor samples. |
| Features can be word counts, embeddings, or token patterns. | Features can be force RMS, peaks, deflection, vibration energy, and frequencies. |
| A document often has one category label. | A cutting run can contain stable and unstable time windows. |
| Word order represents language context. | Sample order represents physical dynamics. |
| The model learns language-to-category relationships. | The model learns relationships between process conditions, signals, and physical outcomes. |

For this project, one complete measurement should not normally become one very
large training row. A better approach is to divide each signal into short
windows, calculate physical features for each window, and assign a label such
as `stable` or `chatter` only when that label is supported by observations or a
validated detection method.

### How training would work

1. Choose the prediction target: a stable/chatter window, a complete-run
    category, a force value, or a stability limit.
2. Extract features from force, acceleration, and displacement signals.
3. Add labels from expert inspection, experiment notes, or a validated
    signal-processing rule.
4. Split data by complete experiment, tool, or cutting run. Randomly splitting
    neighboring windows can leak nearly identical samples into training and
    testing.
5. Train a model such as logistic regression, random forest, or gradient
    boosting.
6. Evaluate with precision, recall, F1 score, and a confusion matrix. Accuracy
    alone can be misleading when stable cutting is much more common than
    chatter.

The notebook now extracts window-level features including mean, standard
deviation, RMS, peak-to-peak value, crest factor, and dominant frequency.

### How to estimate milling stability from this data

Stability is not simply the same as low force. A practical first workflow is:

1. Identify the actual cutting interval using force, Eddy, or spindle signals.
2. Divide the cutting signal into time windows.
3. Calculate vibration and force features for each window.
4. Inspect acceleration or force spectra for persistent non-cutting-frequency
    peaks and increasing vibration energy, which can indicate chatter.
5. Compare the signal pattern with machining observations, surface quality, or
    an expert stable/chatter label.
6. Train and validate a classifier only after the labels are trustworthy.

The current notebook includes a non-supervised screening indicator that flags
the highest-variability force windows. This is not a final stability label:
high variability can also result from tooth entry, tool geometry, transients,
or sensor noise. A stronger method would use calibrated acceleration data,
known tooth-passing frequency, selected vibration bands, and validation against
the paper's type of chatter or stability assessment.

The attached paper goes further by predicting stability limits using spindle
speed, radial engagement, wear state, and machine dynamics. This project has
some related variables, but explicit wear labels, machine identifiers, and
validated stable/chatter labels are still needed before reproducing that
analysis.

Here's the physical picture behind each part of the dataset.

## The process: milling

Milling is subtractive machining — a rotating multi-tooth cutter (end mill) removes material from a workpiece as each tooth periodically bites in and out. Two things matter for the whole dataset:

- **Feed per tooth (`fz`)**: how far the workpiece advances during the time one tooth is cutting. Larger `fz` → thicker chip → higher cutting force. In this data `fz` ranges 0.05–0.1 mm.
- **Spindle speed (`Drehzahl`, rpm)**: how fast the tool rotates. Combined with tooth count, this sets how *often* impacts happen per second — the **tooth-passing frequency** `f_tooth = (rpm/60) × number_of_teeth`. This is the fundamental excitation frequency driving vibration in the whole system, which is why the notebook computes `rotation_frequency_hz = rpm/60` and flags that it can't finish the calculation without a confirmed tooth count.
- **Radial engagement (`Ae`)**: how much of the tool's diameter is actually cutting into the material sideways (as opposed to axial depth `ap`, fixed here at 3mm). Larger `Ae` → more teeth engaged at once → higher average force but potentially smoother (less impulsive) cutting.

Each tooth strike is essentially a small, repeating impact — a periodic forcing function applied to the tool/spindle/workpiece structure.

## Cutting forces (`Fx, Fy, Fz` / `fx, fy, fz`)

A piezoelectric or strain-gauge dynamometer under the workpiece measures the reaction force in three orthogonal directions as the tool cuts. Physically:
- **Fz** (in the KuK data, values up to ~0.8-0.9) is typically along the tool axis — related to chip formation pressure pushing the tool up/down.
- **Fx, Fy** are the in-plane components, rotating in direction as the tool spins (each tooth pushes in a slightly different direction as it revolves).
- The **resultant force magnitude** `sqrt(fx²+fy²+fz²)` collapses these into one number representing total instantaneous cutting resistance — useful because a rise in *any* direction indicates more material resistance (tool wear, chip thickening, or instability) without needing to interpret direction.

These signals oscillate at the tooth-passing frequency (and its harmonics) during **stable** cutting — a clean, periodic waveform. When **chatter** (self-excited vibration) sets in, the force signal develops large, quasi-periodic oscillations at frequencies *not* tied to tooth passing — instead tied to a structural resonance of the tool/spindle system. This is the physical reason the notebook's chatter-screening step (cell 44) looks at **force standard deviation**: chatter inflates variance because the force amplitude grows and becomes irregular, rather than staying at a steady per-tooth-impact level.

## Deflection (`dx, dy`) — eddy-current sensors

`Eddy1, Eddy2` (in KuK) and `dx, dy` (in Messungen) come from **eddy-current displacement probes**: a sensor induces eddy currents in a nearby conductive target (the tool shank or spindle), and the impedance change reveals how close the target is — i.e., it measures the tool's **physical deflection/displacement** (in µm typically) without contact. This is the mechanical response counterpart to force: force is the cause, deflection is the resulting bending/vibration of the tool. If deflection amplitude grows disproportionately to force, that's another chatter signature — the structure is amplifying a small input into large motion, which is exactly a resonance phenomenon.

## Accelerometer (`Acc_Sensor`, `acc`)

Measures vibration acceleration directly on the tool holder/spindle housing. Combined with force, acceleration lets you distinguish "the cut is just heavier" (force up, acceleration flat) from "the structure is vibrating" (acceleration up, possibly with force following at a resonant lag).

## Modal testing (`Impulshammer`/`hammer`, response `acc`)

This is a *separate physical experiment* from cutting — no material is being removed. An instrumented hammer delivers a sharp, broadband impulse to the tool (in time, this looks like a spike — literally a short, near-instantaneous force pulse containing energy across many frequencies simultaneously, because a very short time-domain pulse ↔ wide frequency content by the uncertainty relation between time and frequency domains). The accelerometer records how the structure "rings" afterward — the decaying oscillation is the tool/spindle's natural vibration response.

Taking the **FFT** of both signals gives:

**Frequency Response Function**: `H(f) = Acceleration(f) / Hammer_force(f)`

This is the physical transfer function of the mechanical structure — literally "how much does the structure move, per unit of force applied, at each frequency." Peaks in `|H(f)|` are the tool/spindle's **natural (resonant) frequencies** — where a small input force produces a disproportionately large vibrational response. The notebook found a peak around 420 Hz in the force-feature table's "dominant_frequency_hz" column, and separately extracts modal peaks via FFT of the hammer test.

## Why modal data matters for milling stability (the physics link)

This is the actual physical mechanism behind **chatter**, called **regenerative chatter**:

1. The tool cuts, leaving a wavy surface behind due to any small vibration.
2. One rotation later, the same tooth re-cuts over that wavy surface — so the chip thickness now varies with the phase between the current vibration and the surface left by the previous pass.
3. If spindle speed and structural resonance align badly, this creates a **positive feedback loop**: small vibration → wavy surface → varying chip thickness → varying force → *more* vibration at the resonant frequency → runaway oscillation (chatter).
4. If timing works out favorably (right spindle speed relative to the resonant frequency), the regenerative effect can cancel out — this is why **stability lobes** exist: certain spindle speeds are stable even at large depths of cut, and this is the entire subject of the "milling-stability paper" the notebook references.

This is precisely why the notebook checks whether **tooth-passing frequency** (from spindle speed) falls near a **modal resonance peak** (from the hammer test FFT) — that overlap is the physical precondition for chatter to occur. The dataset has the ingredients (force, deflection, acceleration, modal FRF, spindle speed) to eventually test that relationship, but as the notebook itself flags, it's still missing a validated ground-truth "this cut was stable / this cut chattered" label to turn the physics into a supervised classifier.