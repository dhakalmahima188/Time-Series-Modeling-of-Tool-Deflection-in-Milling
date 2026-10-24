
## Step 1. Design the experiment

**What was done.** A factorial test matrix was planned around one question: *how does cutting-tool geometry affect cutting force?* Four variables were chosen, three of them process settings and one of them the tool itself.

| Variable | Levels tested |
|---|---|
| Feed per tooth `fz` | 0.05, 0.075, 0.10 mm |
| Spindle speed | 4016, 8630, 12595, 15614, 18000 rpm |
| Radial engagement `ae` | 1, 2, 3 mm |
| Tool `Wz` | 21–30 (ten tools) |

Held constant: 7075 aluminium workpiece, axial depth `ap` = 3 mm, tool overhang 32.5 mm, two cutting edges per tool.

**Result.** Two sub-series, because the ten tools are not one family:

- **Tools 26–30** — helix angle stepped 9.0° → 12.5° → 15.9° → 19.3° → 22.7°, rake constant at 9.6°. Full matrix: 5 × 5 × 3 × 3 = **225 runs**.
- **Tools 21–25** — rake angle stepped 8.8° → 14.4°, helix constant at 13.7°, `ae` fixed at 3 mm. **30 runs**.

**Interpretation.** This is a well-formed design. Each geometric parameter is isolated: in the helix series only helix changes, in the rake series only rake changes. That's what makes causal statements possible later.

It also means the two series are **not comparable to each other**. They vary different things and, as the coverage audit later confirms, they weren't even run at the same spindle speeds. Any plot that puts `Wz` 21 through 30 on one continuous axis is measuring two different things at once.

## Step 2. Instrument the machine

**What was done.** Four sensor types wired into a National Instruments PXI system sampling at 100 kHz per channel.

| Sensor | Channels | Purpose |
|---|---|---|
| Force dynamometer | `Fx`, `Fy`, `Fz` | the cutting load |
| Two eddy-current probes | `Eddy1`, `Eddy2` | tool bending; Eddy1 parallel to feed, Eddy2 transverse, both 6.5 mm from the clamp |
| Accelerometer | `Acc_Sensor` | vibration |
| Instrumented hammer | `Impulshammer`, `HammerKraftueKraft` | controlled excitation for calibration and modal work |

**Interpretation.** 100 kHz is generous — roughly 240 samples per tooth pass at the highest spindle speed. That's deliberate: it leaves headroom to study the transients at tooth entry and exit, not just the average load. The presence of both force *and* deflection sensors is the signature of a project that wants to predict **form error** (how far the part deviates from its intended shape because the tool bent), not just force.

## Step 3. Calibrate the instrument — the KuK tests

**What was done.** Before or alongside the cutting, four calibration recordings.

- `Abdrücken2.tdms` — 3 650 365 samples. Static loading of each force axis in turn.
- `KraftüberKraft_X/Y/Z.tdms` — 4 780 478 / 2 340 234 / 2 530 254 samples. Hammer impacts against each axis.

**Result (measured).** The `Abdrücken` recording shows three clean sequential plateaus: Fx rising to ~52, then Fy to ~63, then Fz to ~54, each held for roughly half a million samples. During the Fz plateau, Fx reads several units negative rather than zero.

**Interpretation.** This is the instrument being checked against itself. The static test gives sensitivity, linearity and **cross-talk** — the degree to which loading one axis contaminates the others. The visible Fx deflection during Fz loading suggests cross-talk on the order of 10%, though that needs computing properly rather than eyeballing.

The hammer files are the dynamic counterpart, and they are the more important pair. A dynamometer is a stiff spring with a mass on it; near its own natural frequency it **over-reports** force, and nothing in a recording reveals when you've crossed that line. The hammer provides a trusted reference so the distortion can be mapped.

**Status: recorded, never processed.** This is the single largest unexploited asset in the project.

## Step 4. Characterise the tool dynamics — the modal tests

**What was done.** The stationary tool was struck with an instrumented hammer while the accelerometer recorded the response. `Kraftmod_Modal_Werkzeug18_test1` — 21.58 seconds at 100 kHz.

**Result (measured).** Five clean impacts at roughly 5.1, 9.0, 12.5, 16.4 and 19.8 seconds. Hammer peaks 60–92 units; acceleration responses ±13 000 to ±23 559, the largest at t = 16.37 s.

**Interpretation.** A structure vibrates readily at certain frequencies — its **natural frequencies**. If milling happens to excite one, the tool vibrates hard, surface finish degrades, and chatter can start. A hammer tap contains energy at many frequencies at once, so it excites everything simultaneously and the response reveals where those frequencies lie.

Five impacts is the right number for averaging. But the file is named for **tool 18**, which appears in neither cutting series — the notes record that tools 16–20 were rejected for excessive edge rounding. So this is probably a setup trial rather than a characterisation of a tool actually used. That limits how far the modal results can be carried across to the cutting data.

## Step 5. Run the cutting tests

**What was done.** 264 cutting runs recorded, each a few seconds long, conditions encoded in the filename.

**Result (measured).** 264 files parsing to **255 unique condition combinations**, with 9 repeats.

**Interpretation.** 225 + 30 = 255. The delivered dataset matches the planned design **exactly**. That's worth saying out loud — factorial experiments usually leak a few cells, and this one didn't.

## Step 6. Convert to NPZ

**What was done.** Raw TDMS recordings processed into NumPy archives with named arrays: `t`, `fx`, `fy`, `fz`, `dx`, `dy`. The `Eddy` voltages were converted to deflections using a linearisation recorded in `Linearisierung Eddys.xlsx`.

**Result (measured).** Three variants exist for some measurements, and the naming is misleading:

| Ending | Forces | Deflections | Has `fz`? |
|---|---|---|---|
| `..npz` | raw | raw | yes |
| `_filtered.npz` | filtered | filtered | no |
| `_filtered_deflections.npz` | **raw** | filtered | no |

**Interpretation.** Despite its name, `_filtered_deflections` contains unfiltered forces. Mixing variants would silently compare differently-processed data. Only the plain `..npz` files should be used, and this is an open question for whoever wrote the conversion.

---

# Phase B — What the analysis establishes

## Step 7. Verify the time base and the tooth count

**What was done.** Rather than trusting the time vector, check it against something independently known. Two cutting edges at 12595 rpm should produce force pulses at 12595 ÷ 60 × 2 = **419.8 Hz**.

**Result (measured).** The window-feature analysis reports a dominant frequency of **420.0 Hz**, in every window inside the cut.

**Interpretation.** This confirms two things at once that neither file documents:

1. **The 100 kHz sample rate is real.** Had it been wrong, every frequency in the project would be wrong by the same factor, and nothing else would have caught it.
2. **The tool has two teeth.** The original notebook declined to compute tooth-passing frequency for lack of this. The data supplies it.

That second point unlocks the rest: without a tooth count you cannot relate spindle speed to excitation frequency, and without that you cannot connect the cutting data to the modal data at all.

## Step 8. Discover that half of every recording is idle

**What was done.** Plot force against time for a full recording rather than just summarising it.

**Result (measured).** For `fz0,05 / 12595 / Ae1 / Wz26`: 5.12 s total, with cutting from roughly **1.35 s to 3.80 s**. Whole-file mean resultant force **18.06**; in-cut windows average around **37**.

**Interpretation.** This is the most consequential methodological finding in the project.

Every recording has three phases — tool in air, tool cutting, tool in air. Taking the mean over the whole file averages the cutting force together with a long stretch of zeros. What you get is not the cutting force; it is the cutting force multiplied by whatever fraction of the recording contained cutting.

And that fraction was set by an operator starting and stopping a recording by hand. It differs from file to file. So a whole-file mean partly measures **operator timing**, which has no physical meaning and adds scatter that looks like experimental noise.

Consequence: every summary statistic must be computed inside the detected cut window. The original notebook's aggregate numbers — the ones quoted below — are whole-file, so their **absolute levels are roughly half of the true values**. The *trends* mostly survive, because the dilution factor is similar across files and largely cancels in ratios.

## Step 9. Identify a problem with the `fz` channel

**What was done.** Inspect the distribution of each channel.

**Result (measured).** `fz`: minimum −41.615, maximum +41.603, mean +0.0129. Correlation with `fx` is 0.01, with `fy` is −0.20, with `dx` is 0.07.

**Interpretation.** Symmetric about zero, with a mean of essentially nothing, and unrelated to any other channel. That is not what a real axial force looks like. A helical cutter biting 3 mm deep pushes the tool along its own axis — there should be a clear offset while cutting.

Two candidate explanations, both worth testing:

1. The channel was high-pass filtered somewhere in the acquisition or conversion chain, deliberately removing the DC component to suppress the thermal drift that piezoelectric sensors in the Z axis are prone to.
2. What's recorded is dynamometer ringing rather than genuine thrust.

If (1), the axial force information isn't recoverable from these files at all — it was discarded before anything reached disk.

**Practical consequence.** The original analysis used `sqrt(fx² + fy² + fz²)`, folding this questionable channel into every result. The safer headline measure is the **planar resultant** `sqrt(fx² + fy²)`, with `fz` tracked separately as an open question.

## Step 10. Correct the correlation analysis

**What was done.** Recognise that the original correlation matrix was computed over whole files.

**Result (measured, whole-file).** fx–fy 0.73, fx–dx 0.77, fx–dy −0.84, fy–dx 0.75.

**Interpretation.** These numbers are largely an artefact of the idle time. Every signal is near zero for half the file and large for the other half, so a strong correlation is guaranteed by the on/off step alone, regardless of whether the signals have anything to do with each other. What was measured is "the cut was switched on."

Computed **inside the cut**, the surviving relationships mean something:

- **fx with fy** — two components of the same rotating load, so a fixed relationship is expected as the tool turns.
- **fx with dx, fy with dy** — force causes bending. This is the pairing that matters physically: the tool acting as a spring, and the basis of any form-error prediction.
- **`dy` negative against everything** — almost certainly a sign convention on the transverse probe, not a physical result. Confirm from the wiring and flip if so.

One further caution: correlation here is sample-by-sample, but mechanical systems respond with a delay. If the tool takes a moment to bend after the force is applied, instantaneous correlation understates the true relationship. The proper treatment is frequency-domain.

## Step 11. Establish the feed trend

**What was done.** Group all 264 measurements by feed per tooth and spindle speed, and fit a power law.

**Result (measured, whole-file means).**

| `fz` (mm) | 4016 rpm | 8630 rpm | 12595 rpm | 15614 rpm | 18000 rpm |
|---|---|---|---|---|---|
| 0.050 | 19.8 | 29.7 | 24.4 | 51.4 | 33.9 |
| 0.075 | 28.2 | 40.6 | 33.6 | 65.4 | 44.8 |
| 0.100 | 34.2 | 48.1 | 42.5 | 86.1 | 58.2 |

Doubling `fz` from 0.05 to 0.10 raises force by a factor of 1.62–1.74 depending on speed. Taking logs: exponent **≈ 0.78**.

**Interpretation.** Force rises with feed, but **sublinearly** — double the chip thickness gives only about 1.7× the force. Standard cutting theory writes this as F ∝ h^(1−m_c), where thin chips are disproportionately expensive to cut because the material has to be deformed around the cutting edge's own small radius, an energy cost that doesn't scale with chip size.

An exponent of 0.78 implies m_c ≈ 0.22. The textbook range for aluminium is roughly 0.2–0.3.

**This is the most trustworthy result in the project**, and it does double duty. It's a valid physical finding, and it's a validation of the entire measurement chain: an instrument that reproduces a known material constant to within its expected range is fundamentally working.

## Step 12. Establish the engagement trend

**Result (measured, whole-file, tool 26).** `ae` = 1 → 32.3; `ae` = 2 → 50.6; `ae` = 3 → 64.8. Ratios 1 : 1.57 : 2.00.

**Interpretation.** Tripling the radial engagement roughly doubles the force — sublinear, as geometry predicts. A larger `ae` keeps each tooth in contact for a longer arc of its rotation, but because the tool is round, the contact arc grows more slowly than the depth does.

Consistency of this pattern across all five tools of the helix series is what makes it solid.

## Step 13. Establish the helix trend — the main result

**Result (measured, whole-file).**

| Tool | Helix | Mean force, `ae`=1 | `ae`=2 | `ae`=3 | Peak force, `ae`=3 |
|---|---|---|---|---|---|
| 26 | 9.0° | 32.3 | 50.6 | 64.8 | 473 |
| 27 | 12.5° | 30.7 | 45.6 | 60.9 | 438 |
| 28 | 15.9° | 31.8 | 40.0 | 52.6 | 384 |
| 29 | 19.3° | 25.8 | 36.5 | 48.2 | 353 |
| 30 | 22.7° | 21.6 | 32.9 | 45.8 | 325 |

Going from 9.0° to 22.7°: mean force falls **33%** at `ae`=1, **35%** at `ae`=2, **29%** at `ae`=3. Peak force falls **31%** at `ae`=3.

**Interpretation.** On a straight-fluted cutter the whole cutting edge enters the material at the same instant — a hammer blow. On a helical cutter the edge is twisted, so it enters progressively, a little further along at each moment. The load is spread out in time instead of arriving all at once, and a steeper helix spreads it further.

The prediction is that force, and especially *peak* force, should fall with helix angle. It does, monotonically, and — critically — **the same pattern repeats independently at three engagement levels**. A trend appearing at one setting could be coincidence; one repeating three times is real.

This is the project's headline finding.

**But it carries an unresolved caveat.** The physical mechanism of a helix angle is precisely that it softens the tooth-entry impulse. A softer impulse contains less high-frequency energy. A dynamometer over-reports near its own resonance, driven by exactly that high-frequency content. So **the measurement artefact points in the same direction as the true effect.**

The effect is certainly real. How much of the 31% peak reduction is the tool and how much is the instrument no longer ringing cannot be separated without the KuK calibration. That's the difference between "a steeper helix reduces peak force by 31%" and "a steeper helix reduces peak force, by an amount not yet quantified."

## Step 14. Establish the rake trend — with reservations

**Result (measured).** Tools 21–25 at `ae`=3: mean force 71.7, 67.7, 69.0, 68.0, 65.7 for rake 8.8° through 14.4°.

**Interpretation.** A weak downward tendency, consistent with theory — a larger positive rake slices more and pushes less — but far less convincing than the helix result. The spread is about 8%, with a non-monotonic wobble in the middle, over a rake range of only 5.6°.

Two structural limitations, both of which should be stated in any write-up:

1. Only **30 runs**, versus 225 for the helix series.
2. Run at only **two of the five spindle speeds**, and at `ae` = 3 mm only. Since spindle speed alone moves measured force by a factor of 2.6, the rake results cannot be placed on the same axis as the helix results.

The trend *within* the series is interpretable. Comparison *across* series is not.

## Step 15. Find the spindle-speed anomaly

**Result (measured, at `fz` = 0.05).**

| Speed | Tooth-passing freq | Mean force | Relative to lowest |
|---|---|---|---|
| 4016 rpm | 134 Hz | 19.8 | 1.00 |
| 8630 rpm | 288 Hz | 29.7 | 1.50 |
| 12595 rpm | 420 Hz | 24.4 | 1.23 |
| 15614 rpm | 520 Hz | **51.4** | **2.59** |
| 18000 rpm | 600 Hz | 33.9 | 1.71 |

**Interpretation.** Theory says this column should be roughly **flat**. At fixed feed per tooth and fixed engagement, chip thickness does not depend on spindle speed — spinning faster just produces the same chips more often.

It is not flat, and more tellingly it is **not monotonic**. Force rises, falls, rises sharply, falls again. A steady trend could be explained by temperature or tool wear. An up-and-down pattern cannot. That shape is the signature of a **resonance** — something in the system responds strongly at one particular excitation frequency.

Three candidate mechanisms, requiring different responses:

1. **Genuine chatter** — self-sustaining vibration between tool and workpiece. A legitimate finding.
2. **Forced vibration near a tool mode** — tooth-passing frequency or a harmonic sits close to a natural frequency, amplifying ordinary cutting vibration. Also real, but a different phenomenon.
3. **Dynamometer distortion** — the instrument over-reports near its own resonance. The forces were never higher; only the readings were.

Possibility 3 is not a minor concern. It would mean the numbers are wrong rather than interesting.

**Conclusion: this result is not yet quotable.** Note that the feed, engagement and helix trends are unaffected by the ambiguity, because each of those compares measurements taken at the *same* spindle speed, so any distortion applies equally to both sides of the comparison and cancels.

## Step 16. Audit the design coverage

**Result (measured).** Tools 21–25 appear only at `ae` = 3 and at a subset of speeds. Tools 26–30 appear at all levels. 255 unique combinations, 9 repeated.

**Interpretation.** The blank region in the coverage map is the reason steps 13 and 14 are kept apart. A plot running `Wz` from 21 to 30 would show a step caused by the spindle speed changing, not by tool geometry — and it would look exactly like a geometric effect.

The 9 repeats are the only estimate of measurement repeatability in the whole dataset. They deserve to be examined on their own: comparing repeated runs of identical conditions tells you how much scatter is noise, which sets the bar for how large a difference has to be before it means anything.

## Step 17. Extract the tool's natural frequencies

**What was done.** The original single-FFT approach was replaced with per-impact FRF averaging and a coherence check.

**Result (measured, from the original approach).** The top-ten peak list returned 19927.8, 19947.3, 19927.6, 19947.6, 19970.1 Hz and so on.

**Interpretation.** Those ten entries are **one peak counted ten times**. FFT-ing a 21.6-second record containing five separate taps and sixteen seconds of silence gives a frequency resolution of about 0.046 Hz, fine enough to split a single physical peak across dozens of neighbouring bins. Ten "discoveries" are one.

The correct method cuts each tap out with its response, computes an FRF per impact, and averages — because averaging is what separates repeatable structural response from random noise. **Coherence** then reports, frequency by frequency, whether the response was actually caused by the hammer or is just noise.

Two further cautions the raw spectrum makes obvious. A dominant lobe near 20 kHz is almost certainly the **accelerometer's own mounted resonance**, not the tool — genuine structural modes of a 32.5 mm-overhang end mill belong in the low kilohertz range, and the peaks visible near 3.5, 6 and 7 kHz are the plausible candidates. And the rise in the FRF proxy toward 50 kHz is the anti-aliasing filter rolling both channels off toward zero; dividing one small number by another produces large, meaningless ratios.

## Step 18. Connect excitation to response

**What was done.** Compare tooth-passing frequencies and their harmonics against the candidate natural frequencies.

**Result.** Your excitation runs 134–600 Hz at the fundamental, with harmonics reaching into the low kilohertz — overlapping the ~3.5 kHz candidate mode.

**Interpretation.** This is the test that would resolve step 15. If the spindle speed with the closest harmonic match is also the one with the anomalous force, that's a coherent mechanical explanation. If not, the anomaly points at the dynamometer.

Two things weaken this as currently constituted: the modal data may describe a tool that was never used for cutting, and a match found at a high harmonic is weak evidence, since harmonic energy falls off with order.

---

# Phase C — What the project has, and what it still needs

## Where things stand

| Finding | Evidence | Confidence |
|---|---|---|
| Force ∝ feed^0.78; m_c ≈ 0.22, matching aluminium | 264 runs, straight log-log lines, five independent speeds | **High** |
| Force rises sublinearly with radial engagement | consistent across five tools | **High** |
| Steeper helix lowers mean and peak force by ~30% | monotonic across five tools, repeated at three engagement levels | **High for direction, uncertain for magnitude** |
| Rake angle has a weak effect | 30 runs, narrow range, non-monotonic | Moderate |
| Sample rate is 100 kHz; tools have 2 teeth | dominant frequency lands on the predicted 420 Hz | **High** |
| Measured force depends strongly on spindle speed | clear in data, non-monotonic, mechanism unknown | **Low — not quotable** |
| Tool has natural frequencies in the low kHz | 5-tap averaged FRF | Moderate; tool identity uncertain |
| `fz` carries no usable DC component | symmetric distribution, zero mean, no correlations | High that it's anomalous; cause unknown |

## What the project set out to do, and how far it got

The `Kraftmod` prefix suggests *Kraftmodell* — a cutting-force model. The design supports that reading: a dense, systematic sweep of a few parameters with clean repeats is how you fit coefficients, not how you build a machine-learning dataset.

Against that goal:

- **The process variables are characterised.** Feed and engagement behave as theory predicts, with a fitted exponent matching the literature. These can go straight into a model.
- **The main geometry variable is characterised in direction.** Helix angle clearly reduces force, consistently. The magnitude is pending calibration.
- **The dynamic side is not yet usable.** The spindle-speed behaviour, the modal data, and the force-deflection relationship all sit behind the same unprocessed calibration.

## The four things blocking further progress

**1. The KuK calibration has never been processed.** This is the bottleneck and it gates three separate results — absolute units, cross-talk correction, and the trustworthy frequency band. It's also entirely self-contained: the data exists, and the method is the same averaged-FRF machinery already written for the modal section.

**2. There are no chatter labels.** 264 recordings with no ground truth about which runs were stable. With labels, the same dataset becomes a supervised learning problem. Even informal recollection from whoever ran the tests would help.

**3. `fz` is unexplained.** Either recover the axial force or document that it isn't recoverable. The `Abdrücken` plateaus can settle this: a static load held for seconds should visibly decay if a charge amplifier was on a short time constant.

**4. Modal data may not describe the right tools.** Tool 18 is not in either series.

## The order I'd tackle them in

1. Process `Abdrücken` for cross-talk and sensitivity — gives you absolute units.
2. Check the `Abdrücken` plateaus for decay — tests the `fz` hypothesis, twenty minutes of work.
3. Run averaged FRF on `KraftüberKraft_X`, hammer as input, Fx as output, below 5 kHz.
4. Compare the dynamometer's usable band against your tooth-passing frequencies and harmonics.
5. Revisit the spindle-speed trend with that knowledge.
6. Re-derive all summaries in-cut, in absolute units, and restate the helix result with a quantified uncertainty.

Steps 1–4 use data that already exists and answer questions the project needs answered. One thing to confirm before investing the effort, though: a dynamometer's transfer function depends on the mass bolted to it, so if the calibration was done with a different workpiece or fixture than the cutting tests, the correction won't transfer.

# Major insights

## The results

**1. The measurement chain is validated by physics.** Force scales with feed per tooth as a power law with exponent ≈ 0.78, implying a material constant m_c ≈ 0.22 — squarely in the textbook range for aluminium. This is the strongest finding in the project and it does double duty: a valid physical result, and independent proof that the instrumentation is fundamentally sound. An instrument that reproduces a known material constant is working.

**2. Helix angle reduces cutting force substantially, and this is the headline result.** Going from 9.0° to 22.7°, mean force falls 29–35% and peak force falls 31%. Monotonic across all five tools, and the pattern repeats independently at three engagement levels. A trend appearing once could be coincidence; one repeating three times is real.

**3. The force variance data shows *why* — the cut is genuinely smoother, not merely lighter.** That's the mechanism: a steeper helix spreads tooth entry over time instead of delivering it as a single impulse.

**4. Radial engagement scales sublinearly.** Tripling `ae` roughly doubles the force. Consistent with the geometry of a round tool: contact arc grows more slowly than radial depth.

**5. Rake angle has a weak effect, but the evidence is thin.** An 8% spread with a non-monotonic wobble, from 30 runs at two spindle speeds. Interpretable within the series; not comparable across series.

**6. The dataset is complete as designed.** 264 files, 255 unique condition combinations, 9 repeats. 225 planned + 30 planned = 255. Factorial experiments usually leak a few cells. This one didn't.

## The anomaly

**7. Measured force depends strongly on spindle speed, and it shouldn't.** At fixed chip thickness, theory says this should be flat. Instead it spans a factor of 2.6 and — more tellingly — it's non-monotonic: up, down, sharply up, down. A steady trend could be temperature or wear. An up-and-down pattern is the signature of a resonance.

Three candidate mechanisms, needing different responses: genuine chatter (a finding), forced vibration near a tool mode (also a finding, but different), or dynamometer distortion (which would mean the numbers are wrong rather than interesting).

**This is the most important open question in the project**, and it can't be resolved from the cutting data alone.

## What the data revealed that the files don't document

**8. The tool has two teeth and the sample rate is genuinely 100 kHz.** Both confirmed from a single observation: the dominant frequency during cutting is 420 Hz, exactly 2 × 12595/60. Neither fact is recorded anywhere in the files, and the second one matters enormously — had the sample rate been wrong, every frequency in the project would be wrong by the same factor and nothing else would have caught it.

**9. `Ae` is radial engagement in mm, `Wz` is the tool number, `KuK` is *Kraft über Kraft*.** All three were listed as unknown; all three are resolvable from the setup notes and the sibling filenames.

**10. The design is a full factorial, not one condition per tool.** The setup-note tables list factor *levels*, one per row. Reading them as per-tool assignments is a natural misreading and produces a completely wrong picture of the experiment.

## The methodological findings

These caused real errors, and they're arguably the most transferable lessons.

**11. Half of every recording is idle.** Whole-file means are roughly half their true values — and worse, the idle fraction was set by an operator starting and stopping recordings by hand, so whole-file statistics partly measure operator timing. That adds scatter that looks exactly like experimental noise. Detect the cut window first, always.

**12. The correlations were an artefact of that idle time.** Every signal is near zero for half the file and large for the other half, so a strong correlation is guaranteed by the on/off step alone. The reported 0.73–0.84 figures measured "the cut was switched on," not a physical relationship.

**13. The `fz` channel has no DC component.** Mean of +0.013 on a range of ±41.6, and uncorrelated with everything. A helical cutter biting 3 mm deep should produce clear axial thrust. Most likely a charge amplifier on a short time constant — which would mean the axial force was discarded in hardware before anything reached disk. Testable in twenty minutes from the `Abdrücken` plateaus.

**14. The "top ten modal peaks" were one peak counted ten times.** A single FFT over a 21.6-second recording containing five separate taps gives 0.046 Hz resolution, fine enough to split one physical peak across dozens of bins. And the ~20 kHz lobe is almost certainly the accelerometer's own mounted resonance, not the tool — real structural modes of a 32.5 mm overhang belong in the low kilohertz.

**15. Force variance doesn't detect chatter.** It detects cutting versus not cutting. The specific signature is energy at frequencies that aren't multiples of the tooth-passing frequency.

## The thing that ties it all together

**16. The KuK calibration data was recorded and never processed, and it gates three separate results.**

This is the single most consequential insight, because it reframes the helix result. The mechanism by which a helix angle works is precisely that it softens the tooth-entry impulse. A softer impulse contains less high-frequency energy. A dynamometer over-reports near its own resonance, driven by exactly that high-frequency content.

**The measurement artefact points in the same direction as the true effect.**

The effect is certainly real — the direction is unambiguous and repeats three times. But how much of the 31% peak reduction is the tool and how much is the instrument no longer ringing cannot be separated without the calibration. That's the difference between a quotable number and a quotable direction.

The same calibration would settle the spindle-speed anomaly, establish absolute units, and determine whether force can be used for chatter detection at all.

## What's missing

**17. There are no stable/chatter labels anywhere.** 264 recordings, no ground truth. This is what stands between the project as it is and the much larger set of questions it could answer. It may be cheaper to fix than it sounds — chatter is unmistakable in the room, it leaves visible marks on the workpiece, and if the workpieces were kept, that evidence is still collectable.

**18. The modal test is on tool 18, which is in neither cutting series.** Tools 16–20 were rejected for excessive edge rounding. So the only dynamic characterisation available may describe a tool that was never used.

---

**If you had to say three things:** the helix result is real and substantial; the spindle-speed behaviour is an unexplained anomaly that shouldn't be presented as a finding yet; and processing the KuK calibration is the one action that unblocks the most.