# Can a Neural Network Feel a Milling Tool Bend?

### This blog is about predicting tool deflection from cutting forces, comparing from a simple FIR filter to Transformers and State-Space Models

<!--
🖼️ IMAGE HINT (hero image, optional):
A nice photo of the milling setup / tool / spindle, OR a cropped version of the
"measured vs predicted dx/dy" plot from the hybrid model (v3, cell 107-108 area).
Something eye-catching that says "signals + machine".
-->
![Hero image](images/hero.png)

> **TL;DR:** Tool deflection in milling is **not** a static reaction to force. It's a *dynamic* echo of the last few milliseconds of cutting. Once you give a model about **3 ms of force history**, a plain linear FIR filter with **1,200 parameters** already gets you to **R² ≈ 0.96** on real measurements. Bigger deep-learning models squeeze out a bit more. The best result came from a **hybrid: a linear FIR backbone plus a small TCN that only learns what the FIR misses** (test R² **0.978 / 0.980** for dx / dy). And training on simulated data first didn't help on real data. It actually hurt.

---

## 📚 Table of Contents

- [Can a Neural Network Feel a Milling Tool Bend?](#can-a-neural-network-feel-a-milling-tool-bend)
    - [This blog is about predicting tool deflection from cutting forces, comparing from a simple FIR filter to Transformers and State-Space Models](#this-blog-is-about-predicting-tool-deflection-from-cutting-forces-comparing-from-a-simple-fir-filter-to-transformers-and-state-space-models)
  - [📚 Table of Contents](#-table-of-contents)
  - [🌱 Why I'm doing this](#-why-im-doing-this)
  - [🎯 The problem in one picture](#-the-problem-in-one-picture)
  - [📦 The data](#-the-data)
    - [1. Simulated data (`simulation/simulated_data/`)](#1-simulated-data-simulationsimulated_data)
    - [2. Real measurements (`Neue Versuchsreihe/Messungen/`)](#2-real-measurements-neue-versuchsreihemessungen)
  - [🧪 How I set things up](#-how-i-set-things-up)
  - [🧸 Chapter 1: The simulation sandbox (v2 notebook)](#-chapter-1-the-simulation-sandbox-v2-notebook)
    - [Step 1: Does history even matter?](#step-1-does-history-even-matter)
    - [Step 2: How much history is good history?](#step-2-how-much-history-is-good-history)
    - [Step 3: Deep models on simulation](#step-3-deep-models-on-simulation)
  - [🔩 Chapter 2: Real measurements, where things get honest (v3 notebook)](#-chapter-2-real-measurements-where-things-get-honest-v3-notebook)
    - [Static vs FIR on real data](#static-vs-fir-on-real-data)
    - [How much history on real data?](#how-much-history-on-real-data)
    - [Looking inside the filter: it's an impulse response](#looking-inside-the-filter-its-an-impulse-response)
    - [Sanity check: is it really the history, or just more parameters?](#sanity-check-is-it-really-the-history-or-just-more-parameters)
    - [What's left over?](#whats-left-over)
  - [🧠 Chapter 3: Bringing in deep learning](#-chapter-3-bringing-in-deep-learning)
    - [The contenders](#the-contenders)
    - [Results on real data (test set)](#results-on-real-data-test-set)
    - [Reading between the numbers](#reading-between-the-numbers)
  - [🧩 Chapter 4: The hybrid, physics first and neural network second](#-chapter-4-the-hybrid-physics-first-and-neural-network-second)
    - [Result](#result)
    - [How non-linear is this problem?](#how-non-linear-is-this-problem)
  - [🎛️ Chapter 5: Tuning the TCN with Optuna](#️-chapter-5-tuning-the-tcn-with-optuna)
    - [Retraining the tuned TCN with 3 seeds](#retraining-the-tuned-tcn-with-3-seeds)
  - [🌉 Chapter 6: Sim-to-Real, the experiment that humbled me](#-chapter-6-sim-to-real-the-experiment-that-humbled-me)
    - [What happened?](#what-happened)
  - [🏆 The big comparison table](#-the-big-comparison-table)
  - [💡 What I learned](#-what-i-learned)
    - [About the physics](#about-the-physics)
    - [About modelling](#about-modelling)
    - [About doing ML on time series](#about-doing-ml-on-time-series)
  - [❓ Open questions and what's next](#-open-questions-and-whats-next)
  - [🗂️ Repository structure and how to run](#️-repository-structure-and-how-to-run)
    - [Requirements](#requirements)
    - [Running](#running)
  - [⚠️ Known quirks and honest caveats](#️-known-quirks-and-honest-caveats)
  - [📖 References](#-references)

---

## 🌱 Why I'm doing this

When a milling tool cuts metal, it bends. Not a lot, usually just a few micrometres, but enough to matter. That tiny bend becomes surface error, dimensional inaccuracy and chatter marks, and sometimes a scrapped part.

Measuring deflection directly during production is hard and expensive. Measuring **cutting forces** is much more common, since force dynamometers and spindle-integrated sensors exist. So the natural question is:

> **If I know the forces acting on the tool, can I predict how much the tool is bending, sample by sample, in real time?**

This is my attempt at answering that. It started as "let me explore this dataset" and turned into a full tour of time-series modelling. I begin with the simplest linear model possible and work my way up through TCNs, LSTMs, Transformers, S4D state-space models and a hybrid physics + neural network approach. I also run a sim-to-real transfer experiment.



---

## 🎯 The problem in one picture

The inputs are two force signals, the outputs are two deflection signals, and everything is a time series:

```
        Inputs (measured)                     Outputs (what we want)
   ┌──────────────────────────┐           ┌──────────────────────────┐
   │  Fx(t)  cutting force X  │  ──────▶  │  dx(t)  tool deflection X │
   │  Fy(t)  cutting force Y  │   model   │  dy(t)  tool deflection Y │
   └──────────────────────────┘           └──────────────────────────┘
```

The catch is that **dx(t) does not depend only on F(t)**. The tool has mass, stiffness and damping. When a tooth hits the material, the tool doesn't jump to its new position. It *rings*, overshoots and settles. So the deflection right now is shaped by the forces from *a little while ago* too.

Physically it's the good old mass-spring-damper:

$$m\ddot{q} + c\dot{q} + kq = F(t)$$

Every model in this project is basically a different answer to *how much history to remember, and how to remember it.*

Two more details that turned out to matter:
- **Both** Fx and Fy influence **both** dx and dy (cross-coupling). That gives a 2×2 MIMO system, not two independent channels.
- The model must be **causal**. To predict deflection at time *t*, it may only use forces at or before *t*. No peeking into the future.

<!--
🖼️ IMAGE HINT (optional):
A simple hand-drawn or diagram image of force → tool → deflection, or the
mass-spring-damper sketch. If you have the image you pasted in the v3 notebook
"Convolution Logic" markdown cell (cell 20), it fits nicely here.
-->
![Concept: force history to deflection](images/concept_force_to_deflection.png)

---

## 📦 The data

I worked with two datasets.

### 1. Simulated data (`simulation/simulated_data/`)

| Property | Value |
|---|---|
| Samples | 4,500 |
| Sampling rate | 30 kHz |
| Duration | 0.15 s |
| Channels | Fx, Fy, Fz → dx, dy, dz (only x/y used) |

Generated by a simulation, so it's clean and noise-free and represents an "ideal world" version of the process.

### 2. Real measurements (`Neue Versuchsreihe/Messungen/`)

The file is `Kraftmod_fz0,05_Drehzahl12595_Ae1_Wz26_V1_filtered.npz`.

| Property | Value |
|---|---|
| Samples | 512,348 |
| Sampling rate | **100 kHz** |
| Duration | ~5.12 s |
| Feed per tooth (fz) | 0.05 mm |
| Spindle speed | 12,595 rpm (≈ 210 Hz, one revolution ≈ **4.76 ms**) |
| Radial depth of cut (ae) | 1 mm |
| Tool | Wz26 <!-- ✏️ confirm: "Wz" = Werkzeug / tool ID? --> |
| Channels | t, fx, fy, dx, dy (already filtered) |

<!-- ✏️ Confirm the deflection unit. The sim-to-real code converts real D with ×1e-3 to match the simulation, which suggests µm (real) vs mm (sim). -->

The real signal has idle sections before and after the actual cut. Only the **active cutting region** (≈ 1.33 s → 3.81 s) is used for modelling.

---

## 🧪 How I set things up 

Time-series ML has a nasty habit of looking amazing because of data leakage. I tried hard to avoid that.

**1. Trim to the cut.** I compute the force magnitude and keep only the region where it exceeds 10% of its maximum. Idle noise has nothing to teach.

**2. Chronological split, no shuffling.**

| Block | Fraction | Real data (time) | Real data (samples) |
|---|---|---|---|
| Train | 70% | 1.33 s → 3.06 s | 173,450 |
| Validation | 10% | 3.06 s → 3.31 s | 24,478 |
| Test | 20% | 3.31 s → 3.81 s | 49,259 |

**3. Purge gaps.** Between train/val and val/test I drop a gap of **3 ms** (the model's history window). Without this, the first validation sample would "see" training forces in its history window, which is a subtle form of leakage.

**4. Scale using training data only.** The mean and std for normalisation come only from the train block. Val and test never influence the scaler.

**5. Metrics.** For each output channel (dx, dy) I report:
- **R²**: how much variance is explained (1.0 = perfect)
- **RMSE**: in physical units
- **NRMSE** = RMSE / std(target): a scale-free error, so 0.15 means "error is 15% of the signal's typical swing"

<!--
🖼️ IMAGE HINT:
v3 notebook, cell 14 → the |F| magnitude plot over time with red/green/orange
shaded train/val/test blocks. (v2 cell 16 is the same thing for simulation; you
can put both side by side if you want.)
-->
![Train / validation / test split on the force magnitude](images/data_split_real.png)

<!--
🖼️ IMAGE HINT:
v3 notebook, cell 15 → zoomed |F| over the first 10 ms. Shows the periodic
tooth-engagement pattern. Good for giving readers a feel for the signal.
-->
![Zoom into 10 ms of cutting force](images/force_zoom_10ms.png)

---

## 🧸 Chapter 1: The simulation sandbox (v2 notebook)

Before touching real data, I wanted a playground where I could check that my pipeline works and build intuition.

### Step 1: Does history even matter?

The simplest possible model maps each output to a weighted sum of the inputs at time *t* only. I call this the **static** model (window = 1 sample).

Then I gave the model a **3 ms window of force history** and fitted it with ridge regression. This is a **FIR (Finite Impulse Response) filter**:

$$d[n] = \sum_{k=0}^{W-1} h[k]\, F[n-k]$$

| Model (simulation) | Data | R² dx | R² dy | NRMSE dx | NRMSE dy |
|---|---|---|---|---|---|
| Static (W = 1) | test | 0.8532 | 0.9665 | 0.3832 | 0.1832 |
| **FIR 3 ms (W = 90)** | test | **1.0000** | **1.0000** | **0.0003** | **0.0005** |

Adding history took the error to practically zero. That told me two things:
1. History matters a lot.
2. The **simulation is essentially a linear time-invariant system**. A linear filter fits it perfectly. Keep that in mind, because it comes back in Chapter 6.

<!--
🖼️ IMAGE HINT:
v2 notebook, cell 26 → the two small plots of "dx true vs predicted" and
"dy true vs predicted" with the FIR (0.001-0.003 s zoom). They overlap almost perfectly.
-->
![Simulation: FIR prediction vs truth](images/sim_fir_true_vs_pred.png)

### Step 2: How much history is good history?

I swept the window length and scored on validation:

| Window | Samples | NRMSE dx | NRMSE dy |
|---|---|---|---|
| 0.05 ms | 2 | 0.2609 | 0.1654 |
| 0.25 ms | 8 | 0.1119 | 0.0755 |
| 1 ms | 30 | 0.0291 | 0.0266 |
| 2 ms | 60 | 0.0077 | 0.0069 |
| **3 ms** | **90** | **0.0004** | **0.0005** |
| 6 ms | 180 | 0.0006 | 0.0006 |
| 8 ms | 240 | 0.0006 | 0.0006 |

There's a clear knee at **3 ms**. Beyond that, extra history just adds parameters without adding information.

<!--
🖼️ IMAGE HINT:
v2 notebook, cell 32 → NRMSE vs window length (ms) plot, dx and dy lines.
-->
![Simulation: NRMSE vs history window](images/sim_window_sweep.png)

### Step 3: Deep models on simulation

I also trained FIR (via gradient descent this time), TCN and S4D-SSM in PyTorch:

| Model | Params | Test R² dx | Test R² dy | Test NRMSE dx | Test NRMSE dy | Train time |
|---|---|---|---|---|---|---|
| FIR (gradient) | 1,200 | 0.99996 | 0.99995 | 0.0064 | 0.0071 | 101 s |
| **TCN** | 37,794 | **0.99997** | **0.99998** | **0.0056** | **0.0045** | 193 s |
| SSM (S4D) | 13,026 | 0.99983 | 0.99991 | 0.0132 | 0.0097 | 268 s |

Everything is near-perfect. On a clean, linear simulated system, **the architecture barely matters**. Simulation was a good unit test for the pipeline, but a poor benchmark for comparing models.

<!--
🖼️ IMAGE HINT:
v2 notebook, cell 76 → "Validation NRMSE - All Models" (FIR, TCN, SSM curves over epochs).
-->
![Simulation: validation curves for all models](images/sim_val_curves_all.png)

---

## 🔩 Chapter 2: Real measurements, where things get honest (v3 notebook)

Now the real thing: 100 kHz, half a million samples, real sensor noise and real machine dynamics.

### Static vs FIR on real data

| Model (real) | Data | R² dx | R² dy | NRMSE dx | NRMSE dy |
|---|---|---|---|---|---|
| Static (W = 1) | test | 0.6464 | 0.6808 | 0.5946 | 0.5650 |
| **FIR 3 ms (W = 300)** | test | **0.9606** | **0.9695** | **0.1984** | **0.1746** |

This is the most important result in the whole project, so here it is in words:

> **Knowing only the current force explains about 65% of the deflection. Adding 3 ms of force history jumps that to about 96%, using a purely linear model.**

The gap from 0.65 to 0.96 *is* the tool's dynamics: inertia, damping and vibration that keeps going after the force changes.

<!--
🖼️ IMAGE HINT:
v3 notebook, cell 24 → "dx true vs predicted" and "dy true vs predicted" for the
ridge FIR on real data (2.001-2.003 s zoom). Shows a decent but not perfect fit.
-->
![Real data: ridge FIR prediction vs measurement](images/real_fir_true_vs_pred.png)

### How much history on real data?

| Window | Samples | R² dx | R² dy | NRMSE dx | NRMSE dy |
|---|---|---|---|---|---|
| 0.05 ms | 5 | 0.8202 | 0.7990 | 0.4241 | 0.4483 |
| 0.25 ms | 25 | 0.8577 | 0.8710 | 0.3773 | 0.3592 |
| 1 ms | 100 | 0.9428 | 0.9504 | 0.2391 | 0.2228 |
| 2 ms | 200 | 0.9583 | 0.9773 | 0.2042 | 0.1506 |
| **3 ms** | **300** | **0.9624** | **0.9805** | **0.1939** | **0.1396** |
| 6 ms | 600 | 0.9679 | 0.9853 | 0.1792 | 0.1212 |
| 7 ms | 700 | 0.9684 | 0.9858 | 0.1778 | 0.1193 |
| 8 ms | 800 | 0.9686 | 0.9861 | 0.1773 | 0.1178 |

Unlike the simulation, there's no sharp cut-off. Longer windows keep helping a little. Still, **most of the gain arrives by 1 to 3 ms**, and from 3 ms to 8 ms I pay 2.7× more parameters for roughly half a percent of R². I kept **3 ms** as the working window, which is about **0.63 of a spindle revolution**.

<!--
🖼️ IMAGE HINT:
v3 notebook, cell 30 → NRMSE vs window (ms) for real data. Put it right next to the
simulation one if you can, because the contrast (sharp knee vs. slow decline) is a nice visual.
-->
![Real data: NRMSE vs history window](images/real_window_sweep.png)

### Looking inside the filter: it's an impulse response

This is the part I enjoyed most. FIR weights aren't just black-box numbers. **They are the system's impulse response.** If you tapped the tool with a hammer and recorded how it rings, you'd measure something very similar. The ridge fit pulled that "hammer tap" response straight out of normal cutting data.

<!--
🖼️ IMAGE HINT:
v3 notebook, cell 33 → the 2×2 grid "h Fx → dx", "h Fy → dx", "h Fx → dy", "h Fy → dy"
over the full 3 ms lag. (Optionally also v2 cell 35 for simulation. The sim kernels are
beautiful clean decaying sinusoids, which is a lovely contrast to the real ones.)
-->
![FIR kernels as impulse responses (real data)](images/real_fir_kernels.png)

<!--
🖼️ IMAGE HINT:
v3 notebook, cell 34 → stem plot of FIR coefficients, zoomed to the first 0.5 ms.
-->
![FIR coefficients, first 0.5 ms](images/real_fir_stem.png)

On the simulation, the kernels are smooth, decaying oscillations, which is exactly what a damped vibrating system should look like. The diagonal terms (Fx→dx, Fy→dy) dominate, while the cross terms are small but non-zero. On real data the kernels are noisier, but the same structure is there.

I also checked the lag between force and deflection with cross-correlation. **Deflection follows force by about 0.05 to 0.07 ms** (Fy→dy: +0.050 ms, Fx→dx: +0.070 ms). It's small, but it's real, and it's a direct fingerprint of inertia.

### Sanity check: is it really the history, or just more parameters?

A sceptic could say: "Your FIR has 600 inputs instead of 2, so of course it fits better." Fair point. So I ran **control experiments**. I kept the real current force and then appended 3 ms of **fake** history:
- **Noise control:** random Gaussian noise as the "history"
- **Shuffled control:** real force values, but randomly permuted in time

| Variant (real, validation) | Inputs | R² dx | R² dy | NRMSE dx | NRMSE dy |
|---|---|---|---|---|---|
| Static (W = 1) | 2 | 0.6758 | 0.6905 | 0.5694 | 0.5563 |
| **Real FIR history (W = 300)** | 600 | **0.9624** | **0.9805** | **0.1939** | **0.1396** |
| Noise history control | 600 | 0.6743 | 0.6893 | 0.5707 | 0.5574 |
| Shuffled history control | 600 | 0.6763 | 0.6895 | 0.5689 | 0.5572 |

With the same number of inputs, the fake history gives **zero improvement**. The gain comes entirely from the *actual temporal order* of the forces, which is the physics. I was happy to see that. 🙂

(The same pattern shows up in simulation: noise 0.83 and shuffled 0.85 vs real history 1.00.)

### What's left over?

I looked at the autocorrelation of the FIR's test residuals. If the model captured everything, the residuals would be white noise. They aren't. There's still structure, which hints that something non-linear or longer-range is left on the table. That was my motivation for trying deep models.

<!--
🖼️ IMAGE HINT:
v3 notebook, cell 43 → ACF plots of residuals for dx and dy (lags 0-100).
-->
![Autocorrelation of FIR residuals (real data)](images/real_fir_residual_acf.png)

---

## 🧠 Chapter 3: Bringing in deep learning

All deep models share the same training loop, so the comparison stays fair:

| Setting | Value |
|---|---|
| Optimiser | AdamW (weight decay 1e-4) |
| LR schedule | OneCycleLR, max LR 1e-3, 10% warm-up |
| Epochs | up to 30, early stopping with patience 8 on val NRMSE |
| Steps / epoch | 150 |
| Batch | 16 random chunks of 4,096 samples |
| Burn-in | the first `min(context, chunk/2)` samples of each chunk are excluded from the loss, so the model isn't punished for predictions it had no history for |
| Loss | MSE on normalised targets |
| Device | Apple Silicon (MPS), PyTorch 2.14 |

### The contenders

**📏 FIR (PyTorch version)** is the same idea as the ridge filter: a single causal `Conv1d` with a 300-tap kernel, trained by gradient descent. It has 1,200 parameters and is the honest baseline.

**🌊 TCN (Temporal Convolutional Network)** stacks causal, *dilated* convolutions (dilations 1, 2, 4, 8, …) with residual connections. Each block doubles how far back the model can see, so 6 blocks with kernel 3 give a receptive field of **253 samples ≈ 2.5 ms**. That is close to the 3 ms the FIR analysis told me I need. Unlike an RNN, it processes all time steps in parallel.

**🔁 LSTM** reads the force signal one step at a time and carries a hidden state forward. It's the classic choice for sequences, but it can't be parallelised over time, so it's slow.

**🔭 Patch Causal Transformer** groups the signal into patches of 16 samples, embeds each patch as a token, and lets a causally-masked Transformer attend to *previous* patches. A small local causal convolution handles detail inside the current patch. The two paths are summed.

**〰️ S4D (Diagonal State-Space Model)** is the one closest to physics. Instead of learning 300 independent filter weights, it learns a compact set of **complex eigenvalues**. The real part means *decay* (damping) and the imaginary part means *oscillation frequency*. From those it *generates* a long convolution kernel, applied efficiently via FFT. Each mode is literally a damped vibration, which is why it's so appealing for this problem.

<!--
🖼️ IMAGE HINT (optional, architecture diagrams):
You pasted several diagrams in the v3 notebook markdown:
  - cell 54/55 → RNN / LSTM diagrams
  - cell 59-62 → TCN / dilated causal conv diagrams
  - cell 71    → state-space diagram
  - cell 82    → Patch Transformer diagram
Pick one per model (or one combined figure) and drop them here.
-->
![TCN dilated causal convolutions](images/arch_tcn.png)
![S4D state-space idea](images/arch_s4d.png)
![Patch Causal Transformer](images/arch_patch_transformer.png)

### Results on real data (test set)

| Model | Params | R² dx | R² dy | NRMSE dx | NRMSE dy | Train time |
|---|---|---|---|---|---|---|
| **TCN** | 37,794 | **0.9622** | **0.9763** | **0.1943** | **0.1541** | 451 s |
| FIR | 1,200 | 0.9552 | 0.9661 | 0.2117 | 0.1840 | 164 s |
| S4D-SSM | 13,026 | 0.9420 | 0.9473 | 0.2409 | 0.2295 | 544 s |
| LSTM | 66,882 | 0.9326 | 0.9640 | 0.2596 | 0.1898 | **1,288 s** |
| Patch Transformer | 169,826 | 0.9154 | 0.9458 | 0.2908 | 0.2329 | 142 s |

<!--
🖼️ IMAGE HINT:
v3 notebook, cell 101 → "Validation NRMSE - All Models" (FIR, TCN, LSTM, Transformer, SSM).
This is one of the key figures of the whole README.
-->
![Real data: validation NRMSE for all models](images/real_val_curves_all.png)

<!--
🖼️ IMAGE HINT:
One "measured vs predicted" plot per model from v3:
  - FIR → cell 92 (or cell 93 for the 3.435-3.440 s window)
  - TCN → cell 95 (second image)
  - LSTM → cell 96 (second image)
  - Transformer → cell 97 (second image)
  - SSM → cell 98 (second image)
A 2-column grid or a collapsible <details> block works well. See the snippet below.
-->

<details>
<summary><b>📈 Click to see measured vs predicted for every model</b></summary>

| FIR | TCN |
|---|---|
| ![FIR measured vs predicted](images/real_pred_fir.png) | ![TCN measured vs predicted](images/real_pred_tcn.png) |

| LSTM | Transformer |
|---|---|
| ![LSTM measured vs predicted](images/real_pred_lstm.png) | ![Transformer measured vs predicted](images/real_pred_transformer.png) |

| S4D-SSM | |
|---|---|
| ![SSM measured vs predicted](images/real_pred_ssm.png) | |

</details>

<details>
<summary><b>📉 Training loss and validation curves per model</b></summary>

<!-- 🖼️ IMAGE HINT: the first image output of each train_summarize_model cell in v3 (cells 91, 95, 96, 97, 98). -->

![FIR training curves](images/train_curve_fir.png)
![TCN training curves](images/train_curve_tcn.png)
![LSTM training curves](images/train_curve_lstm.png)
![Transformer training curves](images/train_curve_transformer.png)
![SSM training curves](images/train_curve_ssm.png)

</details>

### Reading between the numbers

**1. The FIR is a brutally strong baseline.** With 1,200 parameters it's only about 0.7 R² points behind the best deep model, and it beats three of the four deep models on the test set. Most of this problem is linear dynamics.

**2. TCN wins among the pure deep models.** It's the most accurate, the most stable between validation and test, and its built-in receptive field (~2.5 ms) matches the physics I found with the FIR sweep. It encodes the right kind of structure for this problem.

**3. LSTM and S4D look great on validation but drop on test.** Look at the val → test gap:

| Model | Val R² dx | Test R² dx | Drop |
|---|---|---|---|
| TCN | 0.9700 | 0.9622 | −0.008 |
| FIR | 0.9648 | 0.9552 | −0.010 |
| S4D-SSM | 0.9694 | 0.9420 | **−0.027** |
| LSTM | 0.9694 | 0.9326 | **−0.037** |

On validation, TCN, LSTM and SSM are basically tied (≈ 0.969–0.970). On the later test segment, LSTM and SSM lose ground. They seem to fit the specific segment they were tuned on and generalise less well as cutting conditions drift over time. FIR and TCN, with their strong locality bias, hold up better.

**4. The Transformer is fast but weakest.** Patching made it the fastest to train (142 s), but it has the most parameters (170k) and the worst accuracy. Attention over patches is great for long-range relationships, but this problem is dominated by *short* (a few ms), *local* dynamics. That's the wrong inductive bias for this job.

**5. The LSTM is painfully slow.** It took 1,288 s, about 3× the TCN and 8× the FIR, for a worse result. Sequential processing at 100 kHz is expensive.

**6. Parameter count ≠ accuracy.** In ascending order of parameters, the test R² dx goes 0.955 (1.2k), 0.942 (13k), 0.962 (38k), 0.933 (67k), 0.915 (170k). There's no trend. The *right structure* beats *more capacity*.

---

## 🧩 Chapter 4: The hybrid, physics first and neural network second

The FIR captures ~96% of the behaviour, and the residual autocorrelation says there's still something left. So why ask a neural network to relearn the easy 96% from scratch? The idea is to:

1. **Fit the FIR with ridge regression** (closed-form, stable, interpretable) and load it into the model.
2. **Freeze it** and attach a TCN whose last layer starts near zero (weights × 0.01). The TCN learns only the **residual**, i.e. what the linear model gets wrong. A small L2 penalty on the residual output (1e-3) keeps it modest.
3. **Unfreeze everything** and fine-tune jointly at 0.1× the learning rate.

```
                 ┌─────────────── FIR (ridge-initialised, linear dynamics) ───────────────┐
 F(t) history ──▶│                                                                       (+)──▶ d̂(t)
                 └─────────────── TCN residual (learns what FIR misses) ──────────────────┘
```

### Result

| Model | Params | Test R² dx | Test R² dy | Test NRMSE dx | Test NRMSE dy |
|---|---|---|---|---|---|
| FIR alone | 1,200 | 0.9552 | 0.9661 | 0.2117 | 0.1840 |
| TCN alone | 37,794 | 0.9622 | 0.9763 | 0.1943 | 0.1541 |
| **Hybrid FIR + TCN** | 200,178 | **0.9778** | **0.9804** | **0.1490** | **0.1399** |

The hybrid is the **best model in the project**. Compared with the plain TCN, dx error drops by about 23% (NRMSE 0.194 → 0.149).

### How non-linear is this problem?

I measured how much of the hybrid's output variance comes from the neural residual branch:

| | dx | dy |
|---|---|---|
| **Residual (TCN) share of output variance** | **3.3%** | **1.0%** |

Only about 1–3% of the signal comes from the non-linear part. **The force → deflection mapping is about 97–99% linear dynamics.** The neural network acts as a small correction on top of physics, but that small correction is exactly what pushes accuracy from "good" to "best".

I think this is the most useful conclusion of the project: start from a linear model that captures the physics, then let the neural network fix what's left.

<!--
🖼️ IMAGE HINT:
v3 notebook, cell 109 → "Validation NRMSE - Hybrid FIR+TCN" over epochs (stage 1 + stage 2 concatenated).
If you can, mark where stage 2 (unfreezing) starts.
-->
![Hybrid FIR + TCN validation curve](images/hybrid_val_curve.png)

---

## 🎛️ Chapter 5: Tuning the TCN with Optuna

Since TCN was the best standalone architecture, I ran a hyperparameter search with **Optuna**, using a **TPE sampler** (multivariate) and a **Hyperband pruner** that kills hopeless trials early.

**Search space**

| Hyperparameter | Range |
|---|---|
| Learning rate | 1e-4 → 3e-3 (log) |
| Weight decay | 1e-6 → 1e-2 (log) |
| Chunk length | 2048 / 4096 / 8192 |
| Channels | 16 / 32 / 64 |
| Kernel size | 3 / 5 |
| Blocks (depth) | 4 → 7 |
| Dropout | 0.0 → 0.2 |

**Best configuration found**

| Parameter | Value |
|---|---|
| Learning rate | 8.6e-4 |
| Weight decay | 5.4e-6 |
| Chunk length | 2048 |
| Channels | **64** |
| Kernel | **5** |
| Blocks | **7** |
| Dropout | 0.029 |

The optimiser consistently picked the **biggest, deepest TCN with the widest kernel and almost no dropout**. With kernel 5 and 7 blocks, the receptive field is about 1 + 2·4·127 ≈ **1,017 samples ≈ 10 ms**. That fits the window sweep, where longer history kept helping a little on real data.

<!--
🖼️ IMAGE HINT:
v3 notebook, cell 114 → two images: Optuna optimisation history, and parameter importances.
-->
![Optuna optimisation history](images/optuna_history.png)
![Optuna hyperparameter importances](images/optuna_importances.png)

### Retraining the tuned TCN with 3 seeds

To make sure the improvement wasn't a lucky seed, I retrained the best config with seeds 0, 1 and 2:

| Model | Params | Test R² dx | Test R² dy | Test NRMSE dx | Test NRMSE dy |
|---|---|---|---|---|---|
| TCN (default) | 37,794 | 0.9622 | 0.9763 | 0.1943 | 0.1541 |
| **TCN (Optuna, mean ± std over 3 seeds)** | 288,834 | **0.9696 ± 0.0004** | **0.9809 ± 0.0001** | **0.1744 ± 0.0012** | **0.1383 ± 0.0005** |
| Hybrid FIR + TCN | 200,178 | 0.9778 | 0.9804 | 0.1490 | 0.1399 |

Tuning gives a solid and very reproducible improvement (tiny std across seeds). The tuned TCN matches the hybrid on **dy** but is still clearly behind it on **dx**, even with more parameters. The physics-initialised hybrid stays on top.

---

## 🌉 Chapter 6: Sim-to-Real, the experiment that humbled me

This was the experiment I was most excited about. If simulation is cheap and real measurements are expensive, could I:
1. Pretrain a model on simulation,
2. Use it directly on real data (**zero-shot**), or
3. Fine-tune it on **just 50 ms** of real data (about 10 spindle revolutions)?

To be fair, I resampled the real data from 100 kHz to the simulation's 30 kHz, converted units to the simulation's, removed sensor offsets using the idle section before the cut, and kept the **simulation's** scalers, because that's the "language" the pretrained model understands.

Data available for fine-tuning: **train 50 ms / val 12 ms / test 2,419 ms** of real signal.

As a control, I trained the *same* TCN **from scratch** on the same 50 ms of real data.

| Model | R² dx | R² dy | NRMSE dx | NRMSE dy |
|---|---|---|---|---|
| Sim-trained TCN, zero-shot | **−3.88** | **−3.63** | 2.21 | 2.15 |
| Sim-trained TCN + fine-tune on 50 ms real | 0.7848 | 0.9318 | 0.4639 | 0.2611 |
| **TCN from scratch on 50 ms real** | **0.9216** | **0.9614** | **0.2801** | **0.1964** |

<!--
🖼️ IMAGE HINT:
v2 notebook, cell 93 (last image) → measured dx/dy over 3 spindle revolutions with the
three model predictions overlaid. This is THE figure for this chapter.
-->
![Sim-to-real: zero-shot vs fine-tuned vs from scratch](images/sim_to_real_comparison.png)

### What happened?

- **Zero-shot is worse than useless.** A negative R² means predicting the plain mean would have been better. The simulated "physics" doesn't match the real machine's dynamics.
- **Fine-tuning recovers a lot, but…**
- **…training from scratch on the same tiny dataset beats the pretrained model.** Pretraining on simulation was **negative transfer**: the model had to *unlearn* the wrong dynamics before learning the right ones. You can see it in the training logs. The fine-tuned model starts at val NRMSE ~1.05 and only crawls down to ~0.29. The scratch model starts at ~0.41 and reaches ~0.21.

Why? Looking back at Chapter 1, the simulation was a **perfectly linear system** that a FIR could fit with R² = 1.0000. The real system is noisier, has a different impulse response, and has a few percent of non-linearity. The model learned a very specific, very clean set of dynamics, and they were the **wrong** dynamics.

Two takeaways:
1. **Simulation is only as useful as its fidelity.** Before using sim data for pretraining, the simulated impulse response should be validated against the real one, for example with modal/hammer test data.
2. **50 ms of real data is surprisingly powerful.** A from-scratch TCN reached R² 0.92–0.96 from only ~10 spindle revolutions. For practical use, a short calibration cut might be enough.

---

## 🏆 The big comparison table

All real-data results on the held-out **test** block (3.31 s → 3.81 s), sorted by R² dx:

| Rank | Model | Params | R² dx | R² dy | NRMSE dx | NRMSE dy | Train time |
|---|---|---|---|---|---|---|---|
| 🥇 | **Hybrid FIR + TCN** | 200,178 | **0.9778** | 0.9804 | **0.1490** | 0.1399 | (2 stages) |
| 🥈 | TCN (Optuna-tuned, 3-seed mean) | 288,834 | 0.9696 | **0.9809** | 0.1744 | **0.1383** | ~640 s / seed |
| 🥉 | TCN (default) | 37,794 | 0.9622 | 0.9763 | 0.1943 | 0.1541 | 451 s |
| 4 | Ridge FIR 3 ms (closed form) | 1,200 | 0.9606 | 0.9695 | 0.1984 | 0.1746 | < 1 min |
| 5 | FIR (gradient descent) | 1,200 | 0.9552 | 0.9661 | 0.2117 | 0.1840 | 164 s |
| 6 | S4D-SSM | 13,026 | 0.9420 | 0.9473 | 0.2409 | 0.2295 | 544 s |
| 7 | LSTM | 66,882 | 0.9326 | 0.9640 | 0.2596 | 0.1898 | 1,288 s |
| 8 | Patch Causal Transformer | 169,826 | 0.9154 | 0.9458 | 0.2908 | 0.2329 | 142 s |
| — | Static linear (no history) | 4 | 0.6464 | 0.6808 | 0.5946 | 0.5650 | instant |

<!--
🖼️ IMAGE HINT (optional, nice to have):
A bar chart of test R² dx / dy (or NRMSE) per model. v3 cell 100 sets up x/width for one
but doesn't plot it. If you make it, it fits here perfectly.
-->
![Test-set comparison across all models](images/final_comparison_bar.png)

---

## 💡 What I learned

### About the physics
- **Tool deflection is a dynamic response, not a static one.** The jump from R² 0.65 to 0.96 when adding history is the clearest evidence of that.
- **Both Fx and Fy drive both dx and dy.** The cross-coupling terms are small but real.
- **The relevant memory is short:** most of the information sits in the last **1–3 ms**, well under one spindle revolution, with a small tail out to ~8–10 ms.
- **The mapping is ~97–99% linear.** The non-linear part is a small but valuable correction.
- **FIR weights are an impulse response.** They are a physically meaningful object recovered from operational data, not just model parameters.

### About modelling
- **Always build the dumb baseline first.** A 1,200-parameter FIR fitted in seconds embarrassed several deep models.
- **Inductive bias beats parameter count.** TCN's causal, local, dilated structure fits this problem, while the Transformer's long-range attention doesn't.
- **Physics-first hybrids are a sweet spot.** Let the linear model do the heavy lifting and let the network fix what's left.
- **Watch the val → test gap,** not just the validation score. LSTM and SSM looked equal to TCN on validation and weren't on test.
- **Control experiments are cheap and convincing.** The noise and shuffle controls turned "it's better" into "it's better *because of the physics*".
- **Simulation can hurt.** Pretraining on a mismatched simulator gave negative transfer.

### About doing ML on time series
- Chronological splits, purge gaps, train-only scaling, causal padding and burn-in are not optional. Each one closes a leakage door.
- Plotting measured vs predicted in the time domain catches problems a single R² number hides.
- Seeds matter. Report mean ± std.

---

## ❓ Open questions and what's next

These are the things I'm still thinking about (and would love input on):

- **Generalisation across cutting conditions.** Everything here is from *one* cut (fz 0.05, 12,595 rpm, ae 1). The real test is training on some conditions and predicting others. The dataset has more runs, and this is the next step.
- **Which architecture is "right" physically?** What experimental evidence (modal tests, frequency-domain analysis, FRFs) should decide between TCN, S4D and hybrid approaches?
- **S4D initialisation.** The S4 papers stress that initialisation is crucial. Could I initialise the S4D eigenvalues from **measured natural frequencies and damping** of the tool-holder system? That would make it truly physics-informed, and might fix its weaker generalisation.
- **Frequency-domain evaluation.** Do the models reproduce the right spectral peaks (tooth-passing frequency, tool natural frequency), not just low time-domain error?
- **Forecasting.** Can we predict deflection a few milliseconds *ahead*, which would be needed for active compensation?
- **Better sim-to-real.** Calibrate the simulator against the real FIR kernel, or use the simulation only as a regulariser instead of for pretraining.
- **Ablations on the hybrid.** How much comes from the ridge initialisation vs the freeze/unfreeze schedule vs the residual L2 penalty?
- **Real-time feasibility.** FIR and TCN are both causal and cheap at inference time. Can either run on the edge at 100 kHz?

---

## 🗂️ Repository structure and how to run

<!-- ✏️ Adjust names/paths to match your actual repo -->

```
.
├── README.md
├── simulated_dl_miling_experiment_v2.ipynb   # Chapter 1 + 6: simulation, models, sim-to-real
├── dl_miling_experiment_v3.ipynb             # Chapters 2-5: real data, all models, hybrid, Optuna
├── simulation/
│   └── simulated_data/
│       ├── forces.txt
│       ├── deflections.txt
│       └── simulated_force_deflection.csv    # generated by v2 notebook
├── Neue Versuchsreihe/
│   └── Messungen/
│       └── Kraftmod_fz0,05_Drehzahl12595_Ae1_Wz26_V1_filtered.npz
└── images/                                   # figures used in this README
```

### Requirements

```bash
python -m venv venv
source venv/bin/activate
pip install numpy pandas matplotlib scipy scikit-learn statsmodels torch optuna
```

Developed with Python 3.14 and PyTorch 2.14 on Apple Silicon (MPS). CUDA and CPU also work, since the device is picked automatically.

### Running

1. Open `simulated_dl_miling_experiment_v2.ipynb` and run top to bottom for the simulation study. The sim-to-real section at the end needs the real `.npz` file.
2. Open `dl_miling_experiment_v3.ipynb` and run top to bottom for the real-data study.
   - ⚠️ The LSTM takes ~20 minutes and the Optuna study up to ~30 minutes on a laptop.
   - Optuna results are stored in `milling_tcn_v2.db` (SQLite), so the study **resumes** if you rerun it.

<!-- ✏️ Data availability note: is the measurement data shareable? If not, say so here and explain how others can plug in their own .npz with keys t, fx, fy, dx, dy. -->

---

## ⚠️ Known quirks and honest caveats

I'd rather point these out myself than have someone else find them:

- **One cut, one condition.** All real-data numbers come from a single measurement run. They show what's possible, not proof of generalisation.
- **Single seed for most models.** Only the tuned TCN was run with 3 seeds. The other comparisons are single runs, so small differences (e.g. LSTM vs SSM on dy) shouldn't be over-read.
- **Trim function typo in v3.** In `remove_outliers` in the v3 notebook, the magnitude is computed as `np.hypot(F[:, 0], F[:, 0])` (Fx twice) instead of `np.hypot(F[:, 0], F[:, 1])`. So the cut region is detected from **Fx only**. It's harmless in practice here, but worth fixing. (The v2 notebook has it right.)
- **The ridge FIR λ** (= 100) was not tuned. A proper λ sweep might close some of the gap to the deep models.
- **Optuna budget.** HPO trials used very short training (2 epochs × 30 steps) so that many configs could be explored. The best config was then retrained at full budget. The study DB accumulated trials across sessions (trial IDs go beyond 20).
- **Sim-to-real resampling.** Real data was downsampled from 100 kHz → 30 kHz for the transfer experiment, which removes high-frequency content the 100 kHz models could use. Numbers from Chapter 6 are therefore **not directly comparable** with Chapters 2–5.
- **The hybrid has a lot more parameters** (200k) than the FIR or default TCN. Part of its gain may come from capacity. A parameter-matched comparison would be fairer.

---

## 📖 References

- Bai, Kolter & Koltun (2018). *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling* (TCN).
- Gu, Goel & Ré (2022). *Efficiently Modeling Long Sequences with Structured State Spaces* (S4).
- Gu, Gupta, Goel & Ré (2022). *On the Parameterization and Initialization of Diagonal State Space Models* (S4D).
- Nie et al. (2023). *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers* (PatchTST, inspiration for the patch transformer).
- Hochreiter & Schmidhuber (1997). *Long Short-Term Memory*.
- Akiba et al. (2019). *Optuna: A Next-generation Hyperparameter Optimization Framework*.
- PyTorch LSTM docs: https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html
- TCN walkthrough: https://numb3r33.github.io/experiments/deeplearning/math/fastai/tsai/sequencemodelling/2021/12/22/temporal-convolutional-networks.html
- Transfer learning / freezing layers: https://lightning.ai/docs/pytorch/stable/reference/advanced/transfer_learning

---

<p align="center">
  <i>If you work on machining dynamics, time-series modelling or sim-to-real and have thoughts on the open questions above, I'd genuinely love to hear them. Open an issue or reach out.</i>
</p>

<!-- ✏️ Add your name / contact / acknowledgement to the supervising professor & lab here -->