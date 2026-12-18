# Can a Neural Network Feel a Milling Tool Bend?

This blog is about predicting tool deflection from cutting forces, comparing from a simple FIR filter,Convolution networks to Transformers and State-Space Models

> **Abstract:** Milling-tool deflection is a dynamic response to cutting forces, shaped by the machine–tool system and its recent operating history. This project investigates causal models for estimating deflection from measured force signals, comparing linear filters and sequence-learning architectures across simulated and experimental data. The experiments examine the role of temporal context, model structure, and simulation-to-experiment transfer, highlighting the importance of representing system dynamics and validating models under realistic conditions.

<p align="center"><img src="./images/hero.png" align="center" alt="Hero image" width="720"></p>
---


## Contents

- [Can a Neural Network Feel a Milling Tool Bend?](#can-a-neural-network-feel-a-milling-tool-bend)  - [](#)
  - [Contents](#contents)
  - [Project overview](#project-overview)
  - [Problem definition](#problem-definition)
  - [Datasets](#datasets)
    - [Simulated data](#simulated-data)
    - [Experimental measurements](#experimental-measurements)
  - [Methodology](#methodology)
  - [Simulation study](#simulation-study)
    - [Effect of force-history length](#effect-of-force-history-length)
    - [History-window selection](#history-window-selection)
    - [Sequence-model comparison](#sequence-model-comparison)
    - [Predicted and measured simulation results](#predicted-and-measured-simulation-results)
  - [Experimental-data study](#experimental-data-study)
    - [Static and FIR baselines](#static-and-fir-baselines)
    - [History-window analysis](#history-window-analysis)
    - [FIR impulse-response analysis](#fir-impulse-response-analysis)
    - [History-control experiment](#history-control-experiment)
    - [Residual analysis](#residual-analysis)
  - [Deep-learning model evaluation](#deep-learning-model-evaluation)
    - [Model architectures](#model-architectures)
    - [Test-set results](#test-set-results)
    - [Measured and predicted signals](#measured-and-predicted-signals)
    - [Interpretation of results](#interpretation-of-results)
  - [Hybrid FIR and TCN model](#hybrid-fir-and-tcn-model)
    - [Evaluation](#evaluation)
    - [Residual contribution](#residual-contribution)
  - [TCN hyperparameter optimization](#tcn-hyperparameter-optimization)
    - [Three-seed evaluation](#three-seed-evaluation)
  - [Simulation-to-experiment transfer](#simulation-to-experiment-transfer)
    - [Transfer results](#transfer-results)
  - [Overall model comparison](#overall-model-comparison)
  - [(`Neue Versuchsreihe/Messungen/`)](#neue-versuchsreihemessungen)
  - [Repository structure and execution](#repository-structure-and-execution)
    - [Requirements](#requirements)
  - [References](#references)

---

## Project overview

When a milling tool cuts metal, it bends. Not a lot, usually just a few micrometres, but enough to matter. That tiny bend becomes surface error, dimensional inaccuracy and chatter marks, and sometimes a scrapped part.

Measuring deflection directly during production is hard and expensive. Measuring **cutting forces** is much more common, since force dynamometers and spindle-integrated sensors exist. So the natural question is:

> **If we know the forces acting on the tool, can we predict how much the tool is bending, sample by sample, in real time?**

This is my attempt at answering that. It started as an exploration of the dataset and grew into a tour of time-series modelling. I begin with the simplest linear model possible ( hehe the linear regression that I learnt in my Generalized linear model class ) and work up through TCNs, LSTMs, Transformers, S4D state-space models and a hybrid physics + neural network approach. I also run a simulation-to-real transfer experiment for testing if the simulated data can rellaly help us getting reliable data for prediction.

---

## Problem definition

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

<p align="center"><img src="./images/concept_force_to_deflection.png" align="center" alt="Concept: force history to deflection" width="720"></p>

---

## Datasets

I worked with two datasets.

### Simulated data

| Property | Value |
|---|---|
| Samples | 4,500 |
| Sampling rate | 30 kHz |
| Duration | 0.15 s |
| Channels | Fx, Fy, Fz → dx, dy, dz (only x/y used) |

Generated by a simulation, so it's clean and noise-free and represents an "ideal world" version of the process.

### Experimental measurements

The file is `Kraftmod_fz0,05_Drehzahl12595_Ae1_Wz26_V1_filtered.npz`.

| Property | Value |
|---|---|
| Samples | 512,348 |
| Sampling rate | **100 kHz** |
| Duration | ~5.12 s |
| Feed per tooth (fz) | 0.05 mm |
| Spindle speed | 12,595 rpm (≈ 210 Hz, one revolution ≈ **4.76 ms**) |
| Radial depth of cut (ae) | 1 mm |
| Tool | Wz26 <!-- confirm: "Wz" = Werkzeug / tool ID? --> |
| Channels | t, fx, fy, dx, dy (already filtered) |

<!-- Confirm the deflection unit. The sim-to-real code converts real D with ×1e-3 to match the simulation, which suggests µm (real) vs mm (sim). -->

The real signal has idle sections before and after the actual cut. Only the **active cutting region** (≈ 1.33 s → 3.81 s) is used for modelling.

---

## Methodology

Time-series ML can look deceptively good because of data leakage, so I took steps to avoid it.

**1. Trim to the cut.** I compute the force magnitude and keep only the region where it exceeds 10% of its maximum. Idle noise has nothing to teach the model.

**2. Chronological split, no shuffling.**

| Block | Fraction | Real data (time) | Real data (samples) |
|---|---|---|---|
| Train | 70% | 1.33 s → 3.06 s | 173,450 |
| Validation | 10% | 3.06 s → 3.31 s | 24,478 |
| Test | 20% | 3.31 s → 3.81 s | 49,259 |

**3. Purge gaps.** Between train/val and val/test I drop a gap of **3 ms** (the model's history window). Without this, the first validation sample could "see" training forces in its history window, which would be a subtle form of leakage.

**4. Scale using training data only.** The mean and std for normalisation come only from the train block. Val and test never influence the scaler.

**5. Metrics.** For each output channel (dx, dy) I report:
- **R²**: how much variance is explained (1.0 = perfect)
- **RMSE**: in physical units
- **NRMSE** = RMSE / std(target): a scale-free error, so 0.15 means "error is 15% of the signal's typical swing"

<p align="center"><img src="./images/data_split_real.png" align="center" alt="Train / validation / test split on the force magnitude" width="720"></p>

<p align="center"><img src="./images/force_zoom_10ms.png" align="center" alt="Zoom into 10 ms of cutting force" width="720"></p>

---

## Simulation study

Before working with real data, I used simulation as a playground to check that my pipeline worked and to build intuition.

### Effect of force-history length

The simplest possible model maps each output to a weighted sum of the inputs at time *t* only. I call this the **static** model (window = 1 sample).

Then I gave the model a **3 ms window of force history** and fitted it with ridge regression. This is a **FIR (Finite Impulse Response) filter**:

$$d[n] = \sum_{k=0}^{W-1} h[k]\, F[n-k]$$

| Model (simulation) | Data | R² dx | R² dy | NRMSE dx | NRMSE dy |
|---|---|---|---|---|---|
| Static (W = 1) | test | 0.8532 | 0.9665 | 0.3832 | 0.1832 |
| **FIR 3 ms (W = 90)** | test | **1.0000** | **1.0000** | **0.0003** | **0.0005** |

Adding history took the error to practically zero. That gave us two useful takeaways:
1. History matters a lot.
2. The **simulation is essentially a linear time-invariant system**. A linear filter fits it perfectly. Keep that in mind, because it comes back in Chapter 6.

<p align="center"><img src="./images/sim_fir_true_vs_pred.png" align="center" alt="Simulation: FIR prediction vs truth" width="720"></p>

### History-window selection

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

<p align="center"><img src="./images/sim_window_sweep.png" align="center" alt="Simulation: NRMSE vs history window" width="720"></p>

### Sequence-model comparison

I also trained FIR (via gradient descent this time), TCN and S4D-SSM in PyTorch:

| Model | Params | Test R² dx | Test R² dy | Test NRMSE dx | Test NRMSE dy | Train time |
|---|---|---|---|---|---|---|
| FIR (gradient) | 1,200 | 0.99996 | 0.99995 | 0.0064 | 0.0071 | 101 s |
| **TCN** | 37,794 | **0.99997** | **0.99998** | **0.0056** | **0.0045** | 193 s |
| SSM (S4D) | 13,026 | 0.99983 | 0.99991 | 0.0132 | 0.0097 | 268 s |

Everything is near-perfect. On a clean, linear simulated system, **the architecture barely matters**. Simulation was a good unit test for the pipeline, but a poor benchmark for comparing models.

<p align="center"><img src="./images/sim_val_curves_all.png" align="center" alt="Simulation: validation curves for all models" width="720"></p>

### Predicted and measured simulation results

<table align="center">
  <tr><th>FIR</th><th>TCN</th><th>SSM</th></tr>
  <tr>
    <td align="center"><img src="./images/sim/fir.png" align="center" alt="FIR simulation measured vs predicted" width="320"></td>
    <td align="center"><img src="./images/sim/tcn.png" align="center" alt="TCN simulation measured vs predicted" width="320"></td>
    <td align="center"><img src="./images/sim/ssm.png" align="center" alt="SSM simulation measured vs predicted" width="320"></td>
  </tr>
</table>

---

## Experimental-data study

Now the real thing: 100 kHz, half a million samples, real sensor noise and real machine dynamics.

### Static and FIR baselines

| Model (real) | Data | R² dx | R² dy | NRMSE dx | NRMSE dy |
|---|---|---|---|---|---|
| Static (W = 1) | test | 0.6464 | 0.6808 | 0.5946 | 0.5650 |
| **FIR 3 ms (W = 300)** | test | **0.9606** | **0.9695** | **0.1984** | **0.1746** |

This is the most important result in the whole project, so here it is in words:

> **Knowing only the current force explains about 65% of the deflection. Adding 3 ms of force history jumps that to about 96%, using a purely linear model.**

The gap from 0.65 to 0.96 *is* the tool's dynamics: inertia, damping and vibration that keeps going after the force changes.

<p align="center"><img src="./images/real_fir_true_vs_pred.png" align="center" alt="Real data: ridge FIR prediction vs measurement" width="720"></p>

### History-window analysis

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

Unlike the simulation, there's no sharp cut-off. Longer windows keep helping a little. Still, **most of the gain arrives by 1 to 3 ms**. Moving from 3 ms to 8 ms means 2.7× more parameters for roughly half a percent of R², so I kept **3 ms** as the working window, about **0.63 of a spindle revolution**. That trade-off gives us a useful balance between model size and accuracy.

<p align="center"><img src="./images/real_window_sweep.png" align="center" alt="Real data: NRMSE vs history window" width="720"></p>

### FIR impulse-response analysis

This was the part I found most interesting. FIR weights aren't just black-box numbers. **They are the system's impulse response.** A hammer tap on the tool would produce a very similar measured response. The ridge fit pulled that "hammer tap" response straight out of normal cutting data.

<!-- <p align="center"><img src="./images/real_fir_kernels.png" align="center" alt="FIR kernels as impulse responses (real data)" width="720"></p> -->

<p align="center"><img src="./images/real_fir_stem.png" align="center" alt="FIR coefficients, first 0.5 ms" width="720"></p>

On the simulation, the kernels are smooth, decaying oscillations, which is exactly what a damped vibrating system should look like. The diagonal terms (Fx→dx, Fy→dy) dominate, while the cross terms are small but non-zero. On real data the kernels are noisier, but the same structure is there.

I also checked the lag between force and deflection with cross-correlation. **Deflection follows force by about 0.05 to 0.07 ms** (Fy→dy: +0.050 ms, Fx→dx: +0.070 ms). It's a small delay, but we can read it as a fingerprint of inertia.

### History-control experiment

A sceptic could say: "My FIR has 600 inputs instead of 2, so of course it fits better." Fair point. So I ran **control experiments**, keeping the real current force and appending 3 ms of **fake** history:
- **Noise control:** random Gaussian noise as the "history"
- **Shuffled control:** real force values, but randomly permuted in time

| Variant (real, validation) | Inputs | R² dx | R² dy | NRMSE dx | NRMSE dy |
|---|---|---|---|---|---|
| Static (W = 1) | 2 | 0.6758 | 0.6905 | 0.5694 | 0.5563 |
| **Real FIR history (W = 300)** | 600 | **0.9624** | **0.9805** | **0.1939** | **0.1396** |
| Noise history control | 600 | 0.6743 | 0.6893 | 0.5707 | 0.5574 |
| Shuffled history control | 600 | 0.6763 | 0.6895 | 0.5689 | 0.5572 |

With the same number of inputs, the fake history gives **zero improvement**. The gain comes from the *actual temporal order* of the forces, not just from adding inputs. Together, we can read this as evidence that the model is learning the system's dynamics.

(The same pattern shows up in simulation: noise 0.83 and shuffled 0.85 vs real history 1.00.)

### Residual analysis

I looked at the autocorrelation of the FIR's test residuals. If the model captured everything, the residuals would be white noise. They aren't. There's still structure, which hints that something non-linear or longer-range is left on the table. That motivated me to try deep models.

<p align="center"><img src="./images/real_fir_residual_acf.png" align="center" alt="Autocorrelation of FIR residuals (real data)" width="720"></p>

---

## Deep-learning model evaluation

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

### Model architectures

**FIR (PyTorch version)** is the same idea as the ridge filter: a single causal `Conv1d` with a 300-tap kernel, trained by gradient descent. It has 1,200 parameters and is the honest baseline.

**TCN (Temporal Convolutional Network)** stacks causal, *dilated* convolutions (dilations 1, 2, 4, 8, …) with residual connections. Each block doubles how far back the model can see, so 6 blocks with kernel 3 give a receptive field of **253 samples ≈ 2.5 ms**. That is close to the 3 ms suggested by the FIR analysis. Unlike an RNN, it processes all time steps in parallel.
<p align="center"><img src="./images/arch_tcn.png" align="center" alt="TCN dilated causal convolutions" width="720"></p>

**LSTM** reads the force signal one step at a time and carries a hidden state forward. It's the classic choice for sequences, but it can't be parallelised over time, so it's slow.
<p align="center"><img src="./images/arch_lstm.png" align="center" alt="Patch Causal Transformer" width="720"></p>


**Patch Causal Transformer** groups the signal into patches of 16 samples, embeds each patch as a token, and lets a causally-masked Transformer attend to *previous* patches. A small local causal convolution handles detail inside the current patch. The two paths are summed.
<p align="center"><img src="./images/arch_patch_transformer.png" align="center" alt="Patch Causal Transformer" width="720"></p>


**S4D (Diagonal State-Space Model)** is the one closest to physics. Instead of learning 300 independent filter weights, it learns a compact set of **complex eigenvalues**. The real part means *decay* (damping) and the imaginary part means *oscillation frequency*. From those it *generates* a long convolution kernel, applied efficiently via FFT. Each mode is literally a damped vibration, which is why it's so appealing for this problem.

<p align="center"><img src="./images/arch_s4d.png" align="center" alt="S4D state-space idea" width="720"></p>


### Test-set results

| Model | Params | R² dx | R² dy | NRMSE dx | NRMSE dy | Train time |
|---|---|---|---|---|---|---|
| **TCN** | 37,794 | **0.9622** | **0.9763** | **0.1943** | **0.1541** | 451 s |
| FIR | 1,200 | 0.9552 | 0.9661 | 0.2117 | 0.1840 | 164 s |
| S4D-SSM | 13,026 | 0.9420 | 0.9473 | 0.2409 | 0.2295 | 544 s |
| LSTM | 66,882 | 0.9326 | 0.9640 | 0.2596 | 0.1898 | **1,288 s** |
| Patch Transformer | 169,826 | 0.9154 | 0.9458 | 0.2908 | 0.2329 | 142 s |

<p align="center"><img src="./images/real_val_curves_all.png" align="center" alt="Real data: validation NRMSE for all models" width="720"></p>

### Measured and predicted signals

<table align="center">
  <tr><th>FIR</th><th>TCN</th></tr>
  <tr>
    <td align="center"><img src="./images/measured_vs_predicted/fir.png" align="center" alt="FIR measured vs predicted" width="420"></td>
    <td align="center"><img src="./images/measured_vs_predicted/tcn.png" align="center" alt="TCN measured vs predicted" width="420"></td>
  </tr>
  <tr><th>LSTM</th><th>Transformer</th></tr>
  <tr>
    <td align="center"><img src="./images/measured_vs_predicted/lstm.png" align="center" alt="LSTM measured vs predicted" width="420"></td>
    <td align="center"><img src="./images/measured_vs_predicted/transformer.png" align="center" alt="Transformer measured vs predicted" width="420"></td>
  </tr>
  <tr><th colspan="2">S4D-SSM</th></tr>
  <tr><td align="center" colspan="2"><img src="./images/measured_vs_predicted/ssm.png" align="center" alt="SSM measured vs predicted" width="420"></td></tr>
</table>

<details>
<summary><b>Training loss and validation curves per model</b></summary>

<p align="center"><img src="./images/training_vs_validation/tcn.png" align="center" alt="TCN training curves" width="720"></p>
<p align="center"><img src="./images/training_vs_validation/lstm.png" align="center" alt="LSTM training curves" width="720"></p>
<p align="center"><img src="./images/training_vs_validation/transformer.png" align="center" alt="Transformer training curves" width="720"></p>
<p align="center"><img src="./images/training_vs_validation/ssm.png" align="center" alt="SSM training curves" width="720"></p>

</details>

### Interpretation of results

**1. The FIR is a brutally strong baseline.** With 1,200 parameters it's only about 0.7 R² points behind the best deep model, and it beats three of the four deep models on the test set. Most of this problem is linear dynamics.

**2. TCN wins among the pure deep models.** It's the most accurate, the most stable between validation and test, and its built-in receptive field (~2.5 ms) matches the dynamics suggested by the FIR sweep. It encodes the right kind of structure for this problem.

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

## Hybrid FIR and TCN model

The FIR captures ~96% of the behaviour, and the residual autocorrelation says there's still something left. So why ask a neural network to relearn the easy 96% from scratch? The idea is to:

1. **Fit the FIR with ridge regression** (closed-form, stable, interpretable) and load it into the model.
2. **Freeze it** and attach a TCN whose last layer starts near zero (weights × 0.01). The TCN learns only the **residual**, i.e. what the linear model gets wrong. A small L2 penalty on the residual output (1e-3) keeps it modest.
3. **Unfreeze everything** and fine-tune jointly at 0.1× the learning rate.

```
                 ┌─────────────── FIR (ridge-initialised, linear dynamics) ───────────────┐
 F(t) history ──▶│                                                                       (+)──▶ d̂(t)
                 └─────────────── TCN residual (learns what FIR misses) ──────────────────┘
```

### Evaluation

| Model | Params | Test R² dx | Test R² dy | Test NRMSE dx | Test NRMSE dy |
|---|---|---|---|---|---|
| FIR alone | 1,200 | 0.9552 | 0.9661 | 0.2117 | 0.1840 |
| TCN alone | 37,794 | 0.9622 | 0.9763 | 0.1943 | 0.1541 |
| **Hybrid FIR + TCN** | 200,178 | **0.9778** | **0.9804** | **0.1490** | **0.1399** |

The hybrid is the **best model in the project**. Compared with the plain TCN, dx error drops by about 23% (NRMSE 0.194 → 0.149).

### Residual contribution

I measured how much of the hybrid's output variance comes from the neural residual branch:

| | dx | dy |
|---|---|---|
| **Residual (TCN) share of output variance** | **3.3%** | **1.0%** |

Only about 1–3% of the signal comes from the non-linear part. **The force → deflection mapping is about 97–99% linear dynamics.** The neural network acts as a small correction on top of physics, but that small correction is exactly what pushes accuracy from "good" to "best".

For me, this is one of the most useful conclusions from the project: start from a linear model that captures the physics, then let the neural network fix what's left.

<p align="center"><img src="./images/hybrid_val_curve.png" align="center" alt="Hybrid FIR + TCN validation curve" width="720"></p>

---

## TCN hyperparameter optimization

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

<p align="center"><img src="./images/optuna_history.png" align="center" alt="Optuna optimisation history" width="720"></p>
<p align="center"><img src="./images/optuna_importances.png" align="center" alt="Optuna hyperparameter importances" width="720"></p>

### Three-seed evaluation

To check whether the improvement depended on the random seed, I retrained the best config with seeds 0, 1 and 2:

| Model | Params | Test R² dx | Test R² dy | Test NRMSE dx | Test NRMSE dy |
|---|---|---|---|---|---|
| TCN (default) | 37,794 | 0.9622 | 0.9763 | 0.1943 | 0.1541 |
| **TCN (Optuna, mean ± std over 3 seeds)** | 288,834 | **0.9696 ± 0.0004** | **0.9809 ± 0.0001** | **0.1744 ± 0.0012** | **0.1383 ± 0.0005** |
| Hybrid FIR + TCN | 200,178 | 0.9778 | 0.9804 | 0.1490 | 0.1399 |

Tuning gives a solid and very reproducible improvement (tiny std across seeds). The tuned TCN matches the hybrid on **dy** but is still clearly behind it on **dx**, even with more parameters. The physics-initialised hybrid stays on top.

---

## Simulation-to-experiment transfer

This was the experiment I was most excited about. We wanted to know whether cheap simulation could help when real measurements are expensive. Could we:
1. Pretrain a model on simulation,
2. Use it directly on real data (**zero-shot**), or
3. Fine-tune it on **just 50 ms** of real data (about 10 spindle revolutions)?

For a fair comparison, I resampled the real data from 100 kHz to the simulation's 30 kHz, converted units to the simulation's, removed sensor offsets using the idle section before the cut, and kept the **simulation's** scalers, because that's the "language" the pretrained model understands.

Data available for fine-tuning: **train 50 ms / val 12 ms / test 2,419 ms** of real signal.

As a control, I trained the *same* TCN **from scratch** on the same 50 ms of real data.

| Model | R² dx | R² dy | NRMSE dx | NRMSE dy |
|---|---|---|---|---|
| Sim-trained TCN, zero-shot | **−3.88** | **−3.63** | 2.21 | 2.15 |
| Sim-trained TCN + fine-tune on 50 ms real | 0.7848 | 0.9318 | 0.4639 | 0.2611 |
| **TCN from scratch on 50 ms real** | **0.9216** | **0.9614** | **0.2801** | **0.1964** |

<p align="center"><img src="./images/sim_to_real_comparison.png" align="center" alt="Sim-to-real: zero-shot vs fine-tuned vs from scratch" width="720"></p>

### Transfer results

- **Zero-shot is worse than useless.** A negative R² means predicting the plain mean would have been better. The simulated "physics" doesn't match the real machine's dynamics.
- **Fine-tuning recovers a lot, but…**
- **…training from scratch on the same tiny dataset beats the pretrained model.** Pretraining on simulation was **negative transfer**: the model had to *unlearn* the wrong dynamics before learning the right ones. The training logs show this clearly. The fine-tuned model starts at val NRMSE ~1.05 and only crawls down to ~0.29. The scratch model starts at ~0.41 and reaches ~0.21.

Why? Looking back at Chapter 1, we can see that the simulation was a **perfectly linear system** that a FIR could fit with R² = 1.0000. The real system is noisier, has a different impulse response, and has a few percent of non-linearity. The model learned a very specific, very clean set of dynamics, and they were the **wrong** dynamics.

Two takeaways:
1. **Simulation is only as useful as its fidelity.** Before using sim data for pretraining, the simulated impulse response should be validated against the real one, for example with modal/hammer test data.
2. **50 ms of real data is surprisingly powerful.** A from-scratch TCN reached R² 0.92–0.96 from only ~10 spindle revolutions. For practical use, a short calibration cut might be enough.

---

## Overall model comparison

All real-data results on the held-out **test** block (3.31 s → 3.81 s), sorted by R² dx:

| Rank | Model | Params | R² dx | R² dy | NRMSE dx | NRMSE dy | Train time |
|---|---|---|---|---|---|---|---|
| 1 | **Hybrid FIR + TCN** | 200,178 | **0.9778** | 0.9804 | **0.1490** | 0.1399 | (2 stages) |
| 2 | TCN (Optuna-tuned, 3-seed mean) | 288,834 | 0.9696 | **0.9809** | 0.1744 | **0.1383** | ~640 s / seed |
| 3 | TCN (default) | 37,794 | 0.9622 | 0.9763 | 0.1943 | 0.1541 | 451 s |
| 4 | Ridge FIR 3 ms (closed form) | 1,200 | 0.9606 | 0.9695 | 0.1984 | 0.1746 | < 1 min |
| 5 | FIR (gradient descent) | 1,200 | 0.9552 | 0.9661 | 0.2117 | 0.1840 | 164 s |
| 6 | S4D-SSM | 13,026 | 0.9420 | 0.9473 | 0.2409 | 0.2295 | 544 s |
| 7 | LSTM | 66,882 | 0.9326 | 0.9640 | 0.2596 | 0.1898 | 1,288 s |
| 8 | Patch Causal Transformer | 169,826 | 0.9154 | 0.9458 | 0.2908 | 0.2329 | 142 s |
| — | Static linear (no history) | 4 | 0.6464 | 0.6808 | 0.5946 | 0.5650 | instant |

<p align="center"><img src="./images/final_comparison_bar.png" align="center" alt="Test-set comparison across all models" width="720"></p>
(`Neue Versuchsreihe/Messungen/`)
---


## Repository structure and execution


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


----

## References


- Bai, Kolter & Koltun (2018). [*An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling*](<relevant papers/tcn.pdf>) (TCN).
- Gu, Goel & Ré (2022). *Efficiently Modeling Long Sequences with Structured State Spaces* (S4). [arXiv:2111.00396](https://arxiv.org/abs/2111.00396).
- Gu, Gupta, Goel & Ré (2022). *On the Parameterization and Initialization of Diagonal State Space Models* (S4D). [arXiv:2206.11893](https://arxiv.org/abs/2206.11893) · [Local PDF](<relevant papers/ssm.pdf>).
- Liu et al. (2025). *Timer-XL: Long-Context Transformers for Unified Time Series Forecasting* (ICLR 2025). [Local PDF](<relevant papers/patchcasualtransformers.pdf>).
- Vaswani et al. (2017). *Attention Is All You Need*. [Local PDF](<relevant papers/attentionIsAllYouNeed.pdf>).
- Huang, Mao, Zhang & Li (2022). *Spatial-Temporal Convolutional Transformer Network for Multivariate Time Series Forecasting*. *Sensors*, 22, 841. [doi:10.3390/s22030841](https://doi.org/10.3390/s22030841) · [Local PDF](<relevant papers/Spatial-Temporal Convolutional Transformer Network.pdf>).
- Watanabe (2023). *Tree-Structured Parzen Estimator: Understanding Its Algorithm Components and Their Roles for Better Empirical Performance*. [arXiv:2304.11127](https://arxiv.org/abs/2304.11127) · [Local PDF](<relevant papers/tpse.pdf>).
- Wiederkehr, Finkeldey & Siebrecht (2024). *Reduction of experimental efforts for predicting milling stability affected by concept drift using transfer learning on multiple machine tools*. *CIRP Annals*, 73, 301–304. [doi:10.1016/j.cirp.2024.04.084](https://doi.org/10.1016/j.cirp.2024.04.084) · [Local PDF](<relevant papers/paper_miling.pdf>).
- Yue, Gao, Liu, Liang & Wang (2019). *A review of chatter vibration research in milling*. *Chinese Journal of Aeronautics*, 32(2), 215–242. [doi:10.1016/j.cja.2018.11.007](https://doi.org/10.1016/j.cja.2018.11.007) · [Local PDF](<relevant papers/main.pdf>).
- Campa, López de Lacalle, Lamikiz, Bilbao, Calleja & Peñafiel (2009). *Tool Deflection on Peripheral Milling*. [Local PDF](<relevant papers/l31.pdf>).
- Nagdiya, Kapoor & Tokekar (2025). *Hybrid Deep Learning Architecture Combining Attention Mechanisms and Recurrent Neural Networks for Enhanced Time Series Analysis*. *Procedia Computer Science*, 258, 3315–3323. [Local PDF](<relevant papers/hybridmodel.pdf>).

- Nie et al. (2023). *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers* (PatchTST, inspiration for the patch transformer).
- Hochreiter & Schmidhuber (1997). *Long Short-Term Memory*.
- Akiba et al. (2019). *Optuna: A Next-generation Hyperparameter Optimization Framework*.
- PyTorch LSTM docs: https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html
- TCN walkthrough: https://numb3r33.github.io/experiments/deeplearning/math/fastai/tsai/sequencemodelling/2021/12/22/temporal-convolutional-networks.html
- Transfer learning / freezing layers: https://lightning.ai/docs/pytorch/stable/reference/advanced/transfer_learning

---

<p align="center">
  <i>If you work on machining dynamics, time-series modelling or sim-to-real, let's continue the discussion in an issue.</i>
</p>
