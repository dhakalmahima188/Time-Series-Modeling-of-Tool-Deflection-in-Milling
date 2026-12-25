# Can a Neural Network Feel a Milling Tool Bend?

When a milling tool cuts metal, it bends by a few micrometres. That is enough to cause surface errors, inaccurate dimensions and sometimes a scrapped part. Measuring the bending during production is difficult, but measuring the cutting forces is common. So in this project we ask:

> If we know the forces acting on the tool, can we predict how much it bends, sample by sample?

We start with the simplest linear model (hehe, the linear regression from the Generalized Linear Models class) and work up to TCNs, LSTMs, Transformers, state-space models and a hybrid of a linear filter and a neural network. We also test whether a model trained on simulated data can help with real measurements.

<p align="center"><img src="./images/hero.png" alt="Milling setup with tool, workpiece, clamps and spindle-integrated sensors" width="620"></p>

<p align="center"><sub>Example milling setup. Source: Wiederkehr, Finkeldey &amp; Siebrecht (2024), Fig. 2a, <a href="https://doi.org/10.1016/j.cirp.2024.04.084">doi:10.1016/j.cirp.2024.04.084</a>, CC BY-NC-ND 4.0.</sub></p>

## Main findings

- **Force history matters most.** The current force alone gives a test R² of about 0.65 (dx). Adding the last 3 ms raises it to 0.96, still with a linear model.
- **The hybrid model is the most accurate overall**, with a test R² of 0.978 (dx) and 0.980 (dy).
- **More parameters did not mean better results.** A 1,200-parameter linear filter beat the LSTM, the Transformer and the state-space model on the test data.
- **Pretraining on simulation did not help.** A model trained from scratch on 50 ms of real data did better than one pretrained on simulation and fine-tuned on the same 50 ms.

All real-data results come from one recording, so we can't yet say how the models behave under other cutting conditions. See [Limitations](#limitations).

## Contents

- [Can a Neural Network Feel a Milling Tool Bend?](#can-a-neural-network-feel-a-milling-tool-bend)
  - [Main findings](#main-findings)
  - [Contents](#contents)
  - [The problem](#the-problem)
  - [Data](#data)
  - [Method](#method)
  - [Simulated data](#simulated-data)
    - [Does history help?](#does-history-help)
    - [How much history is enough?](#how-much-history-is-enough)
    - [Do neural networks do better?](#do-neural-networks-do-better)
  - [Real data: linear models](#real-data-linear-models)
    - [Static model and FIR filter](#static-model-and-fir-filter)
    - [Choosing the window](#choosing-the-window)
    - [What the filter learned](#what-the-filter-learned)
    - [Is it really the history?](#is-it-really-the-history)
    - [What the filter misses](#what-the-filter-misses)
  - [Real data: deep learning](#real-data-deep-learning)
    - [The models](#the-models)
    - [Training](#training)
    - [Results](#results)
  - [Hybrid model](#hybrid-model)
  - [Tuning the TCN](#tuning-the-tcn)
  - [From simulation to real data](#from-simulation-to-real-data)
  - [All results](#all-results)
  - [Limitations](#limitations)
  - [Running the code](#running-the-code)
  - [References](#references)

## The problem

We have two inputs, the cutting forces Fx and Fy, and two outputs, the tool deflections dx and dy. All four are time series.

<p align="center"><img src="./images/concept_force_to_deflection.png" alt="Force history mapped to tool deflection" width="720"></p>

The deflection does not depend only on the force at the same moment. The tool has mass, stiffness and damping, so after a tooth hits the material it overshoots, vibrates and settles. We can describe this simply as a mass-spring-damper:

$$m\ddot{q} + c\dot{q} + kq = F(t)$$

This has three consequences for the models:

- They need some **history** of the forces. The main difference between them is how they store and use it.
- They must handle **cross-coupling**: each force affects both deflections, so this is one 2-input, 2-output system rather than two separate ones.
- They must be **causal**: a prediction at time *t* may only use forces up to *t*.

## Data

| | Simulated | Real |
|---|---|---|
| Samples | 4,500 | 512,348 |
| Sampling rate | 30 kHz | 100 kHz |
| Duration | 0.15 s | about 5.12 s |
| Channels used | Fx, Fy, dx, dy | Fx, Fy, dx, dy |
| Deflection unit | mm | µm |
| Notes | Noise-free; also contains Fz and dz, which we don't use | Already filtered |

The real recording is `Kraftmod_fz0,05_Drehzahl12595_Ae1_Wz26_V1_filtered.npz`. From the file name we get the cutting conditions:

| Setting | Value |
|---|---|
| Feed per tooth (fz) | 0.05 mm |
| Spindle speed | 12,595 rpm (about 210 Hz, or 4.76 ms per revolution) |
| Radial depth of cut (ae) | 1 mm |
| Tool ID | Wz26 |

## Method

**Trimming.** The real recording has idle sections before and after the cut. We keep the part between the first and last sample where the Fx magnitude exceeds 10% of its maximum, about 1.33 s to 3.81 s.

**Splitting.** We split the data in time order, without shuffling:

| Block | Share | Real data | Real samples | Simulated samples |
|---|---|---|---|---|
| Train | 70% | 1.33 to 3.06 s | 173,450 | 3,116 |
| Validation | 10% | 3.06 to 3.31 s | 24,478 | 355 |
| Test | 20% | 3.31 to 3.81 s | 49,259 | 801 |

We leave a 3 ms gap between blocks, so the 3 ms force window at the start of one block does not overlap the block before it.

**Scaling.** For the neural networks, we take the mean and standard deviation for normalisation from the training block only.

**Metrics.** We report these separately for dx and dy:

- **R²**: the share of the variance the model explains. 1 is perfect, and 0 is no better than predicting the mean.
- **NRMSE**: RMSE divided by the standard deviation of the signal. A value of 0.15 means the error is 15% of the signal's standard deviation. Lower is better.

In the notebooks we also report RMSE in physical units.

<p align="center"><img src="./images/data_split_real.png" alt="Train, validation and test blocks shown on the force magnitude" width="720"></p>

## Simulated data

We use the simulation first, to check the pipeline and build some intuition.

### Does history help?

We compare two linear models, both fitted with ridge regression:

- **Static**: uses only the current force.
- **FIR (finite impulse response) filter**: uses a weighted sum of the current and past forces, over a window of *W* samples.

$$d[n] = \sum_{k=0}^{W-1} h[k]\, F[n-k]$$

| Model (test data) | R² dx | R² dy | NRMSE dx | NRMSE dy |
|---|---|---|---|---|
| Static (W = 1) | 0.8532 | 0.9665 | 0.3832 | 0.1832 |
| **FIR, 3 ms (W = 90)** | **1.0000** | **1.0000** | **0.0003** | **0.0005** |

With history, the error almost disappears. A linear filter reproduces the simulation nearly perfectly, so the simulated tool behaves like a linear, time-invariant system.

<p align="center"><img src="./images/sim_fir_true_vs_pred.png" alt="Simulation: FIR prediction and true deflection" width="720"></p>

### How much history is enough?

We try different window lengths and compare them on the validation data:

| Window | Samples | NRMSE dx | NRMSE dy |
|---|---|---|---|
| 0.05 ms | 2 | 0.2609 | 0.1654 |
| 0.25 ms | 8 | 0.1119 | 0.0755 |
| 1 ms | 30 | 0.0291 | 0.0266 |
| 2 ms | 60 | 0.0077 | 0.0069 |
| **3 ms** | **90** | **0.0004** | **0.0005** |
| 6 ms | 180 | 0.0006 | 0.0006 |
| 7 ms | 210 | 0.0006 | 0.0007 |
| 8 ms | 240 | 0.0006 | 0.0006 |

The error stops improving at 3 ms.

<p align="center"><img src="./images/sim_window_sweep.png" alt="Simulation: error against window length" width="720"></p>

### Do neural networks do better?

We train three models in PyTorch: an FIR filter fitted by gradient descent, a TCN and an S4D state-space model. We explain them [below](#the-models).

| Model (test data) | Parameters | R² dx | R² dy | NRMSE dx | NRMSE dy | Training time |
|---|---|---|---|---|---|---|
| FIR | 1,200 | 0.99996 | 0.99995 | 0.0064 | 0.0071 | 103 s |
| **TCN** | 37,794 | **0.99997** | **0.99998** | **0.0056** | **0.0045** | 189 s |
| S4D | 13,026 | 0.99983 | 0.99991 | 0.0132 | 0.0097 | 281 s |

All three are almost perfect. The simulation was a good test of the pipeline, but it is too easy for us to tell the models apart.

<details>
<summary>Validation curves and predictions</summary>

<p align="center"><img src="./images/sim_val_curves_all.png" alt="Simulation: validation error during training" width="720"></p>

| FIR | TCN | S4D |
|---|---|---|
| <img src="./images/sim/fir.png" alt="FIR on simulated data" width="300"> | <img src="./images/sim/tcn.png" alt="TCN on simulated data" width="300"> | <img src="./images/sim/ssm.png" alt="S4D on simulated data" width="300"> |

</details>

## Real data: linear models

### Static model and FIR filter

| Model (test data) | R² dx | R² dy | NRMSE dx | NRMSE dy |
|---|---|---|---|---|
| Static (W = 1) | 0.6464 | 0.6808 | 0.5946 | 0.5650 |
| **FIR, 3 ms (W = 300)** | **0.9606** | **0.9695** | **0.1984** | **0.1746** |

This is the most important result we found. The current force explains about two thirds of the variance in deflection. With 3 ms of history, a linear model explains about 96%. The difference comes from the tool's dynamics: inertia, damping and vibration that continues after the force changes.

<p align="center"><img src="./images/real_fir_true_vs_pred.png" alt="Real data: FIR prediction and measured deflection" width="720"></p>

### Choosing the window

We repeat the same window test on the real data, again using the validation block:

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

Unlike in the simulation, longer windows keep helping a little. We choose 3 ms, about 0.63 of a spindle revolution, because going to 8 ms needs 2.7 times as many parameters for only about 0.006 more R².

<p align="center"><img src="./images/real_window_sweep.png" alt="Real data: error against window length" width="720"></p>

### What the filter learned

This is the part we found most interesting. The FIR weights are an estimate of the system's **impulse response**: how the tool would react to a very short tap, such as a hammer test. Here we get the estimate from normal cutting data.

In the simulation, the weights form smooth, decaying oscillations, as expected from a damped vibrating system. The direct terms (Fx to dx, Fy to dy) are much larger than the cross terms. On the real data, the weights are much noisier and harder to read.

<p align="center"><img src="./images/real_fir_stem.png" alt="Real data: FIR weights for the first 0.5 ms" width="720"></p>

Using cross-correlation, we see that the deflection follows the force with a short delay: 0.07 ms from Fx to dx and 0.05 ms from Fy to dy.

### Is it really the history?

The FIR filter has 600 inputs and the static model has 2, so perhaps it only wins because it has more inputs. To check, we keep the real current force and replace the past values with fake ones:

- **Noise**: random Gaussian values
- **Shuffled**: real force values in random order

| Model (validation data) | Inputs | R² dx | R² dy | NRMSE dx | NRMSE dy |
|---|---|---|---|---|---|
| Static | 2 | 0.6758 | 0.6905 | 0.5694 | 0.5563 |
| **Real history** | 600 | **0.9624** | **0.9805** | **0.1939** | **0.1396** |
| Noise history | 600 | 0.6743 | 0.6893 | 0.5707 | 0.5574 |
| Shuffled history | 600 | 0.6763 | 0.6895 | 0.5689 | 0.5572 |

Fake history does not help, so the improvement comes from the real order of the forces. The simulation shows the same pattern: R² dx is 0.83 with noise, 0.85 with shuffled values and 1.00 with real history.

### What the filter misses

If the FIR filter captured everything, its errors would look like white noise. They don't: the autocorrelation below still shows a clear oscillation. Something remains to be learned, such as nonlinear behaviour or longer history, which is why we try deep learning next.

<p align="center"><img src="./images/real_fir_residual_acf.png" alt="Autocorrelation of the FIR errors on real data" width="720"></p>

## Real data: deep learning

### The models

**FIR.** The same linear filter as before, written as a causal `Conv1d` with 300 weights per input-output pair and trained by gradient descent. We use it as the baseline.

**TCN (Temporal Convolutional Network).** A stack of causal convolutions with gaps between the inputs (dilations of 1, 2, 4, 8 and so on) and residual connections. Each block looks further back than the one before. With 32 channels, kernel size 3 and 6 blocks, the model sees 253 samples, or about 2.5 ms.

<p align="center"><img src="./images/arch_tcn.png" alt="TCN architecture" width="600"></p>

**LSTM.** Reads the signal one step at a time and carries a hidden state forward. It cannot process time steps in parallel, so training is slow. We use 2 layers with 64 hidden units.

<p align="center"><img src="./images/arch_lstm.png" alt="LSTM cell" width="600"></p>

**Patch Causal Transformer.** Groups the signal into patches of 16 samples and treats each patch as a token. Attention only uses completed earlier patches, and a small causal convolution handles the detail inside the current patch. The two outputs are added. We use 2 layers, 4 attention heads and a model size of 64. The figure shows PatchTST, which inspired this design.

<p align="center"><img src="./images/arch_patch_transformer.png" alt="PatchTST architecture" width="600"></p>

**S4D (diagonal state-space model).** The closest of these models to the physics. Instead of learning every filter weight separately, it learns a small set of complex eigenvalues. The real part sets how fast a mode decays, and the imaginary part sets how fast it oscillates. These generate a long convolution kernel, which is applied with an FFT. We use 3 layers, a model size of 32 and a state size of 32.

<p align="center"><img src="./images/arch_s4d.png" alt="State-space model block diagram" width="600"></p>

### Training

We train all models with the same setup:

| Setting | Value |
|---|---|
| Loss | MSE on normalised deflections |
| Optimiser | AdamW, weight decay 1e-4 (0 for the S4D eigenvalue and time-step parameters) |
| Learning rate | OneCycleLR, maximum 1e-3, 10% warm-up |
| Epochs | Up to 30, with 150 steps each |
| Early stopping | After 8 epochs without a better validation NRMSE |
| Batch | 16 random chunks of 4,096 samples |
| Burn-in | Extra samples before each chunk give the model history and are left out of the loss. The length is the model's context, up to half a chunk |
| Dropout | 0.1, except for the FIR filter |
| Hardware | Apple Silicon (MPS), PyTorch 2.14 |

### Results

| Model (test data) | Parameters | R² dx | R² dy | NRMSE dx | NRMSE dy | Training time |
|---|---|---|---|---|---|---|
| **TCN** | 37,794 | **0.9622** | **0.9763** | **0.1943** | **0.1541** | 455 s |
| FIR | 1,200 | 0.9552 | 0.9661 | 0.2117 | 0.1840 | 165 s |
| S4D | 13,026 | 0.9420 | 0.9473 | 0.2409 | 0.2295 | 551 s |
| LSTM | 66,882 | 0.9326 | 0.9640 | 0.2596 | 0.1898 | 1,267 s |
| Patch Transformer | 169,826 | 0.9154 | 0.9458 | 0.2908 | 0.2329 | 133 s |

<p align="center"><img src="./images/real_val_curves_all.png" alt="Real data: validation error during training" width="720"></p>

**The linear filter is hard to beat.** The FIR filter is only 0.007 behind the TCN in R² dx and beats the other three models, so most of this problem is linear.

**The TCN is the best single network.** The time span it sees is also close to the 3 ms window from the FIR experiments.

**Some models do well on validation but drop on test:**

| Model | Validation R² dx | Test R² dx | Change |
|---|---|---|---|
| TCN | 0.9700 | 0.9622 | −0.008 |
| FIR | 0.9648 | 0.9552 | −0.010 |
| S4D | 0.9694 | 0.9420 | −0.027 |
| Transformer | 0.9443 | 0.9154 | −0.029 |
| LSTM | 0.9694 | 0.9326 | −0.037 |

The TCN, LSTM and S4D are nearly tied on validation, but only the TCN holds up on test. One possible reason is that conditions change slightly during the cut, and models limited to short, local patterns cope better. We haven't tested this.

**The Transformer trains fastest but is the least accurate.** Attention is useful for long-range patterns, while the behaviour here is mostly short and local.

**The LSTM is slow.** It took almost 3 times as long as the TCN, for a worse result.

**Size does not predict accuracy.** From the smallest model to the largest, R² dx is 0.955, 0.942, 0.962, 0.933 and 0.915.

<details>
<summary>Measured and predicted signals</summary>

| FIR | TCN |
|---|---|
| <img src="./images/measured_vs_predicted/fir.png" alt="FIR: measured and predicted" width="420"> | <img src="./images/measured_vs_predicted/tcn.png" alt="TCN: measured and predicted" width="420"> |

| LSTM | Transformer |
|---|---|
| <img src="./images/measured_vs_predicted/lstm.png" alt="LSTM: measured and predicted" width="420"> | <img src="./images/measured_vs_predicted/transformer.png" alt="Transformer: measured and predicted" width="420"> |

| S4D |
|---|
| <img src="./images/measured_vs_predicted/ssm.png" alt="S4D: measured and predicted" width="420"> |

</details>

<details>
<summary>Training curves for each model</summary>

<p align="center"><img src="./images/training_vs_validation/tcn.png" alt="TCN training curves" width="720"></p>
<p align="center"><img src="./images/training_vs_validation/lstm.png" alt="LSTM training curves" width="720"></p>
<p align="center"><img src="./images/training_vs_validation/transformer.png" alt="Transformer training curves" width="720"></p>
<p align="center"><img src="./images/training_vs_validation/ssm.png" alt="S4D training curves" width="720"></p>

</details>

## Hybrid model

The FIR filter already explains about 96% of the variance, so we don't need a neural network to learn that part again. Instead, we add two outputs together:

```
                ┌──▶ FIR filter (main linear behaviour) ───┐
force history ──┤                                          (+)──▶ deflection
                └──▶ TCN (what the filter misses) ─────────┘
```

We train it in two stages:

1. **Train only the TCN.** We fit the FIR filter with ridge regression and freeze it. We start the TCN's last layer near zero (weights × 0.01), so the hybrid starts out almost identical to the filter. A small L2 penalty (1e-3) keeps the TCN's output small.
2. **Train both together.** We unfreeze the filter and train both parts at 0.1 times the original learning rate.

Here we use a larger TCN than the one above: 64 channels and 8 blocks, seeing 1,021 samples or about 10 ms.

| Model (test data) | Parameters | R² dx | R² dy | NRMSE dx | NRMSE dy |
|---|---|---|---|---|---|
| FIR alone | 1,200 | 0.9552 | 0.9661 | 0.2117 | 0.1840 |
| TCN alone (smaller) | 37,794 | 0.9622 | 0.9763 | 0.1943 | 0.1541 |
| **Hybrid** | 200,178 | **0.9778** | **0.9804** | **0.1490** | **0.1399** |

Compared with the smaller TCN, the hybrid's NRMSE is 23% lower for dx and 9% lower for dy. Some of that gain may come from the larger TCN. The [tuned TCN](#tuning-the-tcn) is a fairer comparison because it sees a similar time span.

We also compare the variance of the TCN branch with the variance of the full output. It is 3.3% for dx and 1.0% for dy, so the FIR filter does most of the work and the network makes a small correction. We should treat these as rough numbers: they cover only the first 200 ms of the test block, and the notebook calculates them with unscaled forces, although the model was trained on scaled ones.

For us, this is the most useful lesson from the project: we start with a linear model that captures the main physics, then let a neural network correct what is left.

<p align="center"><img src="./images/hybrid_val_curve.png" alt="Hybrid model: validation error in both training stages" width="720"></p>

## Tuning the TCN

The TCN was the best single network, so we tune it with **Optuna**, using a multivariate TPE sampler and a Hyperband pruner.

| Hyperparameter | Search range | Best value |
|---|---|---|
| Learning rate | 1e-4 to 3e-3 (log) | 8.6e-4 |
| Weight decay | 1e-6 to 1e-2 (log) | 5.4e-6 |
| Chunk length | 2048, 4096, 8192 | 2048 |
| Channels | 16, 32, 64 | 64 |
| Kernel size | 3, 5 | 5 |
| Blocks | 4 to 7 | 7 |
| Dropout | 0 to 0.2 | 0.029 |

To save time, we keep each trial very short: 2 epochs of 30 steps with a batch size of 8. This favours settings that learn quickly, and it leaves the pruner almost nothing to stop early. We then train the best configuration with the full setup.

The search chose the largest network available, with little dropout. It sees 1,017 samples, or about 10 ms, which fits the earlier finding that longer windows still help a little on real data.

We do this with three random seeds:

| Model (test data) | Parameters | R² dx | R² dy | NRMSE dx | NRMSE dy |
|---|---|---|---|---|---|
| TCN, original | 37,794 | 0.9622 | 0.9763 | 0.1943 | 0.1541 |
| **TCN, tuned (3 seeds)** | 288,834 | 0.9696 ± 0.0004 | **0.9809 ± 0.0001** | 0.1744 ± 0.0012 | **0.1383 ± 0.0005** |
| Hybrid | 200,178 | **0.9778** | 0.9804 | **0.1490** | 0.1399 |

The improvement is similar for every seed. The tuned TCN matches the hybrid on dy, but the hybrid is still clearly better on dx with fewer parameters.

<details>
<summary>Optuna plots</summary>

The study database collects trials from several runs of the notebook. The jumps in the history plot suggest that not all runs used the same setup, so we shouldn't read too much into the importance values.

<p align="center"><img src="./images/optuna_history.png" alt="Optuna optimisation history" width="600"></p>
<p align="center"><img src="./images/optuna_importances.png" alt="Optuna hyperparameter importances" width="600"></p>

</details>

## From simulation to real data

This is the experiment we were most excited about. Real measurements are expensive and simulations are cheap, so can a simulation replace some of the real data?

We compare three versions of the same TCN:

1. **Zero-shot**: trained on simulation and used directly on real data
2. **Fine-tuned**: trained on simulation, then on 50 ms of real data (about 10 spindle revolutions)
3. **From scratch**: trained only on the same 50 ms of real data

To make the two datasets compatible, we resample the real data from 100 to 30 kHz, convert its deflections from µm to mm, remove the sensor offset using the idle section, and apply the scaling from the simulation. We split the real data into 50 ms for training, 12 ms for validation and 2,419 ms for testing.

| Model (test data) | R² dx | R² dy | NRMSE dx | NRMSE dy |
|---|---|---|---|---|
| Zero-shot | −3.88 | −3.63 | 2.21 | 2.15 |
| Fine-tuned | 0.7848 | 0.9318 | 0.4639 | 0.2611 |
| **From scratch** | **0.9216** | **0.9614** | **0.2801** | **0.1964** |

<p align="center"><img src="./images/sim_to_real_comparison.png" alt="Measured deflection and the three transfer models" width="720"></p>

- **Zero-shot fails.** A negative R² is worse than always predicting the mean. In the plot we see peaks at roughly the right time, but about twice too large and followed by swings that are not in the measurement.
- **Fine-tuning helps a lot, but training from scratch is better.** The validation NRMSE of the fine-tuned model went from 1.05 to 0.29, while the model trained from scratch went from 0.41 to 0.21.

Our explanation is that the simulated tool responds differently from the real one, so the pretrained model started with the wrong dynamics. The learning rate may also play a part: fine-tuning used 1e-4 and training from scratch used 1e-3, both for up to 15 epochs. For a fairer test, we should try several learning rates for each.

What we take from this:

- Before we use a simulation for pretraining, we should check its impulse response against the real one, for example with a hammer test.
- A little real data goes a long way. Only 50 ms was enough for an R² of 0.92 to 0.96, so a short calibration cut might be enough in practice.

## All results

Here we compare all models on the real test block (3.31 to 3.81 s), sorted by R² dx:

| | Model | Parameters | R² dx | R² dy | NRMSE dx | NRMSE dy | Training time |
|---|---|---|---|---|---|---|---|
| 1 | Hybrid FIR + TCN | 200,178 | **0.9778** | 0.9804 | **0.1490** | 0.1399 | about 1,150 s |
| 2 | TCN, tuned (mean of 3 seeds) | 288,834 | 0.9696 | **0.9809** | 0.1744 | **0.1383** | about 615 s per seed |
| 3 | TCN, original | 37,794 | 0.9622 | 0.9763 | 0.1943 | 0.1541 | 455 s |
| 4 | FIR, ridge regression | 1,200 | 0.9606 | 0.9695 | 0.1984 | 0.1746 | under 1 min |
| 5 | FIR, gradient descent | 1,200 | 0.9552 | 0.9661 | 0.2117 | 0.1840 | 165 s |
| 6 | S4D | 13,026 | 0.9420 | 0.9473 | 0.2409 | 0.2295 | 551 s |
| 7 | LSTM | 66,882 | 0.9326 | 0.9640 | 0.2596 | 0.1898 | 1,267 s |
| 8 | Patch Causal Transformer | 169,826 | 0.9154 | 0.9458 | 0.2908 | 0.2329 | 133 s |
| 9 | Static linear (no history) | 4 | 0.6464 | 0.6808 | 0.5946 | 0.5650 | instant |

We leave out the transfer experiment because it uses a different test block and sampling rate.

## Limitations

- **One recording.** We train and test with the same tool, spindle speed, feed and depth of cut. We still need to test other conditions.
- **Mostly one seed.** We trained only the tuned TCN with several seeds, so small differences between the other models may be chance.
- **Short gaps between blocks.** The 3 ms gap matches the FIR window, but the hybrid and tuned TCN look back about 10 ms. At the start of validation and test, they see some input forces from the previous block, but never its deflections.
- **Not tested in real time.** The models are causal, but we haven't measured how fast they run.

## Running the code

First, we set up the environment:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

We used Python 3.14 and PyTorch 2.14 on Apple Silicon. The notebooks pick CUDA, MPS or CPU automatically.

The data files are **not in this repository**. To run the notebooks, we should put them in the folders marked below.

```
.
├── dl_miling_experiment_v3.ipynb             # real data: all models, hybrid, Optuna
├── simulated_dl_miling_experiment_v2.ipynb   # simulated data and transfer to real data
├── milling_tcn_v2.db                         # Optuna study
├── requirements.txt
├── images/                                   # figures in this README
├── relevant papers/                          # PDFs of some references
├── archive/, archived.ipynb                  # older notebooks
│
│   # not included, we add these ourselves:
├── simulation/simulated_data/
│   ├── forces.txt
│   ├── deflections.txt
│   └── simulated_force_deflection.csv        # created by the simulation notebook
└── Neue Versuchsreihe/Messungen/
    └── Kraftmod_fz0,05_Drehzahl12595_Ae1_Wz26_V1_filtered.npz
```

## References

**Models**

- Bai, Kolter & Koltun (2018). *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling* (TCN). [PDF](<relevant papers/tcn.pdf>)
- Hochreiter & Schmidhuber (1997). *Long Short-Term Memory*.
- Vaswani et al. (2017). *Attention Is All You Need*. [PDF](<relevant papers/attentionIsAllYouNeed.pdf>)
- Nie et al. (2023). *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers* (PatchTST, the inspiration for the patch Transformer).
- Liu et al. (2025). *Timer-XL: Long-Context Transformers for Unified Time Series Forecasting*. ICLR 2025. [PDF](<relevant papers/patchcasualtransformers.pdf>)
- Gu, Goel & Ré (2022). *Efficiently Modeling Long Sequences with Structured State Spaces* (S4). [arXiv:2111.00396](https://arxiv.org/abs/2111.00396)
- Gu, Gupta, Goel & Ré (2022). *On the Parameterization and Initialization of Diagonal State Space Models* (S4D). [arXiv:2206.11893](https://arxiv.org/abs/2206.11893) · [PDF](<relevant papers/ssm.pdf>)
- Huang, Mao, Zhang & Li (2022). *Spatial-Temporal Convolutional Transformer Network for Multivariate Time Series Forecasting*. Sensors, 22, 841. [doi:10.3390/s22030841](https://doi.org/10.3390/s22030841) · [PDF](<relevant papers/Spatial-Temporal Convolutional Transformer Network.pdf>)
- Nagdiya, Kapoor & Tokekar (2025). *Hybrid Deep Learning Architecture Combining Attention Mechanisms and Recurrent Neural Networks for Enhanced Time Series Analysis*. Procedia Computer Science, 258, 3315–3323. [PDF](<relevant papers/hybridmodel.pdf>)

**Milling**

- Wiederkehr, Finkeldey & Siebrecht (2024). *Reduction of experimental efforts for predicting milling stability affected by concept drift using transfer learning on multiple machine tools*. CIRP Annals, 73, 301–304. [doi:10.1016/j.cirp.2024.04.084](https://doi.org/10.1016/j.cirp.2024.04.084) · [PDF](<relevant papers/paper_miling.pdf>)
- Yue, Gao, Liu, Liang & Wang (2019). *A review of chatter vibration research in milling*. Chinese Journal of Aeronautics, 32(2), 215–242. [doi:10.1016/j.cja.2018.11.007](https://doi.org/10.1016/j.cja.2018.11.007) · [PDF](<relevant papers/main.pdf>)
- Campa, López de Lacalle, Lamikiz, Bilbao, Calleja & Peñafiel (2009). *Tool Deflection on Peripheral Milling*.

**Hyperparameter tuning**

- Akiba et al. (2019). *Optuna: A Next-generation Hyperparameter Optimization Framework*.
- Watanabe (2023). *Tree-Structured Parzen Estimator: Understanding Its Algorithm Components and Their Roles for Better Empirical Performance*. [arXiv:2304.11127](https://arxiv.org/abs/2304.11127) · [PDF](<relevant papers/tpse.pdf>)

**Guides**

- [PyTorch LSTM documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html)
- [TCN walkthrough](https://numb3r33.github.io/experiments/deeplearning/math/fastai/tsai/sequencemodelling/2021/12/22/temporal-convolutional-networks.html)
- [Transfer learning and freezing layers in PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/reference/advanced/transfer_learning)

---

Thanks for reading! If you work on machining dynamics, time-series models or simulated milling data, feel free to open an issue and start a discussion.
