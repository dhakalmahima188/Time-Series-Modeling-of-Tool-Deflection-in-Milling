# HI# Deep Learning for Force → Deflection Time Series in Milling

*As of 2026-10-24*

Companion to `milling_dl.py` and `milling_dl_experiments.ipynb`.

## Contents

1. [What the linear result already tells you](#1-what-the-linear-result-already-tells-you)
2. [Ways to frame fx, fy → dx, dy](#2-ways-to-frame-fx-fy--dx-dy)
3. [Data pipeline and evaluation protocol](#3-data-pipeline-and-evaluation-protocol)
4. [Architectures: theory, fit to this data, and the best picks](#4-architectures-theory-fit-to-this-data-and-the-best-picks)
5. [Training and optimisation](#5-training-and-optimisation)
6. [Hyperparameter tuning](#6-hyperparameter-tuning)
7. [Implementation map](#7-implementation-map)
8. [Experiment roadmap and ablations](#8-experiment-roadmap-and-ablations)
- [Theory A. Deep learning for time series, from first principles](#theory-a-deep-learning-for-time-series-from-first-principles)
- [Theory B. The equations behind each architecture](#theory-b-the-equations-behind-each-architecture)
- [Theory C. Optimisation and hyperparameter search](#theory-c-optimisation-and-hyperparameter-search)
9. [References and study material](#9-references-and-study-material)

---

## 1. What the linear result already tells you

Your 3 ms linear model is already a physical model: it is a discrete impulse response of the tool–spindle structure, and that is why it jumps from R² ≈ 0.65 (static) to R² ≈ 0.96 (test). Every deep-learning model below should be judged against that number, not against the static fit.

### The physics in one equation

The tool is (to first order) a linear, time-invariant mass–spring–damper system. Its deflection is the force convolved with the structure's impulse response matrix h(τ):

$$
\begin{bmatrix} d_x(t) \\ d_y(t) \end{bmatrix} = \int_0^{\infty} \begin{bmatrix} h_{xx}(\tau) & h_{xy}(\tau) \\ h_{yx}(\tau) & h_{yy}(\tau) \end{bmatrix} \begin{bmatrix} F_x(t-\tau) \\ F_y(t-\tau) \end{bmatrix} d\tau
$$

Sampled at 100 kHz and truncated after W samples, this becomes exactly your windowed regression:

$$
d_x[n] = b_0 + \sum_{k=0}^{W-1} h_{xx}[k]\,F_x[n-k] + \sum_{k=0}^{W-1} h_{xy}[k]\,F_y[n-k]
$$

So the 600 learned weights per output are 300-sample estimates of h_xx and h_xy (and h_yx, h_yy for dy). Plot `final_model.layer.weight` reshaped to (2 outputs, 2 inputs, 300 lags): you should see decaying oscillations whose frequency matches the dominant mode in your modal (tap-test) data. That plot is the best single sanity check you can show your professor.

### Why the static model fails

The static model assumes h(τ) is a delta: deflection = force / stiffness, instantly. Your zoom plot shows why that is wrong. After each tooth impact (tooth period ≈ 2.4 ms) the measured dx keeps ringing at roughly 0.3 ms per cycle (a mode around 3–4 kHz) while the force is already back to zero. Only force history can explain motion when the current force is zero. That is your answer to "what information does the history contain": the stored kinetic and elastic energy of the structure, i.e. its state.

### What deep learning can and cannot add

On one run of a near-linear system, a neural network can at best match the linear FIR plus a few percent. The realistic gains are:

- **Longer memory with fewer parameters.** A lightly damped mode decays over a time of 1/(ζωₙ). If ζ ≈ 2 % at 3.5 kHz, that is ≈ 2.3 ms per e-fold, so a 3 ms window truncates part of the ringing. Recurrent, state-space and modal models represent infinite memory with a handful of states.
- **Nonlinearity.** Speed-dependent spindle dynamics, process damping, contact stiffness, sensor nonlinearity and amplitude-dependent damping are all weak nonlinearities a network can absorb.
- **Generalisation across cutting conditions.** Train on several runs (different fz, speed, ae) and condition on the parameters. This is where DL earns its place.
- **Noise robustness and denoising** of a measured sensor chain that has its own dynamics.

What DL will not do is reveal physics on its own. Treat the FIR or a modal model as the baseline and the network as a residual learner on top of it (section 2, approach G).

---

## 2. Ways to frame fx, fy → dx, dy

The framing matters more than the architecture. For "predict deflection from measured force only", use B (sequence-to-sequence) with a G (hybrid) structure, and keep A as the like-for-like comparison with your linear model.

| Approach | Mapping | Typical models | Use it when | Watch out for |
| --- | --- | --- | --- | --- |
| A. Sequence-to-point | window F[n−W+1 … n] → d[n] | FIR/linear, MLP, 1D-CNN, Transformer on patches | Direct comparison with your current notebook | W is a hard memory limit; one forward pass per output sample, slow training |
| B. Sequence-to-sequence (causal) | F[0 … L] → d[0 … L] | TCN, LSTM/GRU, state-space (S4D/LRU), causal Transformer | Default for DL; one pass gives L predictions | Discard the first samples of each chunk (burn-in) because the hidden state starts at zero |
| C. NARX / autoregressive | F history + past d → d[n] | MLP-NARX, LSTM with teacher forcing | Only if deflection is also measured at run time (forecasting, control) | One-step-ahead R² is near 1 and meaningless; report free-run (simulation) error |
| D. State-space | x[n+1] = f(x[n], F[n]), d[n] = g(x[n]) | Linear SS, neural SS, SUBNET, Neural ODE | You want a compact, physical latent state | Training through long rollouts needs truncated BPTT or parallel scans |
| E. Frequency domain | D(ω) = H(ω) F(ω) | H1 FRF estimator, Fourier Neural Operator | Comparing with tap-test FRFs; stationary cutting | Leakage and windowing; poor for transients at entry and exit |
| F. Modal (physics-structured) | h(t) = Σ modes rₖ e^(−ζₖωₖt) sin(ω_d,ₖ t) | Differentiable modal filter, dynoNet | Interpretable parameters, initialised from modal tests | Too few modes underfits; needs a delay term for sensor latency |
| G. Hybrid residual | d = d_linear(F) + NN(F) | FIR or modal + TCN/GRU residual | Best accuracy with physics kept visible | Regularise the NN so it does not absorb the linear part |
| H. Conditioned multi-run | (F, process params) → d | Any of B–G plus FiLM or concatenated conditioning | You have several runs (fz, speed, ae, tool) | Validate leave-one-run-out, never within a run |

### Joint or separate dx and dy?

Predict them jointly with a 2-output head. The structure is coupled (h_xy and h_yx are not zero), shared hidden features help both, and it halves the compute. Standardise each target so the MSE weighs dx and dy equally, or the larger-variance dy dominates the loss.

### NARX vs simulation, briefly

If you feed past measured deflection into the model, one-step-ahead predictions look excellent because d[n] ≈ d[n−1] at 100 kHz. That is the same trap as your random split: neighbouring samples are near copies. For your use case, force is the only run-time input, so every model here is evaluated in simulation mode with force alone.

The inverse problem (deflection → force, i.e. force reconstruction from a displacement sensor) uses the same code with inputs and targets swapped and is a worthwhile second experiment.

---

## 3. Data pipeline and evaluation protocol

Get the protocol right before trying architectures: a leak-free chronological split, train-only scaling and system-identification metrics. Most "DL beats linear" claims on sensor data disappear when this is done properly.

### Preprocessing

1. **Cut region.** Your 10 % of max |F| threshold is reasonable. Keep a margin of a few windows of air cutting on each side so the model also learns "zero force → decaying deflection". The exact percentage barely matters once a margin is kept; check by moving it between 5 % and 20 %.
2. **Filtering.** The file is already `_filtered`, so find out which filter was used. Any LTI filter G applied identically to force and deflection leaves the transfer function unchanged (G∗d = h∗(G∗F)), so filtering is safe as long as both channels get the same one. Remove DC drift from the displacement sensor (high-pass around 1–10 Hz) and keep the band that contains your modes.
3. **Decimation (optional, recommended for DL).** If the modal test shows nothing important above about 8 kHz, low-pass and decimate by 2–4 (`scipy.signal.decimate`, zero-phase). Sequences become 2–4× shorter and recurrent models train much faster.
4. **Sensor alignment.** Cross-correlate F and d to check for a constant delay between the dynamometer and the displacement sensor. A causal model cannot use samples that arrive late; either shift by the measured delay or allow a few samples of look-ahead.
5. **Scaling.** Standardise inputs and targets with mean and std from the training block only. Your linear notebook could skip this; neural networks cannot.

### Splitting

Use contiguous blocks: train 70 %, validation 10 %, test 20 % of the cut, with a purge gap of at least W samples between blocks so no window straddles two sets. The validation block drives early stopping and hyperparameter search; the test block is touched once at the end.

Your random split scored higher because a window at sample n shares 299 of its 300 samples with the window at n+1. A random split puts near-copies of each test row into training, so it measures interpolation. Chronological splitting measures extrapolation in time, which is what deployment looks like. It is the standard in time-series work; the gold standard is leave-one-run-out across different experiments.

For more robust numbers within a single run, use blocked k-fold cross-validation: k contiguous blocks, each held out once, with purge gaps.

### Metrics

| Metric | What it tells you |
| --- | --- |
| R² per channel | Share of variance explained; your current headline number |
| RMSE (sensor units) and NRMSE = RMSE / std | Absolute and scale-free error; NRMSE ≈ √(1 − R²) |
| Fit % = 100 (1 − ‖y − ŷ‖ / ‖y − ȳ‖) | The standard system-identification score (MATLAB `compare`) |
| Peak error per tooth pass | Error on the maximum deflection, which drives form and surface error |
| Error split by phase | Engaged (force on) vs free vibration (force off); the static model fails mainly in free vibration |
| PSD and coherence of prediction vs measurement | Whether resonance peaks are reproduced in frequency and amplitude |
| Residual autocorrelation and residual–input cross-correlation | If residuals still correlate with past force, the model has not used all the information (classic Ljung test) |
| Block-bootstrap 95 % interval | Whether a difference between two models is real |

### Choosing the window length

Physically, W should cover 3–5 decay time constants of the slowest important mode, 1/(ζωₙ), which you can read from the modal test. Empirically, sweep W from 0.1 to 10 ms and plot validation NRMSE against W: the curve flattens where extra history stops helping. The learned FIR weights tell you the same thing: where they have decayed to noise, the window can end. Recurrent, state-space and modal models remove the question because their memory is not truncated.

---

## 4. Architectures: theory, fit to this data, and the best picks

Best picks for this data, in order: (1) a hybrid of a modal or FIR linear path plus a TCN residual, (2) a deep diagonal state-space model (S4D/LRU), (3) a plain TCN. GRU/LSTM and Transformers are worth running for comparison but are unlikely to win on one near-linear run. All of them are implemented in the attached code.

### 4.1 Linear FIR / ARX (baseline)

Your current model, written as `Conv1d(2, 2, kernel_size=W)` with left padding so it is causal. ARX adds past outputs and so becomes IIR (infinite memory with few coefficients). A strong, cheap upgrade is a regularised FIR with a stable-spline/TC kernel prior (Pillonetto & Ljung), which forces the coefficients to decay smoothly and lets W be long without overfitting. In PyTorch the equivalent is an L2 penalty that grows with lag.

### 4.2 MLP on windows (nonlinear FIR)

The window of 2·W values goes through 2–4 dense layers. This is a truncated Volterra series: any nonlinear function of the last W samples. It is the direct nonlinear version of your notebook, so it answers "does nonlinearity help at all?". With 600 inputs it has many weights and overfits easily; use dropout, weight decay and a decimated input.

### 4.3 1D-CNN and TCN (temporal convolutional network)

Stacked causal convolutions with dilations 1, 2, 4, …, 2^(L−1) and residual connections. The receptive field grows exponentially: with kernel k and two convolutions per block it is 1 + 2(k−1)(2^L − 1) samples, so k = 3 and L = 9 blocks cover 2,045 samples (≈ 20 ms at 100 kHz). It trains in parallel, has stable gradients and usually matches or beats LSTMs on sequence tasks (Bai et al., 2018). It is the strongest general-purpose default for sensor sequences. WaveNet's gated activation tanh(·)·σ(·) is a drop-in variant.

### 4.4 LSTM and GRU

A recurrent hidden state h[n] = f(h[n−1], F[n]) mirrors the physical state (displacement and velocity of each mode), so memory is unbounded. At 100 kHz the sequences are long: train on chunks of 2,000–10,000 samples, discard a burn-in of a few hundred samples per chunk, and decimate if possible. GRU has fewer parameters and usually performs the same. Keep them unidirectional: a bidirectional RNN is non-causal and can "see" the deflection that the future force will cause.

### 4.5 Transformers (causal encoder, PatchTST)

Self-attention lets every time step look at every other. Raw samples as tokens are too many (attention cost grows with sequence length squared), so group 16–32 samples into a patch token as in PatchTST. Transformers need a lot of data and are often matched by linear models on time series (Zeng et al., 2023, "Are Transformers Effective for Time Series Forecasting?"). Run one as a comparison; it becomes more interesting once you train on many runs.

### 4.6 Structured state-space models (S4, S4D, LRU, Mamba)

Each layer is a linear continuous-time system x′ = A x + B u, y = C x + D u, discretised and applied as a long convolution computed with FFTs, with a nonlinearity between layers. With diagonal complex A (S4D, LRU), every eigenvalue λ = −ζωₙ ± iωₙ√(1−ζ²) is literally a damped mode, which is exactly the physics of your tool. That makes deep SSMs the most natural pure-DL architecture here: long memory, few parameters, parallel training, and eigenvalues you can compare with the modal test. Mamba makes the parameters input-dependent (selective), which adds nonlinear, time-varying behaviour.

### 4.7 Modal physics layer and dynoNet

A differentiable modal filter with learnable natural frequency, damping and residue per mode and per input–output pair:

$$
h_{ij}(t) = \sum_{k=1}^{M} r_{ij,k}\, e^{-\zeta_k \omega_k t} \sin\left(\omega_k \sqrt{1-\zeta_k^2}\; t\right)
$$

With M = 4–8 modes this has a few dozen parameters, initialises from the tap-test FRF and reports physical numbers after training. dynoNet (Forgione & Piga, 2021) generalises the idea to rational transfer-function blocks interleaved with static nonlinearities (Wiener–Hammerstein structures), trained end-to-end.

### 4.8 Physics-informed and Neural ODE models

Write Mẍ + Cẋ + Kx = F + g_θ(x, ẋ, F), where g_θ is a small network for whatever the linear model misses, and integrate with a differentiable solver (Neural ODE) or penalise the ODE residual in the loss (PINN). Elegant and interpretable, but slow at 100 kHz; use after decimation, and only if you need the physical parameters themselves.

### 4.9 Hybrid residual (recommended final model)

d = d_lin(F) + NN(F). The linear path is the FIR or the modal layer; the network is a TCN or GRU that learns only the residual. Train in two stages (fit linear, then train the residual with the linear part frozen) and fine-tune jointly at a small learning rate. Add an L2 penalty on the residual output so it stays small. You get the linear model's guarantees and interpretability plus whatever nonlinearity exists, and the residual's size tells you how nonlinear the process really is.

### 4.10 Other options worth knowing

Echo state networks (reservoir computing, train only the readout), Fourier Neural Operators (learn the operator in frequency space), Koopman / DMD and SINDy (sparse identification of governing equations), Gaussian-process regression with stable-spline kernels, and gradient-boosted trees on engineered features. They are useful references but not first choices for this problem.

### Comparison

Expected behaviour on one near-linear 100 kHz run; these are judgements to be checked by your experiments, not measured results.

| Model | Memory | Typical parameters | Nonlinear | Interpretable | Training cost | Expected test R² vs FIR |
| --- | --- | --- | --- | --- | --- | --- |
| FIR (your model) | W samples | 1.2 k (W = 300) | No | High (impulse response) | Seconds (least squares) | Baseline ≈ 0.96 |
| Modal layer | Unlimited | 20–100 | No | Very high (ω, ζ, residues) | Minutes | Similar; better if W truncates ringing |
| MLP on windows | W samples | 50–500 k | Yes | Low | Minutes | Similar; overfit risk |
| TCN | 1–5 k samples | 20–200 k | Yes | Low | Minutes | Slightly better |
| GRU / LSTM | Unlimited | 10–100 k | Yes | Low | Slow at 100 kHz | Similar to slightly better |
| Transformer (patched) | Window length | 50–500 k | Yes | Attention maps | Moderate to high | Similar or worse on one run |
| Deep SSM (S4D/LRU) | Unlimited | 10–100 k | Yes | Medium (eigenvalues = modes) | Minutes | Slightly better |
| Hybrid modal/FIR + TCN | Unlimited | Linear + 20–100 k | Yes | High for linear part | Minutes | Best expected |

---

## 5. Training and optimisation

Train every network as causal sequence-to-sequence on random chunks with a burn-in, AdamW with a one-cycle learning-rate schedule, gradient clipping and early stopping on validation NRMSE. The attached `train_model` does exactly this.

### Linear models do not need Adam

Your notebook found Adam at R² 0.952 / 0.965 against least squares at 0.959 / 0.968. That gap is under-convergence: with 600 unscaled, highly correlated inputs the problem is badly conditioned, so gradient descent creeps along. For anything linear, solve it in closed form (the code solves the FIR from correlations, which also scales to windows of 10–20 ms). Use gradient descent only when the model is nonlinear, or to fine-tune a linear part jointly with a network.

### Losses

- **MSE on standardised targets** is the default and weighs dx and dy equally.
- **Huber** (smooth L1) if there are spikes or sensor glitches.
- **MSE + log-spectrum term** (`loss="mse+spec"`) pushes the model to reproduce resonance peaks, which plain MSE tends to smooth out.
- **Peak-weighted MSE** if the maximum deflection per tooth pass is what the application cares about.

### Optimiser and schedule

AdamW (Adam with decoupled weight decay) at a peak learning rate of 3×10⁻⁴ to 3×10⁻³, a one-cycle or cosine schedule with about 10 % warm-up, and gradient-norm clipping at 1.0 (essential for RNNs). Run a learning-rate range test once per architecture: increase the rate exponentially over a few hundred steps and take a value about 10× below where the loss blows up.

### Batching for long signals

One run has about 250,000 cut samples, i.e. one very long sequence. Sample random chunks of 2,000–8,000 samples per step (random start positions act as data augmentation) and do not score the first `burn_in` samples, because the hidden state or convolution buffer starts empty there. Burn-in should be at least the model's receptive field. At inference, slide over the block in long segments, each preceded by enough force history to warm the model up.

### Regularisation

Weight decay, dropout of 0–0.3, early stopping with patience of 5–10 epochs, and small models first. Adding small Gaussian noise to the force input during training mimics sensor noise and improves robustness. For the hybrid model, initialise the residual branch near zero and penalise its output so the linear part keeps the explainable share.

### Practical recipe

1. Reproduce the least-squares FIR result with the new pipeline before training anything else.
2. Overfit a single chunk with each new architecture; if it cannot, there is a bug.
3. Train with defaults, look at the zoomed prediction plot and the spectrum, then tune.
4. Report the mean and spread over at least 3 random seeds; differences of 0.002 in R² are usually noise.
5. On a GPU, enable mixed precision (`amp=True`) and optionally `torch.compile`; on CPU, decimate by 2–4 first.

---

## 6. Hyperparameter tuning

Use Bayesian optimisation (Optuna's TPE sampler) with Hyperband pruning, 30–50 trials per architecture, on the validation block only; then retrain the best configuration with 3 seeds and score the test block once. `run_study` in the code implements this.

### Methods, from simplest to strongest

| Method | Idea | Use it for |
| --- | --- | --- |
| Grid search | Every combination of a few values | One or two parameters, e.g. the FIR window sweep |
| Random search | Sample configurations at random | Quick baseline; beats grid because only a few parameters matter (Bergstra & Bengio, 2012) |
| Bayesian optimisation (GP, TPE) | Model which regions give good scores, sample there next | Default for 4–10 parameters; TPE in Optuna and Hyperopt, GP in Ax/BoTorch |
| Successive halving, Hyperband, ASHA | Start many trials, stop the bad ones after a few epochs | Cuts compute 3–10×; combine with TPE (as BOHB does) |
| Population-based training | Copy and mutate the best running trials | Learning-rate and regularisation schedules; Ray Tune |
| CMA-ES / evolutionary | Evolve a population of continuous configurations | Many continuous parameters, large budgets |
| Multi-objective (NSGA-II) | Pareto front of accuracy vs size or latency | Choosing a model for real-time use on a machine controller |

### What to tune, in order of impact

1. Learning rate (log scale, 10⁻⁴ to 3×10⁻³).
2. Memory: receptive field (TCN blocks and kernel), window length (MLP), sequence chunk length (RNN, SSM).
3. Capacity: width and depth.
4. Regularisation: dropout, weight decay (log scale), input noise.
5. Batch size and schedule details last.

The search spaces used by `suggest()`:

| Model | Parameters searched |
| --- | --- |
| TCN | channels {32, 64, 128}; kernel {3, 5, 7}; blocks 6–11; dropout 0–0.3 |
| GRU / LSTM | hidden {32, 64, 128, 256}; layers 1–3; dropout 0–0.3 |
| Deep SSM | d_model {32, 64, 128}; layers 2–6; state {32, 64, 128}; dropout 0–0.3 |
| Transformer | patch {8, 16, 32}; d_model {32, 64, 128}; heads {2, 4}; layers 2–4; dropout 0–0.3 |
| MLP | window {1, 2, 3, 5} ms; hidden {64–512}; layers 1–4; dropout 0–0.4 |
| Modal | number of modes 2–12; initial damping 0.005–0.1 |
| All | learning rate, weight decay, chunk length {2048, 4096, 8192} |

### Rules that keep the comparison fair

- Give every architecture the same tuning budget (trials and GPU time); otherwise you compare tuning effort, not models.
- Tune at low fidelity (decimated data, fewer epochs), then confirm the top 3 configurations at full fidelity.
- Never look at the test block during tuning. With several runs, tune on some runs and test on a held-out run.
- Inspect the study: `optuna.visualization.plot_param_importances` (fANOVA) shows which parameters matter, and `plot_optimization_history` shows whether more trials would help.
- Store studies in SQLite (`storage="sqlite:///milling_hpo.db"`) so they can be resumed and viewed in `optuna-dashboard`.

Tools worth knowing: Optuna (used here), Ray Tune (ASHA, PBT, multi-GPU), Weights & Biases Sweeps (tracking plus search), Ax/BoTorch (Gaussian-process Bayesian optimisation).

---

## 7. Implementation map

The code is two files: `milling_dl.py` (the library) and `milling_dl_experiments.ipynb` (runs everything in the order of section 8). Put both next to your `Neue Versuchsreihe` folder; if the data file is not found, the notebook falls back to a synthetic run with the same structure so you can test the pipeline first.

### One interface for every model

Every model is causal sequence-to-sequence: `forward(x)` takes force of shape (batch, time, 2) and returns deflection of shape (batch, time, 2), where output sample n depends only on inputs 0…n. That is why one training loop, one evaluation function, one Optuna objective and one ablation suite serve all architectures. Each model also exposes `context`, the force history it needs, which sets the burn-in during training and the overlap during inference.

### What is in `milling_dl.py`

| Part | Functions and classes | Purpose |
| --- | --- | --- |
| Data | `load_run`, `prepare`, `DataConfig`, `blocked_folds`, `make_synthetic_run` | Cut detection with air-cut margin, optional decimation, chronological 70/10/20 split with purge gap, train-only scaling, blocked k-fold |
| Linear baselines | `fit_fir_lstsq`, `fir_predict`, `fir_window_sweep` | Exact least-squares MIMO FIR solved from correlations, so 20 ms windows take seconds |
| Physics models | `FIR`, `ModalFilter` | FIR as a causal Conv1d (initialisable from least squares); differentiable modal filter with learnable f, ζ and residues |
| Neural models | `WindowMLP`, `TCN`, `RNN` (GRU/LSTM), `PatchCausalTransformer`, `DeepSSM` | Sections 4.2–4.6; the Transformer uses only completed patches plus a local causal path, so it never sees future force |
| Hybrid | `Hybrid`, `fit_hybrid` | FIR from least squares, frozen; residual network trained from ≈ 0; then a short joint fine-tune |
| Training | `TrainConfig`, `train_model`, `fit_and_report`, `predict_range`, `evaluate_block` | Random chunks with burn-in, AdamW + one-cycle, clipping, early stopping, optional AMP, input noise and spectral loss |
| Metrics | `metrics`, `phase_metrics`, `peak_errors`, `spectra`, `residual_tests`, `block_bootstrap_ci` | R², RMSE, NRMSE, fit %, engaged vs free-vibration error, peak-to-peak error per tooth pass, PSD and coherence, Ljung-style residual tests, bootstrap intervals |
| Tuning | `suggest`, `run_study` | Optuna TPE sampler with Hyperband pruning over the search spaces in section 6 |
| Ablation | `history_ablation` | Static vs real history vs noise history vs shuffled history at equal input count |

### Minimal usage

```python
import milling_dl as mdl
from milling_dl import DataConfig, TrainConfig

prep = mdl.prepare(mdl.load_run(DATA_PATH), DataConfig(decimate=2))

# exact linear baseline
h = mdl.fit_fir_lstsq(prep.F[slice(*prep.blocks['train'])], prep.D[slice(*prep.blocks['train'])], prep.ms(3))

# any neural model
out = mdl.fit_and_report('tcn', prep, {'channels': 64, 'blocks': 9}, TrainConfig(epochs=20))
print(mdl.results_table(out['rows']))

# hybrid and tuning
hyb = mdl.fit_hybrid(prep, window_ms=3, residual='tcn')
study = mdl.run_study(prep, 'ssm', n_trials=30, storage='sqlite:///milling_hpo.db')
```

### Practical notes

- `DECIMATE = 2` (50 kHz) is the notebook default. Check the modal test first: nothing important should sit above about 40 % of the new sampling rate.
- On a CPU, a TCN epoch at 50 kHz takes tens of seconds; GRU, LSTM and the Transformer are slower. Run a subset of `MODELS` first, or use a GPU (set automatically, with mixed precision on CUDA).
- For multiple runs, fit the scaler on the training runs only and reuse it for the held-out run; `prepare` currently fits one scaler per run, so pass shared statistics when you extend it.
- Tested end to end on synthetic data: every model trains and predicts. In a short run the modal layer reached test R² 0.987 / 0.997 with 42 parameters and the TCN 0.989 / 0.995. These numbers say the code works, not how the models will rank on your real data.

---

## 8. Experiment roadmap and ablations

Run the experiments in this order; each phase answers a question your professor is likely to ask, and a DL model only "wins" if its gain over the FIR exceeds the seed spread and the bootstrap interval on data it has not seen.

1. **Reproduce the linear result** in the new pipeline (closed-form FIR, chronological split with purge). Plot the learned impulse responses and compare their spectrum with the tap-test FRF.
2. **Prove the gain is dynamics, not input count** with `history_ablation`:
    1. static model (2 inputs);
    2. real force history (2W inputs);
    3. current force + W−1 lags of white noise (same input count, no history);
    4. current force + W−1 lags of time-shuffled force (same amplitudes, no temporal order).

    Only (2) should beat (1). Add two more checks: the FIR's frequency response should peak at the modal-test frequencies, and its residual–force cross-correlation should fall inside the confidence band.
3. **Window sweep** from 0.1 to 20 ms with `fir_window_sweep`; pick W where validation NRMSE flattens.
4. **DL benchmark with defaults**: modal, MLP, TCN, GRU, LSTM, deep SSM, Transformer, hybrid. Record R², NRMSE, engaged vs free-vibration RMSE, parameters and training time, plus the spectrum plot.
5. **Tune the best three plus the hybrid** with Optuna at equal budgets; retrain with 3 seeds; bootstrap the test metric.
6. **Generalise across runs** in the test series (other feeds, speeds, engagements): leave-one-run-out, then the conditioned model (approach H). This is where a network should clearly beat a single FIR, because the FIR is fitted to one operating point.
7. **Interpret**: compare the modal layer's frequencies and damping and the SSM eigenvalues with the modal test; report the hybrid's residual share as a measure of how nonlinear the process is.

### Results log

Static and FIR rows are from your notebook (chronological test block). Fill the rest as runs finish.

| Model | Test R² dx | Test R² dy | Test NRMSE (mean) | Parameters | Train time | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| Static linear (W = 1) | 0.647 | 0.679 | | 6 | seconds | |
| FIR least squares (3 ms) | 0.959 | 0.962 | | 1,202 | seconds | |
| Modal layer | | | | | | |
| MLP on windows | | | | | | |
| TCN | | | | | | |
| GRU | | | | | | |
| LSTM | | | | | | |
| Deep SSM | | | | | | |
| Transformer | | | | | | |
| Hybrid FIR + TCN | | | | | | |

---

## Theory A. Deep learning for time series, from first principles

Every model in this doc approximates one object: a causal, time-invariant operator G that maps the force history to the current deflection. Deep learning is a way to pick that operator from a very flexible family by minimising prediction error on data.

### A.1 The learning problem

We look for parameters θ of a model f_θ that minimise the empirical risk on the training block, plus a regulariser R:

$$
\theta^{*} = \arg\min_{\theta}\; \frac{1}{N}\sum_{n=1}^{N} \left\lVert d[n] - f_{\theta}\left(F[0..n]\right) \right\rVert_2^2 \;+\; \lambda\, R(\theta)
$$

Minimising the squared error is the same as maximum-likelihood estimation when the measurement noise is Gaussian: d[n] = G(F)[n] + e[n], e ~ N(0, σ²). Weight decay (R = ‖θ‖²) is the same as a Gaussian prior on the weights. So a trained network is a maximum a-posteriori estimate of the operator, and your least-squares FIR is the special case where f_θ is linear.

### A.2 Why neural networks can represent this operator

The classical nonlinear generalisation of your convolution is the Volterra series:

$$
d(t) = h_0 + \int h_1(\tau)\,F(t-\tau)\,d\tau + \iint h_2(\tau_1,\tau_2)\,F(t-\tau_1)\,F(t-\tau_2)\,d\tau_1\, d\tau_2 + \dots
$$

Your linear model keeps only h₁. Boyd and Chua (1985) showed that any causal, time-invariant operator with *fading memory* (the influence of old inputs decays, which is true of any damped structure) can be approximated arbitrarily well by a finite-memory nonlinear model. Combined with the universal approximation theorem for neural networks, this is the theoretical licence for every architecture here: an MLP on a window, a TCN, an RNN or an SSM can each approximate G to any accuracy, given enough capacity and data. They differ in how efficiently they do it, which is the inductive bias (A.5).

### A.3 Backpropagation and backpropagation through time

Gradients come from the chain rule applied backwards through the computation graph. For a recurrent model with state h[n] = φ(h[n−1], F[n]), the loss at step n depends on every earlier state, and the gradient contains products of Jacobians:

$$
\frac{\partial \mathcal{L}_n}{\partial h[k]} = \frac{\partial \mathcal{L}_n}{\partial h[n]} \prod_{j=k+1}^{n} \frac{\partial h[j]}{\partial h[j-1]}
$$

If those Jacobians have norms below 1, the product shrinks exponentially with n − k (vanishing gradients: the model cannot learn long memory); above 1, it explodes. At 100 kHz a 3 ms memory is 300 steps, so this matters. The remedies are exactly the design features in section 4: the LSTM's additive cell state, the residual connections of TCNs, the stable linear recurrence of SSMs (eigenvalues inside the unit circle), gradient clipping, and decimation (fewer steps per millisecond). Truncated BPTT, training on chunks of a few thousand samples, bounds the cost.

### A.4 Causality, time invariance and stability

Three physical properties of the tool should be properties of the model:

- **Causality**: d[n] may depend only on F[0..n]. Enforced by left-padded convolutions, unidirectional recurrence and causal attention masks.
- **Time invariance**: shifting the force in time shifts the deflection. Convolutions and recurrences with shared weights give this for free; absolute positional encodings in Transformers break it slightly.
- **Stability (BIBO)**: bounded force gives bounded deflection. A linear recurrence is stable when every eigenvalue satisfies |λ| < 1 in discrete time (Re λ < 0 in continuous time). The SSM and modal layers in the code parametrise eigenvalues so this always holds.

### A.5 Inductive bias: matching the architecture to the physics

| Architecture | Built-in assumption | Fit to milling deflection |
| --- | --- | --- |
| MLP on a window | Nothing about time order; memory = window | Weak: must learn time invariance from data |
| CNN / TCN | Locality and time invariance (shared kernels) | Good: convolution is the physics |
| RNN / LSTM / GRU | A compressed state carries the past | Good: the structure has a state (displacement, velocity) |
| Transformer | Any time step may matter; content-based lookup | Weak on one run: the physics is not content-addressed |
| SSM / modal | Linear damped modes, then nonlinear mixing | Very good: matches mass–spring–damper dynamics |

A stronger correct bias means less data is needed. That is why modal and SSM models can match a 1,200-parameter FIR with tens of parameters.

### A.6 Generalisation with autocorrelated data

The training block has about 200,000 samples, but they are not independent. Consecutive samples at 100 kHz are nearly identical, and the signal repeats every tooth pass (≈ 2.4 ms). The *effective* number of independent examples is closer to the number of tooth passes, roughly 800 in the training block. That is small for a network with 100,000 parameters, which is why regularisation, early stopping, small models and the chronological split matter so much, and why a random split looks optimistic (it tests on near-copies of training samples).

A second limit is distribution shift: a model trained at one feed, speed and engagement has seen one operating point. Nothing in the theory guarantees it extrapolates to another; that has to be tested with leave-one-run-out validation.

### A.7 Teacher forcing vs free-run

If past deflection is used as an input (NARX), training usually feeds the *measured* past (teacher forcing) while deployment would feed the model's *own* past predictions. Errors then accumulate (exposure bias). Models that take only force as input, as recommended here, avoid the problem entirely: training and deployment see the same inputs.

---

## Theory B. The equations behind each architecture

Each architecture is a different way of writing the causal operator from Theory A. Notation: u[n] is the input (Fx, Fy) at sample n, y[n] the predicted (dx, dy), σ a sigmoid, ⊙ element-wise product.

### B.1 MLP on a window

The window x[n] = (u[n], u[n−1], …, u[n−W+1]) passes through layers of affine maps and nonlinearities:

$$
z^{(\ell)} = \phi\left(W^{(\ell)} z^{(\ell-1)} + b^{(\ell)}\right),\qquad z^{(0)} = x[n],\qquad y[n] = W^{(out)} z^{(L)} + b^{(out)}
$$

With φ removed this collapses to your FIR. With φ (GELU, ReLU) it is a truncated Volterra model of any order.

### B.2 Causal dilated convolution and TCN

One causal convolution with kernel size K and dilation q:

$$
y_c[n] = b_c + \sum_{i}\sum_{k=0}^{K-1} w_{c,i}[k]\; u_i[n - q\,k]
$$

A TCN stacks residual blocks z ← z + Conv(GELU(Conv(z))) with dilations q = 1, 2, 4, …, 2^(B−1). With two convolutions per block, the receptive field is

$$
R = 1 + 2(K-1)\sum_{b=0}^{B-1} 2^{b} = 1 + 2(K-1)(2^{B}-1)
$$

so memory grows exponentially with depth while parameters grow linearly. A single block with K = W and no nonlinearity is your FIR again.

### B.3 Recurrent networks

A plain RNN keeps a hidden state: h[n] = tanh(W_h h[n−1] + W_u u[n] + b), y[n] = C h[n]. It suffers from the vanishing gradients of A.3. The LSTM adds a cell state c that is updated additively, controlled by gates:

$$
\begin{aligned}
i[n] &= \sigma(W_i u[n] + U_i h[n-1] + b_i) &&\text{input gate}\\
f[n] &= \sigma(W_f u[n] + U_f h[n-1] + b_f) &&\text{forget gate}\\
o[n] &= \sigma(W_o u[n] + U_o h[n-1] + b_o) &&\text{output gate}\\
g[n] &= \tanh(W_g u[n] + U_g h[n-1] + b_g) &&\text{candidate}\\
c[n] &= f[n]\odot c[n-1] + i[n]\odot g[n]\\
h[n] &= o[n]\odot \tanh(c[n])
\end{aligned}
$$

Because c[n] = f ⊙ c[n−1] + …, the gradient along the cell path is multiplied by f rather than by a weight matrix, so with f near 1 it can travel hundreds of steps. The GRU merges the gates:

$$
\begin{aligned}
z[n] &= \sigma(W_z u[n] + U_z h[n-1]),\quad r[n] = \sigma(W_r u[n] + U_r h[n-1])\\
\tilde h[n] &= \tanh\left(W_h u[n] + U_h (r[n]\odot h[n-1])\right)\\
h[n] &= (1 - z[n])\odot h[n-1] + z[n]\odot \tilde h[n]
\end{aligned}
$$

Physically, h[n] plays the role of the modal displacements and velocities; the gates let the network learn amplitude-dependent behaviour that a linear state cannot.

### B.4 Attention and the Transformer

Tokens (here, patches of P samples, embedded to dimension d) form matrices of queries Q, keys K and values V. Scaled dot-product attention with a causal mask M (0 on and below the diagonal, −∞ above):

$$
\mathrm{Attn}(Q,K,V) = \mathrm{softmax}\left(\frac{QK^{\top}}{\sqrt{d}} + M\right) V
$$

Each output token is a weighted average of past tokens, with weights computed from content. Multi-head attention runs several of these in parallel; each Transformer layer adds a feed-forward MLP, residual connections and layer normalisation. Position must be injected explicitly (learned or sinusoidal encodings), because attention itself is order-blind. Cost is O(T²) in the number of tokens T, which is why patching (T = L / P) is needed at 100 kHz. In the code, the output for a sample in patch j uses only completed patches ≤ j−1 plus a local causal convolution, so causality is exact.

### B.5 Structured state-space models (S4, S4D, LRU, Mamba)

Start from a continuous-time linear system per channel:

$$
\dot{x}(t) = A x(t) + B u(t),\qquad y(t) = C x(t) + D u(t)
$$

Discretise with step Δ (zero-order hold):

$$
\bar A = e^{\Delta A},\qquad \bar B = A^{-1}\left(e^{\Delta A} - I\right)B,\qquad x[n] = \bar A x[n-1] + \bar B u[n],\quad y[n] = C x[n] + D u[n]
$$

Unrolling the recurrence shows it is a convolution with kernel K = (C B̄, C Ā B̄, C Ā² B̄, …). With diagonal A = diag(λ₁, …, λ_N) the kernel is a sum of exponentials:

$$
K[k] = \sum_{i=1}^{N} C_i \bar B_i\, e^{k \Delta \lambda_i},\qquad \lambda_i = -\zeta_i\omega_i \pm j\,\omega_i\sqrt{1-\zeta_i^{2}}
$$

That is exactly a sum of damped modes: each complex eigenvalue λᵢ is a natural frequency ωᵢ and damping ζᵢ. Training computes K once and applies it with an FFT in O(L log L); inference can run the recurrence step by step in real time. A deep SSM stacks such layers (one per channel, H channels) with GELU/GLU mixing between them, which adds the nonlinearity. Stability is guaranteed by parametrising Re λ = −exp(·) < 0. Mamba makes Δ, B and C functions of the input, so the effective dynamics change with the signal (selective, input-dependent memory).

### B.6 The modal model

Modal decomposition of the tool–spindle structure: each mode q_m obeys a single-degree-of-freedom equation driven by the projected force,

$$
\ddot q_m + 2\zeta_m\omega_m \dot q_m + \omega_m^{2} q_m = \boldsymbol{\phi}_m^{\top}\mathbf{F}(t),\qquad \mathbf d(t) = \sum_m \boldsymbol{\phi}_m\, q_m(t)
$$

with frequency response and impulse response

$$
H_{ij}(\omega) = \sum_{m} \frac{r_{ij,m}}{\omega_m^{2} - \omega^{2} + 2j\,\zeta_m\omega_m\omega},\qquad h_{ij}(t) = \sum_m \frac{r_{ij,m}}{\omega_{d,m}}\, e^{-\zeta_m\omega_m t}\sin(\omega_{d,m} t)
$$

where r_ij,m = φ_i,m φ_j,m are the residues and ω_d = ω√(1−ζ²). The `ModalFilter` layer learns ω, ζ and r by gradient descent through this formula. It is the same object your tap test measures, so its parameters can be initialised from, and checked against, the modal test.

### B.7 Neural ODEs and physics-informed models

Add a learned correction to the modal equation and integrate it numerically:

$$
\mathbf M\ddot{\mathbf x} + \mathbf C\dot{\mathbf x} + \mathbf K\mathbf x = \mathbf F(t) + g_{\theta}(\mathbf x, \dot{\mathbf x}, \mathbf F)
$$

A Neural ODE back-propagates through the solver (or uses the adjoint method, which solves a second ODE backwards for memory-efficient gradients). A PINN instead adds the squared ODE residual to the loss, so the network's output is pushed to satisfy the physics even where data are sparse.

### B.8 The hybrid decomposition

$$
\hat d[n] = \underbrace{(h * F)[n]}_{\text{linear, interpretable}} + \underbrace{N_{\theta}(F[0..n])}_{\text{nonlinear residual}}
$$

The split is not unique: N_θ could also learn part of the linear behaviour. Fitting h first by least squares, starting N_θ at zero and penalising ‖N_θ‖² makes the linear path explain everything it can, so the residual's variance share becomes a meaningful measure of nonlinearity.

---

## Theory C. Optimisation and hyperparameter search

Training finds the weights θ for fixed hyperparameters λ (learning rate, width, depth, dropout); hyperparameter search finds λ itself. Both are optimisation problems, but of very different kinds: the first has gradients, the second is a noisy, expensive black box.

### C.1 Gradient descent and why your linear Adam run was slow

Mini-batch stochastic gradient descent updates θ ← θ − η g, where g is the gradient on a random batch (an unbiased estimate of the full gradient). For the linear least-squares problem the loss surface is a quadratic bowl with Hessian XᵀX / N, and plain gradient descent converges at a rate set by its condition number:

$$
\kappa = \frac{\lambda_{\max}(X^{\top}X)}{\lambda_{\min}(X^{\top}X)},\qquad \lVert\theta_t - \theta^{*}\rVert \le \left(1 - \tfrac{1}{\kappa}\right)^{t}\, \lVert\theta_0 - \theta^{*}\rVert
$$

Neighbouring lags at 100 kHz are almost identical, so XᵀX is nearly singular and κ is huge; unscaled inputs make it worse. That is why 1,000 Adam epochs stopped short of the exact solution, and why the closed-form normal equations (XᵀX + αI)θ = Xᵀy are the right tool for linear models. The ridge term αI also caps κ.

### C.2 Adam and AdamW

Adam keeps running averages of the gradient and its square and scales each parameter's step individually:

$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1-\beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^{2}\\
\hat m_t &= \frac{m_t}{1-\beta_1^{t}}, \qquad \hat v_t = \frac{v_t}{1-\beta_2^{t}}\\
\theta_t &= \theta_{t-1} - \eta_t\left(\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda_{wd}\,\theta_{t-1}\right)
\end{aligned}
$$

The last term is AdamW's decoupled weight decay: it shrinks weights directly instead of adding λ‖θ‖² to the loss, which in Adam would be rescaled by √v and lose its regularising meaning. Defaults β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸.

### C.3 Learning-rate schedules

A large rate early explores; a small rate late settles into a minimum. Cosine annealing from η_max to η_min over T steps:

$$
\eta_t = \eta_{\min} + \tfrac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\frac{\pi t}{T}\right)
$$

One-cycle (used in the code) first warms up linearly for about 10 % of the steps, which protects Adam's second-moment estimate while it is still poor, then decays with a cosine. Gradient clipping rescales g whenever ‖g‖ exceeds a threshold, preventing the occasional exploding step in recurrent models.

### C.4 Regularisation as prior knowledge

| Technique | What it does | Bayesian or classical reading |
| --- | --- | --- |
| Weight decay | Shrinks weights towards 0 | Gaussian prior on weights |
| Dropout | Randomly zeroes activations in training | Averaging over an ensemble of sub-networks; approximate Bayesian inference |
| Early stopping | Stops when validation error rises | For linear models, close to L2 regularisation |
| Input noise | Perturbs the force during training | Tikhonov regularisation; robustness to sensor noise |
| Lag-weighted ridge on the FIR | Penalises late lags more | Prior that the impulse response decays (stable-spline idea) |

All of them trade a little bias for a large reduction in variance, which is what the small effective sample size in A.6 calls for.

### C.5 Hyperparameter search as black-box optimisation

The goal is λ* = argmin V(λ), where V is the validation NRMSE after training with λ. V has no gradient, is noisy (seed-dependent) and costs minutes per evaluation.

**Random search beats grid search** when only a few of D hyperparameters matter: n random trials test n distinct values of each important parameter, a grid only n^(1/D).

**Gaussian-process Bayesian optimisation** fits a surrogate model of V and picks the next λ by maximising expected improvement over the best value so far, V*:

$$
\mathrm{EI}(\lambda) = \mathbb{E}\left[\max\left(0,\; V^{*} - V(\lambda)\right)\right] = (V^{*}-\mu)\,\Phi(z) + \sigma\,\varphi(z),\qquad z = \frac{V^{*}-\mu(\lambda)}{\sigma(\lambda)}
$$

It balances exploitation (low predicted μ) against exploration (high uncertainty σ).

**TPE (Optuna's default)** turns the problem around. It splits past trials at a quantile γ into good and bad, fits densities l(λ) to the good and g(λ) to the bad, and samples where the ratio is high:

$$
\lambda_{next} = \arg\max_{\lambda}\; \frac{l(\lambda)}{g(\lambda)}, \qquad l(\lambda) = p(\lambda \mid V < V_{\gamma}),\quad g(\lambda) = p(\lambda \mid V \ge V_{\gamma})
$$

Maximising l/g is equivalent to maximising expected improvement under this model, and it handles categorical and conditional parameters naturally.

**Successive halving and Hyperband** spend the budget unevenly. Start n trials with a small budget r (a few epochs), keep the best 1/η, give them η× more budget, and repeat. Hyperband runs several such brackets with different trade-offs between many-cheap and few-expensive trials, so it does not need to know in advance how early a bad configuration can be recognised. In the code, each trial reports validation NRMSE every epoch and the Hyperband pruner stops it if it falls behind its bracket.

### C.6 Is a difference real?

Training is random (initialisation, chunk sampling), so a single run is one sample from a distribution. Train with at least 3 seeds and compare means relative to the seed spread. On the test block, the moving-block bootstrap resamples contiguous blocks (about 10 ms, longer than the signal's correlation time), recomputes the metric, and gives a 95 % interval that respects autocorrelation. A model beats the FIR only if its interval clears the FIR's.

---

## 9. References and study material

Start with the three marked ★: they map most directly onto this problem. Titles, authors and arXiv IDs are listed from memory and were not looked up here, so confirm each before citing it in a report.

### Milling dynamics (the physics your model should agree with)

| Reference | Why read it |
| --- | --- |
| ★ Y. Altintas, *Manufacturing Automation: Metal Cutting Mechanics, Machine Tool Vibrations, and CNC Design* (Cambridge) | Cutting-force models, FRFs, structural dynamics in milling |
| T. Schmitz, K. S. Smith, *Machining Dynamics: Frequency Response to Improved Productivity* (Springer) | Tap testing, FRF measurement, tool-point dynamics; practical and readable |
| Y. Altintas, E. Budak, "Analytical prediction of stability lobes in milling", CIRP Annals, 1995 | How the force–deflection loop creates chatter; context for nonlinear behaviour |

### System identification (the right lens for force → deflection)

| Reference | Why read it |
| --- | --- |
| ★ L. Ljung, *System Identification: Theory for the User* (Prentice Hall) | FIR, ARX, output-error models, residual tests, validation |
| ★ G. Pillonetto, A. Aravkin, D. Gedon, L. Ljung, A. Ribeiro, T. Schön, "Deep networks for system identification: a survey" (arXiv 2301.12832) | Bridges your linear model and every DL architecture in section 4 |
| J. Schoukens, L. Ljung, "Nonlinear system identification: a user-oriented road map", IEEE Control Systems Magazine, 2019 | When and how to add nonlinearity |
| M. Forgione, D. Piga, "dynoNet: a neural network architecture for learning dynamical systems" (arXiv 2006.02250) | Transfer-function layers inside networks (section 4.7) |
| G. Pillonetto, L. Ljung et al., work on kernel-regularised FIR (stable-spline / TC kernels) | Long FIR windows without overfitting |
| Nonlinear system identification benchmarks (Silverbox, Wiener–Hammerstein) | Standard datasets to test methods on |

### Architectures

| Reference | Model |
| --- | --- |
| S. Bai, J. Z. Kolter, V. Koltun, "An empirical evaluation of generic convolutional and recurrent networks for sequence modeling" (arXiv 1803.01271) | TCN |
| A. van den Oord et al., "WaveNet" (arXiv 1609.03499) | Dilated causal convolutions, gated activations |
| S. Hochreiter, J. Schmidhuber, "Long short-term memory", 1997; K. Cho et al., 2014 (GRU) | LSTM, GRU |
| A. Vaswani et al., "Attention is all you need", 2017 | Transformer |
| Y. Nie et al., "A time series is worth 64 words" (arXiv 2211.14730) | PatchTST |
| A. Zeng et al., "Are Transformers effective for time series forecasting?" (arXiv 2205.13504) | Why linear baselines are hard to beat |
| A. Gu, K. Goel, C. Ré, "Efficiently modeling long sequences with structured state spaces" (arXiv 2111.00396) | S4 |
| A. Gu et al., "On the parameterization and initialization of diagonal state space models", 2022 | S4D (the layer in the code) |
| A. Orvieto et al., "Resurrecting recurrent neural networks for long sequences" (arXiv 2303.06349) | LRU |
| A. Gu, T. Dao, "Mamba" (arXiv 2312.00752) | Selective state spaces |
| R. T. Q. Chen et al., "Neural ordinary differential equations" (arXiv 1806.07366) | Neural ODE |
| M. Raissi, P. Perdikaris, G. Karniadakis, "Physics-informed neural networks", J. Comput. Phys., 2019 | PINN |
| Z. Li et al., "Fourier neural operator" (arXiv 2010.08895) | Operator learning in frequency space |

### Training, tuning and evaluation

| Reference | Topic |
| --- | --- |
| T. Akiba et al., "Optuna" (arXiv 1907.10902) | The tuning framework used here |
| J. Bergstra, Y. Bengio, "Random search for hyper-parameter optimization", JMLR 2012 | Why random beats grid |
| J. Bergstra et al., "Algorithms for hyper-parameter optimization", NeurIPS 2011 | TPE |
| L. Li et al., "Hyperband" (arXiv 1603.06560); S. Falkner et al., "BOHB", 2018 | Early stopping of bad trials |
| I. Loshchilov, F. Hutter, "Decoupled weight decay regularization" (AdamW) | Optimiser |
| L. Smith, one-cycle learning-rate papers (2017–2018) | Schedule and LR range test |
| C. Bergmeir, J. M. Benítez, "On the use of cross-validation for time series predictor evaluation", 2012 | Blocked CV vs random splits |
| Google Research, *Deep Learning Tuning Playbook* (GitHub) | A practical tuning process |

### Blogs, books and courses

- A. Karpathy, "A Recipe for Training Neural Networks" (blog, 2019): the debugging habits in section 5.
- C. Olah, "Understanding LSTM Networks" (colah's blog).
- J. Alammar, "The Illustrated Transformer".
- S. Rush, "The Annotated S4": S4 explained line by line in code.
- *Dive into Deep Learning* (d2l.ai): RNN, attention and optimisation chapters with PyTorch code.
- S. Brunton, J. N. Kutz, *Data-Driven Science and Engineering*: system ID, DMD, SINDy, physics-informed ML.
- R. Hyndman, G. Athanasopoulos, *Forecasting: Principles and Practice* (free online): time-series evaluation.

### YouTube

| Channel or series | What to watch |
| --- | --- |
| Steve Brunton | System identification, SINDy, Koopman, physics-informed ML, Neural ODEs |
| Andrej Karpathy, "Neural Networks: Zero to Hero" | Backprop and training from first principles, ending at Transformers |
| StatQuest (Josh Starmer) | LSTM, RNN and Transformer explained clearly |
| 3Blue1Brown | Neural networks and Transformers series for intuition |
| Albert Gu's talks on structured state spaces | S4 and Mamba from the author |
| Yannic Kilcher | Paper walkthroughs, including Mamba and Transformer variants |