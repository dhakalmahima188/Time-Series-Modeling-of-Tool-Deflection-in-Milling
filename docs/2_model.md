
# 3 - Modeling
This is a **sequence-to-sequence regression** problem (in engineering terms, **system identification**), not forecasting. You aren't predicting the future of dx from its own past, as ARIMA would. You're mapping one signal (force) to another (deflection) at the same time steps. That distinction drives the whole model choice.

## Why the physics matters

The tool, holder and spindle behave roughly like a damped mass-spring system. A cutting force doesn't just push the tool to a proportional position; it excites vibrations that ring out over time. In the time domain, deflection is the force **convolved with the structure's impulse response**; in the frequency domain, deflection = FRF × force, where the FRF (frequency response function) is exactly what modal tests measure. Your test series includes modal test data, so that's directly useful here.

This has three consequences for modeling:

1. **A linear model may already be strong.** If the structure behaves linearly, a learned convolution filter can capture most of the relationship.
2. **It's a 2-input, 2-output problem.** fx influences dy and fy influences dx through cross-compliance, so dx and dy should be predicted jointly from both forces.
3. **The model needs memory.** Its receptive field must cover how long the structure keeps vibrating after a force pulse, plus a few tooth passes. At 12,595 rpm the spindle turns about 210 times per second, so the tooth-passing frequency is 210 × the number of teeth. Your sampling rate decides how many samples that spans.

Two things in your statistics are worth checking before modeling. Deflection extremes are far from the mean relative to the std (dy reaches −19.2 with a std of 3.0), which suggests transients such as tool entry/exit or spikes; check whether they line up with the force peaks. The file is also marked "filtered": make sure force and deflection were filtered the same way (ideally zero-phase), otherwise the model learns a filter artifact instead of the physics.

## The range of models

| Model | Idea | Strengths | Weaknesses |
|---|---|---|---|
| **FIR / ARX** (linear system ID) | Deflection = learned linear filter over past forces (ARX also uses past deflection) | Physically interpretable (it *is* an impulse response), fast, a must-have baseline | Can't capture nonlinearity (e.g., contact effects, process damping) |
| **FRF-based physical prediction** | Convolve force with the FRF from the modal test | No training needed, fully physics-grounded | Modal test conditions (non-rotating spindle) may differ from cutting conditions |
| **NARX / MLP on lag windows** | Feed a window of past forces into an MLP | Simple nonlinear extension of FIR | Parameter count grows with window length |
| **Gradient boosting on lag features** | LightGBM with lagged forces and derived features | Strong on tabular data, quick to try | Awkward with long windows and high sampling rates |
| **LSTM / GRU** | Recurrent hidden state carries memory | Natural for sequences, captures nonlinear dynamics | Slow on long high-rate sequences, harder to train |
| **TCN** (dilated causal convolutions) | A deep, nonlinear stack of convolutions | Matches the convolution physics, fast, stable, receptive field is set exactly | Fixed memory length |
| **Transformer** (PatchTST-style) | Attention over patches of the signal | Captures long-range dependencies | Data-hungry; little advantage for a local, physics-driven mapping |
| **State space / neural ODE** | Learned dynamical system, e.g., S4, Mamba, neural state-space models | Very long memory, closely mirrors structural dynamics | More complex, less mature tooling |
| **Hybrid (grey-box)** | Physics model (FRF/FIR) + neural network trained on the residual | Best interpretability and generalization to new cutting parameters | Requires the physics part to be set up well |

## The best choice

**Start with the FIR baseline, then use a TCN as the main model.** The TCN is the best fit because its building block, convolution, is exactly the operation physics says links force to deflection. Dilated convolutions let you cover thousands of samples with a few layers, and it trains much faster and more reliably than an LSTM on long high-frequency signals.

The FIR result tells you how to read the TCN result. If the linear filter already reaches R² around 0.95, the system is mostly linear and the TCN's added value lies in the remaining nonlinear part. If the gap is large, nonlinear effects matter and the TCN earns its complexity. The strongest long-term option, and the most interesting result to show your professor, is the **hybrid**: a physical prediction from the modal FRF, with a TCN learning only the correction.

There is also one design decision to make up front. A **causal** model uses only past force, which you'd need for real-time deflection compensation on the machine. A **non-causal** model also sees slightly future force, which suits offline analysis and is usually more accurate. The code supports both with one flag.

## The PyTorch implementation

The file milling_deflection_model.py contains a complete pipeline:

- **Data handling.** It loads your .npz, splits each recording chronologically into train / validation / test blocks with a gap between them, and normalizes using training statistics only. Random splits of overlapping windows would leak almost identical samples into the test set and give falsely excellent scores.
- **Three models behind one switch.** It includes the linear FIR filter, an LSTM, and a TCN with residual blocks and dilations 1, 2, 4, … 64 (receptive field of about 509 samples).
- **Training.** It trains on random windows, ignores the first part of each window in the loss so every scored prediction has full context, uses AdamW with a one-cycle learning rate schedule, and stops early on validation loss.
- **Evaluation.** It predicts on the full continuous test segment, reports RMSE, R² and range-normalized RMSE for dx and dy in physical units, and saves overlay plots of measured vs. predicted deflection.

Running it trains the FIR baseline first, then the TCN. There are three things to adjust first. Check the `KEYS` mapping if the arrays inside the .npz have different names. Set `window` and `tcn_levels` so the receptive field spans several tooth passes at your sampling rate. Choose `causal` based on your goal. I checked the script's syntax but couldn't execute it here, because PyTorch wouldn't install in my environment, so expect possible small fixes on the first run.

The most meaningful test comes once you add more recordings from the test series to `DATA_PATHS`. Train on some experiments and test on one with a **different feed or spindle speed**. A model that only works on later parts of the same recording has learned that one cut; a model that transfers to new cutting parameters has learned the machine.

## What to study

I'd go in this order, since each layer makes the next one make sense:

1. **Signals and systems.** Convolution, impulse response, Fourier transform, transfer functions, filtering, and sampling/aliasing. This is the foundation for everything else here. Oppenheim & Willsky's *Signals and Systems* is the classic textbook, and Steve Brunton's YouTube lectures are an accessible alternative.
2. **Mechanical vibrations and machining dynamics.** Single- and multi-degree-of-freedom systems, compliance, FRFs and modal analysis, then how these apply to milling. Yusuf Altintas' *Manufacturing Automation* (the chapters on milling mechanics and structural dynamics) and Schmitz & Smith's *Machining Dynamics* fit your data directly.
3. **System identification.** ARX, FIR and NARX models, model validation, and why splits and excitation matter. Lennart Ljung's *System Identification: Theory for the User* is the standard reference. Brunton & Kutz's *Data-Driven Science and Engineering* bridges classical system ID to machine learning, including SINDy, which discovers governing equations from data.
4. **Deep learning fundamentals.** Training loops, losses, optimizers, regularization and normalization. The free online book *Dive into Deep Learning* (d2l.ai) includes runnable PyTorch code, and the official PyTorch tutorials cover the practical side.
5. **Sequence models.** For TCNs, read Bai, Kolter & Koltun (2018), "An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling," and the WaveNet paper for dilated convolutions. Christopher Olah's blog post "Understanding LSTM Networks" explains recurrent models well.
6. **Physics-informed and hybrid modeling.** Raissi et al.'s work on physics-informed neural networks and the literature on grey-box and residual modeling. This is where the hybrid approach comes from.

What's the sampling rate of the measurements? With that, plus the number of teeth on the tool, I can work out a concrete window length and receptive field for your setup.