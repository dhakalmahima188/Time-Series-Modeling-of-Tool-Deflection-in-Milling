Mamba belongs to a family called **state space models (SSMs)**. The good news: you already know most of the ideas behind it from AR(2), FIR filters and TCNs. Mamba connects all three.

## What the repository is

The repo is the official code for Mamba, by Albert Gu and Tri Dao. It targets information-dense data such as language, where earlier sequence models that scale better than Transformers had fallen short, and it builds on structured state space models (S4) with an efficient, hardware-aware implementation in the spirit of FlashAttention. The repo now contains three generations: the original Mamba, Mamba-2, and Mamba-3. It was designed for language models, which matters when judging how it fits your project.

## Part 1: The state, a small notebook about the past

Recall the AR(2) recipe for a vibrating tool. It needed two numbers from the past: where the tool is (position) and how fast it's moving (velocity). Those two numbers are the tool's **state**: everything you need to know about the past to predict what happens next.

A state space model makes this explicit. It keeps a small vector of numbers, the state h, and at each time step does two things:

$$h[n] = \bar{A}\, h[n-1] + \bar{B}\, x[n] \qquad \text{(update the notebook)}$$
$$y[n] = C\, h[n] \qquad \text{(read the answer from the notebook)}$$

Think of the state as a **notebook** carried through time:

- **Ā (the forgetting rule):** how the old notes change each step. Some fade, some rotate into others. For the tool, this encodes stiffness and damping: how the vibration evolves on its own.
- **B̄ (the writing rule):** how much of the new input gets written into which part of the notebook. For the tool, this is how a force excites each vibration mode.
- **C (the reading rule):** how to combine the notes into the output. For the tool, this is how each mode shows up as deflection in x and y.

This is the standard way engineers write a mass-spring-damper system, and a tool with several vibration modes is just a bigger state: two numbers (position and velocity) per mode. **The SSM equations are the physics of your tool, in matrix form.** Your AR(2) example was a state space model with a 2-number notebook.

## Part 2: The same model, two ways to compute it

You've seen two ways to describe a dynamic system:

- **Recurrence (the IIR view):** step through time, updating the state each step. Cheap per step and great for real time, but you can't parallelize it during training, since each step waits for the previous one.
- **Convolution (the FIR view):** if Ā, B̄ and C never change, then the impulse response is just CB̄, CĀB̄, CĀ²B̄, CĀ³B̄, … and the output is the input convolved with that response. Convolution can be computed for the whole sequence in parallel.

The S4 model (Mamba's predecessor) exploited exactly this. It trains in convolution mode (fast, parallel on a GPU) and runs in recurrence mode (cheap, step by step). And because Ā is a matrix rather than a list of taps, a small number of parameters can generate an impulse response thousands of samples long. That's the IIR advantage from before, with the stability problem solved by constraining Ā so the state always decays.

So an SSM layer is a long FIR filter generated compactly by an IIR system, and trained like a convolution. FIR, IIR and TCN all meet here.

## Part 3: What Mamba adds, selectivity

S4 is **time-invariant**: the notebook rules Ā, B̄, C are the same at every time step, no matter what the input is. That's the same assumption a FIR filter makes.

Mamba's key idea is to make the rules **depend on the current input**. At each step, the model computes B, C and a step size Δ from the input itself. It's then called a *selective* SSM, because it can choose what to write down and what to forget.

The step size Δ is the most intuitive part:

- **Large Δ:** the old notes are mostly overwritten and the current input dominates. The model "resets" and focuses on what's happening now.
- **Small Δ:** the old notes are kept and the current input barely registers. The model "holds its memory" and ignores the present.

The analogy is a note-taker in a meeting who writes a lot when something important is said and barely anything during small talk. S4's note-taker writes the same amount no matter what.

There's a price. Once the rules change at every step, the model is no longer a fixed convolution, so the fast convolution trick no longer works. Mamba solves this with a **parallel scan** algorithm and a custom GPU kernel (the "selective scan" in the repo's `csrc/selective_scan` folder), which keeps the cost growing only linearly with sequence length.

## Part 4: The Mamba block

The selective SSM is wrapped in a block, which is stacked many times like the TCN's residual blocks:
![alt text](../images/mamba.png)

Each part has a job you'll recognize:

- **Linear projection (expand):** each time step's feature vector is widened, typically to twice its size, giving the block more room to work. Then it's split into two paths.
- **Causal conv1d:** a tiny causal convolution, only 4 samples wide. It's a mini-TCN layer that captures very local patterns (like the sharp rise of a tooth impact) before the SSM sees the signal.
- **Selective SSM:** the notebook from Parts 1–3, with long memory and input-dependent rules.
- **SiLU gate:** the second path acts as a valve. After passing through SiLU, it's multiplied with the SSM output, letting the block suppress or pass parts of the result depending on the input.
- **Linear projection (back) and residual:** shrink back to the original width and add the block's input, just like the TCN's "input + correction."

The README's usage example exposes four settings: d_model is the model width, d_state is the size of the state per channel, d_conv is the width of the small convolution, and expand is the widening factor, with the block using roughly 3 × expand × d_model² parameters. The input and output must have the same shape, (batch, length, d_model), so for your data you add a small layer that lifts the 2 force channels to d_model at the start and one that maps d_model down to the 2 deflections at the end.

Mamba-2 and Mamba-3 refine the same idea, mainly for speed and better use of the state. One naming trap: Mamba-3 has a setting called `is_mimo` for a "MIMO mode." That refers to the internal structure of the SSM, not to your 2-force-in, 2-deflection-out setup, which any version handles through the input and output layers.

## Part 5: How Mamba relates to your milling project

### Where it fits well

**It matches the physics.** A tool with several vibration modes is a state space system, two states per mode. An SSM layer has the same structure as the modal model your test series measures: the state evolution plays the role of the modes' frequencies and damping, the writing rule plays the role of how forces excite each mode, and the reading rule plays the role of how the modes add up to deflection. No other architecture in this conversation is this close to the physics. (An advanced idea for later: an LTI SSM could even be initialized from the modal parameters.)

**There's no hard memory limit.** A TCN sees exactly R samples and nothing older. An SSM state can carry information indefinitely, fading only as fast as the learned dynamics say. For a lightly damped tool that rings for a long time, you don't have to calculate the receptive field in advance.

**Selectivity could capture changing conditions.** Milling is not truly time-invariant. When a tooth is in the cut, the workpiece contact adds stiffness and damping (process damping); when it leaves, the tool rings freely. Engagement changes at entry and exit of the cut. A selective SSM can, in principle, learn to change its effective dynamics depending on the force, for example "remember the ringing" when force is near zero and "respond to the new impact" when force rises sharply. That's a hypothesis worth testing, not a guaranteed benefit.

**It suits real-time use.** In recurrence mode, each new sample costs the same small, fixed amount of computation and memory. That's ideal for real-time deflection estimation or compensation on the machine.

### Where to be careful

**It was built for language.** Selectivity was designed for discrete, content-heavy data like text, where the model must decide which words to remember. Your signals are continuous and physical. The Mamba authors themselves reported mixed results on raw audio waveforms, where a non-selective variant sometimes did better near the raw signal. For smooth physical signals, the simpler time-invariant SSMs (S4, S4D) are a strong alternative.

**Your dataset is small for it.** Mamba's strength shows on huge datasets. With a few milling recordings, a well-tuned TCN or even the FIR baseline may match it. The comparison is still worthwhile; just don't expect it to win automatically.

**It's sensitive to numerical precision and initialization.** The README notes that SSMs are sensitive to their recurrent dynamics and recommends keeping the main parameters in 32-bit precision if training becomes unstable. It also warns that the Δ projection relies on a specific bias initialization, which some training frameworks overwrite. Your script uses plain PyTorch in fp32, so both are fine.

**It needs Linux and an NVIDIA GPU for speed.** The core requirements are Linux, Python 3.10+ and PyTorch 1.12+, and the fast selective-scan kernel additionally needs an NVIDIA GPU with CUDA 11.6+. Without the kernel, the package installs, but runs much slower.

### Comparison with the models you already have

| | FIR | TCN | Mamba |
|---|---|---|---|
| Memory | Fixed K taps | Fixed receptive field R | Unlimited in principle, fades as learned |
| Linear or nonlinear | Linear | Nonlinear | Nonlinear (with selective, input-dependent dynamics) |
| Time-invariant | Yes | Yes (same weights everywhere) | No: dynamics adapt to the input |
| Closeness to physics | Impulse response | Loose (convolution) | Very close (state space = modal model) |
| Real-time cost per sample | Window of K samples | Window of R samples | Fixed small state update |
| Maturity for physical signals | Very high | High | Early; mostly tested on language |
| Role in your project | Baseline | Main model | Advanced comparison |

My recommendation stays the same order: FIR as the baseline, TCN as the main model, and Mamba as a third model to compare. If Mamba beats the TCN, especially on a **held-out experiment with different cutting parameters**, that's a meaningful finding, and you can explain why using the physics above. The impulse-probing trick from before works for Mamba too: feed in a single force kick, look at the predicted deflection, and compare its ringing to the modal test.

## Part 6: Trying it in your script

I added a `"mamba"` option to your script. It lifts the 2 force channels to 64 features, runs them through 4 Mamba blocks with residual connections and normalization, and maps back to dx and dy. Because Mamba is causal by design, setting `causal=False` adds a second stack that reads the signal backwards in time (a bidirectional model), for offline analysis. To run it, install `mamba-ssm` on a Linux machine with an NVIDIA GPU, then use `main({**CFG, "model": "mamba"})`; the rest of the pipeline (splits, training, metrics, plots) is shared, so the comparison with FIR and TCN is fair. As before, I checked the syntax but couldn't run it here, since my environment has no PyTorch or GPU.

The updated milling_deflection_model.py now covers all four models (FIR, LSTM, TCN, Mamba) behind the same `model` setting, so you can run them one after another on the same data split and compare their test scores and plots directly.