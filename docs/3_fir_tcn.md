sFIR and TCN are best understood as two points on the same line. An FIR filter is a single linear convolution. A TCN stacks many convolutions with nonlinearities between them. If you understand the FIR filter well, the TCN is a natural generalization of it.

## FIR filters

### The core equation

An FIR (Finite Impulse Response) filter computes each output sample as a weighted sum of the current and past K−1 input samples:

$$y[n] = \sum_{k=0}^{K-1} h[k]\, x[n-k] + b$$

The weights h[0], h[1], …, h[K−1] are called the **taps** (or coefficients). h[0] says how much the current input matters, h[1] how much the input one sample ago matters, and so on. K is the filter length. Nothing older than K−1 samples has any influence.

### Why it's called "finite impulse response"

Feed the filter a single impulse: x = 1 at n = 0, zero everywhere else. Every term in the sum vanishes except one, so y[n] = h[n]. The output is the taps themselves, and after K samples it's exactly zero again. The **impulse response is the filter**, and it's finite.

A tiny example: with taps h = [0.5, 0.3, 0.1] and a single force spike x = [0, 10, 0, 0, 0], the output is y = [0, 5, 3, 1, 0]. The spike produces a scaled copy of the impulse response that dies out after three samples. A real signal is just a sequence of spikes of different heights, so the output is the sum of many overlapping, shifted, scaled impulse responses. That's what convolution is.

<span style="color:red">The contrast is an **IIR** (infinite impulse response) filter, which also feeds back its own past outputs, so an impulse can ring forever. ARX models are of this type.</span>

### What it means for your milling data

Physically, this is exactly how a tool deflects. A cutting-force pulse from one tooth entering the material hits the tool, and the tool responds with a deflection that rises and then oscillates and decays as the structure rings out. For a single dominant mode (mass m, damping ratio ζ, natural frequency ω_n), the continuous impulse response is:

$$h(t) = \frac{1}{m\,\omega_d}\, e^{-\zeta \omega_n t} \sin(\omega_d t), \qquad \omega_d = \omega_n\sqrt{1-\zeta^2}$$

That's a decaying sine wave. A FIR filter trained on your data approximates a sampled version of this curve. So when you plot the learned taps, you should see a decaying oscillation, and the sum of the taps should equal the **static compliance**: how far the tool deflects per newton under a constant force.

Because you have two forces and two deflections, the model is **MIMO** (multiple inputs, multiple outputs) and needs four impulse responses:

$$d_x[n] = \sum_k h_{xx}[k]\, f_x[n-k] + \sum_k h_{xy}[k]\, f_y[n-k]$$
$$d_y[n] = \sum_k h_{yx}[k]\, f_x[n-k] + \sum_k h_{yy}[k]\, f_y[n-k]$$

h_xx and h_yy are the direct compliances, while h_xy and h_yx are the cross terms, describing how a force in one direction causes deflection in the other. If the cross terms turn out small, the tool structure is nearly decoupled in x and y.

### Connection to the frequency domain and your modal data

Taking the Fourier transform of the taps gives the filter's frequency response:

$$H(e^{j\omega}) = \sum_{k=0}^{K-1} h[k]\, e^{-j\omega k}$$

<span style="color:blue">This is the discrete counterpart of the FRF from a modal test. That gives you a powerful validation check: compute the FFT of your learned FIR taps and overlay it with the measured FRF from the modal tests. If the resonance peaks line up, the data-driven model and the physical measurement agree. If they differ, that's interesting in itself, since modal tests are usually done on a stationary spindle, and dynamics can shift when the spindle rotates at 12,595 rpm.</span>

### Choosing the filter length

K must be long enough for the impulse response to decay. A lightly damped mode settles in roughly 4 / (ζ ω_n) seconds. For example, a mode at 1,000 Hz with 3% damping settles in about 4 / (0.03 × 2π × 1000) ≈ 21 ms, which at a 25 kHz sampling rate is about 530 taps. Too short a filter truncates the ringing and misses it; too long adds parameters that mostly fit noise. Your modal data tells you the frequencies and damping, so you can compute K rather than guess.

### Fitting a FIR filter

This is ordinary linear least squares, so it has a closed-form solution and doesn't need gradient descent. You build a matrix where each row holds the current and past K−1 force samples, then solve for the taps. With many taps the problem is poorly conditioned, so add a small ridge penalty λ:

$$\hat{h} = (\Phi^\top \Phi + \lambda I)^{-1} \Phi^\top y$$

In NumPy, for normalized data:

```python
def fit_fir(X, Y, K, lam=1e-3):
    # X: (N, 2) forces, Y: (N, 2) deflections -> H[k, input, output]
    N = len(X)
    Phi = np.hstack([X[K-1-k : N-k] for k in range(K)])  # (N-K+1, 2K) lagged forces
    A = Phi.T @ Phi + lam * np.eye(2 * K)
    W = np.linalg.solve(A, Phi.T @ Y[K-1:])               # (2K, 2)
    return W.reshape(K, 2, 2)
```

For long recordings, Φ gets huge (a million samples × 1,024 columns), so either subsample rows or accumulate ΦᵀΦ and Φᵀy in chunks. In PyTorch, the same model is a `Conv1d(2, 2, kernel_size=K)` with left padding, as in the `FIRModel` class of your script. One detail: PyTorch's convolution is technically cross-correlation, so the weight array is the impulse response **reversed in time**; flip it before plotting (h[k] = weight[K−1−k]).

### Limitations
<span style ="color:red">
FIR filters are **linear and time-invariant**. They assume doubling the force doubles the deflection, and that the structure responds identically at every moment. Things that break this include nonlinear contact in the tool holder, process damping, the tool entering or leaving the material, and dynamics that change with spindle speed. FIR filters are also **inefficient for sharp resonances**: a lightly damped mode needs hundreds of taps, while an IIR/ARX model captures it with a few feedback coefficients. ARX has a catch for your use case, though: it uses past *measured* deflection as input, which you won't have if the goal is predicting deflection from force alone. Run in pure simulation mode (feeding back its own predictions), it can become unstable.</span>

## Temporal Convolutional Networks

### From FIR to TCN

A single layer of a TCN is a **bank of FIR filters**. Instead of 2 inputs → 2 outputs, it maps C_in channels to C_out channels (say 64 → 64), and each output channel is the sum of FIR filters applied to every input channel. A nonlinearity (ReLU or GELU) follows. Stack several such layers and you get a model that can represent nonlinear dynamics: the deep, nonlinear generalization of the FIR filter. <span style="color:green">A TCN with no activation functions collapses mathematically back into one big FIR filter.</span>

The TCN design, popularized by Bai, Kolter and Koltun in 2018, combines three ideas: causal convolutions, dilated convolutions, and residual blocks.

### Causal convolutions

A causal convolution only uses current and past inputs. It's implemented by padding (k−1)·d zeros on the **left** of the sequence only, so the output at time n never sees inputs after n. The output has the same length as the input, with one prediction per time step. For offline analysis, you can pad symmetrically instead (non-causal), letting the model see a little future force too; the `causal` flag in your script switches between these.

### Dilated convolutions: the key trick

Stacking ordinary convolutions grows memory slowly. With kernel size k, each layer adds k−1 samples of look-back, so reaching the 500+ samples your tool's ringing might need would take hundreds of layers.

A **dilated** convolution spaces its taps d samples apart:

$$y[n] = \sum_{i=0}^{k-1} w[i]\, x[n - d \cdot i]$$

If dilation doubles at each layer (1, 2, 4, 8, …), the look-back grows **exponentially** with depth while every input sample is still covered exactly once. The diagram shows this for kernel size 2 and three layers: one output depends on eight input samples, with no gaps.

The general formula for the receptive field, with kernel size k, L levels with dilations 2⁰ … 2^(L−1), and two convolutions per residual block (as in your script), is:

$$R = 1 + 2\,(k-1)\,(2^L - 1)$$

With k = 3 and L = 7 that gives 509 samples; with L = 10, it's 4,093 samples, from only 20 convolution layers. That exponential growth is what makes TCNs practical for high-rate sensor data. The rule for your data is simple: **R should cover the tool's impulse-response decay plus a few tooth passes**, computed from your sampling rate as in the FIR section.

### The residual block

Each level of a TCN is a residual block with this structure:

1. Dilated causal convolution (C → C channels, kernel k, dilation d)
2. Normalization, then activation (GELU), then dropout
3. A second dilated causal convolution with the same dilation, followed again by normalization, activation and dropout
4. **Residual connection**: add the block's input to its output, so the block computes x + F(x)

The residual connection matters for two reasons. It lets gradients flow directly through deep stacks, which makes training stable. It also means each block only needs to learn a *correction* to its input rather than a full transformation, so a deep TCN starts out close to an identity map and adds complexity gradually.

The normalization has to respect causality. Normalizing with statistics computed across the time axis (as GroupNorm or BatchNorm over time do) quietly leaks future information into past predictions. Your script normalizes over channels at each time step instead (`ChannelNorm`), which stays causal.

Around the stack, a 1×1 convolution lifts the 2 force channels into 64 hidden channels at the start, and another 1×1 convolution projects the 64 channels down to the 2 deflection outputs at the end.

### What the hidden channels learn

The 64 channels are learned feature detectors. Early layers with small dilations respond to local, fast events: the sharp force rise as a tooth enters the cut, or high-frequency oscillation. Deeper layers with large dilations combine these into longer patterns: the decaying ringing of a mode, the periodicity of tooth passes, or the force envelope of entry and exit. The nonlinearities let the model treat a large force pulse differently from a small one, which a FIR filter can't.

### Size and speed

Each block has roughly 2 × C² × k weights. With C = 64 and k = 3, that's about 25,000 per block and around 170,000 for seven blocks. The 2-in, 2-out FIR filter with 256 taps has about 1,000 parameters. The TCN is still small by deep learning standards, and because convolutions process the whole sequence in parallel, it trains and runs much faster than an LSTM, which must step through time one sample at a time.

### Why a TCN suits your problem

- **Its inductive bias matches the physics.** Convolution is the operation linking force to deflection, and weight sharing across time encodes the assumption that the machine's dynamics don't depend on the absolute time, just like an LTI system, while the nonlinearities relax the linearity assumption.
- **Its memory is explicit.** You set R exactly, and you can derive it from the modal data rather than hoping an LSTM learns to remember long enough.
- **It's fast and stable to train**, with no vanishing-gradient issues across long sequences.

### Practical tips

Make training windows at least about twice the receptive field, and exclude the first R samples of each window from the loss, since those predictions lack full context (your script does this with `warmup`). Normalize forces and deflections using training statistics only. Prefer kernel size 3 over 2, as it reduces "gridding," where dilated layers can underweight some sample positions.

### Weaknesses

A TCN has a **hard memory limit**: anything older than R samples is invisible to it. It is **less interpretable** than a FIR filter, since you can't read physical meaning off 170,000 weights. And it **can't extrapolate** to cutting conditions outside its training data, such as a spindle speed whose tooth-passing frequency lands on a resonance it never saw.

A useful probing trick partly fixes the interpretability problem. Feed the trained TCN a single force impulse and record its output. That's its *effective impulse response*. Repeat with impulses of different amplitudes: if the response shape scales proportionally, the model has learned near-linear behavior; if the shape changes with amplitude, it has found genuine nonlinearity. Compare those responses with the FIR taps and the modal FRF to see what the network has learned beyond the linear physics.
A dilated convolution network (the TCN from before) solves one specific problem: how to let a model look far back in time without making it huge. Here it is from the ground up.

# TCN Detail - Dilated convolution

## Step 1: A convolution is a small sliding window

You already know this part from the FIR filter. A convolution with **kernel size 2** looks at 2 neighboring samples, multiplies each by a weight, and adds them:

$$h[n] = w_0 \cdot x[n] + w_1 \cdot x[n-1]$$

The window slides along the signal, producing one output per time step. The weights are what the network learns during training. The kernel size is how many samples the window covers.

## Step 2: Stacking layers to see further

One small window only sees 2 samples. To see more, you stack layers: the second layer looks at the outputs of the first layer, the third at the second, and so on. Each output of a higher layer indirectly depends on more of the original input.

The number of original input samples that one output can "see" is called its **receptive field**. It's the model's memory length.

The problem is that with ordinary convolutions, the receptive field grows **slowly**. Each new layer with kernel size 2 adds just one more sample:

| Layers | Receptive field (ordinary) |
|---|---|
| 1 | 2 samples |
| 2 | 3 samples |
| 3 | 4 samples |
| 10 | 11 samples |

Your tool might ring for hundreds of samples after a tooth strikes it. Seeing 500 samples back would take about 500 layers. That's slow, hard to train, and wasteful.

## Step 3: Dilation means skipping samples

A **dilated** convolution keeps the same small window but spreads its two taps apart. The **dilation** d is the spacing between them:

$$h[n] = w_0 \cdot x[n] + w_1 \cdot x[n-d]$$

- d = 1: look at the current sample and the one just before (ordinary convolution)
- d = 2: look at the current sample and the one **2** steps back
- d = 4: look at the current sample and the one **4** steps back

On its own, skipping samples would leave gaps. The trick is to stack layers with dilations that **double**: 1, 2, 4, 8, … Each layer fills the gaps left by the next one.

## Step 4: Seeing it with actual numbers

To make it concrete, set all weights to 1, so each layer just adds its two inputs. Use the input x = [1, 2, 3, 4, 5, 6, 7, 8] and follow the last output:

| Layer | Rule | Output at the last time step (n = 7) | Input samples covered |
|---|---|---|---|
| Layer 1 (d = 1) | h₁[n] = x[n] + x[n−1] | h₁[7] = 8 + 7 = 15 | x[6], x[7] |
| Layer 2 (d = 2) | h₂[n] = h₁[n] + h₁[n−2] | h₂[7] = h₁[7] + h₁[5] = 15 + 11 = 26 | x[4] … x[7] |
| Layer 3 (d = 4) | h₃[n] = h₂[n] + h₂[n−4] | h₃[7] = h₂[7] + h₂[3] = 26 + 10 = 36 | x[0] … x[7] |

The final result, 36, is exactly 1 + 2 + 3 + … + 8. **Three layers, six weights in total, and the output sees all eight input samples**, each exactly once, with no gaps and no double counting. (You can verify h₁[5] = 6 + 5 = 11, and h₂[3] = h₁[3] + h₁[1] = 7 + 3 = 10.)

It works like a tournament bracket. With 8 players, round 1 combines neighbors into pairs, round 2 combines pairs into groups of four, and round 3 combines those into the final. Three rounds cover all eight players. Each round's "dilation" is how far apart the things it combines are. This is what the diagram earlier in the conversation showed.

## Step 5: Exponential growth

Because the dilation doubles every layer, the receptive field doubles too:

| Layers | Ordinary convolution | Dilated convolution (1, 2, 4, …) |
|---|---|---|
| 3 | 4 samples | 8 samples |
| 5 | 6 samples | 32 samples |
| 7 | 8 samples | 128 samples |
| 10 | 11 samples | 1,024 samples |

That's the whole point: **ten layers can cover more than a thousand samples**. Real TCNs use kernel size 3 and two convolutions per layer, which grows even faster. Your script's setup (kernel 3, 7 levels) covers 509 samples.

## Step 6: What makes it a *network*, not just a big filter

If every layer only multiplied and added, the whole stack would collapse mathematically into one big FIR filter: linear, nothing new. Three ingredients turn it into a real neural network.

**Nonlinear activations.** After each convolution, a function like GELU or ReLU bends the values (ReLU, for example, sets negative values to zero). This lets the network learn behavior where the response isn't proportional to the input, such as the tool behaving differently in the cut than out of it.

**Many channels per layer.** Each layer runs not one filter but many in parallel, for example 64. Each channel learns to detect a different pattern. One channel might fire when a force rises sharply (a tooth entering the material), another might track oscillation at the tool's resonance frequency. Later layers combine these detections into more complex patterns, like "a tooth just entered, and the tool is still ringing from the previous one."

**Residual connections.** Each block adds its result to its input (output = input + correction). The network starts close to "pass the signal through" and each block only learns a refinement. This makes deep stacks much easier to train.

There's also the **causal** detail from before: each window only looks at the present and past, padded with zeros on the left. That matters if the model will ever run in real time on the machine, where future force isn't known yet.

## Step 7: Why this fits milling so well

A milling signal contains patterns at very different time scales, all happening at once:

1. **A single tooth impact**: the force rises sharply within a few samples as a tooth enters the material.
2. **Tooth passing**: impacts repeat once per tooth, at a regular rhythm.
3. **One spindle revolution**: if the tool has runout (it's slightly off-center), one tooth cuts a bit more than the others, so the pattern repeats once per revolution.
4. **Structural ringing**: after each impact, the tool vibrates and decays over many tooth passes.

A dilated network naturally handles all of these at once, because its layers form a **ladder of time scales**. Early layers with small dilations see short, sharp events; middle layers see tooth-to-tooth rhythm; deep layers with large dilations see slow decay and once-per-revolution patterns.

Here's an illustrative example. I don't know your sampling rate or tool's tooth count yet, so this assumes 25 kHz sampling and a 4-tooth tool. Your spindle speed of 12,595 rpm means about 210 revolutions per second, so one revolution takes 4.76 ms, and with 4 teeth one tooth passes every 1.19 ms. Using your script's settings (kernel 3, two convolutions per level):

| Levels | Receptive field (samples) | Time at 25 kHz | Milling pattern it can capture |
|---|---|---|---|
| 1–2 | 5–13 | 0.2–0.5 ms | Sharp force rise of one tooth impact |
| 3 | 29 | 1.2 ms | One full tooth period (1.19 ms) |
| 5 | 125 | 5.0 ms | One spindle revolution (4.76 ms), including runout |
| 7 | 509 | 20.4 ms | Ringing decay of a lightly damped mode (e.g., ~21 ms for 1 kHz, 3% damping) |
| 8 | 1,021 | 40.8 ms | Extra margin for slower decay |

To adapt this to your data, convert each time to samples with **samples = time × sampling rate**, then pick the number of levels whose receptive field covers your longest pattern, usually the ringing decay from your modal data. A different sampling rate or tooth count shifts the numbers but not the logic.

One limit is worth knowing: anything slower than the receptive field is invisible to the network. Tool wear, thermal drift and gradual changes over a whole cut happen over seconds or minutes, far beyond a 20–40 ms window. If those matter, they need to enter as extra inputs (e.g., cutting time or a wear measurement), not through a longer window.

## Step 8: What it can be used for in milling

**A virtual deflection sensor.** Displacement sensors are hard to mount near the tool in production, but force (or a proxy like spindle current) is easier to measure. A trained network can estimate deflection from force, replacing a sensor you can't install. This is the most direct use of your project.

**Real-time compensation.** If the machine knows how far the tool is bending, the CNC controller can shift the tool path to counteract it. This requires the causal version and fast inference, which TCNs handle well because convolutions are quick.

**Predicting part accuracy.** Tool deflection translates directly into dimensional and surface errors on the workpiece. Predicted deflection over a whole cut gives an estimate of where the part will be out of tolerance, without measuring it afterward.

**Testing cutting parameters virtually.** With a model trained across several feeds and speeds, you can estimate deflection for a new parameter set before cutting. Treat this cautiously: the model is only reliable within the range of conditions it was trained on.

**Monitoring the process.** If the model's prediction and the measured deflection start to disagree during a cut, something has changed: the tool may be wearing or chipping, or chatter (self-excited vibration) may be starting. The prediction error itself becomes a warning signal.

## Summary

A dilated convolution network is a stack of small sliding windows where each layer looks at samples spaced twice as far apart as the layer before. That lets a small number of layers cover a long stretch of history, with each layer specializing in a different time scale. Nonlinear activations and many channels let it learn patterns a linear FIR filter can't. For milling, this matches the structure of the signal: fast tooth impacts, the regular tooth and revolution rhythm, and the slower ringing of the tool all sit on different rungs of the same ladder.
## FIR and TCN side by side

| | FIR filter | TCN |
|---|---|---|
| Structure | One linear convolution | Stack of dilated convolutions with nonlinearities and residual connections |
| Captures | Linear, time-invariant dynamics | Nonlinear dynamics |
| Memory | K taps (linear in parameters) | Receptive field R, growing exponentially with depth |
| Parameters | ~1,000 (2×2×256) | ~100,000–200,000 |
| Fitting | Closed-form least squares | Gradient descent (AdamW) |
| Interpretability | Taps are the impulse response; FFT gives the FRF | Needs probing (impulse tests, residual analysis) |
| Role in your project | Physics baseline and sanity check | Main predictive model |

## Combining them

The two models fit together naturally as a **hybrid**: the FIR filter captures the linear structural response, and the TCN learns only what the FIR filter misses. In PyTorch it's a few lines using the classes from your script:

```python
class HybridModel(nn.Module):
    def __init__(self, fir, tcn):
        super().__init__()
        self.fir, self.tcn = fir, tcn

    def forward(self, x):
        return self.fir(x) + self.tcn(x)   # linear physics + nonlinear correction
```

You can first fit the FIR part by least squares and freeze it, then train only the TCN on the residual. Or initialize the FIR part from the modal FRF and train both. The hybrid tends to generalize better to new cutting conditions, and it lets you report a clear result: how much of the deflection is explained by linear structural dynamics, and how much by nonlinear effects.

# Impluse
Here's the same idea built up slowly, with every step computed by hand.

## Step 1: What a filter is

A filter is a rule that turns one sequence of numbers (the input) into another sequence (the output). In your project, the input is the force signal and the output is the deflection signal. Both are just lists of numbers, one per time step.

Our example filter has three taps, h = [0.5, 0.3, 0.1]. Written out, the rule is:

$$y[n] = 0.5 \cdot x[n] \;+\; 0.3 \cdot x[n-1] \;+\; 0.1 \cdot x[n-2]$$

In plain words: **the output now = half of the input now + 30% of the input one step ago + 10% of the input two steps ago.**

So the filter has a short memory. It remembers the last three inputs and gives the newest one the most weight. Anything older than two steps is forgotten completely.

A helpful picture is a window three slots wide sliding along the input. At every time step you look through the window, multiply each value you see by its tap, and add the results.

## Step 2: What an impulse is

An impulse is the simplest possible input: a single short kick, with nothing before and nothing after. Think of tapping a bell once with a hammer, or one tooth of the milling cutter striking the material.

Our input is x = [0, 10, 0, 0, 0]: nothing at time 0, a kick of size 10 at time 1, then nothing.

## Step 3: Feed the impulse through the filter

Apply the rule at each time step. Any input before time 0 counts as zero.

| Time n | 0.5 × x[n] | 0.3 × x[n−1] | 0.1 × x[n−2] | Output y[n] |
|---|---|---|---|---|
| 0 | 0.5 × 0 | 0.3 × 0 | 0.1 × 0 | **0** |
| 1 | 0.5 × **10** | 0.3 × 0 | 0.1 × 0 | **5** |
| 2 | 0.5 × 0 | 0.3 × **10** | 0.1 × 0 | **3** |
| 3 | 0.5 × 0 | 0.3 × 0 | 0.1 × **10** | **1** |
| 4 | 0.5 × 0 | 0.3 × 0 | 0.1 × 0 | **0** |

Follow the bold 10 down the table. It moves one column to the right at each step, like a box on a conveyor belt passing three stations. At each station it gets multiplied by a different tap: 0.5, then 0.3, then 0.1. After the third station it falls off the belt, and the filter has no record that it ever existed.

So the output is 5, 3, 1, which is just **10 × [0.5, 0.3, 0.1]**: the taps, scaled by the size of the kick.

## Step 4: Why "finite impulse response"

Now use a kick of size exactly 1 instead of 10. The output becomes 0.5, 0.3, 0.1, the taps themselves. This output has a name: the **impulse response**, meaning "how the filter responds to one kick."

Two important facts follow:

1. **The impulse response is the filter.** If someone tells you the impulse response, you know every tap and can predict the output for any input. It's the filter's fingerprint.
2. **It's finite.** After K steps (here 3), the output returns to exactly zero and stays there, because the kick has left the window. That's the "finite" in finite impulse response.

## Step 5: Real signals are many kicks

A real force signal isn't one kick; it's a different-sized kick at every time step. The trick is that you can treat each input value as its own small impulse, work out each one's echo separately, and add the echoes together.

Take x = [0, 10, 4, 0, 0, 0]: a kick of 10 at time 1 and a kick of 4 at time 2.

| Time n | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Echo of the 10 (10 × taps, starting at n=1) | 5 | 3 | 1 | 0 |
| Echo of the 4 (4 × taps, starting at n=2) | 0 | 2 | 1.2 | 0.4 |
| **Sum = output** | **5** | **5** | **2.2** | **0.4** |

You can check this against the original rule. At n = 3, for example: 0.5 × 0 + 0.3 × 4 + 0.1 × 10 = 1.2 + 1 = 2.2. Same answer.

So there are two equivalent ways to see a filter:

- **The output view:** a window slides over the input; at each step, multiply and add.
- **The input view:** every input value launches its own scaled copy of the impulse response, and the output is all these copies overlapping and summed.

Both describe the same operation, called **convolution**. Its everyday summary is "slide, multiply, add."

This trick only works if the system has two properties. It must be **linear**: a kick twice as big produces an echo twice as big, and two kicks together produce the sum of their individual echoes. It must also be **time-invariant**: a kick produces the same shape of echo whether it happens now or later. These are exactly the assumptions a FIR filter makes, and exactly what a TCN relaxes.

## Step 6: What this means for milling

Each time a tooth enters the material, the tool gets a force kick. The tool doesn't just move and stop; it vibrates and gradually settles, like a struck bell or a diving board after someone jumps off. That vibration pattern is the tool's impulse response. The measured deflection is the sum of all these overlapping echoes, one per force sample.

A modal test with an impact hammer is literally Step 3 performed on the real machine: hit the tool once and record how it responds. That's why the modal test data and a FIR filter learned from cutting data should agree if the tool behaves linearly.

## Step 7: IIR filters and feedback

A FIR filter only looks at past **inputs**. An IIR (infinite impulse response) filter also looks at its own past **outputs**. That's feedback. A simple example:

$$y[n] = x[n] + 0.5 \cdot y[n-1]$$

"The output now = the input now + half of the previous output." Feed in a kick of size 1:

| Time n | x[n] | 0.5 × y[n−1] | Output y[n] |
|---|---|---|---|
| 0 | 1 | 0 | **1** |
| 1 | 0 | 0.5 × 1 | **0.5** |
| 2 | 0 | 0.5 × 0.5 | **0.25** |
| 3 | 0 | 0.5 × 0.25 | **0.125** |
| … | 0 | … | halves forever |

The kick left the input after one step, but the output keeps feeding itself, so it gets smaller and smaller without ever reaching exactly zero. That's why it's called infinite impulse response. It's like an echo in a canyon, where each echo produces a quieter echo of itself.

This has two consequences:

- **It's very efficient.** One feedback coefficient produces an infinitely long response. With two feedback coefficients, the response can become a decaying oscillation, which is exactly how a tool rings after a kick. A FIR filter needs hundreds of taps to imitate the same thing.
- **It can be unstable.** If the feedback coefficient were 2 instead of 0.5, the output would go 1, 2, 4, 8, 16 … and explode. FIR filters can never do this, because once a kick leaves the window, it's gone.

## Step 8: Where ARX fits in

ARX stands for **A**uto**R**egressive with e**X**ogenous input:

$$y[n] = \underbrace{a_1\, y[n-1] + a_2\, y[n-2] + \dots}_{\text{autoregressive: feedback from own past outputs}} \;+\; \underbrace{b_0\, x[n] + b_1\, x[n-1] + \dots}_{\text{exogenous: outside input (the force)}}$$

The "autoregressive" part is the same AR idea from ARIMA: the series depends on its own past values. The "exogenous" part is an outside input driving the system, in your case the cutting force. Because the AR part is feedback, an ARX model is an IIR filter.

## Summary

| | FIR | IIR (e.g., ARX) |
|---|---|---|
| Uses | Past inputs only | Past inputs and its own past outputs (feedback) |
| Response to one kick | Ends after K steps | Continues forever, fading if stable |
| Number of parameters for long ringing | Many taps | Few coefficients |
| Can become unstable | Never | Yes, if feedback is too strong |
| Milling analogy | A recording of how the tool rings, cut off after K samples | A rule that generates the ringing from its own previous motion |

# Auto regression
The autoregressive part is the feedback: the output uses its own past values to compute its next value. Here's how that works, built up from the simplest case.

## The name

**"Auto"** means *self*. **"Regression"** means predicting a value as a weighted sum of other values, as in linear regression: y = a·x₁ + b·x₂ + ….

So **autoregression = predicting a series from its own past values**. Instead of "deflection depends on force," it says "deflection now depends on deflection a moment ago."

## The simplest case: AR(1)

AR(1) uses one past value:

$$y[n] = a \cdot y[n-1]$$

"The value now = a times the value one step ago." Give it a starting push of y[0] = 1 and nothing else, and the single number a decides everything that happens next:

| a | y[0] | y[1] | y[2] | y[3] | y[4] | Behavior |
|---|---|---|---|---|---|---|
| 0.9 | 1 | 0.9 | 0.81 | 0.73 | 0.66 | Fades slowly (long memory) |
| 0.5 | 1 | 0.5 | 0.25 | 0.125 | 0.06 | Fades quickly (short memory) |
| −0.5 | 1 | −0.5 | 0.25 | −0.125 | 0.06 | Flips sign each step while fading |
| 1.1 | 1 | 1.1 | 1.21 | 1.33 | 1.46 | Grows without limit (unstable) |

The pattern: each step multiplies by a again, so after n steps the value is aⁿ. If a is between −1 and 1, it shrinks toward zero (stable). If it's bigger than 1 in size, it keeps growing (unstable). This is the stability condition |a| < 1 from the ARIMA explanation.

The coefficient a acts as a **memory dial**. Near 1, the system remembers its past for a long time; near 0, it forgets almost immediately.

AR(1) can only produce smooth fading or sign-flipping. It **can't oscillate** the way a vibrating tool does. For that you need a second past value.

## AR(2): where oscillation appears

$$y[n] = 1.6 \cdot y[n-1] - 0.8 \cdot y[n-2]$$

Give it one push at the start (y[0] = 1, everything before that 0) and compute step by step:

- y[1] = 1.6 × 1 − 0.8 × 0 = **1.6**
- y[2] = 1.6 × 1.6 − 0.8 × 1 = 2.56 − 0.8 = **1.76**
- y[3] = 1.6 × 1.76 − 0.8 × 1.6 = 2.816 − 1.28 = **1.54**
- y[4] = 1.6 × 1.54 − 0.8 × 1.76 = **1.05**
- … and it continues like this:

The output rises, swings below zero, comes back up, and each swing is smaller than the last. That's a **decaying oscillation**, the same shape as a tool ringing after a tooth strikes it, produced by just two numbers.

## Why two past values are enough to vibrate

Two consecutive values carry two pieces of information: **where the system is** (the latest value) and **how fast it's moving** (the difference between the last two values). Those are exactly the two things a vibrating mass needs: position and velocity.

You can rewrite the same equation to make this visible:

$$y[n] = \underbrace{y[n-1]}_{\text{stay where you are}} \;+\; \underbrace{0.8\,\big(y[n-1]-y[n-2]\big)}_{\text{keep moving, lose 20\% speed}} \;-\; \underbrace{0.2\,y[n-1]}_{\text{spring pulls back to zero}}$$

(Multiply it out and you get 1.6·y[n−1] − 0.8·y[n−2] again.) Read each part physically:

- **Stay where you are:** the starting point for the next step.
- **Keep moving:** momentum carries the mass onward, but each step it loses 20% of its speed. That's **damping**.
- **Spring pulls back:** the further from zero, the stronger the pull toward zero. That's **stiffness**.

Momentum makes the mass overshoot zero, the spring pulls it back, it overshoots the other way, and damping shrinks every swing. That's a mass-spring-damper system, the textbook model of a tool vibrating, written as a recipe for computing the next sample. Change the numbers and you change the physics: more damping makes the ringing die faster, a stiffer spring makes it swing faster (higher frequency).

## Adding the force: the full ARX model

So far, nothing drives the system after the first push. ARX adds the outside input, the cutting force:

$$y[n] = \underbrace{1.6\,y[n-1] - 0.8\,y[n-2]}_{\text{autoregressive: how the tool moves on its own}} \;+\; \underbrace{0.05\,x[n]}_{\text{exogenous: the force pushing it}}$$

The two parts have clear roles. The autoregressive part describes the **tool's own dynamics**, how it would keep moving if left alone. The exogenous part describes **what pushes it**.

Try a constant force of 10 starting at time 0. The force adds 0.05 × 10 = 0.5 each step:

- y[0] = 0.5
- y[1] = 1.6 × 0.5 + 0.5 = 1.3
- y[2] = 1.6 × 1.3 − 0.8 × 0.5 + 0.5 = 2.18
- y[3] = 2.95, y[4] = 3.47, y[5] = 3.70 …

The deflection overshoots, swings back, and eventually settles at **2.5**. You can find that resting value without simulating: once things settle, y stops changing, so y = 1.6y − 0.8y + 0.5, which gives y = 0.5 / 0.2 = 2.5. In physical terms, 2.5 ÷ 10 = 0.25 is the tool's **static compliance**: deflection per unit of steady force.

## The same AR idea in ARIMA

In ARIMA, the AR part works the same way, but there's no measured force. The driving input is random noise ε, the unpredictable shocks:

| Model | Autoregressive part | What drives it |
|---|---|---|
| AR in ARIMA | Series depends on its own past | Unknown random shocks (noise) |
| ARX | Deflection depends on its own past | Measured cutting force |

In a sense, ARIMA's AR model is an ARX model where you can't see the force, so you treat it as noise.

## A trap for your project: prediction mode vs. simulation mode

The AR part needs past deflection values. Where those come from changes everything.

In **prediction mode** (one step ahead), you use the *measured* past deflection to predict the next sample. This is easy and looks extremely accurate, because deflection barely changes between neighboring samples, so even "next = previous" scores well. But it requires a deflection sensor running all the time, and your goal is to predict deflection *from force alone*.

In **simulation mode**, the model only sees the force. It feeds its *own* past predictions back into the AR part, just as in the step-by-step examples above. This is the honest test for your task, and it's harder: small errors get fed back and can pile up, and if the estimated coefficients are slightly off, the model can even become unstable.

This is the main reason the earlier recommendation leaned toward FIR filters and TCNs for your data. They only use force as input, so there's no feedback loop to drift or blow up. An ARX model is still useful as a compact physical description, but evaluate it in simulation mode only. Otherwise its scores will look far better than it really is.