## What a convolutional layer actually computes

For time series you use a 1D convolution. A kernel is a short vector of K weights, for example 16 numbers. At every time step n the layer multiplies those weights with the last K input samples and adds them up:

dx[n] = Σₖ h[k] · fx[n−k] + b

The same kernel is reused at every position along the signal. This is called weight sharing, and it is why CNNs suit signals: a pattern such as "a tooth just entered the cut" means the same thing whether it happens at 0.1 s or at 2.3 s. A layer has many kernels (channels) running in parallel. Each one produces its own output signal, called a feature map, so 32 kernels turn your 2-channel input into 32 feature signals.

With several input channels, each kernel has one weight vector per input channel and sums over all of them. For your case, a kernel producing dx looks at both fx and fy at once:

dx[n] = Σₖ hₓₓ[k]·fx[n−k] + Σₖ hₓᵧ[k]·fy[n−k]

## Why this fits force → deflection so well

For a linear tool–holder–spindle system, deflection is the force convolved with the system's impulse response h(t). This is Duhamel's integral, x(t) = ∫ h(τ) F(t−τ) dτ. The impulse response is the time-domain counterpart of the frequency response function (FRF) you get from modal testing. In the widget, the kernel is a decaying oscillation for exactly this reason: it is what a single mode's impulse response looks like.

So a single Conv1d layer with 2 inputs, 2 outputs, no activation and a causal kernel is already a physically meaningful model. Its four kernel sets (hₓₓ, hₓᵧ, hᵧₓ, hᵧᵧ) are a learned discrete approximation of the direct and cross FRFs. The deeper CNN only has to learn what this linear model misses, such as runout, process damping, nonlinear stiffness in the clamping, or temperature drift.

You can check this directly against your data. The modal test data gives you an FRF, so you can compute the predicted deflection from the measured force with it and compare that prediction with your measured dx and dy. That gives you a physics baseline, and any CNN you train has to beat it to be worth its complexity.

## What stacking layers adds

A deeper CNN stacks layers: Conv → nonlinearity (ReLU or GELU) → Conv → … Each layer combines the feature maps of the previous one. Early kernels pick up local events like tooth entry and exit or force peaks. Later layers combine these events over longer spans, like the vibration ringing out between cuts.

The nonlinearity is what lets the network go beyond linear dynamics. Without it, any stack of convolutions collapses back into one big linear filter.

The receptive field is the most important design quantity for your problem. It is the number of past samples one output sample can see. It must be at least as long as the impulse response takes to decay. That decay time is roughly 1/(ζ·ωₙ) for the dominant mode, so with low damping and a high sampling rate it can be hundreds of samples. Plain stacked 3- or 5-tap kernels grow the receptive field too slowly. Dilated convolutions solve this: you skip 1, 2, 4, 8, … samples per layer, so the receptive field doubles with each layer. This is the temporal convolutional network (TCN) design.

## A concrete setup for fx, fy → dx, dy

You cut the measured series into windows, for example 1024 samples. The input to the network is shaped (batch, 2, 1024) and the output is shaped (batch, 2, 1024), so it is sequence-to-sequence. Use causal padding, which pads only on the left, so that the deflection at time n depends only on force up to time n, just as in the physics.

```python
import torch, torch.nn as nn

class CausalConv(nn.Conv1d):
    def __init__(self, cin, cout, k, dil):
        super().__init__(cin, cout, k, dilation=dil)
        self.pad = (k - 1) * dil
    def forward(self, x):
        return super().forward(nn.functional.pad(x, (self.pad, 0)))

class DeflectionTCN(nn.Module):
    def __init__(self, ch=32, k=5, dilations=(1, 2, 4, 8, 16, 32)):
        super().__init__()
        self.linear_path = CausalConv(2, 2, 256, 1)   # FRF-like baseline
        layers, cin = [], 2
        for d in dilations:
            layers += [CausalConv(cin, ch, k, d), nn.GELU()]
            cin = ch
        self.deep = nn.Sequential(*layers, nn.Conv1d(ch, 2, 1))
    def forward(self, f):                # f: (B, 2, T) = fx, fy
        return self.linear_path(f) + self.deep(f)   # (B, 2, T) = dx, dy
```

The structure here is deliberate: a long linear kernel acts as the physics-like path, and a dilated nonlinear stack learns the residual. Train it with MSE on standardized signals. Split the training and test data by experiment or cutting condition, never by random windows. Neighbouring windows from the same cut are nearly identical, so a random split will make the model look far better than it really is.

## Interpreting the trained model

This is where the physical framing pays off.

- Take the FFT of the kernels learned by the linear path, or of the full model's response to a synthetic force impulse. The magnitude should peak near the natural frequencies from your modal tests. If it doesn't, the model is probably fitting something other than structural dynamics, such as sensor drift or a phase offset between channels.
- Compare the magnitudes of the cross-coupling terms hₓᵧ and hᵧₓ with the direct terms. This tells you how strongly the x and y directions interact on that tool setup.
- Look at how the error is distributed. If the residual is concentrated at tooth entry and exit or near chatter frequencies, those are exactly the places where linear dynamics break down. That is a useful finding to report.
- Check the effective receptive field against the physical decay time. If the model performs best with a much shorter context than the ringing duration would suggest, the deflection signal may be dominated by quasi-static bending (deflection ≈ force / stiffness) rather than by dynamics.

## Practical pitfalls

- Make sure force and displacement are time-synchronised. A few samples of offset between the two sensors will be learned as a fake delay inside the kernels.
- Any DC offset or drift in the displacement sensor should be handled explicitly, either removed beforehand or given to the model as a separate input. Otherwise the network will waste capacity trying to predict it.
- If spindle speed or tool varies across experiments, add it as an extra constant input channel. Without it, the model has no way to tell those conditions apart.
- Start with the single linear layer alone. If it already explains around 90% of the variance, the deep part is a refinement and should be presented that way.

If you'd like, I can help you estimate the required receptive field from your sampling rate and the modal damping values, or set up the FRF-based baseline comparison.

Here's a small hand-calculable example, using the same causal 1D convolution as in the model, with made-up but physically plausible numbers.

## Setup

Take a kernel with 3 weights, in units of µm/N:

h = [h₀, h₁, h₂] = [0.5, 0.3, 0.2]

And a short force signal in N, roughly one tooth passing through the cut:

fx = [0, 10, 20, 10, 0, 0, 0]  for n = 0 … 6

The causal convolution is:

dx[n] = h₀·fx[n] + h₁·fx[n−1] + h₂·fx[n−2]

Samples before n = 0 count as zero (this is the left padding).

## Step-by-step computation

| n | fx[n] | fx[n−1] | fx[n−2] | 0.5·fx[n] + 0.3·fx[n−1] + 0.2·fx[n−2] | dx[n] |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 + 0 + 0 | 0 |
| 1 | 10 | 0 | 0 | 5 + 0 + 0 | 5 |
| 2 | 20 | 10 | 0 | 10 + 3 + 0 | 13 |
| 3 | 10 | 20 | 10 | 5 + 6 + 2 | 13 |
| 4 | 0 | 10 | 20 | 0 + 3 + 4 | 7 |
| 5 | 0 | 0 | 10 | 0 + 0 + 2 | 2 |
| 6 | 0 | 0 | 0 | 0 + 0 + 0 | 0 |

The result is dx = [0, 5, 13, 13, 7, 2, 0] µm.

## Interpreting the numbers

The force peaks at n = 2, but the deflection stays high through n = 3. The kernel spreads each force sample over three time steps, so the response lags behind the load.

At n = 4 and n = 5 the force is already zero, yet the tool is still deflected by 7 µm and then 2 µm. That tail is the system's memory of past force. In a real tool it would be the ringing and decay of the structure, which is why the kernel length has to cover the decay time.

The kernel weights sum to 0.5 + 0.3 + 0.2 = 1.0 µm/N. That sum is the static compliance (the DC gain). If you apply a constant 10 N force, the steady-state deflection becomes 10 µm, which is just force divided by stiffness. A real tool's kernel would also contain negative weights, which produce oscillation (vibration) instead of a smooth lag.

## Adding the second input channel (fy)

Deflection in x also depends on force in y, through cross-coupling. Add a second kernel for that:

hₓᵧ = [0.1, 0.1, 0]

fy = [0, 0, 5, 10, 5, 0, 0]

The cross term is 0.1·fy[n] + 0.1·fy[n−1]:

| n | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| Cross term | 0 | 0 | 0.5 | 1.5 | 1.5 | 0.5 | 0 |
| dx total (direct + cross) | 0 | 5 | 13.5 | 14.5 | 8.5 | 2.5 | 0 |

This is exactly what one output channel of `Conv1d(in_channels=2, …)` computes: one weight vector per input channel, with the results summed (plus a bias b, which is 0 here).

## How the network learns these weights (one gradient step)

Go back to the single-channel prediction ŷ = [0, 5, 13, 13, 7, 2, 0]. Suppose the measured deflection was:

y = [0, 6, 14, 13, 6, 2, 0]

The error is e = ŷ − y = [0, −1, −1, 0, 1, 0, 0], so the loss is L = Σ e² = 3.

The gradient of the loss with respect to each weight is the error correlated with the input shifted by k:

∂L/∂hₖ = 2 · Σₙ e[n] · fx[n−k]

- k = 0: 2·(−1·10 − 1·20 + 0·10 + 1·0) = −60
- k = 1: 2·(−1·0 − 1·10 + 0·20 + 1·10) = 0
- k = 2: 2·(−1·0 − 1·0 + 0·10 + 1·20) = +40

A gradient-descent update with learning rate η = 0.001 gives:

h₀ = 0.5 + 0.06 = 0.56, h₁ = 0.3, h₂ = 0.2 − 0.04 = 0.16

Recomputing with the new kernel gives ŷ = [0, 5.6, 14.2, 13.2, 6.2, 1.6, 0]. The loss drops from 3 to 0.44.

Training a CNN is just this step repeated over thousands of windows and over all kernels at once. In your case, the weights end up encoding how strongly and for how long the tool responds to force from each direction.

# RELU Action
ReLU comes in right after each hidden convolution, before the result goes on to the next layer. It is applied element-wise to every sample of every feature map:

ReLU(z) = max(0, z)

The order inside one hidden layer is:

input → convolution (+ bias) → ReLU → next layer's convolution → … → final convolution (no ReLU) → output

The final layer has no ReLU because deflection can be negative, and ReLU would cut that off. In the code I gave earlier I used GELU, which is a smooth version of ReLU, but the role is the same.

## Example: a 2-layer network

Use the same force signal as before:

fx = [0, 10, 20, 10, 0, 0, 0]

### Layer 1: three kernels, each 2 taps long (causal)

| Channel | Kernel [w₀, w₁] | Formula | Meaning |
|---|---|---|---|
| z₁ | [1, −1] | fx[n] − fx[n−1] | Force rising |
| z₂ | [−1, 1] | fx[n−1] − fx[n] | Force falling |
| z₃ | [1, 0] | fx[n] | Force itself |

Before ReLU, the feature maps are:

| n | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| z₁ | 0 | 10 | 10 | −10 | −10 | 0 | 0 |
| z₂ | 0 | −10 | −10 | 10 | 10 | 0 | 0 |
| z₃ | 0 | 10 | 20 | 10 | 0 | 0 | 0 |

### ReLU: a = max(0, z)

| n | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| a₁ (loading) | 0 | 10 | 10 | 0 | 0 | 0 | 0 |
| a₂ (unloading) | 0 | 0 | 0 | 10 | 10 | 0 | 0 |
| a₃ (force) | 0 | 10 | 20 | 10 | 0 | 0 | 0 |

ReLU has split the signal into two separate channels. a₁ is active only while the tooth is loading the tool, and a₂ is active only while it is unloading.

### Layer 2: combine the channels (kernel length 1, to keep the arithmetic simple)

dx[n] = 0.5·a₃[n] + 0.2·a₁[n] + 0.05·a₂[n]

| n | 0.5·a₃ | 0.2·a₁ | 0.05·a₂ | dx[n] |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 |
| 1 | 5 | 2 | 0 | 7 |
| 2 | 10 | 2 | 0 | 12 |
| 3 | 5 | 0 | 0.5 | 5.5 |
| 4 | 0 | 0 | 0.5 | 0.5 |
| 5 | 0 | 0 | 0 | 0 |
| 6 | 0 | 0 | 0 | 0 |

## Why ReLU matters: the same network without it

Remove ReLU and use z instead of a. Since z₂ = −z₁, the two layers collapse algebraically:

dx[n] = 0.5·fx[n] + 0.2·z₁[n] + 0.05·(−z₁[n]) = 0.5·fx[n] + 0.15·(fx[n] − fx[n−1])
  = 0.65·fx[n] − 0.15·fx[n−1]

That is just one linear kernel [0.65, −0.15]. Two layers without activation are no more expressive than one layer.

| n | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Without ReLU | 0 | 6.5 | 11.5 | 3.5 | −1.5 | 0 |
| With ReLU | 0 | 7 | 12 | 5.5 | 0.5 | 0 |

The key difference is this. A linear filter must treat a force drop as a force rise with the sign flipped, using the same weight (0.15 here). With ReLU, the network has learned separate gains: 0.2 for loading and 0.05 for unloading.

In milling, this kind of asymmetry has real physical causes. Examples include friction or micro-slip in the tool clamping (hysteresis), the tooth entering versus leaving the cut, process damping, and contact stiffness. The linear model predicts −1.5 µm at n = 4, a rebound past zero, which a friction-damped joint may not show at all.

Bias plus ReLU acts as a threshold. A kernel [1, 0] with bias −15 gives ReLU(fx − 15), which is nonzero only when the force exceeds 15 N. At n = 2 it equals 5, everywhere else it is 0. This lets the network model effects that only appear above a certain load, such as a joint starting to slip.

## ReLU during training (backpropagation)

The derivative of ReLU is 1 where z > 0 and 0 where z ≤ 0. So ReLU also controls which errors reach which weights.

At n = 3, z₁ = −10 was clipped to 0. Any prediction error at n = 3 therefore gives zero gradient to the "rising" kernel [1, −1]. That kernel only learns from moments when the force is actually rising. The unloading kernel, in turn, only learns from unloading moments.

This is how the channels specialize. Each kernel ends up responsible for one regime of the signal, and the next layer learns how much each regime contributes to the deflection.