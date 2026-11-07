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


# GPT
# Understanding S4 and S4D from Scratch: A Beginner's Guide

Let's understand this step by step, starting with the basic physics of a milling machine and gradually moving toward the S4 deep-learning model.

You do **not** need to understand all the mathematics immediately. The most important thing is to understand what the model does, why it works, and how you could use it in your force-to-deflection prediction problem.

We'll cover:

1. What problem are we trying to solve?
2. What are force, deflection, and structural dynamics?
3. What is a state-space model (SSM)?
4. What do the mathematical equations mean?
5. What is the difference between a state-space model and a CNN?
6. How does S4 make the model more efficient?
7. What is S4D, and why is it related to vibration modes?
8. How does the Python code work?
9. How can you use S4D to predict milling tool deflection?
10. What are its limitations, and how should you start?

---

# 1. First, understand the problem

Imagine that you have a milling machine cutting a metal workpiece.

During cutting, the rotating tool experiences forces. These forces cause the tool to bend slightly.

You want to predict how much the tool bends at every moment using the measured cutting forces.

This is your **force-to-deflection prediction problem**.

For example, imagine measuring the following cutting force:

| Time (ms) | Cutting force (N) | Tool deflection (µm) |
|---:|---:|---:|
| 0 | 0 | 0 |
| 1 | 10 | 2 |
| 2 | 20 | 6 |
| 3 | 15 | 9 |
| 4 | 5 | 8 |
| 5 | 0 | 5 |
| 6 | 0 | 3 |

These numbers are illustrative, not measurements from a real milling machine.

Notice something important: **the deflection does not necessarily return to zero immediately when the cutting force becomes zero.**

Why?

Because the tool and machine structure have mass, stiffness, and damping. When a force bends the tool, the structure can continue vibrating after that force disappears.

This is called *structural dynamics*.

## Why is predicting deflection difficult?

The current deflection depends not only on the current force but also on the forces applied earlier.

For example:

- A force applied at time 1 ms starts moving the tool.
- Another force at time 2 ms adds to its motion.
- A later force may increase or reduce the vibration.
- Even after the force disappears, the tool may continue vibrating.

Therefore, a model that considers only the current force may miss important information.

You need a model that remembers the relevant history of the forces.

This is where a state-space model becomes useful.

---

# 2. What is a state-space model (SSM)?

A **state-space model** is a mathematical way to describe how a system changes over time.

It is widely used in control engineering, robotics, electrical engineering, vibration analysis, and signal processing.

In fact, if you have studied control systems, you have probably already encountered a state-space model.

A state-space model has three main components:

1. **Input:** What enters the system.
2. **State:** The internal condition of the system.
3. **Output:** What you measure or want to predict.

For your milling problem:

| Component | Meaning |
|---|---|
| Input \(u(t)\) | Cutting force |
| State \(x(t)\) | Internal vibration condition of the tool |
| Output \(y(t)\) | Tool deflection |

Let's understand each component.

### 2.1 Input: Cutting force

Suppose you measure the cutting force in the X direction.

Your input signal might look like this:

\[
u=[0,\ 10,\ 20,\ 10,\ 0,\ 0,\ 0]
\]

Each number represents the force measured at a particular time.

In a real system, the input could be multidimensional:

\[
\mathbf{u}(t)=
\begin{bmatrix}
F_x(t)\\
F_y(t)\\
F_z(t)
\end{bmatrix}
\]

Here:

- \(F_x\) is the cutting force in the X direction.
- \(F_y\) is the cutting force in the Y direction.
- \(F_z\) is the cutting force in the Z direction.

You might predict one deflection direction at a time, or predict all three directions together.

### 2.2 State: What is happening inside the tool?

This is the most important concept to understand.

Imagine pushing a spring.

The spring moves when you push it. If you stop pushing, it may continue moving before settling down.

At a particular instant, knowing only the applied force is not enough to determine the spring's future motion. You also need to know its current displacement and velocity.

These are examples of *state variables*.

For a simple vibrating system, the state might be:

\[
x(t)=
\begin{bmatrix}
q(t)\\
\dot q(t)
\end{bmatrix}
\]

where:

- \(q(t)\) is the displacement.
- \(\dot q(t)\) is the velocity.

For a real milling tool, the state could contain the displacements and velocities of multiple vibration modes.

You can think of the state as a compact description of the system's current dynamic condition.

**Important:** The state does not necessarily store every previous force measurement. Instead, it summarizes the part of the past that matters for predicting the future.

### 2.3 Output: Tool deflection

The output is the quantity you want to predict.

For example:

\[
y(t)=q(t)
\]

If the displacement is measured in metres, the output is in metres. You might convert it to micrometres for easier interpretation.

Your objective is to learn a model that takes the cutting force as input and produces an accurate estimate of tool deflection as output.

---

# 3. The two fundamental equations

A continuous-time state-space model is described by two equations:

\[
\boxed{\dot{x}(t)=Ax(t)+Bu(t)}
\]

\[
\boxed{y(t)=Cx(t)+Du(t)}
\]

Don't worry if these look complicated. Each part has a straightforward meaning.

## 3.1 The first equation: How the state changes

\[
\dot{x}(t)=Ax(t)+Bu(t)
\]

Read this as:

**The rate at which the internal state changes depends on the current state and the applied input.**

Let's break it down.

| Symbol | Meaning | Milling example |
|---|---|---|
| \(x(t)\) | Current state | Modal displacements and velocities |
| \(\dot{x}(t)\) | Rate of change of the state | How quickly those states change |
| \(A\) | State-transition dynamics | Natural frequencies, damping, and modal interactions |
| \(B\) | Input coupling | How cutting force excites the system |
| \(u(t)\) | Input | Measured cutting force |

The term \(Ax(t)\) describes how the structure behaves even without a new force being applied.

The term \(Bu(t)\) describes how the cutting force affects that state.

For example, if the tool is already vibrating, its existing motion influences what happens next. A new cutting force adds to that motion.

## 3.2 The second equation: How the output is calculated

\[
y(t)=Cx(t)+Du(t)
\]

Read this as:

**The output depends on the internal state and, potentially, the current input directly.**

Here:

- \(C\) determines how the internal state contributes to the measured deflection.
- \(D\) describes any direct input-to-output contribution.

For a basic mechanical vibration model, you will often use \(D=0\). In that case, the deflection is obtained from the state.

The direct term may be appropriate in other systems, but you should not assume it is necessary for your particular mechanical setup.

## 3.3 Where do these equations come from?

They come directly from physics.

Consider a simple mass-spring-damper system:

\[
m\ddot q+c\dot q+kq=F(t)
\]

where:

- \(m\) is mass.
- \(c\) is damping.
- \(k\) is stiffness.
- \(q\) is displacement.
- \(F(t)\) is applied force.

This is Newton's second law expressed for a vibrating structure.

Rearranging:

\[
\ddot q=
-\frac{k}{m}q
-\frac{c}{m}\dot q
+\frac{1}{m}F(t)
\]

Now define two state variables:

\[
x_1=q,\qquad x_2=\dot q
\]

Then:

\[
\dot x_1=x_2
\]

\[
\dot x_2=-\frac{k}{m}x_1-\frac{c}{m}x_2+\frac{1}{m}F(t)
\]

These equations can be combined into matrix form:

\[
\begin{bmatrix}
\dot x_1\\
\dot x_2
\end{bmatrix}
=
\underbrace{
\begin{bmatrix}
0&1\\
-\frac{k}{m}&-\frac{c}{m}
\end{bmatrix}}_{A}
\begin{bmatrix}
x_1\\
x_2
\end{bmatrix}
+
\underbrace{
\begin{bmatrix}
0\\
\frac{1}{m}
\end{bmatrix}}_{B}
F(t)
\]

The output displacement is:

\[
y=
\underbrace{\begin{bmatrix}1&0\end{bmatrix}}_{C}
x
\]

This is a state-space model derived from mechanical physics.

The same general idea applies to more complicated systems with many modes of vibration.

### A critical distinction

In a conventional physics-based state-space model, you can derive \(A\), \(B\), \(C\), and \(D\) from physical parameters, modal testing, or system identification.

In a learned state-space model, you estimate some or all of these parameters from data.

However, **S4 is not simply a conventional state-space model with arbitrary learned matrices**. It introduces specific parameter structures and computational techniques that make long-sequence learning practical.

That is the key difference we will explore next.

---

# 4. What is the difference between an ordinary SSM and S4?

Now that you understand state-space models, we can introduce S4.

S4 stands for **Structured State Space Sequence model**. It was introduced by researchers Albert Gu, Karan Goel, and Christopher Ré in 2021.

The main motivation was to build a neural-network layer that can learn relationships across long sequences without requiring an enormous number of parameters or excessively expensive computation.

Let's understand the problem it solves.

## 4.1 The challenge with ordinary state-space models

Suppose you want to model a milling tool whose vibration takes a long time to settle down.

A simple state-space model can represent this behaviour, but learning a large, unrestricted state-transition matrix \(A\) can be difficult.

For example, if you use 100 state variables, \(A\) contains:

\[
100\times100=10{,}000
\]

entries.

If you use 1,000 state variables, it contains:

\[
1000\times1000=1{,}000{,}000
\]

entries.

Large, unrestricted matrices can make optimization and computation expensive. Poorly chosen dynamics can also cause the state to grow uncontrollably or lose information too quickly.

S4 addresses these challenges using a carefully structured state-space representation.

## 4.2 What does "structured" mean?

Structured means that the model's parameters are organized in a way that makes their mathematical operations efficient.

Instead of treating every entry of \(A\) as an unrelated parameter, S4 uses mathematical structure to simplify the computation.

The original S4 approach uses a structure called **normal plus low-rank**, together with specialized mathematical techniques.

A later approach called S4D showed that a simpler diagonal state matrix can also be effective.

This is especially interesting for vibration analysis because diagonal state-space models can be interpreted in terms of independent dynamic modes.

We'll return to that idea shortly.

## 4.3 Why is S4 useful for long sequences?

Imagine collecting cutting force measurements at 10,000 samples per second.

A 10-second recording contains:

\[
10{,}000\times10=100{,}000
\]

samples.

A model must learn how forces at earlier times influence deflection at later times.

Some effects may disappear quickly. Others, particularly lightly damped vibrations, may persist for many samples.

A conventional convolutional neural network might need a large receptive field to capture these effects.

S4 instead represents long-term behaviour through a relatively compact dynamic system.

This does not mean S4 automatically outperforms a CNN. It means that its parameterization is naturally suited to representing long temporal dependencies.

---

# 5. The important connection: SSMs and convolutions

This is probably the most important mathematical idea in the entire explanation.

**A linear state-space model can also be represented as a convolutional layer.**

To understand why, let's first understand what a convolution does.

## 5.1 What is a convolution?

Imagine you want to predict the current deflection from the recent history of cutting forces.

A simple model might be:

\[
y_k=
w_0u_k+
w_1u_{k-1}+
w_2u_{k-2}
\]

where:

- \(u_k\) is the current force.
- \(u_{k-1}\) is the force one sample earlier.
- \(u_{k-2}\) is the force two samples earlier.
- \(w_0,w_1,w_2\) are learned weights.

Suppose the weights are:

\[
w=[0.5,\ 0.4,\ 0.2]
\]

and the forces are:

\[
u_k=10,\qquad u_{k-1}=20,\qquad u_{k-2}=5
\]

Then:

\[
y_k=0.5(10)+0.4(20)+0.2(5)
\]

\[
\boxed{y_k=14.0}
\]

This prediction depends on three force samples rather than just the current one.

A convolutional neural network generalizes this idea using many weights, multiple channels, and possibly multiple layers.

## 5.2 The limitation of a finite convolution

Suppose the cutting force stops, but the tool continues vibrating for thousands of samples.

A convolution with only three weights cannot directly represent a long history of dynamic effects.

You could increase the kernel length:

\[
w=[w_0,w_1,w_2,\ldots,w_{9999}]
\]

But then you need to store and potentially learn 10,000 weights for that kernel.

This can be expensive, especially when you have multiple input and output channels.

A temporal convolutional network (TCN) can expand its receptive field using dilation and multiple layers, so it does not always need one huge kernel. Nevertheless, long dynamic responses can be challenging to represent efficiently.

## 5.3 How the state-space model solves this

Consider the discrete-time state-space equations:

\[
x_k=\bar A x_{k-1}+\bar B u_k
\]

\[
y_k=Cx_k+Du_k
\]

The bars indicate that the continuous-time system has been converted into a discrete-time system suitable for sampled data.

For now, ignore the direct term \(Du_k\).

Assume the system starts from rest:

\[
x_{-1}=0
\]

Then:

\[
x_0=\bar B u_0
\]

At the next sample:

\[
x_1=\bar A\bar B u_0+\bar B u_1
\]

At the following sample:

\[
x_2=\bar A^2\bar B u_0+\bar A\bar B u_1+\bar B u_2
\]

The output is obtained by multiplying the state by \(C\).

Therefore:

\[
y_2=C\bar A^2\bar B u_0+
C\bar A\bar B u_1+
C\bar B u_2
\]

Notice the pattern.

Every earlier input contributes to the current output, with a coefficient determined by the system's dynamics.

In general:

\[
\boxed{
y_k=\sum_{j=0}^{k}K_j u_{k-j}
}
\]

where the convolution kernel is:

\[
\boxed{
K_j=C\bar A^j\bar B
}
\]

for a zero initial state and \(D=0\).

If \(D\neq0\), the direct term must also be included at the current sample.

**This is the key insight:** the state-space equations implicitly generate a convolution kernel.

The kernel is not an arbitrary list of unrelated weights. Its coefficients are generated by the system's parameters.

## 5.4 Why this is powerful

Imagine two models.

**Model A: Ordinary convolution**

You learn:

\[
K_0,K_1,K_2,\ldots,K_{9999}
\]

Every coefficient is an independent parameter unless you impose additional constraints.

**Model B: State-space model**

You learn a relatively small collection of parameters:

\[
\bar A,\quad \bar B,\quad C
\]

These parameters generate the coefficients:

\[
K_j=C\bar A^j\bar B
\]

The kernel can be extremely long even though it is generated by a compact dynamic system.

This is a form of parameter sharing: many temporal coefficients are tied together through the same state-transition dynamics.

It can make the model particularly suitable for signals whose temporal behaviour follows a physical pattern, such as vibration.

---

# 6. The two ways to run an SSM

A state-space model can be evaluated in two different ways.

The first is useful for understanding how the model works. The second is useful for training a neural network efficiently.

## 6.1 Method A: Recurrence

The recurrence is simply the state-space update:

\[
x_k=\bar A x_{k-1}+\bar B u_k
\]

\[
y_k=Cx_k+Du_k
\]

You process the force measurements sequentially.

For every new sample:

1. Read the current cutting force.
2. Update the internal state.
3. Calculate the predicted deflection.
4. Keep the updated state for the next sample.

For example:

```python
state = initial_state

for force in force_samples:
    state = A_bar @ state + B_bar * force
    deflection = C @ state + D * force
```

This is conceptual pseudocode; actual implementations must account for matrix dimensions and input and output channels.

The important point is that you do not need to store the entire force history to update the state.

You retain the current state and process the next sample.

This makes recurrence attractive for real-time inference.

For a fixed-size state, the computational cost per sample does not grow with the length of the recording already processed.

However, a large state can still be expensive, and the exact runtime depends on the implementation and hardware.

## 6.2 Method B: Convolution

Instead of processing samples one at a time, you first generate the convolution kernel:

\[
K_j=C\bar A^j\bar B
\]

Then you calculate the output of the entire sequence using convolution.

For long sequences, convolution can be accelerated with the Fast Fourier Transform (FFT).

The FFT allows a convolution to be computed using multiplication in the frequency domain.

Conceptually:

\[
\text{Output}=
\operatorname{IFFT}
\left[
\operatorname{FFT}(u)
\cdot
\operatorname{FFT}(K)
\right]
\]

In practice, the sequences must be padded appropriately to obtain the desired linear convolution rather than an unwanted circular convolution.

### Which method should you use?

| Task | Useful approach |
|---|---|
| Understanding the model | Recurrence |
| Training on long sequences in parallel | Convolution |
| Predicting one new sample at a time | Recurrence |
| Predicting an entire recorded cutting sequence | Convolution or recurrence |
| Deploying on a machine controller | Recurrence may be suitable |

The distinction is not that one method describes different physics. Both methods represent the same linear time-invariant system when implemented consistently.

The difference is how the computation is organized.

---

# 7. A numerical example: Understanding the state-space model

Let's work through the example from your original explanation.

Consider a one-state discrete-time model:

\[
x_k=0.8x_{k-1}+u_k
\]

\[
y_k=0.5x_k
\]

Assume the initial state is zero.

The parameters are:

\[
\bar A=0.8,\qquad \bar B=1,\qquad C=0.5,\qquad D=0
\]

These numbers are chosen for demonstration. They are not calibrated parameters for a milling tool.

## 7.1 What does the number 0.8 mean?

The state update is:

\[
x_k=0.8x_{k-1}+u_k
\]

This says that 80% of the previous state remains in the next state before the new input is added.

If there is no new force:

\[
u_k=0
\]

then:

\[
x_k=0.8x_{k-1}
\]

The state gradually decreases.

For example, if the state is initially 100 and the input becomes zero:

| Sample | Previous state | New input | New state |
|---:|---:|---:|---:|
| 0 | — | — | 100.00 |
| 1 | 100.00 | 0 | 80.00 |
| 2 | 80.00 | 0 | 64.00 |
| 3 | 64.00 | 0 | 51.20 |
| 4 | 51.20 | 0 | 40.96 |

This is an example of a decaying state.

A real vibrating structure often exhibits decay too, but its response may oscillate rather than simply decrease in one direction.

## 7.2 Now apply a cutting-force sequence

Use:

\[
u=[0,10,20,10,0,0,0]
\]

The state update is:

\[
x_k=0.8x_{k-1}+u_k
\]

The output is:

\[
y_k=0.5x_k
\]

Working through the sequence gives:

| Sample \(k\) | Input \(u_k\) | State \(x_k\) | Output \(y_k\) |
|---:|---:|---:|---:|
| 0 | 0 | 0.00 | 0.00 |
| 1 | 10 | 10.00 | 5.00 |
| 2 | 20 | 28.00 | 14.00 |
| 3 | 10 | 32.40 | 16.20 |
| 4 | 0 | 25.92 | 12.96 |
| 5 | 0 | 20.74 | 10.37 |
| 6 | 0 | 16.59 | 8.29 |

Observe sample 4.

The cutting force is zero, but the output is still:

\[
y_4=12.96
\]

Why?

Because the previous state has not yet decayed to zero.

This is how the model retains information about the system's previous excitation.

**One important limitation:** this one-state example decays without oscillating. It illustrates memory and decay, but it is not a realistic model of every milling vibration mode.

To model oscillatory vibration, we need a more expressive state representation.

---

# 8. What makes S4D especially interesting for vibration analysis?

Now we arrive at the connection between S4D and mechanical vibration.

A milling tool does not usually behave like one simple spring. Its structure has multiple vibration modes, each with its own natural frequency, damping, and mode shape.

S4D can represent these dynamics using a structured state-space model with a diagonal, complex-valued state-transition matrix.

Let's understand what that means.

## 8.1 What is a vibration mode?

Imagine striking a metal ruler that extends over the edge of a table.

The ruler bends and vibrates.

Now imagine a milling tool attached to a spindle. The tool and spindle assembly can also vibrate when cutting forces act on it.

A structure can vibrate in different patterns called **natural modes**.

Each mode has a characteristic natural frequency.

For example, suppose a modal test identifies three important modes:

| Mode | Illustrative natural frequency | Illustrative damping ratio |
|---|---:|---:|
| Mode 1 | 500 Hz | 0.02 |
| Mode 2 | 1,200 Hz | 0.015 |
| Mode 3 | 2,500 Hz | 0.03 |

These are hypothetical values, not measurements of your machine.

Mode 1 corresponds to a vibration pattern around 500 Hz, Mode 2 around 1,200 Hz, and Mode 3 around 2,500 Hz.

Each mode may contribute differently to tool deflection, depending on where the cutting force acts and where the deflection is measured.

The total response is a combination of these modal contributions.

## 8.2 A single vibration mode behaves like a damped oscillator

For one mechanical mode, a simplified equation is:

\[
\ddot q+2\zeta\omega_n\dot q+\omega_n^2q=f(t)
\]

Here:

- \(q\) is the modal coordinate.
- \(\omega_n\) is the natural angular frequency.
- \(\zeta\) is the damping ratio.
- \(f(t)\) is the modal force, after accounting for the mode's force coupling.

The natural angular frequency is:

\[
\omega_n=2\pi f_n
\]

where \(f_n\) is the natural frequency in hertz.

For an underdamped mode, the damped angular frequency is:

\[
\omega_d=\omega_n\sqrt{1-\zeta^2}
\]

Its free response has the form:

\[
q(t)=e^{-\zeta\omega_n t}
\left[
a\cos(\omega_d t)+b\sin(\omega_d t)
\right]
\]

where \(a\) and \(b\) depend on the initial conditions.

This equation contains two important effects:

1. The cosine and sine terms describe oscillation.
2. The exponential term describes decay caused by damping.

A lightly damped mode can continue vibrating for a relatively long time.

That is precisely the kind of temporal behaviour a long-memory model needs to capture.

## 8.3 Why complex numbers appear

You may have noticed that S4D uses complex-valued parameters.

This is not just a mathematical trick. Complex numbers provide a convenient representation of oscillation.

Consider a complex eigenvalue:

\[
\boxed{\lambda=-\zeta\omega_n+i\omega_d}
\]

where \(i=\sqrt{-1}\).

Its two parts have different physical interpretations:

\[
\operatorname{Re}(\lambda)=-\zeta\omega_n
\]

\[
\operatorname{Im}(\lambda)=\omega_d
\]

The real part determines the exponential decay rate.

The imaginary part determines the oscillation frequency.

If the real part is negative, the corresponding free response decays.

If the imaginary part is nonzero, the response oscillates.

For example, suppose:

\[
\lambda=-5+i100
\]

Then:

- The decay rate is \(5\) per second.
- The oscillation frequency is approximately \(100/(2\pi)\), or 15.9 Hz.

This is a simplified example of a continuous-time eigenvalue.

It is not a calibrated milling-tool mode.

## 8.4 From a continuous eigenvalue to a discrete eigenvalue

Your force sensor produces sampled data, so the model must operate in discrete time.

If the sampling interval is \(\Delta\), a continuous-time eigenvalue \(\lambda\) becomes a discrete-time eigenvalue:

\[
\boxed{\bar\lambda=e^{\lambda\Delta}}
\]

Using the previous example, suppose the sampling interval is:

\[
\Delta=0.001\text{ s}
\]

Then:

\[
\bar\lambda=e^{(-5+i100)(0.001)}
\]

\[
\bar\lambda=e^{-0.005+i0.1}
\]

Using the exponential identity:

\[
e^{a+ib}=e^a(\cos b+i\sin b)
\]

we obtain:

\[
\bar\lambda=e^{-0.005}
\left(\cos 0.1+i\sin 0.1\right)
\]

This represents a state that decays slightly and rotates in the complex plane at each time step.

The complex rotation corresponds to oscillation. The decreasing magnitude corresponds to damping.

For a discrete-time system to be asymptotically stable, its eigenvalues must have magnitudes below one:

\[
|\bar\lambda|<1
\]

In this example:

\[
|\bar\lambda|=e^{-0.005}<1
\]

Therefore, the free response decays over time.

### Why this matters for S4D

A diagonal complex state matrix can represent multiple oscillatory components:

\[
\bar A=
\begin{bmatrix}
\bar\lambda_1&0&0\\
0&\bar\lambda_2&0\\
0&0&\bar\lambda_3
\end{bmatrix}
\]

Each diagonal entry governs one state component.

With suitable input and output mappings, these state components can represent different damped oscillatory contributions to the output.

This is why S4D is particularly interesting for vibration signals: **its state dynamics can be interpreted in terms of decaying oscillations rather than arbitrary temporal weights.**

However, a learned S4D state does not automatically correspond to a distinct physical mode. That interpretation is strongest when the model is initialized and constrained appropriately and its learned dynamics are validated against modal measurements.

---

# 9. What is HiPPO, and do you need it?

The original S4 method introduced a specialized initialization strategy associated with HiPPO.

HiPPO stands for *High-order Polynomial Projection Operators*.

The name sounds intimidating, but the basic motivation is understandable.

Imagine trying to summarize the last 10,000 force measurements using only a limited number of state variables.

You cannot keep every measurement separately if you want a compact representation.

You need a way to preserve useful information about the input history.

HiPPO provides a mathematical approach to maintaining a compact representation of the history using projections onto polynomial bases, such as Legendre polynomials.

The original S4 approach uses this idea to initialize its state dynamics so that long histories can be represented effectively.

### How is this relevant to your project?

There are two possible starting points.

**Option A: Generic sequence modelling**

You initialize the model using a standard S4/S4D initialization strategy and let it learn the relevant dynamics from data.

**Option B: Physics-informed initialization**

You use the results of a modal test to initialize the model with eigenvalues corresponding to known natural frequencies and damping ratios.

For your milling-tool problem, Option B is an attractive experiment because it provides a meaningful starting point.

For example, if modal testing identifies a dominant mode at 800 Hz, you can initialize a state component with a corresponding oscillation frequency.

You can do the same for other measured modes.

The model can then learn how those modes contribute to the observed force-to-deflection response.

There is an important qualification: initializing eigenvalues from modal measurements is only one part of the problem. The input coupling, output coupling, modal scaling, sampling interval, and force and displacement measurement locations must also be handled correctly.

**You do not need to implement HiPPO first to understand or test S4D.** For your application, a small physics-informed S4D model is a reasonable starting experiment.

---

# 10. How does the S4D convolution kernel work?

Let's now connect the vibration interpretation to the code in your original explanation.

For a diagonal state-space model:

\[
\bar A=\operatorname{diag}(\bar\lambda_1,\ldots,\bar\lambda_N)
\]

the convolution kernel is:

\[
K_j=C\bar A^j\bar B
\]

Since \(\bar A\) is diagonal, raising it to a power is straightforward:

\[
\bar A^j=
\operatorname{diag}
(\bar\lambda_1^j,\ldots,\bar\lambda_N^j)
\]

Therefore, each state component contributes a term that evolves according to its own eigenvalue.

For a scalar input and output, the kernel can be written as:

\[
\boxed{
K_j=\sum_{n=1}^{N}C_n\bar\lambda_n^j\bar B_n
}
\]

For complex-valued states, suitable conjugate pairs or an equivalent real-valued representation are needed to produce a real output.

This equation tells you something powerful:

The overall impulse response is a sum of decaying or oscillating components.

A single state can generate an exponentially decaying response. Complex-valued states can generate oscillations with exponential decay. Multiple states allow the model to represent a combination of these behaviours.

That is similar to representing a vibrating structure as a sum of modal responses.

## 10.1 Interpreting the original code

Your original code contains:

```python
lam = -torch.exp(log_neg_re) + 1j * im
```

This constructs continuous-time eigenvalues.

The real part is negative:

\[
\operatorname{Re}(\lambda)<0
\]

That helps enforce stable continuous-time dynamics.

Next:

```python
dt = torch.exp(log_dt)
```

This creates a positive time step.

Then:

```python
A_bar = torch.exp(lam * dt)
```

This converts the continuous-time eigenvalues into discrete-time eigenvalues.

Mathematically:

\[
\bar A=e^{A\Delta}
\]

For a diagonal matrix, this operation is applied elementwise to its diagonal entries.

The code then calculates:

```python
B_bar = (A_bar - 1) / lam * B
```

This implements the zero-order-hold discretization of the input matrix for each diagonal state, assuming nonzero eigenvalues.

Next:

```python
k = torch.arange(L)
```

This generates sample indices:

\[
0,1,2,\ldots,L-1
\]

Finally, the kernel is constructed using powers of the discrete eigenvalues:

```python
K = 2 * (
    (C * B_bar)[:, None]
    * A_bar[:, None] ** k
).real.sum(0)
```

Conceptually, this calculates a sum of modal contributions:

\[
K_j\approx 2\operatorname{Re}
\left[
\sum_{n=1}^{N}
C_n\bar B_n\bar\lambda_n^j
\right]
\]

The factor of two is appropriate when the representation stores one member of each complex-conjugate pair and the real output is reconstructed using the corresponding conjugate contribution.

It is not universally appropriate for every complex-valued parameterization.

The exact kernel formula depends on how the implementation defines its complex states and whether conjugate partners are stored explicitly or implicitly.

The remaining code computes the convolution efficiently using the FFT.

### An important implementation detail

The code is illustrative, not a complete production-ready S4D implementation.

In particular, a complete implementation must ensure that:

- The input and output dimensions match.
- The discretization corresponds to the chosen continuous-time model.
- The complex-state convention is consistent throughout the kernel calculation.
- FFT padding produces the intended linear convolution.
- The direct term \(Du\) is handled correctly.
- Initial-state effects are handled when processing a sequence that does not start from rest.

These details matter when translating the mathematics into working software.

---

# 11. How S4D becomes a deep-learning layer

So far, we have discussed a linear state-space model.

But you may be wondering:

**If the state-space model is linear, how can it learn complicated relationships between cutting forces and deflection?**

The answer is that S4D can be used as a component inside a larger neural network.

Let's look at the structure.

## 11.1 A single S4D layer

A simplified neural network layer can follow this sequence:

**Input → S4D → Nonlinear activation → Channel mixing → Output**

Suppose your input contains two force signals:

\[
u_k=
\begin{bmatrix}
F_x(k)\\
F_y(k)
\end{bmatrix}
\]

An S4D layer processes these signals and extracts temporal features.

A nonlinear activation, such as GELU, introduces nonlinear transformations.

A channel-mixing layer combines information from the different features.

The resulting output can be passed to another layer or used to predict deflection.

## 11.2 Why add nonlinearities?

A simple state-space model is linear and time-invariant.

For a fixed model, doubling the input doubles the output, assuming the initial state is also scaled appropriately.

But actual milling behaviour may not remain perfectly linear.

For example, the effective dynamics can change with:

- Cutting conditions.
- Spindle speed.
- Radial and axial engagement.
- Tool-workpiece contact.
- Process damping.
- Changing operating conditions.

A nonlinear neural network may learn some of these relationships if the training data adequately represents them.

However, adding nonlinear layers does not automatically make the model physically correct. The model still needs suitable data, validation, and an appropriate architecture.

## 11.3 What is a residual connection?

You may also see S4D layers used with residual connections.

A simplified residual block is:

\[
h_{\text{out}}=h_{\text{in}}+F(h_{\text{in}})
\]

Here:

- \(h_{\text{in}}\) is the input to the block.
- \(F\) is the transformation performed by the block.
- \(h_{\text{out}}\) is the output.

The block learns a correction to its input instead of having to reconstruct everything from scratch.

Residual connections can help train deeper networks.

Normalization layers may also be used to improve training stability.

A complete architecture might therefore look like:

```text
Cutting force signals
        |
        v
Input projection
        |
        v
S4D temporal layer
        |
        v
Nonlinear activation
        |
        v
Channel mixing
        |
        v
Residual connection + normalization
        |
        v
Additional S4D blocks
        |
        v
Output projection
        |
        v
Predicted tool deflection
```

This is a conceptual architecture. The precise ordering of normalization, activation, and residual connections varies across implementations.

---

# 12. How S4D compares with a CNN or TCN

Now let's compare the methods for your particular problem.

A temporal convolutional network (TCN) is a neural network designed to model sequences using temporal convolutions, often with dilated convolutions and residual connections.

Both TCNs and S4D can learn relationships between the past and present.

The difference lies primarily in how they represent temporal dependencies.

| Feature | TCN / CNN | S4D |
|---|---|---|
| Basic mechanism | Convolutional filters | Structured state-space dynamics |
| Temporal memory | Determined by the receptive field | Determined by the learned state dynamics |
| Long impulse responses | May require a large receptive field | Can represent long responses compactly |
| Oscillatory dynamics | Can learn them from data | Can represent them directly through complex eigenvalues |
| Physics-based initialization | Possible, but requires a suitable parameterization | Modal eigenvalues provide a natural initialization |
| Parallel training | Yes | Yes, using the convolution representation |
| Sequential inference | Possible | Possible using the state recurrence |
| Nonlinear behaviour | Usually handled through nonlinear layers | Also requires nonlinear layers or an input-dependent model |
| Interpretability | Temporal filters can be inspected | Eigenvalues can sometimes be related to decay rates and frequencies |

There is no universal winner.

A well-designed TCN may outperform S4D on your data, especially if the relevant dependencies are relatively short or the data is limited.

Conversely, S4D may be advantageous when the response contains long-lasting, lightly damped oscillations.

The best approach is to compare both models using the same dataset, train/test splits, input features, prediction targets, and evaluation metrics.

---

# 13. Applying S4D to your milling-tool deflection problem

Let's turn the theory into a practical research workflow.

Suppose you have recorded cutting forces and measured tool deflection during milling.

Your goal is to train a model that predicts deflection from force measurements.

There are three reasonable approaches to consider.

## Approach 1: Physics-based FRF model

Start with a conventional frequency-response-function (FRF) model.

An FRF describes how a system responds to sinusoidal excitation at different frequencies.

For a linear, time-invariant structure, the force-to-deflection relationship can be represented in the frequency domain as:

\[
Y(\omega)=H(\omega)U(\omega)
\]

where:`

- \(U(\omega)\) is the Fourier transform of the force.
- \(Y(\omega)\) is the Fourier transform of the deflection.
- \(H(\omega)\) is the force-to-deflection frequency response function.

For a single-input, single-output system:

\[
H(\omega)=\frac{Y(\omega)}{U(\omega)}
\]

provided the ratio is interpreted appropriately and the excitation is sufficient for reliable estimation.

In practice, FRFs are generally estimated from measured signals or calculated from a physical model.

An FRF-based model is a useful baseline because it gives you a direct way to check whether the measured dynamics are approximately linear and time-invariant.

### Why start here?

Before introducing a deep-learning model, you should establish how accurately a conventional structural-dynamics model predicts deflection.

Otherwise, you may not know whether a more complicated neural network is genuinely improving the prediction.

---

## Approach 2: A physics-informed S4D model

Once you have a reliable baseline, you can build an S4D model initialized using your modal measurements.

Suppose your modal test identifies several natural frequencies and damping ratios.

For each underdamped mode, calculate:

\[
\omega_n=2\pi f_n
\]

\[
\omega_d=\omega_n\sqrt{1-\zeta^2}
\]

Then construct the continuous-time eigenvalue:

\[
\boxed{
\lambda=-\zeta\omega_n+i\omega_d
}
\]

For a sampling interval \(\Delta\), discretize it:

\[
\boxed{
\bar\lambda=e^{\lambda\Delta}
}
\]

You can use these eigenvalues to initialize an S4D model.

The remaining parameters determine how the cutting forces excite the states and how those states contribute to the predicted deflection.

These parameters can be estimated from training data.

### A major practical caution

A modal test provides information about the structure, but it does not automatically determine every parameter needed for a predictive model.

For example, you still need to account for:

- The direction of the cutting force.
- The location where the force is applied.
- The location and direction of the deflection measurement.
- The scaling and units of the signals.
- The relationship between the measured modes and the selected state representation.
- The sampling interval and any sensor or acquisition-system delays.

Furthermore, an S4D state initialized from a modal frequency is not guaranteed to retain that exact physical interpretation after unrestricted training.

If interpretability is important, consider constraining the eigenvalues or regularizing them toward the measured modal parameters.

---

## Approach 3: A stacked S4D model

A single S4D layer models linear temporal dynamics.

If your cutting process contains significant nonlinear effects, you can test a network with several S4D layers and nonlinear transformations.

For example:

```text
Inputs:
Fx, Fy, Fz
      |
      v
Input projection
      |
      v
S4D block 1
      |
      v
S4D block 2
      |
      v
S4D block 3
      |
      v
Output layer
      |
      v
Predicted deflection:
dx, dy, dz
```

The model could predict:

\[
\hat{\mathbf y}_k=
\begin{bmatrix}
\hat d_x(k)\\
\hat d_y(k)\\
\hat d_z(k)
\end{bmatrix}
\]

The hat symbol indicates a prediction rather than a measured value.

Whether you need one, two, or several S4D blocks should be determined experimentally.

Start simple. A more complex model is only useful if it improves generalization.

---

# 14. What data should you prepare?

Before training S4D, you need to prepare your force and deflection measurements correctly.

Suppose your dataset contains the following columns:

| Timestamp | \(F_x\) (N) | \(F_y\) (N) | \(F_z\) (N) | \(d_x\) (µm) | \(d_y\) (µm) | \(d_z\) (µm) |
|---|---:|---:|---:|---:|---:|---:|
| 0.000 | 12.5 | 8.2 | 15.1 | 1.2 | 0.7 | 0.4 |
| 0.001 | 13.1 | 8.6 | 14.8 | 1.4 | 0.8 | 0.5 |
| 0.002 | 14.0 | 9.1 | 15.6 | 1.7 | 1.0 | 0.6 |
| 0.003 | 15.2 | 9.8 | 16.2 | 2.1 | 1.2 | 0.7 |

These are illustrative measurements.

Your input matrix would be:

\[
U=
\begin{bmatrix}
F_x(0)&F_y(0)&F_z(0)\\
F_x(1)&F_y(1)&F_z(1)\\
\vdots&\vdots&\vdots
\end{bmatrix}
\]

Your target matrix would be:

\[
Y=
\begin{bmatrix}
d_x(0)&d_y(0)&d_z(0)\\
d_x(1)&d_y(1)&d_z(1)\\
\vdots&\vdots&\vdots
\end{bmatrix}
\]

You then split these signals into training, validation, and test datasets.

### Important preparation steps

**1. Check the sampling rate.**

The force and deflection measurements must be synchronized and sampled at compatible rates.

If the signals have different sampling rates, align them carefully. Resampling must preserve the relevant vibration frequencies and avoid aliasing.

**2. Remove or handle sensor offsets.**

Force and deflection sensors may have nonzero baselines. Check whether offset correction is appropriate.

**3. Normalize the data.**

Normalization can help neural-network training. Calculate normalization statistics from the training data only, then apply the same transformation to validation and test data.

Keep track of the transformations so that predictions can be converted back into physical units.

**4. Avoid data leakage.**

If consecutive windows come from the same cutting trial, randomly assigning overlapping windows to training and test sets can produce misleadingly good results.

Prefer splitting by complete trials, workpieces, or operating conditions when possible.

**5. Include enough history.**

The model needs enough information to capture the relevant structural response. If the vibration decays slowly, a very short training window may not be sufficient.

S4D can represent long dependencies, but that does not eliminate the need for appropriate training data.

---

# 15. How do you train the model?

Suppose your input is the measured cutting force and your target is the measured deflection.

The model predicts:

\[
\hat Y=f_\theta(U)
\]

Here, \(\theta\) represents the learnable parameters.

You compare the predictions with the measured deflections using a loss function.

A common starting point is mean squared error (MSE):

\[
\boxed{
\operatorname{MSE}
=
\frac{1}{M}
\sum_{k=1}^{M}
(y_k-\hat y_k)^2
}
\]

where:

- \(y_k\) is the measured deflection.
- \(\hat y_k\) is the predicted deflection.
- \(M\) is the number of evaluated samples.

Training adjusts the model parameters to reduce this error.

For multiple output directions, the loss can combine the errors in X, Y, and Z.

However, the relative weighting matters if the output scales differ.

You can then evaluate the trained model using metrics such as:

- RMSE (root mean squared error).
- MAE (mean absolute error).
- \(R^2\), where appropriate.
- Frequency-domain error.
- Amplitude and phase error around dominant vibration modes.

For your problem, I would not rely on MSE alone. A model might achieve a low average error while still predicting the amplitude or phase of a dominant vibration incorrectly.

**A good model should predict both the time-domain deflection and the important dynamic characteristics of the structure.**

---

# 16. What about real-time deflection estimation?

This is another reason S4D is worth considering.

Suppose your machine controller receives a new cutting-force measurement every millisecond.

You want to predict the deflection immediately.

With a recurrent state-space implementation, the update can be performed as follows:

```python
def predict_step(force, state, A_bar, B_bar, C, D):
    state = A_bar @ state + B_bar @ force
    deflection = C @ state + D @ force
    return deflection, state
```

This is conceptual code for a single-input, single-output-compatible matrix formulation. A production implementation must explicitly handle the dimensions of the state, force channels, and output channels.

The main idea is that the model keeps its internal state between measurements.

You do not need to feed the entire previous force sequence into the model every time.

For a diagonal S4D model, state updates can be particularly efficient because the state-transition operation is elementwise.

Nevertheless, before deploying it on a real-time machine, you should measure:

- Inference latency.
- Worst-case execution time.
- Memory usage.
- Numerical stability.
- Prediction error under changing cutting conditions.
- Behaviour during startup, tool engagement, and interrupted cuts.

Also, the predicted deflection is not necessarily the same as the actual tool-tip displacement relative to the workpiece. That depends on the sensors, reference frame, structural flexibility, and what the model was trained to predict.

Real-time deployment should therefore follow careful validation.

---

# 17. Limitations: What S4D cannot automatically solve

S4D is promising, but it is not a magic replacement for physics or experimentation.

### Limitation 1: Linear dynamics within each SSM

A basic S4D layer has fixed linear dynamics.

It does not automatically change its eigenvalues when the spindle speed or cutting conditions change.

A multilayer neural network can model some operating-condition dependencies, but that requires appropriate inputs and training data.

If the dynamics vary significantly, you may need an architecture that explicitly conditions its predictions on operating conditions.

### Limitation 2: Incorrect modal information

If your modal test is inaccurate or does not represent the machine's operating configuration, initializing the model from that test may hurt performance.

The modal frequencies and damping ratios should correspond as closely as possible to the assembled tool, spindle, workpiece, and measurement configuration of interest.

### Limitation 3: Poorly synchronized data

If force and deflection measurements have a time offset, the model may learn an incorrect phase relationship.

For dynamic systems, this can be particularly damaging.

### Limitation 4: Limited training data

A model with many parameters can overfit a small dataset.

S4D's structured parameterization can be helpful, but it does not guarantee good generalization.

### Limitation 5: Changes in operating conditions

A model trained at one spindle speed or cutting engagement may not work equally well at another.

You should test its performance on operating conditions that were not included in training.

### Limitation 6: Physical interpretation is not guaranteed

Although the eigenvalues of a diagonal S4D model can be related to oscillatory dynamics, learned states do not automatically correspond one-to-one with physical modes.

To establish that interpretation, compare the learned dynamics against independent modal-test results and evaluate whether the predicted response is physically plausible.

---

# 18. My recommended approach for your research

For your milling force-to-deflection problem, I would use the following sequence.

| Stage | Model | Purpose |
|---|---|---|
| 1 | FRF-based model | Establish a physics-based baseline |
| 2 | Simple TCN | Establish a neural-network baseline |
| 3 | Single S4D layer | Test whether structured temporal dynamics improve prediction |
| 4 | Physics-informed S4D | Initialize using measured modal parameters |
| 5 | Stacked S4D | Investigate whether additional nonlinear modelling helps |
| 6 | Real-time recurrence | Evaluate deployment feasibility |

The important thing is to make each comparison fair.

Use the same held-out test trials, the same input and output definitions, and consistent evaluation metrics.

I would also evaluate whether the learned model captures the important modal frequencies and damping behaviour, rather than judging it solely by its prediction error.

If the FRF model performs well, that is useful evidence that the dominant force-to-deflection relationship can be represented approximately as a linear time-invariant system under the tested conditions.

If S4D substantially improves performance, investigate whether the improvement comes from better temporal modelling, nonlinear effects, or other patterns in the training data.

Do not assume that a lower prediction error automatically means that the model has learned the correct physical dynamics.

---

# 19. Final summary: The five concepts you should remember

Let's reduce the entire explanation to five ideas.

**1. A state-space model represents how a system evolves.**

It uses an internal state to summarize the system's current dynamic condition:

\[
x_k=\bar A x_{k-1}+\bar B u_k
\]

For your problem, the input is cutting force and the output is tool deflection.

**2. A state-space model is also a convolution.**

Its impulse-response kernel is generated by:

\[
K_j=C\bar A^j\bar B
\]

This gives the model a way to represent the influence of past forces.

**3. S4 makes state-space sequence modelling computationally practical.**

It uses structured parameters and specialized algorithms to handle long sequences efficiently.

**4. S4D uses a particularly simple state structure.**

A diagonal complex-valued state matrix can represent combinations of decaying oscillatory components. This makes it a natural candidate for investigating vibration dynamics.

**5. Physics-informed initialization is a promising research direction.**

If you already have reliable modal-test results, you can initialize the S4D eigenvalues using the measured natural frequencies and damping ratios, then train the remaining parameters using force and deflection data.

The result is a model that begins with physically meaningful dynamic characteristics but can still learn from experimental measurements.

## What I would do first

I would begin with a **small S4D model initialized from your measured modal parameters**, alongside an FRF baseline and a TCN baseline.

You do not need to build a deep network immediately. First determine whether one S4D layer can capture the dominant dynamics accurately.

Once that works, you can investigate whether additional layers improve the prediction under different cutting conditions.

**The ultimate goal is not simply to use a more advanced neural network. It is to determine whether a structured, physics-informed sequence model can predict milling-tool deflection more accurately and efficiently than your existing approach.**

# Mamba Git
# Mamba Explained for a Beginner: Predicting Milling Tool Deflection

Your document explains **Mamba**, a deep-learning model that could help predict how much a milling tool bends or vibrates when cutting material.

I'll explain it step by step, connecting it to concepts from your previous discussion about **AR(2), FIR filters, TCNs, S4, and S4D**. I'll also explain what the model does, how it differs from the other models, and whether it's a good choice for your project.

The main idea is this:

> **Mamba learns how a system changes over time while deciding which information from the past it should retain and which new information it should pay attention to.**

The document describes Mamba as an advanced model to compare against simpler approaches, rather than assuming it will automatically be the best choice for your milling project. Pasted text

---

# Part 1: What problem are we trying to solve?

Imagine that you have a milling machine cutting a metal workpiece.

As the cutting tool rotates and engages with the material, forces act on the tool. These forces cause the tool to vibrate and bend slightly.

You want to predict this bending, also called **tool deflection**.

For example, suppose your sensors measure:

- \(F_x\): cutting force in the X direction.
- \(F_y\): cutting force in the Y direction.

You want your model to predict:

- \(d_x\): tool deflection in the X direction.
- \(d_y\): tool deflection in the Y direction.

Your model therefore learns the relationship:

\[
\boxed{[F_x,F_y]\longrightarrow[d_x,d_y]}
\]

But there is a complication.

**Tool deflection does not depend only on the force at the current instant. It also depends on what happened earlier.**

### Example: The tool is vibrating

Suppose the tool receives a sudden force.

1. The force pushes the tool away from its original position.
2. The tool bends.
3. The tool starts moving back toward its original position.
4. Because of its inertia, it moves past that position.
5. It continues vibrating, with the vibration gradually decreasing because of damping.

Even if the cutting force suddenly becomes zero, the tool may continue vibrating.

This means that a model must remember information about the previous forces and the vibration they produced.

That is the problem Mamba is designed to help solve.

---

# Part 2: What is Mamba?

Mamba is a neural-network architecture based on **State Space Models (SSMs)**.

It was developed by Albert Gu and Tri Dao, primarily to model long sequences efficiently. Its original motivation was language modelling, but the underlying sequence-processing approach can also be investigated for physical signals such as milling forces and vibrations. Pasted text

To understand Mamba, first understand three simpler ideas.

### 1. AR(2): Remember the recent past

An AR(2) model predicts the current output using two previous output values.

For example:

\[
y[n]=a_1y[n-1]+a_2y[n-2]+bu[n]
\]

Here:

- \(y[n]\) is the current predicted deflection.
- \(y[n-1]\) is the previous deflection.
- \(y[n-2]\) is the deflection before that.
- \(u[n]\) is the current cutting force.
- \(a_1,a_2,b\) are model parameters.

The model remembers previous outputs to predict the next one.

### 2. FIR: Remember a fixed number of inputs

An FIR filter predicts its output using a fixed window of previous inputs.

For example:

\[
y[n]=b_0u[n]+b_1u[n-1]+b_2u[n-2]
\]

This model uses the current input and two previous inputs.

It does not automatically retain information older than that window.

### 3. TCN: Learn more complicated patterns

A Temporal Convolutional Network (TCN) uses causal convolutions and typically multiple layers to learn temporal patterns.

It can learn relationships between cutting forces and deflections that are more complicated than a simple linear filter.

However, its effective receptive field is finite: only a certain range of earlier samples can influence the prediction.

### Where does Mamba fit?

Mamba combines the idea of maintaining a compact state over time with a mechanism that can adapt its behaviour to the current input.

| Model | What it remembers | Main idea |
|---|---|---|
| AR(2) | A small number of previous outputs | Predict using recent history |
| FIR | A fixed number of previous inputs | Apply learned filter coefficients |
| TCN | A finite historical window | Learn complex temporal patterns |
| S4/S4D | Information encoded in a dynamic state | Model temporal behaviour using structured state-space dynamics |
| Mamba | Information encoded in a dynamic state | Adapt state updates according to the input |

The important distinction is that **Mamba does not need to explicitly store every previous force sample**. Instead, it maintains a compact internal state that carries information forward through time.

Let's examine how that works.

---

# Part 3: Understanding the state — Mamba's internal notebook

This is the most important concept in the document.

A state-space model maintains a variable called the **state**, usually represented by \(h[n]\).

Think of the state as a small notebook that travels with the signal.

At every time step, the model does two things:

1. Updates the notebook using the new input.
2. Reads the notebook to produce an output.

The document describes these operations using two equations.

## Equation 1: Update the state

\[
\boxed{h[n]=\bar A h[n-1]+\bar B x[n]}
\]

Let's understand each component.

| Symbol | Meaning in simple language |
|---|---|
| \(h[n]\) | The current internal state |
| \(h[n-1]\) | The previous internal state |
| \(\bar A\) | How the old state changes or persists |
| \(\bar B\) | How the new input affects the state |
| \(x[n]\) | The input at the current time step |

Suppose \(x[n]\) represents the cutting force.

The model combines two things:

- Information carried over from the previous state.
- New information introduced by the current force.

The result is the updated state.

## Equation 2: Produce the output

\[
\boxed{y[n]=Ch[n]}
\]

Here:

- \(h[n]\) is the current state.
- \(C\) determines how the state contributes to the output.
- \(y[n]\) is the predicted output.

In your milling project, \(y[n]\) could contain the predicted deflection in the X and Y directions.

### A simple analogy

Imagine that you are trying to predict the movement of a vibrating tool.

Your notebook contains information about its previous motion.

- The old notes tell you how the vibration was evolving.
- The new cutting force changes the motion.
- You update your understanding of the tool's condition.
- You use that updated understanding to predict its current deflection.

That is the basic state-space idea.

**Important:** A neural-network state is not necessarily the tool's actual physical position and velocity. In a physics-based model, the state can represent those quantities directly. In a learned Mamba model, the state may be a mathematical representation of useful historical information.

The document explains the roles of the state-transition, input, and output matrices in this notebook analogy. Pasted text

---

# Part 4: What is the difference between S4 and Mamba?

You previously learned about S4 and S4D. Understanding the difference between them and Mamba is essential.

The main difference is **whether the model's state-update rules remain fixed or change according to the current input**.

## 4.1 How S4 works

Imagine the milling tool is vibrating.

S4 learns rules that describe how information flows through its internal state.

In simplified form:

\[
h[n]=\bar A h[n-1]+\bar Bx[n]
\]

\[
y[n]=Ch[n]
\]

The matrices \(\bar A\), \(\bar B\), and \(C\) remain fixed across time steps in this standard formulation.

This means the model applies the same learned state-transition and input-processing rules at each step.

For example, the model might learn patterns corresponding to:
- Long-lasting vibrations.
- Rapidly decaying vibrations.
- Oscillations at different frequencies.
- Relationships between the input force and output deflection.

However, the state-update rules themselves do not change based on the particular force sample arriving at that instant.

This is called a **time-invariant state-space model**.

## 4.2 How Mamba works

Mamba adds an important feature called **selectivity**.

Instead of always applying exactly the same state-update rules, Mamba uses the current input to help determine how information should enter and leave its internal state.

In the original selective SSM formulation, quantities corresponding to \(B\), \(C\), and the discretization step size \(\Delta\) depend on the input.

Conceptually:

\[
B[n]=f_B(x[n])
\]

\[
C[n]=f_C(x[n])
\]

\[
\Delta[n]=f_\Delta(x[n])
\]

These are simplified expressions showing the dependency on the input, not the complete implementation.

The state update can be represented as:

\[
h[n]=\bar A[n]h[n-1]+\bar B[n]x[n]
\]

\[
y[n]=C[n]h[n]
\]

Here, the effective state-update behaviour can vary with the current input.

### Example: Two situations in milling

Consider two different moments during a milling operation.

**Situation A: The cutting force suddenly increases.**

A tooth engages with the workpiece, producing a sharp force change.

The model can learn to respond differently to this event than to a small, routine fluctuation.

**Situation B: The cutting force becomes small.**

The tool may still be vibrating because of an earlier impact.

The model can learn to retain information about the previous motion instead of treating the current low force as proof that the tool has stopped moving.

This ability to adapt how information is processed is the intuition behind Mamba's selectivity.

However, an important qualification is necessary: **Mamba does not automatically know the physics of cutting.** It must learn useful behaviour from the training data. Whether selectivity improves milling predictions is something you must test experimentally.

The document identifies this input-dependent behaviour as Mamba's key distinction from S4. Pasted text

### An everyday analogy

Imagine two people taking notes during a meeting.

- **S4:** The person follows the same note-taking rules throughout the meeting.
- **Mamba:** The person changes how much attention they give to different moments, depending on what is being discussed.

Mamba's adaptive behaviour could be useful when the system changes between cutting, tooth disengagement, and free vibration.

---

# Part 5: What does the parameter Δ (Delta) mean?

The parameter \(\Delta\) is particularly important in Mamba.

To understand it, first imagine that a physical system evolves continuously through time, while your sensors record data at discrete intervals.

A state-space model must connect those two descriptions.

In SSMs, \(\Delta\) is associated with the discretization of the state dynamics.

In Mamba, the effective step size is input-dependent, allowing the model to change how it processes information.

The document offers this intuitive interpretation:

- A larger \(\Delta\) tends to give the current input more influence relative to the retained state.
- A smaller \(\Delta\) tends to preserve more of the existing state, depending on the learned dynamics.

These are useful intuitions, but they are not universal rules that apply identically to every state component.

### A numerical illustration

Suppose, purely for illustration, that one state component follows:

\[
h[n]=e^{-\Delta}h[n-1]+x[n]
\]

This is a simplified example, not the complete Mamba equation.

Assume that the previous state is:

\[
h[n-1]=10
\]

and the new input is:

\[
x[n]=2
\]

If \(\Delta=0.1\):

\[
h[n]=e^{-0.1}(10)+2
\]

\[
h[n]\approx 9.05+2=11.05
\]

If \(\Delta=2\):

\[
h[n]=e^{-2}(10)+2
\]

\[
h[n]\approx1.35+2=3.35
\]

In this illustrative system, the larger step size causes much more of the previous state to decay before the new input is added.

In Mamba, the step size is learned as part of the network's input-dependent processing.

### Why is this relevant to milling?

Your milling signal may contain:
- A sudden cutting-force impact.
- A period of sustained cutting.
- A short interval with reduced force.
- Residual tool vibration after the force decreases.

A selective model might learn to process these different conditions differently.

But the parameter \(\Delta\) is **not the same thing as changing the actual sampling rate of your sensor**. Your sensor might record at a fixed rate, while the model learns input-dependent state-update behaviour.

---

# Part 6: How does Mamba process a complete signal?

A Mamba network is not just one state-space equation. It contains multiple processing stages grouped into a structure called a **Mamba block**.

Your document describes the main stages of the block. Pasted text

Let's go through them one by one.

## Step 1: Input projection

Suppose your sensor records two force channels:

\[
x[n]=
\begin{bmatrix}
F_x[n]\\
F_y[n]
\end{bmatrix}
\]

This input has two features.

A Mamba model may expand it into a larger feature representation, such as 64 features.

Conceptually:

\[
2\text{ input features}
\longrightarrow
64\text{ internal features}
\]

Why?

Because two raw force values may not be sufficient to represent every pattern that the model needs to learn internally.

The projection creates a richer representation.

## Step 2: Causal convolution

Mamba applies a small causal convolution to one processing path.

A causal convolution uses the current and previous samples, not future samples.

For example, a convolution with a width of four might examine:

\[
x[n],x[n-1],x[n-2],x[n-3]
\]

It can help detect short-term patterns such as:
- A sudden increase in cutting force.
- A rapid change in force direction.
- A local fluctuation associated with a tooth impact.

This is similar to a small convolutional layer in a TCN.

## Step 3: Selective SSM

This is the central component.

It processes the sequence using an evolving internal state and input-dependent update rules.

It can combine information from the current sample with information accumulated from earlier samples.

This provides the long-range temporal modelling capability.

## Step 4: The SiLU gate

The block also contains a gating path.

A gate controls how much of a signal passes through to the next stage.

Imagine that the selective SSM produces a feature representing a possible vibration pattern.

The gate can learn whether that feature should have a strong or weak contribution to the output.

The SiLU activation is one part of this process.

## Step 5: Output projection

After processing the internal features, the model projects them back to the desired feature dimension.

For your project, the final prediction might be:

\[
64\text{ internal features}
\longrightarrow
2\text{ predicted deflections}
\]

giving:

\[
\hat y[n]=
\begin{bmatrix}
\hat d_x[n]\\
\hat d_y[n]
\end{bmatrix}
\]

The complete model therefore transforms the measured force history into a predicted deflection history.

## Step 6: Residual connection

A residual connection allows a block's input to contribute directly to its output.

In simplified form:

\[
\text{block output}
=
\text{block input}
+
\text{learned correction}
\]

This helps information flow through a deeper network and can make training easier.

Multiple Mamba blocks can be stacked to learn increasingly complex representations.

---

# Part 7: How does Mamba relate to FIR filters, convolution, and TCNs?

This is an important connection because you have already been studying these approaches.

There are two different ways to process a sequence.

## Method A: Process each sample sequentially

Imagine receiving cutting-force samples one by one.

For each new sample, you:
1. Receive the current force.
2. Update the internal state.
3. Calculate the predicted deflection.
4. Move to the next sample.

This is called **recurrent processing**.

For a fixed-size state, each update can have a predictable computational cost.

This is useful for real-time applications because the model does not need to repeatedly process the entire historical signal.

## Method B: Process a sequence in parallel

Suppose you have recorded 100,000 force samples.

During training, you would like to process many samples efficiently instead of waiting for every sample to depend on the previous calculation.

For a standard linear, time-invariant SSM, the equations can be rearranged into a convolution.

Its impulse-response coefficients take the form:

\[
K_j=C\bar A^j\bar B
\]

The model can then produce its output using a convolution of the input signal with the generated impulse response.

This is the connection between state-space models and filters.

The original S4 approach exploits this connection to enable efficient parallel sequence processing during training.

### What changes in Mamba?

In a standard S4 model, the state-update rules are fixed across time, allowing the fixed-convolution representation.

Mamba's state-update rules depend on the input. Consequently, the model generally cannot be represented as one fixed convolution kernel in the same way.

Mamba uses a technique called **selective scan** to process its state updates efficiently in parallel.

The key point is that Mamba can exploit parallelism without requiring its state-update rules to remain fixed across the entire sequence.

Its computation is designed to scale approximately linearly with sequence length under the intended implementation. Pasted text

### Comparison

| Property | FIR | TCN | S4/S4D | Mamba |
|---|---|---|---|---|
| Uses historical information | Yes | Yes | Yes | Yes |
| Has a compact recurrent state | Not in its usual FIR implementation | Not inherently | Yes | Yes |
| Learns nonlinear relationships | Not a standard linear FIR | Yes | A basic SSM layer is linear; networks can add nonlinearities | Yes |
| State-update rules adapt to current input | No | Not in the same selective-SSM sense | No in standard S4/S4D | Yes |
| Can process training sequences in parallel | Yes | Yes | Yes, using suitable implementations | Yes, using selective scan |
| Suitable for real-time inference | Yes | Yes | Yes | Yes, with a suitable implementation |

**One important detail:** A causal TCN does not automatically remember everything that happened in the past. Its effective historical range is determined by its architecture. A state-space model can carry historical information forward through its state, although that information may decay or be transformed.

---

# Part 8: Why could Mamba work well for milling?

Your document identifies several potential advantages. Let's examine them in terms of your actual engineering problem.

## 8.1 Milling is a dynamic system

A milling tool has mass, stiffness, damping, and natural vibration modes.

These physical properties determine how the tool responds to cutting forces.

A simplified vibration mode can be represented by:

\[
m\ddot q+c\dot q+kq=F(t)
\]

where:

- \(m\) is the effective modal mass.
- \(c\) is the damping coefficient.
- \(k\) is the stiffness.
- \(q\) is the modal displacement.
- \(F(t)\) is the force acting on the mode.

The system's response depends on both the applied force and its previous motion.

That is precisely why state-space modelling is relevant.

Mamba also maintains an internal state, so it provides a natural framework for learning temporal relationships.

However, the internal states of a trained Mamba model are not automatically equivalent to physical vibration modes. You would need additional analysis to establish such a correspondence.

## 8.2 The tool may continue vibrating after cutting force decreases

Suppose a cutting tooth produces a sudden impact.

The force may decrease shortly afterward, but the tool continues to oscillate.

A useful prediction model must account for this historical influence.

A model that only considers a very short input window might miss part of the response.

Mamba's internal state provides a way to retain information from earlier samples.

This could be beneficial when the tool has lightly damped vibration modes that persist for a relatively long time.

## 8.3 Milling conditions change over time

During a milling operation, the tool may move between different conditions:
- Entering the workpiece.
- Cutting continuously.
- Experiencing a sudden force change.
- Leaving the workpiece.
- Vibrating with reduced cutting force.

A fixed linear system may not describe every condition equally well.

Mamba's selectivity could help it learn different responses depending on the incoming signal.

For example, it might learn that a sharp force change requires a different state update from a small fluctuation.

But this is a hypothesis, not a guaranteed advantage. A well-designed TCN or other model might perform equally well or better.

## 8.4 Real-time deflection prediction

Suppose your long-term goal is to estimate deflection while the milling machine is operating.

A recurrent Mamba implementation can update its state for each new force sample.

Instead of processing the complete history again, it maintains the state and uses the next sample to update the prediction.

Conceptually:

```text
New force sample
       |
       v
Update Mamba state
       |
       v
Predict deflection
       |
       v
Wait for next sample
```

This is attractive for online prediction.

However, real-time suitability must be measured on your target hardware. The model must finish its computation within the available sampling interval, with sufficient margin for other machine-control tasks.

The document identifies this fixed-size state update as a potential advantage for real-time use. Pasted text

---

# Part 9: Why might Mamba not be the best model for your project?

This section is just as important as the advantages.

A technically advanced model is not necessarily the best model for every dataset.

## Problem 1: Mamba was primarily developed for language modelling

Mamba's selective processing was designed to help neural networks handle sequences such as text.

Language contains discrete tokens and context-dependent relationships.

Your milling data contains continuous physical signals, including force and deflection.

These are different types of data.

Mamba can be applied to physical signals, but its effectiveness needs to be demonstrated experimentally. The document specifically notes that simpler, time-invariant SSMs may be strong alternatives for smooth physical signals. Pasted text

## Problem 2: Your dataset may be small

Suppose you have only a few milling experiments.

You might be tempted to train a large Mamba network because it is a modern architecture.

But a large model can learn the training recordings very well while performing poorly on new experiments. This is called **overfitting**.

For a small dataset, a simpler model might be more reliable.

That is why you should compare Mamba against simpler baselines rather than assuming it will outperform them.

## Problem 3: Mamba has implementation requirements

The document discusses the official Mamba implementation, which uses custom operations for efficient selective scanning.

Its fast implementation is associated with Linux, PyTorch, and an NVIDIA GPU with compatible CUDA support.

Without the optimized operations, performance can be significantly worse, and compatibility may depend on the specific version of the software and hardware.

Before planning experiments, check the installation requirements for the exact Mamba version you intend to use.

## Problem 4: Training may be sensitive to numerical settings

State-space models can be sensitive to initialization and numerical precision.

For example, poorly chosen state dynamics may cause training instability or make it difficult to learn useful temporal behaviour.

The document recommends maintaining important state-space parameters in 32-bit precision when numerical instability occurs.

For your initial experiments, a conservative implementation with standard floating-point precision is a reasonable starting point.

## Problem 5: The model might learn correlations rather than physics

Imagine that every training recording uses nearly the same cutting speed.

Mamba might learn a relationship that works well for those recordings.

But when you change the cutting speed, the tool's vibration behaviour may change too.

If the model has not seen enough variation, its predictions may become inaccurate.

This problem is not unique to Mamba. FIR, TCN, LSTM, and other learned models can also fail when tested under substantially different operating conditions.

The important question is not simply whether the model performs well on recorded samples. It is whether it generalizes to **new milling experiments and operating conditions**.

---

# Part 10: How should you compare FIR, TCN, LSTM, and Mamba?

Your document recommends keeping FIR as a baseline, using TCN as the main comparison model, and evaluating Mamba as an advanced alternative. It also mentions LSTM in the updated script. Pasted text

Here is how I would interpret that recommendation.

## Model 1: FIR — your baseline

Start with an FIR model.

For example:

\[
\hat d_x[n]=\sum_{j=0}^{K-1}b_{x,j}F_x[n-j]
\]

A multichannel version can use both \(F_x\) and \(F_y\) to predict both deflections.

The model learns how historical force samples relate to the current deflection.

**Why start here?**

Because it establishes a reference point.

If a complex neural network cannot outperform a simple FIR model on held-out experiments, the additional complexity may not be justified.

## Model 2: TCN — your main neural-network comparison

A TCN can learn nonlinear relationships and temporal patterns.

It is a strong candidate because it is designed for sequential data and supports parallel training.

For milling data, it may learn:
- Short force impulses.
- Repeated tooth-impact patterns.
- Longer vibration patterns, depending on its receptive field.
- Nonlinear relationships between inputs and outputs.

A carefully configured TCN is often easier to establish as a baseline than a custom state-space architecture.

## Model 3: LSTM — a recurrent baseline

An LSTM maintains an internal state and uses gates to control information flow.

Like Mamba, it processes sequences recurrently.

However, its recurrent mechanism is different.

LSTM can be useful for learning temporal relationships, but training long sequences may be less parallelizable than training a TCN.

If your script already supports LSTM, it can provide another useful comparison.

## Model 4: Mamba — the advanced comparison

Mamba combines state-space dynamics with input-dependent selective processing.

Its potential advantages include:
- Maintaining information across long sequences.
- Adapting state updates to changing input conditions.
- Efficient recurrent inference.
- Learning temporal patterns beyond a fixed linear filter.

But it also introduces more implementation complexity.

### What should you measure?

Use the same data splits and evaluation procedures for every model.

| Metric | What it tells you |
|---|---|
| MAE | Average absolute prediction error |
| RMSE | Prediction error, with larger errors penalized more heavily |
| \(R^2\) | How well predictions explain the variation in the target |
| Frequency-response comparison | Whether the predicted vibration has realistic frequency content |
| Phase comparison | Whether the timing of predicted oscillations matches the measured response |
| Inference latency | Whether the model can predict quickly enough for real-time operation |

For example, Mamba might achieve a lower RMSE than TCN on a new cutting condition. That would be evidence that it is useful for your task.

But if Mamba only improves the training score while performing worse on held-out experiments, it is not the better model.

---

# Part 11: How to prepare your milling dataset

Before training any model, make sure the data is organized correctly.

Suppose your dataset contains the following signals:

| Time | \(F_x\) | \(F_y\) | \(d_x\) | \(d_y\) |
|---|---:|---:|---:|---:|
| 0.000 s | 2.1 | 1.0 | 0.002 | 0.001 |
| 0.001 s | 3.0 | 1.4 | 0.003 | 0.001 |
| 0.002 s | 7.5 | 2.8 | 0.007 | 0.003 |
| 0.003 s | 12.2 | 4.1 | 0.012 | 0.004 |
| 0.004 s | 8.4 | 3.2 | 0.014 | 0.006 |

*These are illustrative numbers, not measurements from your actual dataset.*

The input data is:

\[
X=
\begin{bmatrix}
F_x & F_y
\end{bmatrix}
\]

The target data is:

\[
Y=
\begin{bmatrix}
d_x & d_y
\end{bmatrix}
\]

Your model learns:

\[
\boxed{\hat Y=f_\theta(X)}
\]

where \(\theta\) represents the model's learned parameters.

## Important preparation steps

### 1. Synchronize the signals

Force and deflection measurements must correspond to the correct times.

If the force sensor and displacement sensor have different delays, the model may learn an incorrect relationship.

### 2. Check the sampling frequency

Determine the sampling rate of your measurements.

The sampling rate must be sufficient to capture the vibration frequencies that matter for your application.

### 3. Normalize the data

Normalize the input and target channels when appropriate.

Calculate normalization statistics using the training data only. Applying statistics from the test data can introduce information leakage.

### 4. Split by experiment

Avoid randomly distributing neighbouring samples from the same recording across training and test sets if your goal is to predict performance on unseen milling experiments.

Instead, reserve entire experiments or operating conditions for testing.

### 5. Define the prediction task

Decide whether you want to predict:
- Deflection at the current time using force measurements available up to that time.
- Deflection a fixed time into the future.
- The complete deflection sequence for offline analysis.

These are different tasks and require different input-target alignment.

For real-time prediction, make sure the model does not use future force samples that would not yet be available when a prediction is required.

---

# Part 12: How would you implement Mamba in your existing script?

Your document says that the updated `milling_deflection_model.py` includes FIR, LSTM, TCN, and Mamba options. It describes a Mamba configuration with 64 internal features and four Mamba blocks, along with input and output projections. Pasted text

Conceptually, the data would pass through the model like this:

```text
Milling force data
       |
       v
Fx, Fy
       |
       v
Input projection
2 channels -> 64 features
       |
       v
Mamba block 1
       |
       v
Mamba block 2
       |
       v
Mamba block 3
       |
       v
Mamba block 4
       |
       v
Output projection
64 features -> 2 channels
       |
       v
Predicted deflection
dx, dy
```

The numbers above describe the configuration in your document, not a claim that this is the optimal architecture.

The model input typically has the shape:

\[
(\text{batch size},\text{sequence length},\text{number of features})
\]

For example:

\[
(32,1000,2)
\]

means:
- 32 sequences in a batch.
- 1,000 time samples per sequence.
- 2 input features per sample.

The corresponding output could have the shape:

\[
(32,1000,2)
\]

where the final dimension contains the predicted X and Y deflections.

### One important caution

The document reports that the script's syntax was checked, but the model could not be executed in that environment because PyTorch and a GPU were unavailable.

Therefore, the description should not be interpreted as proof that the script has been successfully trained or validated.

Before relying on the implementation, you should verify that:
- The required Mamba package installs correctly.
- The model can perform a forward pass.
- Input and output dimensions match the dataset.
- Training loss decreases.
- Predictions have the correct units and alignment.
- Evaluation is performed on held-out experiments.

---

# Part 13: A practical experiment plan for your project

I recommend the following sequence.

### Experiment 1: FIR

Train a simple FIR model and measure its performance.

This gives you a baseline.

### Experiment 2: TCN

Train a TCN using the same training and test experiments.

Compare its performance with FIR.

### Experiment 3: LSTM

If your existing code supports LSTM, train it with the same data splits and evaluation metrics.

### Experiment 4: Mamba

Train Mamba using the same data and evaluation protocol.

Do not change the test set to make one model look better.

### Experiment 5: Test on a new cutting condition

This is particularly important.

For example, train on some cutting speeds or feed rates and evaluate on an experiment using a different condition.

The exact split should depend on your available data and the conditions you want the model to generalize to.

### Experiment 6: Compare predicted and measured vibration

Plot the measured deflection and predicted deflection against time.

Look for:
- Correct timing of the peaks.
- Correct vibration amplitude.
- Correct decay after cutting forces decrease.
- Correct response to sudden force changes.

Also compare frequency spectra to determine whether the predicted vibration contains the relevant frequency components.

If Mamba performs better than the alternatives on unseen experiments, that is meaningful evidence in its favour.

If it does not, the simpler model may be the more practical choice.

---

# Part 14: What is the most important difference between S4D and Mamba for your research?

Let's connect this directly to your previous discussion.

You were considering using S4D to model tool deflection based on modal vibration behaviour.

S4D and Mamba are related, but they make different assumptions.

| Question | S4D | Mamba |
|---|---|---|
| Does it use state-space dynamics? | Yes | Yes |
| Are the basic state-update rules fixed across time? | Yes, in the standard time-invariant formulation | No; its selective dynamics depend on the input |
| Can it represent long-lasting vibration? | Yes, through learned state dynamics | Yes, through learned state dynamics |
| Can its basic dynamics be initialized using physical modal information? | A natural research direction | Possible in principle, but requires a more careful design |
| Does it adapt its state updates to current input conditions? | Not in the standard formulation | Yes |
| Is its usefulness for milling established automatically? | No | No |

## Why this matters

Suppose you have conducted modal testing and identified:
- Natural frequencies.
- Damping ratios.
- Mode shapes.

You could investigate whether those physical measurements help initialize the state dynamics of an S4D model.

That creates a direct connection between your engineering measurements and your learned model.

With Mamba, you could instead investigate whether input-dependent state updates improve predictions when cutting conditions change.

These are two different research questions:

**S4D research question:**

Can a structured, time-invariant state-space neural network learn accurate deflection predictions when its dynamics are informed by measured modal behaviour?

**Mamba research question:**

Can an input-selective state-space neural network improve deflection prediction when the effective system behaviour changes during milling?

You do not need to choose one approach permanently before testing them.

A fair comparison could evaluate both, alongside FIR and TCN baselines.

---

# Part 15: My recommendation for your project

Based on the approach described in your document, I would proceed in this order:

**First: FIR baseline**

Establish how well a simple linear filter predicts tool deflection.

**Second: TCN**

Determine whether nonlinear temporal modelling improves prediction accuracy.

**Third: S4D**

Investigate whether a structured state-space model captures the tool's vibration behaviour effectively, particularly if you have modal-test measurements.

**Fourth: Mamba**

Test whether input-dependent state updates improve performance, especially on experiments with changing cutting conditions.

**Fifth: Real-time validation**

Measure inference latency, memory usage, and prediction accuracy on the hardware you actually intend to use.

I would not start by making Mamba the main model simply because it is more advanced. Start with the simplest model that provides a trustworthy baseline, and then demonstrate whether each additional level of complexity offers a measurable benefit.

## Final takeaway

The easiest way to remember the difference is:

- **FIR:** Uses a fixed window of past inputs.
- **TCN:** Learns temporal patterns using causal convolutions.
- **S4D:** Maintains a state that evolves according to fixed, structured dynamics.
- **Mamba:** Maintains a state while adapting its state-update behaviour according to the current input.

For your milling project, Mamba's most interesting potential advantage is its ability to adapt how it processes information when the cutting force changes.

But whether that helps predict tool deflection more accurately than S4D or TCN is an empirical question. The answer must come from careful experiments, especially tests on milling conditions that were not used during training.