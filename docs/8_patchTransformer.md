# Understanding your `PatchCausalTransformer` for milling tool-deflection prediction

This is an interesting architecture because it combines two different ways of learning temporal information:

1. Patch Transformer: Learns long-range relationships between previously completed force-signal segments.
2. Causal convolution: Learns short-term, sample-by-sample relationships within the current segment.

The important feature is that it attempts to make predictions without using any future force measurements.

Let's understand exactly what your code is doing, step by step, using your milling application.

## 1. First, understand the overall architecture

Your input is:

\\[ X(t)=[F_x(t),F_y(t)] \\]

Your desired output is:

\\[ Y(t)=[d_x(t),d_y(t)] \\]

The architecture creates two parallel processing paths.

## PatchCausalTransformer architecture

Input cutting forces

# Fx(t), Fy(t)

Divide input into patches

P = 16 samples per patch

Path 1: Global

Patch Transformer

Patch embedding

Positional encoding

Causal self-attention

Context prediction

Long-term history

Path 2: Local

Causal convolution

Raw Fx and Fy

Left padding

Conv1D (kernel 16)

Local prediction

Short-term history

Add both predictions

\\(\hat Y=Y\_{context}+Y\_{local}\\)

# Predicted dx(t), dy(t)

The idea is that the Transformer understands the broader history of machining, while the convolutional branch responds to the latest force fluctuations.

This is particularly interesting for milling because tool deflection is influenced by both the longer history of dynamic loading and the immediate cutting force.

# 2. Understanding patching in your code

Look at:

```
self.P = patchself.embed = nn.Linear(n_in * patch, d_model)
```

Your default parameters are:

```
patch = 16n_in = 2d_model = 64
```

This means:

- Each patch contains 16 time samples.
- Each time sample contains two measurements: Fx and Fy.
- Each patch therefore contains 32 numbers.
- These 32 numbers are converted into a 64-dimensional embedding.

Let's use an example.

Suppose your force measurements are:

| Sample | Fx  | Fy  |
| ------ | --- | --- |
| 1      | 10  | 15  |
| 2      | 12  | 17  |
| 3      | 15  | 20  |
| ...    | ... | ... |
| 16     | 25  | 30  |

Your first patch is:

\\[ P_1= \begin{bmatrix} 10&15\\\ 12&17\\\ 15&20\\\ \vdots&\vdots\\\ 25&30 \end{bmatrix} \\]

Its shape is:

\\[ 16\times2 \\]

You flatten it:

\\[ P_1\in\mathbb R^{32} \\]

Then apply the linear projection:

\\[ E_1=W_pP_1+b_p \\]

Result:

\\[ E_1\in\mathbb R^{64} \\]

This is your first Transformer token.

The same process happens for every patch.

One important distinction: Your implementation uses joint multivariate patching, not independent channel-wise patching. Fx and Fy are combined into the same token.

This allows the embedding layer to learn relationships between the two force directions.

# 3. Understanding the Transformer branch

Let's examine these lines:

```
tok = self.embed(    xp.reshape(B, T, P * C)) + self.pos[:T]
```

There are two operations here.

### A. Patch embedding

As explained, each group of 16 samples becomes a 64-dimensional vector.

### B. Positional encoding

```
self.pos = nn.Parameter(    0.02 * torch.randn(max_tokens, d_model))
```

The Transformer needs to know the order of the patches.

For example:

- Token 1 represents the earliest force measurements.
- Token 2 represents the next 16 measurements.
- Token 3 represents the next 16 measurements.

The positional embedding gives each token information about its position.

Your implementation learns these positional embeddings during training rather than using fixed sinusoidal positional encoding.

## 3.1 Causal attention mask

Now consider:

```
mask = torch.triu(    torch.full(        (T, T),        float("-inf"),        device=x.device    ),    1)
```

This is a very important part of your architecture.

It prevents a patch from attending to future patches.

For example, suppose there are four patches.

The attention mask conceptually looks like this:

Causal attention mask

Rows represent the current token; columns represent the token being attended to. Green = allowed, red = blocked.

| Query | P1 | P2 | P3 | P4 |
| ----- | -- | -- | -- | -- |
| P1    | ✓  | ×  | ×  | ×  |
| P2    | ✓  | ✓  | ×  | ×  |
| P3    | ✓  | ✓  | ✓  | ×  |
| P4    | ✓  | ✓  | ✓  | ✓  |

For example:

- Patch 1 can attend only to Patch 1.
- Patch 2 can attend to Patches 1 and 2.
- Patch 3 can attend to Patches 1, 2 and 3.
- Patch 4 can attend to Patches 1, 2, 3 and 4.

This is causal self-attention.

Mathematically:

\\[ Attention(Q,K,V)= Softmax\left( \frac{QK^T}{\sqrt{d_k}}+M \right)V \\]

Where \\(M\\) is your causal mask.

Future positions receive negative infinity, so their attention probabilities become zero.

What does this mean for milling?

Suppose Patch 4 contains a sudden increase in cutting force.

The Transformer can examine previous force patterns in Patches 1, 2 and 3 to understand the historical context.

It cannot use Patch 5 or later.

This is essential for real-time prediction.

# 4. The most interesting part: Why do you shift the Transformer output?

Look at these lines:

```
h = self.encoder(tok, mask=mask)h = torch.cat(    [self.start.expand(B, 1, -1), h[:, :-1]], 1)
```

This is probably the most important design decision in your code.

You are not using the Transformer output of the current patch to predict samples inside that same patch.

Instead, you use the Transformer output of the previous patch.

Why?

Let's understand it with an example.

Suppose:

\\[ P=16 \\]

Your patches contain:

| Patch   | Sample indices |
| ------- | -------------- |
| Patch 1 | 1–16           |
| Patch 2 | 17–32          |
| Patch 3 | 33–48          |
| Patch 4 | 49–64          |

Imagine you are predicting the deflection at sample 25.

At this moment:

- Patch 1 is completely available.
- Patch 2 is only partially available (samples 17–25).
- Patch 3 is not available.

If you use the Transformer embedding of Patch 2, it may contain information from samples 26–32.

That would introduce future information.

Your code avoids this problem.

Prediction at sample 25

Patch 1

Completed

1

2

3

4

5

6

7

8

9

10

11

12

13

14

15

16

Patch 2

Partially available

17

18

19

20

21

22

23

24

25

26

27

28

29

30

31

32

Samples 17–25 are available. Samples 26–32 are future information.

Transformer context

# Patch 1 only

The completed historical patch

The local convolution branch can additionally use samples 10–25, including the currently available part of Patch 2.

The shifting operation implements exactly this idea.

Let's break it down.

Before shifting:

```
h = [h1, h2, h3, h4]
```

After shifting:

```
h = [start, h1, h2, h3]
```

Now the context used for each patch is:

| Current patch | Transformer context  |
| ------------- | -------------------- |
| Patch 1       | Learned start vector |
| Patch 2       | Output of Patch 1    |
| Patch 3       | Output of Patch 2    |
| Patch 4       | Output of Patch 3    |

Notice that the output of Patch 4 is not used for predictions inside Patch 4.

This gives you an important causal guarantee: the global context for each patch only contains completed patches.

This is more conservative than simply applying a causal attention mask. The mask prevents attention to future tokens, while the shift prevents the current, potentially incomplete patch from contributing to its own predictions.

# 5. What is the `start` parameter?

Your code:

```
self.start = nn.Parameter(    torch.zeros(1, 1, d_model))
```

This is a learnable starting context.

For the first patch, there is no previous completed patch.

Therefore, the model needs some initial context.

It uses:

\\[ h_0=\text{start} \\]

This vector is learned during training.

Think of it as the model's initial memory before it has observed any completed force patch.

As training progresses, the model learns useful values for this vector.

It is not a measurement of zero force; it is a learned representation.

# 6. What does `ctx_head` do?

Now examine:

```
self.ctx_head = nn.Linear(    d_model, n_out * patch)
```

Your parameters are:

- `d_model = 64`
- `n_out = 2`
- `patch = 16`

Therefore:

\\[ 64\rightarrow 2\times16 \\]

\\[ 64\rightarrow32 \\]

Each Transformer context vector is converted into 32 numbers.

These represent:

\\[ 16\text{ samples}\times2\text{ deflection directions} \\]

For example, the context for Patch 3 produces:

\\[ [\hat d_x(33),\ldots,\hat d_x(48), \hat d_y(33),\ldots,\hat d_y(48)] \\]

Conceptually, it predicts the deflection pattern across the next patch using historical information.

This is interesting because one historical context vector generates an entire patch of deflection predictions.

It does not mean that all 16 predicted values are identical.

The linear output layer has separate learned weights for each output position.

The following reshape operations:

```
ctx = self.ctx_head(h).reshape(    B, T, P, -1).reshape(B, Lp, -1)[:, :L]
```

convert the output back into a normal time series.

The result has shape:

\\[ ctx\in\mathbb R^{B\times L\times2} \\]

# 7. Understanding the local convolution branch

Now we reach the second path.

Your code:

```
self.local = nn.Conv1d(    n_in, n_out, patch)
```

With your default parameters:

```
n_in = 2n_out = 2patch = 16
```

This convolution has:

- 2 input channels: Fx and Fy.
- 2 output channels: predicted dx and dy.
- Kernel size: 16.

Unlike the Transformer, this branch works directly with raw force measurements.

## 7.1 Why do you need another branch?

Remember the prediction at sample 25.

The Transformer only knows the completed first patch.

But you actually have additional information available:

\\[ F_x(17),F_y(17),\ldots,F_x(25),F_y(25) \\]

These are current-patch measurements that have already arrived.

You don't want to ignore them!

The local convolution branch solves this problem.

It examines the most recent 16 force samples to extract short-term information.

For example, at sample 25, it uses:

\\[ X\_{local}(25)= \begin{bmatrix} F_x(10)&F_y(10)\\\ F_x(11)&F_y(11)\\\ \vdots&\vdots\\\ F_x(25)&F_y(25) \end{bmatrix} \\]

This is a 16-sample window.

The convolution learns a mapping:

\\[ \hat d\_{local}(25)=f\_{local}(X\_{local}(25)) \\]

It produces two values:

\\[ [\hat d_x(25),\hat d_y(25)] \\]

## 7.2 How does causal padding work?

Your code:

```
loc = self.local(    causal_pad(x.transpose(1, 2), P - 1)).transpose(1, 2)
```

First, you transpose the input.

Originally:

\\[ X\in\mathbb R^{B\times L\times2} \\]

After transposing:

\\[ X\in\mathbb R^{B\times2\times L} \\]

PyTorch Conv1D expects this channel-first format.

Now you add padding on the left side.

For a kernel size of 16, you need:

\\[ P-1=15 \\]

zeros on the left.

Causal convolution at sample 5

Illustration with a kernel size of 5 instead of 16.

0

0

0

0

x1

x2

x3

x4

x5

The output at x5 uses x1, x2, x3, x4 and x5. It cannot access x6 or later.

For every output position \\(t\\), the convolution uses:

\\[ x(t-P+1),\ldots,x(t-1),x(t) \\]

Therefore:

\\[ \boxed{\text{No future force samples are used.}} \\]

One important implementation requirement: your `causal_pad()` function must pad exclusively on the left.

It should look like:

```
def causal_pad(x, padding):    return tF.pad(x, (padding, 0))
```

Here `x` is in the shape `[B, C, L]`.

If you accidentally use symmetric padding, your causality guarantee will be broken.

# 8. How are the two branches combined?

This is the final operation:

```
return ctx + loc
```

Mathematically:

\\[ \boxed{ \hat d(t)=\hat d\_{context}(t)+\hat d\_{local}(t) } \\]

For the two deflection directions:

\\[ \hat d_x(t)= \hat d\_{x,context}(t)+ \hat d\_{x,local}(t) \\]

\\[ \hat d_y(t)= \hat d\_{y,context}(t)+ \hat d\_{y,local}(t) \\]

Let's use an illustrative numerical example.

Suppose at a particular time:

| Prediction source   | dx (mm) | dy (mm) |
| ------------------- | ------- | ------- |
| Transformer context | 0.012   | 0.018   |
| Local convolution   | 0.004   | -0.003  |
| Final prediction    | 0.016   | 0.015   |

The model combines the two contributions.

Why might this be useful?

The Transformer can learn how previous cutting-force patterns influence the current deflection.

The convolution can learn how the most recent force fluctuations contribute to the current deflection.

Together, they provide two complementary representations.

Important: The two branches are not explicitly assigned physical meanings such as static and dynamic deflection. They learn their contributions through training. The decomposition above is an architectural interpretation, not a guaranteed physical separation.

Also, `ctx + loc` is an additive fusion operation. It is not the same as a conventional residual connection \\(X+F(X)\\), because these are two separately learned prediction branches.

# 9. Why is this architecture causal?

Let's verify the information available to predict any sample \\(t\\).

Your final prediction is:

\\[ \hat d(t)= \underbrace{\hat d\_{context}(t)}\_{\text{Completed patches}} + \underbrace{\hat d\_{local}(t)}\_{\text{Recent raw samples}} \\]

For a sample belonging to patch \\(j\\):

| Component           | Information available         |
| ------------------- | ----------------------------- |
| Transformer context | Patches 1 to j-1              |
| Local convolution   | Most recent P samples up to t |
| Final prediction    | Combination of both           |

Therefore:

\\[ \boxed{\hat d(t)=f(X(1),X(2),\ldots,X(t))} \\]

This is exactly what you want for online tool-deflection estimation.

There is no dependence on:

\\[ X(t+1),X(t+2),\ldots \\]

Causal architecture

One subtlety: this guarantee assumes that preprocessing is also causal. For example, zero-phase filtering or normalization using future measurements could introduce leakage outside the neural network.

# 10. Understanding the computational advantages

Your architecture also has an interesting computational structure.

Suppose:

- Input sequence: 1024 samples.
- Patch length: 16.
- Number of patches: 64.
- Embedding dimension: 64.
- Attention heads: 4.
- Transformer layers: 3.

A standard Transformer operating on all 1024 samples would have an attention matrix of:

\\[ 1024\times1024 \\]

Your PatchTransformer operates on:

\\[ 64\times64 \\]

Therefore, the number of attention matrix elements is reduced by:

\\[ \frac{1024^2}{64^2}=256 \\]

This is a 256-fold reduction in attention-matrix size.

The Transformer still has sequential dependencies across its three encoder layers, but positions within each layer can be computed in parallel.

The local convolution branch can also process all time positions in parallel.

This makes the architecture attractive for long milling time series.

# 11. Important things I would improve or investigate in your implementation

Your architecture is logically interesting, but I would pay attention to five things before using it in your research.

| Issue                 | Recommendation                                                              |
| --------------------- | --------------------------------------------------------------------------- |
| Patch size            | Test 8, 16, 32 and 64                                                       |
| Positional embeddings | Check maximum token length                                                  |
| Causal padding        | Verify left-only padding                                                    |
| Transformer context   | Evaluate whether one completed patch provides enough historical information |
| Branch fusion         | Compare simple addition against learned fusion                              |

There are also two implementation details worth noting.

A. Unused variables

You define:

```
self.max_len = patch * max_tokensself.context = self.max_len // 2
```

But neither variable is used in `forward()`.

They can be removed unless you intend to implement context truncation later.

Also, `max_tokens` limits the number of positional embeddings available. Your input cannot produce more than `max_tokens` patches without an indexing error.

B. The first patch has no historical Transformer context

The first patch uses the learned `start` vector.

This is perfectly reasonable, but it means the global branch initially has no actual historical force information.

The local branch compensates by using the available raw measurements.

# 12. My research recommendation: Compare three architectures

I think your proposed model is worth investigating as a separate architecture in your milling research.

I would compare:

Model 1: TCN

Fx, Fy → Dilated causal convolutions → dx, dy

Learns temporal dependencies through convolutional receptive fields.

Model 2: PatchTransformer

Fx, Fy → Patching → Causal Transformer → dx, dy

Learns relationships between historical force patches.

Model 3: Your proposed hybrid

Fx, Fy

Patch Transformer

Causal Conv1D

Add both outputs

dx, dy

Interesting proposed research architecture

The third architecture is particularly interesting because it combines long-range patch-level attention with fine-grained local convolution.

I would not claim it is better than TCN or PatchTST until you have experimental results.

## 13. One experiment I particularly recommend

Investigate how patch length affects prediction accuracy.

For example:

| Patch size | Local convolution history | Transformer tokens for 1024 samples |
| ---------- | ------------------------- | ----------------------------------- |
| 8          | 8 samples                 | 128                                 |
| 16         | 16 samples                | 64                                  |
| 32         | 32 samples                | 32                                  |
| 64         | 64 samples                | 16                                  |

A smaller patch gives:

- More frequent Transformer context updates.
- More attention tokens.
- Shorter local convolution windows.

A larger patch gives:

- Fewer Transformer tokens.
- Less frequent updates to global context.
- Longer local convolution windows.

This creates an interesting trade-off between computational efficiency and temporal resolution.

One further consideration: Because the Transformer context is shifted by one patch, the global information used within a patch is always one complete patch behind. You should investigate whether that delay is acceptable for your desired real-time application.

## 14. Let me check one important thing about your research objective

1\. How do you intend to use this model?

Online: predict deflection continuously during milling

Offline: estimate deflection from recorded force data

Both online and offline

2\. Why did you choose patch size 16?

16 samples (experimental choice)

32 samples

64 samples

Selected based on previous research

3\. What is your approximate spindle speed?

1000 RPM

3000 RPM

6000 RPM

10000 RPM or higher

Other / Not sure

Submit answers

My main suggestion is to investigate this hybrid architecture seriously. Its most interesting research question is:

Can combining long-range temporal attention with short-range causal convolution improve the accuracy and responsiveness of milling tool-deflection prediction compared with TCN and conventional PatchTST?

That is a testable and potentially valuable research contribution.