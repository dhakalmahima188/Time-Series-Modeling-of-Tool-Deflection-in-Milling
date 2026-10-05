"""
Predict tool deflection (dx, dy) from cutting force (fx, fy) in milling.

Steps
  0. Load + look at the data
  1. Pre-process  (decimate, split in time blocks, normalise, make windows)
  2. Baseline A   : static linear model      d(t) = K^-1 * F(t)
  3. Baseline B   : dynamic linear model     d(t) = sum_k h_k * F(t-k)   (FIR / ARX idea)
  4. Neural net   : small causal 1-D CNN     (non-linear + dynamic)
  5. Compare with R^2 / RMSE and plot

Run:  python force_to_deflection.py  [path_to_npz]
"""
import sys
import numpy as np
import torch
import torch.nn as nn
from scipy.signal import decimate
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.manual_seed(0)
np.random.seed(0)
PATH = sys.argv[1] if len(sys.argv) > 1 else "Kraftmod_fz0_05_Drehzahl12595_Ae1_Wz26_V1_filtered.npz"

# ----------------------------------------------------------------------------
# 0. LOAD
# ----------------------------------------------------------------------------
data = np.load(PATH)
t, fx, fy, dx, dy = (data[k] for k in ["t", "fx", "fy", "dx", "dy"])
fs = 1.0 / (t[1] - t[0])                      # sampling frequency (~100 kHz)
print(f"{len(t)} samples, fs = {fs:.0f} Hz, duration = {t[-1]:.2f} s")

# ----------------------------------------------------------------------------
# 1. PRE-PROCESSING
# ----------------------------------------------------------------------------
# 1a. Decimate (low-pass + keep every 5th sample): 100 kHz -> 20 kHz.
#     Why? 500k samples is slow to train on. The interesting dynamics
#     (tooth frequency ~420 Hz, its harmonics, tool mode ~2.9 kHz) are far
#     below the new Nyquist limit of 10 kHz, so nothing important is lost.
Q = 5
F = np.stack([decimate(fx, Q, zero_phase=True), decimate(fy, Q, zero_phase=True)], 1)  # (N,2)
D = np.stack([decimate(dx, Q, zero_phase=True), decimate(dy, Q, zero_phase=True)], 1)  # (N,2)
N = len(F)
print(f"after decimation: {N} samples at {fs / Q:.0f} Hz")

# 1b. Train / val / test split in contiguous TIME BLOCKS.
#     Never shuffle individual samples: neighbouring samples are almost
#     identical, so a random split would leak test info into training.
#     Blocks of 5000 samples (0.25 s); every 5th block -> val, next -> test.
BLOCK = 5000
n_blocks = N // BLOCK
role = np.array(["train"] * n_blocks, dtype=object)
role[3::5] = "val"
role[4::5] = "test"

# 1c. Normalise with TRAIN statistics only (zero mean, unit std).
train_idx = np.concatenate([np.arange(i * BLOCK, (i + 1) * BLOCK) for i in range(n_blocks) if role[i] == "train"])
f_mu, f_sd = F[train_idx].mean(0), F[train_idx].std(0)
d_mu, d_sd = D[train_idx].mean(0), D[train_idx].std(0)
Fn = (F - f_mu) / f_sd
Dn = (D - d_mu) / d_sd

# 1d. Windows: the deflection at time t depends on the force over the last
#     L samples (the structure has memory: inertia + damping).
#     L=64 samples at 20 kHz = 3.2 ms  (~0.7 spindle revolutions).
L = 64


def make_windows(split):
    X, Y = [], []
    for i in range(n_blocks):
        if role[i] != split:
            continue
        a, b = i * BLOCK, (i + 1) * BLOCK              # windows never cross block edges
        for s in range(a + L - 1, b):
            X.append(Fn[s - L + 1: s + 1].T)           # (2, L)  force history
            Y.append(Dn[s])                            # (2,)    deflection NOW
    return torch.tensor(np.array(X), dtype=torch.float32), torch.tensor(np.array(Y), dtype=torch.float32)


Xtr, Ytr = make_windows("train")
Xva, Yva = make_windows("val")
Xte, Yte = make_windows("test")
print("windows  train/val/test:", len(Xtr), len(Xva), len(Xte))


def metrics(y_true, y_pred):
    """R^2 and RMSE in ORIGINAL units (micrometre-ish), per channel."""
    y_true = y_true.numpy() * d_sd + d_mu
    y_pred = y_pred.numpy() * d_sd + d_mu
    r2 = 1 - ((y_true - y_pred) ** 2).sum(0) / ((y_true - y_true.mean(0)) ** 2).sum(0)
    rmse = np.sqrt(((y_true - y_pred) ** 2).mean(0))
    return r2, rmse


results = {}

# ----------------------------------------------------------------------------
# 2. BASELINE A - static linear model  d = C @ F + b      (a 2x2 compliance matrix)
#    Physics: for slow loading, K d = F  ->  d = K^-1 F.  No memory at all.
# ----------------------------------------------------------------------------
def train_model(model, Xtr, Ytr, Xva, Yva, epochs, lr=1e-3, bs=512, name=""):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best, best_state = 1e9, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))                # shuffling windows is fine INSIDE train
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), Ytr[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(Xva), Yva).item()
        if vl < best:                                  # keep the best model on validation data
            best, best_state = vl, {k: v.clone() for k, v in model.state_dict().items()}
        if ep % 5 == 0 or ep == epochs - 1:
            print(f"  [{name}] epoch {ep:3d}  val MSE {vl:.4f}")
    model.load_state_dict(best_state)
    return model


class StaticLinear(nn.Module):
    def forward(self, x):                              # x: (B,2,L) -> only use the newest sample
        return self.lin(x[:, :, -1])

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(2, 2)


print("\n== A: static linear ==")
mA = train_model(StaticLinear(), Xtr, Ytr, Xva, Yva, epochs=30, lr=1e-2, name="static")
with torch.no_grad():
    results["A static linear"] = (metrics(Yte, mA(Xte)), mA(Xte))

# ----------------------------------------------------------------------------
# 3. BASELINE B - dynamic linear model (FIR filter, learned as a Linear layer)
#    d(t) = sum_{k=0}^{L-1} H_k F(t-k)   ==  convolution of force with the
#    system's impulse response. This is exactly what a linear mass-spring-damper
#    does, so it is the "physics-faithful" linear model.
# ----------------------------------------------------------------------------
class DynamicLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(2 * L, 2)

    def forward(self, x):
        return self.lin(x.flatten(1))


print("\n== B: dynamic linear (FIR) ==")
mB = train_model(DynamicLinear(), Xtr, Ytr, Xva, Yva, epochs=40, lr=3e-3, name="FIR")
with torch.no_grad():
    results["B dynamic linear"] = (metrics(Yte, mB(Xte)), mB(Xte))

# ----------------------------------------------------------------------------
# 4. NEURAL NET - small 1-D CNN over the force history
#    Conv layers learn local filters (like the FIR above, but several, with
#    non-linear activations in between) -> can capture mild non-linearity.
# ----------------------------------------------------------------------------
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=5, padding=2), nn.GELU(),
            nn.Conv1d(16, 32, kernel_size=5, padding=2, stride=2), nn.GELU(),   # L -> L/2
            nn.Conv1d(32, 32, kernel_size=5, padding=2, stride=2), nn.GELU(),   # L/2 -> L/4
            nn.Flatten(),
            nn.Linear(32 * (L // 4), 64), nn.GELU(),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.net(x)


print("\n== C: CNN ==")
mC = train_model(CNN(), Xtr, Ytr, Xva, Yva, epochs=25, lr=2e-3, name="CNN")
with torch.no_grad():
    results["C CNN"] = (metrics(Yte, mC(Xte)), mC(Xte))

# ----------------------------------------------------------------------------
# 5. COMPARE
# ----------------------------------------------------------------------------
print("\n================ TEST RESULTS (unseen time blocks) ================")
print(f"{'model':20s} {'R2 dx':>8s} {'R2 dy':>8s} {'RMSE dx':>9s} {'RMSE dy':>9s}")
for name, ((r2, rmse), _) in results.items():
    print(f"{name:20s} {r2[0]:8.3f} {r2[1]:8.3f} {rmse[0]:9.3f} {rmse[1]:9.3f}")

# plot a short stretch of the test set (first 600 test windows = 30 ms)
n_plot = 600
fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
truth = Yte.numpy() * d_sd + d_mu
tt = np.arange(n_plot) / (fs / Q) * 1e3
for c, lab in enumerate(["dx", "dy"]):
    ax[c].plot(tt, truth[:n_plot, c], "k", lw=1.5, label="measured")
    for name, (_, pred) in results.items():
        ax[c].plot(tt, pred.numpy()[:n_plot, c] * d_sd[c] + d_mu[c], lw=1, label=name)
    ax[c].set_ylabel(lab)
    ax[c].legend(loc="upper right", fontsize=8)
ax[1].set_xlabel("time [ms]")
plt.tight_layout()
plt.savefig("prediction_comparison.png", dpi=130)
print("saved prediction_comparison.png")
