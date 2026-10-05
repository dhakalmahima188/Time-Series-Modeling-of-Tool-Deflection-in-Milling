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
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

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
    """Returns the best model AND the loss history (for the training-curve plot)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best, best_state = 1e9, None
    history = {"train": [], "val": []}
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))                # shuffling windows is fine INSIDE train
        batch_losses = []
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), Ytr[idx])
            loss.backward()
            opt.step()
            batch_losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(Xva), Yva).item()
        history["train"].append(float(np.mean(batch_losses)))
        history["val"].append(vl)
        if vl < best:                                  # keep the best model on validation data
            best, best_state = vl, {k: v.clone() for k, v in model.state_dict().items()}
        if ep % 5 == 0 or ep == epochs - 1:
            print(f"  [{name}] epoch {ep:3d}  train {history['train'][-1]:.4f}  val {vl:.4f}")
    model.load_state_dict(best_state)
    return model, history


class StaticLinear(nn.Module):
    def forward(self, x):                              # x: (B,2,L) -> only use the newest sample
        return self.lin(x[:, :, -1])

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(2, 2)


print("\n== A: static linear ==")
mA, hA = train_model(StaticLinear(), Xtr, Ytr, Xva, Yva, epochs=30, lr=1e-2, name="static")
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
mB, hB = train_model(DynamicLinear(), Xtr, Ytr, Xva, Yva, epochs=40, lr=3e-3, name="FIR")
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
mC, hC = train_model(CNN(), Xtr, Ytr, Xva, Yva, epochs=25, lr=2e-3, name="CNN")
with torch.no_grad():
    results["C CNN"] = (metrics(Yte, mC(Xte)), mC(Xte))

# ----------------------------------------------------------------------------
# 5. COMPARE
# ----------------------------------------------------------------------------
print("\n================ TEST RESULTS (unseen time blocks) ================")
print(f"{'model':20s} {'R2 dx':>8s} {'R2 dy':>8s} {'RMSE dx':>9s} {'RMSE dy':>9s}")
for name, ((r2, rmse), _) in results.items():
    print(f"{name:20s} {r2[0]:8.3f} {r2[1]:8.3f} {rmse[0]:9.3f} {rmse[1]:9.3f}")

# ============================================================================
# 6. PLOTS
# ============================================================================
models = {"A static linear": mA, "B dynamic linear": mB, "C CNN": mC}
histories = {"A static linear": hA, "B dynamic linear": hB, "C CNN": hC}
colors = {"A static linear": "tab:green", "B dynamic linear": "tab:orange", "C CNN": "tab:red"}
SPLIT_COLOR = {"train": "tab:blue", "val": "tab:orange", "test": "tab:red"}
FS_DEC = fs / Q                                          # sampling rate after decimation


def to_units(y_norm):
    """normalised -> original deflection units"""
    return y_norm * d_sd + d_mu


# --- helper: run a model over the WHOLE time series (sliding window) ----------
@torch.no_grad()
def predict_full(model):
    """Prediction for every sample s >= L-1 (the first L-1 samples have no full history -> NaN)."""
    x = torch.tensor(Fn.T, dtype=torch.float32)                  # (2, N)
    win = x.unfold(1, L, 1).permute(1, 0, 2).contiguous()        # (N-L+1, 2, L)
    out = torch.cat([model(win[i:i + 8192]) for i in range(0, len(win), 8192)]).numpy()
    full = np.full((N, 2), np.nan)
    full[L - 1:] = to_units(out)
    return full


pred_full = {name: predict_full(m) for name, m in models.items()}
time_dec = np.arange(N) / FS_DEC                                 # time axis [s]


def shade_splits(ax):
    """colour the background by train / val / test block"""
    for i in range(n_blocks):
        ax.axvspan(i * BLOCK / FS_DEC, (i + 1) * BLOCK / FS_DEC,
                   color=SPLIT_COLOR[role[i]], alpha=0.08, lw=0)


split_legend = [Patch(color=SPLIT_COLOR[k], alpha=0.3, label=f"{k} block") for k in ["train", "val", "test"]]

# ----------------------------------------------------------------------------
# FIGURE 1 - TRAINING CURVES (train vs validation loss per epoch)
# ----------------------------------------------------------------------------
fig1, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for ax, (name, h) in zip(axes, histories.items()):
    ep = np.arange(1, len(h["train"]) + 1)
    ax.plot(ep, h["train"], label="train", color="tab:blue")
    ax.plot(ep, h["val"], label="validation", color="tab:orange")
    ax.axvline(int(np.argmin(h["val"])) + 1, ls="--", c="gray", lw=0.8, label="best epoch")
    ax.set_yscale("log")
    ax.set_title(name)
    ax.set_xlabel("epoch")
    ax.grid(alpha=0.3, which="both")
axes[0].set_ylabel("MSE loss (normalised units)")
axes[0].legend()
fig1.suptitle("Training curves - a growing gap between train and val means over-fitting")
fig1.tight_layout()
fig1.savefig("fig1_training_curves.png", dpi=130)

# ----------------------------------------------------------------------------
# FIGURE 2 - GENERALISATION ERROR
#   (a) RMSE on train / val / test  -> the gap = generalisation error
#   (b) |error| over time, coloured by split, for the best model
# ----------------------------------------------------------------------------
sets = {"train": (Xtr, Ytr), "val": (Xva, Yva), "test": (Xte, Yte)}
rmse_table = {}                                                  # model -> split -> (rmse_dx, rmse_dy)
with torch.no_grad():
    for name, m in models.items():
        rmse_table[name] = {s: metrics(Y, m(X))[1] for s, (X, Y) in sets.items()}

fig2, (axa, axb) = plt.subplots(1, 2, figsize=(15, 4.5), gridspec_kw={"width_ratios": [1, 1.6]})
width = 0.25
xpos = np.arange(len(models))
for j, s in enumerate(["train", "val", "test"]):
    mean_rmse = [rmse_table[n][s].mean() for n in models]        # average of dx and dy
    bars = axa.bar(xpos + (j - 1) * width, mean_rmse, width, label=s, color=SPLIT_COLOR[s], alpha=0.8)
    axa.bar_label(bars, fmt="%.2f", fontsize=8)
axa.set_xticks(xpos)
axa.set_xticklabels(list(models), rotation=10)
axa.set_ylabel("RMSE (mean of dx, dy) [deflection units]")
axa.set_title("(a) Generalisation gap: test RMSE - train RMSE")
axa.legend()
axa.grid(axis="y", alpha=0.3)

best_name = "C CNN"
err = np.abs(pred_full[best_name] - to_units(Dn))               # (N,2)
k = 200                                                          # 10 ms moving average for readability
smooth = lambda e: np.convolve(np.nan_to_num(e), np.ones(k) / k, mode="same")
shade_splits(axb)
axb.plot(time_dec, smooth(err[:, 0]), c="k", lw=1.2, label="|error| dx (10 ms avg)")
axb.plot(time_dec, smooth(err[:, 1]), c="tab:purple", lw=1.2, label="|error| dy (10 ms avg)")
axb.set_xlabel("time [s]")
axb.set_ylabel("absolute error")
axb.set_title(f"(b) {best_name}: error over time (background = train/val/test blocks)")
axb.legend(handles=list(axb.lines) + split_legend, loc="upper right", fontsize=8)
axb.grid(alpha=0.3)
fig2.tight_layout()
fig2.savefig("fig2_generalisation_error.png", dpi=130)

# ----------------------------------------------------------------------------
# FIGURE 3 - MEASURED vs PREDICTED, FULL SIGNAL (all splits, shaded)
# ----------------------------------------------------------------------------
fig3, ax = plt.subplots(2, 1, figsize=(15, 7), sharex=True)
for c, lab in enumerate(["dx", "dy"]):
    shade_splits(ax[c])
    ax[c].plot(time_dec, D[:, c], "k", lw=0.6, label="measured")
    ax[c].plot(time_dec, pred_full[best_name][:, c], color=colors[best_name], lw=0.6, alpha=0.8, label=f"predicted ({best_name})")
    ax[c].set_ylabel(f"{lab} [deflection units]")
    ax[c].grid(alpha=0.3)
ax[0].legend(handles=list(ax[0].lines) + split_legend, loc="upper right", ncol=5, fontsize=8)
ax[1].set_xlabel("time [s]")
fig3.suptitle("Measured vs predicted deflection - full measurement")
fig3.tight_layout()
fig3.savefig("fig3_full_signal.png", dpi=130)

# ----------------------------------------------------------------------------
# FIGURE 4 - ZOOM (a few ms), inside a TEST block where the tool is cutting
#   Change ZOOM_MS or ZOOM_START_S to look at other places.
# ----------------------------------------------------------------------------
ZOOM_MS = 10                                                     # window length in ms (~2 spindle revolutions)
ZOOM_START_S = None                                              # None = auto-pick; or e.g. 2.3

if ZOOM_START_S is None:                                         # busiest test block (largest mean |force|)
    test_blocks = [i for i in range(n_blocks) if role[i] == "test"]
    busiest = max(test_blocks, key=lambda i: np.abs(F[i * BLOCK:(i + 1) * BLOCK]).mean())
    ZOOM_START_S = (busiest * BLOCK + BLOCK // 4) / FS_DEC
i0 = int(ZOOM_START_S * FS_DEC)
i1 = i0 + int(ZOOM_MS * 1e-3 * FS_DEC)
sl = slice(i0, i1)
tz = (time_dec[sl] - time_dec[i0]) * 1e3                         # ms from zoom start
print(f"zoom window: {ZOOM_START_S:.3f} s ... +{ZOOM_MS} ms (split = {role[min(i0 // BLOCK, n_blocks - 1)]})")

fig4, ax = plt.subplots(3, 2, figsize=(15, 9), sharex=True,
                        gridspec_kw={"height_ratios": [1.2, 1.2, 0.8]})
for c, lab in enumerate(["dx", "dy"]):
    # row 0: input force (what the model sees)
    ax[0, c].plot(tz, F[sl, c], "tab:blue")
    ax[0, c].set_ylabel(f"f{lab[1]} [N]")
    ax[0, c].set_title(f"{lab}: input force, deflection and error")
    # row 1: measured vs predicted deflection
    ax[1, c].plot(tz, D[sl, c], "k", lw=2, label="measured")
    for name, p in pred_full.items():
        ax[1, c].plot(tz, p[sl, c], color=colors[name], lw=1.1, label=name)
    ax[1, c].set_ylabel(f"{lab} [deflection units]")
    # row 2: residual of every model
    for name, p in pred_full.items():
        ax[2, c].plot(tz, p[sl, c] - D[sl, c], color=colors[name], lw=1)
    ax[2, c].axhline(0, c="k", lw=0.6)
    ax[2, c].set_ylabel("error (pred - meas)")
    ax[2, c].set_xlabel("time [ms]")
    for r in range(3):
        ax[r, c].grid(alpha=0.3)
ax[1, 0].legend(fontsize=8, loc="upper right")
fig4.tight_layout()
fig4.savefig("fig4_zoom.png", dpi=130)

# ----------------------------------------------------------------------------
# FIGURE 5 - PARITY PLOT (measured vs predicted, test set only)
#   points on the diagonal = perfect prediction
# ----------------------------------------------------------------------------
fig5, ax = plt.subplots(1, 2, figsize=(10, 4.5))
truth_te = Yte.numpy() * d_sd + d_mu
with torch.no_grad():
    pred_te = to_units(mC(Xte).numpy())
for c, lab in enumerate(["dx", "dy"]):
    ax[c].plot(truth_te[:, c], pred_te[:, c], ".", ms=1.5, alpha=0.3, color=colors[best_name])
    lim = [truth_te[:, c].min(), truth_te[:, c].max()]
    ax[c].plot(lim, lim, "k--", lw=1)
    ax[c].set_xlabel(f"measured {lab}")
    ax[c].set_ylabel(f"predicted {lab}")
    ax[c].set_title(f"{best_name} - test set  (R2 = {results[best_name][0][0][c]:.3f})")
    ax[c].set_aspect("equal", adjustable="datalim")
    ax[c].grid(alpha=0.3)
fig5.tight_layout()
fig5.savefig("fig5_parity.png", dpi=130)

print("saved fig1..fig5 as PNG")
plt.show()
