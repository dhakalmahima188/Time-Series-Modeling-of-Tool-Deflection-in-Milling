"""
Force -> deflection sequence regression for milling data.

Inputs : fx, fy   (cutting forces)
Outputs: dx, dy   (tool deflections)

Models (set CFG["model"]):
  "fir"  - linear MIMO FIR filter (causal conv). The physics baseline: deflection = h * F
  "lstm" - (bi)LSTM sequence-to-sequence regressor
  "tcn"  - temporal convolutional network with dilated convolutions (recommended)

Workflow:
  1. Each file is split chronologically into train / val / test blocks (with a gap
     so overlapping windows can't leak information between splits).
  2. Normalisation statistics come from the training block only.
  3. Models are trained on random windows; loss ignores the first `warmup`
     samples of each window so every scored prediction has full context.
  4. Evaluation runs on the full, continuous test segment in physical units.
"""
from pathlib import Path
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# --------------------------------------------------------------------------- config
DATA_PATHS = [
    Path("Neue Versuchsreihe/Messungen/Kraftmod_fz0,05_Drehzahl12595_Ae1_Wz26_V1_filtered.npz"),
    # add more experiments here; ideally hold out whole experiments for the final test
]
KEYS = dict(fx="fx", fy="fy", dx="dx", dy="dy")   # adjust to the key names inside the .npz

CFG = dict(
    model="tcn",          # "fir" | "lstm" | "tcn"
    causal=True,          # True: only past force is used (real-time compensation)
                          # False: past + future force (offline analysis, usually more accurate)
    window=1024,          # samples per training window
    stride=128,           # step between training windows
    val_frac=0.15,
    test_frac=0.15,
    batch_size=64,
    epochs=80,
    lr=2e-3,
    weight_decay=1e-4,
    patience=12,          # early stopping on validation loss
    # model sizes
    fir_taps=256,
    lstm_hidden=128, lstm_layers=2,
    tcn_channels=64, tcn_kernel=3, tcn_levels=7, dropout=0.1,
    seed=0,
)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------- data
def load_file(path):
    d = np.load(path)
    print(f"{path.name}: keys = {list(d.keys())}")
    X = np.stack([d[KEYS["fx"]], d[KEYS["fy"]]], axis=-1).astype(np.float32)
    Y = np.stack([d[KEYS["dx"]], d[KEYS["dy"]]], axis=-1).astype(np.float32)
    return X, Y


def chrono_split(X, Y, val_frac, test_frac, gap):
    """Train | gap | val | gap | test, in time order."""
    n = len(X)
    n_test, n_val = int(n * test_frac), int(n * val_frac)
    n_train = n - n_val - n_test - 2 * gap
    a, b = n_train, n_train + gap
    c, e = b + n_val, b + n_val + gap
    return (X[:a], Y[:a]), (X[b:c], Y[b:c]), (X[e:], Y[e:])


class Scaler:
    def fit(self, arrays):
        cat = np.concatenate(arrays, axis=0)
        self.mean, self.std = cat.mean(0), cat.std(0) + 1e-8
        return self

    def transform(self, a):
        return (a - self.mean) / self.std

    def inverse(self, a):
        return a * self.std + self.mean


class WindowDataset(Dataset):
    """Fixed-length windows taken from a list of continuous segments (never crossing segments)."""

    def __init__(self, segments, window, stride):
        self.segments, self.window = segments, window
        self.index = [(i, s) for i, (X, _) in enumerate(segments)
                      for s in range(0, len(X) - window + 1, stride)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i, s = self.index[k]
        X, Y = self.segments[i]
        return torch.from_numpy(X[s:s + self.window]), torch.from_numpy(Y[s:s + self.window])


# --------------------------------------------------------------------------- models
class Conv1dSame(nn.Module):
    """Conv1d that keeps sequence length; causal (left pad) or centred (both sides)."""

    def __init__(self, cin, cout, k, dilation=1, causal=True):
        super().__init__()
        self.conv = nn.Conv1d(cin, cout, k, dilation=dilation)
        p = (k - 1) * dilation
        self.pad = (p, 0) if causal else (p // 2, p - p // 2)

    def forward(self, x):                       # x: (B, C, T)
        return self.conv(F.pad(x, self.pad))


class FIRModel(nn.Module):
    """Linear MIMO FIR filter: y[t] = sum_k H[k] F[t-k] + b. Interpretable as an impulse response."""

    def __init__(self, taps, causal):
        super().__init__()
        self.filt = Conv1dSame(2, 2, taps, causal=causal)
        self.receptive_field = taps

    def forward(self, x):                       # x: (B, T, 2)
        return self.filt(x.transpose(1, 2)).transpose(1, 2)


class LSTMModel(nn.Module):
    def __init__(self, hidden, layers, dropout, causal):
        super().__init__()
        self.lstm = nn.LSTM(2, hidden, layers, batch_first=True,
                            dropout=dropout, bidirectional=not causal)
        self.head = nn.Linear(hidden * (1 if causal else 2), 2)
        self.receptive_field = 256              # nominal warm-up for an RNN

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.head(h)


class ChannelNorm(nn.Module):
    """LayerNorm over channels at each time step (keeps the model causal, unlike GroupNorm over time)."""

    def __init__(self, ch):
        super().__init__()
        self.ln = nn.LayerNorm(ch)

    def forward(self, x):                       # x: (B, C, T)
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class TCNBlock(nn.Module):
    def __init__(self, ch, k, dilation, dropout, causal):
        super().__init__()
        self.c1 = Conv1dSame(ch, ch, k, dilation, causal)
        self.c2 = Conv1dSame(ch, ch, k, dilation, causal)
        self.n1, self.n2 = ChannelNorm(ch), ChannelNorm(ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.drop(F.gelu(self.n1(self.c1(x))))
        h = self.drop(F.gelu(self.n2(self.c2(h))))
        return x + h                            # residual connection


class TCNModel(nn.Module):
    def __init__(self, ch, k, levels, dropout, causal):
        super().__init__()
        self.inp = nn.Conv1d(2, ch, 1)
        self.blocks = nn.Sequential(*[TCNBlock(ch, k, 2 ** i, dropout, causal) for i in range(levels)])
        self.out = nn.Conv1d(ch, 2, 1)
        self.receptive_field = 1 + 2 * (k - 1) * (2 ** levels - 1)

    def forward(self, x):                       # x: (B, T, 2)
        h = self.blocks(self.inp(x.transpose(1, 2)))
        return self.out(h).transpose(1, 2)


def build_model(cfg):
    c = cfg["causal"]
    if cfg["model"] == "fir":
        return FIRModel(cfg["fir_taps"], c)
    if cfg["model"] == "lstm":
        return LSTMModel(cfg["lstm_hidden"], cfg["lstm_layers"], cfg["dropout"], c)
    if cfg["model"] == "tcn":
        return TCNModel(cfg["tcn_channels"], cfg["tcn_kernel"], cfg["tcn_levels"], cfg["dropout"], c)
    raise ValueError(cfg["model"])


# --------------------------------------------------------------------------- training
def run_epoch(model, loader, warmup, opt=None, sched=None):
    train = opt is not None
    model.train(train)
    total, count = 0.0, 0
    with torch.set_grad_enabled(train):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            pred = model(xb)
            loss = F.mse_loss(pred[:, warmup:], yb[:, warmup:])
            if train:
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            total += loss.item() * len(xb)
            count += len(xb)
    return total / count


@torch.no_grad()
def predict_series(model, X, chunk=16384, ctx=2048):
    """Predict a long continuous series in overlapping chunks (context on both sides)."""
    model.eval()
    out = np.zeros((len(X), 2), dtype=np.float32)
    for start in range(0, len(X), chunk):
        end = min(len(X), start + chunk)
        s, e = max(0, start - ctx), min(len(X), end + ctx)
        y = model(torch.from_numpy(X[s:e])[None].to(DEVICE))[0].cpu().numpy()
        out[start:end] = y[start - s:start - s + (end - start)]
    return out


def metrics(y_true, y_pred, names=("dx", "dy")):
    res = {}
    for i, n in enumerate(names):
        err = y_pred[:, i] - y_true[:, i]
        rmse = math.sqrt(np.mean(err ** 2))
        r2 = 1 - np.sum(err ** 2) / np.sum((y_true[:, i] - y_true[:, i].mean()) ** 2)
        nrmse = rmse / (y_true[:, i].max() - y_true[:, i].min())
        res[n] = dict(RMSE=rmse, R2=r2, NRMSE_pct=100 * nrmse)
    return res


def main(cfg=CFG):
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    model = build_model(cfg).to(DEVICE)
    warmup = min(model.receptive_field, cfg["window"] // 2)
    gap = cfg["window"]

    # chronological splits per file
    splits = [chrono_split(*load_file(p), cfg["val_frac"], cfg["test_frac"], gap) for p in DATA_PATHS]
    xs = Scaler().fit([tr[0] for tr, _, _ in splits])
    ys = Scaler().fit([tr[1] for tr, _, _ in splits])
    norm = lambda seg: (xs.transform(seg[0]).astype(np.float32), ys.transform(seg[1]).astype(np.float32))
    train_segs = [norm(tr) for tr, _, _ in splits]
    val_segs = [norm(va) for _, va, _ in splits]
    test_segs = [norm(te) for _, _, te in splits]

    train_dl = DataLoader(WindowDataset(train_segs, cfg["window"], cfg["stride"]),
                          batch_size=cfg["batch_size"], shuffle=True, drop_last=True)
    val_dl = DataLoader(WindowDataset(val_segs, cfg["window"], cfg["window"] // 2),
                        batch_size=cfg["batch_size"])

    n_params = sum(p.numel() for p in model.parameters())
    print(f"model={cfg['model']} causal={cfg['causal']} params={n_params:,} "
          f"receptive_field={model.receptive_field} warmup={warmup}")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"],
                                                total_steps=cfg["epochs"] * len(train_dl))
    best, best_state, bad = float("inf"), None, 0
    for ep in range(cfg["epochs"]):
        tr = run_epoch(model, train_dl, warmup, opt, sched)
        va = run_epoch(model, val_dl, warmup)
        print(f"epoch {ep:3d}  train {tr:.4f}  val {va:.4f}")
        if va < best:
            best, bad = va, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                print("early stopping")
                break
    model.load_state_dict(best_state)
    torch.save({"model": best_state, "cfg": cfg, "x_scaler": (xs.mean, xs.std),
                "y_scaler": (ys.mean, ys.std)}, f"deflection_{cfg['model']}.pt")

    # evaluate on each continuous test segment, in physical units
    for p, (Xt, Yt) in zip(DATA_PATHS, test_segs):
        pred = ys.inverse(predict_series(model, Xt))
        true = ys.inverse(Yt)
        pred, true = pred[warmup:], true[warmup:]
        print(f"\nTEST {p.name}")
        for n, m in metrics(true, pred).items():
            print(f"  {n}: RMSE={m['RMSE']:.4f}  R2={m['R2']:.4f}  NRMSE={m['NRMSE_pct']:.2f}%")
        plot_result(true, pred, f"test_{cfg['model']}_{p.stem}.png")


def plot_result(true, pred, fname, n=3000):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for i, (ax, name) in enumerate(zip(axes, ["dx", "dy"])):
        ax.plot(true[:n, i], label="measured", lw=1)
        ax.plot(pred[:n, i], label="predicted", lw=1, alpha=0.8)
        ax.set_ylabel(name)
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("sample")
    fig.tight_layout()
    fig.savefig(fname, dpi=130)
    plt.close(fig)
    print(f"  saved plot -> {fname}")


if __name__ == "__main__":
    # Recommended order: establish the linear baseline first, then the TCN.
    for m in ["fir", "tcn"]:
        main({**CFG, "model": m})
