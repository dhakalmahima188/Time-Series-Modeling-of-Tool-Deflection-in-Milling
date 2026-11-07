"""
milling_dl.py - deep learning toolkit for force -> deflection modelling in milling.

Every model in this file is a *causal sequence-to-sequence* model:

    forward(x: (B, L, n_in)) -> (B, L, n_out)

where output sample n may only depend on input samples 0..n. That one interface lets the
same training loop, evaluation, Optuna search and ablations work for:

    fir          causal linear FIR filter (your notebook's model, as a Conv1d)
    modal        differentiable modal filter: sum of damped sinusoids (physics layer)
    mlp          MLP on a sliding window (nonlinear FIR / truncated Volterra)
    tcn          temporal convolutional network (dilated causal residual convs)
    gru, lstm    recurrent networks
    transformer  causal Transformer on patches (PatchTST-style tokens, strictly causal)
    ssm          deep diagonal state-space model (S4D-style, FFT convolution)
    hybrid       linear path (fir or modal) + neural residual (tcn / gru / ssm)

Data flow:  load_run -> prepare -> (train_model | fit_fir_lstsq) -> evaluate_block -> metrics.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field, asdict, replace
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as tF
from scipy import signal
from torch import nn

DEFAULT_DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else (
        "mps"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        else "cpu"
    )
)


# =============================================================================================
# 1. Data
# =============================================================================================
def load_run(path: str | Path) -> dict:
    """Load one measurement run saved as .npz with keys t, fx, fy, dx, dy."""
    data = np.load(path)
    t = np.asarray(data["t"], dtype=float)
    F = np.column_stack([data["fx"], data["fy"]]).astype(np.float64)
    D = np.column_stack([data["dx"], data["dy"]]).astype(np.float64)
    fs = 1.0 / float(np.median(np.diff(t)))
    return {"t": t, "F": F, "D": D, "fs": fs, "name": Path(path).stem}


def make_synthetic_run(
    seconds: float = 1.0,
    fs: float = 100_000.0,
    rpm: float = 12_595.0,
    teeth: int = 2,
    modes_hz=(3_400.0, 5_200.0),
    zetas=(0.02, 0.03),
    nonlinearity: float = 0.03,
    noise: float = 0.05,
    seed: int = 0,
) -> dict:
    """Synthetic run with the same structure as the real data, for testing the pipeline.

    Force = periodic tooth pulses (x and y components); deflection = force convolved with a
    2x2 modal impulse response + a weak cubic nonlinearity + sensor noise.
    """
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    t = np.arange(n) / fs
    tooth_period = 60.0 / rpm / teeth
    phase = (t % tooth_period) / tooth_period
    pulse = np.where(phase < 0.3, np.sin(np.pi * phase / 0.3) ** 2, 0.0)
    env = np.clip((t - 0.1 * seconds) / 0.02, 0, 1) * np.clip(
        (0.9 * seconds - t) / 0.02, 0, 1
    )
    fx = 100 * pulse * env * (1 + 0.05 * rng.standard_normal(n))
    fy = -70 * np.roll(pulse, int(0.05 * tooth_period * fs)) * env
    F = np.column_stack([fx, fy])
    k = np.arange(int(0.02 * fs)) / fs
    h = np.zeros((2, 2, k.size))
    res = np.array(
        [[[1.0, 0.4], [0.3, 0.2]], [[0.25, 0.3], [1.2, 0.5]]]
    )  # (out, in, mode)
    for m, (fm, z) in enumerate(zip(modes_hz, zetas)):
        w = 2 * np.pi * fm
        h += (
            res[:, :, m : m + 1]
            * (np.exp(-z * w * k) * np.sin(w * np.sqrt(1 - z**2) * k))[None, None]
        )
    h *= 0.02
    D = np.zeros_like(F)
    for o in range(2):
        for i in range(2):
            D[:, o] += signal.fftconvolve(F[:, i], h[o, i])[:n]
    D = (
        D
        + nonlinearity * D**3 / (np.std(D) ** 2)
        + noise * np.std(D) * rng.standard_normal(D.shape)
    )
    return {"t": t, "F": F, "D": D, "fs": fs, "name": "synthetic"}


@dataclass
class Scaler:
    mean: np.ndarray
    std: np.ndarray

    def fwd(self, x):
        return (x - self.mean) / self.std

    def inv(self, x):
        return x * self.std + self.mean


@dataclass
class DataConfig:
    threshold_frac: float = 0.10  # cut = |F| above this fraction of max |F|
    margin_ms: float = 5.0  # air-cut margin kept on both sides of the cut
    decimate: int = 1  # 1 = keep 100 kHz; 2-4 speeds up RNN/SSM training a lot
    fractions: tuple = (0.7, 0.1, 0.2)  # train / val / test, chronological
    purge_ms: float = 3.0  # samples not scored at the start of val and test blocks
    delay_samples: int = 0  # >0 shifts deflection earlier by this many samples


@dataclass
class Prepared:
    """Standardised arrays and block boundaries (indices into F/D)."""

    F: np.ndarray  # (N, 2) standardised force
    D: np.ndarray  # (N, 2) standardised deflection
    fs: float
    t: np.ndarray
    blocks: dict  # name -> (start, end) scoring ranges
    fscale: Scaler
    dscale: Scaler
    cfg: DataConfig
    name: str = ""

    def ms(self, ms: float) -> int:
        return max(1, int(round(ms * 1e-3 * self.fs)))


def find_cut(F: np.ndarray, threshold_frac: float) -> tuple[int, int]:
    mag = np.hypot(F[:, 0], F[:, 1])
    above = np.flatnonzero(mag > threshold_frac * mag.max())
    return int(above[0]), int(above[-1]) + 1


def prepare(run: dict, cfg: DataConfig = DataConfig()) -> Prepared:
    F, D, t, fs = run["F"].copy(), run["D"].copy(), run["t"].copy(), run["fs"]
    if cfg.delay_samples:
        D = np.roll(D, -cfg.delay_samples, axis=0)
    if cfg.decimate > 1:
        q = cfg.decimate
        F = signal.decimate(F, q, ftype="fir", zero_phase=True, axis=0)
        D = signal.decimate(D, q, ftype="fir", zero_phase=True, axis=0)
        t = t[::q][: len(F)]
        fs = fs / q
    c0, c1 = find_cut(F, cfg.threshold_frac)
    margin = int(cfg.margin_ms * 1e-3 * fs)
    c0, c1 = max(0, c0 - margin), min(len(F), c1 + margin)
    n = c1 - c0
    a = c0 + int(cfg.fractions[0] * n)
    b = a + int(cfg.fractions[1] * n)
    purge = int(cfg.purge_ms * 1e-3 * fs)
    blocks = {"train": (c0, a), "val": (a + purge, b), "test": (b + purge, c1)}
    tr = slice(*blocks["train"])
    fscale = Scaler(F[tr].mean(0), F[tr].std(0))
    dscale = Scaler(D[tr].mean(0), D[tr].std(0))
    return Prepared(
        F=fscale.fwd(F).astype(np.float32),
        D=dscale.fwd(D).astype(np.float32),
        fs=fs,
        t=t,
        blocks=blocks,
        fscale=fscale,
        dscale=dscale,
        cfg=cfg,
        name=run.get("name", ""),
    )


def blocked_folds(prep: Prepared, k: int = 5, purge_ms: float = 3.0):
    """Blocked k-fold CV over the whole cut: yields (train_ranges, val_range) with purge gaps."""
    c0, c1 = prep.blocks["train"][0], prep.blocks["test"][1]
    edges = np.linspace(c0, c1, k + 1).astype(int)
    purge = prep.ms(purge_ms)
    for i in range(k):
        val = (edges[i] + purge, edges[i + 1] - purge)
        train = [(edges[j], edges[j + 1]) for j in range(k) if j != i]
        yield train, val


# =============================================================================================
# 2. Closed-form linear baselines (fast; also used to initialise the hybrid model)
# =============================================================================================
def _xcorr(a: np.ndarray, b: np.ndarray, maxlag: int) -> np.ndarray:
    """c[tau] = sum_m a[m] b[m + tau] for tau = -(maxlag-1) .. (maxlag-1), via FFT."""
    nfft = 1 << int(np.ceil(np.log2(len(a) + maxlag)))
    c = np.fft.irfft(np.conj(np.fft.rfft(a, nfft)) * np.fft.rfft(b, nfft), nfft)
    return np.concatenate([c[-(maxlag - 1) :], c[:maxlag]]) if maxlag > 1 else c[:1]


def fit_fir_lstsq(
    F: np.ndarray, D: np.ndarray, W: int, ridge: float = 1e-3, lag_decay: float = 0.0
) -> np.ndarray:
    """Least-squares MIMO FIR with W taps, solved from correlations (block-Toeplitz normal equations).

    Works for W in the thousands without building the (N x 2W) window matrix.
    lag_decay > 0 adds a ridge penalty that grows with lag (cheap 'stable-spline' style prior).
    Returns h with shape (n_out, n_in, W): d_o[n] = sum_i sum_k h[o, i, k] F_i[n-k].
    """
    n_in, n_out = F.shape[1], D.shape[1]
    lags = np.arange(W)
    diff = lags[:, None] - lags[None, :]  # a - b
    G = np.zeros((n_in * W, n_in * W))
    for i in range(n_in):
        for j in range(n_in):
            c = _xcorr(F[:, i], F[:, j], W)  # index tau + W - 1
            G[i * W : (i + 1) * W, j * W : (j + 1) * W] = c[diff + W - 1]
    P = np.zeros((n_in * W, n_out))
    for i in range(n_in):
        for o in range(n_out):
            c = _xcorr(F[:, i], D[:, o], W)
            P[i * W : (i + 1) * W, o] = c[W - 1 + lags]  # tau = a >= 0
    scale = np.trace(G) / G.shape[0]
    pen = ridge * scale * (1.0 + lag_decay * np.tile(lags, n_in) / W) ** 2
    w = np.linalg.solve(G + np.diag(pen), P)  # (n_in*W, n_out)
    return w.T.reshape(n_out, n_in, W)


def fir_predict(F: np.ndarray, h: np.ndarray) -> np.ndarray:
    n = len(F)
    out = np.zeros((n, h.shape[0]), dtype=np.float64)
    for o in range(h.shape[0]):
        for i in range(h.shape[1]):
            out[:, o] += signal.fftconvolve(F[:, i], h[o, i])[:n]
    return out


def fir_window_sweep(
    prep: Prepared, windows_ms: Sequence[float], ridge: float = 1e-3
) -> list[dict]:
    """Validation error of the least-squares FIR as a function of window length."""
    tr, va = prep.blocks["train"], prep.blocks["val"]
    rows = []
    for w_ms in windows_ms:
        W = prep.ms(w_ms)
        h = fit_fir_lstsq(prep.F[slice(*tr)], prep.D[slice(*tr)], W, ridge)
        pred = fir_predict(prep.F, h)
        rows.append(
            {"window_ms": w_ms, "W": W, **metrics(prep.D[slice(*va)], pred[slice(*va)])}
        )
    return rows


# =============================================================================================
# 3. Models (all causal seq2seq: (B, L, n_in) -> (B, L, n_out))
# =============================================================================================
def causal_pad(x: torch.Tensor, n: int) -> torch.Tensor:
    """Left-pad the time axis of a (B, C, L) tensor."""
    return tF.pad(x, (n, 0)) if n > 0 else x


def fft_causal_conv(u: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """y[..., n] = sum_{m<=n} k[..., m] u[..., n-m]. u: (B, H, L), k: (H, K) or (O, H, K) -> sum over H."""
    L = u.shape[-1]
    n = 1 << int(math.ceil(math.log2(L + k.shape[-1])))
    U = torch.fft.rfft(u, n=n)
    Kf = torch.fft.rfft(k, n=n)
    if k.dim() == 2:  # depthwise
        return torch.fft.irfft(U * Kf, n=n)[..., :L]
    Y = torch.einsum("bhf,ohf->bof", U, Kf)  # MIMO
    return torch.fft.irfft(Y, n=n)[..., :L]


class FIR(nn.Module):
    """Causal MIMO FIR = your windowed linear regression, as a convolution."""

    def __init__(self, n_in=2, n_out=2, W=300, **_):
        super().__init__()
        self.W = W
        self.conv = nn.Conv1d(n_in, n_out, W)
        self.context = W

    def init_from(self, h: np.ndarray, bias: Optional[np.ndarray] = None):
        # Conv1d computes cross-correlation, so reverse the lag axis.
        with torch.no_grad():
            self.conv.weight.copy_(
                torch.as_tensor(h[:, :, ::-1].copy(), dtype=torch.float32)
            )
            (
                self.conv.bias.zero_()
                if bias is None
                else self.conv.bias.copy_(torch.as_tensor(bias))
            )
        return self

    def impulse_response(self) -> np.ndarray:
        return self.conv.weight.detach().cpu().numpy()[:, :, ::-1]

    def forward(self, x):
        return self.conv(causal_pad(x.transpose(1, 2), self.W - 1)).transpose(1, 2)


class ModalFilter(nn.Module):
    """Physics layer: h_oi(t) = sum_m r[o,i,m] exp(-zeta_m w_m t) sin(w_m sqrt(1-zeta^2) t) + direct term.

    Modes (frequency, damping) are shared by all input/output pairs, as in a real structure;
    residues are per pair. Initialise freqs_hz from your tap-test FRF peaks if you have them.
    """

    def __init__(
        self,
        n_in=2,
        n_out=2,
        fs=100_000.0,
        n_modes=6,
        freqs_hz=None,
        zeta0=0.03,
        kernel_ms=20.0,
        f_range=(500.0, 15_000.0),
        **_,
    ):
        super().__init__()
        self.fs, self.K = fs, int(kernel_ms * 1e-3 * fs)
        if freqs_hz is None:
            freqs_hz = np.geomspace(*f_range, n_modes)
        freqs_hz = np.asarray(freqs_hz, dtype=float)
        n_modes = len(freqs_hz)
        self.log_f = nn.Parameter(
            torch.log(torch.as_tensor(freqs_hz, dtype=torch.float32))
        )
        z = torch.full((n_modes,), float(zeta0))
        self.logit_zeta = nn.Parameter(torch.log(z / (1 - z)))
        self.res = nn.Parameter(0.01 * torch.randn(n_out, n_in, n_modes))
        self.direct = nn.Parameter(torch.zeros(n_out, n_in))
        self.bias = nn.Parameter(torch.zeros(n_out))
        self.context = self.K

    def modal_params(self) -> dict:
        return {
            "f_hz": torch.exp(self.log_f).detach().cpu().numpy(),
            "zeta": torch.sigmoid(self.logit_zeta).detach().cpu().numpy(),
            "residues": self.res.detach().cpu().numpy(),
        }

    def kernel(self) -> torch.Tensor:
        t = torch.arange(self.K, device=self.res.device, dtype=torch.float32) / self.fs
        w = 2 * math.pi * torch.exp(self.log_f)[:, None]
        z = torch.sigmoid(self.logit_zeta)[:, None]
        basis = torch.exp(-z * w * t) * torch.sin(
            w * torch.sqrt(1 - z**2) * t
        )  # (M, K)
        basis = basis * (
            2 * math.pi * 1000.0 / self.fs
        )  # keeps residues O(1) for any fs
        return torch.einsum("oim,mk->oik", self.res, basis)

    def forward(self, x):
        u = x.transpose(1, 2)  # (B, n_in, L)
        y = fft_causal_conv(u, self.kernel())  # (B, n_out, L)
        y = y + torch.einsum("oi,bil->bol", self.direct, u) + self.bias[None, :, None]
        return y.transpose(1, 2)


class WindowMLP(nn.Module):
    """Sliding-window MLP (nonlinear FIR). Each output sample sees the last W input samples."""

    def __init__(self, n_in=2, n_out=2, W=300, hidden=256, layers=3, dropout=0.1, **_):
        super().__init__()
        self.W, self.context = W, W
        dims = [n_in * W] + [hidden] * layers
        mods = []
        for a, b in zip(dims[:-1], dims[1:]):
            mods += [nn.Linear(a, b), nn.GELU(), nn.Dropout(dropout)]
        self.net = nn.Sequential(*mods, nn.Linear(dims[-1], n_out))

    def forward(self, x):
        u = causal_pad(x.transpose(1, 2), self.W - 1)  # (B, C, L+W-1)
        win = u.unfold(-1, self.W, 1)  # (B, C, L, W)
        win = win.permute(0, 2, 1, 3).flatten(2)  # (B, L, C*W)
        return self.net(win)


class TemporalBlock(nn.Module):
    def __init__(self, ch, k, dilation, dropout):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.c1 = nn.Conv1d(ch, ch, k, dilation=dilation)
        self.c2 = nn.Conv1d(ch, ch, k, dilation=dilation)
        self.n1, self.n2 = nn.GroupNorm(1, ch), nn.GroupNorm(1, ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        y = self.drop(tF.gelu(self.n1(self.c1(causal_pad(x, self.pad)))))
        y = self.drop(tF.gelu(self.n2(self.c2(causal_pad(y, self.pad)))))
        return x + y


class TCN(nn.Module):
    """Dilated causal residual CNN (Bai et al. 2018). Receptive field = 1 + 2 (k-1) (2^blocks - 1)."""

    def __init__(
        self, n_in=2, n_out=2, channels=64, kernel=3, blocks=9, dropout=0.1, **_
    ):
        super().__init__()
        self.inp = nn.Conv1d(n_in, channels, 1)
        self.blocks = nn.Sequential(
            *[TemporalBlock(channels, kernel, 2**b, dropout) for b in range(blocks)]
        )
        self.out = nn.Conv1d(channels, n_out, 1)
        self.context = 1 + 2 * (kernel - 1) * (2**blocks - 1)

    def forward(self, x):
        return self.out(self.blocks(self.inp(x.transpose(1, 2)))).transpose(1, 2)


class RNN(nn.Module):
    """GRU or LSTM seq2seq. Unidirectional on purpose (causality)."""

    def __init__(
        self,
        n_in=2,
        n_out=2,
        cell="gru",
        hidden=128,
        layers=2,
        dropout=0.1,
        context=4096,
        **_,
    ):
        super().__init__()
        rnn = nn.GRU if cell == "gru" else nn.LSTM
        self.proj = nn.Linear(n_in, hidden)
        self.rnn = rnn(
            hidden,
            hidden,
            layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden, n_out)
        self.context = context  # memory used for burn-in / evaluation overlap

    def forward(self, x):
        y, _ = self.rnn(self.proj(x))
        return self.head(y)


class PatchCausalTransformer(nn.Module):
    """Causal Transformer on patches of P samples (PatchTST-style tokens, but strictly causal).

    Token j summarises patch j. The prediction for a sample inside patch j uses
      (a) the Transformer output of token j-1 (all *completed* patches: long-range context), and
      (b) a causal conv over the last P raw samples (local, within-patch information),
    so no output ever depends on a future input sample.
    """

    def __init__(
        self,
        n_in=2,
        n_out=2,
        patch=16,
        d_model=64,
        heads=4,
        layers=3,
        dropout=0.1,
        max_tokens=1024,
        **_,
    ):
        super().__init__()
        self.P = patch
        self.embed = nn.Linear(n_in * patch, d_model)
        self.pos = nn.Parameter(0.02 * torch.randn(max_tokens, d_model))
        enc = nn.TransformerEncoderLayer(
            d_model,
            heads,
            4 * d_model,
            dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.start = nn.Parameter(
            torch.zeros(1, 1, d_model)
        )  # context before the 1st patch
        self.ctx_head = nn.Linear(
            d_model, n_out * patch
        )  # one output per in-patch position
        self.local = nn.Conv1d(n_in, n_out, patch)  # causal local path
        self.max_len = patch * max_tokens  # longest sequence one forward pass may see
        self.context = self.max_len // 2

    def forward(self, x):
        B, L, C = x.shape
        P = self.P
        Lp = int(math.ceil(L / P)) * P
        xp = tF.pad(x, (0, 0, 0, Lp - L))
        T = Lp // P
        tok = self.embed(xp.reshape(B, T, P * C)) + self.pos[:T]
        mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device), 1)
        h = self.encoder(tok, mask=mask)
        h = torch.cat(
            [self.start.expand(B, 1, -1), h[:, :-1]], 1
        )  # shift: use completed patches only
        ctx = self.ctx_head(h).reshape(B, T, P, -1).reshape(B, Lp, -1)[:, :L]
        loc = self.local(causal_pad(x.transpose(1, 2), P - 1)).transpose(1, 2)
        return ctx + loc


class S4DKernel(nn.Module):
    """Diagonal state-space kernel (S4D-Lin, Gu et al. 2022). Each complex eigenvalue = a damped mode."""

    def __init__(self, H, N=64, dt_min=1e-3, dt_max=1e-1):
        super().__init__()
        log_dt = torch.rand(H) * (math.log(dt_max) - math.log(dt_min)) + math.log(
            dt_min
        )
        self.log_dt = nn.Parameter(log_dt)
        self.C = nn.Parameter(
            torch.view_as_real(torch.randn(H, N // 2, dtype=torch.cfloat) * 0.5**0.5)
        )
        self.log_A_real = nn.Parameter(torch.log(0.5 * torch.ones(H, N // 2)))
        self.A_imag = nn.Parameter(math.pi * torch.arange(N // 2).float().repeat(H, 1))

    def forward(self, L):
        dt = torch.exp(self.log_dt)
        C = torch.view_as_complex(self.C)
        A = -torch.exp(self.log_A_real) + 1j * self.A_imag
        dtA = A * dt[:, None]
        K = dtA.unsqueeze(-1) * torch.arange(L, device=A.device)
        C = C * (torch.exp(dtA) - 1.0) / A
        return 2 * torch.einsum("hn,hnl->hl", C, torch.exp(K)).real

    def eigen_hz(self, fs: float) -> tuple[np.ndarray, np.ndarray]:
        """Continuous-time frequency (Hz) and damping ratio of every learned mode."""
        dt = torch.exp(self.log_dt).detach()[:, None]
        lam = (
            (-torch.exp(self.log_A_real.detach()) + 1j * self.A_imag.detach()) * dt * fs
        )  # rad/s
        wn = lam.abs()
        return (lam.imag.abs() / (2 * math.pi)).flatten().cpu().numpy(), (
            -lam.real / wn
        ).flatten().cpu().numpy()


class S4DLayer(nn.Module):
    def __init__(self, H, N=64, dropout=0.1, **kw):
        super().__init__()
        self.kernel = S4DKernel(H, N, **kw)
        self.D = nn.Parameter(torch.randn(H))
        self.norm = nn.LayerNorm(H)
        self.out = nn.Sequential(nn.Conv1d(H, 2 * H, 1), nn.GLU(dim=1))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # x: (B, L, H)
        u = self.norm(x).transpose(1, 2)
        y = fft_causal_conv(u, self.kernel(u.shape[-1])) + u * self.D[:, None]
        y = self.drop(self.out(self.drop(tF.gelu(y))))
        return x + y.transpose(1, 2)


class DeepSSM(nn.Module):
    def __init__(
        self,
        n_in=2,
        n_out=2,
        d_model=64,
        layers=4,
        state=64,
        dropout=0.1,
        context=4096,
        **_,
    ):
        super().__init__()
        self.inp = nn.Linear(n_in, d_model)
        self.layers = nn.ModuleList(
            [S4DLayer(d_model, state, dropout) for _ in range(layers)]
        )
        self.head = nn.Linear(d_model, n_out)
        self.context = context

    def forward(self, x):
        h = self.inp(x)
        for layer in self.layers:
            h = layer(h)
        return self.head(h)


class Hybrid(nn.Module):
    """d = linear(F) + residual(F). Linear path = FIR or ModalFilter; residual = any neural model."""

    def __init__(self, linear: nn.Module, residual: nn.Module):
        super().__init__()
        self.linear, self.residual = linear, residual
        self.context = max(linear.context, residual.context)
        self.last_residual = None

    def freeze_linear(self, frozen: bool = True):
        for p in self.linear.parameters():
            p.requires_grad_(not frozen)
        return self

    def forward(self, x):
        r = self.residual(x)
        self.last_residual = r
        return self.linear(x) + r


def build_model(name: str, fs: float, n_in: int = 2, n_out: int = 2, **kw) -> nn.Module:
    """Model factory. Window-type arguments may be given in ms via `window_ms`."""
    if "window_ms" in kw:
        kw["W"] = max(1, int(round(kw.pop("window_ms") * 1e-3 * fs)))
    if name == "fir":
        return FIR(n_in, n_out, **kw)
    if name == "modal":
        return ModalFilter(n_in, n_out, fs=fs, **kw)
    if name == "mlp":
        return WindowMLP(n_in, n_out, **kw)
    if name == "tcn":
        return TCN(n_in, n_out, **kw)
    if name in ("gru", "lstm"):
        return RNN(n_in, n_out, cell=name, **kw)
    if name == "transformer":
        return PatchCausalTransformer(n_in, n_out, **kw)
    if name == "ssm":
        return DeepSSM(n_in, n_out, **kw)
    if name == "hybrid":
        lin_kw = kw.pop("linear_kw", {})
        res_name = kw.pop("residual", "tcn")
        lin = build_model(kw.pop("linear", "fir"), fs, n_in, n_out, **lin_kw)
        return Hybrid(lin, build_model(res_name, fs, n_in, n_out, **kw))
    raise ValueError(f"unknown model {name!r}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =============================================================================================
# 4. Metrics
# =============================================================================================
def metrics(y: np.ndarray, p: np.ndarray, names=("dx", "dy")) -> dict:
    """R2, RMSE, NRMSE and system-ID fit % per output channel (inputs in the same units)."""
    out = {}
    for k, nm in enumerate(names):
        e = y[:, k] - p[:, k]
        ss = np.sum((y[:, k] - y[:, k].mean()) ** 2)
        out[f"R2 {nm}"] = 1 - np.sum(e**2) / ss
        out[f"RMSE {nm}"] = float(np.sqrt(np.mean(e**2)))
        out[f"NRMSE {nm}"] = float(np.sqrt(np.mean(e**2)) / y[:, k].std())
        out[f"FIT% {nm}"] = float(100 * (1 - np.linalg.norm(e) / np.sqrt(ss)))
    return out


def phase_metrics(y, p, F, fs, on_frac=0.1, names=("dx", "dy")) -> dict:
    """RMSE split into 'engaged' (|F| > on_frac max) and 'free vibration' samples."""
    mag = np.hypot(F[:, 0], F[:, 1])
    on = mag > on_frac * mag.max()
    out = {}
    for k, nm in enumerate(names):
        e = y[:, k] - p[:, k]
        out[f"RMSE {nm} engaged"] = float(np.sqrt(np.mean(e[on] ** 2)))
        out[f"RMSE {nm} free"] = float(np.sqrt(np.mean(e[~on] ** 2)))
    return out


def peak_errors(y, p, fs, period_s, names=("dx", "dy")) -> dict:
    """Error of the per-tooth-pass peak-to-peak deflection (drives form / surface error)."""
    n = int(round(period_s * fs))
    m = (len(y) // n) * n
    out = {}
    for k, nm in enumerate(names):
        yy, pp = y[:m, k].reshape(-1, n), p[:m, k].reshape(-1, n)
        e = (pp.max(1) - pp.min(1)) - (yy.max(1) - yy.min(1))
        out[f"P2P err {nm} mean"] = float(np.mean(e))
        out[f"P2P err {nm} MAE"] = float(np.mean(np.abs(e)))
    return out


def spectra(y, p, fs, nperseg=4096):
    """Welch PSDs of measured and predicted signal + coherence between them (per channel)."""
    f, Pyy = signal.welch(y, fs, nperseg=nperseg, axis=0)
    _, Ppp = signal.welch(p, fs, nperseg=nperseg, axis=0)
    coh = np.stack(
        [
            signal.coherence(y[:, k], p[:, k], fs, nperseg=nperseg)[1]
            for k in range(y.shape[1])
        ],
        1,
    )
    return f, Pyy, Ppp, coh


def residual_tests(res: np.ndarray, F: np.ndarray, maxlag: int):
    """Residual autocorrelation and residual-input cross-correlation (normalised), lags 0..maxlag-1.
    Values outside +-1.96/sqrt(N) mean the model leaves usable information on the table.
    """
    N = len(res)
    r = (res - res.mean(0)) / res.std(0)
    u = (F - F.mean(0)) / F.std(0)
    acf = np.stack(
        [_xcorr(r[:, k], r[:, k], maxlag)[maxlag - 1 :] / N for k in range(r.shape[1])],
        1,
    )
    ccf = np.stack(
        [
            [
                _xcorr(u[:, i], r[:, k], maxlag)[maxlag - 1 :] / N
                for i in range(u.shape[1])
            ]
            for k in range(r.shape[1])
        ],
        0,
    )  # (out, in, lag): corr(u[n], r[n+lag])
    return acf, ccf, 1.96 / math.sqrt(N)


def block_bootstrap_ci(y, p, metric: Callable, block: int, n_boot=500, seed=0):
    """95 % interval of a metric(y, p) using a moving-block bootstrap (keeps autocorrelation)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    nb = n // block
    vals = []
    for _ in range(n_boot):
        starts = rng.integers(0, n - block, nb)
        idx = (starts[:, None] + np.arange(block)[None]).ravel()
        vals.append(metric(y[idx], p[idx]))
    return np.percentile(vals, [2.5, 97.5])


# =============================================================================================
# 5. Training and inference
# =============================================================================================
@dataclass
class TrainConfig:
    epochs: int = 30
    steps_per_epoch: int = 200
    batch_size: int = 16
    chunk_len: int = 4096  # samples per training sequence
    burn_in: Optional[int] = (
        None  # samples not scored at the start of each chunk (None = model context)
    )
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    patience: int = 8  # early stopping on validation NRMSE
    loss: str = "mse"  # "mse" | "huber" | "mse+spec"
    spec_weight: float = 0.1  # weight of the log-spectrum loss term for "mse+spec"
    residual_l2: float = 0.0  # hybrid only: penalty on the residual branch output
    input_noise: float = (
        0.0  # std of Gaussian noise added to (standardised) force during training
    )
    amp: bool = False  # mixed precision on CUDA
    seed: int = 0
    eval_segment: int = 32_768  # samples per inference segment
    verbose: bool = True


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def _loss_fn(name: str, pred, target, spec_weight: float):
    if name == "huber":
        return tF.smooth_l1_loss(pred, target, beta=0.5)
    loss = tF.mse_loss(pred, target)
    if name == "mse+spec":  # match the spectrum (resonance peaks)
        Pp = torch.fft.rfft(pred, dim=1).abs().clamp_min(1e-6).log()
        Pt = torch.fft.rfft(target, dim=1).abs().clamp_min(1e-6).log()
        loss = loss + spec_weight * tF.l1_loss(Pp, Pt)
    return loss


def sample_chunks(
    prep: Prepared, ranges, n: int, L: int, rng
) -> tuple[np.ndarray, np.ndarray]:
    """Random training chunks fully inside the given (start, end) ranges."""
    ranges = [r for r in ranges if r[1] - r[0] > L]
    lens = np.array([r[1] - r[0] - L for r in ranges], dtype=float)
    which = rng.choice(len(ranges), n, p=lens / lens.sum())
    starts = np.array([rng.integers(ranges[w][0], ranges[w][1] - L) for w in which])
    idx = starts[:, None] + np.arange(L)[None]
    return prep.F[idx], prep.D[idx]


@torch.no_grad()
def predict_range(
    model: nn.Module,
    F: np.ndarray,
    start: int,
    end: int,
    context: int,
    segment: int = 32_768,
    device=DEFAULT_DEVICE,
) -> np.ndarray:
    """Predict samples [start, end) causally. Each segment is preceded by `context` samples of
    *force* history (inputs only - no target leakage), so recurrent and convolutional states are
    warmed up exactly as they would be in a continuous run."""
    model.eval()
    if hasattr(
        model, "max_len"
    ):  # attention models: keep context + segment within max_len
        segment = min(segment, model.max_len - context)
    outs = []
    for s in range(start, end, segment):
        e = min(s + segment, end)
        a = max(0, s - context)
        x = torch.as_tensor(F[a:e][None], device=device)
        outs.append(model(x)[0, s - a :].float().cpu().numpy())
    return np.concatenate(outs, 0)


def evaluate_block(
    model, prep: Prepared, block: str = "test", unscale: bool = True, **kw
):
    s, e = prep.blocks[block]
    p = predict_range(model, prep.F, s, e, getattr(model, "context", 4096), **kw)
    y = prep.D[s:e]
    if unscale:
        y, p = prep.dscale.inv(y), prep.dscale.inv(p)
    return y, p


def train_model(
    model: nn.Module,
    prep: Prepared,
    cfg: TrainConfig = TrainConfig(),
    train_ranges=None,
    val_range=None,
    trial=None,
    device=DEFAULT_DEVICE,
) -> dict:
    """Chunked seq2seq training with AdamW + OneCycle LR, gradient clipping and early stopping.

    If `trial` (optuna.Trial) is given, validation NRMSE is reported each epoch for pruning.
    Returns a dict with the best model (weights restored), history and timing.
    """
    set_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = model.to(device)
    train_ranges = train_ranges or [prep.blocks["train"]]
    val_range = val_range or prep.blocks["val"]
    burn = (
        cfg.burn_in
        if cfg.burn_in is not None
        else min(getattr(model, "context", 512), cfg.chunk_len // 2)
    )
    L = cfg.chunk_len + burn
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.lr, total_steps=cfg.epochs * cfg.steps_per_epoch, pct_start=0.1
    )
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, best_state, bad, hist = float("inf"), None, 0, []
    t0 = time.time()
    for epoch in range(cfg.epochs):
        model.train()
        tr_loss = 0.0
        for _ in range(cfg.steps_per_epoch):
            Fb, Db = sample_chunks(prep, train_ranges, cfg.batch_size, L, rng)
            x = torch.as_tensor(Fb, device=device)
            y = torch.as_tensor(Db, device=device)
            if cfg.input_noise > 0:
                x = x + cfg.input_noise * torch.randn_like(x)
            with torch.autocast(device.type, enabled=use_amp):
                pred = model(x)
                loss = _loss_fn(cfg.loss, pred[:, burn:], y[:, burn:], cfg.spec_weight)
                if cfg.residual_l2 > 0 and isinstance(model, Hybrid):
                    loss = (
                        loss
                        + cfg.residual_l2 * model.last_residual[:, burn:].pow(2).mean()
                    )
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tr_loss += loss.item() / cfg.steps_per_epoch
        s, e = val_range
        pv = predict_range(
            model,
            prep.F,
            s,
            e,
            getattr(model, "context", 4096),
            cfg.eval_segment,
            device,
        )
        val = float(
            np.mean(np.sqrt(np.mean((prep.D[s:e] - pv) ** 2, 0)))
        )  # mean NRMSE (std-units)
        hist.append(
            {
                "epoch": epoch + 1,
                "train_loss": tr_loss,
                "val_nrmse": val,
                "lr": sched.get_last_lr()[0],
            }
        )
        if cfg.verbose:
            print(
                f"epoch {epoch + 1:3d}  train {tr_loss:.4f}  val NRMSE {val:.4f}  ({time.time() - t0:.0f}s)"
            )
        if trial is not None:
            import optuna

            trial.report(val, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
        if val < best - 1e-5:
            best, best_state, bad = val, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {
        "model": model,
        "history": hist,
        "best_val_nrmse": best,
        "seconds": time.time() - t0,
        "params": count_params(model),
    }


def fit_and_report(
    name: str,
    prep: Prepared,
    model_kw: dict = None,
    train_cfg: TrainConfig = TrainConfig(),
    device=DEFAULT_DEVICE,
) -> dict:
    """Build, train and score one model on train/val/test (unscaled units)."""
    model = build_model(name, prep.fs, **(model_kw or {}))
    res = train_model(model, prep, train_cfg, device=device)
    rows = []
    for blk in ("train", "val", "test"):
        y, p = evaluate_block(res["model"], prep, blk, device=device)
        rows.append({"model": name, "data": blk, **metrics(y, p)})
    res["rows"] = rows
    return res


# =============================================================================================
# 6. Hybrid: two-stage training (exact linear fit -> residual network -> joint fine-tune)
# =============================================================================================
def fit_hybrid(
    prep: Prepared,
    window_ms: float = 3.0,
    residual: str = "tcn",
    residual_kw: dict = None,
    train_cfg: TrainConfig = TrainConfig(),
    finetune_epochs: int = 5,
    device=DEFAULT_DEVICE,
) -> dict:
    W = prep.ms(window_ms)
    tr = slice(*prep.blocks["train"])
    h = fit_fir_lstsq(prep.F[tr], prep.D[tr], W)
    lin = FIR(2, 2, W).init_from(h)
    res_net = build_model(residual, prep.fs, **(residual_kw or {}))
    with torch.no_grad():  # start the residual at ~0
        last = [m for m in res_net.modules() if isinstance(m, (nn.Linear, nn.Conv1d))][
            -1
        ]
        last.weight.mul_(0.01)
        last.bias.zero_()
    model = Hybrid(lin, res_net).freeze_linear(True)
    stage1 = train_model(
        model,
        prep,
        replace(train_cfg, residual_l2=max(train_cfg.residual_l2, 1e-3)),
        device=device,
    )
    model = stage1["model"].freeze_linear(False)
    stage2 = train_model(
        model,
        prep,
        replace(train_cfg, epochs=finetune_epochs, lr=train_cfg.lr * 0.1),
        device=device,
    )
    return {
        "model": stage2["model"],
        "history": stage1["history"] + stage2["history"],
        "best_val_nrmse": stage2["best_val_nrmse"],
        "params": count_params(stage2["model"]),
    }


# =============================================================================================
# 7. Hyperparameter optimisation with Optuna (TPE + Hyperband pruning)
# =============================================================================================
def suggest(trial, name: str) -> tuple[dict, dict]:
    """Search space per model. Returns (model kwargs, TrainConfig overrides)."""
    tr = {
        "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "chunk_len": trial.suggest_categorical("chunk_len", [2048, 4096, 8192]),
    }

    if name == "tcn":

        m = {
            "channels": trial.suggest_categorical("channels", [16, 32, 64]),
            "kernel": trial.suggest_categorical("kernel", [3, 5]),
            "blocks": trial.suggest_int("blocks", 4, 7),
            "dropout": trial.suggest_float("dropout", 0.0, 0.2),
        }

    elif name in ("gru", "lstm"):
        m = {
            "hidden": trial.suggest_categorical("hidden", [32, 64, 128, 256]),
            "layers": trial.suggest_int("layers", 1, 3),
            "dropout": trial.suggest_float("dropout", 0.0, 0.3),
        }
    elif name == "ssm":
        m = {
            "d_model": trial.suggest_categorical("d_model", [32, 64, 128]),
            "layers": trial.suggest_int("layers", 2, 6),
            "state": trial.suggest_categorical("state", [32, 64, 128]),
            "dropout": trial.suggest_float("dropout", 0.0, 0.3),
        }
    elif name == "transformer":
        m = {
            "patch": trial.suggest_categorical("patch", [8, 16, 32]),
            "d_model": trial.suggest_categorical("d_model", [32, 64, 128]),
            "heads": trial.suggest_categorical("heads", [2, 4]),
            "layers": trial.suggest_int("layers", 2, 4),
            "dropout": trial.suggest_float("dropout", 0.0, 0.3),
        }
    elif name == "mlp":
        m = {
            "window_ms": trial.suggest_categorical("window_ms", [1.0, 2.0, 3.0, 5.0]),
            "hidden": trial.suggest_categorical("hidden", [64, 128, 256, 512]),
            "layers": trial.suggest_int("layers", 1, 4),
            "dropout": trial.suggest_float("dropout", 0.0, 0.4),
        }
    elif name == "modal":
        m = {
            "n_modes": trial.suggest_int("n_modes", 2, 12),
            "zeta0": trial.suggest_float("zeta0", 0.005, 0.1, log=True),
        }
        tr["lr"] = trial.suggest_float("lr_modal", 1e-3, 3e-2, log=True)
    else:
        raise ValueError(name)
    return m, tr


def run_study(
    prep: Prepared,
    name: str,
    n_trials: int = 30,
    timeout: Optional[float] = None,
    base: TrainConfig = TrainConfig(epochs=15, steps_per_epoch=100, verbose=False),
    storage: Optional[str] = None,
    seed: int = 0,
    device=DEFAULT_DEVICE,
):
    """Bayesian optimisation (TPE) with Hyperband pruning; minimises validation NRMSE.

    storage='sqlite:///milling_hpo.db' makes the study resumable and viewable in optuna-dashboard.
    """
    import optuna

    def objective(trial):
        m, tr = suggest(trial, name)
        model = build_model(name, prep.fs, **m)
        cfg = replace(base, **tr)
        res = train_model(model, prep, cfg, trial=trial, device=device)
        trial.set_user_attr("params", res["params"])
        return res["best_val_nrmse"]

    study = optuna.create_study(
        study_name=f"milling-{name}",
        direction="minimize",
        storage=storage,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=seed, multivariate=True),
        pruner=optuna.pruners.HyperbandPruner(
            min_resource=2, max_resource=base.epochs, reduction_factor=3
        ),
    )
    study.optimize(objective, n_trials=n_trials, timeout=timeout, gc_after_trial=True)
    return study


# =============================================================================================
# 8. Ablations: is the gain from dynamics, or just from more inputs?
# =============================================================================================
def history_ablation(
    prep: Prepared, window_ms: float = 3.0, seed: int = 0
) -> list[dict]:
    """Same number of inputs, different information content (closed-form least squares, fast):
       static                    W = 1 (current force only)
       FIR history               W lags of the real force history
       noise history control     current force + W-1 lags of white noise          (more inputs, no history)
       shuffled history control  current force + W-1 lags of time-shuffled force  (right amplitudes, no dynamics)
    If only the real history helps, the gain is physical memory, not the parameter count.
    """
    rng = np.random.default_rng(seed)
    W = prep.ms(window_ms)
    tr, va = prep.blocks["train"], prep.blocks["val"]
    yv = prep.D[slice(*va)]
    rows = []
    for label, Wuse in [("static (W=1)", 1), (f"FIR history (W={W})", W)]:
        h = fit_fir_lstsq(prep.F[slice(*tr)], prep.D[slice(*tr)], Wuse)
        rows.append(
            {
                "variant": label,
                "inputs": 2 * Wuse,
                **metrics(yv, fir_predict(prep.F, h)[slice(*va)]),
            }
        )
    controls = [
        ("noise history control", rng.standard_normal(prep.F.shape).astype(np.float32)),
        ("shuffled history control", prep.F[rng.permutation(len(prep.F))]),
    ]
    for label, fake in controls:
        w = _fit_lag0_plus_history(prep.F, fake, prep.D, tr, W)
        pred = _predict_lag0_plus_history(prep.F, fake, w)
        rows.append(
            {
                "variant": label,
                "inputs": 2 + 2 * (W - 1),
                **metrics(yv, pred[slice(*va)]),
            }
        )
    return rows


def _fit_lag0_plus_history(Freal, fake, D, tr, W, chunk=20_000):
    """Least squares on [Freal(n), fake(n-1 .. n-W+1)], normal equations accumulated in row chunks."""
    s, e = tr
    rows = np.arange(s + W - 1, e)
    lag = np.arange(1, W)
    n_feat = 2 + 2 * (W - 1)
    XtX, XtY = np.zeros((n_feat, n_feat)), np.zeros((n_feat, D.shape[1]))
    for c in range(0, len(rows), chunk):
        r = rows[c : c + chunk]
        idx = r[:, None] - lag[None]
        X = np.hstack([Freal[r], fake[idx, 0], fake[idx, 1]]).astype(np.float64)
        XtX += X.T @ X
        XtY += X.T @ D[r]
    ridge = 1e-3 * np.trace(XtX) / n_feat
    return np.linalg.solve(XtX + ridge * np.eye(n_feat), XtY)


def _predict_lag0_plus_history(Freal, fake, w):
    W = (len(w) - 2) // 2 + 1
    out = Freal.astype(np.float64) @ w[:2]
    for i in range(2):
        for o in range(w.shape[1]):
            k = np.concatenate([[0.0], w[2 + i * (W - 1) : 2 + (i + 1) * (W - 1), o]])
            out[:, o] += signal.fftconvolve(fake[:, i], k)[: len(fake)]
    return out


# =============================================================================================
# 9. Small utilities
# =============================================================================================
def results_table(rows: list[dict]):
    import pandas as pd

    return pd.DataFrame(rows).round(4)


def save_model(model: nn.Module, path: str | Path, meta: dict = None):
    torch.save({"state_dict": model.state_dict(), "meta": meta or {}}, path)


if __name__ == "__main__":  # quick smoke test on synthetic data
    run = make_synthetic_run(seconds=0.6)
    prep = prepare(run, DataConfig(decimate=2))
    print({k: v for k, v in prep.blocks.items()}, "fs", prep.fs)
    for r in fir_window_sweep(prep, [0.1, 1, 3, 10]):
        print(r["window_ms"], round(r["R2 dx"], 4), round(r["R2 dy"], 4))
    cfg = TrainConfig(epochs=3, steps_per_epoch=20, chunk_len=1024, batch_size=8)
    for name, kw in [
        ("tcn", {"blocks": 6}),
        ("gru", {"hidden": 32, "context": 1024}),
        ("ssm", {"d_model": 32, "layers": 2, "context": 1024}),
        ("transformer", {"patch": 16, "d_model": 32, "layers": 2}),
        ("mlp", {"window_ms": 1.0, "hidden": 64}),
        ("modal", {"n_modes": 4}),
    ]:
        out = fit_and_report(name, prep, kw, cfg)
        print(name, out["params"], [round(r["R2 dx"], 3) for r in out["rows"]])
