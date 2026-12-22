"""Audio decoding (via ffmpeg), narrow-band spectrograms, tone-enhancing normalisation, plots."""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass

import numpy as np

FS = 2000  # analysis sample rate: prop fundamentals and first harmonics live well below 1 kHz


def duration(path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return float(json.loads(out)["format"]["duration"])


def load(path, start=0.0, dur=None, fs=FS) -> np.ndarray:
    """Mono float32 samples of [start, start+dur) seconds at `fs` Hz."""
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{max(start, 0.0):.3f}"]
    if dur is not None:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-i", str(path), "-ac", "1", "-ar", str(fs), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32).astype(np.float64)
    if start < 0:  # pad so sample 0 still means t = start
        x = np.concatenate([np.zeros(int(round(-start * fs))), x])
    return x


@dataclass
class Spec:
    t: np.ndarray   # frame centre times, seconds on the recording's clock
    f: np.ndarray   # bin frequencies, Hz (uniform)
    z: np.ndarray   # normalised level, shape (len(f), len(t)); ~0 = background, >3 = tonal energy
    db: np.ndarray  # raw level in dB, same shape

    @property
    def df(self):
        return float(self.f[1] - self.f[0])

    @property
    def dt(self):
        return float(self.t[1] - self.t[0])

    def sample(self, tt, ff):
        """Bilinear lookup of z at clip times tt and frequencies ff (broadcast); NaN outside."""
        ti = (np.asarray(tt) - self.t[0]) / self.dt
        fi = (np.asarray(ff) - self.f[0]) / self.df
        ti, fi = np.broadcast_arrays(ti, fi)
        ok = (ti >= 0) & (ti <= len(self.t) - 1) & (fi >= 0) & (fi <= len(self.f) - 1)
        t0 = np.clip(np.floor(ti).astype(int), 0, len(self.t) - 2)
        f0 = np.clip(np.floor(fi).astype(int), 0, len(self.f) - 2)
        a, b = ti - t0, fi - f0
        z = self.z
        v = ((1 - a) * (1 - b) * z[f0, t0] + a * (1 - b) * z[f0, t0 + 1]
             + (1 - a) * b * z[f0 + 1, t0] + a * b * z[f0 + 1, t0 + 1])
        return np.where(ok, v, np.nan)


def spectrogram(path, t0, t1, fmin, fmax, win=1.0, hop=0.25, pad=4, fs=FS) -> Spec:
    """Hann-window STFT of [t0, t1], kept to [fmin, fmax]. Long windows = fine frequency resolution."""
    n = int(round(win * fs))
    h = int(round(hop * fs))
    x = load(path, t0 - win / 2, (t1 - t0) + win, fs)
    nfr = max(1 + (len(x) - n) // h, 1)
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::h][:nfr]
    nfft = 1 << int(np.ceil(np.log2(n * pad)))
    freqs = np.fft.rfftfreq(nfft, 1 / fs)
    keep = (freqs >= fmin) & (freqs <= fmax)
    w = np.hanning(n)
    p = np.empty((keep.sum(), nfr))
    for i in range(0, nfr, 512):  # chunk to bound memory
        seg = np.fft.rfft(frames[i:i + 512] * w, nfft, axis=1)
        p[:, i:i + 512] = (np.abs(seg[:, keep]) ** 2).T
    t = t0 + np.arange(nfr) * hop
    db = 10 * np.log10(p + 1e-20)
    return Spec(t=t, f=freqs[keep], z=normalise(db), db=db)


def normalise(db):
    """Remove broadband swings (per-frame median) then whiten each frequency row (median/MAD)."""
    d = db - np.median(db, axis=0, keepdims=True)
    med = np.median(d, axis=1, keepdims=True)
    mad = np.median(np.abs(d - med), axis=1, keepdims=True) * 1.4826 + 1e-6
    return (d - med) / mad


def plot(spec: Spec, path, overlays=(), title="", vmin=-1.0, vmax=6.0, dots=None):
    """Save a spectrogram PNG. overlays: iterable of (t, f, label, color[, style])."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(14, 6), dpi=110)
    ax.imshow(spec.z, origin="lower", aspect="auto", cmap="magma", vmin=vmin, vmax=vmax,
              extent=[spec.t[0], spec.t[-1], spec.f[0], spec.f[-1]], interpolation="nearest")
    for ov in overlays:
        t, f, label, color = ov[:4]
        style = ov[4] if len(ov) > 4 else "-"
        ax.plot(t, f, style, color=color, lw=1.2, label=label, alpha=0.9)
    if dots is not None:
        ax.plot(dots[0], dots[1], ".", color="cyan", ms=2, label="tracked ridge")
    ax.set_xlim(spec.t[0], spec.t[-1])
    ax.set_ylim(spec.f[0], spec.f[-1])
    ax.set_xlabel("recording time (s)")
    ax.set_ylabel("Hz")
    ax.set_title(title)
    if overlays or dots is not None:
        ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
