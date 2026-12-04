# -*- coding: utf-8 -*-
"""
OFDM link-level simulation library.

Scope: pilot-aided channel estimation baselines for the DFT-LS project.
All methods share ONE interpolation baseline, so the comparison isolates
the denoising stage only.

Channel modelling note
----------------------
The discrete-time equivalent channel is modelled as a FINITE-LENGTH FIR of
length ``cp_len`` samples (this is what an OFDM receiver physically sees: any
energy beyond the CP is ISI, not part of the channel estimate). Paths are
placed with sub-sample resolution through band-limited (sinc) interpolation::

    h[n] = sum_i alpha_i * sinc(n - u_i),   u_i = tau_i * fs + offset

so integer-spaced delays give a perfectly sparse h, and non-sample-spaced
delays smear each path over a few neighbouring taps (the leakage mechanism
that limits fixed truncation).  Building H directly as samples of the
continuous H(f) instead would smear energy with a 1/n tail across the whole
symbol, which no physical FIR channel does.

"""
import numpy as np

# ---------------------------------------------------------------- channel models
# 3GPP TS 36.101 Annex B: EPA / EVA / ETU power-delay profiles.
PDP = {
    "EPA": (
        np.array([0, 30, 70, 90, 110, 190, 410], dtype=float),          # ns
        np.array([0.0, -1.0, -2.0, -3.0, -8.0, -17.2, -20.8]),          # dB
    ),
    "EVA": (
        np.array([0, 30, 150, 310, 370, 710, 1090, 1730, 2510], dtype=float),
        np.array([0.0, -1.5, -1.4, -3.6, -0.6, -9.1, -7.0, -12.0, -16.9]),
    ),
    "ETU": (
        np.array([0, 50, 120, 200, 230, 500, 1600, 2300, 5000], dtype=float),
        np.array([-1.0, -1.0, -1.0, 0.0, 0.0, 0.0, -3.0, -5.0, -7.0]),
    ),
}


def make_pdp(name):
    """Return (delays_s, powers_linear_normalised) for a 3GPP profile."""
    delay_ns, power_db = PDP[name]
    powers = 10 ** (power_db / 10.0)
    powers = powers / powers.sum()
    return delay_ns * 1e-9, powers


def draw_channel(rng, delays, powers, n_sub, df, cp_len,
                 delay_offset_ts=0.0, integer_delay=False):
    """Finite-length FIR channel -> frequency response on n_sub subcarriers.

    delay_offset_ts : shift all paths by this many sampling periods (fractional
                      values create the non-sample-spaced / leakage scenario).
    integer_delay   : round every path delay to the nearest sample (ideal sparse
                      case, useful as a reference bound).
    """
    fs = n_sub * df
    u = delays * fs + delay_offset_ts
    if integer_delay:
        u = np.round(u)

    alpha = (rng.standard_normal(len(powers)) + 1j * rng.standard_normal(len(powers)))
    alpha = alpha * np.sqrt(powers / 2.0)      # E|alpha|^2 = powers

    n = np.arange(cp_len)
    h = np.sinc(n[:, None] - u[None, :]) @ alpha
    H = np.fft.fft(h, n_sub)
    return H, h


# ---------------------------------------------------------------- modem
def qpsk_symbols(rng, n):
    bits = rng.integers(0, 2, size=(n, 2))
    sym = (1 - 2 * bits[:, 0]) + 1j * (1 - 2 * bits[:, 1])
    return sym / np.sqrt(2.0)


def qpsk_slice(x):
    return (np.sign(x.real) + 1j * np.sign(x.imag)) / np.sqrt(2.0)


# ---------------------------------------------------------------- estimators
def pilot_mask(n_sub, spacing):
    return (np.arange(n_sub) % spacing) == 0


def interp_full_band(Hp, idx_p, n_sub):
    """Linear interpolation of the pilot-position estimates to all subcarriers."""
    k = np.arange(n_sub)
    return (np.interp(k, idx_p, Hp.real)
            + 1j * np.interp(k, idx_p, Hp.imag))


def dft_ls(H_int, win_len, n_sub):
    """Full-band DFT-LS: IDFT -> keep first win_len taps -> DFT.

    Kept for reference only.  Interpolating BEFORE the IDFT colours the noise
    (linear interpolation low-passes it into the low time-domain taps), so this
    variant under-states the denoising gain and is NOT used as the baseline.
    """
    h = np.fft.ifft(H_int)
    h[win_len:] = 0.0
    return np.fft.fft(h)


def cp_taps(n_p, cp_len):
    """Number of pilot-domain taps that carry the cyclic prefix.

    One pilot-domain tap is ONE sample period.  Pilot k sits at subcarrier
    k*D with D = n_sub/n_p, so H(kD) = sum_i a_i exp(-j2*pi*k*D*df*tau_i) and
    tau_i = u_i/(n_sub*df) gives exp(-j2*pi*k*u_i/n_p): the IDFT of the pilot
    vector peaks at tap index u_i, i.e. at the delay measured in samples.
    The window is therefore the CP itself, capped by the number of taps the
    pilot grid provides.  When n_p <= cp_len the grid is too coarse to hold
    the CP and the window covers every tap.
    """
    return int(min(n_p, cp_len))


def dft_ls_pilot(Hp, idx_p, n_sub, cp_len):
    """Standard pilot-domain DFT-LS (denoise first, then interpolate).

    Truncate the pilot-domain taps at the cyclic prefix, then interpolate.
    """
    n_p = Hp.size
    win = cp_taps(n_p, cp_len)
    h = np.fft.ifft(Hp)
    h[win:] = 0.0
    Hp_den = np.fft.fft(h)
    return interp_full_band(Hp_den, idx_p, n_sub), win


def channel_basis(delays, cp_len, n_sub, df):
    """A = FFT(S), where S maps path gains to the CP-length FIR taps.

    Including S is essential: the analytic basis exp(-j2*pi*k*tau*df) assumes an
    infinitely long channel, and using it makes the correlation matrix mismatch
    the truncated FIR the receiver actually sees (it costs ~13 dB here).
    """
    fs = n_sub * df
    u = delays * fs
    S = np.sinc(np.arange(cp_len)[:, None] - u[None, :])     # cp_len x L
    return np.fft.fft(S, n=n_sub, axis=0)                    # n_sub x L


def lmmse(H_int, delays, powers, noise_var, df, n_sub, cp_len=None):
    """LMMSE with the exact (rank-L) correlation matrix, via Woodbury.

    R = A diag(p) A^H  ->  R (R + s2 I)^{-1} H  evaluated in the L-dim subspace,
    so the cost is O(N*L + L^3) instead of O(N^3).
    """
    if cp_len is None:
        cp_len = n_sub
    A = channel_basis(delays, cp_len, n_sub, df)
    AhA = A.conj().T @ A
    M = np.diag(1.0 / powers) + AhA / noise_var
    Ahy = A.conj().T @ H_int
    G = H_int / noise_var - (A @ np.linalg.solve(M, Ahy)) / noise_var ** 2
    return A @ (powers * (A.conj().T @ G))


def blind_noise_var(Hp, cp_len, n_sub):
    """Blind noise-variance estimate from the taps beyond the CP.

    On the pilot grid the noise is white, so the coarse taps beyond the CP
    contain noise only.  No SNR prior, no extra pilots.
    """
    n_p = Hp.size
    win_cp = cp_taps(n_p, cp_len)
    h = np.fft.ifft(Hp)
    tail = h[win_cp:]
    if tail.size < 8:
        raise ValueError(
            "pilot grid too coarse: n_p=%d taps, CP window %d, only %d taps "
            "outside the window.  The estimator needs n_p > n_cp, i.e. a "
            "pilot spacing finer than n_sub/n_cp." % (n_p, win_cp, tail.size))
    return float(np.mean(np.abs(tail) ** 2) * n_p), win_cp


def atsd(Hp, idx_p, n_sub, cp_len, noise_var=None, eta=0.99):
    """Adaptive Tap-Shrinkage DFT (proposed).

    steps
      1. blind sigma^2 from the taps beyond the CP (or the true value, for ablation)
      2. per-tap Wiener shrinkage  p_hat/(p_hat+sigma^2/n_p)
      3. energy-cumulative window as the *hard* variant (returned separately)
    """
    n_p = Hp.size
    s2_hat, win_cp = blind_noise_var(Hp, cp_len, n_sub)
    if noise_var is None:
        noise_var = s2_hat
    h = np.fft.ifft(Hp)
    noise_tap = noise_var / n_p
    p_hat = np.maximum(np.abs(h) ** 2 - noise_tap, 0.0)
    h_soft = h * (p_hat / (p_hat + noise_tap))

    e = np.abs(h) ** 2
    cum = np.cumsum(e) / max(e.sum(), 1e-30)
    win_ad = int(np.searchsorted(cum, eta) + 1)
    h_hard = h.copy()
    h_hard[win_ad:] = 0.0

    return {
        "soft": interp_full_band(np.fft.fft(h_soft), idx_p, n_sub),
        "hard_adaptive": interp_full_band(np.fft.fft(h_hard), idx_p, n_sub),
        "sigma2_hat": s2_hat,
        "win_cp": win_cp,
        "win_ad": win_ad,
    }


# ---------------------------------------------------------------- one SNR point
METHODS = (
    "LS", "DFT-LS", "ADAPT-HARD", "ATSD", "ATSD-oracle-var",
    "LMMSE", "IDEAL-INTERP",
)


def run_point(rng, cfg, snr_db, n_sym):
    """Return {method: {'mse_db':..,'ber':..}} averaged over n_sym symbols."""
    N, CP, D = cfg["N"], cfg["CP"], cfg["pilot_spacing"]
    df = cfg["df"]
    delays, powers = make_pdp(cfg["channel"])
    noise_var = 10 ** (-snr_db / 10.0)          # signal power normalised to 1

    idx_p = np.flatnonzero(pilot_mask(N, D))
    is_pilot = np.zeros(N, dtype=bool)
    is_pilot[idx_p] = True
    data = ~is_pilot
    n_data = int(data.sum())

    acc = {m: {"se": 0.0, "err": 0} for m in METHODS}

    for _ in range(n_sym):
        H, _ = draw_channel(rng, delays, powers, N, df, CP,
                            cfg.get("delay_offset_ts", 0.0),
                            cfg.get("integer_delay", False))
        X = qpsk_symbols(rng, N)
        W = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) * np.sqrt(noise_var / 2.0)
        Y = H * X + W

        Hp = Y[idx_p] / X[idx_p]
        H_int = interp_full_band(Hp, idx_p, N)

        Hp_den, _ = dft_ls_pilot(Hp, idx_p, N, CP)
        at_blind = atsd(Hp, idx_p, N, CP, noise_var=None)
        at_orac = atsd(Hp, idx_p, N, CP, noise_var=noise_var)

        est = {
            "LS": H_int,
            "DFT-LS": Hp_den,
            "ADAPT-HARD": at_blind["hard_adaptive"],
            "ATSD": at_blind["soft"],
            "ATSD-oracle-var": at_orac["soft"],
            "LMMSE": lmmse(H_int, delays, powers, noise_var, df, N, CP),
            # noise-free interpolation of the true channel: isolates interp error
            "IDEAL-INTERP": interp_full_band(H[idx_p], idx_p, N),
        }

        for m, He in est.items():
            acc[m]["se"] += np.sum(np.abs(He[data] - H[data]) ** 2)
            S = qpsk_slice(Y[data] / He[data])
            acc[m]["err"] += int(np.sum(np.abs(S - X[data]) > 1e-9))

    out = {}
    for m, a in acc.items():
        out[m] = {
            "mse_db": float(10 * np.log10(max(a["se"] / (n_sym * n_data), 1e-30))),
            "ber": a["err"] / (n_sym * n_data),
        }
    return out


__all__ = [
    "PDP", "METHODS", "make_pdp", "draw_channel", "qpsk_symbols", "qpsk_slice",
    "pilot_mask", "interp_full_band", "dft_ls", "lmmse", "run_point",
]
