# -*- coding: utf-8 -*-
"""The fourth row: LMMSE given the true profile AND the raw pilots.

The manuscript reports two gaps that look contradictory on ETU at 30 dB:

    LMMSE (true profile, same interpolated observation)  4.3 dB ahead of ATSD
    exact-delay reconstruction of the same weighted taps 7.2 dB ahead of ATSD

7.2 > 4.3 invites the reading that one of them is wrong.  The resolution is
that the 4.3 dB LMMSE was handed an *interpolated* observation, so it carries
the same reconstruction bias that ATSD carries, and the two numbers are not
two sides of one subtraction.

To state the accounting instead of arguing it, this run puts four estimators on
one axis, all at the same settings as run25 (same seed, same 300 symbols, same
channels):

    ATSD / interp       manuscript chain
    ATSD / padExact     exact reconstruction of the same weighted taps
    LMMSE / interp      oracle profile, interpolated observation  (run07 column)
    LMMSE / exact       oracle profile, exact basis, raw pilots   <- the missing row

The last one is LMMSE's natural form: it knows the delay set, so it never needs
an interpolated observation at all.  Built from channel_basis at the pilot
positions, then evaluated on the full band.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_paths import RESULTS
from ofdm_link import (make_pdp, draw_channel, pilot_mask, interp_full_band,
                       dft_ls_pilot, qpsk_symbols, channel_basis,
                       lmmse)                                       # noqa: E402
from atsd import blind_noise_var, interp_error_probe                # noqa: E402

N, CP, D, df = 1024, 128, 3, 15e3
NSYM = 300
SNRS = (0, 10, 20, 30)
CHANNELS = ("EPA", "EVA", "ETU")
OUT = os.path.join(RESULTS, "run27_four_row.json")


def weighted_taps(Hp, idx_p, cp_len, n_sub, smooth=7, k_eps=0.95):
    s2, win_cp = blind_noise_var(Hp, cp_len, n_sub, robust=True)
    eps_int = interp_error_probe(Hp, idx_p, n_sub, s2)
    gamma = eps_int / max(s2, 1e-30)
    eps = min(0.95, k_eps * gamma / (gamma + 1.0))
    h = np.fft.ifft(Hp)
    a = s2 / Hp.size
    v = np.convolve(np.abs(h) ** 2, np.ones(smooth) / smooth, mode="same")
    p_hat = np.maximum(v - a, 0.0)
    window = np.zeros(h.size)
    window[:win_cp] = 1.0
    coef = window * (eps + (1.0 - eps) * (p_hat / (p_hat + a)))
    return h * coef


def lmmse_full_from_pilots(Hp, A_p, A_full, powers, s2):
    """Oracle LMMSE evaluated on the pilot observations, returned on all N.

    Same Woodbury identity as ofdm_link.lmmse, but the observation is Hp at the
    pilot positions and the basis is restricted to those rows.  No interpolated
    grid appears anywhere, so no reconstruction bias can enter.
    """
    p = np.maximum(powers, 1e-14 * max(np.max(powers), 1e-30))
    AhA = A_p.conj().T @ A_p
    M = np.diag(1.0 / p) + AhA / s2
    Ahy = A_p.conj().T @ Hp
    G = Hp / s2 - (A_p @ np.linalg.solve(M, Ahy)) / s2 ** 2
    coef = p * (A_p.conj().T @ G)
    return A_full @ coef


def run(ch, snr):
    delays, powers = make_pdp(ch)
    s2 = 10 ** (-snr / 10)
    idx_p = np.flatnonzero(pilot_mask(N, D))
    data = np.ones(N, bool)
    data[idx_p] = False
    nd = int(data.sum())
    L = idx_p.size * D

    A_full = channel_basis(delays, CP, N, df)
    A_p = A_full[idx_p]

    rng = np.random.default_rng(20261129 + snr)
    keys = ("LS", "DFT-LS", "ATSD_interp", "ATSD_exact",
            "LMMSE_interp", "LMMSE_exact")
    acc = {k: 0.0 for k in keys}
    for _ in range(NSYM):
        H, _ = draw_channel(rng, delays, powers, N, df, CP)
        X = qpsk_symbols(rng, N)
        W = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) * np.sqrt(s2 / 2)
        Hp = (H * X + W)[idx_p] / X[idx_p]

        hd = weighted_taps(Hp, idx_p, CP, N)
        Hp_hat = np.fft.fft(hd)                       # denoised pilot values
        H_int = interp_full_band(Hp, idx_p, N)

        est = {}
        est["LS"] = H_int
        est["DFT-LS"] = dft_ls_pilot(Hp, idx_p, N, CP)[0]
        est["ATSD_interp"] = interp_full_band(Hp_hat, idx_p, N)
        est["ATSD_exact"] = np.fft.fft(
            np.concatenate([hd, np.zeros(L - hd.size)]))[:N]
        # The run07 column, reproduced exactly: oracle profile fed the
        # interpolated full-band observation.  Feeding it the denoised pilots
        # instead would stack ATSD's shrinkage on top of LMMSE's filtering and
        # report a number that belongs to neither estimator.
        est["LMMSE_interp"] = lmmse(H_int, delays, powers, s2, df, N, CP)
        # oracle profile on the raw pilots, exact basis, no interpolation
        est["LMMSE_exact"] = lmmse_full_from_pilots(
            Hp, A_p, A_full, powers, s2)

        for k, He in est.items():
            acc[k] += float(np.sum(np.abs(He[data] - H[data]) ** 2))

    out = {k: 10 * np.log10(v / (NSYM * nd)) for k, v in acc.items()}
    out["_profile_cost"] = out["ATSD_interp"] - out["LMMSE_interp"]
    out["_recon_cost"] = out["ATSD_interp"] - out["ATSD_exact"]
    out["_lmmse_recon_cost"] = out["LMMSE_interp"] - out["LMMSE_exact"]
    out["_net"] = out["ATSD_exact"] - out["LMMSE_exact"]
    return out


def main():
    res = {}
    for ch in CHANNELS:
        res[ch] = {}
        for snr in SNRS:
            res[ch][str(snr)] = run(ch, snr)

    print("MSE in dB, lower is better.  30 dB block is the one the text quotes.")
    print()
    hdr = ("%-5s %4s | %8s %8s %8s %8s %8s %8s"
           % ("ch", "SNR", "LS", "DFT-LS", "ATSD-pl", "ATSD-ex",
              "LMMSE-pl", "LMMSE-ex"))
    print(hdr)
    print("-" * len(hdr))
    for ch in CHANNELS:
        for snr in SNRS:
            r = res[ch][str(snr)]
            print("%-5s %4d | %8.2f %8.2f %8.2f %8.2f %8.2f %8.2f"
                  % (ch, snr, r["LS"], r["DFT-LS"], r["ATSD_interp"],
                     r["ATSD_exact"], r["LMMSE_interp"], r["LMMSE_exact"]))
        print()

    print("30 dB accounting (dB).  positive = ATSD is worse")
    print("%-5s | %10s %10s %10s %10s"
          % ("ch", "profile", "recon", "LMMSE-rec", "net"))
    print("-" * 56)
    for ch in CHANNELS:
        r = res[ch]["30"]
        print("%-5s | %+10.2f %+10.2f %+10.2f %+10.2f"
              % (ch, r["_profile_cost"], r["_recon_cost"],
                 r["_lmmse_recon_cost"], r["_net"]))
    print()
    print("profile  = ATSD_interp - LMMSE_interp  (cost of not knowing the profile)")
    print("recon    = ATSD_interp - ATSD_exact    (cost of the linear reconstruction)")
    print("LMMSE-rec= LMMSE_interp - LMMSE_exact  (same cost, paid by LMMSE)")
    print("net      = ATSD_exact - LMMSE_exact    (residual gap once both are exact)")

    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
    print()
    print("written:", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
