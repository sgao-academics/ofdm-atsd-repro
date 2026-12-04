# -*- coding: utf-8 -*-
"""Does the smoothing gain hold on EVA / ETU, or is it an EPA artefact?

EPA spans only ~6 sample periods, so a 5-tap moving average on the coarse pilot
grid (3 samples per tap) covers the whole channel -> it may be smoothing across
distinct paths.  ETU spans ~77 samples, so over-smoothing would mix real taps
with noise-only taps and hurt.  This script decides whether the smoothing
length must adapt to the delay spread.
"""
import sys, os, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_paths import RESULTS   # repo-relative results/
from ofdm_link import (make_pdp, draw_channel, pilot_mask, interp_full_band,
                       blind_noise_var, dft_ls_pilot, qpsk_symbols, lmmse)

N, CP, D, df = 1024, 128, 3, 15e3
SMOOTHS = [1, 3, 5, 7, 9, 13]


def run(rng, ch, snr, n_sym):
    delays, powers = make_pdp(ch)
    s2 = 10 ** (-snr / 10)
    idx_p = np.flatnonzero(pilot_mask(N, D))
    is_p = np.zeros(N, bool); is_p[idx_p] = True
    data = ~is_p
    nd = int(data.sum())

    keys = ["LS", "DFT-LS"] + [f"sm{s}" for s in SMOOTHS] + ["LMMSE"]
    se = {k: 0.0 for k in keys}

    for _ in range(n_sym):
        H, _ = draw_channel(rng, delays, powers, N, df, CP)
        X = qpsk_symbols(rng, N)
        W = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) * np.sqrt(s2 / 2)
        Y = H * X + W
        Hp = Y[idx_p] / X[idx_p]
        h = np.fft.ifft(Hp)
        s2_hat, _ = blind_noise_var(Hp, CP, N)
        a = s2_hat / Hp.size

        est = {
            "LS": interp_full_band(Hp, idx_p, N),
            "DFT-LS": dft_ls_pilot(Hp, idx_p, N, CP)[0],
            "LMMSE": lmmse(interp_full_band(Hp, idx_p, N), delays, powers, s2, df, N, CP),
        }
        for sm in SMOOTHS:
            v = np.abs(h) ** 2
            if sm > 1:
                v = np.convolve(v, np.ones(sm) / sm, mode="same")
            p = np.maximum(v - a, 0.0)
            coef = p / (p + a)
            est[f"sm{sm}"] = interp_full_band(np.fft.fft(h * coef), idx_p, N)

        for k, He in est.items():
            se[k] += np.sum(np.abs(He[data] - H[data]) ** 2)

    return {k: 10 * np.log10(v / (n_sym * nd)) for k, v in se.items()}


def main():
    snrs = [0, 10, 20, 30]
    out = {}
    for ch in ("EPA", "EVA", "ETU"):
        print(f"\n===== {ch} (D=3, CP=128) =====")
        hdr = " | ".join(f"{s:>6}dB" for s in snrs)
        print(f"{'method':>9} | {hdr}")
        print("-" * 46)
        res = {}
        for snr in snrs:
            rng = np.random.default_rng(20261129 + snr)
            r = run(rng, ch, snr, 300)
            for k, v in r.items():
                res.setdefault(k, {})[snr] = v
        out[ch] = {k: {str(s): v for s, v in d.items()} for k, d in res.items()}

        for k in res:
            print(f"{k:>9} | " + " | ".join(f"{res[k][s]:6.2f}" for s in snrs))

        # how much does smoothing help vs sm1, per channel
        for sm in SMOOTHS[1:]:
            d = [res[f"sm{sm}"][s] - res["sm1"][s] for s in snrs]
            print(f"   sm{sm} - sm1: " + "  ".join(f"{x:+.2f}" for x in d)
                  + f"   mean {np.mean(d):+.2f}")

    p = os.path.join(RESULTS, "run04_smooth_channels.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nsaved", p)


if __name__ == "__main__":
    main()
