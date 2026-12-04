# -*- coding: utf-8 -*-
"""Sweep the shrinkage floor eps per channel.

Hypothesis: on ETU the interpolation error dominates long before the noise does,
so a hard shrinkage injects bias where denoising has nothing left to win.  If a
large eps recovers LS behaviour on ETU while a small eps keeps the EPA/EVA gain,
then eps must be driven by the estimated delay spread -> the second adaptive
mechanism of the paper.
"""
import sys, os, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_paths import RESULTS   # repo-relative results/
from ofdm_link import (make_pdp, draw_channel, pilot_mask, interp_full_band,
                       blind_noise_var, dft_ls_pilot, qpsk_symbols)

N, CP, D, df = 1024, 128, 3, 15e3
EPS = [0.0, 0.2, 0.4, 0.6, 0.8, 0.95]
SM = 7


def run(rng, ch, snr, n_sym):
    delays, powers = make_pdp(ch)
    s2 = 10 ** (-snr / 10)
    idx_p = np.flatnonzero(pilot_mask(N, D))
    is_p = np.zeros(N, bool); is_p[idx_p] = True
    data = ~is_p
    nd = int(data.sum())

    keys = ["LS", "DFT-LS"] + [f"eps{e}" for e in EPS]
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
        v = np.convolve(np.abs(h) ** 2, np.ones(SM) / SM, mode="same")
        p = np.maximum(v - a, 0.0)

        est = {
            "LS": interp_full_band(Hp, idx_p, N),
            "DFT-LS": dft_ls_pilot(Hp, idx_p, N, CP)[0],
        }
        for e in EPS:
            coef = e + (1 - e) * (p / (p + a))
            est[f"eps{e}"] = interp_full_band(np.fft.fft(h * coef), idx_p, N)

        for k, He in est.items():
            se[k] += np.sum(np.abs(He[data] - H[data]) ** 2)

    return {k: 10 * np.log10(v / (n_sym * nd)) for k, v in se.items()}


def main():
    snrs = [0, 10, 20, 30]
    out = {}
    for ch in ("EPA", "EVA", "ETU"):
        print(f"\n===== {ch} =====")
        print(f"{'method':>9} | " + " | ".join(f"{s:>6}dB" for s in snrs) + " |   mean")
        print("-" * 62)
        res = {}
        for snr in snrs:
            rng = np.random.default_rng(20261129 + snr)
            r = run(rng, ch, snr, 300)
            for k, v in r.items():
                res.setdefault(k, {})[snr] = v
        out[ch] = {k: {str(s): v for s, v in d.items()} for k, d in res.items()}

        rows = sorted(res.items(), key=lambda kv: np.mean([kv[1][s] for s in snrs]))
        for k, d in rows:
            print(f"{k:>9} | " + " | ".join(f"{d[s]:6.2f}" for s in snrs)
                  + f" | {np.mean([d[s] for s in snrs]):6.2f}")

    p = os.path.join(RESULTS, "run05_eps_channels.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nsaved", p)


if __name__ == "__main__":
    main()
