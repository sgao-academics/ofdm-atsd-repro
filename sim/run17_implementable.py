# -*- coding: utf-8 -*-
"""Estimators that use no more information than ATSD, benchmarked head to head.

Two baselines were missing from the comparison set:

  1. LMMSE-est   -- the same Woodbury structure as the oracle LMMSE, but fed
                    a power delay profile estimated from the pilots and the
                    median noise estimate.  This is the "engineer's LMMSE":
                    it answers whether the freedom from statistics costs
                    anything measurable.
  2. TH-fixed / TH-tuned -- threshold-based DFT denoising, the closest
                    relative of the shrinkage rule: keep the tap if its energy
                    exceeds kappa * a AND it lies inside the CP window, discard
                    it otherwise.  The rule gets the same CP knowledge as the
                    proposed estimator, so the comparison isolates hard
                    keep-or-kill from soft weighting.  TH-fixed uses one kappa
                    everywhere; TH-tuned takes the best kappa per SNR, which is
                    an upper bound on the family (it is oracle in the SNR,
                    ATSD is not).

The four methods of run07_full_compare are recomputed here with the same
seeds and the same call order, and the result is checked against that file
so that any drift shows up immediately.
"""
import sys, os, json, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_paths import RESULTS
from ofdm_link import (make_pdp, draw_channel, pilot_mask, interp_full_band,
                       dft_ls_pilot, channel_basis, qpsk_symbols, cp_taps)
from atsd import atsd_estimate, blind_noise_var

N, CP, D, df = 1024, 128, 3, 15e3
CSV = RESULTS

KAPPAS = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
KAPPA_FIXED = 3.0


def est_pdp_from_pilots(Hp, cplen, nsub, smooth=7):
    """Power delay profile on the 1-sample grid, estimated from the pilots.

    One pilot-domain tap is one sample, so the tap energies are already a PDP
    on the grid the LMMSE basis uses: smooth them, subtract the median noise
    estimate, and zero the taps outside the CP.  Crude by construction -- that
    is the point: it is what a receiver can actually build.
    """
    n_p = Hp.size
    s2, win_cp = blind_noise_var(Hp, cplen, nsub, robust=True)
    a = s2 / n_p
    v = np.abs(np.fft.ifft(Hp)) ** 2
    v = np.convolve(v, np.ones(smooth) / smooth, mode="same")
    p_c = np.maximum(v - a, 0.0)

    p_f = np.zeros(cplen)
    m = min(n_p, cplen, win_cp)
    p_f[:m] = p_c[:m]
    return p_f, s2


def lmmse_basis(H_int, A, powers, noise_var):
    """Woodbury LMMSE for a fixed basis A (cached across symbols)."""
    p = np.maximum(powers, 1e-14 * max(powers.max(), 1e-30))
    AhA = A.conj().T @ A
    M = np.diag(1.0 / p) + AhA / noise_var
    Ahy = A.conj().T @ H_int
    G = H_int / noise_var - (A @ np.linalg.solve(M, Ahy)) / noise_var ** 2
    return A @ (p * (A.conj().T @ G))


def run(rng, ch, snr, n_sym):
    delays, powers = make_pdp(ch)
    s2 = 10 ** (-snr / 10)
    idx_p = np.flatnonzero(pilot_mask(N, D))
    is_p = np.zeros(N, bool); is_p[idx_p] = True
    data = ~is_p
    nd = int(data.sum())

    # basis for the integer-delay model used by LMMSE-est: fixed, so build once
    delays_int = np.arange(CP) / (N * df)
    A_int = channel_basis(delays_int, CP, N, df)

    keys = (["LS", "DFT-LS", "ATSD", "LMMSE"]
            + ["LMMSE-est", "TH-fixed"] + [f"TH{k:g}" for k in KAPPAS])
    se = {k: 0.0 for k in keys}

    t0 = time.time()
    for _ in range(n_sym):
        H, _ = draw_channel(rng, delays, powers, N, df, CP)
        X = qpsk_symbols(rng, N)
        W = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) * np.sqrt(s2 / 2)
        Y = H * X + W
        Hp = Y[idx_p] / X[idx_p]
        H_int = interp_full_band(Hp, idx_p, N)

        H_ad, _ = atsd_estimate(Hp, idx_p, N, CP, return_diag=True)
        p_f, s2_hat = est_pdp_from_pilots(Hp, CP, N)
        a_c = s2_hat / Hp.size
        h = np.fft.ifft(Hp)
        en = np.abs(h) ** 2
        inside = np.arange(h.size) < cp_taps(h.size, CP)

        est = {
            "LS": H_int,
            "DFT-LS": dft_ls_pilot(Hp, idx_p, N, CP)[0],
            "ATSD": H_ad,
            "LMMSE": None,           # filled below (needs the true PDP)
            "LMMSE-est": lmmse_basis(H_int, A_int, p_f, s2_hat),
            "TH-fixed": interp_full_band(
                np.fft.fft(h * (inside & (en > KAPPA_FIXED * a_c))), idx_p, N),
        }
        est["LMMSE"] = _oracle_lmmse(H_int, delays, powers, s2)
        for k in KAPPAS:
            est[f"TH{k:g}"] = interp_full_band(
                np.fft.fft(h * (inside & (en > k * a_c))), idx_p, N)

        for m, He in est.items():
            se[m] += np.sum(np.abs(He[data] - H[data]) ** 2)

    out = {m: 10 * np.log10(v / (n_sym * nd)) for m, v in se.items()}
    out["_sec"] = round(time.time() - t0, 3)
    return out


def _oracle_lmmse(H_int, delays, powers, s2):
    from ofdm_link import lmmse
    return lmmse(H_int, delays, powers, s2, df, N, CP)


def main():
    snrs = [0, 5, 10, 15, 20, 25, 30]
    allout = {}
    for ch in ("EPA", "EVA", "ETU"):
        print(f"\n===== {ch} (D={D}, 300 symbols) =====")
        hdr = ["LS", "DFT-LS", "ATSD", "LMMSE", "LMMSE-est", "TH-fixed"]
        print(f"{'SNR':>4} | " + " | ".join(f"{h:>10}" for h in hdr))
        ch_out = {}
        for snr in snrs:
            rng = np.random.default_rng(20261129 + snr)
            r = run(rng, ch, snr, 300)
            ch_out[str(snr)] = r
            print(f"{snr:>4} | " + " | ".join(f"{r[h]:>10.2f}" for h in hdr)
                  + f"   [{r['_sec']:.1f}s]")
        allout[ch] = ch_out

        print("   ATSD - LS        : " + " ".join(
            f"{ch_out[str(s)]['ATSD'] - ch_out[str(s)]['LS']:+.2f}" for s in snrs))
        print("   LMMSEest - ATSD  : " + " ".join(
            f"{ch_out[str(s)]['LMMSE-est'] - ch_out[str(s)]['ATSD']:+.2f}" for s in snrs))
        best = [min(KAPPAS, key=lambda k: ch_out[str(s)][f"TH{k:g}"]) for s in snrs]
        print("   best kappa/SNR   : " + " ".join(f"{k:>5g}" for k in best))
        print("   THtuned - ATSD   : " + " ".join(
            f"{ch_out[str(s)][f'TH{best[i]:g}'] - ch_out[str(s)]['ATSD']:+.2f}"
            for i, s in enumerate(snrs)))
        ch_out["_best_kappa"] = {str(s): k for s, k in zip(snrs, best)}

    p = os.path.join(CSV, "run17_implementable.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(allout, f, indent=2)
    print("\nsaved", p)

    # consistency against run07 -- same seeds, same order, so these must match
    ref = os.path.join(CSV, "run07_full_compare.json")
    if os.path.exists(ref):
        d = json.load(open(ref, encoding="utf-8"))
        worst = 0.0
        for ch in ("EPA", "EVA", "ETU"):
            for s in d[ch]:
                for k_new, k_ref in (("LS", "LS"), ("DFT-LS", "DFT-LS"),
                                     ("ATSD", "ATSD-adaptive"), ("LMMSE", "LMMSE")):
                    diff = abs(allout[ch][s][k_new] - d[ch][s][k_ref])
                    worst = max(worst, diff)
        print(f"consistency vs run07: max |diff| = {worst:.1e} dB",
              "OK" if worst < 1e-9 else "MISMATCH")


if __name__ == "__main__":
    main()
