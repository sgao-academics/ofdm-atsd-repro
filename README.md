# Adaptive Tap-Shrinkage DFT channel estimation

Reference implementation and simulation data for a pilot-aided OFDM channel
estimator that decides, from the received pilots alone, how much of each
delay-domain tap to keep.

The estimator is a two-stage extension of DFT-LS:

1. **Blind noise variance.** The coarse delay-domain taps beyond the cyclic
   prefix contain noise only, so their *median* (not their mean) gives an
   unbiased estimate of `sigma^2` without an SNR prior and without extra
   pilots. The mean is biased upward by sinc leakage of long-delay paths and
   over-estimates `sigma^2` by about 42x on ETU at 30 dB.
2. **Interpolation-error probe.** A cross-validation step interpolates the even
   pilots onto the odd ones, which measures the interpolation error that no
   amount of tap shrinkage can remove. When that error dominates, the shrinkage
   floor is raised so that the estimator degrades gracefully towards LS instead
   of injecting bias.

Between them sits a per-tap Wiener shrinkage with `|h|^2` smoothed over
neighbouring coarse taps.

## Contents

| path | contents |
|:--|:--|
| `sim/ofdm_link.py` | Link-level simulator: 3GPP TS 36.101 EPA/EVA/ETU profiles, finite-length FIR channel with sub-sample path placement, QPSK, and the LS / DFT-LS / LMMSE baselines |
| `sim/atsd.py` | The proposed estimator (`atsd_estimate`), plus the two building blocks it exposes for ablation |
| `sim/run*.py` | One script per experiment; each prints a table and writes one JSON file |
| `results/*.json` | The numbers those scripts produced, exactly as shipped |
| `refs/REFERENCES.md` | DOIs of the cited literature |

**Not included, by design:** the manuscript source, every figure, and every
plotting script. Figures are reproducible from `results/` alone; this
repository ships the data layer, not the typesetting layer. Third-party
article PDFs are not redistributed — `refs/REFERENCES.md` gives DOIs instead.

## Requirements

```
python >= 3.9
numpy  >= 1.24
```

No scipy, no matplotlib, no GPU, no compiled extensions. The shipped results
were produced with Python 3.11 and numpy 2.4.3; run `sim/check_env.py` first
and quote its output if you are comparing against them.

## Reproducing

```bash
cd sim
python check_env.py
python run07_full_compare.py     # -> ../results/run07_full_compare.json
```

Every script is self-contained, writes into `../results/`, and prints its own
table to stdout. Paths are resolved relative to the script, so the clone can
live anywhere.

| script | result file | establishes |
|:--|:--|:--|
| `run01_baseline.py` | `run01_baseline_EPA_D3.json` | Sanity floor: LS tracks `-SNR - 2.5 dB`, DFT-LS hits a high-SNR floor, ATSD tracks its oracle-variance variant, LMMSE bounds both |
| `run03_variants.py` | `run03_variants_EPA.json` | Hard-window vs soft-shrinkage variants of the same tap rule |
| `run04_smooth_across_channels.py` | `run04_smooth_channels.json` | Optimal smoothing length per channel profile |
| `run05_eps_by_channel.py` | `run05_eps_channels.json` | The shrinkage floor as a function of the interpolation-limited regime |
| `run06_interp_error_probe.py` | `run06_interp_probe.json` | Accuracy of the cross-validation probe against the true interpolation error |
| `run07_full_compare.py` | `run07_full_compare.json` | Main MSE comparison, all channels, all SNRs |
| `run09_ber.py` | `run09_ber.json` | BER at the detector output, same configurations |
| `run11_pilot_spacing.py` | `run11_pilot_spacing.json` | Sensitivity to pilot spacing `D` |
| `run12_complexity.py` | `run12_complexity.json` | Operation counts per symbol, against LMMSE |
| `run13_ablation.py` | `run13_ablation.json` | Leave-one-module-out ablation |
| `run14_eps_necessity.py` | `run14_eps_necessity.json` | Ablation of the shrinkage floor itself |
| `run15_smoothing_edge.py` | `run15_smoothing_edge.json` | Cost of the boundary convention in the tap smoothing |
| `run16_noise_bias.py` | `run16_noise_bias.json` | Mean-vs-median bias of the blind variance estimate |
| `run17_implementable.py` | `run17_implementable.json` | Head-to-head against the two estimators that need no more information than ATSD: an LMMSE fed a profile estimated from the pilots, and a threshold rule on the same taps (fixed `kappa`, and `kappa` tuned per SNR) |
| `run18_multiseed.py` | `run18_multiseed.json` | Repeatability: ten seeds for the nine 30 dB configurations, with the floor kept and removed |
| `run19_sensitivity.py` | `run19_sensitivity.json` | Sweeps of the smoothing length and of `k_eps` |
| `run20_ber_fine.py` | `run20_ber_fine.json` | BER on a 1 dB grid through the waterfall, with raw error counts |

## Conventions shared by every experiment

- `N = 1024` subcarriers, `CP = 128`, subcarrier spacing `15 kHz`, QPSK.
- Pilot spacing `D = 3` unless a script varies it (`n_p = 342`, `g = N/n_p = 2.994`).
- Signal power normalised to unity, so `sigma^2 = 10^(-SNR/10)`.
- `MSE` and `BER` are evaluated on the `N - n_p = 682` **data** subcarriers
  only. The pilot positions, where the estimate is exact by construction,
  would otherwise dilute the comparison.
- Path delays that are not multiples of the sampling period are placed by
  band-limited interpolation, which is what produces the leakage that a fixed
  truncation has to absorb. Rounding delays to the sampling grid would make
  the channel exactly sparse and would flatter DFT-LS.
- Every script fixes its seed with `numpy.random.default_rng(...)`; the value
  is written at the top of the script and the number of Monte-Carlo symbols is
  in the argument to `run(...)`.

## Verification status

All seventeen scripts were re-run from a clean clone inside this repository and
their output compared field-by-field against the shipped JSON: **fifteen files
reproduce with every value identical**. Compare values rather than bytes:
`.gitattributes` normalises line endings to LF, so a Windows run and a clone
differ in carriage returns while agreeing on every number.

Two files carry a wall-clock field that cannot reproduce on other hardware:
`run12_complexity.json` holds `measured_ms` beside its closed-form `analytic`
count, and `run17_implementable.json` records the seconds each SNR point took
as `_sec`. In both files every algorithmic number reproduces exactly and only
the timing differs; the manuscript quotes the `analytic` counts and never a
wall clock. `run17`'s consistency check re-derives the four estimators of
`run07` from the same seeds and prints the maximum deviation, which is zero.

## Citation

If you use this code or these results, please cite the repository:

> Gao, S. (2026). *Adaptive tap-shrinkage DFT channel estimation for OFDM:
> reference simulator, experiments and simulation results* [Computer software].
> GitHub. https://github.com/sgao-academics/ofdm-atsd-repro

Author ORCID: [0009-0004-5641-3581](https://orcid.org/0009-0004-5641-3581).
No archival DOI has been minted yet; the URL above is the identifier to quote.

## Licence

Code under the MIT licence (`LICENSE`); the JSON files under CC BY 4.0.
