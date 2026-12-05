# New initializations: smoothed Muon and the metrics at training loss 1.81

Inits 1 and 2 rerun AdamW, Muon and smoothed Muon (a = 0.65, learning rate 0.01) on data order 0, with the settings
of `smoothed_muon_ce`. Init 0 is the main campaign's data order 0. All metrics are interpolated to training loss 1.807,
the level of the main campaign's table.

| | init 0 | init 1 | init 2 | main campaign (orders 0-4) |
|---|---|---|---|---|
| final val. loss: AdamW / Muon / smoothed | 1.3391 / 1.3049 / 1.3148 | 1.3440 / 1.3079 / 1.3055 | 1.3385 / 1.3098 / 1.3136 | 1.3440 / 1.3086 / 1.3135 |
| step to AdamW's final loss: Muon / smoothed | 7474 / 7908 | 7459 / 7366 | 7846 / 7958 | 7500 / 7750 (mean curve) |
| cosine of consecutive steps: AdamW / Muon / smoothed | 0.880 / 0.741 / 0.884 | 0.884 / 0.740 / 0.883 | 0.882 / 0.742 / 0.883 | 0.884 / 0.739 / 0.883 |
| stable rank: AdamW / Muon | 33.4 / 86.2 | 31.9 / 86.2 | 32.4 / 86.7 | 33.2 / 86.5 |
| top Hessian eigenvalue: AdamW / Muon | 6.08 / 14.1 | 6.27 / 15.2 | 5.96 / 15.2 | 6.12 / 14.3 |
| active MLP units: AdamW / Muon | 0.121 / 0.221 | 0.121 / 0.221 | 0.121 / 0.220 | 0.121 / 0.223 |
| step size ‖Δθ‖/‖θ‖ (10⁻³): AdamW / Muon | 6.51 / 6.54 | 6.62 / 6.50 | 6.66 / 6.54 | 6.55 / 6.54 |
| top-1 accuracy: AdamW / Muon | 0.543 / 0.545 | 0.539 / 0.548 | 0.536 / 0.546 | 0.547 / 0.544 |

What holds on the new inits:

- **Smoothed Muon keeps Muon's lead.** It takes AdamW's update cosine (0.883 against 0.884 and 0.882) and reaches
  AdamW's final loss 93 steps before Muon on init 1 and 112 steps after it on init 2. Muon leads AdamW by about 2,500
  and 2,150 steps.
- **Muon against AdamW at equal loss:** every difference the paper reports holds on both inits. Muon has 2.7 times the
  stable rank, a 0.14 lower update cosine at nearly the same step size, 2.4 to 2.5 times AdamW's top Hessian eigenvalue, and
  22% against 12% active MLP units. All 32 metrics are in `slides/data/metrics.json` on main, key `inits`.
- **Predictions stay alike.** Apart from the calibration error, which is noisy (0.76 to 1.47 times across init 0's
  data orders), every prediction metric differs by at most 2.5% between AdamW and Muon. On both new inits, though,
  Muon's accuracy is about 1 point higher, just outside the range of init 0's five data orders.

Figure: [`smoothed_muon_ce_inits/ranking.pdf`](smoothed_muon_ce_inits/ranking.pdf), the AdamW/Muon and smoothed/Muon ratios at training loss 1.80 (bars: range over inits 0-2)
(from `scripts/init_seeds_eval.sh inits`).
