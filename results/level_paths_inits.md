# New initializations: constant-loss paths

Inits 1 and 2 repeat `level_paths` (same method, N = 20 points, τ = 0.05) on reruns of AdamW and Muon with data
orders 0 and 1. The eight levels are again the losses of AdamW (order 0) at steps 272 to 10,000. Each level has four
pairs: AdamW–Muon on order 0 and on order 1, and one floor pair per optimizer (orders 0 and 1). Both inits are
complete: 28 paths of 20 points each (7 levels × 4 pairs), plus a straight line and a walk for every pair at all 8
levels. As in the main campaign, the 100% level has no 20-point paths.

Each cell gives AdamW–Muon (mean of its two pairs) / floor (the larger of the two floors). Init 0 is the main campaign,
all 25 pairs.

| level (loss) | rise (nats): init 0 · 1 · 2 | detour (%): init 0 · 1 · 2 | path length (weights): init 0 · 1 · 2 |
|---|---|---|---|
| 3% (2.69) | 0.35 / 0.00 · 0.38 / 0.00 · 0.35 / 0.00 | 0.6 / 0.5 · 0.7 / 0.5 · 0.6 / 0.6 | 83 / 65 · 85 / 66 · 83 / 65 |
| 4% (2.39) | 0.64 / 0.04 · 0.64 / 0.04 · 0.61 / 0.03 | 3.4 / 0.2 · 3.5 / 0.2 · 3.1 / 0.2 | 119 / 93 · 120 / 94 · 116 / 92 |
| 7% (2.09) | 1.12 / 0.18 · 1.03 / 0.17 · 0.98 / 0.15 | 5.2 / 0.1 · 6.2 / 0.1 · 5.7 / 0.0 | 175 / 139 · 177 / 139 · 173 / 137 |
| 14% (1.81) | 1.71 / 0.44 · 1.64 / 0.43 · 1.51 / 0.41 | 2.9 / 1.2 · 4.4 / 1.2 · 4.7 / 1.0 | 266 / 233 · 269 / 233 · 269 / 232 |
| 33% (1.59) | 2.47 / 0.84 · 2.44 / 0.78 · 2.15 / 0.80 | 4.0 / 4.9 · 5.0 / 3.4 · 3.2 / 3.1 | 401 / 391 · 403 / 393 · 397 / 394 |
| 50% (1.50) | 3.01 / 1.07 · 2.89 / 1.03 · 2.62 / 1.04 | 4.9 / 4.6 · 4.8 / 3.2 · 4.9 / 2.0 | 471 / 489 · 472 / 488 · 474 / 492 |
| 75% (1.40) | 3.46 / 1.39 · 3.34 / 1.45 · 3.12 / 1.39 | 12.6 / 9.9 · 18.3 / 11.4 · 10.7 / 6.5 | 562 / 593 · 590 / 586 · 555 / 593 |
| 100% (1.34) | 3.73 / 1.56 · 3.54 / 1.88 · 3.35 / 1.66 | – · – · – | – · – · – |

What holds on both new inits:

- **Higher barrier.** Along the straight line, the loss rises more between AdamW and Muon than between either floor
  pair, at every level (0.33–3.56 nats against 0–1.88). AdamW and Muon are also farther apart: their distance over
  the distance from init is 1.12–1.39, against 0.67–1.24 for the floors (main: 1.13–1.39 against 0.68–1.24).
- **Still connected.** A constant-loss path joins every pair at every level. All 56 paths stay within τ = 0.05 except
  three floor paths at 75%: Muon on init 1 (0.059), AdamW and Muon on init 2 (0.065, 0.060). The main campaign also
  had misses only on floor paths at 75% (five of them).
- **The detour separates the optimizers early.** At 4–14% of training, the AdamW–Muon detour is 3.1–6.2%, against at
  most 1.2% for the floors (main: 2.9–5.2% against at most 1.2%). Later, the AdamW–Muon mean stays above both
  floors (for init 0, the paper says the detours overlap from 33% on). At 33%, single pairs still overlap.
- **The walks agree.** Up to 14%, every walk reaches θ_B, and every AdamW–Muon detour exceeds both floors' (0.16–11%
  against at most 1.3%; main: 0.16–13% against at most 0.8%). Later, most walks stop short, as in the main campaign.
  Every walk stays within 0.014 nats of the level.

Figures (as in `level_paths.pdf`, one set per init): `level_paths_i1/level_paths.pdf` (paths),
`level_paths_line.pdf` (straight line) and `level_paths_robust.pdf` (walks), and the same under
`level_paths_i2/`. The `table.txt` files hold the per-pair rows. The raw outputs (`main/`, `rerun/`, select files)
come from ORCD `analysis/level_paths_i*`. The per-level values are also in `slides/data/level_paths.json` on main,
key `inits`.
