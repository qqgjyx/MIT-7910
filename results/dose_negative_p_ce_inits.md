# New initializations: the power sweep and its approximations

Inits 1 and 2 rerun the exact-SVD sweep (9 powers, learning rate 0.01) and LC5, LC8, LC12 and Gram LC (p = -0.3) on
data order 0, with the settings of `dose_negative_p_ce`. Init 0 is the main campaign's data order 0. Last column: the
main campaign's mean over data orders 0-4.

Final validation loss:

| method | init 0 | init 1 | init 2 | init 0, orders 0-4 |
|---|---|---|---|---|
| AdamW | 1.3391 | 1.3440 | 1.3385 | 1.3440 |
| Muon | 1.3049 | 1.3079 | 1.3098 | 1.3086 |
| p = -1 | 1.5248 | 1.5024 | 1.5043 | 1.5169 |
| p = -0.75 | 1.4113 | 1.4068 | 1.4015 | 1.4127 |
| p = -0.5 | 1.3310 | 1.3332 | 1.3339 | 1.3336 |
| **p = -0.3** | **1.3002** | 1.3028 | 1.3074 | **1.3037** |
| p = -0.1 | 1.3035 | **1.3010** | **1.3041** | 1.3081 |
| p = 0 (exact) | 1.3046 | 1.3045 | 1.3119 | 1.3094 |
| p = 0.25 | 1.3250 | 1.3215 | 1.3158 | 1.3236 |
| p = 0.5 | 1.3351 | 1.3281 | 1.3406 | 1.3387 |
| p = 0.75 | 1.3601 | 1.3783 | 1.4423 | 1.3879 |
| LC5 | 1.3108 | 1.3007 | 1.3138 | 1.3102 |
| LC8 | 1.3024 | 1.3040 | 1.3075 | 1.3040 |
| LC12 | 1.3006 | 1.3020 | 1.3024 | 1.3031 |
| Gram LC | 1.3056 | 1.3059 | 1.3104 | 1.3056 |

What holds on the new inits:

- **p = -0.3 ends below Muon** on both, by 0.0051 and 0.0024. It is also below the exact p = 0, by 0.0017 and 0.0045.
  It reaches Muon's final loss after 93% and 96% of the steps (main campaign: 94% on average).
- **p = -0.3 is no longer the best of the nine powers.** p = -0.1 is lower, by 0.0018 (init 1) and 0.0033 (init 2).
  On init 0, p = -0.3 beats p = -0.1 on all five data orders. Averaged over all seven runs (five data orders, two new
  inits), p = -0.3 is still the best, at 1.3041 against 1.3065 for p = -0.1.
- p <= -0.5 is worse than Muon, and from p = 0 to 0.75 the loss rises with p, on both inits.
- **LC8 and LC12 end below Muon** on both inits. LC12 matches or beats the exact p = -0.3 (1.3020 against 1.3028;
  1.3024 against 1.3074).
- **Gram LC** ends below Muon on init 1 but 0.0006 above it on init 2. **LC5** ends 0.0072 below Muon on init 1 and
  0.0040 above it on init 2. The claim that LC5 does not beat Muon therefore holds only on init 2.

Source: ORCD `runs/ts10m_ce_svp_i*`, `ts10m_ce_lc_i*` and `ts10m_traj_i*`; the values are in `slides/data/runs.json`
on main, key `inits`.
