# Confidence-gated STOP: online results (results/episodes_test/gated, ckpt.9)

Each gated run uses the same checkpoint as its ungated run. Delta = gated minus ungated, paired by seed; p = paired t-test over seeds.

| Method | Gate | Seeds | Success (ungated -> gated) | Delta success | p | SPL delta | Dist delta (m) | Timeouts (ungated -> gated) | Blocked STOPs / ep |
|---|---|---|---|---|---|---|---|---|---|
| PPO + ORION | ORION head < 0.7 | 10 | 0.564 -> 0.752 | +0.188 +/- 0.181 | 0.009 | +0.131 | -0.141 | 0.024 -> 0.064 | 1.89 |
| PPO | critic value < 1.25 | 10 | 0.622 -> 0.694 | +0.072 +/- 0.163 | 0.197 | +0.054 | -0.027 | 0.027 -> 0.159 | 33.48 |

## Per seed

| Run | Gate | Ungated | Gated | Delta | Blocked / ep |
|---|---|---|---|---|---|
| orion_s1 | head 0.7 | 0.18 | 0.71 | +0.53 | 0.76 |
| orion_s2 | head 0.7 | 0.47 | 0.87 | +0.40 | 5.28 |
| orion_s3 | head 0.7 | 0.68 | 0.82 | +0.14 | 0.23 |
| orion_s4 | head 0.7 | 0.54 | 0.79 | +0.25 | 4.72 |
| orion_s5 | head 0.7 | 0.86 | 0.86 | +0.00 | 0.00 |
| orion_s6 | head 0.7 | 0.93 | 0.93 | +0.00 | 0.00 |
| orion_s7 | head 0.7 | 0.31 | 0.60 | +0.29 | 5.75 |
| orion_s8 | head 0.7 | 0.46 | 0.64 | +0.18 | 0.90 |
| orion_s9 | head 0.7 | 0.35 | 0.44 | +0.09 | 1.22 |
| orion_s10 | head 0.7 | 0.86 | 0.86 | +0.00 | 0.00 |
| ppo_s1 | value 1.25 | 0.90 | 0.90 | +0.00 | 0.00 |
| ppo_s2 | value 1.25 | 0.03 | 0.02 | -0.01 | 278.22 |
| ppo_s3 | value 1.25 | 0.07 | 0.42 | +0.35 | 32.52 |
| ppo_s4 | value 1.25 | 0.92 | 0.92 | +0.00 | 0.00 |
| ppo_s5 | value 1.25 | 0.84 | 0.84 | +0.00 | 0.03 |
| ppo_s6 | value 1.25 | 0.86 | 0.87 | +0.01 | 0.04 |
| ppo_s7 | value 1.25 | 0.19 | 0.60 | +0.41 | 23.78 |
| ppo_s8 | value 1.25 | 0.72 | 0.68 | -0.04 | 0.21 |
| ppo_s9 | value 1.25 | 0.82 | 0.82 | +0.00 | 0.00 |
| ppo_s10 | value 1.25 | 0.87 | 0.87 | +0.00 | 0.00 |

Note: the gate changes the random action sampling after the first blocked STOP, so part of each per-seed delta is sampling noise. Read the mean over seeds and its p-value, not single seeds.
