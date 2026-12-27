# Confidence-gated STOP: online results (val, ckpt.9)

Each gated run uses the same checkpoint as its ungated run. Delta = gated minus ungated, paired by seed; p = paired t-test over seeds.

| Method | Gate | Seeds | Success (ungated -> gated) | Delta success | p | SPL delta | Dist delta (m) | Timeouts (ungated -> gated) | Blocked STOPs / ep |
|---|---|---|---|---|---|---|---|---|---|
| PPO + ORION | ORION head < 0.5 | 10 | 0.635 -> 0.677 | +0.042 +/- 0.080 | 0.131 | +0.023 | -0.054 | 0.043 -> 0.064 | 0.56 |
| PPO + ORION | ORION head < 0.7 | 10 | 0.635 -> 0.747 | +0.112 +/- 0.126 | 0.020 | +0.067 | -0.121 | 0.043 -> 0.067 | 1.64 |
| PPO | critic value < 1.25 | 10 | 0.619 -> 0.660 | +0.041 +/- 0.126 | 0.330 | +0.029 | -0.152 | 0.078 -> 0.198 | 31.90 |
| PPO | critic value < 1.75 | 10 | 0.619 -> 0.635 | +0.016 +/- 0.100 | 0.624 | +0.007 | -0.123 | 0.078 -> 0.257 | 49.46 |

## Per seed

| Run | Gate | Ungated | Gated | Delta | Blocked / ep |
|---|---|---|---|---|---|
| orion_s1 | head 0.5 | 0.58 | 0.54 | -0.04 | 0.02 |
| orion_s2 | head 0.5 | 0.47 | 0.63 | +0.16 | 1.93 |
| orion_s3 | head 0.5 | 0.79 | 0.81 | +0.02 | 0.02 |
| orion_s4 | head 0.5 | 0.57 | 0.66 | +0.09 | 1.18 |
| orion_s5 | head 0.5 | 0.82 | 0.82 | +0.00 | 0.00 |
| orion_s6 | head 0.5 | 0.86 | 0.86 | +0.00 | 0.00 |
| orion_s7 | head 0.5 | 0.44 | 0.63 | +0.19 | 2.33 |
| orion_s8 | head 0.5 | 0.45 | 0.49 | +0.04 | 0.01 |
| orion_s9 | head 0.5 | 0.54 | 0.50 | -0.04 | 0.13 |
| orion_s10 | head 0.5 | 0.83 | 0.83 | +0.00 | 0.00 |
| orion_s1 | head 0.7 | 0.58 | 0.67 | +0.09 | 0.53 |
| orion_s2 | head 0.7 | 0.47 | 0.81 | +0.34 | 4.87 |
| orion_s3 | head 0.7 | 0.79 | 0.78 | -0.01 | 0.12 |
| orion_s4 | head 0.7 | 0.57 | 0.75 | +0.18 | 2.38 |
| orion_s5 | head 0.7 | 0.82 | 0.82 | +0.00 | 0.00 |
| orion_s6 | head 0.7 | 0.86 | 0.86 | +0.00 | 0.00 |
| orion_s7 | head 0.7 | 0.44 | 0.72 | +0.28 | 7.08 |
| orion_s8 | head 0.7 | 0.45 | 0.62 | +0.17 | 0.64 |
| orion_s9 | head 0.7 | 0.54 | 0.61 | +0.07 | 0.79 |
| orion_s10 | head 0.7 | 0.83 | 0.83 | +0.00 | 0.00 |
| ppo_s1 | value 1.25 | 0.75 | 0.75 | +0.00 | 0.00 |
| ppo_s2 | value 1.25 | 0.16 | 0.06 | -0.10 | 270.29 |
| ppo_s3 | value 1.25 | 0.33 | 0.53 | +0.20 | 26.59 |
| ppo_s4 | value 1.25 | 0.82 | 0.82 | +0.00 | 0.00 |
| ppo_s5 | value 1.25 | 0.81 | 0.81 | +0.00 | 0.00 |
| ppo_s6 | value 1.25 | 0.72 | 0.72 | +0.00 | 0.01 |
| ppo_s7 | value 1.25 | 0.36 | 0.69 | +0.33 | 21.97 |
| ppo_s8 | value 1.25 | 0.76 | 0.74 | -0.02 | 0.18 |
| ppo_s9 | value 1.25 | 0.79 | 0.79 | +0.00 | 0.00 |
| ppo_s10 | value 1.25 | 0.69 | 0.69 | +0.00 | 0.00 |
| ppo_s1 | value 1.75 | 0.75 | 0.73 | -0.02 | 0.03 |
| ppo_s2 | value 1.75 | 0.16 | 0.00 | -0.16 | 287.64 |
| ppo_s3 | value 1.75 | 0.33 | 0.33 | +0.00 | 160.22 |
| ppo_s4 | value 1.75 | 0.82 | 0.88 | +0.06 | 0.02 |
| ppo_s5 | value 1.75 | 0.81 | 0.81 | +0.00 | 0.00 |
| ppo_s6 | value 1.75 | 0.72 | 0.72 | +0.00 | 0.04 |
| ppo_s7 | value 1.75 | 0.36 | 0.59 | +0.23 | 45.87 |
| ppo_s8 | value 1.75 | 0.76 | 0.71 | -0.05 | 0.72 |
| ppo_s9 | value 1.75 | 0.79 | 0.81 | +0.02 | 0.04 |
| ppo_s10 | value 1.75 | 0.69 | 0.77 | +0.08 | 0.01 |

Note: the gate changes the random action sampling after the first blocked STOP, so part of each per-seed delta is sampling noise. Read the mean over seeds and its p-value, not single seeds.
