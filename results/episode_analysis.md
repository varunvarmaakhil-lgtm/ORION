# ORION episode analysis (held-out val, ckpt.9)

Runs: 20, episodes: 2000. Success radius 0.2 m.

## 1. Where episodes end (share of episodes, mean +/- std across seeds)

| Outcome | PPO (baseline) | PPO + ORION |
|---|---|---|
| Success | 0.619 +/- 0.240 | 0.635 +/- 0.171 |
| Reached goal zone, ended outside | 0.052 +/- 0.024 | 0.066 +/- 0.032 |
| Stopped near (0.2-1 m), never reached | 0.136 +/- 0.128 | 0.142 +/- 0.096 |
| Stopped far (>1 m) | 0.115 +/- 0.197 | 0.114 +/- 0.088 |
| Timed out, never reached | 0.078 +/- 0.057 | 0.043 +/- 0.041 |

Failures only (share of failed episodes, pooled over seeds):

| Failure type | PPO (baseline) | PPO + ORION |
|---|---|---|
| Reached goal zone, ended outside | 13.6% (52) | 18.1% (66) |
| Stopped near (0.2-1 m), never reached | 35.7% (136) | 38.9% (142) |
| Stopped far (>1 m) | 30.2% (115) | 31.2% (114) |
| Timed out, never reached | 20.5% (78) | 11.8% (43) |

## 2. When the agent calls STOP

| Measure | PPO (baseline) | PPO + ORION |
|---|---|---|
| STOPs that succeed | 67.1% | 66.4% |
| AUROC of critic value at STOP (success vs failure) | 0.873 | 0.793 |
| AUROC of ORION P(success) at STOP | n/a | 0.878 |

AUROC 0.5 = no better than chance at telling good STOPs from bad ones; 1.0 = perfect.

## 3. Offline gate preview (ORION head, STOP actions only)

If STOP were blocked when P(success) < threshold: share of failed STOPs blocked
(good) vs share of successful STOPs blocked (bad). Online results can differ,
because a blocked agent keeps moving and may stop again later.

| Threshold | Failed STOPs blocked | Successful STOPs blocked |
|---|---|---|
| 0.2 | 1.6% | 0.0% |
| 0.3 | 12.4% | 0.5% |
| 0.4 | 18.6% | 0.9% |
| 0.5 | 27.0% | 1.6% |
| 0.6 | 45.0% | 2.8% |
| 0.7 | 58.7% | 5.2% |
| 0.8 | 73.3% | 14.0% |

## 4. Does the success head predict the episode outcome? (ORION runs)

| Point in episode | AUROC head | AUROC critic | ECE head | Brier head |
|---|---|---|---|---|
| first step | 0.685 | 0.574 | 0.051 | 0.211 |
| 25% | 0.737 | 0.637 | 0.046 | 0.198 |
| 50% | 0.763 | 0.656 | 0.050 | 0.192 |
| 75% | 0.808 | 0.695 | 0.084 | 0.182 |
| last step before end | 0.870 | 0.754 | 0.132 | 0.170 |

ECE = expected calibration error (0 = predicted probabilities match observed rates).

