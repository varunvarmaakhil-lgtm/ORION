#!/bin/bash
# Online confidence-gated STOP evaluation (val split, ckpt.9).
# ORION runs: gate on the success head at 0.5 and 0.7.
# PPO runs: gate on the critic value at 1.25 and 1.75 (about 2.5 x P(success)).
# Thresholds were fixed before running. Output: results/episodes_gate/
cd ~/habitat-lab || exit
mkdir -p results/episodes_gate logs/eval_gate
for seed in 1 2 3 4 5 6 7 8 9 10; do
  for spec in "orion head 0.5" "orion head 0.7" "ppo value 1.25" "ppo value 1.75"; do
    # splitting "method signal thr" into words is intended
    # shellcheck disable=SC2086
    set -- $spec
    method=$1; signal=$2; thr=$3
    case $method in ppo) cfg=orion_ppo_baseline.yaml;; orion) cfg=orion_success.yaml;; esac
    run=${method}_s${seed}
    name=${run}_${signal}${thr}
    out=results/episodes_gate/$name.csv
    if [ -f "$out" ] && [ "$(awk -F, 'NR>1 && $10==1' "$out" | wc -l | tr -d ' ')" = "100" ]; then
      echo "$(date '+%H:%M:%S') $name already done"; continue
    fi
    echo "$(date '+%H:%M:%S') evaluating $name"
    ORION_RUN=$name ORION_EPISODE_LOG=$out \
    ORION_GATE_SIGNAL=$signal ORION_GATE_THRESHOLD=$thr \
    python -u -m habitat_baselines.run --config-name=pointnav/"$cfg" \
      habitat_baselines.evaluate=True \
      habitat_baselines.eval.split=val \
      habitat_baselines.test_episode_count=-1 \
      habitat_baselines.eval_ckpt_path_dir=data/runs/"$run"/ckpt.9.pth \
      habitat_baselines.checkpoint_folder=data/runs/"$run" \
      habitat_baselines.tensorboard_dir=tb/eval_gate/"$name" \
      "habitat_baselines.evaluator._target_=habitat_baselines.rl.ppo.orion_detailed_evaluator.DetailedEvaluator" \
      > logs/eval_gate/"$name".log 2>&1
    echo "$(date '+%H:%M:%S') $name exit=$? success=$(grep 'Average episode success' logs/eval_gate/"$name".log | awk '{print $NF}') blocked=$(grep 'STOP actions blocked by gate' logs/eval_gate/"$name".log | awk '{print $NF}')"
  done
done
echo "$(date '+%H:%M:%S') GATE EVAL DONE"
