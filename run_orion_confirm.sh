#!/bin/bash
# Confirmation run on the TEST split (episodes never looked at before).
# Pre-registered: only head gate 0.7 (ORION) and critic gate 1.25 (PPO), plus ungated.
cd ~/habitat-lab || exit
mkdir -p results/episodes_test/ungated results/episodes_test/gated logs/eval_test
for seed in 1 2 3 4 5 6 7 8 9 10; do
  for spec in "orion none -" "orion head 0.7" "ppo none -" "ppo value 1.25"; do
    # splitting "method signal thr" into words is intended
    # shellcheck disable=SC2086
    set -- $spec
    method=$1; signal=$2; thr=$3
    case $method in ppo) cfg=orion_ppo_baseline.yaml;; orion) cfg=orion_success.yaml;; esac
    run=${method}_s${seed}
    if [ "$signal" = none ]; then
      name=${run}_nogate; out=results/episodes_test/ungated/$run.csv; gate_env=""
    else
      name=${run}_${signal}${thr}; out=results/episodes_test/gated/$name.csv
      gate_env="ORION_GATE_SIGNAL=$signal ORION_GATE_THRESHOLD=$thr"
    fi
    if grep -q 'Average episode success' logs/eval_test/"$name".log 2>/dev/null; then
      echo "$(date '+%H:%M:%S') $name already done"; continue
    fi
    echo "$(date '+%H:%M:%S') evaluating $name"
    # gate_env must split into VAR=value words
    # shellcheck disable=SC2086
    env $gate_env ORION_RUN="$name" ORION_EPISODE_LOG="$out" \
    python -u -m habitat_baselines.run --config-name=pointnav/"$cfg" \
      habitat_baselines.evaluate=True \
      habitat_baselines.eval.split=test \
      habitat_baselines.test_episode_count=100 \
      habitat_baselines.eval_ckpt_path_dir=data/runs/"$run"/ckpt.9.pth \
      habitat_baselines.checkpoint_folder=data/runs/"$run" \
      habitat_baselines.tensorboard_dir=tb/eval_test/"$name" \
      "habitat_baselines.evaluator._target_=habitat_baselines.rl.ppo.orion_detailed_evaluator.DetailedEvaluator" \
      > logs/eval_test/"$name".log 2>&1
    echo "$(date '+%H:%M:%S') $name exit=$? success=$(grep 'Average episode success' logs/eval_test/"$name".log | awk '{print $NF}') blocked=$(grep 'STOP actions blocked by gate' logs/eval_test/"$name".log | awk '{print $NF}')"
  done
done
echo "$(date '+%H:%M:%S') GATE EVAL DONE"
