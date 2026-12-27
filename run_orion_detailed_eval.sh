#!/bin/bash
# Per-step detailed evaluation of ckpt.9 for all 20 runs (val split).
# Skips runs whose CSV already has 100 finished episodes.
cd ~/habitat-lab || exit
mkdir -p results/episodes logs/eval_detailed
for seed in 1 2 3 4 5 6 7 8 9 10; do
  for method in ppo orion; do
    name=${method}_s${seed}
    case $method in ppo) cfg=orion_ppo_baseline.yaml;; orion) cfg=orion_success.yaml;; esac
    out=results/episodes/$name.csv
    if [ -f "$out" ] && [ "$(awk -F, 'NR>1 && $10==1' "$out" | wc -l | tr -d ' ')" = "100" ]; then
      echo "$(date '+%H:%M:%S') $name already done"; continue
    fi
    echo "$(date '+%H:%M:%S') evaluating $name"
    ORION_RUN=$name ORION_EPISODE_LOG=$out \
    python -u -m habitat_baselines.run --config-name=pointnav/$cfg \
      habitat_baselines.evaluate=True \
      habitat_baselines.eval.split=val \
      habitat_baselines.test_episode_count=-1 \
      habitat_baselines.eval_ckpt_path_dir=data/runs/$name/ckpt.9.pth \
      habitat_baselines.checkpoint_folder=data/runs/$name \
      habitat_baselines.tensorboard_dir=tb/eval_detailed/$name \
      "habitat_baselines.evaluator._target_=habitat_baselines.rl.ppo.orion_detailed_evaluator.DetailedEvaluator" \
      > logs/eval_detailed/$name.log 2>&1
    echo "$(date '+%H:%M:%S') $name exit=$? $(grep 'Average episode success' logs/eval_detailed/$name.log | awk '{print $NF}')"
  done
done
echo "$(date '+%H:%M:%S') DETAILED EVAL DONE"
