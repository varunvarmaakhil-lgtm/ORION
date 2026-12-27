#!/bin/bash
# Live progress for the detailed evaluation. Ctrl+C to exit (evaluation keeps running).
cd ~/habitat-lab || exit
bar() { n=$(( $1 * 30 / $2 )); printf '%s%s' "$(printf '%*s' "$n" '' | tr ' ' '#')" "$(printf '%*s' $((30 - n)) '' | tr ' ' '.')"; }
while true; do
  clear
  echo "ORION detailed evaluation   $(date '+%H:%M:%S')"
  echo "------------------------------------------------------------"
  done_runs=0; current=""
  for seed in 1 2 3 4 5 6 7 8 9 10; do
    for method in ppo orion; do
      f=results/episodes/${method}_s${seed}.csv
      eps=0; [ -f "$f" ] && eps=$(awk -F, 'NR>1 && $10==1' "$f" | wc -l | tr -d ' ')
      if [ "$eps" = "100" ]; then done_runs=$((done_runs + 1))
      elif [ -f "$f" ]; then current="${method}_s${seed}"; cur_eps=$eps; fi
    done
  done
  printf "All runs    [%s] %2d / 20\n" "$(bar $done_runs 20)" "$done_runs"
  if [ -n "$current" ]; then
    printf "%-11s [%s] %3d / 100 episodes\n" "$current" "$(bar "$cur_eps" 100)" "$cur_eps"
  fi
  echo "------------------------------------------------------------"
  tail -2 logs/eval_detailed/status.txt 2>/dev/null
  sleep 5
done
