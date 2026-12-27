#!/bin/bash
cd ~/habitat-lab || exit
S=logs/eval_test/status.txt
TOTAL=40
bar() {
  local n=$1 t=$2 w=40 f
  [ "$t" -gt 0 ] || t=1
  f=$(( n * w / t )); [ $f -gt $w ] && f=$w
  printf '['; printf '%*s' $f '' | tr ' ' '#'; printf '%*s' $((w - f)) '' | tr ' ' '-'; printf '] %s/%s\n' "$n" "$t"
}
while true; do
  clear
  echo "ORION confidence-gated STOP eval    $(date '+%H:%M:%S')"
  echo
  if [ ! -f "$S" ]; then echo "waiting for $S ..."; sleep 5; continue; fi
  done_runs=$(grep -c 'exit=' "$S")
  echo "All runs:"
  bar "$done_runs" "$TOTAL"
  cur=$(grep 'evaluating' "$S" | tail -1 | awk '{print $3}')
  if grep -q 'GATE EVAL DONE' "$S"; then
    echo; echo "ALL DONE"
  elif [ -n "$cur" ]; then
    csv=results/episodes_test/gated/$cur.csv
    eps=0; [ -f "$csv" ] && eps=$(awk -F, 'NR>1 && $10==1' "$csv" | wc -l | tr -d ' ')
    echo; echo "Current: $cur"
    bar "$eps" 100
  fi
  first=$(head -1 "$S" | awk '{print $1}')
  if [ "$done_runs" -gt 0 ] && [ -n "$first" ]; then
    start=$(date -j -f '%H:%M:%S' "$first" +%s 2>/dev/null)
    if [ -n "$start" ]; then
      now=$(date +%s); avg=$(( (now - start) / done_runs )); left=$(( avg * (TOTAL - done_runs) / 60 ))
      echo; echo "Avg per run: ${avg}s   ETA: about ${left} min"
    fi
  fi
  echo; echo "Finished runs (latest 12):"
  grep 'exit=' "$S" | tail -12 | awk '{print "  " $2, $4, $5}'
  sleep 5
done
