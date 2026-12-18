#!/bin/bash
# Trains the probes of the paper: BP-SOM (alpha 0.25) and control (alpha 0), seeds 1-3 (MNLI: seed 1).
# Usage:  bash train.sh [synth] [trec] [agree] [sst2] [mnli] [evidence]      (no argument: all)
# A run that already has a results.json is skipped, so the script can be stopped and started again.
cd "$(dirname "$0")" || exit 1
SIX="--layers 0,2,5,8,10,12"

run() {  # out-dir task seed alpha [options]
  local out=$1 task=$2 seed=$3 alpha=$4; shift 4
  if ls "$out"/*_"${task}_a${alpha}_s${seed}"/results.json > /dev/null 2>&1; then echo "[skip] $out $task a$alpha s$seed"; return; fi
  echo "[run] $out $task a$alpha s$seed  $(date)"
  python bpsom_mil.py --task "$task" --seed "$seed" --alpha "$alpha" --out-root "$out" "$@" || echo "  FAILED"
}
both() {  # out-dir task seed [options]
  local out=$1 task=$2 seed=$3; shift 3
  run "$out" "$task" "$seed" 0.25 "$@"; run "$out" "$task" "$seed" 0 "$@"
}

for part in ${@:-synth trec agree sst2 mnli evidence}; do
  case $part in
    synth) for t in synth-lex synth-and synth-xor; do for s in 1 2 3; do both runs/synth $t $s --epochs 20 $SIX; done; done ;;
    trec)  for s in 1 2 3; do both runs/trec trec $s --epochs 20; done ;;
    agree) for s in 1 2 3; do both runs/agree agree $s --epochs 20; done ;;
    sst2)  for s in 1 2 3; do both runs/sst2 sst2 $s --epochs 12 $SIX; done ;;
    mnli)  both runs/mnli mnli 1 --epochs 12 $SIX --margin 0.15 --max-train 20000 --max-dev 2000 ;;
    evidence)  # appendix: the other reliability criterion
      for s in 1 2 3; do
        both runs/evidence/trec trec $s --epochs 20 --som-label evidence
        both runs/evidence/agree agree $s --epochs 20 --som-label evidence
        both runs/evidence/sst2 sst2 $s --epochs 12 $SIX --som-label evidence
      done ;;
    *) echo "unknown part: $part"; exit 1 ;;
  esac
done
