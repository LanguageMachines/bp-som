#!/bin/bash
# Analyses the trained probes; writes one .txt (to read) and, where available, one .json per analysis to results/.
# Usage:  bash analyse.sh [synth] [trec] [agree] [sst2] [mnli] [evidence] [layer_rules]      (no argument: all but layer_rules)
cd "$(dirname "$0")" || exit 1
mkdir -p results

out() {  # name script arguments...
  local name=$1; shift
  echo "[analyse] $name  $(date)"; python "$@" > "results/$name.txt" || echo "  FAILED"
}

for part in ${@:-synth trec agree sst2 mnli evidence}; do
  case $part in
    synth)
      out synth_tables mil_analysis.py 'runs/synth/*_a*_s?' --layers 0,2,5,8,10,12
      out synth_class_cells relabel.py 'runs/synth/*_a*_s?' --json results/synth_class_cells.json ;;
    trec)
      out trec_tables mil_multi.py 'runs/trec/*_a*_s?' --json results/trec_tables.json
      out trec_mask mil_intervene.py 'runs/trec/*_a*_s?' --layers 5,10 --mode mask --json results/trec_mask.json
      out trec_rule_lists and_rules.py 'runs/trec/*_a*_s?'
      out trec_how how_test.py 'runs/trec/*_a*_s?' --json results/trec_how.json ;;
    agree)
      out agree_class_cells relabel.py 'runs/agree/*_a*_s?' --json results/agree_class_cells.json
      out agree_swap gpt_intervene.py 'runs/agree/*_a*_s?' --mode swap --layers 0,5,10,12 --json results/agree_swap.json
      out agree_delete gpt_intervene.py 'runs/agree/*_a*_s?' --mode delete --layers 0,5,10,12 --json results/agree_delete.json
      out agree_roles gpt_roles.py 'runs/agree/*_a*_s?' --layers 5,10 --json results/agree_roles.json ;;
    sst2)
      out sst2_tables mil_multi.py 'runs/sst2/*_a*_s?' --group not,no,never --json results/sst2_tables.json
      out sst2_mask mil_intervene.py 'runs/sst2/*_a*_s?' --layers 5,8,10 --mode mask --json results/sst2_mask.json
      out sst2_delete mil_intervene.py 'runs/sst2/*_a*_s?' --layers 5,8,10 --mode delete --json results/sst2_delete.json
      out sst2_negation neg_test.py 'runs/sst2/*_a*_s?' --json results/sst2_negation.json ;;
    mnli)
      out mnli_tables mil_multi.py 'runs/mnli/*_a*_s?' --group not,no,never,nobody,nothing --json results/mnli_tables.json ;;
    evidence)
      for t in trec agree sst2; do out "evidence_${t}_tables" relabel.py "runs/evidence/$t/*_a*_s?" --layers 10 --json "results/evidence_${t}_tables.json"; done ;;
    layer_rules)  # the general cross-layer rule learner mentioned in the case studies
      out trec_layer_rules layer_rules.py 'runs/trec/*_a*_s?' --lower 2 --upper 8 --groups --own how --intervene 12 --mode delete --all-rules --json results/trec_layer_rules.json ;;
    *) echo "unknown part: $part"; exit 1 ;;
  esac
done
