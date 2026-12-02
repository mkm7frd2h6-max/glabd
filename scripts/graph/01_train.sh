#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/common.sh

for dataset in $TRAINING_ORDER; do
  for fold in $GRAPH_FOLDS; do
    for victim in "$GCN" "$GAT"; do
      for weight in $(penalties "$victim"); do
        queue python main.py $(graph_cell "$dataset" "$fold") $victim $(graph_attack "$dataset" gta "$victim") --stealth_weight "$weight"
      done
      for attack in $(attacks none $GRAPH_ATTACKS); do
        queue python main.py $(graph_cell "$dataset" "$fold") $victim $(graph_attack "$dataset" "$attack" "$victim")
        queue python main.py $(graph_cell "$dataset" "$fold") $victim $(graph_attack "$dataset" "$attack" "$victim") $SUBSAMPLED
      done
    done
  done
done
wait_queue
