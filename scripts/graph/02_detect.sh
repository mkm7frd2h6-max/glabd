#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/common.sh

detectors () {
  for dataset in $GRAPH_DATASETS; do
    for fold in $GRAPH_FOLDS; do
      for victim in "$GCN" "$GAT"; do
        for attack in $(attacks $GRAPH_ATTACKS); do
          cell="$(graph_cell "$dataset" "$fold") $victim $(graph_attack "$dataset" "$attack" "$victim")"
          queue python main.py $cell --defense statistical
          queue python main.py $cell --defense neural
          queue python main.py $cell --defense subsampling
          queue python main.py $cell --defense graphprot --workers 4
        done
        for weight in $(penalties "$victim"); do
          for defense in statistical neural; do
            queue python main.py $(graph_cell "$dataset" "$fold") $victim \
              $(graph_attack "$dataset" gta "$victim") --stealth_weight "$weight" --defense "$defense"
          done
        done
      done
    done
  done
}

smoothing () {
  for dataset in $GRAPH_DATASETS; do
    for fold in $GRAPH_FOLDS; do
      for victim in "$GCN" "$GAT"; do
        for attack in $(attacks $GRAPH_ATTACKS); do
          queue python main.py $(graph_cell "$dataset" "$fold") $victim $(graph_attack "$dataset" "$attack" "$victim") --defense rs
        done
      done
    done
  done
}

explanations () {
  for dataset in $1; do
    for victim in "$GAT" "$GCN"; do
      for fold in $GRAPH_FOLDS; do
        for attack in $(attacks $GRAPH_ATTACKS); do
          queue python main.py $(graph_cell "$dataset" "$fold") $victim $(graph_attack "$dataset" "$attack" "$victim") \
            --defense xgbd "${@:2}"
        done
      done
    done
  done
}

pool "$RS_GPU" 1 smoothing
pool "$(other_gpus)" "$PER_GPU" detectors
pool "$(other_gpus)" "$XGBD_CALLS" explanations "$XGBD_ON_CPU" --workers "$XGBD_WORKERS"
pool "$(other_gpus)" 1 explanations "$XGBD_ON_GPU" --xgbd_device cuda --workers "$XGBD_GPU_WORKERS"
wait_pools
