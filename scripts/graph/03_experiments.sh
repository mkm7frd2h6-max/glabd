#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/common.sh

FRACTIONS="0.25 0.5 0.75"
POOL_FRACTIONS="0.1 0.25 0.5 0.75"
TRANSFER_FRACTIONS="0.25 1"

attack_transfer () {
  for dataset in $GRAPH_DATASETS; do
    for fold in $GRAPH_FOLDS; do
      for attack in $GRAPH_ATTACKS; do
        cell="$(graph_cell "$dataset" "$fold") $GCN $(graph_attack "$dataset" "$attack" "$GCN")"
        for fit in $(others "$attack"); do
          if selected "$attack" "$fit"; then
            queue python main.py $cell --defense neural --fit_attacks "$fit"
          fi
        done
        if selected $GRAPH_ATTACKS; then
          for victim in "$GCN" "$GAT"; do
            queue python main.py $(graph_cell "$dataset" "$fold") $victim $(graph_attack "$dataset" "$attack" "$victim") \
              --defense neural --fit_attacks $(others "$attack")
          done
          queue python main.py $cell --defense hybrid --fit_attacks $(others "$attack")
        fi
      done
    done
  done
}

reference_ablation () {
  for dataset in $GRAPH_DATASETS; do
    for fold in $GRAPH_FOLDS; do
      for attack in $(attacks $GRAPH_ATTACKS); do
        cell="$(graph_cell "$dataset" "$fold") $GCN $(graph_attack "$dataset" "$attack" "$GCN")"
        for fraction in $FRACTIONS; do
          for seed in $(seq 0 19); do
            queue python main.py $cell --defense statistical --reference_fraction "$fraction" --subset_seed "$seed"
          done
          for seed in $(seq 0 9); do
            queue python main.py $cell --defense neural --mlp_fit_fraction "$fraction" --subset_seed "$seed"
            queue python main.py $cell --defense neural --mlp_calibration_fraction "$fraction" --subset_seed "$seed"
          done
        done
      done
    done
  done
}

clean_pool () {
  for dataset in $GRAPH_DATASETS; do
    for fold in $GRAPH_FOLDS; do
      for attack in $(attacks $GRAPH_ATTACKS); do
        cell="$(graph_cell "$dataset" "$fold") $GCN $(graph_attack "$dataset" "$attack" "$GCN")"
        for fraction in $POOL_FRACTIONS; do
          for seed in $(seq 0 9); do
            for defense in statistical neural hybrid; do
              queue python main.py $cell --defense "$defense" --clean_pool_fraction "$fraction" --subset_seed "$seed"
            done
          done
        done
      done
    done
  done
}

multi_domain () {
  for dataset in $GRAPH_DATASETS; do
    for fold in $GRAPH_FOLDS; do
      for victim in "$GCN" "$GAT"; do
        for attack in $(attacks $GRAPH_ATTACKS); do
          queue python main.py $(graph_cell "$dataset" "$fold") $victim $(graph_attack "$dataset" "$attack" "$victim") --defense hybrid
        done
        if selected gta; then
          for weight in $FUSION_PENALTIES; do
            queue python main.py $(graph_cell "$dataset" "$fold") $victim \
              $(graph_attack "$dataset" gta "$victim") --stealth_weight "$weight" --defense hybrid
          done
        fi
      done
    done
  done
}

domain_transfer () {
  for dataset in $GRAPH_DATASETS; do
    for fold in $GRAPH_FOLDS; do
      for attack in $(attacks $GRAPH_ATTACKS); do
        cell="$(graph_cell "$dataset" "$fold") $GCN $(graph_attack "$dataset" "$attack" "$GCN")"
        sources=""
        for source in $GRAPH_DATASETS; do
          if [ "$source" != "$dataset" ]; then
            for defense in neural hybrid; do
              queue python main.py $cell --defense $defense --transfer_from "$source" --mlp_fit_fraction 0.25
            done
            queue python main.py $cell --defense statistical --transfer_from "$source"
            sources="$sources $source"
          fi
        done
        for defense in neural hybrid; do
          queue python main.py $cell --defense $defense --transfer_from $sources --fine_tune none
          for fraction in $TRANSFER_FRACTIONS; do
            queue python main.py $cell --defense $defense --transfer_from $sources --mlp_fit_fraction "$fraction"
          done
        done
        queue python main.py $cell --defense statistical --transfer_from $sources
      done
    done
  done
}

clean_controls () {
  if ! selected none; then
    return 0
  fi
  for dataset in $GRAPH_DATASETS; do
    for fold in $GRAPH_FOLDS; do
      queue python main.py $(graph_cell "$dataset" "$fold") $GCN --attack none --defense "$@"
    done
  done
}

experiments () {
  attack_transfer
  reference_ablation
  clean_pool
  multi_domain
  domain_transfer
  clean_controls graphprot --workers 4
}

pool "${GPUS[*]}" "$PER_GPU" experiments
wait_pools
pool "${GPUS[*]}" 1 clean_controls rs
wait_pools

if selected gta; then
  for dataset in $GRAPH_DATASETS; do
    cell="$(graph_cell "$dataset" 0) $GCN $(graph_attack "$dataset" gta "$GCN")"
    for defense in statistical neural rs subsampling; do
      run python main.py $cell --device cuda:0 --defense $defense --measure_cost
    done
    run python main.py $cell --device cuda:0 --defense graphprot --graphprot_variants T --measure_cost
    run python main.py $cell --device cuda:0 --defense xgbd --measure_cost --cost_graphs 5 \
      --cost_warmup 1 $(case "$dataset" in NCI1|FRANKENSTEIN) echo "--xgbd_device cuda" ;; esac)
  done
fi
