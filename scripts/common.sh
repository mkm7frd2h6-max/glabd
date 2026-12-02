if [ -f .venv/bin/activate ]; then
  source .venv/bin/activate
fi
export OMP_NUM_THREADS=1
export GNN_POOL_CACHE=${GNN_POOL_CACHE-$PWD/results/pool_cache}

GPUS=(${GPUS:-0 1})
PER_GPU=${PER_GPU:-6}
RS_GPU=${RS_GPU:-${GPUS[-1]}}
XGBD_CALLS=${XGBD_CALLS:-3}
XGBD_WORKERS=${XGBD_WORKERS:-10}
XGBD_GPU_WORKERS=${XGBD_GPU_WORKERS:-5}
STARTED=0
FAILED=0
POOLS=()

run () {
  if [ -n "${DRY_RUN:-}" ]; then
    echo "$*"
    return
  fi
  "$@" > /dev/null
}

queue () {
  if [ -n "${DRY_RUN:-}" ]; then
    echo "$*"
    return
  fi
  while (( $(jobs -rp | wc -l) >= ${#GPUS[@]} * PER_GPU )); do
    wait -n || FAILED=$((FAILED + 1))
  done
  CUDA_VISIBLE_DEVICES=${GPUS[STARTED % ${#GPUS[@]}]} "$@" > /dev/null &
  STARTED=$((STARTED + 1))
}

wait_queue () {
  while (( $(jobs -rp | wc -l) > 0 )); do
    wait -n || FAILED=$((FAILED + 1))
  done
  if (( FAILED > 0 )); then
    echo "$FAILED of $STARTED commands failed" >&2
    return 1
  fi
}

pool () {
  if [ -n "${DRY_RUN:-}" ]; then
    "${@:3}"
    return
  fi
  (
    GPUS=($1)
    PER_GPU=$2
    STARTED=0
    FAILED=0
    "${@:3}" || true
    wait_queue
  ) &
  POOLS+=($!)
}

wait_pools () {
  local pid failed=0
  for pid in "${POOLS[@]}"; do
    wait "$pid" || failed=$((failed + 1))
  done
  POOLS=()
  (( failed == 0 ))
}

stop_pools () {
  if (( ${#POOLS[@]} > 0 )); then
    kill "${POOLS[@]}" 2> /dev/null || true
  fi
  exit 1
}
trap stop_pools INT TERM

other_gpus () {
  local gpu others=()
  for gpu in "${GPUS[@]}"; do
    if [ "$gpu" != "$RS_GPU" ]; then
      others+=("$gpu")
    fi
  done
  if (( ${#others[@]} == 0 )); then
    others=("${GPUS[@]}")
  fi
  echo "${others[@]}"
}

GRAPH_DATASETS="AIDS MUTAG NCI1 PROTEINS ENZYMES FRANKENSTEIN"
TRAINING_ORDER="FRANKENSTEIN NCI1 AIDS PROTEINS ENZYMES MUTAG"
XGBD_ON_CPU="PROTEINS ENZYMES AIDS MUTAG"
XGBD_ON_GPU="NCI1 FRANKENSTEIN"
GRAPH_FOLDS="0 1 2 3 4"
GRAPH_ATTACKS="sba motif gta trap dpsba"
ATTACKS=${ATTACKS:-none $GRAPH_ATTACKS}
for attack in $ATTACKS; do
  if [[ " none $GRAPH_ATTACKS " != *" $attack "* ]]; then
    echo "ATTACKS names an unknown attack: $attack" >&2
    exit 1
  fi
done
declare -A TARGET_CLASS=([AIDS]=0 [MUTAG]=0 [NCI1]=0 [PROTEINS]=1 [ENZYMES]=0 [FRANKENSTEIN]=0)

GCN="--graph_pooling sum --model GCN"
GAT="--graph_pooling mean --model GAT"
PENALTIES="0.0001 0.001 0.01 0.1"
FUSION_PENALTIES="0.01 0.1"
SUBSAMPLED="--train_subsample_ratio 0.1"

declare -A GRAPH_ATTACK_FLAGS=(
  [sba]="--trigger_size 4 --sba_prob 0.8 --sba_placement deterministic"
  [motif]="--surrogate_model GCN --motif M44 --motif_selection auto --motif_dc_num 10 --trigger_epochs 300"
  [gta]="--surrogate_model GCN --trigger_size 4 --topo_thrd 0.5 --gtn_lr 0.01"
  [trap]="--surrogate_model GCN --trigger_size 4"
  [dpsba]="--surrogate_model GCN --trigger_size 4 --topo_thrd 0.5 --gtn_lr 0.001 --bilevel_steps 3 --feat_activation sigmoid"
)

graph_cell () {
  echo "--task graph --dataset $1 --fold $2 --n_folds 5 --split_seed 12345 --seed 0" \
    "--epochs 300 --lr 1e-3 --batch_size 32 --val_ratio 0.05" \
    "--hidden_dim 64 --num_layers 2 --dropout 0.5 --weight_decay 5e-4" \
    "--selection_metric last_epoch --disable_early_stopping --deterministic --save_model"
}

graph_attack () {
  if [ "$2" = none ]; then
    echo "--attack none"
    return
  fi
  local flags="--attack $2 --target_class ${TARGET_CLASS[$1]} --poison_rate 0.1 --poison_budget_basis train ${GRAPH_ATTACK_FLAGS[$2]}"
  if [ "$3" != "$GCN" ] && [[ "$flags" != *--surrogate_model* ]]; then
    flags="$flags --surrogate_model GCN"
  fi
  echo "$flags"
}

selected () {
  local attack
  for attack in "$@"; do
    if [[ " $ATTACKS " == *" $attack "* ]]; then
      return 0
    fi
  done
  return 1
}

attacks () {
  local attack
  for attack in "$@"; do
    if selected "$attack"; then
      echo "$attack"
    fi
  done
}

others () {
  local attack
  for attack in $GRAPH_ATTACKS; do
    if [ "$attack" != "$1" ]; then
      echo "$attack"
    fi
  done
}

penalties () {
  if ! selected gta; then
    return 0
  fi
  if [ "$1" = "$GCN" ]; then
    echo "$PENALTIES"
  else
    echo "$FUSION_PENALTIES"
  fi
}
